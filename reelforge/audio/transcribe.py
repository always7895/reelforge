"""A recording to words.json, for films that have no script. Runs locally on CPU (faster-whisper) or via OpenAI-compatible remote ASR.

  reelforge transcribe FILM.mp4 --out DIR [--language zh] [--model small|breeze-asr-25|FOLDER] [--yes]
  reelforge transcribe FILM.mp4 --out DIR --remote-url https://api.example.com/v1 [--remote-model whisper-1]

Writes words.json and words.srt with text_source="recognized". Read and correct before publishing.
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from reelforge import memory, net_guard
from reelforge.backends._http_media import validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.http_job import mask_secret
from reelforge.media import atomic_write_json, is_media
from reelforge.post.subtitles import srt

from .asr import RATE, FasterWhisperAligner, samples
from .words import Word, Words, align_script_to_asr_words, spoken

QUIET = 0.003  # a peak below -50 dBFS is no speech
MAX_REMOTE_UPLOAD_BYTES = 128 * 1024 * 1024


class Model(NamedTuple):
    repo: str
    revision: str
    megabytes: int
    licence: str
    note: str


MODELS = {
    "small": Model("Systran/faster-whisper-small", "536b0662742c02347bc0e980a01041f333bce120", 486, "MIT", "OpenAI Whisper small, converted by Systran"),
    "breeze-asr-25": Model("phate334/Breeze-ASR-25-int8-CT2", "94e2fbe7140d7b8094e47352ad0e8a338c4317c6", 1564, "Apache-2.0",
                           "MediaTek Research Breeze-ASR-25, converted by a third party, phate334"),
}


def folder(name: str, agreed: bool) -> str:
    """The folder of a model. A named one is pinned to one revision and downloaded once, after somebody agreed."""
    if name not in MODELS:
        if not (Path(name) / "model.bin").is_file():
            raise ValueError(f"--model is {', '.join(MODELS)} or a folder with a CTranslate2 model")
        return name
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    m = MODELS[name]
    files = {"repo_id": m.repo, "revision": m.revision, "allow_patterns": ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]}
    try:
        found = snapshot_download(**files, local_files_only=True)
        if (Path(found) / "model.bin").is_file():
            return found
    except LocalEntryNotFoundError:
        pass
    print(f"{name}: {m.note}. {m.megabytes} MB from https://huggingface.co/{m.repo}, licence {m.licence}", file=sys.stderr)
    if not agreed and (not sys.stdin.isatty() or input("Download? [y/N] ").strip().lower() not in ("y", "yes")):
        raise BackendError("nothing was downloaded; agree with --yes")
    return snapshot_download(**files)


def load(name: str, agreed: bool):
    if not FasterWhisperAligner.installed():
        raise BackendError(f'faster-whisper is not installed: "{sys.executable}" -m pip install faster-whisper')
    from faster_whisper import WhisperModel
    try:
        return WhisperModel(folder(name, agreed), device="cpu", compute_type="int8")
    except (BackendError, ValueError):
        raise
    except Exception as e:
        raise BackendError(f"the speech model {name} does not load: {type(e).__name__}: {e}"[:400]) from e


def recognize(model, sound: np.ndarray, language: str | None = None) -> Words:
    """What is said in the sound, and when. Raises when nobody speaks: a speech model invents words in silence."""
    if np.abs(sound).max(initial=0) < QUIET:
        raise ValueError("the recording is silent")
    seconds, out, at = len(sound) / RATE, [], 0.0
    parts, _ = model.transcribe(sound, language=language, word_timestamps=True, vad_filter=True, condition_on_previous_text=False)
    for n, p in enumerate(parts):
        heard = [(w.word, float(w.start), float(w.end)) for w in p.words or () if spoken(w.word)]
        if not heard:
            continue
        begin, end = max(at, min(a for _, a, _ in heard)), min(seconds, max(b for _, _, b in heard))
        if end - begin < 0.05:
            continue
        words: list[Word] = align_script_to_asr_words(" ".join(p.text.split()), heard, f"s{n:04d}", begin, end)
        out += words
        at = words[-1].end_s
    if not out:
        raise ValueError("no speech was found in the recording")
    return Words(timing_source="faster_whisper", text_source="recognized", words=tuple(out))


def recognize_remote(
    media_path: Path | str,
    *,
    base_url: str | None = None,
    model: str = "whisper-1",
    language: str | None = None,
    api_key: str | None = None,
    allow_local_gpu: bool = False,
    opener: Callable[..., Any] | None = None,
) -> Words:
    """Transcribe media via an OpenAI-compatible POST /v1/audio/transcriptions endpoint (verbose_json + word timestamps)."""
    src = Path(media_path)
    if not src.is_file() or not is_media(src):
        raise ValueError(f"invalid or missing media file: {src.name}")
    if src.stat().st_size > MAX_REMOTE_UPLOAD_BYTES:
        raise ValueError(f"media file exceeds {MAX_REMOTE_UPLOAD_BYTES} byte upload limit")
    raw_url = (base_url or os.environ.get("REELFORGE_ASR_BASE_URL", "") or os.environ.get("REELFORGE_LLM_BASE_URL", "")).strip()
    path = "" if raw_url.rstrip("/").endswith("/audio/transcriptions") else ("/audio/transcriptions" if raw_url.rstrip("/").endswith("/v1") else "/v1/audio/transcriptions")
    url, _ = validate_service_url(raw_url, path, label="remote asr", allow_local_gpu=allow_local_gpu)
    tok = (api_key if api_key is not None else (os.environ.get("REELFORGE_ASR_API_KEY", "") or os.environ.get("REELFORGE_LLM_API_KEY", ""))).strip()
    boundary = f"----reelforge-{uuid.uuid4().hex}"
    fields: list[tuple[str, str]] = [
        ("model", model),
        ("response_format", "verbose_json"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
    ]
    if language:
        fields.append(("language", language))
    chunks: list[bytes] = []
    for k, v in fields:
        chunks.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    chunks.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{src.name}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode()
        + src.read_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}", "Accept": "application/json"}
    if tok and url.startswith("https://"):
        headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(url, data=b"".join(chunks), headers=headers, method="POST")
    do_open = opener or net_guard.urlopen_safe
    try:
        with do_open(req, timeout=180) as r:
            res = json.loads(r.read(16 * 1024 * 1024).decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise BackendError(f"remote asr HTTP {e.code}") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        raise BackendError(f"remote asr failed: {mask_secret(str(e), tok)}") from None
    if not isinstance(res, dict):
        raise BackendError("remote asr returned invalid JSON")
    out: list[Word] = []
    at = 0.0
    raw_words = res.get("words") if isinstance(res.get("words"), list) else []
    raw_segs = res.get("segments") if isinstance(res.get("segments"), list) else []
    if raw_segs and any(isinstance(s, dict) and s.get("words") for s in raw_segs):
        for n, seg in enumerate(raw_segs):
            heard = [(str(w.get("word", "")), float(w.get("start", 0.0)), float(w.get("end", 0.0))) for w in (seg.get("words") or ()) if spoken(str(w.get("word", "")))]
            if not heard:
                continue
            begin, end = max(at, min(a for _, a, _ in heard)), max(b for _, _, b in heard)
            if end - begin < 0.05:
                continue
            txt = " ".join(str(seg.get("text") or " ".join(t for t, _, _ in heard)).split())
            aligned = align_script_to_asr_words(txt, heard, f"s{n:04d}", begin, end)
            out.extend(aligned)
            at = aligned[-1].end_s
    elif raw_words:
        heard = [(str(w.get("word", "")), float(w.get("start", 0.0)), float(w.get("end", 0.0))) for w in raw_words if spoken(str(w.get("word", "")))]
        if heard:
            txt = " ".join(str(res.get("text") or " ".join(t for t, _, _ in heard)).split())
            out = align_script_to_asr_words(txt, heard, "s0000", max(0.0, heard[0][1]), max(b for _, _, b in heard))
    elif raw_segs:
        for n, seg in enumerate(raw_segs):
            txt = " ".join(str(seg.get("text", "")).split())
            if not spoken(txt):
                continue
            begin, end = max(at, float(seg.get("start", at))), float(seg.get("end", at))
            if end - begin < 0.05:
                continue
            aligned = align_script_to_asr_words(txt, [(txt, begin, end)], f"s{n:04d}", begin, end)
            out.extend(aligned)
            at = aligned[-1].end_s
    if not out:
        raise ValueError("no speech was found in the remote transcription")
    return Words(timing_source="remote_asr", text_source="recognized", words=tuple(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge transcribe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("media", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--language", help="such as zh or en; default: the model decides from the first 30 seconds")
    ap.add_argument("--model", default="small", help=f"{', '.join(MODELS)}, or a folder with a CTranslate2 model")
    ap.add_argument("--remote-url", default="", help="optional OpenAI-compatible /v1/audio/transcriptions base URL")
    ap.add_argument("--remote-model", default="whisper-1", help="model name for --remote-url")
    ap.add_argument("--yes", action="store_true", help="agree to the download of the model")
    memory.add_option(ap)
    a = ap.parse_args(argv)
    try:
        memory.use(a.memory_profile)
        if not a.media.is_file():
            raise ValueError(f"missing {a.media.name}")
        if there := [f for f in ("words.json", "words.srt") if (a.out / f).exists()]:
            raise ValueError(f"{a.out} already holds {' and '.join(there)}, perhaps with your corrections; choose another folder")
        if a.remote_url.strip():
            words = recognize_remote(a.media, base_url=a.remote_url, model=a.remote_model, language=a.language)
            used_model = a.remote_model
        else:
            sound = samples(a.media)
            words = recognize(load(a.model, a.yes), sound, a.language)
            used_model = a.model
        a.out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(a.out / "words.json", words.model_dump(mode="json"))
        (a.out / "words.srt").write_text(srt(words), encoding="utf-8", newline="\n")
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({"files": ["words.json", "words.srt"], "words": len(words.words), "model": used_model, "text_source": "recognized",
                      "note": "recognized by a machine; read and correct the text before you publish it"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
