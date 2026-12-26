"""Isochronous multilingual dubbing & subtitle localization planner with speaking-rate guardrails.

  reelforge localize INPUT.(json|srt) --target-lang ja --out DIR [--translations map.json] [--video FILM.mp4 --dub DUB.wav --bgm BGM.wav]

Hard guardrails:
  - Speaking-rate `atempo` is strictly clamped to [0.85, 1.25] so dubbing never sounds chipmunked or breaks original cut points.
  - When translated speech exceeds 1.25x of a shot/cue's allowed slot duration, emits `DURATION_OVERFLOW_WARN` with concrete
    shortening advice (percentage and target character/word budget) while keeping cut timestamps unchanged.
  - Supports deterministic offline localization (`translations` dict/JSON or offline stub) and optional OpenAI-compatible
    translation endpoints routed strictly through `reelforge.net_guard` (SSRF & redirect defense).
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from reelforge.audio.words import Word, Words, estimate_words, speech_seconds
from reelforge.backends.base import BackendError
from reelforge.backends.registry import local_gpu_disabled
from reelforge.media import atomic_write_json, audio_seconds, is_media, probe, run, tool
from reelforge.net_guard import build_safe_opener, is_local
from reelforge.post import audio_master, subtitles

ATEMPO_MIN = 0.85
ATEMPO_MAX = 1.25
# Rough relative speaking-rate multipliers by locale (used for offline isochronous duration estimation)
LOCALE_PACE: dict[str, float] = {
    "en": 1.0,
    "es": 1.08,
    "ja": 0.96,
    "zh-tw": 1.0,
    "zh-cn": 1.0,
    "zh": 1.0,
    "ko": 1.0,
    "fr": 1.05,
    "de": 1.06,
}


def _parse_srt_time(ts: str) -> float:
    m = re.fullmatch(r"(\d{2}):(\d{2}):(\d{2})[,.](\d{3})", ts.strip())
    if not m:
        raise ValueError(f"invalid SRT timestamp: {ts!r}")
    h, mi, s, ms = map(int, m.groups())
    return h * 3600.0 + mi * 60.0 + s + ms / 1000.0


def parse_srt(text: str) -> list[dict[str, Any]]:
    """Parse an SRT file into normalized segment dicts [{id, start_s, end_s, text}]."""
    blocks = re.split(r"\r?\n\r?\n+", text.strip())
    out: list[dict[str, Any]] = []
    for idx, block in enumerate(blocks, 1):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        time_line_idx = 1 if "-->" in lines[1] else (0 if "-->" in lines[0] else -1)
        if time_line_idx < 0:
            continue
        a, b = lines[time_line_idx].split("-->", 1)
        body = " ".join(lines[time_line_idx + 1:]).strip()
        if not body:
            continue
        start_s, end_s = _parse_srt_time(a), _parse_srt_time(b)
        if end_s <= start_s:
            raise ValueError(f"SRT cue {idx} ends before it starts")
        out.append({"id": f"seg_{idx:03d}", "start_s": round(start_s, 4), "end_s": round(end_s, 4), "text": body})
    if not out:
        raise ValueError("SRT input contains no subtitle cues")
    return out


def load_source_segments(source_path: Path | str) -> list[dict[str, Any]]:
    """Load source segments from words.json, plain segments JSON, or SRT."""
    p = Path(source_path)
    if not p.is_file():
        raise FileNotFoundError(f"source file not found: {p}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".srt":
        return parse_srt(text)
    data = json.loads(text)
    if isinstance(data, dict) and "words" in data:
        w = Words.model_validate(data)
        return [
            {"id": f"cue_{i:03d}", "start_s": round(c.start_s, 4), "end_s": round(c.end_s, 4), "text": c.text}
            for i, c in enumerate(w.cues(), 1)
        ]
    rows = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError("JSON input must be words.json, a non-empty list of segments, or {'segments': [...]}")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(rows, 1):
        if not isinstance(item, dict) or not str(item.get("text", "")).strip():
            raise ValueError(f"segment {i} is missing non-empty text")
        start_s = float(item["start_s"])
        end_s = float(item["end_s"])
        if start_s < 0 or end_s <= start_s:
            raise ValueError(f"segment {i} has invalid time range {start_s}..{end_s}")
        out.append({
            "id": str(item.get("id") or f"seg_{i:03d}"),
            "start_s": round(start_s, 4),
            "end_s": round(end_s, 4),
            "text": str(item["text"]).strip(),
            **({"dub_wav": str(item["dub_wav"])} if item.get("dub_wav") else {}),
        })
    return out


def clamp_atempo(raw_tempo: float) -> float:
    return round(min(ATEMPO_MAX, max(ATEMPO_MIN, raw_tempo)), 4)


def estimate_target_seconds(text: str, target_lang: str, dub_wav: Path | None = None) -> float:
    if dub_wav is not None and dub_wav.is_file():
        return round(audio_seconds(dub_wav), 4)
    pace = LOCALE_PACE.get(target_lang.strip().lower(), 1.0)
    return round(speech_seconds(text, speed=pace), 4)


def _normalize_segment_order(segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Sort cues by start_s and clamp minor overlaps (common in real SRT files) so Words monotonic validation never crashes."""
    ordered = sorted(segments, key=lambda s: (float(s["start_s"]), float(s["end_s"])))
    out: list[dict[str, Any]] = []
    warns: list[dict[str, Any]] = []
    prev_end = 0.0
    for seg in ordered:
        s0, e0 = float(seg["start_s"]), float(seg["end_s"])
        if s0 < prev_end:
            warns.append({
                "segment_id": seg["id"],
                "code": "OVERLAP_CLAMPED",
                "advice": f"Clamped overlapping cue start {s0:.4f}s -> {prev_end:.4f}s to preserve monotonic Words order.",
            })
            s0 = prev_end
            if e0 <= s0 + 1e-4:
                e0 = round(s0 + 0.05, 4)
        out.append({**seg, "start_s": round(s0, 4), "end_s": round(e0, 4)})
        prev_end = round(e0, 4)
    return out, warns


def _translate_via_openai_compat(
    segments: list[dict[str, Any]],
    target_lang: str,
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    opener: Callable[..., Any] | None = None,
) -> list[str]:
    """Translate segments using an OpenAI-compatible /chat/completions endpoint via net_guard."""
    url = base_url.strip().rstrip("/")
    if not url:
        raise ValueError("translation base_url is required for online mode")
    if is_local(url) and local_gpu_disabled():
        raise BackendError(
            "local translation endpoint blocked while local GPU is disabled "
            "(--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)"
        )
    if not is_local(url) and not url.startswith("https://"):
        raise ValueError("remote translation endpoint must use https")
    endpoint = url if url.endswith("/chat/completions") else f"{url}/chat/completions"
    prompt = {
        "task": "isochronous_subtitle_translation",
        "target_lang": target_lang,
        "instructions": "Translate each item naturally to match the allowed slot_s duration. Return ONLY JSON {\"translations\": [\"...\"]} with the exact same length.",
        "segments": [{"id": s["id"], "slot_s": round(s["end_s"] - s["start_s"], 3), "text": s["text"]} for s in segments],
    }
    body = json.dumps({
        "model": model,
        "temperature": 0.2,
        "messages": [
            {"role": "system", "content": "You are a precise subtitle localizer. Output valid JSON only."},
            {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
        ],
    }, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
    open_fn = opener or build_safe_opener().open
    try:
        with open_fn(req, timeout=60) as r:
            res = json.loads(r.read(2 * 1024 * 1024))
    except urllib.error.HTTPError as e:
        msg = f"HTTP {e.code}"
        raise RuntimeError(f"translation endpoint error: {msg.replace(api_key, '***') if api_key else msg}") from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        txt = str(e).replace(api_key, "***") if api_key else str(e)
        raise RuntimeError(f"translation endpoint failed: {txt}") from None
    content = (((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*|\s*```$", "", content)
    parsed = json.loads(content)
    items = parsed.get("translations") if isinstance(parsed, dict) else parsed
    if not isinstance(items, list) or len(items) != len(segments) or not all(isinstance(x, str) and x.strip() for x in items):
        raise ValueError("translation endpoint did not return matching translations list")
    return [x.strip() for x in items]


def _resolve_translations(
    segments: list[dict[str, Any]],
    target_lang: str,
    *,
    translations: dict[str, str] | list[str] | None = None,
    use_llm: bool = False,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    opener: Callable[..., Any] | None = None,
) -> tuple[list[str], str]:
    if translations is not None:
        if isinstance(translations, list):
            if len(translations) != len(segments):
                raise ValueError(f"translations list length ({len(translations)}) must match segments ({len(segments)})")
            return [str(t).strip() for t in translations], "provided"
        if isinstance(translations, dict):
            out = []
            for s in segments:
                val = translations.get(s["id"]) or translations.get(s["text"])
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"missing translation for segment {s['id']!r}")
                out.append(val.strip())
            return out, "provided"
        raise ValueError("translations must be a dict or list")
    if use_llm:
        url = base_url or os.environ.get("REELFORGE_LLM_BASE_URL", "")
        mdl = model or os.environ.get("REELFORGE_LLM_MODEL", "")
        key = api_key if api_key is not None else os.environ.get("REELFORGE_LLM_API_KEY", "")
        if not url or not mdl:
            raise ValueError("online translation requires REELFORGE_LLM_BASE_URL and REELFORGE_LLM_MODEL")
        return _translate_via_openai_compat(segments, target_lang, base_url=url, model=mdl, api_key=key, opener=opener), "openai_compat"
    # Deterministic offline stub mode
    return [f"[{target_lang}] {s['text']}" for s in segments], "offline_stub"


def _remix_localized_video(
    video_path: Path,
    dub_wav: Path,
    out_video: Path,
    *,
    bgm_path: Path | None = None,
    overall_atempo: float = 1.0,
) -> dict[str, Any]:
    """Remix localized dub WAV onto original video (stream-copy video, clamped atempo + BGM sidechain ducking)."""
    if not video_path.is_file() or not is_media(video_path):
        raise ValueError(f"video not found or invalid media: {video_path}")
    if not dub_wav.is_file() or not is_media(dub_wav):
        raise ValueError(f"dub audio not found or invalid media: {dub_wav}")
    info = probe(video_path)
    num, den = map(int, info["fps"].split("/"))
    duration_s = info["frames"] / (num / den)
    tempo = clamp_atempo(overall_atempo)

    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        timed_dub = tmp / "dub_timed.wav"
        af = f"atempo={tempo:.4f},aresample=48000,apad,atrim=end={duration_s:.6f}"
        run([
            tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
            "-i", str(dub_wav), "-af", af, "-ac", "2", "-c:a", "pcm_f32le", str(timed_dub),
        ], out=timed_dub)
        master_wav = tmp / "localized_master.wav"
        duck_info: dict[str, Any] = {}
        if bgm_path is not None:
            if not bgm_path.is_file() or not is_media(bgm_path):
                raise ValueError(f"bgm not found or invalid media: {bgm_path}")
            mix_wav = tmp / "mix.wav"
            duck_info = audio_master.duck(bgm_path, timed_dub, mix_wav, duration_s, loop=True)
            master_info = audio_master.master(mix_wav, master_wav, lufs=-14.0, max_peak=-2.0)
        else:
            master_info = audio_master.master(timed_dub, master_wav, lufs=-14.0, max_peak=-1.5)
        out_video.parent.mkdir(parents=True, exist_ok=True)
        run([
            tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
            "-i", str(video_path), "-i", str(master_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-t", f"{duration_s:.6f}", "-movflags", "+faststart", str(out_video),
        ], out=out_video)
    return {
        "video": str(out_video),
        "applied_atempo": tempo,
        "duration_s": round(duration_s, 3),
        "ducking": duck_info,
        "master": master_info,
    }


def localize(
    source_path: Path | str,
    target_lang: str,
    out_dir: Path | str,
    *,
    translations: dict[str, str] | list[str] | None = None,
    use_llm: bool = False,
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
    opener: Callable[..., Any] | None = None,
    video_path: Path | str | None = None,
    dub_wav: Path | str | None = None,
    bgm_path: Path | str | None = None,
    width: int = 1080,
    height: int = 1920,
) -> dict[str, Any]:
    """Build isochronous multilingual dubbing manifest, locale SRT/ASS subtitles, and optional remixed video."""
    lang = target_lang.strip()
    if not lang or not re.fullmatch(r"[A-Za-z0-9_-]{2,16}", lang):
        raise ValueError(f"invalid target_lang: {target_lang!r}")
    raw_segments = load_source_segments(source_path)
    segments, overlap_warnings = _normalize_segment_order(raw_segments)
    translated_texts, mode = _resolve_translations(
        segments,
        lang,
        translations=translations,
        use_llm=use_llm,
        base_url=base_url,
        model=model,
        api_key=api_key,
        opener=opener,
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan_rows: list[dict[str, Any]] = []
    all_words: list[Word] = []
    warnings: list[dict[str, Any]] = list(overlap_warnings)

    for seg, tr_text in zip(segments, translated_texts):
        start_s = float(seg["start_s"])
        end_s = float(seg["end_s"])
        slot_s = round(end_s - start_s, 4)
        seg_wav = Path(seg["dub_wav"]) if seg.get("dub_wav") else None
        est_s = estimate_target_seconds(tr_text, lang, seg_wav)
        raw_tempo = round(est_s / max(slot_s, 1e-4), 4)
        clamped = clamp_atempo(raw_tempo)
        seg_warnings: list[str] = []
        trim_advice = ""
        status = "OK"

        if raw_tempo > ATEMPO_MAX:
            status = "DURATION_OVERFLOW_WARN"
            seg_warnings.append("DURATION_OVERFLOW_WARN")
            trim_pct = round((1.0 - (ATEMPO_MAX / raw_tempo)) * 100.0, 1)
            target_chars = max(1, round(len(tr_text) * (ATEMPO_MAX / raw_tempo)))
            trim_advice = (
                f"Translated text needs ~{est_s:.2f}s for {slot_s:.2f}s slot (raw {raw_tempo:.2f}x > {ATEMPO_MAX}x). "
                f"Shorten by ~{trim_pct}% (to <= {target_chars} chars) so atempo stays within [{ATEMPO_MIN}, {ATEMPO_MAX}] without breaking cut points."
            )
            warnings.append({"segment_id": seg["id"], "code": "DURATION_OVERFLOW_WARN", "raw_tempo": raw_tempo, "advice": trim_advice})
        elif raw_tempo < ATEMPO_MIN:
            status = "UNDERFLOW_PADDED"

        # Build word-level timing strictly bounded inside original [start_s, end_s] (never breaks cut points!)
        seg_id = re.sub(r"[^A-Za-z0-9_-]", "_", seg["id"])[:64] or "seg"
        if not seg_id[0].isalnum():
            seg_id = "s" + seg_id
        prev_word_end = all_words[-1].end_s if all_words else 0.0
        w_start = max(start_s, prev_word_end)
        w_end = max(end_s, round(w_start + 1e-4, 4))
        try:
            seg_words = estimate_words(tr_text, seg_id, w_start, w_end)
        except ValueError:
            # Ultra-short slot (< 1e-4s per word): collapse cleanly into one bounded cue word + warning
            seg_words = [Word(word=tr_text.strip(), start_s=round(w_start, 4), end_s=round(max(w_end, w_start + 1e-4), 4), segment_id=seg_id, line_idx=0)]
            seg_warnings.append("SHORT_SLOT_COLLAPSED")
            warnings.append({
                "segment_id": seg["id"],
                "code": "SHORT_SLOT_COLLAPSED",
                "advice": f"Slot {slot_s:.4f}s too short for per-word timing; collapsed to single cue word.",
            })
        all_words.extend(seg_words)
        plan_rows.append({
            "id": seg["id"],
            "start_s": start_s,
            "end_s": end_s,
            "slot_s": slot_s,
            "source_text": seg["text"],
            "translated_text": tr_text,
            "estimated_s": est_s,
            "raw_tempo": raw_tempo,
            "clamped_atempo": clamped,
            "status": status,
            "warnings": seg_warnings,
            "trim_advice": trim_advice,
        })

    words_obj = Words(timing_source="script_estimated", words=tuple(all_words))
    words_file = out / f"words_{lang}.json"
    atomic_write_json(words_file, words_obj.model_dump(mode="json"))
    sub_files = subtitles.write(words_obj, out, f"subtitles_{lang}", width=width, height=height)

    remix_info: dict[str, Any] | None = None
    if video_path is not None and dub_wav is not None:
        v_p, d_p = Path(video_path), Path(dub_wav)
        v_info = probe(v_p)
        v_num, v_den = map(int, v_info["fps"].split("/"))
        v_dur = v_info["frames"] / (v_num / v_den)
        d_dur = audio_seconds(d_p)
        overall_raw = d_dur / max(v_dur, 1e-4)
        if overall_raw > ATEMPO_MAX:
            clipped_tail_s = round(max(0.0, d_dur / ATEMPO_MAX - v_dur), 3)
            warnings.append({
                "segment_id": "__dub__",
                "code": "DURATION_OVERFLOW_WARN",
                "raw_tempo": round(overall_raw, 4),
                "clipped_tail_s": clipped_tail_s,
                "advice": f"Dub WAV ({d_dur:.2f}s) exceeds {ATEMPO_MAX}x of video ({v_dur:.2f}s); clamped to {ATEMPO_MAX}x (~{clipped_tail_s:.2f}s tail trimmed).",
            })
        remix_info = _remix_localized_video(
            v_p,
            d_p,
            out / f"localized_{lang}.mp4",
            bgm_path=Path(bgm_path) if bgm_path else None,
            overall_atempo=overall_raw,
        )

    manifest = {
        "schema_version": 1,
        "target_lang": lang,
        "translation_mode": mode,
        "atempo_bounds": [ATEMPO_MIN, ATEMPO_MAX],
        "segment_count": len(plan_rows),
        "overflow_count": sum(1 for r in plan_rows if r["status"] == "DURATION_OVERFLOW_WARN"),
        "segments": plan_rows,
        "warnings": warnings,
        "files": {
            "words": words_file.name,
            "subtitles": sub_files,
            **({"video": Path(remix_info["video"]).name} if remix_info else {}),
        },
        "remix": remix_info,
    }
    manifest_file = out / f"localize_{lang}.json"
    atomic_write_json(manifest_file, manifest)
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge localize", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", type=Path, help="source words.json, segments JSON, or .srt")
    ap.add_argument("--target-lang", required=True, help="target locale(s), comma-separated (e.g. en,ja,es,zh-TW)")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--translations", type=Path, help="optional JSON mapping {id_or_text: translated} or list")
    ap.add_argument("--llm", action="store_true", help="translate via OpenAI-compatible REELFORGE_LLM_BASE_URL")
    ap.add_argument("--video", type=Path, help="optional original video to remix with localized dub")
    ap.add_argument("--dub", type=Path, help="optional localized dub WAV to remix onto --video")
    ap.add_argument("--bgm", type=Path, help="optional BGM WAV for sidechain ducking during remix")
    ap.add_argument("--size", default="1080x1920", help="WIDTHxHEIGHT for ASS subtitles")
    a = ap.parse_args(argv)
    try:
        width, height = map(int, a.size.lower().split("x"))
        tr_data = json.loads(a.translations.read_text(encoding="utf-8")) if a.translations else None
        langs = [x.strip() for x in a.target_lang.split(",") if x.strip()]
        results = {}
        for lang in langs:
            per_lang_tr = tr_data.get(lang) if isinstance(tr_data, dict) and lang in tr_data and isinstance(tr_data[lang], (dict, list)) else tr_data
            results[lang] = localize(
                a.source,
                lang,
                a.out,
                translations=per_lang_tr,
                use_llm=a.llm,
                video_path=a.video,
                dub_wav=a.dub,
                bgm_path=a.bgm,
                width=width,
                height=height,
            )
        out_obj = results[langs[0]] if len(langs) == 1 else {"languages": results}
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(out_obj, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
