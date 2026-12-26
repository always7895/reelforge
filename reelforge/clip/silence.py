"""Cut the silence out of a talk. Offline: 300-3400Hz speech-band adaptive floor, fixed dBFS, or optional local Silero-VAD ONNX.

  reelforge trim-silence FILM.mp4 --out DIR [--words words.json] [--threshold-db -40|auto] [--vad energy|silero] [--min-silence 0.5] [--pad 0.1]

Writes film.mp4, audio.wav, words.json (with --words), timeline.json and trim_report.json. All of them come from one list of kept frames, so picture,
sound and words cannot drift apart. timeline.json makes the same cuts on the untouched film: assemble it with captions, or export it to an editor.

A word of words.json is never cut, also where the sound under it is below the threshold: it keeps its text and its length and only moves.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
import tempfile
import wave
from bisect import bisect_right
from collections.abc import Iterable
from fractions import Fraction
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np

from reelforge.audio.words import Word, Words
from reelforge.media import Encoder, atomic_write_json, audio_seconds, decode, probe, run, tool
from reelforge.post.master_assembler import Cut, Timeline

from .reframe import _steady

RATE = 48000
WINDOW = RATE // 100  # one level per 10 ms
FADE = RATE * 3 // 1000  # a join inside room noise clicks without it
NEAR = 1e-6  # a time that lies on a frame edge stays there in spite of floating point
DEFAULT_PAD_START_S = 0.08  # preserves initial consonant plosives
DEFAULT_PAD_END_S = 0.12    # preserves vowel/nasal trailing decay


class Run(NamedTuple):
    """Frames that stay together."""
    first: int  # in the original
    count: int
    at: int     # first frame in the trimmed film


def _speech_band_db(wav: Path) -> tuple[np.ndarray, float]:
    """10 ms per-channel RMS power in dBFS within 300..3400 Hz speech band (rejects 60/120 Hz hum without stereo rectification)."""
    blocks: list[np.ndarray] = []
    with wave.open(str(wav), "rb") as f:
        ch = f.getnchannels()
        sr = max(1, f.getframerate())
        win_n = max(16, round(sr * 0.01))
        freqs = np.fft.rfftfreq(win_n, d=1.0 / sr)
        mask = (freqs >= 300.0) & (freqs <= 3400.0)
        if not mask.any():
            mask = np.ones_like(freqs, dtype=bool)
        win = np.hanning(win_n).astype(np.float32)
        norm = float((win * win).sum()) * win_n
        while raw := f.readframes(win_n * 6000):
            x = np.frombuffer(raw, "<i2").reshape(-1, ch).astype(np.float32) / 32768.0
            full = (len(x) // win_n) * win_n
            if full:
                frames = x[:full].reshape(-1, win_n, ch)
                spec = np.fft.rfft(frames * win[None, :, None], axis=1)
                pwr = ((np.abs(spec[:, mask, :]) ** 2).sum(axis=1) * 2.0 / max(1e-12, norm)).max(axis=1)
                blocks.append(10.0 * np.log10(np.maximum(pwr, 1e-10)))
            if full < len(x):
                tail = np.zeros((1, win_n, ch), dtype=np.float32)
                tail[0, :len(x) - full, :] = x[full:]
                spec = np.fft.rfft(tail * win[None, :, None], axis=1)
                pwr = ((np.abs(spec[:, mask, :]) ** 2).sum(axis=1) * 2.0 / max(1e-12, norm)).max(axis=1)
                blocks.append(10.0 * np.log10(np.maximum(pwr, 1e-10)))
    step_s = win_n / sr
    return (np.concatenate(blocks) if blocks else np.empty(0, dtype=np.float32)), step_s


def adaptive_threshold_db(wav: Path, *, fallback_db: float = -40.0) -> float:
    """Bimodal speech-band noise-floor estimator with strict [-50, -28] dBFS clamp.

    Only adapts when dynamic range (P85 - P10) >= 12 dB so continuous fast speech is never over-trimmed.
    """
    levels, _ = _speech_band_db(wav)
    if len(levels) < 20:
        return fallback_db
    p10, p85 = float(np.percentile(levels, 10)), float(np.percentile(levels, 85))
    if p85 - p10 < 12.0:
        return fallback_db
    return round(float(np.clip(p10 + 0.25 * (p85 - p10), -50.0, -28.0)), 2)


def _find_silero_onnx() -> Path | None:
    if env := os.environ.get("REELFORGE_SILERO_ONNX", "").strip():
        p = Path(env)
        return p if p.is_file() else None
    spec = importlib.util.find_spec("faster_whisper")
    if spec and spec.submodule_search_locations:
        for base in spec.submodule_search_locations:
            for name in ("silero_vad_v6.onnx", "silero_vad.onnx"):
                cand = Path(base) / "assets" / name
                if cand.is_file():
                    return cand
    return None


def silences_silero(wav: Path, min_silence_s: float, *, threshold: float = 0.45) -> list[tuple[float, float]]:
    """Optional offline Silero-VAD ONNX silence detector (requires onnxruntime + local ONNX model)."""
    if importlib.util.find_spec("onnxruntime") is None:
        raise RuntimeError("silero VAD requires onnxruntime; use --vad energy or install onnxruntime")
    model_path = _find_silero_onnx()
    if model_path is None:
        raise RuntimeError("no local Silero VAD ONNX model found; set REELFORGE_SILERO_ONNX or use --vad energy")
    import onnxruntime as ort
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    in_names = {i.name for i in sess.get_inputs()}
    with wave.open(str(wav), "rb") as f:
        ch, sr = f.getnchannels(), f.getframerate()
        raw = f.readframes(f.getnframes())
    x = np.frombuffer(raw, "<i2").reshape(-1, ch).astype(np.float32).mean(axis=1) / 32768.0
    step_decim = max(1, round(sr / 16000))
    x16 = x[::step_decim]
    chunk = 512
    quiet = []
    state = np.zeros((2, 1, 128), dtype=np.float32)
    h_st = np.zeros((2, 1, 64), dtype=np.float32)
    c_st = np.zeros((2, 1, 64), dtype=np.float32)
    sr_arr = np.array(16000, dtype=np.int64)
    for off in range(0, len(x16), chunk):
        seg = x16[off:off + chunk]
        if len(seg) < chunk:
            seg = np.pad(seg, (0, chunk - len(seg)))
        inp = {"input": seg[None, :]}
        if "sr" in in_names:
            inp["sr"] = sr_arr
        if "state" in in_names:
            inp["state"] = state
            out = sess.run(None, inp)
            prob, state = float(out[0].ravel()[0]), out[1]
        else:
            inp["h"], inp["c"] = h_st, c_st
            out = sess.run(None, inp)
            prob, h_st, c_st = float(out[0].ravel()[0]), out[1], out[2]
        quiet.append(prob < threshold)
    if not quiet:
        return []
    win_s = chunk / 16000.0
    edges = np.flatnonzero(np.diff(np.r_[False, np.array(quiet, dtype=bool), False].astype(int)))
    return [(a * win_s, b * win_s) for a, b in edges.reshape(-1, 2).tolist() if (b - a) * win_s >= min_silence_s - NEAR]


def silences(wav: Path, threshold_db: float | Literal["auto"], min_silence_s: float, *, speech_band: bool = False) -> list[tuple[float, float]]:
    """(start, end) in seconds of everything that stays below the threshold (RMS, dBFS) for long enough. Of a stereo sound the louder side counts."""
    if threshold_db == "auto":
        threshold_db = adaptive_threshold_db(wav)
        speech_band = True
    if speech_band:
        levels, step_s = _speech_band_db(wav)
        if len(levels) == 0:
            return []
        quiet_mask = levels < float(threshold_db)
        edges = np.flatnonzero(np.diff(np.r_[False, quiet_mask, False].astype(int)))
        return [(a * step_s, b * step_s) for a, b in edges.reshape(-1, 2).tolist() if (b - a) * step_s >= min_silence_s - NEAR]
    quiet, thresh = [], 10 ** (float(threshold_db) / 10)
    with wave.open(str(wav), "rb") as f:
        ch = f.getnchannels()
        sr = max(1, f.getframerate())
        win_n = max(16, round(sr * 0.01))
        while raw := f.readframes(win_n * 6000):
            x = np.frombuffer(raw, "<i2").reshape(-1, ch).astype(np.float32) / 32768
            full = (len(x) // win_n) * win_n
            if full:
                w = x[:full].reshape(-1, win_n, ch)
                quiet.append((w * w).mean(axis=1).max(axis=1) < thresh)
            if full < len(x):
                tail = x[full:]
                quiet.append(np.array([(tail * tail).mean(axis=0).max() < thresh], dtype=bool))
    if not quiet:
        return []
    step_s = win_n / sr
    edges = np.flatnonzero(np.diff(np.r_[False, np.concatenate(quiet), False].astype(int)))
    return [(a * step_s, b * step_s) for a, b in edges.reshape(-1, 2).tolist() if (b - a) * step_s >= min_silence_s - NEAR]


def keep(
    quiet: Iterable[tuple[float, float]],
    frames: int,
    fps: Fraction,
    pad_s: float,
    words: Iterable[Word] = (),
    *,
    pad_start_s: float | None = None,
    pad_end_s: float | None = None,
) -> tuple[list[Run], int]:
    """The frames that stay, and how many silent ones stay only because a word covers them.

    Asymmetric padding protects speech tails (`pad_end_s` after speech ends = start of silence) and
    speech onsets (`pad_start_s` before speech starts = end of silence).
    """
    after_speech = pad_s if pad_end_s is None else pad_end_s
    before_speech = pad_s if pad_start_s is None else pad_start_s
    gone, total = np.zeros(frames, bool), float(frames / fps)
    for a, b in quiet:
        a = a + after_speech if a > 0 else 0.0
        b = b - before_speech if b < total - WINDOW / RATE else total
        if b > a:
            gone[math.ceil(a * fps - NEAR):max(0, math.floor(b * fps + NEAR))] = True
    before = int(gone.sum())
    for w in words:
        f0 = min(max(0, math.floor(w.start_s * fps + NEAR)), frames - 1)
        f1 = min(frames, max(f0 + 1, math.ceil(w.end_s * fps - NEAR)))
        gone[f0:f1] = False
    if gone.all():
        raise ValueError("everything is below the threshold; lower --threshold-db")
    edges, runs, at = np.flatnonzero(np.diff(np.r_[True, gone, True].astype(int))), [], 0
    for a, b in edges.reshape(-1, 2).tolist():
        runs.append(Run(a, b - a, at))
        at += b - a
    return runs, before - int(gone.sum())


def retime(words: Words, runs: list[Run], fps: Fraction) -> Words:
    """Every word moves with the frames it is spoken in. Texts, lengths and captions stay strictly ordered."""
    end = round(float((runs[-1].at + runs[-1].count) / fps), 6)
    starts = [r.first for r in runs]
    last_frame = runs[-1].first + runs[-1].count - 1
    raw_spans: list[tuple[Word, float, float]] = []
    for w in words.words:
        frame = min(max(0, math.floor(w.start_s * fps + NEAR)), last_frame)
        idx = bisect_right(starts, frame) - 1
        if idx < 0 or frame >= runs[idx].first + runs[idx].count:
            raise ValueError(f"word {w.word!r} at frame {frame} is not covered by any kept run")
        r = runs[idx]
        by = float((r.at - r.first) / fps)
        raw_spans.append((w, max(0.0, w.start_s + by), max(0.0, w.end_s + by)))

    eps = 1e-6
    n = len(raw_spans)
    placed: list[list[float]] = []
    prev_end = 0.0
    for i, (_, s, e) in enumerate(raw_spans):
        rem_reserve = (n - 1 - i) * eps
        max_s = max(0.0, round(end - rem_reserve - eps, 6))
        ns = round(min(max(s, prev_end), max_s), 6)
        min_e = round(ns + eps, 6)
        max_e = max(min_e, round(end - rem_reserve, 6))
        ne = round(min(max(e, min_e), max_e), 6)
        if ne <= ns:
            ne = round(ns + eps, 6)
        placed.append([ns, ne])
        prev_end = ne

    # Backward compaction if rounding pushed the last span past `end`
    if placed and placed[-1][1] > end:
        placed[-1][1] = end
        for i in range(n - 1, -1, -1):
            if placed[i][0] >= placed[i][1]:
                placed[i][0] = round(max(0.0, placed[i][1] - eps), 6)
            if i > 0 and placed[i - 1][1] > placed[i][0]:
                placed[i - 1][1] = placed[i][0]

    out = [w.model_copy(update={"start_s": ns, "end_s": ne}) for (w, _, _), (ns, ne) in zip(raw_spans, placed)]
    return Words(timing_source=words.timing_source, text_source=words.text_source, words=tuple(out))


def _cut_sound(source: Path, runs: list[Run], fps: Fraction, out: Path) -> None:
    """The runs of the sound. Every join is counted from the start of the film, so rounding to samples does not add up."""
    def sample(frame: int) -> int:
        return round(frame / fps * RATE)

    with wave.open(str(source), "rb") as f, wave.open(str(out), "wb") as g:
        n, ends = f.getnchannels(), f.getnframes()
        g.setparams((n, 2, RATE, 0, "NONE", ""))
        for i, r in enumerate(runs):
            size = sample(r.at + r.count) - sample(r.at)
            f.setpos(min(sample(r.first), ends))
            x = np.frombuffer(f.readframes(size), "<i2").reshape(-1, n).astype(np.float32)
            x = np.pad(x, ((0, size - len(x)), (0, 0)))
            ramp = np.linspace(0, 1, min(FADE, size), dtype=np.float32)[:, None]
            if r.first > 0:
                x[:len(ramp)] *= ramp
            if i < len(runs) - 1:
                x[size - len(ramp):] *= ramp[::-1]
            g.writeframes(np.rint(x).astype("<i2").tobytes())


def trim(
    video,
    out,
    *,
    words: Words | None = None,
    threshold_db: float | Literal["auto"] = -40,
    min_silence_s: float = 0.5,
    pad_s: float = 0.1,
    pad_start_s: float | None = None,
    pad_end_s: float | None = None,
    vad: Literal["energy", "silero"] = "energy",
) -> dict:
    """Write the trimmed film with everything that belongs to it into the folder out."""
    video, out = Path(video), Path(out)
    if threshold_db != "auto" and not (-100 <= float(threshold_db) < 0):
        raise ValueError("threshold_db has to be 'auto' or from -100 to below 0")
    if not (0 < min_silence_s < math.inf and 0 <= pad_s < math.inf):
        raise ValueError("min_silence_s must be above 0 and pad_s not negative")
    if vad not in ("energy", "silero"):
        raise ValueError("vad must be energy or silero")
    film, sound = out / "film.mp4", out / "audio.wav"
    if video.resolve() in (film.resolve(), (out / "steady.mp4").resolve()):
        raise ValueError("the output would replace the film; choose another folder")
    if not words and (out / "words.json").exists():
        raise ValueError(f"{out.name} holds words.json of another run, which would not fit this film; give --words, or choose another folder")
    info = probe(video)
    if not info["channels"]:
        raise ValueError("the film has no sound, so there is no silence to find")
    out.mkdir(parents=True, exist_ok=True)
    source, info = _steady(video, info, out)
    fps, frames = Fraction(info["fps"]), info["frames"]
    length = float(frames / fps)
    if words and (late := next((w for w in words.words if w.start_s >= length - NEAR or w.end_s > length + Encoder.AUDIO_TOLERANCE_S), None)):
        raise ValueError(f"the word {late.word!r} ends at {late.end_s:g} s, the film at {length:.2f} s; these are the words of another film")
    eff_thresh: float | str = threshold_db
    with tempfile.TemporaryDirectory(dir=out) as t:
        whole = Path(t) / "whole.wav"
        run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:a:0", "-af", "aresample=async=1:first_pts=0,aformat=channel_layouts=mono|stereo,apad",
             "-t", f"{length:.6f}", "-ar", str(RATE), "-c:a", "pcm_s16le", str(whole)])
        if vad == "silero":
            quiet = silences_silero(whole, min_silence_s)
            eff_thresh = "silero"
        else:
            if threshold_db == "auto":
                eff_thresh = adaptive_threshold_db(whole)
                quiet = silences(whole, eff_thresh, min_silence_s, speech_band=True)
            else:
                quiet = silences(whole, float(threshold_db), min_silence_s)
        runs, spared = keep(quiet, frames, fps, pad_s, words.words if words else (), pad_start_s=pad_start_s, pad_end_s=pad_end_s)
        _cut_sound(whole, runs, fps, sound)
    total, (w, h) = sum(r.count for r in runs), (info["width"] // 2 * 2, info["height"] // 2 * 2)
    with Encoder(film, w, h, fps, audio=sound, frames=total) as enc:
        for r in runs:
            for f in decode(source, w, h, start=r.first, count=r.count, fit="cover"):
                enc.write(f.tobytes())
    if (got := probe(film)["frames"]) != total:
        film.unlink()
        raise RuntimeError(f"the trimmed film has {got} frames, expected {total}")
    files, notes = ["film.mp4", "audio.wav"], []
    if words:
        atomic_write_json(out / "words.json", retime(words, runs, fps).model_dump(mode="json"))
        files.append("words.json")
    if fps.denominator == 1 and fps <= 60:
        cuts = tuple(Cut(id=f"part-{i:03d}", first=r.at, last=r.at + r.count - 1, source=source, trim=r.first) for i, r in enumerate(runs, 1))
        atomic_write_json(out / "timeline.json", Timeline(width=w, height=h, fps=int(fps), total_frames=total, cuts=cuts, audio=sound).model_dump(mode="json"))
        files.append("timeline.json")
    else:
        notes.append(f"no timeline.json: a timeline needs a whole frame rate up to 60, the film has {float(fps):.3f}")
    if source != video:
        notes.append("steady.mp4 is the film with a constant frame rate and upright pixels; timeline.json uses it")
    if spared:
        notes.append(f"{float(spared / fps):.2f} s below the threshold were kept, because words.json has a word there")
    r = {"source": video.name, "fps": info["fps"], "frames_before": frames, "frames": total, "removed_s": round(float((frames - total) / fps), 3),
         "settings": {"threshold_db": eff_thresh, "vad": vad, "min_silence_s": min_silence_s, "pad_s": pad_s,
                      "pad_start_s": pad_s if pad_start_s is None else pad_start_s, "pad_end_s": pad_s if pad_end_s is None else pad_end_s},
         "words": len(words.words) if words else 0, "sound_minus_picture_s": round(audio_seconds(film) - float(total / fps), 4),
         "kept": [{"first": r.first, "last": r.first + r.count - 1, "at": r.at} for r in runs], "files": files, "notes": notes}
    atomic_write_json(out / "trim_report.json", r)
    return r


def _parse_threshold(val: str) -> float | Literal["auto"]:
    return "auto" if val.strip().lower() == "auto" else float(val)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge trim-silence", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="folder for the results")
    ap.add_argument("--words", type=Path, help="words.json of the film; its times are moved along with the cuts")
    ap.add_argument("--threshold-db", type=_parse_threshold, default=-40, help="RMS dBFS threshold, or 'auto' for 300-3400Hz bimodal noise-floor estimation")
    ap.add_argument("--vad", choices=("energy", "silero"), default="energy", help="energy (default, offline) or silero (optional local ONNX)")
    ap.add_argument("--min-silence", type=float, default=0.5, metavar="SECONDS", help="shorter pauses stay")
    ap.add_argument("--pad", type=float, default=0.1, metavar="SECONDS", help="symmetric silence padding next to speech")
    ap.add_argument("--pad-start", type=float, default=None, metavar="SECONDS", help="asymmetric padding before speech onset (e.g. 0.08)")
    ap.add_argument("--pad-end", type=float, default=None, metavar="SECONDS", help="asymmetric padding after speech tail (e.g. 0.12)")
    a = ap.parse_args(argv)
    try:
        if a.words and a.words.resolve() == (a.out / "words.json").resolve():
            raise ValueError("the output would replace words.json; choose another folder")
        words = Words.model_validate_json(a.words.read_bytes()) if a.words else None
        r = trim(a.video, a.out, words=words, threshold_db=a.threshold_db, min_silence_s=a.min_silence,
                 pad_s=a.pad, pad_start_s=a.pad_start, pad_end_s=a.pad_end, vad=a.vad)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
