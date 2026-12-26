"""What the first seconds of a finished film show and say: codes that an editor can act on.

  reelforge hook-gate FILM.mp4 [--timeline TIMELINE.json] [--words words.json] [--json]

HOOK_BLACK       FAIL  a black frame in the first 3 s
HOOK_TEXT_LATE   WARN  the first card can be read later than 0.5 s
HOOK_VOICE_LATE  WARN  the first word is spoken later than 0.5 s; not measured when the word times are only estimated
HOOK_TEXT_DENSE  WARN  more text than one can read while it is on screen, counted apart for Chinese and for Latin script
HOOK_SILENT      WARN  the first second is silent

UNVERIFIED: the limits of the warnings are editorial starting points. None was fitted to platform data, and no result here predicts views.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from pydantic import Field

from reelforge.audio.words import SINGLE, Words, join
from reelforge.backends.base import Strict
from reelforge.media import decode, probe, run, tool
from reelforge.post.master_assembler import Timeline, captions

from .structure_gate import FORECAST
from .vqa_gate import SMALL, Thresholds, active_crop_bounds, black_frames


class HookPolicy(Strict):
    black_s: float = Field(default=3.0, gt=0)
    max_text_s: float = Field(default=0.5, ge=0)
    max_voice_s: float = Field(default=0.5, ge=0)
    max_cjk_per_s: float = Field(default=9.0, gt=0)     # characters
    max_latin_per_s: float = Field(default=4.0, gt=0)   # words
    silent_s: float = Field(default=1.0, gt=0)
    silent_db: float = -50.0                            # loudest 50 ms


def density(text: str, seconds: float) -> dict[str, float]:
    """Reading speed that a text asks for. Mixed text is judged by each script on its own."""
    latin = re.findall(r"[^\W_]+(?:['’.-][^\W_]+)*", SINGLE.sub(" ", text))
    return {"cjk_per_s": round(len(SINGLE.findall(text)) / seconds, 2), "latin_per_s": round(len(latin) / seconds, 2)}


def run_gate(video, timeline: Timeline | None = None, words: Path | None = None, policy: HookPolicy | None = None, *, _bus: dict | None = None) -> dict:
    p, info, t = policy or HookPolicy(), (_bus["info"] if _bus and "info" in _bus else probe(video)), Thresholds()
    num, den = map(int, info["fps"].split("/"))
    fps = num / den
    if _bus is not None and "hook_black" in _bus and _bus.get("hook_black_s") == p.black_s:
        hook_blacks = list(_bus["hook_black"])
    else:
        size = SMALL if info["width"] <= info["height"] else SMALL[::-1]
        gray = list(decode(video, *size, gray=True, count=min(info["frames"], round(p.black_s * fps))))
        crop_y = active_crop_bounds(size[0], size[1], timeline)
        if crop_y is not None:
            cy0, cy1 = crop_y
            gray = [f[cy0:cy1] for f in gray]
        hook_blacks = black_frames(gray, t.black_mean, t.black_p99)
    r, fails, warnings, unmeasured = {"black": hook_blacks}, [], [], []
    if r["black"]:
        fails.append(f"HOOK_BLACK: black frames {r['black'][:10]} in the first {p.black_s:g} s")

    texts = [(c, f"{join(w.word for w in ws) or c.text} {c.second_line}".strip()) for card in timeline.cards for c, ws in captions(card, timeline.fps)] if timeline else []
    if texts:
        r["text_s"] = round(min(c.settled for c, _ in texts) / fps, 3)
        if r["text_s"] > p.max_text_s:
            warnings.append(f"HOOK_TEXT_LATE: the first text stands at {r['text_s']:g} s, {p.max_text_s:g} s is the limit")
        r["density"] = [{"text": x} | density(x, (c.last - c.first + 1) / fps) for c, x in texts if c.first < p.black_s * fps]
        warnings += [f"HOOK_TEXT_DENSE: {d['text']!r} asks for {d[k]:g} {unit} per second, {limit:g} is the limit" for d in r["density"]
                     for k, unit, limit in (("cjk_per_s", "characters", p.max_cjk_per_s), ("latin_per_s", "words", p.max_latin_per_s)) if d[k] > limit]
    else:
        unmeasured.append("HOOK_TEXT_LATE, HOOK_TEXT_DENSE: need a timeline with cards")

    words = words or next((c.words for c in timeline.cards if c.words), None) if timeline else words
    spoken = Words.model_validate_json(Path(words).read_bytes()) if words else None
    if not spoken:
        unmeasured.append("HOOK_VOICE_LATE: needs words.json")
    elif spoken.timing_source == "script_estimated":
        unmeasured.append("HOOK_VOICE_LATE: the word times are estimated from the script")
    else:
        r["voice_s"] = spoken.words[0].start_s
        if r["voice_s"] > p.max_voice_s:
            warnings.append(f"HOOK_VOICE_LATE: the first word comes at {r['voice_s']:g} s, {p.max_voice_s:g} s is the limit")

    level = -np.inf
    if info["channels"]:
        raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:a:0", "-t", f"{p.silent_s:g}", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]).stdout
        x = np.frombuffer(raw, "<f4").astype(np.float64)
        level = 10 * np.log10(max([1e-12, *(np.mean(x[i:i + 800] ** 2) for i in range(0, len(x), 800))]))
    r["opening_db"] = round(float(level), 1) if np.isfinite(level) else None
    if level < p.silent_db:
        warnings.append(f"HOOK_SILENT: nothing is heard in the first {p.silent_s:g} s")
    return r | {"fails": fails, "warnings": warnings, "unmeasured": unmeasured, "verdict": "FAIL" if fails else "PASS", "limits": "UNVERIFIED", "forecast": dict(FORECAST)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge hook-gate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--timeline", type=Path)
    ap.add_argument("--words", type=Path, help="default: the words of the captions in the timeline")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = run_gate(a.video, Timeline.model_validate_json(a.timeline.read_bytes()) if a.timeline else None, a.words)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else
          "\n".join([r["verdict"], *r["fails"], *(f"warning: {x}" for x in r["warnings"]), *(f"not measured: {x}" for x in r["unmeasured"]), "limits of the warnings: UNVERIFIED"]))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
