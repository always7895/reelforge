"""Short-form groove rhythm, beat-snap alignment, and strict 1.00x playback speed QA gate.

  reelforge shorts-rhythm VIDEO.mp4 [--timeline TIMELINE.json] [--profile shorts_social] [--json]

Reuses `reelforge.clip.beatsync` (pure NumPy, zero librosa dependency) to verify:
  - Beat entry delay <= 0.50 s (scroll-stop opening hook has immediate groove).
  - Effective BPM and beat confidence (catches beatless / slow ambient beds on shorts).
  - Cut-to-beat alignment: median error <= 45 ms and cumulative drift <= 2 frames.
  - Strict 1.00x shot speed verification (`speed >= 0.98`) unless `allow_slowmo: true` is declared.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from reelforge.clip.beatsync import Beats, find_beats
from reelforge.media import is_media, probe
from reelforge.qa.structure_gate import detect_cuts

RHYTHM_PROFILES: dict[str, dict[str, float]] = {
    "shorts_social": {
        "max_entry_delay_s": 0.50,
        "min_bpm": 85.0,
        "max_bpm": 175.0,
        "min_confidence": 0.22,
        "max_median_err_ms": 45.0,
        "max_drift_frames": 2.0,
        "min_speed": 0.98,
    },
    "documentary_interview": {
        "max_entry_delay_s": 2.00,
        "min_bpm": 60.0,
        "max_bpm": 180.0,
        "min_confidence": 0.12,
        "max_median_err_ms": 90.0,
        "max_drift_frames": 4.0,
        "min_speed": 0.98,
    },
    "broadcast_ebu": {
        "max_entry_delay_s": 1.50,
        "min_bpm": 60.0,
        "max_bpm": 180.0,
        "min_confidence": 0.15,
        "max_median_err_ms": 75.0,
        "max_drift_frames": 3.0,
        "min_speed": 0.98,
    },
}


def check_cut_beat_alignment(
    cut_times_s: Sequence[float],
    beats_s: Sequence[float],
    *,
    fps: float = 24.0,
    max_median_err_ms: float = 45.0,
    max_drift_frames: float = 2.0,
) -> dict[str, Any]:
    """Measure cut-to-nearest-beat median error (ms) and signed cumulative drift (frames)."""
    inner_cuts = [float(t) for t in cut_times_s if float(t) > 1e-4]
    if not inner_cuts or not beats_s:
        return {
            "cuts_checked": len(inner_cuts),
            "median_err_ms": 0.0,
            "max_err_ms": 0.0,
            "cumulative_drift_frames": 0.0,
            "fails": [],
        }
    beat_arr = np.asarray(sorted(float(b) for b in beats_s), dtype=np.float64)
    signed_errs_s: list[float] = []
    abs_errs_ms: list[float] = []
    for ct in inner_cuts:
        idx = int(np.argmin(np.abs(beat_arr - ct)))
        diff = ct - float(beat_arr[idx])
        signed_errs_s.append(diff)
        abs_errs_ms.append(abs(diff) * 1000.0)

    med_ms = float(np.median(abs_errs_ms))
    max_ms = float(np.max(abs_errs_ms))
    # Drift measured as shift between early-half median signed offset and late-half median signed offset
    if len(signed_errs_s) >= 2:
        mid = len(signed_errs_s) // 2
        drift_s = abs(float(np.median(signed_errs_s[mid:])) - float(np.median(signed_errs_s[:mid])))
    else:
        drift_s = abs(signed_errs_s[0])
    drift_frames = drift_s * float(fps)

    fails: list[str] = []
    if med_ms > max_median_err_ms:
        fails.append(f"CUT_OFF_BEAT_MEDIAN: median cut-to-beat error {med_ms:.1f} ms exceeds {max_median_err_ms:.1f} ms")
    if drift_frames > max_drift_frames:
        fails.append(f"CUT_BEAT_DRIFT: cumulative cut drift {drift_frames:.2f} frames exceeds {max_drift_frames:.2f} frames")
    return {
        "cuts_checked": len(inner_cuts),
        "median_err_ms": round(med_ms, 2),
        "max_err_ms": round(max_ms, 2),
        "cumulative_drift_frames": round(drift_frames, 3),
        "fails": fails,
    }


def check_timeline_speeds(timeline_data: dict[str, Any], *, min_speed: float = 0.98) -> dict[str, Any]:
    """Verify every shot in timeline.json runs at >= min_speed (1.00x) unless allow_slowmo is True."""
    cuts = timeline_data.get("cuts") or timeline_data.get("shots") or []
    violations: list[dict[str, Any]] = []
    checked = 0
    for idx, c in enumerate(cuts):
        if not isinstance(c, dict):
            continue
        checked += 1
        allow = bool(c.get("allow_slowmo", False))
        speed = c.get("speed")
        if speed is None and c.get("source_frames") and c.get("first") is not None and c.get("last") is not None:
            out_f = int(c["last"]) - int(c["first"]) + 1
            if out_f > 0:
                speed = float(c["source_frames"]) / float(out_f)
        eff_speed = 1.0 if speed is None else float(speed)
        if not allow and eff_speed < min_speed:
            violations.append({
                "id": str(c.get("id", f"cut_{idx}")),
                "speed": round(eff_speed, 4),
                "min_speed": min_speed,
            })
    fails = [
        f"UNINTENDED_SLOWMO: cut {v['id']!r} speed {v['speed']:.3f}x < {min_speed:.2f}x (set allow_slowmo=true if intentional)"
        for v in violations
    ]
    return {"cuts_checked": checked, "violations": violations, "fails": fails}


def run_gate(
    video_path: Path | str,
    *,
    timeline_path: Path | str | None = None,
    profile: str = "shorts_social",
    beats_override: Beats | None = None,
    cut_times_override: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Run short-form rhythm, groove, beat-sync, and 1.00x speed audit on a video file."""
    if profile not in RHYTHM_PROFILES:
        raise ValueError(f"unknown rhythm profile {profile!r}; choose {', '.join(RHYTHM_PROFILES)}")
    vid = Path(video_path)
    if not vid.is_file() or not is_media(vid):
        raise ValueError(f"video file missing or not valid media: {vid}")
    cfg = RHYTHM_PROFILES[profile]
    info = probe(vid)
    num, den = map(int, info["fps"].split("/"))
    fps = num / den

    fails: list[str] = []
    warnings: list[str] = []
    beats_obj: Beats | None = beats_override
    if beats_obj is None:
        if int(info.get("channels", 0)) <= 0:
            return {
                "video": vid.name,
                "profile": profile,
                "verdict": "FAIL",
                "fails": ["NO_AUDIO_TRACK: cannot verify groove or beat-sync without audio stream"],
                "warnings": [],
            }
        try:
            beats_obj = find_beats(vid)
        except ValueError as e:
            return {
                "video": vid.name,
                "profile": profile,
                "verdict": "FAIL",
                "fails": [f"FLAT_OR_BEATLESS_AUDIO: {e}"],
                "warnings": [],
            }

    entry_delay_s = float(beats_obj.beats[0]) if beats_obj.beats else float("inf")
    if entry_delay_s > cfg["max_entry_delay_s"]:
        fails.append(f"LATE_BEAT_ENTRY: first beat at {entry_delay_s:.2f}s exceeds {cfg['max_entry_delay_s']:.2f}s")
    if beats_obj.confidence < cfg["min_confidence"]:
        fails.append(f"LOW_BEAT_CONFIDENCE: pulse confidence {beats_obj.confidence:.3f} below {cfg['min_confidence']:.2f}")
    if beats_obj.bpm < cfg["min_bpm"] or beats_obj.bpm > cfg["max_bpm"]:
        fails.append(f"BPM_OUT_OF_BAND: effective BPM {beats_obj.bpm:.1f} outside [{cfg['min_bpm']:.0f}, {cfg['max_bpm']:.0f}]")

    speed_report: dict[str, Any] = {"cuts_checked": 0, "violations": [], "fails": []}
    cut_times: list[float] = []
    if cut_times_override is not None:
        cut_times = [float(t) for t in cut_times_override]
    elif timeline_path is not None:
        tl_data = json.loads(Path(timeline_path).read_text(encoding="utf-8"))
        speed_report = check_timeline_speeds(tl_data, min_speed=cfg["min_speed"])
        fails.extend(speed_report["fails"])
        tl_fps = float(tl_data.get("fps") or fps)
        cuts = tl_data.get("cuts") or []
        cut_times = [float(c["first"]) / tl_fps for c in cuts if isinstance(c, dict) and c.get("first", 0) > 0]
    else:
        detected = detect_cuts(vid, info)
        cut_times = [float(f) / fps for f in detected if f > 0]

    align = check_cut_beat_alignment(
        cut_times,
        beats_obj.beats,
        fps=fps,
        max_median_err_ms=cfg["max_median_err_ms"],
        max_drift_frames=cfg["max_drift_frames"],
    )
    fails.extend(align["fails"])

    return {
        "video": vid.name,
        "profile": profile,
        "bpm": beats_obj.bpm,
        "beat_confidence": beats_obj.confidence,
        "entry_delay_s": round(entry_delay_s, 4),
        "beats_count": len(beats_obj.beats),
        "alignment": align,
        "speed_check": speed_report,
        "fails": fails,
        "warnings": warnings,
        "verdict": "FAIL" if fails else "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge shorts-rhythm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--timeline", type=Path, default=None)
    ap.add_argument("--profile", default="shorts_social", choices=tuple(RHYTHM_PROFILES))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = run_gate(a.video, timeline_path=a.timeline, profile=a.profile)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
