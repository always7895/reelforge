"""Anti-toy-quality 6-axis visual excellence gate (0-100, hard pass >= 85).

  reelforge benchmark-style --list [--json]
  reelforge benchmark-style --style <id> [--video <path> | --images <dir>] [--metadata <json>] [--json]

Evaluates any video file, image directory, or frame sequence across 6 objective axes:
  1. dynamic_range_rolloff       (22%) - rejects flat washed-out grey / blown-out toy frames
  2. micro_contrast_sharpness    (18%) - rejects blurry smooth-plastic low-detail renders
  3. shot_diversity_anti_repeat  (20%) - rejects repeated filler shots & stagnant monotony
  4. pacing_transition_variety   (16%) - enforces rhythmic pacing & distinct visual transitions
  5. typography_breathing_space  (12%) - rewards clean negative space & penalizes cheap boxed clutter
  6. opening_impact_av_sync      (12%) - checks opening motion hook, non-black frame 0, and audio sync

Any overall score < 85.0 or any hard defect yields verdict `FAIL_TOY_QUALITY` with concrete
per-axis remediation actions forcing iterative refinement until craft parity is reached.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from reelforge.benchmark.style_benchmarks import (
    StyleBenchmark,
    benchmark_summary,
    get_style_benchmark,
    list_style_benchmarks,
)
from reelforge.media import tool

EXCELLENCE_PASS_SCORE = 85.0
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_AXIS_WEIGHTS: dict[str, float] = {
    "dynamic_range_rolloff": 0.22,
    "micro_contrast_sharpness": 0.18,
    "shot_diversity_anti_repeat": 0.20,
    "pacing_transition_variety": 0.16,
    "typography_breathing_space": 0.12,
    "opening_impact_av_sync": 0.12,
}


@dataclass(frozen=True)
class AxisResult:
    """Objective score and measured diagnostics for one of the 6 excellence axes."""

    axis: str
    weight: float
    score: float
    passed: bool
    metrics: dict[str, Any]
    defects: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "weight": self.weight,
            "score": round(self.score, 2),
            "passed": self.passed,
            "metrics": dict(self.metrics),
            "defects": list(self.defects),
        }


@dataclass(frozen=True)
class ExcellenceReport:
    """Complete 6-axis anti-toy-quality visual excellence report."""

    style_id: str
    source: str
    input_kind: str
    overall_score: float
    pass_threshold: float
    verdict: str
    axes: tuple[AxisResult, ...]
    hard_defects: tuple[str, ...]
    fixes: tuple[dict[str, str], ...]
    benchmark_refs: tuple[str, ...]
    forecast: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "style_id": self.style_id,
            "source": self.source,
            "input_kind": self.input_kind,
            "overall_score": round(self.overall_score, 2),
            "pass_threshold": self.pass_threshold,
            "verdict": self.verdict,
            "axes": [a.to_dict() for a in self.axes],
            "hard_defects": list(self.hard_defects),
            "fixes": [dict(f) for f in self.fixes],
            "benchmark_refs": list(self.benchmark_refs),
            "forecast": dict(self.forecast),
        }


def _clamp(val: float, lo: float = 0.0, hi: float = 100.0) -> float:
    return float(max(lo, min(hi, val)))


def _resize_work(frame_bgr: np.ndarray, target_w: int = 360) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("empty frame dimensions")
    if w == target_w:
        return frame_bgr
    scale = target_w / float(w)
    nh = max(16, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(frame_bgr, (target_w, nh), interpolation=interp)


def _sample_video(video_path: Path, max_samples: int = 72) -> tuple[list[np.ndarray], list[float], list[np.ndarray], list[float], float, float]:
    """Read uniform body frames and dense opening (0..2.0s) frames from a local video file."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 24.0
        total_hint = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        raw_frames: list[tuple[int, np.ndarray]] = []
        # Fast sequential read with stride to stay memory-bounded & accurate even when container metadata lies
        stride = max(1, total_hint // max(max_samples, 1)) if total_hint > max_samples * 2 else 1
        opening_limit = int(math.ceil(fps * 2.1))
        opening_frames: list[np.ndarray] = []
        opening_times: list[float] = []
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if idx <= opening_limit and len(opening_frames) < 52:
                opening_frames.append(_resize_work(frame))
                opening_times.append(idx / fps)
            if idx % stride == 0:
                raw_frames.append((idx, _resize_work(frame)))
            idx += 1
        if idx == 0 or not raw_frames:
            raise ValueError(f"video contains zero readable frames: {video_path}")
        duration_s = idx / fps
        if len(raw_frames) > max_samples:
            picks = np.linspace(0, len(raw_frames) - 1, max_samples, dtype=int)
            raw_frames = [raw_frames[i] for i in picks]
        body_frames = [f for _, f in raw_frames]
        body_times = [i / fps for i, _ in raw_frames]
        return body_frames, body_times, opening_frames, opening_times, fps, duration_s
    finally:
        cap.release()


def _load_images(source: Path | Sequence[Path] | Sequence[np.ndarray]) -> tuple[list[np.ndarray], str]:
    """Load an image directory, path sequence, or in-memory BGR array sequence."""
    frames: list[np.ndarray] = []
    label = "in_memory_frames"
    if isinstance(source, Path):
        if source.is_dir():
            paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in _IMAGE_EXTS)
            if not paths:
                raise ValueError(f"no readable images found in directory: {source}")
            label = str(source)
            for p in paths:
                im = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if im is not None:
                    frames.append(_resize_work(im))
        elif source.is_file() and source.suffix.lower() in _IMAGE_EXTS:
            im = cv2.imread(str(source), cv2.IMREAD_COLOR)
            if im is None:
                raise ValueError(f"cannot read image: {source}")
            frames.append(_resize_work(im))
            label = str(source)
        else:
            raise ValueError(f"unsupported path for image loading: {source}")
    else:
        for item in source:
            if isinstance(item, np.ndarray):
                if item.ndim == 2:
                    item = cv2.cvtColor(item, cv2.COLOR_GRAY2BGR)
                frames.append(_resize_work(item))
            else:
                p = Path(item)
                im = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if im is not None:
                    frames.append(_resize_work(im))
        if frames and not isinstance(source[0], np.ndarray):
            label = f"{len(frames)} images"
    if not frames:
        raise ValueError("no valid frames loaded for visual excellence evaluation")
    return frames, label


def _probe_audio_opening(video_path: Path) -> dict[str, Any]:
    """Best-effort audio presence and loudness probe via ffmpeg (never crashes on silent videos)."""
    ffmpeg = tool("ffmpeg")
    if not ffmpeg:
        return {"has_audio": False, "probe": "ffmpeg_unavailable"}
    cmd = [
        ffmpeg, "-v", "info", "-nostdin", "-i", str(video_path),
        "-t", "6", "-af", "ebur128=peak=true", "-f", "null", "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=12, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return {"has_audio": False, "probe": "timeout"}
    stderr = proc.stderr or ""
    if "Audio:" not in stderr:
        return {"has_audio": False, "probe": "silent_video"}
    lufs: float | None = None
    for line in stderr.splitlines():
        if "I:" in line and "LUFS" in line:
            parts = line.split("I:", 1)[1].strip().split()
            try:
                lufs = float(parts[0])
            except (ValueError, IndexError):
                pass
    return {"has_audio": True, "integrated_lufs": lufs, "probe": "ok"}


def _eval_dynamic_range(frames: list[np.ndarray], bench: StyleBenchmark) -> tuple[AxisResult, list[dict[str, str]]]:
    spans: list[float] = []
    p05s: list[float] = []
    clip_hi: list[float] = []
    sat_p80s: list[float] = []
    for f in frames:
        rgb = f[:, :, ::-1].astype(np.float32)
        y = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
        p02, p05, p98 = np.percentile(y, [2.0, 5.0, 98.0])
        spans.append(float(p98 - p02))
        p05s.append(float(p05))
        clip_hi.append(float(np.mean(y >= 252.0)))
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        sat_p80s.append(float(np.percentile(hsv[:, :, 1], 80.0)))

    med_span = float(np.median(spans))
    med_p05 = float(np.median(p05s))
    med_clip = float(np.median(clip_hi))
    med_sat = float(np.median(sat_p80s))
    target_span = bench.thresholds.min_dynamic_range_luma

    span_ratio = med_span / max(target_span, 1.0)
    span_score = _clamp(span_ratio * 92.0 + (8.0 if span_ratio >= 1.1 else 0.0))
    # Penalize washed-out black floor (p05 > 65 looks foggy/grey)
    black_pen = max(0.0, (med_p05 - 58.0) * 0.85)
    # Penalize severe highlight clipping (> 8% pixels blown out)
    clip_pen = max(0.0, (med_clip - 0.06) * 240.0)
    # Penalize completely desaturated greyscale toy renders unless intentional monochrome
    sat_pen = max(0.0, (28.0 - med_sat) * 0.9)
    score = _clamp(span_score - black_pen - clip_pen - sat_pen)

    defects: list[str] = []
    fixes: list[dict[str, str]] = []
    if med_span < target_span * 0.82 or score < 70.0:
        defects.append("FLAT_TOY_DYNAMIC_RANGE")
        fixes.append({
            "axis": "dynamic_range_rolloff",
            "defect": "FLAT_TOY_DYNAMIC_RANGE",
            "current": f"luma_span={med_span:.1f}, p05={med_p05:.1f}, sat_p80={med_sat:.1f}",
            "target": f"luma_span>={target_span:.1f}, p05<=55, clip_hi<=0.06",
            "action": f"Increase key-to-fill lighting contrast ({bench.lighting_profile['key_to_fill_ratio']}), anchor shadow floor, and apply filmic AgX highlight rolloff.",
        })
    elif med_clip > 0.14:
        defects.append("BLOWN_HIGHLIGHT_ROLLOFF")
        fixes.append({
            "axis": "dynamic_range_rolloff",
            "defect": "BLOWN_HIGHLIGHT_ROLLOFF",
            "current": f"clipped_highlight_ratio={med_clip:.3f}",
            "target": "<=0.06",
            "action": "Lower key light exposure or switch Cycles/grade color management to AgX with gentle highlight compression.",
        })

    return (
        AxisResult(
            axis="dynamic_range_rolloff",
            weight=_AXIS_WEIGHTS["dynamic_range_rolloff"],
            score=score,
            passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
            metrics={
                "median_luma_span_p98_p02": round(med_span, 2),
                "target_min_luma_span": target_span,
                "median_shadow_p05": round(med_p05, 2),
                "median_highlight_clip_ratio": round(med_clip, 4),
                "median_saturation_p80": round(med_sat, 2),
            },
            defects=tuple(defects),
        ),
        fixes,
    )


def _eval_micro_contrast(frames: list[np.ndarray], bench: StyleBenchmark) -> tuple[AxisResult, list[dict[str, str]]]:
    lap_stds: list[float] = []
    local_stds: list[float] = []
    hf_stds: list[float] = []
    edge_p95s: list[float] = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
        lap_stds.append(float(np.std(lap)))
        blur_med = cv2.GaussianBlur(gray, (9, 9), 0)
        local_stds.append(float(np.std(gray - blur_med)))
        blur_fine = cv2.GaussianBlur(gray, (3, 3), 0)
        hf_stds.append(float(np.std(gray - blur_fine)))
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        edge_p95s.append(float(np.percentile(np.hypot(gx, gy), 95.0)))

    med_lap = float(np.median(lap_stds))
    med_local = float(np.median(local_stds))
    med_hf = float(np.median(hf_stds))
    med_edge_p95 = float(np.median(edge_p95s))
    acuity_ratio = med_hf / max(med_local, 1.0)

    combined = 0.65 * med_lap + 1.35 * med_local
    target = bench.thresholds.min_micro_contrast
    ratio = combined / max(target, 1.0)
    score = _clamp(ratio * 88.0 + (12.0 if ratio >= 1.15 else 0.0))

    defects: list[str] = []
    fixes: list[dict[str, str]] = []
    if combined < target * 0.80 or score < 70.0:
        defects.append("LOW_MICRO_CONTRAST")
        fixes.append({
            "axis": "micro_contrast_sharpness",
            "defect": "LOW_MICRO_CONTRAST",
            "current": f"micro_contrast={combined:.2f} (lap_std={med_lap:.2f}, local_std={med_local:.2f})",
            "target": f">={target:.1f}",
            "action": "Eliminate smooth plastic flat shading; add PBR surface roughness/normal micro-detail, crisp specular rim lighting, and optical focus acuity.",
        })

    # Anti-blur / anti-denoiser-smear high-frequency acuity check (blocks soft/smeared renders from scoring 95+)
    soft_blur = (med_hf < 3.4) or (acuity_ratio < 0.30 and med_hf < 5.5) or (med_edge_p95 < 32.0)
    if soft_blur:
        hf_pen = max(0.0, (3.4 - med_hf) * 10.0) + max(0.0, (0.30 - acuity_ratio) * 60.0)
        score = _clamp(min(score, 64.0) - hf_pen)
        defects.append("SOFT_BLUR_DETAIL")
        fixes.append({
            "axis": "micro_contrast_sharpness",
            "defect": "SOFT_BLUR_DETAIL",
            "current": f"hf_detail_std={med_hf:.2f}, acuity_ratio={acuity_ratio:.3f}, edge_p95={med_edge_p95:.1f}",
            "target": "hf_detail_std>=3.4, acuity_ratio>=0.30, edge_p95>=32.0",
            "action": (
                "Tighten Cycles pixel filter_width to 1.0 (Blackman-Harris), raise Cycles samples (>=128) "
                "to prevent OIDN denoiser smearing, and apply restrained high-frequency detail sharpening."
            ),
        })

    return (
        AxisResult(
            axis="micro_contrast_sharpness",
            weight=_AXIS_WEIGHTS["micro_contrast_sharpness"],
            score=score,
            passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
            metrics={
                "micro_contrast_index": round(combined, 2),
                "target_min_micro_contrast": target,
                "median_laplacian_std": round(med_lap, 2),
                "median_local_detail_std": round(med_local, 2),
                "median_hf_detail_std": round(med_hf, 2),
                "hf_acuity_ratio": round(acuity_ratio, 3),
                "median_edge_grad_p95": round(med_edge_p95, 2),
            },
            defects=tuple(defects),
        ),
        fixes,
    )


def _frame_signature(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [8, 4, 4], [0, 180, 0, 256, 0, 256]).flatten().astype(np.float32)
    norm = float(np.linalg.norm(hist))
    if norm > 1e-6:
        hist /= norm
    tiny = cv2.resize(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY), (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32)
    return hist, tiny


def _eval_shot_diversity(
    frames: list[np.ndarray],
    bench: StyleBenchmark,
    duration_s: float,
    input_kind: str,
) -> tuple[AxisResult, list[dict[str, str]]]:
    sigs = [_frame_signature(f) for f in frames]
    clusters: list[tuple[np.ndarray, np.ndarray, int]] = []
    for h, t in sigs:
        placed = False
        for ci, (ch, ct, cnt) in enumerate(clusters):
            cos = float(np.dot(h, ch))
            mad = float(np.mean(np.abs(t - ct)))
            if cos >= 0.965 and mad <= 8.5:
                clusters[ci] = (ch, ct, cnt + 1)
                placed = True
                break
        if not placed:
            clusters.append((h, t, 1))

    n = len(frames)
    dominant_cnt = max(c[2] for c in clusters)
    repeat_ratio = dominant_cnt / float(max(n, 1))
    unique_clusters = len(clusters)

    # Check frozen / stagnant consecutive frames (MAD < 0.75)
    consec_mads = [float(np.mean(np.abs(sigs[i][1] - sigs[i - 1][1]))) for i in range(1, n)]
    stagnant_ratio = float(np.mean([m < 0.75 for m in consec_mads])) if consec_mads else 0.0

    # Short single-shot showcase clips (<= 5s) are naturally 1 cohesive camera move; judge motion progression instead of forcing fake cuts
    is_short_hero = input_kind == "video" and duration_s <= 5.2
    is_single_image = input_kind == "image_set" and n == 1
    max_repeat = 0.85 if is_short_hero else bench.thresholds.max_repeat_shot_ratio

    defects: list[str] = []
    fixes: list[dict[str, str]] = []
    if is_single_image:
        score = 86.0
    elif is_short_hero:
        # Must actually have camera/light progression, not a frozen still picture
        if stagnant_ratio > 0.65:
            score = _clamp(40.0 * (1.0 - stagnant_ratio))
            defects.append("FROZEN_OR_STAGNANT_HERO")
            fixes.append({
                "axis": "shot_diversity_anti_repeat",
                "defect": "FROZEN_OR_STAGNANT_HERO",
                "current": f"stagnant_frame_ratio={stagnant_ratio:.2f}",
                "target": "<=0.25",
                "action": "Animate camera orbit/push, volumetric light sweep, or physical fluid/particle motion across the clip.",
            })
        else:
            score = _clamp(92.0 - stagnant_ratio * 35.0 + min(8.0, unique_clusters * 2.0))
    else:
        if repeat_ratio <= max_repeat:
            div_score = 92.0 + min(8.0, (max_repeat - repeat_ratio) * 40.0)
        else:
            over = repeat_ratio - max_repeat
            div_score = max(10.0, 86.0 - over * 130.0)
        stag_pen = max(0.0, (stagnant_ratio - 0.15) * 90.0)
        score = _clamp(div_score - stag_pen)
        if repeat_ratio > max_repeat + 0.08 or stagnant_ratio > 0.45:
            defects.append("REPETITIVE_SHOT_PADDING")
            fixes.append({
                "axis": "shot_diversity_anti_repeat",
                "defect": "REPETITIVE_SHOT_PADDING",
                "current": f"repeat_shot_ratio={repeat_ratio:.2f}, unique_clusters={unique_clusters}, stagnant_ratio={stagnant_ratio:.2f}",
                "target": f"repeat_shot_ratio<={max_repeat:.2f}, stagnant_ratio<=0.15",
                "action": "Remove repetitive filler angles and duplicate setups; vary camera scale (macro / medium / wide), scene location, and lighting contrast between shots.",
            })

    return (
        AxisResult(
            axis="shot_diversity_anti_repeat",
            weight=_AXIS_WEIGHTS["shot_diversity_anti_repeat"],
            score=score,
            passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
            metrics={
                "repeat_shot_ratio": round(repeat_ratio, 3),
                "target_max_repeat_ratio": max_repeat,
                "unique_visual_clusters": unique_clusters,
                "stagnant_frame_ratio": round(stagnant_ratio, 3),
                "sampled_frames": n,
            },
            defects=tuple(defects),
        ),
        fixes,
    )


def _eval_pacing_transitions(
    frames: list[np.ndarray],
    times: list[float],
    bench: StyleBenchmark,
    duration_s: float,
    input_kind: str,
) -> tuple[AxisResult, list[dict[str, str]]]:
    sigs = [_frame_signature(f) for f in frames]
    n = len(frames)
    if n < 2:
        return (
            AxisResult(
                axis="pacing_transition_variety",
                weight=_AXIS_WEIGHTS["pacing_transition_variety"],
                score=86.0,
                passed=True,
                metrics={"mode": "single_image", "cuts_detected": 0},
                defects=(),
            ),
            [],
        )

    deltas: list[float] = []
    hist_dists: list[float] = []
    for i in range(1, n):
        mad = float(np.mean(np.abs(sigs[i][1] - sigs[i - 1][1])))
        hdist = float(1.0 - float(np.dot(sigs[i][0], sigs[i - 1][0])))
        deltas.append(mad)
        hist_dists.append(hdist)

    cut_indices = [i for i in range(1, n) if deltas[i - 1] >= 18.0 or hist_dists[i - 1] >= 0.14]
    # Merge adjacent transition frames belonging to one gradual blend into distinct transition events
    events: list[tuple[int, int]] = []
    for idx in cut_indices:
        if events and idx <= events[-1][1] + 1:
            events[-1] = (events[-1][0], idx)
        else:
            events.append((idx, idx))

    hard_cuts = sum(1 for a, b in events if a == b)
    gradual_events = sum(1 for a, b in events if b > a)
    dark_dips = sum(
        1 for a, b in events
        if min(float(np.mean(sigs[k][1])) for k in range(a, min(b + 1, n))) < 28.0
    )
    motion_bursts = sum(1 for d in deltas if 6.0 <= d < 18.0)

    distinct_modes = int(hard_cuts > 0) + int(gradual_events > 0) + int(dark_dips > 0) + int(motion_bursts >= 2)
    defects: list[str] = []
    fixes: list[dict[str, str]] = []

    if input_kind == "image_set":
        mean_delta = float(np.mean(deltas))
        score = _clamp(65.0 + min(35.0, mean_delta * 1.4))
        if mean_delta < 5.0:
            defects.append("MONOTONE_IMAGE_SEQUENCE")
            fixes.append({
                "axis": "pacing_transition_variety",
                "defect": "MONOTONE_IMAGE_SEQUENCE",
                "current": f"mean_inter_image_delta={mean_delta:.2f}",
                "target": ">=10.0",
                "action": "Diversify camera framing, lighting mood, and composition across keyframes.",
            })
        return (
            AxisResult(
                axis="pacing_transition_variety",
                weight=_AXIS_WEIGHTS["pacing_transition_variety"],
                score=score,
                passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
                metrics={"mode": "image_set", "mean_delta": round(mean_delta, 2), "visual_shifts": len(events)},
                defects=tuple(defects),
            ),
            fixes,
        )

    if duration_s <= 5.2:
        # Single-shot hero render: score smooth cinematic motion energy
        mean_d = float(np.mean(deltas))
        score = _clamp(55.0 + min(45.0, mean_d * 8.0)) if mean_d >= 1.2 else _clamp(mean_d * 35.0)
        if mean_d < 1.2:
            defects.append("STATIC_SINGLE_SHOT")
            fixes.append({
                "axis": "pacing_transition_variety",
                "defect": "STATIC_SINGLE_SHOT",
                "current": f"mean_motion_delta={mean_d:.2f}",
                "target": ">=2.0",
                "action": "Add continuous orbital camera motion, speed ramp, or dynamic physical lighting sweep.",
            })
        return (
            AxisResult(
                axis="pacing_transition_variety",
                weight=_AXIS_WEIGHTS["pacing_transition_variety"],
                score=score,
                passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
                metrics={"mode": "short_hero_clip", "mean_motion_delta": round(mean_d, 2), "duration_s": round(duration_s, 2)},
                defects=tuple(defects),
            ),
            fixes,
        )

    # Multi-shot video pacing check
    cut_times = [0.0] + [times[a] for a, _ in events] + [duration_s]
    shot_lens = [cut_times[i] - cut_times[i - 1] for i in range(1, len(cut_times)) if cut_times[i] - cut_times[i - 1] > 0.15]
    med_asl = float(np.median(shot_lens)) if shot_lens else duration_s
    asl_lo, asl_hi = bench.thresholds.asl_range_s
    pacing_cv = float(np.std(shot_lens) / max(float(np.mean(shot_lens)), 1e-6)) if len(shot_lens) >= 3 else 0.0

    asl_score = 96.0
    if med_asl < asl_lo * 0.7:
        asl_score = _clamp(70.0 - (asl_lo - med_asl) * 20.0)
    elif med_asl > asl_hi * 1.35:
        asl_score = _clamp(80.0 - (med_asl - asl_hi) * 14.0)

    variety_bonus = min(10.0, distinct_modes * 3.5)
    cv_pen = 12.0 if len(shot_lens) >= 4 and pacing_cv < 0.08 else 0.0
    score = _clamp(asl_score - (18.0 if len(events) == 0 else 0.0) - cv_pen + variety_bonus * 0.4)

    if len(events) == 0 or (med_asl > asl_hi * 1.8 and duration_s >= 8.0):
        defects.append("MONOTONE_PACING_OR_TRANSITIONS")
        fixes.append({
            "axis": "pacing_transition_variety",
            "defect": "MONOTONE_PACING_OR_TRANSITIONS",
            "current": f"cuts={len(events)}, median_asl_s={med_asl:.2f}, distinct_modes={distinct_modes}",
            "target": f"asl_range_s={list(bench.thresholds.asl_range_s)}, min_distinct_transitions>={bench.thresholds.min_distinct_transitions}",
            "action": (
                "Introduce deliberate multi-shot pacing within benchmark ASL range using at least 3 distinct "
                "purposeful transition/cut patterns (beat hard cut, luma wipe, match zoom, dip dark)."
            ),
        })

    return (
        AxisResult(
            axis="pacing_transition_variety",
            weight=_AXIS_WEIGHTS["pacing_transition_variety"],
            score=score,
            passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
            metrics={
                "cuts_detected": len(events),
                "median_asl_s": round(med_asl, 2),
                "target_asl_range_s": list(bench.thresholds.asl_range_s),
                "pacing_cv": round(pacing_cv, 3),
                "distinct_transition_modes": distinct_modes,
            },
            defects=tuple(defects),
        ),
        fixes,
    )


def _eval_typography_breathing(
    frames: list[np.ndarray],
    bench: StyleBenchmark,
    metadata: dict[str, Any] | None,
) -> tuple[AxisResult, list[dict[str, str]]]:
    meta = metadata or {}
    # Visual clutter / cheap solid-bar detector in lower 35% of frame
    box_clutter_hits = 0
    for f in frames:
        h, w = f.shape[:2]
        roi = f[int(h * 0.62):int(h * 0.92), int(w * 0.05):int(w * 0.95)]
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # Detect sharp horizontal opaque bar edges combined with crowded high-frequency text blocks
        row_diffs = np.abs(np.diff(gray.astype(np.float32), axis=0)).mean(axis=1)
        sharp_bars = int(np.sum(row_diffs > 38.0))
        edges = cv2.Canny(gray, 100, 220)
        edge_density = float(np.mean(edges > 0))
        if sharp_bars >= 2 and edge_density > 0.16:
            box_clutter_hits += 1

    clutter_ratio = box_clutter_hits / float(max(len(frames), 1))
    text_free_ratio = float(meta["text_free_ratio"]) if "text_free_ratio" in meta else _clamp(1.0 - clutter_ratio, 0.0, 1.0)
    wcag = float(meta["wcag_contrast"]) if "wcag_contrast" in meta else None

    target_tf = bench.thresholds.min_text_free_ratio
    target_wcag = bench.thresholds.min_wcag_contrast

    tf_score = 96.0 if text_free_ratio >= target_tf else _clamp((text_free_ratio / max(target_tf, 0.01)) * 82.0)
    wcag_pen = 0.0
    if wcag is not None and wcag < target_wcag:
        wcag_pen = min(40.0, (target_wcag - wcag) * 12.0)
    clutter_pen = max(0.0, clutter_ratio * 55.0)
    score = _clamp(tf_score - wcag_pen - clutter_pen)

    defects: list[str] = []
    fixes: list[dict[str, str]] = []
    if text_free_ratio < target_tf - 0.10 or clutter_ratio > 0.45 or (wcag is not None and wcag < 4.5):
        defects.append("CLUTTERED_OR_CHEAP_TYPOGRAPHY")
        fixes.append({
            "axis": "typography_breathing_space",
            "defect": "CLUTTERED_OR_CHEAP_TYPOGRAPHY",
            "current": f"text_free_ratio={text_free_ratio:.2f}, clutter_ratio={clutter_ratio:.2f}, wcag={wcag}",
            "target": f"text_free_ratio>={target_tf:.2f}, wcag>={target_wcag:.1f}",
            "action": "Strip heavy boxed subtitle bars and excess copy; keep >=55% pure text-free breathing frames with high-contrast editorial typography.",
        })

    return (
        AxisResult(
            axis="typography_breathing_space",
            weight=_AXIS_WEIGHTS["typography_breathing_space"],
            score=score,
            passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
            metrics={
                "text_free_ratio": round(text_free_ratio, 3),
                "target_min_text_free_ratio": target_tf,
                "cheap_box_clutter_ratio": round(clutter_ratio, 3),
                "wcag_contrast": wcag,
                "target_min_wcag": target_wcag,
            },
            defects=tuple(defects),
        ),
        fixes,
    )


def _eval_opening_impact(
    opening_frames: list[np.ndarray],
    opening_times: list[float],
    bench: StyleBenchmark,
    audio_info: dict[str, Any],
    input_kind: str,
) -> tuple[AxisResult, list[dict[str, str]]]:
    first_luma = float(np.mean(cv2.cvtColor(opening_frames[0], cv2.COLOR_BGR2GRAY)))
    black_open = first_luma < 12.0
    first_motion_s: float | None = None
    open_mads: list[float] = []

    if len(opening_frames) >= 2:
        g_prev = cv2.cvtColor(opening_frames[0], cv2.COLOR_BGR2GRAY).astype(np.float32)
        for i in range(1, len(opening_frames)):
            g_cur = cv2.cvtColor(opening_frames[i], cv2.COLOR_BGR2GRAY).astype(np.float32)
            mad = float(np.mean(np.abs(g_cur - g_prev)))
            open_mads.append(mad)
            if first_motion_s is None and mad >= 1.8:
                first_motion_s = opening_times[i]
            g_prev = g_cur

    mean_open_mad = float(np.mean(open_mads)) if open_mads else 0.0
    defects: list[str] = []
    fixes: list[dict[str, str]] = []

    if input_kind == "image_set":
        score = 25.0 if black_open else 90.0
        if black_open:
            defects.append("BLACK_OPENING_FRAME")
            fixes.append({
                "axis": "opening_impact_av_sync",
                "defect": "BLACK_OPENING_FRAME",
                "current": f"frame0_luma={first_luma:.1f}",
                "target": ">=25.0",
                "action": "Open immediately on the lit hero subject; eliminate black fade-in frames.",
            })
        return (
            AxisResult(
                axis="opening_impact_av_sync",
                weight=_AXIS_WEIGHTS["opening_impact_av_sync"],
                score=score,
                passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
                metrics={"frame0_luma": round(first_luma, 2), "mode": "image_set"},
                defects=tuple(defects),
            ),
            fixes,
        )

    score = 94.0
    if black_open:
        score -= 55.0
        defects.append("BLACK_OPENING_FRAME")
    if first_motion_s is None or first_motion_s > bench.thresholds.first_motion_s + 0.15:
        score -= 35.0
        defects.append("WEAK_OPENING_HOOK")
    elif mean_open_mad < 1.0:
        score -= 22.0
    else:
        score = min(100.0, score + min(6.0, mean_open_mad * 1.2))

    # Optional audio loudness sanity check if audio track is present
    if audio_info.get("has_audio") and audio_info.get("integrated_lufs") is not None:
        lufs = float(audio_info["integrated_lufs"])
        if lufs < -34.0 or lufs > -6.0:
            score -= 12.0

    score = _clamp(score)
    if defects:
        fixes.append({
            "axis": "opening_impact_av_sync",
            "defect": defects[0],
            "current": f"frame0_luma={first_luma:.1f}, first_motion_s={first_motion_s}, open_mad={mean_open_mad:.2f}",
            "target": f"frame0_luma>=20, first_motion_s<={bench.thresholds.first_motion_s:.2f}, open_mad>=1.2",
            "action": (
                f"Trim static lead-in frames so kinetic motion starts within {bench.thresholds.first_motion_s:.2f}s "
                f"and anchor a {bench.audio_profile['sub_bass_hook_s']}s acoustic hit."
            ),
        })

    return (
        AxisResult(
            axis="opening_impact_av_sync",
            weight=_AXIS_WEIGHTS["opening_impact_av_sync"],
            score=score,
            passed=(score >= EXCELLENCE_PASS_SCORE and not defects),
            metrics={
                "frame0_luma": round(first_luma, 2),
                "first_motion_s": round(first_motion_s, 3) if first_motion_s is not None else None,
                "target_max_first_motion_s": bench.thresholds.first_motion_s,
                "opening_motion_mad": round(mean_open_mad, 3),
                "audio": audio_info,
            },
            defects=tuple(defects),
        ),
        fixes,
    )


def evaluate_visual_excellence(
    source: str | Path | Sequence[Path] | Sequence[np.ndarray],
    style_id: str,
    *,
    metadata: dict[str, Any] | None = None,
    with_anti_slop: bool = False,
    texts: Sequence[str] = (),
) -> ExcellenceReport:
    """Run the 6-axis 0-100 visual excellence gate against a same-track style benchmark."""
    bench = get_style_benchmark(style_id)
    audio_info: dict[str, Any] = {"has_audio": False, "probe": "not_video"}

    if isinstance(source, (str, Path)):
        p = Path(source)
        if not p.exists():
            raise FileNotFoundError(f"media source not found: {p}")
        if p.is_file() and p.suffix.lower() not in _IMAGE_EXTS:
            input_kind = "video"
            body_frames, body_times, open_frames, open_times, _fps, duration_s = _sample_video(p)
            audio_info = _probe_audio_opening(p)
            src_label = str(p)
        else:
            input_kind = "image_set"
            body_frames, src_label = _load_images(p)
            body_times = [float(i) for i in range(len(body_frames))]
            open_frames, open_times = body_frames[:3], body_times[:3]
            duration_s = float(len(body_frames))
    else:
        input_kind = "image_set"
        body_frames, src_label = _load_images(source)
        body_times = [float(i) for i in range(len(body_frames))]
        open_frames, open_times = body_frames[:3], body_times[:3]
        duration_s = float(len(body_frames))

    a1, f1 = _eval_dynamic_range(body_frames, bench)
    a2, f2 = _eval_micro_contrast(body_frames, bench)
    a3, f3 = _eval_shot_diversity(body_frames, bench, duration_s, input_kind)
    a4, f4 = _eval_pacing_transitions(body_frames, body_times, bench, duration_s, input_kind)
    a5, f5 = _eval_typography_breathing(body_frames, bench, metadata)
    a6, f6 = _eval_opening_impact(open_frames, open_times, bench, audio_info, input_kind)

    axes = (a1, a2, a3, a4, a5, a6)
    overall = sum(a.score * a.weight for a in axes)
    hard_list = [d for a in axes for d in a.defects]
    all_fixes = list(f1 + f2 + f3 + f4 + f5 + f6)

    if with_anti_slop:
        from reelforge.qa.anti_slop import audit_anti_slop

        slop_rep = audit_anti_slop(images=body_frames, texts=texts, style_id=bench.style_id)
        if slop_rep.hard_defects or slop_rep.verdict == "FAIL_AI_SLOP":
            if slop_rep.hard_defects:
                hard_list.extend(slop_rep.hard_defects)
                all_fixes.extend(
                    {"axis": "anti_slop", "defect": fx["defect"], "current": f"anti_slop={slop_rep.score:.1f}", "target": ">=80.0", "action": fx["action"]}
                    for fx in slop_rep.fixes
                )
            else:
                hard_list.append("AI_SLOP_SCORE_BELOW_80")
                all_fixes.append({
                    "axis": "anti_slop",
                    "defect": "AI_SLOP_SCORE_BELOW_80",
                    "current": f"anti_slop={slop_rep.score:.1f}, warnings={list(slop_rep.warnings)}",
                    "target": ">=80.0",
                    "action": "Remove ALL-CAPS shouting, emoji clutter, or repetitive template phrasing flagged by anti-slop audit.",
                })
            overall = min(overall, slop_rep.score)

    hard_defects = tuple(hard_list)

    # If score < 85 without a single catastrophic defect, emit explicit improvement actions for every axis < 85
    if overall < bench.thresholds.min_excellence_score and not all_fixes:
        for ax in axes:
            if ax.score < bench.thresholds.min_excellence_score:
                all_fixes.append({
                    "axis": ax.axis,
                    "defect": "BELOW_EXCELLENCE_FLOOR",
                    "current": f"score={ax.score:.1f}",
                    "target": f">={bench.thresholds.min_excellence_score:.1f}",
                    "action": f"Refine {ax.axis} against {bench.style_id} top references before delivery.",
                })

    verdict = (
        "PASS_EXCELLENCE"
        if (overall >= bench.thresholds.min_excellence_score and not hard_defects)
        else "FAIL_TOY_QUALITY"
    )

    return ExcellenceReport(
        style_id=bench.style_id,
        source=src_label,
        input_kind=input_kind,
        overall_score=overall,
        pass_threshold=bench.thresholds.min_excellence_score,
        verdict=verdict,
        axes=axes,
        hard_defects=hard_defects,
        fixes=tuple(all_fixes),
        benchmark_refs=tuple(r.ref_id for r in bench.references),
        forecast={
            "status": "UNVERIFIED",
            "note": "Visual excellence measures structural and photographic craft; real reach requires live A/B testing.",
        },
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="reelforge benchmark-style",
        description="Inspect same-track viral style benchmarks or run the 6-axis anti-toy-quality visual excellence gate (>= 85 pass).",
    )
    ap.add_argument("--list", action="store_true", help="list all 7 canonical style benchmarks and reference counts")
    ap.add_argument("--style", default="", help="style benchmark id or alias (e.g. luxury_editorial, anime_cinematic_cm, hd2d_pixel_diorama)")
    ap.add_argument("--video", type=Path, default=None, help="path to video file to score on the 6-axis excellence gate")
    ap.add_argument("--images", type=Path, default=None, help="path to image file or directory of frames to score")
    ap.add_argument("--metadata", type=Path, default=None, help="optional JSON metadata with text_free_ratio / wcag_contrast")
    ap.add_argument("--with-anti-slop", action="store_true", help="also run 5-dimension anti-AI-slop aesthetic hard gate")
    ap.add_argument("--text", action="append", default=[], help="with --with-anti-slop: optional copy text to audit")
    ap.add_argument("--json", action="store_true", dest="as_json", help="emit compact JSON output")
    args = ap.parse_args(argv)

    try:
        if args.list or (not args.style and args.video is None and args.images is None):
            benches = list_style_benchmarks()
            payload = {
                "total_styles": len(benches),
                "total_references": sum(len(b.references) for b in benches),
                "pass_threshold": EXCELLENCE_PASS_SCORE,
                "styles": [
                    {
                        "style_id": b.style_id,
                        "name": b.name,
                        "references": len(b.references),
                        "cloud_tier_priority": list(b.cloud_tier_priority),
                        "min_dynamic_range_luma": b.thresholds.min_dynamic_range_luma,
                        "min_micro_contrast": b.thresholds.min_micro_contrast,
                    }
                    for b in benches
                ],
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return 0

        if not args.style:
            raise ValueError("--style is required unless --list is set")

        if args.video is None and args.images is None:
            print(json.dumps(benchmark_summary(args.style), ensure_ascii=False, indent=2))
            return 0

        if args.video is not None and args.images is not None:
            raise ValueError("pass either --video or --images, not both")

        meta = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else None
        target = args.video if args.video is not None else args.images
        assert target is not None
        report = evaluate_visual_excellence(
            target,
            args.style,
            metadata=meta,
            with_anti_slop=args.with_anti_slop,
            texts=args.text,
        )
        out = report.to_dict()
        if args.as_json:
            print(json.dumps(out, ensure_ascii=False, indent=2))
        else:
            print(f"[{out['verdict']}] style={out['style_id']} score={out['overall_score']}/100 (pass>={out['pass_threshold']})")
            for ax in out["axes"]:
                mark = "PASS" if ax["passed"] else "FAIL"
                print(f"  - {ax['axis']}: {ax['score']}/100 [{mark}]")
            if out["fixes"]:
                print("Fixes required:")
                for fx in out["fixes"]:
                    print(f"  * [{fx['axis']}] {fx['defect']}: {fx['action']}")
        return 0 if report.verdict == "PASS_EXCELLENCE" else 2
    except (ValueError, FileNotFoundError, OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
