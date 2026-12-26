"""Streaming HSV + Luma adaptive scene cut detector (zero extra dependencies, single-frame flash rejection).

Designed for long raw videos under strict 3 GB RAM budgets: reads downscaled BGR frames via `decode()`
in a single streaming pass, measures combined HSV + Luma frame differences against a local rolling MAD
baseline, and discards 1-frame camera flashes where frames (t-1) and (t+1) match closely.
"""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np

from reelforge.media import decode


def detect_adaptive_cuts(
    video,
    info: dict,
    *,
    window: int = 15,
    mad_k: float = 6.0,
    min_score: float = 18.0,
    min_scene_frames: int = 12,
    flash_sim: float = 0.85,
    detect_gradual: bool = False,
) -> list[int]:
    """Return 0-indexed frame numbers where a real scene cut starts (streaming, <50 MB RAM, optional dissolve/whip)."""
    if info["frames"] < 4:
        return []
    size = (96, 160) if info["width"] <= info["height"] else (160, 96)
    ring: deque[np.ndarray] = deque(maxlen=2)
    grad_ring: deque[np.ndarray] = deque(maxlen=14)
    diffs: list[float] = []
    flash_flags: list[bool] = []
    gradual_cands: list[int] = []

    def _hsv_luma_diff(a: np.ndarray, b: np.ndarray) -> float:
        ha = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.float32)
        hb = cv2.cvtColor(b, cv2.COLOR_BGR2HSV).astype(np.float32)
        dh = np.minimum(np.abs(ha[..., 0] - hb[..., 0]), 180.0 - np.abs(ha[..., 0] - hb[..., 0])) * (255.0 / 90.0)
        ds = np.abs(ha[..., 1] - hb[..., 1])
        dv = np.abs(ha[..., 2] - hb[..., 2])
        return float((0.25 * dh + 0.25 * ds + 0.50 * dv).mean())

    def _luma_corr(a: np.ndarray, b: np.ndarray) -> float:
        ga = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
        gb = cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()
        ga -= ga.mean()
        gb -= gb.mean()
        den = float(np.linalg.norm(ga) * np.linalg.norm(gb))
        if den > 1e-6:
            return float(np.dot(ga, gb) / den)
        return 1.0 if _hsv_luma_diff(a, b) < min_score * 0.5 else 0.0

    for idx, frame in enumerate(decode(video, *size)):
        if len(ring) >= 1:
            diffs.append(_hsv_luma_diff(ring[-1], frame))
            flash_flags.append(False)
        if len(ring) == 2:
            # ring[0] = t-2, ring[1] = t-1 (possible flash), frame = t
            # If t-2 and t are nearly identical while t-1 spiked, mark both transitions around t-1 as flash
            if _luma_corr(ring[0], frame) >= flash_sim and diffs[-1] >= min_score and diffs[-2] >= min_score:
                flash_flags[-1] = True
                flash_flags[-2] = True
        ring.append(frame)
        if detect_gradual:
            grad_ring.append(frame)
            if len(grad_ring) == grad_ring.maxlen and idx % 2 == 0:
                long_d = _hsv_luma_diff(grad_ring[0], grad_ring[-1])
                long_c = _luma_corr(grad_ring[0], grad_ring[-1])
                win_diffs = diffs[max(0, len(diffs) - 12):]
                if long_d >= min_score * 1.1 and long_c < 0.55 and win_diffs and max(win_diffs) < min_score:
                    center = idx - len(grad_ring) // 2
                    if center >= min_scene_frames and (not gradual_cands or center - gradual_cands[-1] >= min_scene_frames):
                        gradual_cands.append(center)

    if not diffs:
        return []
    arr = np.asarray(diffs, dtype=np.float32)
    half = max(3, window // 2)
    cuts: list[int] = []
    last_cut = -min_scene_frames
    for i, val in enumerate(arr):
        frame_idx = i + 1
        if flash_flags[i] or val < min_score or (frame_idx - last_cut) < min_scene_frames:
            continue
        lo, hi = max(0, i - half), min(len(arr), i + half + 1)
        nb = np.concatenate([arr[lo:i], arr[i + 1:hi]])
        if len(nb) < 2:
            continue
        med = float(np.median(nb))
        mad = float(np.median(np.abs(nb - med))) + 1.0
        if val > med + mad_k * mad and val > med * 2.2:
            cuts.append(frame_idx)
            last_cut = frame_idx
    if detect_gradual and gradual_cands:
        for gc in gradual_cands:
            if all(abs(gc - hc) >= min_scene_frames for hc in cuts):
                cuts.append(gc)
        cuts.sort()
    return cuts
