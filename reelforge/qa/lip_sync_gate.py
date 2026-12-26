"""Lightweight CPU Lip-Activity Sync QA Gate.

  reelforge lip-sync VIDEO.mp4 [--max-lag-ms 180] [--json]

Cross-correlates mouth ROI frame-diff / optical-energy envelope against speech audio RMS envelope on pure CPU:
  - Reports `LIP_SYNC_LAG` when `|lag_ms| > 180 ms` (configurable) with detectable speech-mouth correlation.
  - Reports `LIP_ACTIVITY_MISMATCH` when speech is active while the mouth is static, or when audio is silent while
    the mouth moves vigorously.
  - Gracefully degrades without crashing when no face is present (`SKIPPED_NO_FACE`), when no audio stream exists
    (`SKIPPED_NO_AUDIO`), or when OpenCV has no built-in Haar detector (`SKIPPED_NO_DETECTOR`, e.g. OpenCV 5.0).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from reelforge.clip.faces import Box
from reelforge.clip.faces import detector as face_detector_default
from reelforge.media import decode, is_media, probe, run, tool

MAX_LAG_MS = 180.0
MAX_SEARCH_MS = 600.0
MIN_CORR = 0.25


def _smooth(x: np.ndarray, k: int = 3) -> np.ndarray:
    if len(x) < k or k <= 1:
        return x.astype(np.float64)
    kernel = np.ones(k, dtype=np.float64) / k
    return np.convolve(x.astype(np.float64), kernel, mode="same")


def _extract_speech_envelope(
    video: Path,
    total_frames: int,
    fps: float,
    *,
    audio_path: Path | None = None,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> np.ndarray:
    """Extract mono 16 kHz audio and compute per-video-frame RMS envelope."""
    sr = 16000
    src = audio_path if audio_path is not None else video
    cmd = [tool("ffmpeg"), "-v", "error", "-nostdin"]
    if start_s > 0.0:
        cmd.extend(["-ss", f"{start_s:.6f}"])
    cmd.extend(["-i", str(src)])
    if duration_s is not None and duration_s > 0.0:
        cmd.extend(["-t", f"{duration_s:.6f}"])
    cmd.extend(["-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"])
    raw = run(cmd).stdout
    samples = np.frombuffer(raw, "<f4").astype(np.float64)
    env = np.zeros(total_frames, dtype=np.float64)
    if samples.size == 0 or total_frames <= 0:
        return env
    for i in range(total_frames):
        a = int(round(i * sr / fps))
        b = max(a + 1, int(round((i + 1) * sr / fps)))
        chunk = samples[a:min(b, samples.size)]
        if chunk.size:
            env[i] = float(np.sqrt(np.mean(chunk * chunk)))
    return env


def _mouth_crop(gray: np.ndarray, box: Box) -> np.ndarray:
    """Crop lower-third mouth ROI of face box (x, y, w, h) resized to fixed 32x16."""
    h_img, w_img = gray.shape[:2]
    x, y, w, h = box
    mx0 = max(0, min(w_img - 2, x + int(round(w * 0.20))))
    mx1 = max(mx0 + 2, min(w_img, x + int(round(w * 0.80))))
    my0 = max(0, min(h_img - 2, y + int(round(h * 0.58))))
    my1 = max(my0 + 2, min(h_img, y + int(round(h * 0.96))))
    roi = gray[my0:my1, mx0:mx1]
    return cv2.resize(roi, (32, 16), interpolation=cv2.INTER_AREA)


def _best_cross_correlation(mouth_env: np.ndarray, speech_env: np.ndarray, fps: float, max_search_ms: float) -> tuple[float, float]:
    """Compute (lag_ms, best_corr) via normalized cross-correlation over [-max_search_ms, +max_search_ms].

    Convention: positive lag_ms means speech envelope lags behind mouth activity (audio is delayed relative to video).
    """
    n = min(len(mouth_env), len(speech_env))
    if n < 6:
        return 0.0, 0.0
    m = _smooth(mouth_env[:n], 3)
    s = _smooth(speech_env[:n], 3)
    m_std, s_std = float(m.std()), float(s.std())
    if m_std < 1e-8 or s_std < 1e-8:
        return 0.0, 0.0
    m = (m - m.mean()) / m_std
    s = (s - s.mean()) / s_std
    max_lag = min(n // 2, max(1, int(round(max_search_ms * fps / 1000.0))))
    best_lag = 0
    best_corr = -2.0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            mv = m[:n - lag]
            sv = s[lag:]
        else:
            mv = m[-lag:]
            sv = s[:n + lag]
        if mv.size < 4:
            continue
        denom = float(np.linalg.norm(mv) * np.linalg.norm(sv))
        corr = float(np.dot(mv, sv) / denom) if denom > 1e-12 else 0.0
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    lag_ms = round(best_lag * 1000.0 / fps, 1)
    return lag_ms, round(best_corr, 4)


def run_gate(
    video_path: Path | str,
    *,
    max_lag_ms: float = MAX_LAG_MS,
    max_search_ms: float = MAX_SEARCH_MS,
    face_detector: Callable[[np.ndarray], list[Box]] | None = None,
    use_default_detector: bool = True,
    mouth_roi: tuple[float, float, float, float] | None = None,
    audio_path: Path | str | None = None,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> dict[str, Any]:
    """Run CPU lip-activity sync check on a local video file (or a [start_s, start_s+duration_s] shot span).

    `mouth_roi`: optional normalized (x0, y0, x1, y1) box in [0..1] bypassing face detection when caller already knows ROI.
    `face_detector`: optional custom detector `(gray) -> list[(x, y, w, h)]`; if None and `use_default_detector` is True, uses OpenCV Haar.
    `audio_path`: optional isolated speech audio track (avoids BGM masking lip-sync cross-correlation).
    """
    video = Path(video_path)
    if not video.is_file() or not is_media(video):
        raise ValueError(f"video file missing or not valid media: {video}")
    aud = Path(audio_path) if audio_path is not None else None
    if aud is not None and (not aud.is_file() or not is_media(aud)):
        raise ValueError(f"audio file missing or not valid media: {aud}")

    if mouth_roi is not None:
        if len(mouth_roi) != 4 or not all(isinstance(v, (int, float)) and np.isfinite(v) for v in mouth_roi):
            raise ValueError(f"mouth_roi must be 4 finite floats (x0, y0, x1, y1), got {mouth_roi!r}")
        rx0, ry0, rx1, ry1 = map(float, mouth_roi)
        if not (0.0 <= rx0 < rx1 <= 1.0 and 0.0 <= ry0 < ry1 <= 1.0):
            raise ValueError(f"mouth_roi coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1, got {mouth_roi!r}")

    info = probe(video)
    audio_channels = int(probe(aud)["channels"]) if aud is not None else int(info["channels"])
    if audio_channels <= 0:
        return {
            "video": video.name,
            "status": "SKIPPED_NO_AUDIO",
            "verdict": "SKIP",
            "lag_ms": None,
            "correlation": None,
            "codes": [],
            "fails": [],
            "detail": "video has no audio stream; lip-activity sync check skipped",
        }

    detector = face_detector if face_detector is not None else (face_detector_default() if use_default_detector else None)
    if detector is None and mouth_roi is None:
        return {
            "video": video.name,
            "status": "SKIPPED_NO_DETECTOR",
            "verdict": "SKIP",
            "lag_ms": None,
            "correlation": None,
            "codes": [],
            "fails": [],
            "detail": "Face detector (YuNet ONNX / Haar) unavailable; lip-activity sync check skipped gracefully",
        }

    num, den = map(int, info["fps"].split("/"))
    fps = num / den
    scale = min(1.0, 480.0 / max(1, max(info["width"], info["height"])))
    sw = max(32, round(info["width"] * scale / 2) * 2)
    sh = max(32, round(info["height"] * scale / 2) * 2)
    start_f = max(0, int(round(max(0.0, start_s) * fps)))
    end_f = start_f + max(1, int(round(duration_s * fps))) if (duration_s is not None and duration_s > 0.0) else None

    mouth_energy: list[float] = []
    face_hits = 0
    tracked_box: Box | None = None
    prev_mouth: np.ndarray | None = None
    detect_stride = max(1, int(round(fps / 4.0)))

    for raw_idx, gray in enumerate(decode(video, sw, sh, gray=True)):
        if raw_idx < start_f:
            continue
        if end_f is not None and raw_idx >= end_f:
            break
        idx = raw_idx - start_f
        if mouth_roi is not None:
            rx0, ry0, rx1, ry1 = mouth_roi
            x0 = max(0, min(sw - 2, int(round(rx0 * sw))))
            y0 = max(0, min(sh - 2, int(round(ry0 * sh))))
            x1 = min(sw, max(x0 + 2, int(round(rx1 * sw))))
            y1 = min(sh, max(y0 + 2, int(round(ry1 * sh))))
            crop = cv2.resize(gray[y0:y1, x0:x1], (32, 16), interpolation=cv2.INTER_AREA)
            face_hits += 1
        else:
            if tracked_box is None or idx % detect_stride == 0:
                boxes = detector(gray) if detector is not None else []
                if boxes:
                    # Track the largest frontal face in frame
                    tracked_box = max(boxes, key=lambda b: b[2] * b[3])
                    face_hits += 1
            elif tracked_box is not None:
                face_hits += 1
            crop = _mouth_crop(gray, tracked_box) if tracked_box is not None else None

        if crop is not None and prev_mouth is not None:
            diff = float(np.abs(crop.astype(np.int16) - prev_mouth.astype(np.int16)).mean())
            mouth_energy.append(diff)
        else:
            mouth_energy.append(0.0)
        prev_mouth = crop

    n_frames = len(mouth_energy)
    if face_hits < max(2, int(n_frames * 0.1)):
        return {
            "video": video.name,
            "status": "SKIPPED_NO_FACE",
            "verdict": "SKIP",
            "lag_ms": None,
            "correlation": None,
            "codes": [],
            "fails": [],
            "detail": "no talking face detected; lip-activity sync check skipped",
        }

    m_arr = np.asarray(mouth_energy, dtype=np.float64)
    s_arr = _extract_speech_envelope(video, n_frames, fps, audio_path=aud, start_s=max(0.0, start_s), duration_s=duration_s)

    speech_active = float((s_arr > 0.015).mean()) if n_frames else 0.0
    mouth_active = float((m_arr > 1.8).mean()) if n_frames else 0.0
    lag_ms, corr = _best_cross_correlation(m_arr, s_arr, fps, max_search_ms)

    codes: list[str] = []
    fails: list[str] = []

    if speech_active >= 0.20 and (mouth_active < 0.03 or float(m_arr.max(initial=0.0)) < 1.5):
        codes.append("LIP_ACTIVITY_MISMATCH")
        fails.append(f"LIP_ACTIVITY_MISMATCH: speech active ({speech_active:.0%}) while mouth is static (max diff {m_arr.max(initial=0.0):.2f})")
    elif speech_active < 0.03 and float(s_arr.max(initial=0.0)) < 0.005 and mouth_active >= 0.25 and float(np.percentile(m_arr, 90)) > 5.0:
        codes.append("LIP_ACTIVITY_MISMATCH")
        fails.append(f"LIP_ACTIVITY_MISMATCH: audio is silent while mouth moves actively ({mouth_active:.0%})")
    elif corr >= MIN_CORR and abs(lag_ms) > max_lag_ms:
        codes.append("LIP_SYNC_LAG")
        fails.append(f"LIP_SYNC_LAG: estimated audio-mouth lag {lag_ms:+.1f} ms exceeds +/-{max_lag_ms:g} ms (corr={corr:.3f})")
    elif speech_active >= 0.25 and mouth_active >= 0.25 and corr < 0.12:
        codes.append("LIP_ACTIVITY_MISMATCH")
        fails.append(f"LIP_ACTIVITY_MISMATCH: speech and mouth activity appear uncorrelated (corr={corr:.3f}, lag={lag_ms:+.1f} ms)")

    return {
        "video": video.name,
        "status": "FAIL" if fails else "OK",
        "verdict": "FAIL" if fails else "PASS",
        "lag_ms": lag_ms,
        "correlation": corr,
        "max_lag_ms": max_lag_ms,
        "speech_active_ratio": round(speech_active, 3),
        "mouth_active_ratio": round(mouth_active, 3),
        "frames_analyzed": n_frames,
        "codes": codes,
        "fails": fails,
        "detail": "; ".join(fails) if fails else f"in sync (lag={lag_ms:+.1f} ms, corr={corr:.3f})",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge lip-sync", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--max-lag-ms", type=float, default=MAX_LAG_MS)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = run_gate(a.video, max_lag_ms=a.max_lag_ms)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
