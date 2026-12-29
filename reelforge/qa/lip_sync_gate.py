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
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from reelforge.clip.faces import Box
from reelforge.clip.faces import detector as face_detector_default
from reelforge.media import decode, is_media, probe, run, tool

MAX_LAG_MS = 180.0
MAX_SEARCH_MS = 600.0
MIN_CORR = 0.25
BILABIAL_PHONEMES = frozenset({"b", "p", "m"})
_LATIN_BILABIAL_PREFIX = re.compile(r"^(?:b|m|p(?!h))", re.IGNORECASE)
_CJK_BILABIAL_CHARS = frozenset(
    "八巴把爸吧白百拜班般搬板半辦幫邦包胞寶保報抱杯北貝本奔崩逼鼻比筆必壁避邊編變便標表別賓冰兵並波博伯播撥破薄補不布步部"
    "爬怕拍排牌派攀盤判盼旁胖拋跑泡陪培賠配佩噴盆朋棚捧碰批披皮疲脾匹屁偏篇片騙飄票拼貧品聘平評瓶憑坡頗婆破剖撲鋪葡蒲普譜"
    "媽麻馬碼罵埋買賣滿慢漫忙盲貓毛矛茅貿帽貌沒眉梅媒每美妹門悶們们蒙盟猛夢米迷謎密蜜棉眠免面麵苗描秒妙民敏明名鳴命摸模磨魔末沒莫墨默謀某母木目幕墓牧慕"
)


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


def _extract_speech_envelope_and_samples(
    video: Path,
    total_frames: int,
    fps: float,
    *,
    audio_path: Path | None = None,
    start_s: float = 0.0,
    duration_s: float | None = None,
) -> np.ndarray:
    return _extract_speech_envelope(video, total_frames, fps, audio_path=audio_path, start_s=start_s, duration_s=duration_s)


def _upper_face_bounds(box: Box, h_img: int, w_img: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x0 = max(0, min(w_img - 2, x + int(round(w * 0.15))))
    x1 = max(x0 + 2, min(w_img, x + int(round(w * 0.85))))
    y0 = max(0, min(h_img - 2, y + int(round(h * 0.10))))
    y1 = max(y0 + 2, min(h_img, y + int(round(h * 0.52))))
    return x0, y0, x1, y1


def _mouth_bounds(box: Box, h_img: int, w_img: int) -> tuple[int, int, int, int]:
    x, y, w, h = box
    x0 = max(0, min(w_img - 2, x + int(round(w * 0.20))))
    x1 = max(x0 + 2, min(w_img, x + int(round(w * 0.80))))
    y0 = max(0, min(h_img - 2, y + int(round(h * 0.58))))
    y1 = max(y0 + 2, min(h_img, y + int(round(h * 0.96))))
    return x0, y0, x1, y1


def liveliness_flow_check(
    frames_gray: Sequence[np.ndarray],
    face_boxes: Sequence[Box | None],
    speech_rms: Sequence[float],
    fps: float,
    *,
    speech_rms_dbfs_thresh: float = -38.0,
    min_mouth_rel_px: float = 0.35,
    min_fail_s: float = 2.0,
) -> dict[str, Any]:
    """RANSAC camera-compensated upper-face vs mouth optical-flow liveliness check (catches wax-stiff upper face)."""
    n = min(len(frames_gray), len(face_boxes), len(speech_rms))
    if n < 3 or fps <= 0:
        return {
            "active_frames": 0, "r_upper": None, "rho": None, "stiff_duration_s": 0.0,
            "camera_compensated_frames": 0, "codes": [], "fails": [], "warnings": [], "verdict": "SKIP",
        }
    rms_thresh_lin = 10.0 ** (speech_rms_dbfs_thresh / 20.0)
    r_uppers: list[float] = []
    rhos: list[float] = []
    stiff_flags: list[bool] = []
    cam_comp_n = 0

    for i in range(1, n):
        box = face_boxes[i] or face_boxes[i - 1]
        if box is None or float(speech_rms[i]) <= rms_thresh_lin:
            stiff_flags.append(False)
            continue
        g0, g1 = frames_gray[i - 1], frames_gray[i]
        h_img, w_img = g0.shape[:2]
        flow = cv2.calcOpticalFlowFarneback(
            g0, g1, None, pyr_scale=0.5, levels=3, winsize=11, iterations=3, poly_n=5, poly_sigma=1.1, flags=0,
        )
        # Estimate global camera motion u_cam via RANSAC affine partial 2D on background outside 1.5x face box
        fx, fy, fw, fh = box
        cx, cy = fx + 0.5 * fw, fy + 0.5 * fh
        ex0, ex1 = cx - 0.75 * fw, cx + 0.75 * fw
        ey0, ey1 = cy - 0.75 * fh, cy + 0.75 * fh
        step = max(4, min(h_img, w_img) // 24)
        ys = np.arange(step // 2, h_img, step)
        xs = np.arange(step // 2, w_img, step)
        gx, gy = np.meshgrid(xs, ys)
        bg_mask = (gx < ex0) | (gx > ex1) | (gy < ey0) | (gy > ey1)
        bg_x, bg_y = gx[bg_mask], gy[bg_mask]
        aff = None
        if bg_x.size >= 8:
            pts0 = np.stack([bg_x, bg_y], axis=-1).astype(np.float32)
            disp = flow[bg_y, bg_x]
            pts1 = pts0 + disp.astype(np.float32)
            aff, _ = cv2.estimateAffinePartial2D(pts0, pts1, method=cv2.RANSAC, ransacReprojThreshold=1.5)
        if aff is not None:
            cam_comp_n += 1

        def _rel_mag(bounds: tuple[int, int, int, int], fl: np.ndarray = flow, af: np.ndarray | None = aff) -> np.ndarray:
            x0, y0, x1, y1 = bounds
            raw = fl[y0:y1, x0:x1]
            if af is None:
                rel = raw
            else:
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
                pred_x = af[0, 0] * xx + af[0, 1] * yy + af[0, 2] - xx
                pred_y = af[1, 0] * xx + af[1, 1] * yy + af[1, 2] - yy
                rel = np.stack([raw[..., 0] - pred_x, raw[..., 1] - pred_y], axis=-1)
            return np.hypot(rel[..., 0], rel[..., 1]).ravel()

        mouth_mag = _rel_mag(_mouth_bounds(box, h_img, w_img))
        if mouth_mag.size == 0 or float(np.percentile(mouth_mag, 90)) <= min_mouth_rel_px:
            stiff_flags.append(False)
            continue
        upper_mag = _rel_mag(_upper_face_bounds(box, h_img, w_img))
        r_up = float(np.percentile(upper_mag, 90)) / max(float(fw), 1.0)
        rho = float(np.median(upper_mag)) / max(float(np.median(mouth_mag)), 1e-6)
        r_uppers.append(r_up)
        rhos.append(rho)
        stiff_flags.append(r_up < 0.00035 and rho < 0.05)

    if not r_uppers:
        return {
            "active_frames": 0, "r_upper": None, "rho": None, "stiff_duration_s": 0.0,
            "camera_compensated_frames": cam_comp_n, "codes": [], "fails": [], "warnings": [], "verdict": "SKIP",
        }

    med_r_up = float(np.median(r_uppers))
    med_rho = float(np.median(rhos))
    stiff_dur_s = float(sum(stiff_flags)) / float(fps)
    codes: list[str] = []
    fails: list[str] = []
    warnings: list[str] = []
    if med_r_up < 0.00035 and med_rho < 0.05 and stiff_dur_s >= min_fail_s:
        codes.append("STIFF_UPPER_FACE")
        fails.append(
            f"STIFF_UPPER_FACE: R_upper={med_r_up:.6f} (<0.00035) and rho={med_rho:.4f} (<0.05) "
            f"across {stiff_dur_s:.2f}s of active speech"
        )
    elif med_r_up < 0.00045 and med_rho < 0.10:
        warnings.append(f"LOW_UPPER_FACE_LIVELINESS: R_upper={med_r_up:.6f}, rho={med_rho:.4f}")

    return {
        "active_frames": len(r_uppers),
        "r_upper": round(med_r_up, 6),
        "rho": round(med_rho, 4),
        "stiff_duration_s": round(stiff_dur_s, 3),
        "camera_compensated_frames": cam_comp_n,
        "codes": codes,
        "fails": fails,
        "warnings": warnings,
        "verdict": "FAIL" if fails else ("WARN" if warnings else "PASS"),
    }


def audio_hf_air_check(
    media_path: Path | str | None = None,
    *,
    samples_override: np.ndarray | None = None,
    sample_rate_override: int | None = None,
) -> dict[str, Any]:
    """Check sample_rate >= 44.1 kHz + noise-subtracted 8.0 kHz brick-wall Nyquist cliff (immune to room tone & deep voices)."""
    if samples_override is not None and sample_rate_override is not None:
        sr = int(sample_rate_override)
        samples = np.asarray(samples_override, dtype=np.float64)
        if samples.ndim > 1:
            samples = samples.mean(axis=1)
    else:
        assert media_path is not None
        p = Path(media_path)
        info = probe(p)
        sr = int(info.get("sample_rate") or 0)
        if sr <= 0:
            return {"sample_rate": 0, "verdict": "SKIP", "codes": [], "fails": [], "detail": "no audio stream"}
        if sr < 44100:
            return {
                "sample_rate": sr,
                "delta_cliff_db": None,
                "hf_rel_speech_db": None,
                "hf_abs_dbfs": None,
                "codes": ["AUDIO_BANDWIDTH_DEGRADED"],
                "fails": [f"AUDIO_BANDWIDTH_DEGRADED: sample_rate={sr} Hz < 44100 Hz"],
                "verdict": "FAIL",
            }
        raw = run([
            tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(p),
            "-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-",
        ]).stdout
        samples = np.frombuffer(raw, "<f4").astype(np.float64)

    if sr < 44100:
        return {
            "sample_rate": sr,
            "delta_cliff_db": None,
            "hf_rel_speech_db": None,
            "hf_abs_dbfs": None,
            "codes": ["AUDIO_BANDWIDTH_DEGRADED"],
            "fails": [f"AUDIO_BANDWIDTH_DEGRADED: sample_rate={sr} Hz < 44100 Hz"],
            "verdict": "FAIL",
        }
    n_fft = 2048
    hop = n_fft // 2
    if len(samples) < n_fft:
        return {"sample_rate": sr, "verdict": "SKIP", "codes": [], "fails": [], "detail": "audio too short"}

    win = np.hanning(n_fft)
    win_norm = float(np.sum(win * win))
    frames = np.lib.stride_tricks.sliding_window_view(samples, n_fft)[::hop]
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-18)
    rms_db = 20.0 * np.log10(rms)
    specs = (np.abs(np.fft.rfft(frames * win, axis=1)) ** 2) / (win_norm * n_fft)

    # Estimate unbiased Welch noise PSD from quietest 20% frames (or <-45 dBFS) and subtract 1.5x P_noise
    sil_thresh = min(-45.0, float(np.percentile(rms_db, 20)))
    sil_mask = rms_db <= sil_thresh
    p_noise = np.mean(specs[sil_mask], axis=0) if np.any(sil_mask) else np.zeros(specs.shape[1], dtype=np.float64)

    act_thresh = max(-38.0, float(np.percentile(rms_db, 75)) - 18.0)
    act_mask = rms_db >= act_thresh
    if not np.any(act_mask):
        return {"sample_rate": sr, "verdict": "SKIP", "codes": [], "fails": [], "detail": "no active speech frames"}
    p_speech = np.mean(specs[act_mask], axis=0)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    speech_band = (freqs >= 300.0) & (freqs <= 3400.0)
    mid_band = (freqs >= 5500.0) & (freqs <= 7600.0)
    hi_band = (freqs >= 8200.0) & (freqs <= min(15000.0, 0.48 * sr))

    # Band-integrated spectral subtraction avoids bin-wise max(0) rectification bias on room tone
    e_speech = max(float(np.mean(p_speech[speech_band]) - 1.5 * np.mean(p_noise[speech_band])), 1e-18) if np.any(speech_band) else 1e-18
    e_mid = max(float(np.mean(p_speech[mid_band]) - 1.5 * np.mean(p_noise[mid_band])), 1e-18) if np.any(mid_band) else 1e-18
    e_hi = max(float(np.mean(p_speech[hi_band]) - 1.5 * np.mean(p_noise[hi_band])), 1e-18) if np.any(hi_band) else 1e-18
    n_hi = int(np.sum(hi_band))
    e_hi_total = e_hi * float(n_hi) * 2.0

    delta_cliff_db = float(10.0 * np.log10(e_hi / max(e_mid, 1e-18)))
    hf_rel_speech_db = float(10.0 * np.log10(e_hi / max(e_speech, 1e-18)))
    hf_abs_dbfs = float(10.0 * np.log10(max(e_hi_total, 1e-18)))

    codes: list[str] = []
    fails: list[str] = []
    if delta_cliff_db < -32.0 and (hf_rel_speech_db < -55.0 or hf_abs_dbfs < -60.0):
        codes.append("AUDIO_BANDWIDTH_DEGRADED")
        fails.append(
            f"AUDIO_BANDWIDTH_DEGRADED: 8 kHz Nyquist brick-wall cliff {delta_cliff_db:.1f} dB (< -32 dB) "
            f"with net HF rel={hf_rel_speech_db:.1f} dB / abs={hf_abs_dbfs:.1f} dBFS"
        )
    return {
        "sample_rate": sr,
        "delta_cliff_db": round(delta_cliff_db, 2),
        "hf_rel_speech_db": round(hf_rel_speech_db, 2),
        "hf_abs_dbfs": round(hf_abs_dbfs, 2),
        "codes": codes,
        "fails": fails,
        "verdict": "FAIL" if fails else "PASS",
    }


def _is_true_bilabial_event(ev: Mapping[str, Any]) -> bool:
    """Strictly match true bilabial stops/nasals b/p/m (explicitly exclude labiodental f/v)."""
    phon = str(ev.get("phoneme", "")).strip().lower()
    if phon:
        return phon in BILABIAL_PHONEMES
    word = str(ev.get("word") or ev.get("text") or "").strip()
    if not word:
        return False
    if word[0] in _CJK_BILABIAL_CHARS:
        return True
    return bool(_LATIN_BILABIAL_PREFIX.match(word))


def extract_mouth_aperture(frames_gray: Sequence[np.ndarray], face_boxes: Sequence[Box | None]) -> np.ndarray:
    """Pure-CPU proxy for vertical inner-lip aperture from mouth ROI dark-cavity height/contrast."""
    out = np.zeros(len(frames_gray), dtype=np.float64)
    for i, (gray, box) in enumerate(zip(frames_gray, face_boxes)):
        if box is None:
            continue
        crop = _mouth_crop(gray, box).astype(np.float64)
        # Inner-lip dark cavity occupies middle horizontal strip (cols 8..24); lower intensity rows indicate open mouth
        inner = crop[:, 8:24]
        row_darkness = np.maximum(0.0, float(np.percentile(crop, 75)) - inner.mean(axis=1))
        out[i] = float(np.sum(row_darkness > max(8.0, 0.35 * row_darkness.max(initial=0.0))))
    return out


def bilabial_closure_check(
    aperture_series: Sequence[float] | np.ndarray,
    fps: float,
    events: Sequence[Mapping[str, Any]],
    *,
    mode: Literal["word", "phoneme"] = "word",
) -> dict[str, Any]:
    """Check lip closure on true bilabial b/p/m onsets within asymmetric physiological window [-0.10s, +0.04/+0.10s]."""
    a = np.asarray(aperture_series, dtype=np.float64)
    if a.size < 4 or fps <= 0:
        return {"mode": mode, "events_checked": 0, "hit_rate": None, "median_offset_frames": None, "codes": [], "fails": [], "verdict": "SKIP"}

    bilabials = [ev for ev in events if _is_true_bilabial_event(ev) and ev.get("start") is not None]
    if not bilabials:
        return {"mode": mode, "events_checked": 0, "hit_rate": None, "median_offset_frames": None, "codes": [], "fails": [], "verdict": "SKIP"}

    p15, p85 = float(np.percentile(a, 15)), float(np.percentile(a, 85))
    closure_thresh = p15 + 0.15 * (p85 - p15)
    pre_s = 0.10
    post_s = 0.10 if mode == "word" else 0.04
    max_med_frames = 2.0 if mode == "word" else 1.0

    hits = 0
    offsets_f: list[float] = []
    details: list[dict[str, Any]] = []
    for ev in bilabials:
        t_onset = float(ev["start"])
        i0 = max(0, int(np.floor((t_onset - pre_s) * fps)))
        i1 = min(len(a) - 1, int(np.ceil((t_onset + post_s) * fps)))
        if i1 < i0:
            continue
        seg = a[i0:i1 + 1]
        rel_idx = int(np.argmin(seg))
        best_i = i0 + rel_idx
        a_min = float(seg[rel_idx])
        hit = a_min <= closure_thresh + 1e-9
        off_f = abs(best_i - t_onset * fps)
        if hit:
            hits += 1
        offsets_f.append(off_f)
        details.append({
            "label": str(ev.get("phoneme") or ev.get("word") or ev.get("text") or ""),
            "onset_s": round(t_onset, 4),
            "min_frame": best_i,
            "a_min": round(a_min, 4),
            "hit": hit,
            "offset_frames": round(off_f, 3),
        })

    checked = len(details)
    if checked == 0:
        return {"mode": mode, "events_checked": 0, "hit_rate": None, "median_offset_frames": None, "codes": [], "fails": [], "verdict": "SKIP"}
    hit_rate = hits / float(checked)
    med_off = float(np.median(offsets_f))
    codes: list[str] = []
    fails: list[str] = []
    if hit_rate < 0.80 or med_off > max_med_frames:
        codes.append("BILABIAL_CLOSURE_MISMATCH")
        fails.append(
            f"BILABIAL_CLOSURE_MISMATCH ({mode}): hit_rate={hit_rate:.1%} (<80%) or "
            f"median_offset={med_off:.2f}f (>{max_med_frames:.1f}f)"
        )
    return {
        "mode": mode,
        "events_checked": checked,
        "hits": hits,
        "hit_rate": round(hit_rate, 4),
        "median_offset_frames": round(med_off, 3),
        "closure_threshold": round(closure_thresh, 4),
        "details": details,
        "codes": codes,
        "fails": fails,
        "verdict": "FAIL" if fails else "PASS",
    }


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
    strict_naturalness: bool = False,
    words_json: Path | str | None = None,
    phonemes: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run CPU lip-activity sync check on a local video file (or a [start_s, start_s+duration_s] shot span).

    `mouth_roi`: optional normalized (x0, y0, x1, y1) box in [0..1] bypassing face detection when caller already knows ROI.
    `face_detector`: optional custom detector `(gray) -> list[(x, y, w, h)]`; if None and `use_default_detector` is True, uses OpenCV Haar.
    `audio_path`: optional isolated speech audio track (avoids BGM masking lip-sync cross-correlation).
    `strict_naturalness`: enable v7.0.0 RANSAC upper-face liveliness, 8 kHz HF air check, and b/p/m bilabial closure checks.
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
    frames_buf: list[np.ndarray] = []
    boxes_buf: list[Box | None] = []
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
                    tracked_box = max(boxes, key=lambda b: b[2] * b[3])
                    face_hits += 1
            elif tracked_box is not None:
                face_hits += 1
            crop = _mouth_crop(gray, tracked_box) if tracked_box is not None else None

        if strict_naturalness:
            frames_buf.append(gray)
            boxes_buf.append(tracked_box)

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

    naturalness: dict[str, Any] | None = None
    if strict_naturalness:
        live = liveliness_flow_check(frames_buf, boxes_buf, s_arr, fps)
        hf_air = audio_hf_air_check(aud if aud is not None else video)
        ev_list: Sequence[Mapping[str, Any]] = ()
        mode_b: Literal["word", "phoneme"] = "word"
        if phonemes is not None:
            ev_list, mode_b = phonemes, "phoneme"
        elif words_json is not None and Path(words_json).is_file():
            raw_w = json.loads(Path(words_json).read_text(encoding="utf-8"))
            ev_list = raw_w.get("words", raw_w) if isinstance(raw_w, dict) else raw_w
            mode_b = "word"
        aperture = extract_mouth_aperture(frames_buf, boxes_buf) if ev_list else np.zeros(0, dtype=np.float64)
        bilab = bilabial_closure_check(aperture, fps, ev_list, mode=mode_b)
        for sub in (live, hf_air, bilab):
            codes.extend(sub.get("codes", []))
            fails.extend(sub.get("fails", []))
        naturalness = {"liveliness_flow": live, "audio_hf_air": hf_air, "bilabial_closure": bilab}

    result: dict[str, Any] = {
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
    if naturalness is not None:
        result["naturalness"] = naturalness
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge lip-sync", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--max-lag-ms", type=float, default=MAX_LAG_MS)
    ap.add_argument("--strict-naturalness", action="store_true", help="enable v7 RANSAC upper-face liveliness, 8 kHz HF air, and b/p/m bilabial closure checks")
    ap.add_argument("--words", type=Path, default=None, help="optional words.json for word-level b/p/m bilabial closure check")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        r = run_gate(a.video, max_lag_ms=a.max_lag_ms, strict_naturalness=a.strict_naturalness, words_json=a.words)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
