"""Neutral D65 CIELAB ΔE00 color truth & motion-immune single-frame exposure flash jump QA gate.

  reelforge color-truth VIDEO.mp4 [--timeline TIMELINE.json] [--ref-rgb R,G,B --roi x0,y0,x1,y1] [--json]

Strictly avoids OpenCV 8-bit Lab scaling errors by converting float32 sRGB -> linear D65 XYZ -> exact IEEE
CIELAB (L* in [0,100], a*,b* in [-128,127]) with Sharma-Wu-Dalal CIEDE2000 (ΔE00) and optional Bradford
chromatic adaptation. Masks legal hard-cut boundaries and uses local 10-frame sliding MAD median + luminance
step/pulse criteria so high-motion shots never false-trigger while 1-frame exposure flashes are caught exactly.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from reelforge.media import decode, is_media, probe

# D65 2-degree standard illuminant reference white (Y=1.0)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=np.float64)
_SRGB_TO_XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float64)
_BRADFORD = np.array([
    [0.8951000, 0.2664000, -0.1614000],
    [-0.7502000, 1.7135000, 0.0367000],
    [0.0389000, -0.0685000, 1.0296000],
], dtype=np.float64)
_BRADFORD_INV = np.linalg.inv(_BRADFORD)


def srgb_to_xyz_d65(rgb: np.ndarray, *, normalized: bool | None = None) -> np.ndarray:
    """Convert sRGB (uint8/0..255 when normalized=False, or float 0..1 when normalized=True) to linear D65 XYZ."""
    raw = np.asarray(rgb)
    arr = raw.astype(np.float32)
    if normalized is False:
        arr = arr / 255.0
    elif normalized is None and (arr.max(initial=0.0) > 1.0001 or raw.dtype == np.uint8):
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0).astype(np.float64)
    linear = np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)
    return linear @ _SRGB_TO_XYZ.T


def bradford_adapt_xyz(xyz: np.ndarray, src_white_xyz: np.ndarray, dst_white_xyz: np.ndarray = _D65_WHITE) -> np.ndarray:
    """Bradford chromatic adaptation transform from measured scene whitepoint to D65."""
    src_w = np.asarray(src_white_xyz, dtype=np.float64)
    dst_w = np.asarray(dst_white_xyz, dtype=np.float64)
    if src_w[1] > 1e-9:
        src_w = src_w / src_w[1]
    cone_src = _BRADFORD @ src_w
    cone_dst = _BRADFORD @ dst_w
    scale = np.diag(cone_dst / np.maximum(cone_src, 1e-9))
    mat = _BRADFORD_INV @ scale @ _BRADFORD
    return np.asarray(xyz, dtype=np.float64) @ mat.T


def xyz_to_lab_d65(xyz: np.ndarray) -> np.ndarray:
    """Convert D65 XYZ to exact CIE L*a*b* (L* in [0,100], a*,b* in [-128,127])."""
    scaled = np.asarray(xyz, dtype=np.float64) / _D65_WHITE
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(scaled > eps, np.cbrt(np.maximum(scaled, 0.0)), (kappa * scaled + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def rgb_to_lab_d65(
    rgb: np.ndarray,
    *,
    white_ref_rgb: np.ndarray | None = None,
    normalized: bool | None = None,
) -> np.ndarray:
    """Convert sRGB (0..255 or 0..1) to float64 CIE L*a*b* with optional Bradford whitepoint adaptation."""
    xyz = srgb_to_xyz_d65(rgb, normalized=normalized)
    if white_ref_rgb is not None:
        src_white = srgb_to_xyz_d65(np.asarray(white_ref_rgb, dtype=np.float32), normalized=normalized)
        xyz = bradford_adapt_xyz(xyz, src_white)
    return xyz_to_lab_d65(xyz)


def ciede2000(lab1: Sequence[float] | np.ndarray, lab2: Sequence[float] | np.ndarray) -> float:
    """Exact Sharma-Wu-Dalal (2005) CIEDE2000 color difference ΔE00 between two CIE L*a*b* triples."""
    L1, a1, b1 = map(float, lab1)
    L2, a2, b2 = map(float, lab2)
    C1 = math.hypot(a1, b1)
    C2 = math.hypot(a2, b2)
    C_bar = 0.5 * (C1 + C2)
    C_bar7 = C_bar ** 7
    G = 0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 + 25.0 ** 7))) if C_bar > 0 else 0.0
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = math.hypot(a1p, b1), math.hypot(a2p, b2)

    def _hp(ap: float, bp: float) -> float:
        if abs(ap) < 1e-12 and abs(bp) < 1e-12:
            return 0.0
        ang = math.degrees(math.atan2(bp, ap))
        return ang + 360.0 if ang < 0.0 else ang

    h1p, h2p = _hp(a1p, b1), _hp(a2p, b2)
    dLp = L2 - L1
    dCp = C2p - C1p
    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        dh = h2p - h1p
        if abs(dh) <= 180.0:
            dhp = dh
        elif dh > 180.0:
            dhp = dh - 360.0
        else:
            dhp = dh + 360.0
    dHp = 2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp))

    L_bar_p = 0.5 * (L1 + L2)
    C_bar_p = 0.5 * (C1p + C2p)
    if C1p * C2p == 0.0:
        h_bar_p = h1p + h2p
    elif abs(h1p - h2p) <= 180.0:
        h_bar_p = 0.5 * (h1p + h2p)
    elif h1p + h2p < 360.0:
        h_bar_p = 0.5 * (h1p + h2p + 360.0)
    else:
        h_bar_p = 0.5 * (h1p + h2p - 360.0)

    T = (
        1.0
        - 0.17 * math.cos(math.radians(h_bar_p - 30.0))
        + 0.24 * math.cos(math.radians(2.0 * h_bar_p))
        + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0))
        - 0.20 * math.cos(math.radians(4.0 * h_bar_p - 63.0))
    )
    d_theta = 30.0 * math.exp(-(((h_bar_p - 275.0) / 25.0) ** 2))
    C_bar_p7 = C_bar_p ** 7
    R_C = 2.0 * math.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7))
    L50_sq = (L_bar_p - 50.0) ** 2
    S_L = 1.0 + (0.015 * L50_sq) / math.sqrt(20.0 + L50_sq)
    S_C = 1.0 + 0.045 * C_bar_p
    S_H = 1.0 + 0.015 * C_bar_p * T
    R_T = -math.sin(math.radians(2.0 * d_theta)) * R_C

    term_L = dLp / S_L
    term_C = dCp / S_C
    term_H = dHp / S_H
    return math.sqrt(term_L * term_L + term_C * term_C + term_H * term_H + R_T * term_C * term_H)


def _mean_roi_rgb(frame_bgr: np.ndarray, roi: tuple[float, float, float, float]) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    x0, y0, x1, y1 = roi
    ix0 = max(0, min(w - 1, int(round(x0 * w))))
    iy0 = max(0, min(h - 1, int(round(y0 * h))))
    ix1 = max(ix0 + 1, min(w, int(round(x1 * w))))
    iy1 = max(iy0 + 1, min(h, int(round(y1 * h))))
    patch_bgr = frame_bgr[iy0:iy1, ix0:ix1].astype(np.float32)
    mean_bgr = patch_bgr.mean(axis=(0, 1))
    return np.array([mean_bgr[2], mean_bgr[1], mean_bgr[0]], dtype=np.float32)


def cielab_color_truth_check(
    frame_bgr: np.ndarray,
    ref_rgb: tuple[float, float, float],
    *,
    roi: tuple[float, float, float, float] = (0.25, 0.25, 0.75, 0.75),
    white_ref_roi: tuple[float, float, float, float] | None = None,
    cgi_passthrough: bool = False,
    max_de00: float | None = None,
) -> dict[str, Any]:
    """Measure exact float32 D65 CIELAB ΔE00 between a video frame ROI and reference sRGB color."""
    limit = (1.0 if cgi_passthrough else 3.5) if max_de00 is None else float(max_de00)
    measured_rgb = _mean_roi_rgb(frame_bgr, roi)
    white_rgb = _mean_roi_rgb(frame_bgr, white_ref_roi) if white_ref_roi is not None else None
    lab_meas = rgb_to_lab_d65(measured_rgb, white_ref_rgb=white_rgb, normalized=False)
    lab_ref = rgb_to_lab_d65(np.asarray(ref_rgb, dtype=np.float32), normalized=False)
    de00 = ciede2000(lab_meas, lab_ref)
    fails = []
    if de00 > limit:
        code = "CGI_LUT_CONTAMINATION" if cgi_passthrough else "COLOR_TRUTH_SHIFT"
        fails.append(f"{code}: CIEDE2000 ΔE00={de00:.3f} exceeds limit {limit:.2f}")
    return {
        "measured_rgb": [round(float(v), 2) for v in measured_rgb],
        "reference_rgb": [round(float(v), 2) for v in ref_rgb],
        "white_adapted": white_ref_roi is not None,
        "lab_measured": [round(float(v), 3) for v in lab_meas],
        "lab_reference": [round(float(v), 3) for v in lab_ref],
        "delta_e00": round(float(de00), 4),
        "max_de00": limit,
        "cgi_passthrough": cgi_passthrough,
        "fails": fails,
        "verdict": "FAIL" if fails else "PASS",
    }


def _is_auto_hard_cut(prev_bgr: np.ndarray, cur_bgr: np.ndarray) -> bool:
    """Detect legal scene cuts via HSV Bhattacharyya distance > 0.35 OR luma-normalized NCC < 0.85."""
    hsv0 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2HSV)
    hsv1 = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)
    h0 = cv2.calcHist([hsv0], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)
    h1 = cv2.calcHist([hsv1], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)
    cv2.normalize(h0, h0, alpha=1.0, norm_type=cv2.NORM_L1)
    cv2.normalize(h1, h1, alpha=1.0, norm_type=cv2.NORM_L1)
    bhatt = float(cv2.compareHist(h0, h1, cv2.HISTCMP_BHATTACHARYYA))
    if bhatt > 0.35:
        return True

    g0 = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    g1 = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)
    s0, s1 = float(g0.std()), float(g1.std())
    if s0 > 2.0 and s1 > 2.0:
        ncc = float(np.mean(((g0 - g0.mean()) / s0) * ((g1 - g1.mean()) / s1)))
        if ncc < 0.85:
            return True
    return False


def exposure_jump_check(
    frames_bgr: Sequence[np.ndarray],
    *,
    cut_frames: Sequence[int] | None = None,
    mad_floor: float = 3.5,
    spike_ratio: float = 3.2,
    luma_rel_thresh: float = 0.15,
) -> dict[str, Any]:
    """Detect within-shot single-frame exposure flash jumps without false-triggering on high-motion shots."""
    n = len(frames_bgr)
    if n < 4:
        return {"frames_analyzed": n, "jumps": [], "max_within_shot_mad": 0.0, "fails": [], "verdict": "PASS"}

    # Identify shot boundaries (either explicit timeline cut_frames +/-2 mask or auto Bhattacharyya/NCC segmentation)
    masked: set[int] = set()
    auto_cuts: list[int] = []
    if cut_frames is not None:
        for cf in cut_frames:
            for d in range(-2, 3):
                if 0 <= int(cf) + d < n:
                    masked.add(int(cf) + d)
    else:
        for t in range(1, n):
            if _is_auto_hard_cut(frames_bgr[t - 1], frames_bgr[t]):
                auto_cuts.append(t)
                for d in range(-2, 3):
                    if 0 <= t + d < n:
                        masked.add(t + d)

    # Compute per-frame inter-frame pixel MAD and full-frame luminance median Y_t
    mads = np.zeros(n, dtype=np.float64)
    y_med = np.zeros(n, dtype=np.float64)
    prev_gray: np.ndarray | None = None
    for t, f in enumerate(frames_bgr):
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float64)
        y_med[t] = float(np.median(gray))
        if prev_gray is not None:
            mads[t] = float(np.abs(gray - prev_gray).mean())
        prev_gray = gray

    jumps: list[dict[str, Any]] = []
    max_mad = 0.0
    for t in range(1, n - 1):
        if t in masked:
            continue
        mad_t = float(mads[t])
        if mad_t > max_mad:
            max_mad = mad_t
        # Local 10-frame sliding median m_t excluding t and masked cut frames
        neighbors = [float(mads[t + k]) for k in range(-5, 6) if k != 0 and 1 <= t + k < n and (t + k) not in masked]
        m_t = float(np.median(neighbors)) if neighbors else 0.0
        spike_thresh = max(mad_floor, spike_ratio * m_t)

        denom = max(float(y_med[t - 1]), 16.0)
        step_rel = abs(float(y_med[t]) - float(y_med[t - 1])) / denom
        pulse_rel = abs(float(y_med[t]) - 0.5 * (float(y_med[t - 1]) + float(y_med[t + 1]))) / denom
        if mad_t > spike_thresh and (step_rel >= luma_rel_thresh or pulse_rel >= luma_rel_thresh):
            jumps.append({
                "frame": t,
                "mad": round(mad_t, 3),
                "local_median_mad": round(m_t, 3),
                "spike_threshold": round(spike_thresh, 3),
                "luma_step_rel": round(step_rel, 4),
                "luma_pulse_rel": round(pulse_rel, 4),
                "y_prev": round(float(y_med[t - 1]), 2),
                "y_curr": round(float(y_med[t]), 2),
                "y_next": round(float(y_med[t + 1]), 2),
            })

    fails = [
        f"EXPOSURE_FLASH_JUMP: frame {j['frame']} MAD={j['mad']:.2f} (> {j['spike_threshold']:.2f}) "
        f"with luma jump step={j['luma_step_rel']:.1%} / pulse={j['luma_pulse_rel']:.1%}"
        for j in jumps
    ]
    return {
        "frames_analyzed": n,
        "auto_cuts_masked": auto_cuts,
        "max_within_shot_mad": round(max_mad, 3),
        "jumps": jumps,
        "fails": fails,
        "verdict": "FAIL" if fails else "PASS",
    }


def run_gate(
    video_path: Path | str,
    *,
    timeline_path: Path | str | None = None,
    ref_rgb: tuple[float, float, float] | None = None,
    roi: tuple[float, float, float, float] = (0.25, 0.25, 0.75, 0.75),
    white_ref_roi: tuple[float, float, float, float] | None = None,
    cgi_passthrough: bool = False,
    max_de00: float | None = None,
    sample_frame: int | None = None,
) -> dict[str, Any]:
    """Run exposure flash jump detection and optional D65 CIELAB ΔE00 color truth check on a video."""
    vid = Path(video_path)
    if not vid.is_file() or not is_media(vid):
        raise ValueError(f"video file missing or not valid media: {vid}")
    info = probe(vid)
    scale = min(1.0, 320.0 / max(1, max(info["width"], info["height"])))
    sw = max(32, round(info["width"] * scale / 2) * 2)
    sh = max(32, round(info["height"] * scale / 2) * 2)
    frames = list(decode(vid, sw, sh, gray=False))

    cut_frames: list[int] | None = None
    if timeline_path is not None:
        tl = json.loads(Path(timeline_path).read_text(encoding="utf-8"))
        cut_frames = [int(c["first"]) for c in (tl.get("cuts") or []) if isinstance(c, dict) and int(c.get("first", 0)) > 0]

    exp = exposure_jump_check(frames, cut_frames=cut_frames)
    fails = list(exp["fails"])

    color_res: dict[str, Any] | None = None
    if ref_rgb is not None and frames:
        idx = (len(frames) // 2) if sample_frame is None else max(0, min(len(frames) - 1, int(sample_frame)))
        color_res = cielab_color_truth_check(
            frames[idx], ref_rgb, roi=roi, white_ref_roi=white_ref_roi,
            cgi_passthrough=cgi_passthrough, max_de00=max_de00,
        )
        fails.extend(color_res["fails"])

    return {
        "video": vid.name,
        "exposure_check": exp,
        "color_truth": color_res,
        "fails": fails,
        "verdict": "FAIL" if fails else "PASS",
    }


def _parse_csv_floats(text: str, n: int) -> tuple[float, ...]:
    parts = [float(x.strip()) for x in text.split(",")]
    if len(parts) != n:
        raise ValueError(f"expected {n} comma-separated numbers, got {text!r}")
    return tuple(parts)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge color-truth", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--timeline", type=Path, default=None)
    ap.add_argument("--ref-rgb", default=None, help="target sRGB R,G,B (0..255)")
    ap.add_argument("--roi", default="0.25,0.25,0.75,0.75", help="normalized x0,y0,x1,y1")
    ap.add_argument("--white-ref-roi", default=None, help="optional normalized x0,y0,x1,y1 for Bradford adaptation")
    ap.add_argument("--cgi-passthrough", action="store_true")
    ap.add_argument("--max-de00", type=float, default=None)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        ref = _parse_csv_floats(a.ref_rgb, 3) if a.ref_rgb else None
        roi = _parse_csv_floats(a.roi, 4)
        wroi = _parse_csv_floats(a.white_ref_roi, 4) if a.white_ref_roi else None
        r = run_gate(
            a.video, timeline_path=a.timeline, ref_rgb=ref, roi=roi,  # type: ignore[arg-type]
            white_ref_roi=wroi, cgi_passthrough=a.cgi_passthrough, max_de00=a.max_de00,  # type: ignore[arg-type]
        )
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.exit(main())
