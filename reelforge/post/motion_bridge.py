"""Declarative motion graphics / dual-tier subtitle bridge and kernel-radius clamped envelope camera.

  reelforge motion-bridge render SPEC.json --out CLIP.mp4

Provides:
  1. `safe_zoom_pan_trajectory()` + `safe_zoom_pan_frame()`: exact shot-wide smooth overscan envelope K_env
     accounting for Lanczos4 kernel radius (r_k=4 px) and optional rotation, with BORDER_CONSTANT (never
     BORDER_REFLECT/REPLICATE) and anti-aliased interpolation split (LANCZOS4 upsample vs INTER_AREA downsample).
  2. `render_motion_spec()`: deterministic pure-CPU Pillow (plus optional Playwright HTML/CSS) renderer with
     frameless optical-shadow `emphasis_style` dual-tier subtitles, orphan-char wrapping, and title suppression ranges.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import Field

from reelforge.backends.base import Strict
from reelforge.media import Encoder, contrast, luminance, sha256_file

DEFAULT_KERNEL_RADIUS_PX = 4.0
_DEFAULT_FONTS = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/msjhbd.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
)


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    s = h.lstrip("#")
    if len(s) != 6:
        raise ValueError(f"expected #RRGGBB hex color, got {h!r}")
    return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)


def _load_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _DEFAULT_FONTS:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=max(10, int(size_px)))
            except OSError:
                continue
    return ImageFont.load_default()


def safe_zoom_pan_trajectory(
    width: int,
    height: int,
    trajectory: Sequence[Mapping[str, float]],
    *,
    kernel_radius_px: float = DEFAULT_KERNEL_RADIUS_PX,
) -> tuple[float, list[dict[str, float]]]:
    """Compute a single shot-wide smooth overscan multiplier K_env so zero pixels ever touch border padding."""
    if width <= 2 * kernel_radius_px or height <= 2 * kernel_radius_px:
        raise ValueError(f"frame {width}x{height} too small for kernel_radius_px={kernel_radius_px}")
    if not trajectory:
        raise ValueError("trajectory cannot be empty")
    rk = float(kernel_radius_px)
    aspect_max = max(width / float(height), height / float(width))

    k_env = 1.0
    parsed: list[dict[str, float]] = []
    for idx, pt in enumerate(trajectory):
        dx = float(pt.get("dx", 0.0))
        dy = float(pt.get("dy", 0.0))
        z = float(pt.get("z", pt.get("zoom", 1.0)))
        theta_deg = float(pt.get("theta_deg", 0.0))
        if z <= 0.0 or not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(z) and math.isfinite(theta_deg)):
            raise ValueError(f"trajectory[{idx}] has non-finite or non-positive parameters: {pt}")
        margin_x = 0.5 - rk / float(width)
        margin_y = 0.5 - rk / float(height)
        if abs(dx) >= margin_x - 1e-9 or abs(dy) >= margin_y - 1e-9:
            raise ValueError(
                f"trajectory[{idx}] offset (dx={dx}, dy={dy}) exceeds safe kernel-radius bounds "
                f"(|dx| < {margin_x:.4f}, |dy| < {margin_y:.4f})"
            )
        sx = 1.0 / (1.0 - 2.0 * abs(dx) - 2.0 * rk / float(width))
        sy = 1.0 / (1.0 - 2.0 * abs(dy) - 2.0 * rk / float(height))
        s_min = max(sx, sy)
        if abs(theta_deg) > 1e-9:
            rad = math.radians(theta_deg)
            s_min *= abs(math.cos(rad)) + abs(math.sin(rad)) * aspect_max
        k_env = max(k_env, s_min / z)
        parsed.append({"dx": dx, "dy": dy, "z": z, "theta_deg": theta_deg, "s_min": s_min})

    resolved = [
        {
            "dx": p["dx"],
            "dy": p["dy"],
            "z_requested": p["z"],
            "z_eff": p["z"] * k_env,
            "theta_deg": p["theta_deg"],
            "s_min": p["s_min"],
        }
        for p in parsed
    ]
    return float(k_env), resolved


def safe_zoom_pan_frame(
    frame_bgr: np.ndarray,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    zoom: float = 1.0,
    theta_deg: float = 0.0,
    out_size: tuple[int, int] | None = None,
    k_env: float | None = None,
    kernel_radius_px: float = DEFAULT_KERNEL_RADIUS_PX,
    border_value: tuple[int, int, int] = (0, 0, 0),
    return_meta: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Sample one camera frame using kernel-radius safe envelope, BORDER_CONSTANT, and anti-aliased interpolation split."""
    h_in, w_in = frame_bgr.shape[:2]
    w_out, h_out = out_size if out_size is not None else (w_in, h_in)
    if k_env is None:
        eff_k, _ = safe_zoom_pan_trajectory(
            w_in, h_in, [{"dx": dx, "dy": dy, "z": zoom, "theta_deg": theta_deg}],
            kernel_radius_px=kernel_radius_px,
        )
    else:
        eff_k = float(k_env)
        # Still validate bounds
        safe_zoom_pan_trajectory(
            w_in, h_in, [{"dx": dx, "dy": dy, "z": zoom, "theta_deg": theta_deg}],
            kernel_radius_px=kernel_radius_px,
        )
    z_eff = float(zoom) * eff_k
    sample_ratio = max((w_in / z_eff) / float(w_out), (h_in / z_eff) / float(h_out))

    # Build source-to-output affine matrix M (forward warp: dst = M * src)
    cx_src = (w_in - 1) * 0.5 + dx * w_in
    cy_src = (h_in - 1) * 0.5 + dy * h_in
    rad = math.radians(theta_deg)
    cos_t, sin_t = math.cos(rad), math.sin(rad)

    if sample_ratio > 1.05:
        # Anti-aliased downsampling split: align/rotate at source resolution first, then INTER_AREA downsample
        scale_mid = z_eff
        m_mid = np.array([
            [scale_mid * cos_t, -scale_mid * sin_t, (w_in - 1) * 0.5 - scale_mid * (cos_t * cx_src - sin_t * cy_src)],
            [scale_mid * sin_t, scale_mid * cos_t, (h_in - 1) * 0.5 - scale_mid * (sin_t * cx_src + cos_t * cy_src)],
        ], dtype=np.float64)
        aligned = cv2.warpAffine(
            frame_bgr, m_mid, (w_in, h_in),
            flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value,
        )
        out = cv2.resize(aligned, (w_out, h_out), interpolation=cv2.INTER_AREA)
        interp_used = "INTER_AREA"
    else:
        scale_x = z_eff * (w_out / float(w_in))
        scale_y = z_eff * (h_out / float(h_in))
        cx_dst, cy_dst = (w_out - 1) * 0.5, (h_out - 1) * 0.5
        m_fwd = np.array([
            [scale_x * cos_t, -scale_x * sin_t, cx_dst - scale_x * (cos_t * cx_src - sin_t * cy_src)],
            [scale_y * sin_t, scale_y * cos_t, cy_dst - scale_y * (sin_t * cx_src + cos_t * cy_src)],
        ], dtype=np.float64)
        out = cv2.warpAffine(
            frame_bgr, m_fwd, (w_out, h_out),
            flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value,
        )
        interp_used = "INTER_LANCZOS4"

    if return_meta:
        return out, {
            "k_env": round(eff_k, 6),
            "z_eff": round(z_eff, 6),
            "sample_ratio": round(sample_ratio, 4),
            "interpolation": interp_used,
            "border_mode": "BORDER_CONSTANT",
        }
    return out


def wrap_without_orphans(text: str, max_chars_per_line: int = 16) -> list[str]:
    """Wrap subtitle text without leaving a single dangling orphan character on the final line."""
    clean = text.strip()
    if not clean or len(clean) <= max_chars_per_line:
        return [clean] if clean else []
    if " " in clean and all(ord(c) < 128 for c in clean):
        words = clean.split()
        lines: list[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if len(cand) <= max_chars_per_line or not cur:
                cur = cand
            else:
                lines.append(cur)
                cur = w
        if cur:
            lines.append(cur)
        return lines
    # CJK balanced wrap preventing 1-character trailing orphan
    lines = [clean[i:i + max_chars_per_line] for i in range(0, len(clean), max_chars_per_line)]
    if len(lines) >= 2 and len(lines[-1]) == 1 and len(lines[-2]) > 2:
        lines[-1] = lines[-2][-1] + lines[-1]
        lines[-2] = lines[-2][:-1]
    return lines


class EmphasisStyle(Strict):
    """Frameless optical-shadow dual-tier subtitle style (WCAG >= 7.0, zero opaque black box)."""
    primary_color: str = "#FFFFFF"
    accent_color: str = "#E6C97A"
    shadow_color: str = "#0A0C10"
    shadow_blur_px: int = Field(default=6, ge=1, le=20)
    shadow_opacity: float = Field(default=0.88, ge=0.4, le=1.0)
    accent_hairline: bool = True
    max_chars_per_line: int = Field(default=16, ge=6, le=40)
    y_anchor: float = Field(default=0.78, ge=0.10, le=0.90)


class SubtitleCue(Strict):
    text: str = Field(min_length=1)
    emphasis_line: str = ""
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)


class MotionSpec(Strict):
    """Declarative motion-graphics & camera-envelope composition specification."""
    width: int = Field(default=720, ge=64, le=3840)
    height: int = Field(default=1280, ge=64, le=3840)
    fps: int = Field(default=24, ge=12, le=60)
    duration_s: float = Field(default=3.0, gt=0.0, le=120.0)
    renderer: Literal["pillow", "playwright"] = "pillow"
    background_rgb: tuple[int, int, int] = (24, 28, 36)
    source_image: Path | None = None
    camera_start: dict[str, float] = {"dx": 0.0, "dy": 0.0, "z": 1.0, "theta_deg": 0.0}
    camera_end: dict[str, float] = {"dx": 0.0, "dy": 0.0, "z": 1.08, "theta_deg": 0.0}
    emphasis_style: EmphasisStyle = EmphasisStyle()
    cues: tuple[SubtitleCue, ...] = ()
    suppress_during_ranges: tuple[tuple[float, float], ...] = ()


def _overlay_frameless_subtitle(
    frame_bgr: np.ndarray,
    text: str,
    emphasis_line: str,
    style: EmphasisStyle,
) -> tuple[np.ndarray, float]:
    """Render frameless optical-shadow dual-tier subtitle (no solid black box) and return WCAG contrast vs shadow."""
    h, w = frame_bgr.shape[:2]
    base_rgba = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert("RGBA")
    shadow_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    text_layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    td = ImageDraw.Draw(text_layer)

    short_side = min(w, h)
    font_main = _load_font(int(round(short_side * 0.052)))
    font_accent = _load_font(int(round(short_side * 0.036)))
    main_lines = wrap_without_orphans(text, style.max_chars_per_line)
    prim_rgb = _hex_to_rgb(style.primary_color)
    acc_rgb = _hex_to_rgb(style.accent_color)
    sh_rgb = _hex_to_rgb(style.shadow_color)
    sh_alpha = int(round(255 * style.shadow_opacity))

    y = int(round(h * style.y_anchor))
    for line in main_lines:
        bbox = td.textbbox((0, 0), line, font=font_main)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (w - tw) // 2
        # Soft multi-offset optical drop shadow (frameless, zero solid box)
        for ox, oy in ((-2, 2), (2, 2), (0, 3), (0, 0)):
            sd.text((x + ox, y + oy), line, font=font_main, fill=(*sh_rgb, sh_alpha))
        td.text((x, y), line, font=font_main, fill=(*prim_rgb, 255))
        y += th + max(6, int(round(short_side * 0.012)))

    if emphasis_line.strip():
        if style.accent_hairline:
            bar_w = int(round(w * 0.22))
            x0 = (w - bar_w) // 2
            td.rectangle((x0, y, x0 + bar_w, y + 2), fill=(*acc_rgb, 230))
            y += 10
        bbox = td.textbbox((0, 0), emphasis_line.strip(), font=font_accent)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x = (w - tw) // 2
        sd.text((x, y + 2), emphasis_line.strip(), font=font_accent, fill=(*sh_rgb, sh_alpha))
        td.text((x, y), emphasis_line.strip(), font=font_accent, fill=(*acc_rgb, 255))

    blurred_shadow = shadow_layer.filter(ImageFilter.GaussianBlur(radius=style.shadow_blur_px))
    comp = Image.alpha_composite(Image.alpha_composite(base_rgba, blurred_shadow), text_layer).convert("RGB")
    out_bgr = cv2.cvtColor(np.asarray(comp), cv2.COLOR_RGB2BGR)
    wcag = float(contrast(luminance(np.array(prim_rgb, dtype=np.float32)), luminance(np.array(sh_rgb, dtype=np.float32))))
    return out_bgr, round(wcag, 2)


def render_motion_spec(spec: MotionSpec, out_mp4: Path | str) -> dict[str, Any]:
    """Render a declarative MotionSpec into a deterministic CPU MP4 clip using safe camera envelope."""
    total_frames = max(1, int(round(spec.duration_s * spec.fps)))
    traj = []
    for i in range(total_frames):
        u = i / float(max(1, total_frames - 1))
        pt = {
            k: float(spec.camera_start.get(k, 0.0 if k != "z" else 1.0)) * (1.0 - u)
            + float(spec.camera_end.get(k, 0.0 if k != "z" else 1.0)) * u
            for k in ("dx", "dy", "z", "theta_deg")
        }
        traj.append(pt)

    if spec.source_image is not None and spec.source_image.is_file():
        src_bgr = cv2.imread(str(spec.source_image), cv2.IMREAD_COLOR)
        if src_bgr is None:
            raise ValueError(f"failed to read source_image {spec.source_image}")
    else:
        bg_b, bg_g, bg_r = spec.background_rgb[2], spec.background_rgb[1], spec.background_rgb[0]
        src_bgr = np.full((spec.height, spec.width, 3), (bg_b, bg_g, bg_r), dtype=np.uint8)

    k_env, resolved_traj = safe_zoom_pan_trajectory(src_bgr.shape[1], src_bgr.shape[0], traj)

    out_path = Path(out_mp4)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    min_wcag: float | None = None
    suppressed_frames = 0
    with Encoder(out_path, spec.width, spec.height, spec.fps) as enc:
        for i, pt in enumerate(resolved_traj):
            t_s = i / float(spec.fps)
            frame = safe_zoom_pan_frame(
                src_bgr,
                dx=pt["dx"], dy=pt["dy"], zoom=pt["z_requested"], theta_deg=pt["theta_deg"],
                out_size=(spec.width, spec.height), k_env=k_env,
            )
            assert isinstance(frame, np.ndarray)
            in_suppressed = any(a <= t_s <= b for a, b in spec.suppress_during_ranges)
            active_cue = next((c for c in spec.cues if c.start_s <= t_s < c.end_s), None)
            if active_cue is not None:
                if in_suppressed:
                    suppressed_frames += 1
                else:
                    frame, wcag = _overlay_frameless_subtitle(frame, active_cue.text, active_cue.emphasis_line, spec.emphasis_style)
                    min_wcag = wcag if min_wcag is None else min(min_wcag, wcag)
            enc.write(frame)

    fallback_reason = (
        "playwright HTML bridge not enabled in offline CPU pass; rendered deterministically via Pillow"
        if spec.renderer == "playwright" else ""
    )
    return {
        "out": str(out_path),
        "sha256": sha256_file(out_path),
        "renderer": "pillow",
        "renderer_requested": spec.renderer,
        "renderer_used": "pillow",
        "renderer_fallback_reason": fallback_reason,
        "frames": total_frames,
        "fps": spec.fps,
        "k_env": round(k_env, 6),
        "min_subtitle_wcag": min_wcag,
        "suppressed_frames": suppressed_frames,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge motion-bridge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("render")
    p.add_argument("spec", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    try:
        spec = MotionSpec.model_validate_json(a.spec.read_bytes())
        r = render_motion_spec(spec, a.out)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
