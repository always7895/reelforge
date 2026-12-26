"""Deterministic pure-CPU 2D animation and motion-graphics backend (NumPy + OpenCV + Pillow).

Every frame is a pure function of `(seed, frame_idx / fps)` with zero GPU, zero browser, and zero network calls.
Modes:
  - stick_figure: articulated 2D stick-figure kinematics, progressive whiteboard drawing, 8 Hz line boil, 3 canvases
  - manga_motion: diagonal polygon panel wipe-in, flash-safe radial/diagonal speedlines, speech bubble, damped shake, cadence hold
  - ken_burns_25d: smooth push/pull/pan, 3-plane 2.5D depth parallax, and commercial specular sheen sweep (motion_evidence="synthetic")
  - flat_infographic: crisp flat vector motion graphics (split title, radial gauge, checklist, packshot, 2.39:1 storyboard animatic, viral styles)
"""
from __future__ import annotations

import hashlib
import inspect
import math
import os
import re
import threading
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field

from reelforge import memory
from reelforge.cinema import CameraGrammar
from reelforge.media import Encoder, atomic_write_json, luminance, probe, read_image, sha256_file

from .base import BackendError, JobSpec, RenderBackend, RenderResult, Strict
from .threejs_fx import HEX, rgb

CACHE_VERSION = 1
_FONT_LOCK = threading.Lock()
_FONT_CANDIDATES = (
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/msjhbd.ttc",
    "C:/Windows/Fonts/msjh.ttc",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeui.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
)
_SHOT_SIZE_SCALE: dict[str, float] = {
    "ECU": 1.24, "macro": 1.28, "CU": 1.16, "MCU": 1.10,
    "MS": 1.04, "WS": 1.00, "EWS": 1.00, "OTS": 1.08, "POV": 1.06,
}
_METRIC_RX = re.compile(r"([+\-$€£¥]?\d+(?:[.,]\d+)?(?:\s?[%xXkKmMbB+])?)")

# 6 seed-indexed cohesive palettes per viral style so consecutive cuts stay distinct under HSV clustering
_VOX_PALS = (
    ("#EFE2C4", "#DEC798", "#1B1E24", "#F4C430", "#C94A38"),
    ("#D2EAE4", "#A6D4CA", "#142623", "#F5C542", "#0F766E"),
    ("#D4E2F4", "#A9C5EA", "#162133", "#FACC15", "#1D4ED8"),
    ("#F2DCD3", "#E2B7A6", "#261815", "#F4C430", "#B91C1C"),
    ("#DCEBD2", "#B7D5A4", "#192416", "#EAB308", "#3F6212"),
    ("#E2DAF2", "#C1B2E4", "#211A2E", "#F59E0B", "#6D28D9"),
)
_NOIR_PALS = (
    ("#2D3B56", "#4B6390", "#E8AF42", "#D44242"),
    ("#25454A", "#3F737B", "#F0B94D", "#E05A47"),
    ("#4C3A2C", "#785D47", "#F2C96B", "#C93B3B"),
    ("#4C2E3B", "#78495E", "#F0BC56", "#E5A93C"),
    ("#2B4736", "#467358", "#E8B84B", "#D94E41"),
    ("#3C3257", "#61518C", "#F2BE54", "#E04F5F"),
)
_POD_PALS = (
    ("#233452", "#3B5788", "#38BDF8", "#F59E0B"),
    ("#1E4244", "#357073", "#2DD4BF", "#FB7185"),
    ("#4A3624", "#75563B", "#FBBF24", "#60A5FA"),
    ("#3D2A52", "#634585", "#C084FC", "#34D399"),
    ("#224432", "#397053", "#4ADE80", "#F97316"),
    ("#4D2832", "#7A4050", "#FB7185", "#38BDF8"),
)
_KIN_PALS = (
    ("#222F4C", "#3A5080", "#FF4D3D", "#22D3EE"),
    ("#1F3E30", "#356952", "#A3E635", "#FACC15"),
    ("#4A2535", "#783E57", "#FBBF24", "#38BDF8"),
    ("#1E3E4A", "#33687A", "#FB7185", "#FDE047"),
    ("#342654", "#554087", "#F472B6", "#34D399"),
    ("#473824", "#735B3B", "#22D3EE", "#FB923C"),
)
_NOIR_PIN_LAYOUTS = (
    ((0.28, 0.30), (0.68, 0.46), (0.34, 0.63)),
    ((0.68, 0.29), (0.30, 0.47), (0.64, 0.63)),
    ((0.32, 0.28), (0.52, 0.46), (0.68, 0.63)),
    ((0.64, 0.28), (0.46, 0.47), (0.28, 0.62)),
    ((0.30, 0.31), (0.66, 0.35), (0.48, 0.61)),
    ((0.48, 0.28), (0.28, 0.55), (0.68, 0.58)),
)


def _bgr_tuple(hex_color: str) -> tuple[int, int, int]:
    r, g, b = rgb(hex_color)
    return (b, g, r)


def _rgb_tuple(hex_color: str) -> tuple[int, int, int]:
    return rgb(hex_color)


@lru_cache(maxsize=64)
def _load_font_cached(env_font: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (env_font, *_FONT_CANDIDATES):
        if path and Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    return ImageFont.load_default(size)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    return _load_font_cached(os.environ.get("REELFORGE_FONT", ""), max(10, int(size)))


@lru_cache(maxsize=256)
def _text_sprite(env_font: str, text: str, size: int, rgb_col: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Rasterize and cache a tight ROI text sprite as (inv_alpha_u16, premul_bgr_u16, ox, oy)."""
    with _FONT_LOCK:
        font = _load_font_cached(env_font, max(10, int(size)))
        l, t, r, b = font.getbbox(text)
        bw, bh = max(1, math.ceil(r - l) + 2), max(1, math.ceil(b - t) + 2)
        im = Image.new("L", (bw, bh), 0)
        ImageDraw.Draw(im).text((-l + 1, -t + 1), text, fill=255, font=font)
        a = np.asarray(im, dtype=np.uint16)[..., None]
    inv = np.uint16(255) - a
    fg = a * np.array((rgb_col[2], rgb_col[1], rgb_col[0]), dtype=np.uint16)
    return inv, fg, int(math.floor(l)) - 1, int(math.floor(t)) - 1


def _blit_text(
    img: np.ndarray,
    x: int,
    y: int,
    text: str,
    size: int,
    rgb_col: tuple[int, int, int],
    *,
    center: bool = False,
) -> None:
    """In-place ROI alpha composite of a cached Pillow text sprite (zero full-frame copy/BGR<->RGB)."""
    if not text:
        return
    inv, fg, ox, oy = _text_sprite(os.environ.get("REELFORGE_FONT", ""), text, max(10, int(size)), rgb_col)
    sh, sw = inv.shape[:2]
    h, w = img.shape[:2]
    dx = (x - sw // 2) if center else (x + ox)
    dy = (y - sh // 2) if center else (y + oy)
    x0, y0 = max(0, dx), max(0, dy)
    x1, y1 = min(w, dx + sw), min(h, dy + sh)
    if x0 >= x1 or y0 >= y1:
        return
    roi = img[y0:y1, x0:x1]
    sy0, sy1 = y0 - dy, y1 - dy
    sx0, sx1 = x0 - dx, x1 - dx
    roi[:] = ((roi.astype(np.uint16) * inv[sy0:sy1, sx0:sx1] + fg[sy0:sy1, sx0:sx1] + np.uint16(127)) // np.uint16(255)).astype(np.uint8)


def _blit_texts(img: np.ndarray, items: Sequence[tuple[int, int, str, int, tuple[int, int, int], bool]]) -> np.ndarray:
    for x, y, text, size, rgb_col, center in items:
        _blit_text(img, x, y, text, size, rgb_col, center=center)
    return img


def _ease_continuous(u: float) -> float:
    """Smooth ease-in-out with a strong non-zero slope floor (>= 0.65) so boundary frames never stall."""
    u = max(0.0, min(1.0, u))
    return 0.35 * (0.5 - 0.5 * math.cos(math.pi * u)) + 0.65 * u


def _ease_out_cubic(u: float) -> float:
    u = max(0.0, min(1.0, u))
    return 1.0 - (1.0 - u) ** 3


def _cover_fit(img_bgr: np.ndarray, width: int, height: int) -> np.ndarray:
    """Center-crop and scale BGR image to exact (height, width) without distortion."""
    sh, sw = img_bgr.shape[:2]
    if sw == width and sh == height:
        return img_bgr.copy()
    scale = max(width / max(sw, 1), height / max(sh, 1))
    nw, nh = max(width, int(round(sw * scale))), max(height, int(round(sh * scale)))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LANCZOS4)
    x0, y0 = (nw - width) // 2, (nh - height) // 2
    return resized[y0 : y0 + height, x0 : x0 + width].copy()


def _clamp_delta_luma(out_bgr: np.ndarray, ref_bgr: np.ndarray, max_delta: float = 0.055) -> np.ndarray:
    """Mathematically lock relative luminance shift against ref_bgr below max_delta (< 0.08 flash_gate safe)."""
    l_ref = float(luminance(np.ascontiguousarray(ref_bgr[::8, ::8, ::-1])).mean())
    l_out = float(luminance(np.ascontiguousarray(out_bgr[::8, ::8, ::-1])).mean())
    delta = abs(l_out - l_ref)
    if delta >= max_delta:
        blend = (max_delta * 0.85) / max(delta, 1e-6)
        return cv2.addWeighted(out_bgr, blend, ref_bgr, 1.0 - blend, 0)
    return out_bgr


def _draw_scroll_grid(
    img: np.ndarray,
    width: int,
    height: int,
    step: int,
    ox: int,
    oy: int,
    color: tuple[int, int, int],
    *,
    horiz: bool = True,
    thickness: int = 1,
) -> None:
    for gx in range(ox, width, step):
        cv2.line(img, (gx, 0), (gx, height), color, thickness, cv2.LINE_AA)
    if horiz:
        for gy in range(oy, height, step):
            cv2.line(img, (0, gy), (width, gy), color, thickness, cv2.LINE_AA)


def _wave_bg(
    ux_s: np.ndarray,
    uy_s: np.ndarray,
    width: int,
    height: int,
    c0: np.ndarray,
    c1: np.ndarray,
    mix: np.ndarray,
    lo: float = 22.0,
    hi: float = 246.0,
) -> np.ndarray:
    small = np.clip(c0 * (1.0 - mix[..., None]) + c1 * mix[..., None], lo, hi).astype(np.uint8)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def _bar_track(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    frac: float,
    track_col: tuple[int, int, int],
    fill_col: tuple[int, int, int],
    *,
    min_fill_px: int = 12,
) -> None:
    cv2.rectangle(img, (x0, y0), (x1, y1), track_col, -1)
    fw = max(min_fill_px, int((x1 - x0) * max(0.0, min(1.0, frac))))
    cv2.rectangle(img, (x0, y0), (min(x1, x0 + fw), y1), fill_col, -1)


def _short_headline(text: str, default: str, max_len: int = 34) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return default
    return clean if len(clean) <= max_len else clean[: max_len - 1].rstrip() + "…"


def _extract_metric_from_text(text: str, default_value: str) -> str:
    m = _METRIC_RX.search(text or "")
    return m.group(1).strip() if m else default_value


def _parse_numeric_target(text: str, fallback: float = 82.0) -> tuple[str, float, str, int]:
    """Parse prefix, numeric target, suffix, decimals from metric string like '+84.5%' or '3.2x'."""
    m = re.search(r"([^\d\-+.]*)([+\-]?\d+(?:\.\d+)?)(.*)", (text or "").strip())
    if not m:
        return ("", fallback, "%", 0)
    prefix, num_s, suffix = m.group(1), m.group(2), m.group(3)
    return (prefix, float(num_s), suffix, len(num_s.split(".")[1]) if "." in num_s else 0)


class Canvas2DSpec(Strict):
    """Declarative parameters for the pure-CPU canvas2d renderer."""

    mode: Literal["stick_figure", "manga_motion", "ken_burns_25d", "flat_infographic"] = "flat_infographic"
    pose: Literal["walk", "wave", "point_board", "think", "jump", "talk"] = "point_board"
    canvas: Literal["whiteboard_paper", "grid_paper", "chalkboard"] = "whiteboard_paper"
    boil_hz: float = Field(default=8.0, ge=0.0, le=24.0)
    stroke_progress: float = Field(default=1.0, ge=0.0, le=1.0)
    speedlines: Literal["radial", "diagonal", "none"] = "radial"
    speech_text: str = Field(default="", max_length=120)
    shake: float = Field(default=1.0, ge=0.0, le=3.0)
    cadence: Literal[1, 2, 3] = 2
    motion: Literal["push_in", "pull_out", "pan_lr", "parallax_depth", "specular_sweep"] = "push_in"
    zoom_amount: float = Field(default=0.14, ge=0.02, le=0.40)
    variant: Literal[
        "default", "title_split", "gauge", "checklist", "packshot", "storyboard_animatic",
        "vox_documentary", "noir_mystery", "podcast_split", "kinetic_editorial",
    ] = "default"
    title: str = Field(default="", max_length=120)
    subtitle: str = Field(default="", max_length=160)
    items: tuple[str, ...] = ()
    price: str = Field(default="", max_length=40)
    cta: str = Field(default="", max_length=60)
    progress: float = Field(default=0.82, ge=0.0, le=1.0)
    focal_mm: int = Field(default=35, ge=12, le=200)
    camera_move: Literal["dolly_in", "dolly_out", "pan_right", "pan_left", "tilt_up", "crane"] = "dolly_in"
    camera_spec: CameraGrammar | None = None
    emit_matte: bool = False
    highlight_text: str = Field(default="", max_length=160)
    metric_label: str = Field(default="", max_length=80)
    metric_value: str = Field(default="", max_length=40)
    speakers: tuple[str, ...] = ()
    rms_envelope: tuple[float, ...] = ()
    bars: tuple[tuple[str, float], ...] = ()
    evidence_notes: tuple[str, ...] = ()
    bg: str | None = Field(default=None, pattern=HEX)
    ink: str | None = Field(default=None, pattern=HEX)
    accent: str = Field(default="#D94E41", pattern=HEX)
    speed: float = Field(default=1.0, gt=0.0, le=4.0)


def _apply_camera_2d(
    frame: np.ndarray,
    cam: CameraGrammar,
    t: float,
    u: float,
    seed: int,
    *,
    is_matte: bool = False,
) -> np.ndarray:
    """Apply deterministic 2D cinematography camera motion (dolly, truck, dutch tilt, handheld, rack focus)."""
    h, w = frame.shape[:2]
    e = _ease_continuous(u)
    ph1 = ((seed * 2654435761) & 0xFFFF) / 65535.0 * 2.0 * math.pi
    ph2 = ((seed * 2246822519) & 0xFFFF) / 65535.0 * 2.0 * math.pi

    base_scale = _SHOT_SIZE_SCALE.get(cam.shot_size, 1.04)
    if cam.focal_mm > 35:
        base_scale *= 1.0 + min(0.18, (cam.focal_mm - 35) * 0.0018)

    zoom_mult, dx, dy, rot_deg, blur_sigma, whip_blur_k = 1.0, 0.0, 0.0, 0.0, 0.0, 0
    tr = cam.trajectory
    if tr == "dolly_in":
        zoom_mult = 1.0 + 0.16 * e
    elif tr == "dolly_out":
        zoom_mult = 1.16 - 0.16 * e
    elif tr in ("truck_left", "truck_right"):
        zoom_mult, dx = 1.12, ((0.5 - e) if tr == "truck_left" else (e - 0.5)) * w * 0.10
    elif tr == "orbit":
        zoom_mult = 1.12
        dx, dy = math.sin(e * math.pi) * w * 0.06, (math.cos(e * math.pi) - 1.0) * h * 0.03
        rot_deg += math.sin(e * math.pi) * 2.2
    elif tr == "crane_up":
        zoom_mult, dy = 1.14 - 0.05 * e, (0.5 - e) * h * 0.09
    elif tr == "handheld":
        zoom_mult = 1.06
        dx = w * (0.009 * math.sin(t * 7.3 + ph1) + 0.005 * math.cos(t * 13.1 + ph2))
        dy = h * (0.008 * math.cos(t * 6.7 + ph2) + 0.004 * math.sin(t * 11.9 + ph1))
        rot_deg += 0.9 * math.sin(t * 5.4 + ph1)
    elif tr == "rack_focus":
        zoom_mult = 1.04 + 0.04 * e
        blur_sigma = min(4.8, 3.2 * max(0.0, 1.0 - min(1.0, u / 0.52)) * max(0.7, min(1.8, cam.focal_mm / 35.0)))
    elif tr == "whip_pan":
        zoom_mult = 1.16
        th = math.tanh((u - 0.5) * 4.2)
        dx, vel = th * 0.5 * w * 0.16, 1.0 - th * th
        if vel > 0.35:
            whip_blur_k = max(3, int(round(vel * 11)) | 1)

    if cam.angle == "dutch_tilt":
        rot_deg, zoom_mult = rot_deg + 6.5, max(zoom_mult, 1.16)
    elif cam.angle in ("low_angle", "high_angle"):
        dy += (-h if cam.angle == "low_angle" else h) * 0.03
        zoom_mult = max(zoom_mult, 1.08)
    elif cam.angle == "top_down":
        rot_deg, zoom_mult = rot_deg + 2.0 * (e - 0.5), max(zoom_mult, 1.08)

    mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), rot_deg, base_scale * zoom_mult)
    mat[0, 2] += dx
    mat[1, 2] += dy
    out = cv2.warpAffine(
        frame, mat, (w, h), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT if is_matte else cv2.BORDER_REFLECT_101,
        borderValue=0,
    )
    if is_matte:
        return out
    if blur_sigma > 0.35:
        out = cv2.GaussianBlur(out, (0, 0), blur_sigma)
    elif whip_blur_k >= 3:
        out = cv2.filter2D(out, -1, np.full((1, whip_blur_k), 1.0 / whip_blur_k, dtype=np.float32))
    return _clamp_delta_luma(out, frame, max_delta=0.055)


def _build_matte_painter(spec: Canvas2DSpec, width: int, height: int, seed: int, duration_s: float) -> Callable[[int, int], np.ndarray]:
    """Pure-CPU foreground alpha matte on the right rule-of-thirds band (cx ~ 0.785w), keeping central text clear."""
    unit = min(width, height)

    def paint_matte(frame_idx: int, fps: int) -> np.ndarray:
        t = (frame_idx / max(1, fps)) * spec.speed
        u = min(1.0, (frame_idx / max(1, fps)) / max(duration_s, 1e-3))
        mask = np.zeros((height, width), dtype=np.uint8)
        cx = int(round(width * 0.785 + width * 0.010 * math.sin(t * 1.6 + (seed % 7))))
        head_r = max(8, int(round(min(width * 0.045, unit * 0.058))))
        head_cy = int(round(height * 0.36 + height * 0.008 * math.cos(t * 2.1)))
        cv2.circle(mask, (cx, head_cy), head_r, 255, -1, cv2.LINE_AA)
        hw_top, hw_bot = max(8, int(round(width * 0.062))), max(8, int(round(width * 0.056)))
        y_top, y_bot = head_cy + int(head_r * 0.95), int(round(height * 0.88))
        pts = np.array([
            [cx - hw_top, y_top + int(head_r * 0.45)], [cx - int(hw_top * 0.55), y_top],
            [cx + int(hw_top * 0.55), y_top], [cx + hw_top, y_top + int(head_r * 0.45)],
            [cx + hw_bot, y_bot], [cx - hw_bot, y_bot],
        ], dtype=np.int32)
        cv2.fillPoly(mask, [pts], 255, cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (3, 3), 0.7)
        return _apply_camera_2d(mask, spec.camera_spec, t, u, seed, is_matte=True) if spec.camera_spec is not None else mask

    return paint_matte


def _source_image_for_job(job: JobSpec) -> np.ndarray | None:
    path = job.frames.start if (job.frames and job.frames.start) else (job.refs[0].path if job.refs else None)
    return read_image(path) if path is not None else None


# -------------------- Mode 1: stick_figure --------------------
def _build_stick_figure_painter(
    spec: Canvas2DSpec, width: int, height: int, seed: int, duration_s: float, _src_img: np.ndarray | None,
) -> Callable[[int, int], np.ndarray]:
    rng = np.random.default_rng(seed)
    unit = min(width, height)
    stroke_w = max(4, int(round(unit / 112)))
    small_h, small_w = max(64, height // 4), max(64, width // 4)
    if spec.canvas == "chalkboard":
        base_col = np.array(_bgr_tuple(spec.bg or "#1A2421"), dtype=np.float32)
        tex = cv2.GaussianBlur(rng.normal(2.5, 3.2, (small_h, small_w)).astype(np.float32), (0, 0), 3.0)
        bg_static = np.clip(base_col + cv2.resize(tex, (width, height), interpolation=cv2.INTER_LINEAR)[..., None], 28, 56).astype(np.uint8)
        ink_col = _bgr_tuple(spec.ink or "#F2F4EE")
        accent_col = _bgr_tuple(spec.accent if spec.accent != "#D94E41" else "#F4D35E")
        secondary_col = _bgr_tuple("#8FD3C7")
    else:
        default_bg = "#F7F6F1" if spec.canvas == "whiteboard_paper" else "#F5F8FB"
        base_col = np.array(_bgr_tuple(spec.bg or default_bg), dtype=np.float32)
        tex = cv2.GaussianBlur(rng.normal(0.0, 1.2, (small_h, small_w)).astype(np.float32), (0, 0), 1.4)
        bg_static = np.clip(base_col + cv2.resize(tex, (width, height), interpolation=cv2.INTER_LINEAR)[..., None], 232, 252).astype(np.uint8)
        ink_col = _bgr_tuple(spec.ink or "#1E242B")
        accent_col = _bgr_tuple(spec.accent)
        secondary_col = _bgr_tuple("#2A6F97")

    grid_col = _bgr_tuple("#DCE6F0")
    grid_step = max(24, int(round(unit / 15)))
    title_rgb = _rgb_tuple(spec.ink or ("#F2F4EE" if spec.canvas == "chalkboard" else "#1E242B"))

    def _boil(boil_idx: int, key: int, amp: float) -> tuple[float, float]:
        if spec.boil_hz <= 0.0 or amp <= 0.0:
            return (0.0, 0.0)
        s = (seed * 2654435761 + boil_idx * 40503 + key * 2246822519) & 0xFFFFFFFF
        a = ((s ^ (s >> 13)) * 1274126177) & 0xFFFFFFFF
        b = ((a ^ (a >> 16)) * 668265263) & 0xFFFFFFFF
        return (((a & 0xFFFF) / 32767.5 - 1.0) * amp, ((b & 0xFFFF) / 32767.5 - 1.0) * amp)

    def _hand_line(img, p0, p1, col, th, bi, key, progress=1.0):
        if progress <= 0.0:
            return
        amp = max(1.0, unit * 0.0024)
        pts = [[int(round(p0[0] + (p1[0] - p0[0]) * (i / 6) * min(1.0, progress) + _boil(bi, key * 31 + i, amp)[0])),
                int(round(p0[1] + (p1[1] - p0[1]) * (i / 6) * min(1.0, progress) + _boil(bi, key * 31 + i, amp)[1]))] for i in range(7)]
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, th, cv2.LINE_AA)

    def _hand_bezier(img, p0, p1, p2, col, th, bi, key, progress):
        if progress <= 0.01:
            return
        count, amp, pts = max(2, int(round(24 * min(1.0, progress)))), max(0.8, unit * 0.0022), []
        for i in range(count + 1):
            uu = min(progress, i / 24)
            iu = 1.0 - uu
            bx, by = _boil(bi, key * 47 + i, amp)
            pts.append([int(round(iu * iu * p0[0] + 2 * iu * uu * p1[0] + uu * uu * p2[0] + bx)),
                        int(round(iu * iu * p0[1] + 2 * iu * uu * p1[1] + uu * uu * p2[1] + by))])
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], False, col, th, cv2.LINE_AA)

    def _hand_circle(img, cx, cy, radius, col, th, bi, key):
        amp = max(0.9, unit * 0.0024)
        pts = [[int(round(cx + math.cos(2.0 * math.pi * i / 20) * radius + _boil(bi, key * 53 + i, amp)[0])),
                int(round(cy + math.sin(2.0 * math.pi * i / 20) * radius + _boil(bi, key * 53 + i, amp)[1]))] for i in range(20)]
        cv2.polylines(img, [np.array(pts, dtype=np.int32)], True, col, th, cv2.LINE_AA)

    def paint(frame_idx: int, fps: int) -> np.ndarray:
        t = (frame_idx / max(1, fps)) * spec.speed
        u = min(1.0, (frame_idx / max(1, fps)) / max(duration_s, 1e-3))
        bi = int(math.floor(t * spec.boil_hz)) if spec.boil_hz > 0 else 0
        img = bg_static.copy()
        if spec.canvas == "grid_paper":
            _draw_scroll_grid(img, width, height, grid_step, int(round((t * 16.0) % grid_step)), int(round((t * 8.0) % grid_step)), grid_col)

        vertical = height > width
        if vertical:
            fig_cx, fig_ground, bx0, by0, bw, bh, fs = width * 0.30, height * 0.72, width * 0.14, height * 0.18, width * 0.66, height * 0.28, unit * 0.34
        else:
            fig_cx, fig_ground, bx0, by0, bw, bh, fs = width * 0.25, height * 0.80, width * 0.44, height * 0.16, width * 0.44, height * 0.52, unit * 0.44
        bx1, by1 = bx0 + bw, by0 + bh

        draw_p = max(0.10, min(1.0, spec.stroke_progress * (0.14 + 0.86 * _ease_continuous(u))))
        p_box = min(1.0, draw_p * 2.4)
        for idx_s, (a, b) in enumerate((((bx0, by0), (bx1, by0)), ((bx1, by0), (bx1, by1)), ((bx1, by1), (bx0, by1)), ((bx0, by1), (bx0, by0)))):
            _hand_line(img, a, b, ink_col, stroke_w, bi, 101 + idx_s, min(1.0, max(0.0, p_box * 4.0 - idx_s)))

        p_curve = min(1.0, max(0.18, draw_p))
        c0 = (bx0 + bw * 0.08, by1 - bh * 0.20)
        c1 = (bx0 + bw * (0.46 + 0.14 * math.cos(t * 3.8)), by1 - bh * (0.28 + 0.24 * math.sin(t * 4.2)))
        c2 = (bx0 + bw * 0.90, by0 + bh * (0.22 + 0.10 * math.cos(t * 3.1)))
        _hand_bezier(img, c0, c1, c2, accent_col, stroke_w + 2, bi, 110, p_curve)

        def _qpt(uu: float) -> tuple[float, float]:
            return ((1 - uu) ** 2 * c0[0] + 2 * (1 - uu) * uu * c1[0] + uu * uu * c2[0],
                    (1 - uu) ** 2 * c0[1] + 2 * (1 - uu) * uu * c1[1] + uu * uu * c2[1])

        tip = _qpt(min(p_curve, 0.15 + 0.85 * ((t * 0.65) % 1.0)))
        cv2.circle(img, (int(round(tip[0])), int(round(tip[1]))), max(6, stroke_w * 2), accent_col, -1, cv2.LINE_AA)
        end_pt, arr_s = _qpt(p_curve), max(12.0, unit * 0.032)
        _hand_line(img, end_pt, (end_pt[0] - arr_s, end_pt[1] + arr_s * 0.15), accent_col, stroke_w, bi, 111)
        _hand_line(img, end_pt, (end_pt[0] - arr_s * 0.25, end_pt[1] + arr_s), accent_col, stroke_w, bi, 112)

        p_bars = min(1.0, max(0.35, draw_p))
        for k in range(4):
            bar_x = bx0 + bw * (0.14 + k * 0.22)
            bar_h = bh * (0.28 + 0.14 * (k % 3)) * p_bars * (0.62 + 0.38 * math.sin(t * 5.2 + k * 1.65))
            _hand_line(img, (bar_x, by1 - bh * 0.10), (bar_x, by1 - bh * 0.10 - bar_h), secondary_col, stroke_w + 4, bi, 120 + k)
        _hand_line(img, (width * 0.10, fig_ground), (width * 0.86, fig_ground), ink_col, max(2, stroke_w - 1), bi, 130)

        phase = t * 6.4
        walk_dx = math.sin(t * 2.4) * width * 0.18 if spec.pose == "walk" else ((u - 0.5) * width * 0.14 + math.sin(t * 3.1) * width * 0.035)
        jump_dy = -abs(math.sin(t * 5.2)) * fs * 0.36 if spec.pose == "jump" else -abs(math.sin(phase)) * fs * 0.06
        cx, hip_y = fig_cx + walk_dx, fig_ground - fs * 0.44 + jump_dy
        shoulder_y, head_r = hip_y - fs * 0.34, fs * 0.14
        torso_lean = math.sin(t * 3.8) * fs * 0.08
        hip, shoulder = (cx, hip_y), (cx + torso_lean, shoulder_y)
        head = (shoulder[0] + torso_lean * 0.35, shoulder_y - head_r * 1.35)

        if spec.pose == "walk":
            st = math.sin(phase) * fs * 0.24
            ll, lr = max(0.0, math.cos(phase)) * fs * 0.09, max(0.0, -math.cos(phase)) * fs * 0.09
            l_knee, r_knee = (cx - st * 0.45, hip_y + fs * 0.22 - ll * 0.5), (cx + st * 0.45, hip_y + fs * 0.22 - lr * 0.5)
            l_foot, r_foot = (cx - st, fig_ground - ll), (cx + st, fig_ground - lr)
        elif spec.pose == "jump":
            sp = fs * (0.14 + 0.16 * abs(math.sin(t * 5.2)))
            l_knee, r_knee = (cx - sp * 0.8, hip_y + fs * 0.20), (cx + sp * 0.8, hip_y + fs * 0.20)
            l_foot, r_foot = (cx - sp * 0.6, hip_y + fs * 0.40), (cx + sp * 0.6, hip_y + fs * 0.40)
        else:
            st = math.sin(phase * 0.75) * fs * 0.10
            l_knee, r_knee = (cx - fs * 0.10 + st * 0.5, hip_y + fs * 0.22), (cx + fs * 0.10 - st * 0.5, hip_y + fs * 0.22)
            l_foot, r_foot = (cx - fs * 0.12 + st * 0.7, fig_ground), (cx + fs * 0.12 - st * 0.7, fig_ground)

        if spec.pose == "wave":
            ang = -1.15 + 0.55 * math.sin(t * 8.5)
            r_elbow = (shoulder[0] + fs * 0.20, shoulder[1] - fs * 0.08)
            r_hand = (r_elbow[0] + math.cos(ang) * fs * 0.22, r_elbow[1] + math.sin(ang) * fs * 0.22)
            l_elbow = (shoulder[0] - fs * 0.16, shoulder[1] + fs * 0.12)
            l_hand = (l_elbow[0] - fs * 0.06, l_elbow[1] + fs * 0.14 + math.sin(t * 4.5) * fs * 0.06)
        elif spec.pose == "point_board":
            dx, dy = tip[0] - shoulder[0], tip[1] - shoulder[1]
            dist, al = max(1.0, math.hypot(dx, dy)), fs * 0.42
            r_elbow = (shoulder[0] + dx / dist * al * 0.52, shoulder[1] + dy / dist * al * 0.52)
            r_hand = (shoulder[0] + dx / dist * al, shoulder[1] + dy / dist * al)
            l_elbow = (shoulder[0] - fs * 0.15, shoulder[1] + fs * 0.14)
            l_hand = (l_elbow[0] + fs * 0.04, l_elbow[1] + fs * 0.12 + math.cos(t * 5.0) * fs * 0.06)
            _hand_line(img, r_hand, (r_hand[0] + dx / dist * fs * 0.30, r_hand[1] + dy / dist * fs * 0.30), accent_col, stroke_w, bi, 140)
        elif spec.pose == "think":
            r_elbow, r_hand = (shoulder[0] + fs * 0.14, shoulder[1] + fs * 0.06), (head[0] + head_r * 0.5, head[1] + head_r * 0.85)
            l_elbow, l_hand = (shoulder[0] - fs * 0.14, shoulder[1] + fs * 0.14), (shoulder[0] + fs * 0.02, shoulder[1] + fs * 0.18)
            for k in range(3):
                _hand_circle(img, head[0] + head_r * (1.3 + k * 0.85), head[1] - head_r * (0.7 + k * 0.55) + math.sin(t * 4.0 + k) * 4.0,
                             max(3.0, head_r * (0.16 + 0.09 * k)), accent_col, max(2, stroke_w - 1), bi, 150 + k)
        elif spec.pose == "jump":
            up = 0.6 + 0.4 * abs(math.sin(t * 4.5))
            l_elbow, r_elbow = (shoulder[0] - fs * 0.18, shoulder[1] - fs * 0.10 * up), (shoulder[0] + fs * 0.18, shoulder[1] - fs * 0.10 * up)
            l_hand, r_hand = (l_elbow[0] - fs * 0.10, l_elbow[1] - fs * 0.18 * up), (r_elbow[0] + fs * 0.10, r_elbow[1] - fs * 0.18 * up)
        elif spec.pose == "talk":
            l_elbow, r_elbow = (shoulder[0] - fs * 0.16, shoulder[1] + fs * 0.10), (shoulder[0] + fs * 0.16, shoulder[1] + fs * 0.10)
            l_hand = (l_elbow[0] - fs * 0.08, l_elbow[1] - fs * 0.05 + math.sin(t * 6.5) * fs * 0.10)
            r_hand = (r_elbow[0] + fs * 0.12, r_elbow[1] - fs * 0.08 + math.cos(t * 5.2) * fs * 0.10)
            for k in range(2):
                rad = int(head_r * (0.45 + 0.35 * k) * (0.85 + 0.25 * math.sin(t * 8.0 - k)))
                cv2.ellipse(img, (int(head[0] + head_r * 1.1), int(head[1] + head_r * 0.2)), (rad, rad), 0, -40, 40, accent_col, max(2, stroke_w - 1), cv2.LINE_AA)
        else:
            arm_sw = math.sin(phase) * fs * 0.20
            l_elbow, r_elbow = (shoulder[0] + arm_sw * 0.55, shoulder[1] + fs * 0.16), (shoulder[0] - arm_sw * 0.55, shoulder[1] + fs * 0.16)
            l_hand, r_hand = (shoulder[0] + arm_sw, shoulder[1] + fs * 0.30), (shoulder[0] - arm_sw, shoulder[1] + fs * 0.30)

        _hand_circle(img, head[0], head[1], head_r, ink_col, stroke_w, bi, 200)
        eye_r = max(2, int(round(head_r * 0.11)))
        cv2.circle(img, (int(round(head[0] - head_r * 0.28)), int(round(head[1] - head_r * 0.10))), eye_r, ink_col, -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(head[0] + head_r * 0.32)), int(round(head[1] - head_r * 0.10))), eye_r, ink_col, -1, cv2.LINE_AA)
        if spec.pose == "talk":
            cv2.ellipse(img, (int(round(head[0] + head_r * 0.06)), int(round(head[1] + head_r * 0.35))),
                        (max(3, int(round(head_r * 0.22))), max(2, int(round(head_r * (0.10 + 0.16 * abs(math.sin(t * 9.0))))))),
                        0, 0, 360, accent_col, max(2, stroke_w - 1), cv2.LINE_AA)
        for idx_l, (a, b) in enumerate(((shoulder, hip), (hip, l_knee), (l_knee, l_foot), (hip, r_knee), (r_knee, r_foot),
                                        (shoulder, l_elbow), (l_elbow, l_hand), (shoulder, r_elbow), (r_elbow, r_hand))):
            _hand_line(img, a, b, ink_col, stroke_w, bi, 201 + idx_l)

        ay, ax0, ax1 = fig_ground + (height - fig_ground) * 0.28, width * 0.14, width * (0.24 + 0.58 * draw_p)
        _hand_line(img, (ax0, ay), (ax1, ay), secondary_col, stroke_w + 1, bi, 220)
        _hand_line(img, (ax1, ay), (ax1 - unit * 0.030, ay - unit * 0.022), secondary_col, stroke_w + 1, bi, 221)
        _hand_line(img, (ax1, ay), (ax1 - unit * 0.030, ay + unit * 0.022), secondary_col, stroke_w + 1, bi, 222)
        cv2.circle(img, (int(round(ax0 + (width * 0.68) * ((t * 0.55) % 1.0))), int(round(ay))), max(6, stroke_w * 2), accent_col, -1, cv2.LINE_AA)
        if spec.title:
            _blit_text(img, int(bx0 + bw * 0.06), int(by0 + bh * 0.08), spec.title, int(unit * 0.045), title_rgb)
        return img

    return paint


# -------------------- Mode 2: manga_motion --------------------
def _diagonal_wipe_polygon(out: np.ndarray, width: int, height: int, thresh: float, matte_col: tuple[int, int, int],
                           accent_col: tuple[int, int, int], border_w: int) -> np.ndarray:
    """Fast O(1) polygon diagonal wipe for x + (height - y) <= thresh (zero per-frame mgrid allocation)."""
    wiped = out.copy()
    p_a = (0, int(round(height - thresh))) if thresh <= height else (int(round(thresh - height)), 0)
    p_b = (int(round(thresh)), height) if thresh <= width else (width, int(round(height + width - thresh)))
    poly: list[tuple[int, int]] = [p_a]
    if thresh < height:
        poly.append((0, 0))
    poly.append((width, 0))
    if thresh < width:
        poly.append((width, height))
    poly.append(p_b)
    cv2.fillPoly(wiped, [np.array(poly, dtype=np.int32)], matte_col)
    cv2.line(wiped, p_a, p_b, accent_col, border_w, cv2.LINE_AA)
    return wiped


def _build_manga_motion_painter(
    spec: Canvas2DSpec, width: int, height: int, seed: int, duration_s: float, src_img: np.ndarray | None,
) -> Callable[[int, int], np.ndarray]:
    rng = np.random.default_rng(seed)
    unit = min(width, height)
    bg_col, ink_col, accent_col = _bgr_tuple(spec.bg or "#F5F1E6"), _bgr_tuple(spec.ink or "#171A21"), _bgr_tuple(spec.accent)
    ink_rgb = _rgb_tuple(spec.ink or "#171A21")
    ow, oh = int(round(width * 1.12)), int(round(height * 1.12))

    if src_img is not None:
        plate = _cover_fit(src_img, ow, oh)
    else:
        plate = np.full((oh, ow, 3), bg_col, dtype=np.uint8)
        dot_step = max(8, unit // 54)
        # Precomputed screentone dots using compact 1D broadcast masks (no full-size mgrid)
        y_idx = np.arange(oh)
        x_idx = np.arange(ow)
        tone_mask = ((y_idx % dot_step) < (dot_step // 3))[:, None] & ((x_idx % dot_step) < (dot_step // 3))[None, :] & (y_idx[:, None] > int(oh * 0.25))
        plate[tone_mask] = np.clip(plate[tone_mask].astype(np.int16) - 24, 0, 255).astype(np.uint8)
        pad, bw = max(14, int(unit * 0.05)), max(4, unit // 140)
        p1 = np.array([[pad, pad], [ow - pad, pad], [ow - pad, int(oh * 0.36)], [pad, int(oh * 0.42)]], dtype=np.int32)
        p2 = np.array([[pad, int(oh * 0.45)], [ow - pad, int(oh * 0.39)], [ow - pad, int(oh * 0.78)], [pad, int(oh * 0.82)]], dtype=np.int32)
        cv2.fillPoly(plate, [p1], _bgr_tuple("#DCE8F2"))
        cv2.fillPoly(plate, [p2], _bgr_tuple("#EDE4D3"))
        cv2.circle(plate, (int(ow * 0.56), int(oh * 0.56)), int(unit * 0.16), accent_col, -1, cv2.LINE_AA)
        sil = np.array([[pad + bw, int(oh * 0.80)], [int(ow * 0.26), int(oh * 0.58)], [int(ow * 0.44), int(oh * 0.67)],
                        [int(ow * 0.66), int(oh * 0.50)], [ow - pad - bw, int(oh * 0.72)], [ow - pad - bw, int(oh * 0.78)]], dtype=np.int32)
        cv2.fillPoly(plate, [sil], _bgr_tuple("#2C3444"))
        cv2.polylines(plate, [p1, p2], True, ink_col, bw, cv2.LINE_AA)

    n_lines = 48
    line_angles = np.linspace(0.0, 2.0 * math.pi, n_lines, endpoint=False) + rng.uniform(-0.04, 0.04, n_lines)
    line_inner = rng.uniform(0.30, 0.48, n_lines)
    line_thick = rng.integers(1, max(2, unit // 200 + 1), n_lines)
    matte_col = _bgr_tuple("#2A303C")
    bubble_text = spec.speech_text or spec.title or "ACTION!"
    cache_lock = threading.Lock()
    step_cache: dict[tuple[int, int], np.ndarray] = {}

    def paint(frame_idx: int, fps: int) -> np.ndarray:
        step_idx = (frame_idx // spec.cadence) * spec.cadence
        key = (step_idx, fps)
        if spec.cadence > 1:
            with cache_lock:
                if (hit := step_cache.get(key)) is not None:
                    return hit

        t = (step_idx / max(1, fps)) * spec.speed
        u = min(1.0, (step_idx / max(1, fps)) / max(duration_s, 1e-3))
        damp = math.exp(-3.0 * t) * spec.shake
        sx = damp * width * 0.018 * math.sin(24.0 * t + 0.4) + (u - 0.5) * width * 0.035
        sy = damp * height * 0.015 * math.cos(29.0 * t + 1.1) + math.sin(t * 2.1) * height * 0.008
        zoom = 1.02 + 0.06 * _ease_continuous(u)
        mat = np.float32([[zoom, 0.0, (width - ow * zoom) * 0.5 + sx], [0.0, zoom, (height - oh * zoom) * 0.5 + sy]])
        base = cv2.warpAffine(plate, mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        out = base.copy()

        # Flash-safe tapered anime speedlines (radial burst or dual-layer diagonal action lines)
        if spec.speedlines != "none":
            overlay = out.copy()
            cx, cy, max_r = width * 0.5, height * 0.48, math.hypot(width, height) * 0.66
            if spec.speedlines == "radial":
                rot = t * 0.85
                for ang, ri, th in zip(line_angles, line_inner, line_thick):
                    a = float(ang) + rot
                    r0 = max_r * (float(ri) + 0.04 * math.sin(t * 7.0 + ang * 3.0))
                    ca, sa = math.cos(a), math.sin(a)
                    p0 = (int(round(cx + ca * r0)), int(round(cy + sa * r0)))
                    p1 = (int(round(cx + ca * max_r)), int(round(cy + sa * max_r)))
                    cv2.line(overlay, p0, p1, ink_col, int(th), cv2.LINE_AA)
                    # Outer tapered energy accent wedge on every 4th streak
                    if int(th) >= 2:
                        p_mid = (int(round(cx + ca * (r0 + (max_r - r0) * 0.55))), int(round(cy + sa * (r0 + (max_r - r0) * 0.55))))
                        cv2.line(overlay, p_mid, p1, accent_col, int(th) + 1, cv2.LINE_AA)
            else:
                diag_shift = (t * unit * 0.55) % (unit * 0.25)
                for k in range(-6, 18):
                    y0 = int(round(k * unit * 0.11 + diag_shift))
                    cv2.line(overlay, (-20, y0), (width + 20, y0 - int(width * 0.35)), ink_col, max(1, unit // 360), cv2.LINE_AA)
            out = _clamp_delta_luma(cv2.addWeighted(overlay, 0.24, out, 0.76, 0), base, max_delta=0.05)

        # Diagonal panel wipe-in via O(1) polygon fill (zero mgrid)
        wipe_u = _ease_out_cubic(min(1.0, (step_idx / max(1, fps)) / max(0.25, min(0.45, duration_s * 0.35))))
        if wipe_u < 0.995:
            wiped = _diagonal_wipe_polygon(out, width, height, wipe_u * (width + height), matte_col, accent_col, max(3, unit // 180) * 2)
            out = _clamp_delta_luma(wiped, out, max_delta=0.065) if step_idx > 0 else wiped

        # Comic speech bubble + ROI cached text blit
        bx, by = int(width * 0.64), int(height * 0.21 + math.sin(t * 3.0) * unit * 0.008)
        rx, ry, bw = int(width * 0.26), int(unit * 0.085), max(3, unit // 180)
        tail = np.array([[bx - int(rx * 0.35), by + int(ry * 0.72)], [bx - int(rx * 0.68), by + int(ry * 1.45)], [bx - int(rx * 0.05), by + int(ry * 0.88)]], dtype=np.int32)
        cv2.fillPoly(out, [tail], (250, 250, 250))
        cv2.polylines(out, [tail], True, ink_col, bw, cv2.LINE_AA)
        cv2.ellipse(out, (bx, by), (rx, ry), 0, 0, 360, (252, 252, 252), -1, cv2.LINE_AA)
        cv2.ellipse(out, (bx, by), (rx, ry), 0, 0, 360, ink_col, bw, cv2.LINE_AA)
        _blit_text(out, bx, by, bubble_text, int(unit * 0.040), ink_rgb, center=True)
        res = _clamp_delta_luma(out, base, max_delta=0.07)
        if spec.cadence > 1:
            with cache_lock:
                if len(step_cache) >= 8:
                    step_cache.clear()
                step_cache[key] = res
        return res

    return paint


# -------------------- Mode 3: ken_burns_25d --------------------
def _build_ken_burns_painter(
    spec: Canvas2DSpec, width: int, height: int, seed: int, duration_s: float, src_img: np.ndarray | None,
) -> Callable[[int, int], np.ndarray]:
    rng = np.random.default_rng(seed)
    unit = min(width, height)
    ow, oh = int(round(width * (1.0 + spec.zoom_amount + 0.08))), int(round(height * (1.0 + spec.zoom_amount + 0.08)))
    yy_o = np.arange(oh, dtype=np.float32)[:, None]
    xx_o = np.arange(ow, dtype=np.float32)[None, :]

    if src_img is not None:
        bg_layer = _cover_fit(src_img, ow, oh)
        bg_soft = cv2.GaussianBlur(bg_layer, (0, 0), max(3.0, unit * 0.012))
        mid_layer = cv2.GaussianBlur(bg_layer, (0, 0), max(1.5, unit * 0.005))
        fg_layer = bg_layer
        dist = ((xx_o - ow * 0.5) / (ow * 0.34)) ** 2 + ((yy_o - oh * 0.5) / (oh * 0.36)) ** 2
        mid_alpha = np.clip(1.0 - (dist - 0.85) / 0.85, 0.0, 1.0).astype(np.float32)
        fg_alpha = np.clip(1.0 - (dist - 0.55) / 0.65, 0.0, 1.0).astype(np.float32)
    else:
        top_bgr = np.array(_bgr_tuple(spec.bg or "#E8F0EC"), dtype=np.float32)
        bot_bgr = np.clip(top_bgr * 0.78, 24, 245)
        accent_bgr = _bgr_tuple(spec.accent if spec.accent != "#D94E41" else "#2F6F5E")
        ramp = (yy_o / max(oh - 1, 1))[..., None]
        bg_layer = np.broadcast_to(np.clip(top_bgr * (1.0 - ramp) + bot_bgr * ramp, 0, 255).astype(np.uint8), (oh, ow, 3)).copy()
        flutes = 14.0 * np.sin(xx_o / max(10.0, unit * 0.045) * math.pi) + 10.0 * np.sin((xx_o * 0.6 + yy_o * 0.8) / max(18.0, unit * 0.09))
        bg_layer = np.clip(bg_layer.astype(np.float32) + flutes[..., None], 16, 248).astype(np.uint8)
        sun = np.zeros((oh, ow, 3), dtype=np.float32)
        cv2.circle(sun, (int(ow * 0.64), int(oh * 0.26)), int(unit * 0.34), (32.0, 38.0, 42.0), -1, cv2.LINE_AA)
        cv2.circle(sun, (int(ow * 0.28), int(oh * 0.44)), int(unit * 0.20), (20.0, 26.0, 28.0), -1, cv2.LINE_AA)
        bg_layer = np.clip(bg_layer.astype(np.float32) + cv2.GaussianBlur(sun, (0, 0), max(10.0, unit * 0.04)), 0, 255).astype(np.uint8)
        bg_soft = cv2.GaussianBlur(bg_layer, (0, 0), max(4.0, unit * 0.012))

        mid_layer = bg_layer.copy()
        plinth_y = int(oh * 0.72)
        cv2.rectangle(mid_layer, (0, plinth_y), (ow, oh), tuple(int(c * 0.86) for c in top_bgr), -1)
        for rx in range(0, ow, max(24, unit // 14)):
            cv2.line(mid_layer, (rx, plinth_y), (rx - int(unit * 0.14), oh), tuple(int(c * 0.76) for c in top_bgr), 2, cv2.LINE_AA)
        cv2.line(mid_layer, (0, plinth_y), (ow, plinth_y), tuple(int(c * 0.68) for c in top_bgr), 3, cv2.LINE_AA)
        for stem_frac, top_frac in ((0.30, 0.26), (0.50, 0.22), (0.72, 0.30)):
            sx_p = int(ow * stem_frac)
            cv2.line(mid_layer, (sx_p, int(oh * 0.76)), (sx_p, int(oh * top_frac)), accent_bgr, max(4, unit // 125), cv2.LINE_AA)
            for side, ly, ang in ((-1, 0.62, -32), (1, 0.54, 34), (-1, 0.45, -28), (1, 0.37, 26)):
                if ly > top_frac:
                    cv2.ellipse(mid_layer, (sx_p + side * int(unit * 0.085), int(oh * ly)), (int(unit * 0.105), int(unit * 0.042)), ang, 0, 360, accent_bgr, -1, cv2.LINE_AA)

        fg_layer = mid_layer.copy()
        pw, ph = int(unit * 0.28), int(unit * 0.34)
        px0, py0 = int(ow * 0.50 - pw * 0.5), int(oh * 0.72 - ph)
        cv2.rectangle(fg_layer, (px0, py0), (px0 + pw, py0 + ph), _bgr_tuple("#FBFBF8"), -1)
        cv2.rectangle(fg_layer, (px0 + pw // 6, py0 + ph // 4), (px0 + 5 * pw // 6, py0 + ph // 2), accent_bgr, -1)
        cv2.rectangle(fg_layer, (px0, py0), (px0 + pw, py0 + ph), accent_bgr, max(3, unit // 170), cv2.LINE_AA)
        mid_mask = np.zeros((oh, ow), dtype=np.float32)
        cv2.ellipse(mid_mask, (ow // 2, int(oh * 0.56)), (int(ow * 0.44), int(oh * 0.42)), 0, 0, 360, 1.0, -1)
        mid_alpha = cv2.GaussianBlur(mid_mask, (0, 0), max(8.0, unit * 0.03))
        fg_mask = np.zeros((oh, ow), dtype=np.float32)
        cv2.ellipse(fg_mask, (ow // 2, int(oh * 0.54)), (int(ow * 0.30), int(oh * 0.30)), 0, 0, 360, 1.0, -1)
        fg_alpha = cv2.GaussianBlur(fg_mask, (0, 0), max(6.0, unit * 0.025))

    motes = tuple(zip(rng.uniform(0.05, 0.95, 28), rng.uniform(0.05, 0.95, 28), rng.uniform(4.0, 11.0, 28), rng.uniform(0.6, 1.5, 28)))
    # Precompute specular sweep grids only when needed
    if spec.motion == "specular_sweep":
        sh_y = np.clip((np.arange(height, dtype=np.float32)[:, None] / max(height, 1) - 0.72) / 0.28, 0.0, 1.0)[..., None]
        diag_coord = (np.arange(width, dtype=np.float32)[None, :] / max(width, 1)) * 0.85 + (np.arange(height, dtype=np.float32)[:, None] / max(height, 1)) * 0.52
    else:
        sh_y = diag_coord = None

    def _sample(layer: np.ndarray, scale: float, pan_x: float, pan_y: float) -> np.ndarray:
        mat = np.float32([[scale, 0.0, (width - layer.shape[1] * scale) * 0.5 + pan_x], [0.0, scale, (height - layer.shape[0] * scale) * 0.5 + pan_y]])
        return cv2.warpAffine(layer, mat, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def paint(frame_idx: int, fps: int) -> np.ndarray:
        t = (frame_idx / max(1, fps)) * spec.speed
        e = _ease_continuous(min(1.0, (frame_idx / max(1, fps)) / max(duration_s, 1e-3)))
        base_fit, eff_zoom = width / max(ow, 1), max(spec.zoom_amount, 0.22)
        dx, dy = (e - 0.5) * width * 0.16, -(e - 0.5) * height * 0.06

        if spec.motion == "push_in":
            out = _sample(fg_layer, base_fit * (1.0 + eff_zoom * e), dx, dy)
        elif spec.motion == "pull_out":
            out = _sample(fg_layer, base_fit * (1.0 + eff_zoom * (1.0 - e)), -dx, -dy)
        elif spec.motion == "pan_lr":
            sc = base_fit * (1.0 + eff_zoom)
            span = max(width * 0.14, (ow * sc - width) * 0.46)
            out = _sample(fg_layer, sc, span * (1.0 - 2.0 * e), dy * 0.5)
        elif spec.motion == "parallax_depth":
            # 3-plane 2.5D depth parallax: background (0.45x), midground (0.85x), foreground (1.30x)
            b_img = _sample(bg_soft, base_fit * (1.0 + eff_zoom * 0.45 * e), (e - 0.5) * width * 0.09, 0.0).astype(np.float32)
            m_sc, m_px = base_fit * (1.0 + eff_zoom * 0.85 * e), -(e - 0.5) * width * 0.04
            m_img = _sample(mid_layer, m_sc, m_px, -(e - 0.5) * height * 0.025).astype(np.float32)
            m_a = _sample(mid_alpha, m_sc, m_px, -(e - 0.5) * height * 0.025)[..., None]
            comp = b_img * (1.0 - m_a) + m_img * m_a
            f_sc, f_px = base_fit * (1.0 + eff_zoom * 1.30 * e), -(e - 0.5) * width * 0.15
            f_img = _sample(fg_layer, f_sc, f_px, -(e - 0.5) * height * 0.055).astype(np.float32)
            f_a = _sample(fg_alpha, f_sc, f_px, -(e - 0.5) * height * 0.055)[..., None]
            out = np.clip(comp * (1.0 - f_a) + f_img * f_a, 0, 255).astype(np.uint8)
        else:
            base = _sample(fg_layer, base_fit * (1.0 + eff_zoom * 0.70 * e), dx * 0.85, dy * 0.5)
            assert sh_y is not None and diag_coord is not None
            sweep_pos = -0.25 + 1.95 * ((t * 0.55) % 1.0)
            sheen = base.astype(np.float32) * (1.0 - 0.14 * sh_y) + np.exp(-((diag_coord - sweep_pos) / 0.14) ** 2)[..., None] * 52.0
            out = _clamp_delta_luma(np.clip(sheen, 0, 255).astype(np.uint8), base, max_delta=0.055)

        for mx, my, mr, mv in motes:
            cv2.circle(out, (int(((mx + t * 0.09 * mv) % 1.0) * width), int(((my - t * 0.06 * mv) % 1.0) * height)),
                       max(2, int(mr * unit / 640)), (240, 245, 248), -1, cv2.LINE_AA)
        return out

    return paint


# -------------------- Mode 4: flat_infographic --------------------
def _build_flat_infographic_painter(
    spec: Canvas2DSpec, width: int, height: int, seed: int, duration_s: float, _src_img: np.ndarray | None, prompt_hint: str = "",
) -> Callable[[int, int], np.ndarray]:
    unit = min(width, height)
    bg_hex = spec.bg or ("#18202C" if spec.variant == "storyboard_animatic" else "#141B2D")
    ink_hex = spec.ink or "#F8FAFC"
    acc_hex = spec.accent if spec.accent != "#D94E41" else ("#38BDF8" if spec.variant != "storyboard_animatic" else "#F59E0B")
    bg_bgr, ink_bgr, acc_bgr = _bgr_tuple(bg_hex), _bgr_tuple(ink_hex), _bgr_tuple(acc_hex)
    sec_bgr = _bgr_tuple("#22C55E" if spec.variant != "storyboard_animatic" else "#94A3B8")
    card_bgr = tuple(min(255, c + 18) for c in bg_bgr)
    ink_rgb, acc_rgb = _rgb_tuple(ink_hex), _rgb_tuple(acc_hex)

    title_txt = spec.title or _short_headline(prompt_hint, "STORYBOARD ANIMATIC" if spec.variant == "storyboard_animatic" else "KEY INSIGHT")
    sub_txt = spec.subtitle or ("35mm Anamorphic Frame Guide" if spec.variant == "storyboard_animatic" else "Deterministic CPU Motion")
    items = spec.items or ("01  Define core message", "02  Animate clean geometry", "03  Verify technical gates")
    price_txt = spec.price or spec.metric_value or _extract_metric_from_text(prompt_hint or spec.title or spec.subtitle, "FEATURED")
    cta_txt = spec.cta or "EXPLORE NOW"

    # Precomputed low-res normalized grid shared by all kinetic backdrop waves
    bg_h, bg_w = max(64, height // 4), max(64, width // 4)
    uy_s = (np.arange(bg_h, dtype=np.float32) / max(bg_h, 1))[:, None]
    ux_s = (np.arange(bg_w, dtype=np.float32) / max(bg_w, 1))[None, :]
    bg_vec, acc_vec = np.array(bg_bgr, dtype=np.float32), np.array(acc_bgr, dtype=np.float32)
    slot = abs(int(seed)) % 6
    rng = np.random.default_rng(seed)
    noir_dust = tuple(zip(rng.uniform(0.0, 1.0, 48), rng.uniform(0.0, 1.0, 48), rng.uniform(0.6, 1.8, 48)))
    pod_phases = (rng.uniform(0.0, 2.0 * math.pi, 16), rng.uniform(0.0, 2.0 * math.pi, 16))
    mx0, mx1 = int(width * 0.09), int(width * (0.83 if height > width else 0.91))
    mw = max(80, mx1 - mx0)

    def _paint_vox(frame_idx: int, fps: int, t: float, u: float, e: float) -> np.ndarray:
        pal_bg, pal_tint, pal_ink, pal_hi, pal_acc = _VOX_PALS[slot]
        paper_bgr = _bgr_tuple(spec.bg or pal_bg)
        vox_ink, vox_ink_rgb = _bgr_tuple(spec.ink or pal_ink), _rgb_tuple(spec.ink or pal_ink)
        hi_bgr = _bgr_tuple(pal_hi)
        red_hex = spec.accent if spec.accent != "#D94E41" else pal_acc
        red_bgr, red_rgb = _bgr_tuple(red_hex), _rgb_tuple(red_hex)
        grid_bgr = tuple(max(40, int(c * 0.80)) for c in paper_bgr)

        wave = 0.42 * (0.5 + 0.5 * np.sin((ux_s * 4.4 + uy_s * 3.1 - t * 2.6 + slot * 0.7) * math.pi))
        base_ref = _wave_bg(ux_s, uy_s, width, height, np.array(paper_bgr, np.float32), np.array(_bgr_tuple(pal_tint), np.float32), wave, 150.0, 246.0)
        img = base_ref.copy()
        step = max(24, int(unit * 0.065))
        _draw_scroll_grid(img, width, height, step, int(round((t * 32.0) % step)), int(round((t * 20.0) % step)), grid_bgr)

        alt = (slot % 2) == 1
        hdr_y, card_y0, card_y1 = int(height * (0.14 if alt else 0.12)), int(height * (0.23 if alt else 0.25)), int(height * (0.65 if alt else 0.64))
        card_x0 = mx0 + (max(14, unit // 32) if alt else 0)
        cv2.rectangle(img, (mx0, hdr_y), (mx0 + int(unit * 0.24), hdr_y + int(unit * 0.055)), red_bgr, -1)
        if alt:
            cv2.rectangle(img, (mx0, card_y0), (mx0 + max(10, unit // 45), card_y1), red_bgr, -1)
        cv2.line(img, (mx0, hdr_y + int(unit * 0.07)), (mx1, hdr_y + int(unit * 0.07)), vox_ink, max(2, unit // 220))

        sh_off = max(6, unit // 85)
        cv2.rectangle(img, (card_x0 + sh_off, card_y0 + sh_off), (mx1 + sh_off, card_y1 + sh_off), grid_bgr, -1)
        cv2.rectangle(img, (card_x0, card_y0), (mx1, card_y1), _bgr_tuple("#FAF6EC"), -1)
        cv2.rectangle(img, (card_x0, card_y0), (mx1, card_y1), vox_ink, max(2, unit // 220))

        card_w = max(80, mx1 - card_x0)
        hi_y0, hi_h, hi_x0 = card_y0 + int((card_y1 - card_y0) * 0.28), max(24, int(unit * 0.085)), card_x0 + int(card_w * 0.06)
        hi_w = max(16, int((card_w * 0.88) * _ease_continuous(min(1.0, u * 1.25))))
        roi_hi = img[hi_y0 : hi_y0 + hi_h, hi_x0 : hi_x0 + hi_w]
        if roi_hi.size:
            roi_hi[:] = np.clip(roi_hi.astype(np.float32) * 0.28 + np.array(hi_bgr, np.float32) * 0.72, 0, 255).astype(np.uint8)
        cv2.rectangle(img, (hi_x0 + hi_w - 4, hi_y0 - 3), (hi_x0 + hi_w + 4, hi_y0 + hi_h + 3), red_bgr, -1)

        bar_y0, bar_h = hi_y0 + hi_h + int((card_y1 - card_y0) * 0.14), max(14, int(unit * 0.032))
        _bar_track(img, hi_x0, bar_y0, mx1 - int(card_w * 0.06), bar_y0 + bar_h, max(0.12, spec.progress * _ease_continuous(u)), _bgr_tuple("#E3DAC6"), red_bgr)

        sc_y, play_x = int(height * 0.73), mx0 + int(mw * e)
        cv2.line(img, (mx0, sc_y), (mx1, sc_y), grid_bgr, max(4, unit // 140), cv2.LINE_AA)
        cv2.line(img, (mx0, sc_y), (play_x, sc_y), red_bgr, max(5, unit // 125), cv2.LINE_AA)
        for k in range(5):
            tx = mx0 + int(mw * (k / 4.0))
            cv2.line(img, (tx, sc_y - 10), (tx, sc_y + 10), vox_ink, max(2, unit // 260), cv2.LINE_AA)
        cv2.circle(img, (play_x, sc_y), max(8, unit // 64), hi_bgr, -1, cv2.LINE_AA)
        cv2.circle(img, (play_x, sc_y), max(8, unit // 64), vox_ink, 2, cv2.LINE_AA)

        metric_val = spec.metric_value or spec.price or _extract_metric_from_text(prompt_hint or spec.title or spec.subtitle, f"{int(round(spec.progress * 100))}%")
        metric_lbl = spec.metric_label or _short_headline(spec.subtitle or prompt_hint, "VERIFIED METRIC", 26)
        quote_txt = spec.highlight_text or _short_headline(spec.subtitle or prompt_hint, title_txt, 32)
        sec = frame_idx / max(1, fps)
        _blit_texts(img, (
            (mx0 + 10, hdr_y + int(unit * 0.010), "EXPLAINER", int(unit * 0.028), (250, 248, 240), False),
            (card_x0 + 10, card_y0 + int(unit * 0.03), _short_headline(title_txt, "THE DATA STORY", 26), int(unit * 0.052), vox_ink_rgb, False),
            (hi_x0 + 8, hi_y0 + int(hi_h * 0.20), quote_txt, int(unit * 0.040), vox_ink_rgb, False),
            (hi_x0, bar_y0 + bar_h + int(unit * 0.025), metric_val, int(unit * 0.064), red_rgb, False),
            (hi_x0 + int(card_w * 0.42), bar_y0 + bar_h + int(unit * 0.042), metric_lbl, int(unit * 0.028), vox_ink_rgb, False),
            (mx0, sc_y + 16, f"TIMELINE  00:{int(sec):02d} / 00:{int(math.ceil(duration_s)):02d}", int(unit * 0.028), vox_ink_rgb, False),
        ))
        return _clamp_delta_luma(img, base_ref, max_delta=0.055)

    def _paint_noir(t: float, e: float) -> np.ndarray:
        pal_bg, pal_hi, pal_spot, pal_pin = _NOIR_PALS[slot]
        base_bgr = np.maximum(np.array(_bgr_tuple(spec.bg or pal_bg), dtype=np.float32), 40.0)
        slate_hi = np.minimum(np.array(_bgr_tuple(pal_hi), dtype=np.float32), 145.0)
        amber_bgr, amber_rgb, pin_red = _bgr_tuple(pal_spot), _rgb_tuple(pal_spot), _bgr_tuple(pal_pin)
        d1 = 0.5 + 0.5 * np.sin((ux_s * 6.0 + uy_s * 4.5 - t * 3.4 + slot * 0.9) * math.pi)
        d2 = 0.5 + 0.5 * np.cos((ux_s * 4.2 - uy_s * 5.2 + t * 2.8) * math.pi)
        base_ref = _wave_bg(ux_s, uy_s, width, height, base_bgr, slate_hi, 0.55 * d1 + 0.45 * d2, 40.0, 150.0)
        img = base_ref.copy()
        step = max(28, int(unit * 0.085))
        _draw_scroll_grid(img, width, height, step, int(round((t * 36.0) % step)), int(round((t * 24.0) % step)), tuple(min(255, int(c) + 26) for c in base_bgr))
        mote_col = tuple(min(255, int(c) + 52) for c in base_bgr)
        for dx_m, dy_m, dv_m in noir_dust:
            mx, my = int(((dx_m + t * 0.11 * dv_m) % 1.0) * width), int(((dy_m + t * 0.09 * dv_m) % 1.0) * height)
            cv2.line(img, (mx, my), (mx - 6, my + 12), mote_col, 1, cv2.LINE_AA)

        scx, scy = 0.50 + 0.14 * math.sin(t * 1.2 + slot * 1.1), 0.46 + 0.08 * math.cos(t * 1.0 + slot * 0.8)
        spot_s = np.exp(-(((ux_s - scx) / 0.46) ** 2 + ((uy_s - scy) / 0.42) ** 2) * 1.10).astype(np.float32)
        spot_full = cv2.resize(spot_s, (width, height), interpolation=cv2.INTER_LINEAR)[..., None]
        img = np.clip(img.astype(np.float32) * (0.92 + 0.22 * spot_full) + np.array([20.0, 36.0, 50.0], np.float32) * spot_full, 40, 248).astype(np.uint8)

        notes = spec.evidence_notes or spec.items or (_short_headline(title_txt, "CASE FILE 01", 18), _short_headline(sub_txt, "KEY CLUE", 18), "TIMELINE MATCH")
        rp = _NOIR_PIN_LAYOUTS[slot]
        pins = [
            (int(width * (rp[0][0] + 0.02 * math.sin(t * 1.5))), int(height * rp[0][1])),
            (int(width * (rp[1][0] + 0.02 * math.cos(t * 1.3))), int(height * rp[1][1])),
            (int(width * (rp[2][0] + 0.02 * math.sin(t * 1.7 + 1.0))), int(height * rp[2][1])),
        ]
        sp1 = min(1.0, e * 1.5)
        cv2.line(img, pins[0], (int(pins[0][0] + (pins[1][0] - pins[0][0]) * sp1), int(pins[0][1] + (pins[1][1] - pins[0][1]) * sp1)), pin_red, max(3, unit // 180), cv2.LINE_AA)
        if e > 0.35:
            sp2 = min(1.0, (e - 0.35) / 0.65)
            p12 = (int(pins[1][0] + (pins[2][0] - pins[1][0]) * sp2), int(pins[1][1] + (pins[2][1] - pins[1][1]) * sp2))
            cv2.line(img, pins[1], p12, pin_red, max(3, unit // 180), cv2.LINE_AA)

        cw, ch, parch, ink_dark = int(unit * 0.34), int(unit * 0.16), _bgr_tuple("#E6DEC8"), _rgb_tuple("#1A1E26")
        texts: list[tuple[int, int, str, int, tuple[int, int, int], bool]] = [
            (int(width * 0.10), int(height * 0.14), _short_headline(title_txt, "CASE DOSSIER", 26), int(unit * 0.044), amber_rgb, False),
        ]
        for idx, (px, py) in enumerate(pins):
            x0, y0 = max(12, px - cw // 2), max(12, py)
            x1, y1 = min(width - 12, x0 + cw), min(height - 12, y0 + ch)
            cv2.rectangle(img, (x0 + 5, y0 + 5), (x1 + 5, y1 + 5), (38, 40, 48), -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), parch, -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), amber_bgr, max(2, unit // 240))
            cv2.circle(img, (px, y0 + 8), max(6, unit // 72), pin_red, -1, cv2.LINE_AA)
            lbl = _short_headline(notes[idx] if idx < len(notes) else f"CLUE 0{idx + 1}", f"CLUE 0{idx + 1}", 18)
            texts.append((x0 + 12, y0 + int(ch * 0.36), lbl, int(unit * 0.030), ink_dark, False))
        return _clamp_delta_luma(_blit_texts(img, texts), base_ref, max_delta=0.055)

    def _paint_podcast(frame_idx: int, fps: int, t: float) -> np.ndarray:
        pal_bg, pal_hi, pal_a, pal_b = _POD_PALS[slot]
        studio_bgr = np.array(_bgr_tuple(spec.bg or pal_bg), dtype=np.float32)
        studio_hi = np.minimum(np.array(_bgr_tuple(pal_hi), dtype=np.float32), 145.0)
        sw = 0.5 + 0.5 * np.sin((ux_s * 5.0 - uy_s * 3.0 + t * 2.8 + slot * 0.8) * math.pi)
        base_ref = _wave_bg(ux_s, uy_s, width, height, studio_bgr, studio_hi, sw, 34.0, 150.0)
        img = base_ref.copy()
        rib_step = max(20, int(unit * 0.055))
        _draw_scroll_grid(img, width, height, rib_step, int(round((t * 26.0) % rib_step)), 0, tuple(min(255, int(c) + 22) for c in studio_bgr), horiz=False, thickness=2)

        def _rms_at(idx: int) -> float:
            if spec.rms_envelope:
                return max(0.05, min(1.0, float(spec.rms_envelope[idx % len(spec.rms_envelope)])))
            ts = idx / 24.0
            return max(0.08, min(1.0, 0.52 + 0.34 * math.sin(ts * 11.5 + (seed % 11)) + 0.14 * math.cos(ts * 19.3)))

        a_active = ((int(t // 1.6) + slot) % 2) == 0
        env_idx = int(round((frame_idx / max(1, fps)) * 24.0))
        rms_now = _rms_at(env_idx)
        pad, gap = max(16, int(unit * 0.055)), max(10, int(unit * 0.025))
        rects = [(pad, int(height * 0.13), width - pad, height // 2 - gap // 2), (pad, height // 2 + gap // 2, width - pad, int(height * 0.80))] if height > width else \
                [(pad, int(height * 0.14), width // 2 - gap // 2, int(height * 0.84)), (width // 2 + gap // 2, int(height * 0.14), width - pad, int(height * 0.84))]
        mirror_av = (slot % 2) == 1
        p_act, p_idle = tuple(min(255, int(c) + 18) for c in studio_bgr), tuple(max(28, int(c) - 6) for c in studio_bgr)
        texts: list[tuple[int, int, str, int, tuple[int, int, int], bool]] = [
            (pad, int(height * 0.075), _short_headline(title_txt, "STUDIO CONVERSATION", 28), int(unit * 0.036), (241, 245, 249), False),
        ]
        spk = (spec.speakers[0] if len(spec.speakers) >= 1 else "HOST A", spec.speakers[1] if len(spec.speakers) >= 2 else "HOST B")
        for (x0, y0, x1, y1), name, p_hex, rms_lvl, active, phases in zip(
            rects, spk, (pal_a, pal_b), (rms_now if a_active else max(0.10, rms_now * 0.28), rms_now if not a_active else max(0.10, rms_now * 0.28)),
            (a_active, not a_active), pod_phases,
        ):
            pw, ph, col, col_rgb = x1 - x0, y1 - y0, _bgr_tuple(p_hex), _rgb_tuple(p_hex)
            cv2.rectangle(img, (x0, y0), (x1, y1), p_act if active else p_idle, -1)
            cv2.rectangle(img, (x0, y0), (x1, y1), col if active else _bgr_tuple("#475569"), max(3, unit // 160))
            av_r = max(16, int(min(pw, ph) * 0.16))
            av_cx, av_cy = x0 + int(pw * (0.78 if mirror_av else 0.22)), y0 + int(ph * 0.44)
            cv2.circle(img, (av_cx, av_cy), av_r + int(round(rms_lvl * av_r * 0.35)), tuple(max(30, int(c * 0.45)) for c in col), max(2, unit // 240), cv2.LINE_AA)
            cv2.circle(img, (av_cx, av_cy), av_r, col if active else _bgr_tuple("#64748B"), -1, cv2.LINE_AA)
            cv2.circle(img, (av_cx, av_cy - av_r // 4), max(4, av_r // 3), p_idle, -1, cv2.LINE_AA)
            wf_x0, wf_w, wf_cy = x0 + int(pw * (0.06 if mirror_av else 0.40)), max(40, int(pw * 0.54)), y0 + int(ph * 0.46)
            bar_w, max_bh = max(3, int(wf_w / 27.2)), max(14, int(ph * 0.34))
            for k in range(16):
                b_rms = _rms_at(max(0, env_idx - (k % 5))) * (1.0 if active else 0.28)
                bh = max(4, int(max_bh * b_rms * (0.45 + 0.55 * abs(math.sin(t * 7.5 + float(phases[k]) + k * 0.42)))))
                bx = wf_x0 + int((k + 0.5) * wf_w / 16)
                cv2.rectangle(img, (bx - bar_w // 2, wf_cy - bh), (bx + bar_w // 2, wf_cy + bh), col if active else _bgr_tuple("#64748B"), -1)
            bh_p, bw_p = max(24, int(unit * 0.055)), min(pw - 24, max(100, int(unit * 0.28)))
            bx0, by0 = x0 + 14, y1 - bh_p - 14
            cv2.rectangle(img, (bx0, by0), (bx0 + bw_p, by0 + bh_p), _bgr_tuple("#141923"), -1)
            cv2.rectangle(img, (bx0, by0), (bx0 + bw_p, by0 + bh_p), col, 2)
            texts.append((bx0 + 12, by0 + int(bh_p * 0.22), f"{'● ' if active else '○ '}{name}", int(unit * 0.032), col_rgb if active else (180, 192, 208), False))
        return _clamp_delta_luma(_blit_texts(img, texts), base_ref, max_delta=0.055)

    def _paint_kinetic(t: float, u: float) -> np.ndarray:
        pal_bg, pal_hi, pal_acc, pal_sec = _KIN_PALS[slot]
        ed_bg = np.array(_bgr_tuple(spec.bg or pal_bg), dtype=np.float32)
        ed_hi = np.minimum(np.array(_bgr_tuple(pal_hi), dtype=np.float32), 145.0)
        acc_k = spec.accent if spec.accent != "#D94E41" else pal_acc
        verm, verm_rgb = _bgr_tuple(acc_k), _rgb_tuple(acc_k)
        cyan, cyan_rgb = _bgr_tuple(pal_sec), _rgb_tuple(pal_sec)
        ivory, ivory_rgb = _bgr_tuple(spec.ink or "#F8F7F4"), _rgb_tuple(spec.ink or "#F8F7F4")

        stripe = 0.5 + 0.5 * np.sin((ux_s * 6.4 + uy_s * 4.2 - t * 3.6 + slot * 0.9) * math.pi)
        base_ref = _wave_bg(ux_s, uy_s, width, height, ed_bg, ed_hi, stripe, 34.0, 150.0)
        img = base_ref.copy()
        rib_h, tick_step = max(18, int(height * 0.045)), max(36, int(width * 0.14))
        cv2.rectangle(img, (0, 0), (width, rib_h), verm, -1)
        cv2.rectangle(img, (0, height - rib_h), (width, height), tuple(min(255, int(c) + 18) for c in ed_bg), -1)
        t_off = int(round((t * 95.0) % tick_step))
        for kx in range(-tick_step + t_off, width + tick_step, tick_step):
            cv2.rectangle(img, (kx, 4), (kx + tick_step // 3, rib_h - 4), ivory, -1)
            cv2.rectangle(img, (width - kx, height - rib_h + 4), (width - kx + tick_step // 3, height - 4), cyan, -1)

        flip_v = (slot % 2) == 1
        hero_y0, hero_y1, chart_y0 = int(height * (0.48 if flip_v else 0.15)), int(height * (0.75 if flip_v else 0.42)), int(height * (0.14 if flip_v else 0.48))
        cv2.rectangle(img, (mx0, hero_y0), (mx1, hero_y1), tuple(min(255, int(c) + 16) for c in ed_bg), -1)
        cv2.rectangle(img, (mx0, hero_y0), (mx0 + max(8, unit // 55), hero_y1), verm, -1)

        raw_m = spec.metric_value or spec.price or _extract_metric_from_text(prompt_hint or spec.title, f"+{int(round(spec.progress * 100))}%")
        pref, t_num, suff, decs = _parse_numeric_target(raw_m, fallback=spec.progress * 100.0)
        cur_v = t_num * _ease_continuous(u)
        ticker_txt = f"{pref}{cur_v:.{decs}f}{suff}" if decs > 0 else f"{pref}{int(round(cur_v))}{suff}"

        bar_rows = [(lbl, max(0.05, min(1.0, float(v)))) for lbl, v in spec.bars[:4]] if spec.bars else \
                   [(_short_headline(it, f"ITEM {i + 1}", 16), max(0.25, min(1.0, 0.92 - i * 0.18))) for i, it in enumerate(spec.items[:4])] if spec.items else \
                   [("BASELINE", 0.36), ("OPTIMIZED", 0.74), ("TARGET", 0.95)]
        row_h, bar_h = max(36, int(unit * 0.105)), max(16, int(max(36, int(unit * 0.105)) * 0.46))
        bar_track = tuple(min(255, int(c) + 24) for c in ed_bg)
        texts: list[tuple[int, int, str, int, tuple[int, int, int], bool]] = [
            (mx0 + 22, hero_y0 + int(unit * 0.03), _short_headline(title_txt, "KINETIC BRIEF", 24), int(unit * 0.046), ivory_rgb, False),
            (mx0 + 22, hero_y0 + int((hero_y1 - hero_y0) * 0.42), ticker_txt, int(unit * 0.095), verm_rgb, False),
        ]
        for idx, (lbl, frac) in enumerate(bar_rows):
            ry = chart_y0 + idx * row_h
            grow = _ease_continuous(min(1.0, max(0.08, (u - idx * 0.08) / 0.85)))
            col = verm if idx == len(bar_rows) - 1 else (cyan if idx % 2 == 1 else _bgr_tuple("#64748B"))
            _bar_track(img, mx0, ry + int(row_h * 0.42), mx1, ry + int(row_h * 0.42) + bar_h, frac * grow * (0.94 + 0.06 * math.sin(t * 5.0 + idx * 1.4)), bar_track, col)
            texts.append((mx0, ry, lbl, int(unit * 0.030), ivory_rgb, False))
            texts.append((mx1 - int(unit * 0.12), ry, f"{int(round(frac * grow * 100))}%", int(unit * 0.030), cyan_rgb, False))
        return _clamp_delta_luma(_blit_texts(img, texts), base_ref, max_delta=0.055)

    def _paint_storyboard(frame_idx: int, fps: int, t: float, e: float, img: np.ndarray) -> np.ndarray:
        active_h = min(height, max(16, int(round(width / 2.39))))
        y0, y1 = (height - active_h) // 2, (height + active_h) // 2
        img[:y0], img[y1:] = bg_bgr, bg_bgr
        pan_dir = -1.0 if spec.camera_move == "pan_left" else 1.0
        vp_x = width * (0.5 + (0.18 * pan_dir * math.sin(t * 1.9) if spec.camera_move in ("pan_right", "pan_left") else 0.08 * math.sin(t * 1.6)))
        vp_y = y0 + active_h * (0.48 + (-0.12 * (e - 0.5) if spec.camera_move in ("tilt_up", "crane") else 0.04 * math.cos(t * 1.8)))
        pillar_col, grid_col = tuple(min(255, c + 44) for c in bg_bgr), tuple(min(255, c + 68) for c in bg_bgr)
        for k in range(7):
            px = int(width * (((k / 7.0) + pan_dir * t * 0.48) % 1.0))
            pw_col = max(8, int(width * (0.04 + 0.03 * math.sin(k + t * 2.0))))
            cv2.rectangle(img, (px - pw_col // 2, y0), (px + pw_col // 2, y1), pillar_col, -1)
        cv2.line(img, (0, int(vp_y)), (width, int(vp_y)), grid_col, 2, cv2.LINE_AA)
        dolly_ph = (1.0 - (t * 1.35) % 1.0) if spec.camera_move == "dolly_out" else ((t * 1.35) % 1.0)
        for k in range(-6, 7):
            cv2.line(img, (int(vp_x), int(vp_y)), (int(vp_x + k * width * 0.20 * (1.0 + 0.35 * e)), y1), grid_col, 2, cv2.LINE_AA)
        for k in range(1, 7):
            gy = int(vp_y + (y1 - vp_y) * ((((k / 6.0) + dolly_ph / 6.0) % 1.0) ** 1.5))
            if y0 < gy < y1:
                cv2.line(img, (0, gy), (width, gy), grid_col, 2, cv2.LINE_AA)
        sub_s = 0.85 + 0.48 * e
        sb_w, sb_h = int(active_h * 0.32 * sub_s), int(active_h * 0.46 * sub_s)
        sb_x, sb_y = int(width * 0.50 - sb_w * 0.5 - width * 0.12 * (e - 0.5)), int(vp_y - sb_h * 0.42)
        cv2.rectangle(img, (sb_x, sb_y), (sb_x + sb_w, sb_y + sb_h), tuple(min(255, c + 58) for c in bg_bgr), -1)
        cv2.rectangle(img, (sb_x, sb_y), (sb_x + sb_w, sb_y + sb_h), acc_bgr, max(3, unit // 180), cv2.LINE_AA)
        pad_x, pad_y, blen, bw = max(16, int(width * 0.05)), max(12, int(active_h * 0.08)), max(18, int(min(width, active_h) * 0.14)), max(2, unit // 220)
        corners = (
            ((pad_x, y0 + pad_y), (1, 1)), ((width - pad_x, y0 + pad_y), (-1, 1)),
            ((pad_x, y1 - pad_y), (1, -1)), ((width - pad_x, y1 - pad_y), (-1, -1)),
        )
        for (cx_b, cy_b), (dx_b, dy_b) in corners:
            cv2.line(img, (cx_b, cy_b), (cx_b + dx_b * blen, cy_b), ink_bgr, bw, cv2.LINE_AA)
            cv2.line(img, (cx_b, cy_b), (cx_b, cy_b + dy_b * blen), ink_bgr, bw, cv2.LINE_AA)
        ch_r, mx_c, my_c = max(10, unit // 45), width // 2, (y0 + y1) // 2
        cv2.line(img, (mx_c - ch_r, my_c), (mx_c + ch_r, my_c), acc_bgr, max(2, bw), cv2.LINE_AA)
        cv2.line(img, (mx_c, my_c - ch_r), (mx_c, my_c + ch_r), acc_bgr, max(2, bw), cv2.LINE_AA)
        arr_l, ay = int(width * (0.18 + 0.14 * ((t * 0.8) % 1.0))), y1 - pad_y - max(14, active_h // 10)
        cv2.arrowedLine(img, (mx_c - arr_l // 2, ay), (mx_c + arr_l // 2, ay), acc_bgr, max(3, bw), cv2.LINE_AA, tipLength=0.22)
        sec, tag_sz = frame_idx / max(1, fps), max(12, int(unit * 0.028))
        tc = f"TC {int(sec // 60):02d}:{int(sec % 60):02d}:{frame_idx % max(1, fps):02d}"
        return _blit_texts(img, (
            (pad_x + 8, y0 + pad_y + 6, f"{spec.focal_mm}mm ANAMORPHIC 2.39:1  |  {spec.camera_move.upper()}", tag_sz, acc_rgb, False),
            (pad_x + 8, y1 - pad_y - int(unit * 0.042), f"{title_txt}  ·  {tc}", tag_sz, ink_rgb, False),
        ))

    def paint(frame_idx: int, fps: int) -> np.ndarray:
        t = (frame_idx / max(1, fps)) * spec.speed
        u = min(1.0, (frame_idx / max(1, fps)) / max(duration_s, 1e-3))
        e = _ease_continuous(u)
        if spec.variant == "vox_documentary":
            return _paint_vox(frame_idx, fps, t, u, e)
        if spec.variant == "noir_mystery":
            return _paint_noir(t, e)
        if spec.variant == "podcast_split":
            return _paint_podcast(frame_idx, fps, t)
        if spec.variant == "kinetic_editorial":
            return _paint_kinetic(t, u)

        w1 = 0.5 + 0.5 * np.sin((ux_s * 5.2 + uy_s * 3.4 - t * 3.2) * math.pi)
        w2 = 0.5 + 0.5 * np.cos((ux_s * 3.6 - uy_s * 4.8 + t * 2.5) * math.pi)
        img = _wave_bg(ux_s, uy_s, width, height, bg_vec, acc_vec, 0.26 * (0.55 * w1 + 0.45 * w2), 22.0, 245.0)
        if spec.variant == "storyboard_animatic":
            return _paint_storyboard(frame_idx, fps, t, e, img)

        c1_pt = (int(width * (0.76 + 0.12 * math.sin(t * 2.2))), int(height * (0.20 + 0.08 * math.cos(t * 1.9))))
        c2_pt = (int(width * (0.22 + 0.10 * math.cos(t * 2.1))), int(height * (0.78 + 0.08 * math.sin(t * 2.4))))
        cv2.circle(img, c1_pt, int(unit * 0.25), card_bgr, max(4, unit // 140), cv2.LINE_AA)
        cv2.circle(img, c2_pt, int(unit * 0.20), card_bgr, max(4, unit // 160), cv2.LINE_AA)
        x0_s, x1_s = int(width * 0.10), int(width * (0.84 if height > width else 0.90))
        mw_s = x1_s - x0_s
        texts: list[tuple[int, int, str, int, tuple[int, int, int], bool]] = []

        if spec.variant in ("default", "title_split"):
            bar_y, slide_px = int(height * (0.24 if spec.variant == "default" else 0.48)), int((1.0 - e) * unit * 0.05)
            cv2.rectangle(img, (x0_s, bar_y), (x0_s + max(12, int(mw_s * e)), bar_y + max(6, unit // 120)), acc_bgr, -1)
            cv2.circle(img, (x0_s + int(mw_s * ((t * 0.65) % 1.0)), bar_y + max(3, unit // 240)), max(6, unit // 90), sec_bgr, -1, cv2.LINE_AA)
            texts += [(x0_s, bar_y - int(unit * 0.085) + slide_px, title_txt, int(unit * 0.062), ink_rgb, False),
                      (x0_s, bar_y + int(unit * 0.025) - slide_px, sub_txt, int(unit * 0.036), acc_rgb, False)]

        if spec.variant in ("default", "gauge"):
            gc_x, gc_y = width // 2, int(height * (0.46 if spec.variant == "default" else 0.42))
            g_r, g_th, val = int(unit * (0.15 if spec.variant == "default" else 0.22)), max(8, int(unit * 0.028)), max(0.08, spec.progress * e)
            cv2.circle(img, (gc_x, gc_y), g_r, card_bgr, g_th, cv2.LINE_AA)
            cv2.ellipse(img, (gc_x, gc_y), (g_r, g_r), -90, 0, int(round(360 * val)), acc_bgr, g_th, cv2.LINE_AA)
            rot = int(round((t * 145.0) % 360.0))
            cv2.ellipse(img, (gc_x, gc_y), (g_r + g_th + 8, g_r + g_th + 8), rot, 0, 110, sec_bgr, max(4, g_th // 2), cv2.LINE_AA)
            cv2.ellipse(img, (gc_x, gc_y), (g_r + g_th + 8, g_r + g_th + 8), rot + 180, 0, 95, acc_bgr, max(4, g_th // 2), cv2.LINE_AA)
            pb_y, pb_h = gc_y + g_r + int(unit * 0.07), max(12, int(unit * 0.026))
            _bar_track(img, x0_s, pb_y, x1_s, pb_y + pb_h, val, card_bgr, sec_bgr)
            if spec.variant == "gauge":
                bw_bar, base_by = max(10, mw_s // 16), pb_y + pb_h + int(unit * 0.16)
                for k in range(8):
                    bx, bh = x0_s + int((k + 0.5) * mw_s / 8), int(unit * (0.04 + 0.09 * (0.5 + 0.5 * math.sin(t * 5.8 + k * 0.85))))
                    cv2.rectangle(img, (bx - bw_bar // 2, base_by - bh), (bx + bw_bar // 2, base_by), acc_bgr if k % 2 == 0 else sec_bgr, -1)
            texts.append((gc_x, gc_y, f"{int(round(val * 100))}%", int(unit * 0.060), ink_rgb, True))

        if spec.variant in ("default", "checklist"):
            start_y, row_h = int(height * (0.64 if spec.variant == "default" else 0.26)), int(unit * 0.095)
            for idx, item_txt in enumerate(items[:3]):
                iu = _ease_continuous(min(1.0, max(0.0, (u - idx * 0.10) / 0.80)))
                ry, rx = start_y + idx * row_h, x0_s + int((1.0 - iu) * unit * 0.08) + int(round(math.sin(t * 3.2 + idx * 1.4) * unit * 0.008))
                cv2.rectangle(img, (rx, ry), (x1_s, ry + int(row_h * 0.78)), card_bgr, -1)
                ic_x, ic_y, ic_r = rx + int(row_h * 0.38), ry + int(row_h * 0.39), max(8, int(row_h * 0.24))
                cv2.circle(img, (ic_x, ic_y), ic_r, sec_bgr if iu > 0.45 else acc_bgr, -1, cv2.LINE_AA)
                if iu > 0.45:
                    cv2.line(img, (ic_x - ic_r // 2, ic_y), (ic_x - ic_r // 8, ic_y + ic_r // 2), ink_bgr, max(2, unit // 260), cv2.LINE_AA)
                    cv2.line(img, (ic_x - ic_r // 8, ic_y + ic_r // 2), (ic_x + ic_r // 2, ic_y - ic_r // 3), ink_bgr, max(2, unit // 260), cv2.LINE_AA)
                texts.append((rx + int(row_h * 0.76), ry + int(row_h * 0.20), item_txt, int(unit * 0.036), ink_rgb, False))

        if spec.variant == "packshot":
            cy0, cy1 = int(height * 0.20), int(height * 0.72)
            cv2.rectangle(img, (x0_s, cy0), (x1_s, cy1), card_bgr, -1)
            cv2.rectangle(img, (x0_s, cy0), (x1_s, cy1), acc_bgr, max(3, unit // 200))
            pc_x, pc_y = (x0_s + x1_s) // 2, int((cy0 + cy1) * 0.46)
            cv2.circle(img, (pc_x, pc_y), int(unit * (0.12 + 0.022 * math.sin(t * 4.0))), acc_bgr, -1, cv2.LINE_AA)
            cta_y0, cta_h, pulse = int(height * 0.60), int(unit * 0.09), int(round(math.sin(t * 5.2) * unit * 0.012))
            cv2.rectangle(img, (x0_s + int(mw_s * 0.12) - pulse, cta_y0), (x1_s - int(mw_s * 0.12) + pulse, cta_y0 + cta_h), sec_bgr, -1)
            texts += [(x0_s + int(mw_s * 0.08), cy0 + int(unit * 0.04), title_txt, int(unit * 0.055), ink_rgb, False),
                      (pc_x, pc_y, price_txt, int(unit * 0.070), ink_rgb, True),
                      (pc_x, cta_y0 + cta_h // 2, cta_txt, int(unit * 0.040), ink_rgb, True)]

        return _blit_texts(img, texts)

    return paint


_MODE_BUILDERS: dict[str, Callable[..., Callable[[int, int], np.ndarray]]] = {
    "stick_figure": _build_stick_figure_painter,
    "manga_motion": _build_manga_motion_painter,
    "ken_burns_25d": _build_ken_burns_painter,
    "flat_infographic": _build_flat_infographic_painter,
}


def mode_workflow_hash(mode: str) -> str:
    """Stable per-mode implementation hash so editing one mode never invalidates other modes' caches."""
    digest = hashlib.sha256(inspect.getsource(_MODE_BUILDERS[mode]).encode("utf-8")).hexdigest()[:16]
    return f"canvas2d:v{CACHE_VERSION}:{mode}:{digest}"


def painter(
    spec: Canvas2DSpec,
    width: int,
    height: int,
    seed: int,
    *,
    duration_s: float = 4.0,
    src_img: np.ndarray | None = None,
    prompt: str = "",
) -> Callable[[int, int], np.ndarray]:
    """Return `paint(frame_idx, fps) -> BGR uint8 frame` for any Canvas2DSpec mode."""
    base_paint = (
        _build_flat_infographic_painter(spec, width, height, seed, duration_s, src_img, prompt_hint=prompt)
        if spec.mode == "flat_infographic"
        else _MODE_BUILDERS[spec.mode](spec, width, height, seed, duration_s, src_img)
    )
    if spec.camera_spec is None:
        return base_paint
    cam = spec.camera_spec

    def paint_with_camera(frame_idx: int, fps: int) -> np.ndarray:
        frame = base_paint(frame_idx, fps)
        t = (frame_idx / max(1, fps)) * spec.speed
        u = min(1.0, (frame_idx / max(1, fps)) / max(duration_s, 1e-3))
        return _apply_camera_2d(frame, cam, t, u, seed, is_matte=False)

    return paint_with_camera


def matte_painter(spec: Canvas2DSpec, width: int, height: int, seed: int, *, duration_s: float = 4.0) -> Callable[[int, int], np.ndarray]:
    """Return `paint_matte(frame_idx, fps) -> uint8 grayscale alpha mask` matching Canvas2DSpec framing."""
    return _build_matte_painter(spec, width, height, seed, duration_s)


def _encode_parallel(out: Path, width: int, height: int, fps: int, num_frames: int, frame_bytes_fn: Callable[[int], bytes]) -> None:
    """Bounded-RAM sliding-window parallel render writing strictly in 0..num_frames-1 order."""
    workers = 2 if memory.low() else min(8, os.cpu_count() or 1)
    workers = min(workers, max(1, num_frames))
    with Encoder(out, width, height, fps) as enc:
        if workers <= 1 or num_frames <= 1:
            for i in range(num_frames):
                enc.write(frame_bytes_fn(i))
            return
        window = workers * 2
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = deque(pool.submit(frame_bytes_fn, i) for i in range(min(window, num_frames)))
            nxt = len(pending)
            while pending:
                enc.write(pending.popleft().result())
                if nxt < num_frames:
                    pending.append(pool.submit(frame_bytes_fn, nxt))
                    nxt += 1


class Canvas2DBackend(RenderBackend):
    """Deterministic pure-CPU 2D animation backend (`canvas2d`)."""

    name = "canvas2d"
    kinds = frozenset({"fx", "video"})

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        try:
            Canvas2DSpec(**job.params)
        except (ValueError, TypeError) as e:
            out.append(str(e))
        return out

    def workflow(self, job: JobSpec) -> str:
        return mode_workflow_hash(Canvas2DSpec(**job.params).mode)

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        spec = Canvas2DSpec(**job.params)
        meta: dict[str, Any] = {"spec": spec.model_dump(mode="json"), "mode": spec.mode, "workflow": self.workflow(job)}
        if spec.mode == "ken_burns_25d":
            meta["motion_evidence"] = "synthetic"
        if spec.emit_matte:
            meta["emit_matte"] = True
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata=meta)

    def submit(self, job: JobSpec) -> RenderResult:
        meta = dict(self.plan(job).metadata)
        spec = Canvas2DSpec(**job.params)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out = self.out_dir / f"{job.id}.mp4"
        duration_s = max(job.num_frames / max(1, job.fps), 1.0 / max(1, job.fps))
        paint = painter(spec, job.width, job.height, job.seed, duration_s=duration_s, src_img=_source_image_for_job(job), prompt=job.prompt)
        fps = job.fps

        if spec.mode == "manga_motion" and spec.cadence > 1 and spec.camera_spec is None:
            # Render each unique cadence beat once in parallel, then emit in strict 0..num_frames-1 order
            step_indices = list(range(0, job.num_frames, spec.cadence))
            workers = 2 if memory.low() else min(8, os.cpu_count() or 1, max(1, len(step_indices)))
            with Encoder(out, job.width, job.height, fps) as enc:
                if workers <= 1 or len(step_indices) <= 1:
                    for s_idx in step_indices:
                        raw = paint(s_idx, fps).tobytes()
                        for _ in range(min(spec.cadence, job.num_frames - s_idx)):
                            enc.write(raw)
                else:
                    window = workers * 2
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        pending = deque((s_idx, pool.submit(lambda idx: paint(idx, fps).tobytes(), s_idx)) for s_idx in step_indices[:window])
                        nxt = len(pending)
                        while pending:
                            s_idx, fut = pending.popleft()
                            raw = fut.result()
                            for _ in range(min(spec.cadence, job.num_frames - s_idx)):
                                enc.write(raw)
                            if nxt < len(step_indices):
                                ns = step_indices[nxt]
                                pending.append((ns, pool.submit(lambda idx: paint(idx, fps).tobytes(), ns)))
                                nxt += 1
        else:
            _encode_parallel(out, job.width, job.height, fps, job.num_frames, lambda i: paint(i, fps).tobytes())

        if (got := probe(out)["frames"]) != job.num_frames:
            raise BackendError(f"{job.id}: encoded {got} frames, expected {job.num_frames}")

        outputs: tuple[Path, ...] = (out,)
        if spec.emit_matte:
            matte_out = self.out_dir / f"{job.id}.matte.mp4"
            sidecar_out = self.out_dir / f"{job.id}.matte.json"
            paint_m = matte_painter(spec, job.width, job.height, job.seed, duration_s=duration_s)
            _encode_parallel(matte_out, job.width, job.height, fps, job.num_frames, lambda i: cv2.cvtColor(paint_m(i, fps), cv2.COLOR_GRAY2BGR).tobytes())
            if (mgot := probe(matte_out)["frames"]) != job.num_frames:
                raise BackendError(f"{job.id}: encoded {mgot} matte frames, expected {job.num_frames}")
            matte_sha = sha256_file(matte_out)
            atomic_write_json(sidecar_out, {
                "provider": "canvas2d",
                "sha256": matte_sha,
                "rights": {
                    "tier": "L1",
                    "commercial_use": "allowed",
                    "license_id": "MIT",
                    "caveat": "Deterministic pure-CPU canvas2d foreground alpha matte",
                },
                "status": "HOLD",
            })
            meta["matte_sha256"] = matte_sha
            meta["matte_sidecar"] = sidecar_out.name
            outputs = (out, matte_out)

        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=outputs, metadata=meta)
