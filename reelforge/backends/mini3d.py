"""Zero-dependency pure-CPU NumPy 3D modeling, studio lighting, cinema camera & hi-bit pixel shader engine.

Renders product boxes (with optional front UV texture), geometric primitives, and procedural skyscraper
cityscapes entirely on CPU using vectorized ray/plane intersection, 3-point studio lighting, soft contact
shadows, continuous camera trajectories, seamless loop support, and a 1-click hi-bit ordered-Bayer pixel shader.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from reelforge.media import Encoder, sha256_file

SceneMode = Literal["product_box", "primitives", "city_grid"]
CameraTrajectory = Literal["orbit", "dolly", "push_in", "hero_reveal", "flyover"]

# 4x4 normalized Bayer ordered dithering matrix in [-0.5, 0.5]
_BAYER_4X4 = (
    np.array(
        [
            [0, 8, 2, 10],
            [12, 4, 14, 6],
            [3, 11, 1, 9],
            [15, 7, 13, 5],
        ],
        dtype=np.float32,
    )
    / 16.0
    - 0.5
)


@dataclass(frozen=True)
class Mini3DScene:
    """Declarative pure-CPU 3D scene specification."""

    mode: SceneMode = "product_box"
    width: int = 540
    height: int = 960
    trajectory: CameraTrajectory = "hero_reveal"
    box_size: tuple[float, float, float] = (0.72, 1.05, 0.34)  # (W, H, D)
    primary_rgb: tuple[int, int, int] = (218, 92, 38)
    accent_rgb: tuple[int, int, int] = (34, 82, 168)
    bg_top_rgb: tuple[int, int, int] = (232, 224, 212)
    bg_bottom_rgb: tuple[int, int, int] = (142, 118, 96)
    floor_rgb: tuple[int, int, int] = (132, 112, 92)
    front_texture: Path | str | None = None
    hi_bit_pixel: bool = False
    pixel_scale: int = 6
    palette_levels: int = 6
    dither_strength: float = 0.14
    seamless_loop: bool = False
    seed: int = 42


def _norm3(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def _camera_basis(pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fwd = _norm3(target - pos)
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = _norm3(np.cross(fwd, world_up))
    up = _norm3(np.cross(right, fwd))
    return right, up, fwd


def _camera_pose(scene: Mini3DScene, u: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (cam_pos, look_target, fov_y_deg) for normalized progress u in [0, 1]."""
    eased = u * u * (3.0 - 2.0 * u)
    if scene.mode == "city_grid" or scene.trajectory == "flyover":
        z = 7.5 - 4.2 * u
        x = 1.4 * math.sin(2.0 * math.pi * u) if scene.seamless_loop else -1.1 + 2.2 * eased
        y = 3.2 - 0.8 * math.sin(math.pi * u)
        return np.array([x, y, z], dtype=np.float32), np.array([0.0, 0.6, z - 4.5], dtype=np.float32), 46.0

    if scene.trajectory == "orbit":
        angle = 2.0 * math.pi * u if scene.seamless_loop else -0.55 + 1.15 * eased
        rad = 3.1
        return (
            np.array([rad * math.sin(angle), 0.72 + 0.12 * math.sin(2.0 * math.pi * u), rad * math.cos(angle)], dtype=np.float32),
            np.array([0.0, 0.52, 0.0], dtype=np.float32),
            36.0,
        )
    if scene.trajectory == "dolly":
        x = -0.85 + 1.70 * eased
        return np.array([x, 0.78, 3.05], dtype=np.float32), np.array([0.0, 0.52, 0.0], dtype=np.float32), 36.0
    if scene.trajectory == "push_in":
        z = 3.55 - 0.85 * eased
        return np.array([0.38 * (1.0 - eased), 0.68, z], dtype=np.float32), np.array([0.0, 0.52, 0.0], dtype=np.float32), 35.0
    # hero_reveal: subtle cinema arc + gentle push
    angle = (0.38 * math.sin(2.0 * math.pi * u)) if scene.seamless_loop else (-0.42 + 0.78 * eased)
    rad = 3.35 - 0.45 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u) if scene.seamless_loop else eased)
    return (
        np.array([rad * math.sin(angle), 0.65 + 0.18 * eased, rad * math.cos(angle)], dtype=np.float32),
        np.array([0.0, 0.52, 0.0], dtype=np.float32),
        35.0,
    )


def _intersect_aabb(
    ro: np.ndarray, rd: np.ndarray, bmin: np.ndarray, bmax: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized ray vs AABB intersection returning (hit_mask, t_hit, normal)."""
    inv = np.where(np.abs(rd) > 1e-8, 1.0 / np.where(np.abs(rd) > 1e-8, rd, 1e-8), np.sign(rd) * 1e8)
    t0 = (bmin - ro) * inv
    t1 = (bmax - ro) * inv
    tmin = np.minimum(t0, t1)
    tmax = np.maximum(t0, t1)
    t_enter = np.max(tmin, axis=-1)
    t_exit = np.min(tmax, axis=-1)
    hit = (t_exit >= np.maximum(t_enter, 0.001)) & (t_enter > 0.001)

    # Normal along axis that achieved t_enter
    n = np.zeros_like(rd)
    for ax in range(3):
        is_ax = np.abs(tmin[..., ax] - t_enter) < 1e-4
        n[..., ax] = np.where(is_ax, -np.sign(rd[..., ax]), 0.0)
    n = _norm3(n)
    return hit, np.where(hit, t_enter, np.inf), n


def _intersect_sphere(
    ro: np.ndarray, rd: np.ndarray, center: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oc = ro - center
    b = np.sum(oc * rd, axis=-1)
    c = np.sum(oc * oc, axis=-1) - radius * radius
    disc = b * b - c
    hit = disc > 0.0
    t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
    hit &= t > 0.001
    p = ro + rd * np.where(hit, t, 0.0)[..., None]
    n = _norm3(p - center)
    return hit, np.where(hit, t, np.inf), n


def _shade_3point(
    albedo: np.ndarray,
    normal: np.ndarray,
    view_dir: np.ndarray,
    *,
    shininess: float = 36.0,
    spec_strength: float = 0.28,
) -> np.ndarray:
    """Three-point studio lighting (warm key, cool fill, crisp rim) + Blinn-Phong specular."""
    key_dir = _norm3(np.array([0.55, 0.72, 0.65], dtype=np.float32))
    fill_dir = _norm3(np.array([-0.70, 0.35, 0.45], dtype=np.float32))
    rim_dir = _norm3(np.array([-0.20, 0.65, -0.78], dtype=np.float32))

    nd_key = np.clip(np.sum(normal * key_dir, axis=-1, keepdims=True), 0.0, 1.0)
    nd_fill = np.clip(np.sum(normal * fill_dir, axis=-1, keepdims=True), 0.0, 1.0)
    nd_rim = np.clip(np.sum(normal * rim_dir, axis=-1, keepdims=True), 0.0, 1.0)
    fresnel = np.power(1.0 - np.clip(np.sum(normal * view_dir, axis=-1, keepdims=True), 0.0, 1.0), 3.0)

    half_v = _norm3(key_dir + view_dir)
    spec = np.power(np.clip(np.sum(normal * half_v, axis=-1, keepdims=True), 0.0, 1.0), shininess) * spec_strength

    key_col = np.array([1.05, 0.99, 0.92], dtype=np.float32)
    fill_col = np.array([0.85, 0.92, 1.04], dtype=np.float32)
    rim_col = np.array([1.02, 0.96, 0.88], dtype=np.float32)

    lit = albedo * (0.24 + 0.78 * nd_key * key_col + 0.26 * nd_fill * fill_col)
    lit += (0.28 * nd_rim * fresnel) * rim_col + spec * key_col
    return np.clip(lit, 0.0, 1.0)


def apply_hi_bit_pixel_shader(
    frame_bgr: np.ndarray,
    *,
    pixel_scale: int = 6,
    levels: int = 6,
    dither_strength: float = 0.14,
) -> np.ndarray:
    """Convert any BGR frame to crisp hi-bit pixel art (ordered Bayer dithering + palette quant + nearest upscale)."""
    h, w = frame_bgr.shape[:2]
    scale = max(2, int(pixel_scale))
    lw, lh = max(16, w // scale), max(16, h // scale)
    small = cv2.resize(frame_bgr, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    # Tile 4x4 Bayer matrix across low-res grid
    ty = (lh + 3) // 4
    tx = (lw + 3) // 4
    bayer = np.tile(_BAYER_4X4, (ty, tx))[:lh, :lw, None]

    lv = max(2, int(levels))
    dithered = np.clip(small + bayer * float(dither_strength), 0.0, 1.0)
    quant = np.round(dithered * (lv - 1)) / float(lv - 1)
    out_small = np.clip(quant * 255.0, 0, 255).astype(np.uint8)
    return cv2.resize(out_small, (w, h), interpolation=cv2.INTER_NEAREST)


def _load_front_texture(tex_path: Path | str | None) -> np.ndarray | None:
    if not tex_path:
        return None
    p = Path(tex_path)
    if not p.is_file():
        return None
    buf = np.fromfile(str(p), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        return None
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _render_city_grid(scene: Mini3DScene, ro: np.ndarray, rd: np.ndarray, rw: int, rh: int) -> np.ndarray:
    """Procedural skyscraper skyline with emissive windows and atmospheric perspective."""
    rng = np.random.default_rng(scene.seed)
    yy = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None, None]
    sky_top = np.array([22, 34, 62], dtype=np.float32) / 255.0
    sky_hor = np.array([214, 134, 88], dtype=np.float32) / 255.0
    img = sky_top * (1.0 - yy) + sky_hor * yy
    img = np.broadcast_to(img, (rh, rw, 3)).copy()

    best_t = np.full((rh, rw), np.inf, dtype=np.float32)
    # Ground plane y = 0
    hit_g = rd[..., 1] < -1e-4
    tg = np.where(hit_g, -ro[1] / np.where(hit_g, rd[..., 1], -1.0), np.inf)
    valid_g = hit_g & (tg > 0.01) & (tg < 30.0)
    best_t = np.where(valid_g, tg, best_t)
    gp = ro + rd * np.where(valid_g, tg, 0.0)[..., None]
    road = ((np.abs(gp[..., 0]) < 0.75) | (np.abs(np.mod(gp[..., 2] + 1.5, 3.0) - 1.5) < 0.25)).astype(np.float32)
    g_col = (0.12 + 0.06 * road)[..., None] * np.array([0.85, 0.90, 1.0], dtype=np.float32)
    img = np.where(valid_g[..., None], g_col, img)

    # 16 deterministic procedural towers on left & right avenue
    for gx in (-2.4, -1.35, 1.35, 2.4):
        for gz in (-4.5, -2.0, 0.5, 3.0):
            bw = float(rng.uniform(0.65, 0.92))
            bd = float(rng.uniform(0.65, 0.92))
            bh = float(rng.uniform(1.4, 3.8))
            bmin = np.array([gx - bw * 0.5, 0.0, gz - bd * 0.5], dtype=np.float32)
            bmax = np.array([gx + bw * 0.5, bh, gz + bd * 0.5], dtype=np.float32)
            hit, t, n = _intersect_aabb(ro, rd, bmin, bmax)
            closer = hit & (t < best_t)
            if not np.any(closer):
                continue
            p = ro + rd * np.where(closer, t, 0.0)[..., None]
            # Procedural window grid
            wx = np.floor((p[..., 0] + p[..., 2]) * 8.0) % 2
            wy = np.floor(p[..., 1] * 6.0) % 2
            win = ((wx == 0) & (wy == 0) & (p[..., 1] > 0.2) & (n[..., 1] < 0.5)).astype(np.float32)
            base_c = np.array([0.14, 0.17, 0.24], dtype=np.float32)
            lit_b = _shade_3point(base_c, n, -rd, shininess=24.0, spec_strength=0.20)
            win_col = np.array([1.0, 0.86, 0.58], dtype=np.float32)
            col = np.clip(lit_b + win[..., None] * 0.55 * win_col, 0.0, 1.0)
            fog = np.clip((t - 3.5) / 14.0, 0.0, 0.72)[..., None]
            col = col * (1.0 - fog) + sky_hor * fog
            img = np.where(closer[..., None], col, img)
            best_t = np.where(closer, t, best_t)
    return img


def render_frame(
    scene: Mini3DScene,
    frame_idx: int,
    total_frames: int,
    *,
    _tex_cache: np.ndarray | None = None,
) -> np.ndarray:
    """Render a single BGR uint8 frame on pure CPU."""
    u = (frame_idx / float(max(1, total_frames))) if scene.seamless_loop else (frame_idx / float(max(1, total_frames - 1)))
    # Render internally at compact aspect-matched resolution for fast crisp CPU raycasting, then upscale cleanly
    max_internal = 220 if scene.hi_bit_pixel else 360
    scale = min(1.0, max_internal / float(max(scene.width, scene.height)))
    rw = max(48, int(round(scene.width * scale)))
    rh = max(48, int(round(scene.height * scale)))

    cam_pos, target, fov_deg = _camera_pose(scene, u)
    right, up, fwd = _camera_basis(cam_pos, target)
    tan_half = math.tan(math.radians(fov_deg) * 0.5)
    aspect = rw / float(rh)

    xs = (np.linspace(-1.0, 1.0, rw, dtype=np.float32) * aspect * tan_half)[None, :, None]
    ys = (np.linspace(1.0, -1.0, rh, dtype=np.float32) * tan_half)[:, None, None]
    rd = _norm3(fwd[None, None, :] + xs * right[None, None, :] + ys * up[None, None, :])
    ro = cam_pos

    if scene.mode == "city_grid":
        rgb_f = _render_city_grid(scene, ro, rd, rw, rh)
    else:
        # Studio backdrop gradient
        yy = np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None, None]
        bg_t = np.array(scene.bg_top_rgb, dtype=np.float32) / 255.0
        bg_b = np.array(scene.bg_bottom_rgb, dtype=np.float32) / 255.0
        rgb_f = np.broadcast_to(bg_t * (1.0 - yy) + bg_b * yy, (rh, rw, 3)).copy()
        best_t = np.full((rh, rw), np.inf, dtype=np.float32)

        # Studio floor plane y = 0 with soft elliptical contact shadow
        hit_f = rd[..., 1] < -1e-4
        tf = np.where(hit_f, -ro[1] / np.where(hit_f, rd[..., 1], -1.0), np.inf)
        valid_f = hit_f & (tf > 0.01) & (tf < 18.0)
        fp = ro + rd * np.where(valid_f, tf, 0.0)[..., None]
        dist_shadow = np.hypot(fp[..., 0] * 1.1, fp[..., 2] * 1.45)
        ao = np.clip(0.46 + 0.54 * np.clip((dist_shadow - 0.25) / 0.72, 0.0, 1.0), 0.45, 1.0)
        horizon_fade = np.clip((tf - 3.5) / 8.0, 0.0, 1.0)
        fl_c = (np.array(scene.floor_rgb, dtype=np.float32) / 255.0) * ao[..., None]
        fl_c = fl_c * (1.0 - horizon_fade[..., None]) + bg_b * horizon_fade[..., None]
        rgb_f = np.where(valid_f[..., None], fl_c, rgb_f)
        best_t = np.where(valid_f, tf, best_t)

        # Primary 3D hero object: packaging box (product_box) or geometric composition (primitives)
        bw, bh, bd = scene.box_size
        bmin = np.array([-bw * 0.5, 0.0, -bd * 0.5], dtype=np.float32)
        bmax = np.array([bw * 0.5, bh, bd * 0.5], dtype=np.float32)
        hit_b, tb, nb = _intersect_aabb(ro, rd, bmin, bmax)
        closer_b = hit_b & (tb < best_t)
        if np.any(closer_b):
            pb = ro + rd * np.where(closer_b, tb, 0.0)[..., None]
            tex = _tex_cache if _tex_cache is not None else _load_front_texture(scene.front_texture)
            prim = np.array(scene.primary_rgb, dtype=np.float32) / 255.0
            acc = np.array(scene.accent_rgb, dtype=np.float32) / 255.0
            cream = np.array([0.96, 0.94, 0.90], dtype=np.float32)
            # Procedural studio label on front (+Z) or UV-mapped custom texture
            is_front = nb[..., 2] > 0.7
            u_coord = np.clip((pb[..., 0] - bmin[0]) / max(bw, 1e-5), 0.0, 0.999)
            v_coord = np.clip(1.0 - (pb[..., 1] - bmin[1]) / max(bh, 1e-5), 0.0, 0.999)
            if tex is not None:
                th, tw = tex.shape[:2]
                tx = np.clip((u_coord * tw).astype(np.int32), 0, tw - 1)
                ty = np.clip((v_coord * th).astype(np.int32), 0, th - 1)
                front_albedo = tex[ty, tx]
            else:
                # Split graphic design: crisp cream left + vibrant primary right + accent lower emblem
                curve = 0.42 + 0.08 * np.sin(v_coord * math.pi)
                emblem = ((u_coord - 0.50) ** 2 + (v_coord - 0.76) ** 2) < 0.032
                front_albedo = np.where(u_coord[..., None] < curve[..., None], cream, prim)
                front_albedo = np.where(emblem[..., None], acc, front_albedo)
            albedo = np.where(is_front[..., None], front_albedo, prim * 0.92)
            shaded = _shade_3point(albedo, nb, -rd, shininess=44.0, spec_strength=0.30)
            rgb_f = np.where(closer_b[..., None], shaded, rgb_f)
            best_t = np.where(closer_b, tb, best_t)

        if scene.mode == "primitives":
            # Orbiting metallic accent sphere
            ang = 2.0 * math.pi * u
            sp_c = np.array([0.62 * math.cos(ang), 0.34 + 0.14 * math.sin(ang * 2.0), 0.48 * math.sin(ang)], dtype=np.float32)
            hit_s, ts, ns = _intersect_sphere(ro, rd, sp_c, 0.22)
            closer_s = hit_s & (ts < best_t)
            if np.any(closer_s):
                acc = np.array(scene.accent_rgb, dtype=np.float32) / 255.0
                sh_s = _shade_3point(acc, ns, -rd, shininess=72.0, spec_strength=0.55)
                rgb_f = np.where(closer_s[..., None], sh_s, rgb_f)

    bgr = cv2.cvtColor(np.clip(rgb_f * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if scene.hi_bit_pixel:
        up = cv2.resize(bgr, (scene.width, scene.height), interpolation=cv2.INTER_NEAREST)
        return apply_hi_bit_pixel_shader(
            up,
            pixel_scale=scene.pixel_scale,
            levels=scene.palette_levels,
            dither_strength=scene.dither_strength,
        )
    if (rw, rh) != (scene.width, scene.height):
        return cv2.resize(bgr, (scene.width, scene.height), interpolation=cv2.INTER_CUBIC)
    return bgr


def render_png_sequence(scene: Mini3DScene, out_dir: Path, *, frames: int = 12) -> list[Path]:
    """Render deterministic PNG frames on pure CPU."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tex = _load_front_texture(scene.front_texture)
    written: list[Path] = []
    for i in range(frames):
        fr = render_frame(scene, i, frames, _tex_cache=tex)
        p = out_dir / f"frame_{i:04d}.png"
        ok, buf = cv2.imencode(".png", fr)
        if not ok:
            raise RuntimeError(f"failed to encode PNG {p}")
        buf.tofile(str(p))
        written.append(p)
    return written


def render_video(scene: Mini3DScene, out_mp4: Path, *, frames: int = 48, fps: int = 24) -> dict[str, Any]:
    """Render a deterministic CPU MP4 clip via ReelForge software libx264 Encoder."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    tex = _load_front_texture(scene.front_texture)
    with Encoder(out_mp4, scene.width, scene.height, fps, frames=frames) as enc:
        for i in range(frames):
            enc.write(render_frame(scene, i, frames, _tex_cache=tex).tobytes())
    return {
        "engine": "mini3d_cpu",
        "mode": scene.mode,
        "trajectory": scene.trajectory,
        "hi_bit_pixel": scene.hi_bit_pixel,
        "seamless_loop": scene.seamless_loop,
        "width": scene.width,
        "height": scene.height,
        "fps": fps,
        "frames": frames,
        "output": str(out_mp4),
        "sha256": sha256_file(out_mp4),
    }
