from __future__ import annotations

import ast
import inspect
import json
import math
import os
import shutil
import subprocess
import wave
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from reelforge import memory
from reelforge.backends.base import BackendError, JobSpec, RenderBackend, RenderResult, Strict
from reelforge.backends.colab import BLENDER, BlenderParams, job_document
from reelforge.backends.threejs_fx import HEX, rgb
from reelforge.media import Encoder, probe, sha256_file


class ProceduralSpec(Strict):
    effect: Literal['nebula', 'caustics', 'ribbons', 'network']
    dark: str = Field(default='#0A1024', pattern=HEX)
    mid: str = Field(default='#3B4CCA', pattern=HEX)
    light: str = Field(default='#8FE3FF', pattern=HEX)
    speed: float = Field(default=1.0, gt=0, le=4)
def _bgr(color: str) -> np.ndarray:
    return np.array(rgb(color)[::-1], np.float32)
def _grade(x: np.ndarray, s: ProceduralSpec) -> np.ndarray:
    return ((x := x[..., None]), (out := (_bgr(s.dark) + (_bgr(s.mid) - _bgr(s.dark)) * np.clip(x * 2, 0, 1) + (_bgr(s.light) - _bgr(s.mid)) * np.clip(x * 2 - 1, 0, 1))), out +
      255 * np.clip(x - 1, 0, 1))[-1]
def _grade_lut(s: ProceduralSpec, max_val: float=2.0, steps: int=2048) -> tuple[np.ndarray, float]:
    return ((xs := np.linspace(0.0, max_val, steps, dtype=np.float32)), (lut := _grade(xs, s).astype(np.float32)), (lut, (steps - 1) / max_val))[-1]
def _apply_lut(x: np.ndarray, lut: np.ndarray, scale: float) -> np.ndarray:
    return ((idx := np.clip((x * scale + 0.5).astype(np.int32), 0, len(lut) - 1)), lut[idx])[-1]
def _noise(rng: np.random.Generator, size: int=512) -> np.ndarray:
    out = np.zeros((size, size), np.float32)
    for cells, gain in ((4, 1.0), (8, 0.55), (16, 0.3), (32, 0.16), (64, 0.08)):
        _ = ((lattice := np.pad(rng.random((cells, cells), np.float32), 4, mode='wrap')), (k := (size // cells)))
        out += gain * cv2.resize(lattice, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)[4 * k:-4 * k, 4 * k:-4 * k]
    return cv2.normalize(out, None, 0, 1, cv2.NORM_MINMAX)
def painter(s: ProceduralSpec, width: int, height: int, seed: int) -> Callable[[float], np.ndarray]:
    _ = ((rng := np.random.default_rng(seed)), (k := (3 if s.effect == 'nebula' else 2)))
    w, h = (width // k, height // k)
    unit, (y, x) = (min(w, h), np.mgrid[0:h, 0:w].astype(np.float32))
    u, v = ((x - w / 2) / unit, (y - h / 2) / unit)
    def full(soft: np.ndarray) -> np.ndarray:
        return cv2.resize(soft, (width, height), interpolation=cv2.INTER_LINEAR)
    def done(img: np.ndarray) -> np.ndarray:
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)
    if s.effect == 'nebula':
        tex, n = (_noise(rng), 512)
        def sample(px, py):
            return cv2.remap(tex, np.mod(px * n, n).astype(np.float32), np.mod(py * n, n).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        count = 220
        sx, sy, depth, phase = (rng.random(count), rng.random(count), 0.3 + 0.7 * rng.random(count) ** 2, rng.random(count) * 6.283)
        def paint(t):
            t *= s.speed
            _ = ((warp := sample(u * 0.35 + t * 0.05, v * 0.35 - t * 0.03)), (a := sample(u * 0.42 + warp * 0.35 - t * 0.07, v * 0.42 + warp * 0.3 + t * 0.09)), (b := sample(u *
              0.8 - warp * 0.25 + 0.5, v * 0.8 + t * 0.12)), (glow := np.exp(-((u - 0.12 * np.sin(t)) ** 2 + (v * 0.6 + 0.08 * np.cos(t * 0.8)) ** 2) * 6)), (img := full(_grade(
              np.clip((a - 0.35) * 1.7, 0, 1) * (0.55 + 0.5 * b) + glow * 0.55 * a, s))), (stars := np.zeros_like(img)))
            for px, py, d, p in zip(sx, sy, depth, phase):
                _ = ((at := (int((px * width + t * d * 0.05 * width) % width * 16), int((py * height + t * d * 0.09 * height) % height * 16))), (shine := (255 * d * (0.7 + 0.3 *
                np.sin(t * 3 + p)))), cv2.circle(stars, at, int(d * width / 480 * 16), (shine,) * 3, -1, cv2.LINE_AA, 4))
            return done(img + stars)
    elif s.effect == 'caustics':
        waves, (px, py) = (((0.8, 0.6, 3.1, 0.9), (-0.35, 0.94, 4.3, -0.75), (-0.98, 0.2, 5.7, 1.1), (0.28, -0.96, 7.9, 0.6)), (u * 4.2, v * 4.2))
        _ = ((pre_waves := [(dx * dx, dx * dy, dy * dy, -k, (dx * px + dy * py) * k, speed) for dx, dy, k, speed in waves]), (vignette := (0.75 * np.exp(-(u * u + v * v * 0.35) *
          1.2)).astype(np.float32)))
        lut, lscale = _grade_lut(s, 1.4)
        def paint(t):
            t *= s.speed * 1.6
            _ = ((xx := np.zeros_like(u)), (xy := np.zeros_like(u)), (yy := np.zeros_like(u)))
            for dxx, dxy, dyy, nk, ph0, speed in pre_waves:
                g = nk * np.sin(ph0 + t * speed)
                xx += dxx * g
                xy += dxy * g
                yy += dyy * g
            return ((jacobian := ((1 + 0.16 * xx) * (1 + 0.16 * yy) - (0.16 * xy) ** 2)), (light := np.minimum(0.12 / (np.abs(jacobian) + 0.05), 2.0)), (soft := (light + 0.5 *
              cv2.GaussianBlur(light, (0, 0), unit / 40))), done(full(_apply_lut(np.clip(soft * vignette, 0, 1.4), lut, lscale))))[-1]
    elif s.effect == 'ribbons':
        _ = ((curves := [(rng.uniform(-0.55, 0.55), rng.uniform(2, 5), rng.uniform(0.6, 1.6), rng.random() * 6.283, rng.uniform(0.012, 0.05)) for _ in range(9)]), (u_row := u[0:1,
          :]), (v_col := (v[:, 0:1] * 0.75).astype(np.float32)))
        lut, lscale = _grade_lut(s, 1.35)
        def paint(t):
            t *= s.speed * 1.5
            soft = np.zeros((h, w), np.float32)
            for base, k, speed, p, width_ in curves:
                _ = ((line := (base + 0.16 * np.sin(u_row * k + t * speed + p) + 0.07 * np.sin(u_row * k * 2.3 - t * speed * 1.4)).astype(np.float32)), (gap := (v_col - line)), (
                inv_w := np.float32(1.0 / width_)))
                soft += 0.55 * np.exp(-(gap * inv_w) ** 2) + 0.2 * np.exp(-np.abs(gap) * (inv_w / np.float32(3.5)))
            return ((mod := (0.75 + 0.25 * np.sin(u_row * 6.0 - t * 2.0)).astype(np.float32)), done(full(_apply_lut(np.minimum(soft * mod, 1.35), lut, lscale))))[-1]
    else:
        count = 90
        (radius, angle, tilt, pace), (mid_bgr, light_bgr) = ((0.12 + 0.42 * rng.random(count) ** 0.7, rng.random(count) * 6.283, rng.uniform(-0.5, 0.5, count), rng.uniform(0.35,
          0.9, count)), (_bgr(s.mid), _bgr(s.light)))
        def paint(t):
            t *= s.speed
            _ = ((a := (angle + t * pace)), (z := np.sin(a)), (pts := np.stack([(0.5 + radius * np.cos(a) * 0.95) * width, height / 2 + (radius * z * 0.55 + tilt * radius * 1.6 +
              0.1 * tilt * np.sin(t)) * width], 1)), (img := np.zeros((height, width, 3), np.float32)), (gaps := np.linalg.norm(pts[:, None] - pts[None], axis=2)), (reach := (
              width * 0.13)))
            for i, j in zip(*np.nonzero(np.triu(gaps < reach, 1))):
                _ = ((ends := (tuple((int(c * 16) for c in pts[k])) for k in (i, j))), cv2.line(img, *ends, (mid_bgr * float(1 - gaps[i, j] / reach) * 1.3).tolist(), max(1,
                width // 540), cv2.LINE_AA, 4))
            return ([cv2.circle(img, tuple(int(c * 16) for c in p), int((2.2 + 1.8 * d) * width / 360 * 16), (light_bgr * float(0.7 + 0.3 * d)).tolist(), -1, cv2.LINE_AA, 4) for
              p, d in zip(pts, z)], (small := cv2.resize(img, (width // 8, height // 8), interpolation=cv2.INTER_AREA)), (halo := cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (
              width, height), interpolation=cv2.INTER_LINEAR)), (back := full(_grade(0.22 * np.exp(-((u + 0.15 * np.sin(t)) ** 2 + (v - 0.15 * np.cos(t)) ** 2) * 5), s))), done(
              back + img + 1.6 * halo))[-1]
    return paint
class ProceduralBackend(RenderBackend):
    name = 'procedural'
    kinds = frozenset({'fx'})
    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)
    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        try:
            ProceduralSpec(**job.params)
        except (ValueError, TypeError) as e:
            out.append(str(e))
        return out
    def workflow(self, job: JobSpec) -> str:
        return inspect.getsource(painter)
    def plan(self, job: JobSpec) -> RenderResult:
        return (self.check(job), RenderResult(job_id=job.id, backend=self.name, status='planned', metadata={'spec': ProceduralSpec(**job.params).model_dump()}))[-1]
    def submit(self, job: JobSpec) -> RenderResult:
        meta, out = (self.plan(job).metadata, self.out_dir / f'{job.id}.mp4')
        _ = (self.out_dir.mkdir(parents=True, exist_ok=True), (paint := painter(ProceduralSpec(**job.params), job.width, job.height, job.seed)), (fps := job.fps), (workers := (
          2 if memory.low() else min(8, os.cpu_count() or 1))), (workers := min(workers, max(1, job.num_frames))))
        with Encoder(out, job.width, job.height, fps) as enc:
            if workers <= 1 or job.num_frames <= 1:
                _ = [enc.write(paint(i / fps).tobytes()) for i in range(job.num_frames)]
            else:
                window = workers * 2
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    _ = ((pending := deque((pool.submit(lambda idx: paint(idx / fps).tobytes(), i) for i in range(min(window, job.num_frames))))), (nxt := len(pending)))
                    while pending:
                        enc.write(pending.popleft().result())
                        if nxt < job.num_frames:
                            pending.append(pool.submit(lambda idx: paint(idx / fps).tobytes(), nxt))
                            nxt += 1
        if (got := probe(out)['frames']) != job.num_frames:
            raise BackendError(f'{job.id}: encoded {got} frames, expected {job.num_frames}')
        return RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata=meta)
SceneMode, CameraTrajectory, _BAYER_4X4 = (Literal['product_box', 'primitives', 'city_grid'], Literal['orbit', 'dolly', 'push_in', 'hero_reveal', 'flyover'], np.array([[0, 8, 2,
  10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=np.float32) / 16.0 - 0.5)
@dataclass(frozen=True)
class Mini3DScene:
    mode: SceneMode = 'product_box'
    width: int = 540
    height: int = 960
    trajectory: CameraTrajectory = 'hero_reveal'
    box_size: tuple[float, float, float] = (0.72, 1.05, 0.34)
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
    return ((n := np.linalg.norm(v, axis=-1, keepdims=True)), v / np.maximum(n, 1e-08))[-1]
def _camera_basis(pos: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return ((fwd := _norm3(target - pos)), (world_up := np.array([0.0, 1.0, 0.0], dtype=np.float32)), (right := _norm3(np.cross(fwd, world_up))), (up := _norm3(np.cross(right,
      fwd))), (right, up, fwd))[-1]
def _camera_pose(scene: Mini3DScene, u: float) -> tuple[np.ndarray, np.ndarray, float]:
    eased = u * u * (3.0 - 2.0 * u)
    if scene.mode == 'city_grid' or scene.trajectory == 'flyover':
        return ((z := (7.5 - 4.2 * u)), (x := (1.4 * math.sin(2.0 * math.pi * u) if scene.seamless_loop else -1.1 + 2.2 * eased)), (y := (3.2 - 0.8 * math.sin(math.pi * u))), (
          np.array([x, y, z], dtype=np.float32), np.array([0.0, 0.6, z - 4.5], dtype=np.float32), 46.0))[-1]
    if scene.trajectory == 'orbit':
        return ((angle := (2.0 * math.pi * u if scene.seamless_loop else -0.55 + 1.15 * eased)), (rad := 3.1), (np.array([rad * math.sin(angle), 0.72 + 0.12 * math.sin(2.0 *
          math.pi * u), rad * math.cos(angle)], dtype=np.float32), np.array([0.0, 0.52, 0.0], dtype=np.float32), 36.0))[-1]
    if scene.trajectory == 'dolly':
        return ((x := (-0.85 + 1.7 * eased)), (np.array([x, 0.78, 3.05], dtype=np.float32), np.array([0.0, 0.52, 0.0], dtype=np.float32), 36.0))[-1]
    if scene.trajectory == 'push_in':
        return ((z := (3.55 - 0.85 * eased)), (np.array([0.38 * (1.0 - eased), 0.68, z], dtype=np.float32), np.array([0.0, 0.52, 0.0], dtype=np.float32), 35.0))[-1]
    return ((angle := (0.38 * math.sin(2.0 * math.pi * u) if scene.seamless_loop else -0.42 + 0.78 * eased)), (rad := (3.35 - 0.45 * (0.5 - 0.5 * math.cos(2.0 * math.pi * u) if
      scene.seamless_loop else eased))), (np.array([rad * math.sin(angle), 0.65 + 0.18 * eased, rad * math.cos(angle)], dtype=np.float32), np.array([0.0, 0.52, 0.0],
      dtype=np.float32), 35.0))[-1]
def _intersect_aabb(ro: np.ndarray, rd: np.ndarray, bmin: np.ndarray, bmax: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _ = ((inv := np.where(np.abs(rd) > 1e-08, 1.0 / np.where(np.abs(rd) > 1e-08, rd, 1e-08), np.sign(rd) * 100000000.0)), (t0 := ((bmin - ro) * inv)), (t1 := ((bmax - ro) * inv)),
      (tmin := np.minimum(t0, t1)), (tmax := np.maximum(t0, t1)), (t_enter := np.max(tmin, axis=-1)), (t_exit := np.min(tmax, axis=-1)), (hit := ((t_exit >= np.maximum(t_enter,
      0.001)) & (t_enter > 0.001))), (n := np.zeros_like(rd)))
    for ax in range(3):
        _ = ((is_ax := (np.abs(tmin[..., ax] - t_enter) < 0.0001)), n.__setitem__((..., ax), np.where(is_ax, -np.sign(rd[..., ax]), 0.0)))
    return ((n := _norm3(n)), (hit, np.where(hit, t_enter, np.inf), n))[-1]
def _intersect_sphere(ro: np.ndarray, rd: np.ndarray, center: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _ = ((oc := (ro - center)), (b := np.sum(oc * rd, axis=-1)), (c := (np.sum(oc * oc, axis=-1) - radius * radius)), (disc := (b * b - c)), (hit := (disc > 0.0)), (t := np.where(
      hit, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)))
    hit &= t > 0.001
    return ((p := (ro + rd * np.where(hit, t, 0.0)[..., None])), (n := _norm3(p - center)), (hit, np.where(hit, t, np.inf), n))[-1]
def _shade_3point(albedo: np.ndarray, normal: np.ndarray, view_dir: np.ndarray, *, shininess: float=36.0, spec_strength: float=0.28) -> np.ndarray:
    _ = ((key_dir := _norm3(np.array([0.55, 0.72, 0.65], dtype=np.float32))), (fill_dir := _norm3(np.array([-0.7, 0.35, 0.45], dtype=np.float32))), (rim_dir := _norm3(np.array([-
      0.2, 0.65, -0.78], dtype=np.float32))), (nd_key := np.clip(np.sum(normal * key_dir, axis=-1, keepdims=True), 0.0, 1.0)), (nd_fill := np.clip(np.sum(normal * fill_dir, axis=-
      1, keepdims=True), 0.0, 1.0)), (nd_rim := np.clip(np.sum(normal * rim_dir, axis=-1, keepdims=True), 0.0, 1.0)), (fresnel := np.power(1.0 - np.clip(np.sum(normal * view_dir,
      axis=-1, keepdims=True), 0.0, 1.0), 3.0)), (half_v := _norm3(key_dir + view_dir)), (spec := (np.power(np.clip(np.sum(normal * half_v, axis=-1, keepdims=True), 0.0, 1.0),
      shininess) * spec_strength)), (key_col := np.array([1.05, 0.99, 0.92], dtype=np.float32)), (fill_col := np.array([0.85, 0.92, 1.04], dtype=np.float32)), (
      rim_col := np.array([1.02, 0.96, 0.88], dtype=np.float32)), (lit := (albedo * (0.24 + 0.78 * nd_key * key_col + 0.26 * nd_fill * fill_col))))
    lit += 0.28 * nd_rim * fresnel * rim_col + spec * key_col
    return np.clip(lit, 0.0, 1.0)
def apply_hi_bit_pixel_shader(frame_bgr: np.ndarray, *, pixel_scale: int=6, levels: int=6, dither_strength: float=0.14) -> np.ndarray:
    (h, w), scale = (frame_bgr.shape[:2], max(2, int(pixel_scale)))
    lw, lh = (max(16, w // scale), max(16, h // scale))
    return ((small := (cv2.resize(frame_bgr, (lw, lh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)), (ty := ((lh + 3) // 4)), (tx := ((lw + 3) // 4)), (
      bayer := np.tile(_BAYER_4X4, (ty, tx))[:lh, :lw, None]), (lv := max(2, int(levels))), (dithered := np.clip(small + bayer * float(dither_strength), 0.0, 1.0)), (quant := (
      np.round(dithered * (lv - 1)) / float(lv - 1))), (out_small := np.clip(quant * 255.0, 0, 255).astype(np.uint8)), cv2.resize(out_small, (w, h),
      interpolation=cv2.INTER_NEAREST))[-1]
def _load_front_texture(tex_path: Path | str | None) -> np.ndarray | None:
    if not tex_path:
        return None
    p = Path(tex_path)
    if not p.is_file():
        return None
    return ((buf := np.fromfile(str(p), dtype=np.uint8)), (bgr := cv2.imdecode(buf, cv2.IMREAD_COLOR)), None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(
      np.float32) / 255.0)[-1]
def _render_city_grid(scene: Mini3DScene, ro: np.ndarray, rd: np.ndarray, rw: int, rh: int) -> np.ndarray:
    _ = ((rng := np.random.default_rng(scene.seed)), (yy := np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None, None]), (sky_top := (np.array([22, 34, 62], dtype=np.float32)
      / 255.0)), (sky_hor := (np.array([214, 134, 88], dtype=np.float32) / 255.0)), (img := (sky_top * (1.0 - yy) + sky_hor * yy)), (img := np.broadcast_to(img, (rh, rw, 3)).copy(
      )), (best_t := np.full((rh, rw), np.inf, dtype=np.float32)), (hit_g := (rd[..., 1] < -0.0001)), (tg := np.where(hit_g, -ro[1] / np.where(hit_g, rd[..., 1], -1.0), np.inf)),
      (valid_g := (hit_g & (tg > 0.01) & (tg < 30.0))), (best_t := np.where(valid_g, tg, best_t)), (gp := (ro + rd * np.where(valid_g, tg, 0.0)[..., None])), (road := ((np.abs(gp[
      ..., 0]) < 0.75) | (np.abs(np.mod(gp[..., 2] + 1.5, 3.0) - 1.5) < 0.25)).astype(np.float32)), (g_col := ((0.12 + 0.06 * road)[..., None] * np.array([0.85, 0.9, 1.0],
      dtype=np.float32))), (img := np.where(valid_g[..., None], g_col, img)))
    for gx in (-2.4, -1.35, 1.35, 2.4):
        for gz in (-4.5, -2.0, 0.5, 3.0):
            _ = ((bw := float(rng.uniform(0.65, 0.92))), (bd := float(rng.uniform(0.65, 0.92))), (bh := float(rng.uniform(1.4, 3.8))), (bmin := np.array([gx - bw * 0.5, 0.0, gz -
              bd * 0.5], dtype=np.float32)), (bmax := np.array([gx + bw * 0.5, bh, gz + bd * 0.5], dtype=np.float32)))
            hit, t, n = _intersect_aabb(ro, rd, bmin, bmax)
            closer = hit & (t < best_t)
            if not np.any(closer):
                continue
            _ = ((p := (ro + rd * np.where(closer, t, 0.0)[..., None])), (wx := (np.floor((p[..., 0] + p[..., 2]) * 8.0) % 2)), (wy := (np.floor(p[..., 1] * 6.0) % 2)), (win := ((
              wx == 0) & (wy == 0) & (p[..., 1] > 0.2) & (n[..., 1] < 0.5)).astype(np.float32)), (base_c := np.array([0.14, 0.17, 0.24], dtype=np.float32)), (
              lit_b := _shade_3point(base_c, n, -rd, shininess=24.0, spec_strength=0.2)), (win_col := np.array([1.0, 0.86, 0.58], dtype=np.float32)), (col := np.clip(lit_b + win[
              ..., None] * 0.55 * win_col, 0.0, 1.0)), (fog := np.clip((t - 3.5) / 14.0, 0.0, 0.72)[..., None]), (col := (col * (1.0 - fog) + sky_hor * fog)), (img := np.where(
              closer[..., None], col, img)), (best_t := np.where(closer, t, best_t)))
    return img
def render_frame(scene: Mini3DScene, frame_idx: int, total_frames: int, *, _tex_cache: np.ndarray | None=None) -> np.ndarray:
    _ = ((u := (frame_idx / float(max(1, total_frames)) if scene.seamless_loop else frame_idx / float(max(1, total_frames - 1)))), (max_internal := (220 if scene.hi_bit_pixel else
      360)), (scale := min(1.0, max_internal / float(max(scene.width, scene.height)))), (rw := max(48, int(round(scene.width * scale)))), (rh := max(48, int(round(scene.height *
      scale)))))
    cam_pos, target, fov_deg = _camera_pose(scene, u)
    (right, up, fwd), tan_half, aspect = (_camera_basis(cam_pos, target), math.tan(math.radians(fov_deg) * 0.5), rw / float(rh))
    _ = ((xs := (np.linspace(-1.0, 1.0, rw, dtype=np.float32) * aspect * tan_half)[None, :, None]), (ys := (np.linspace(1.0, -1.0, rh, dtype=np.float32) * tan_half)[:, None, None]
      ), (rd := _norm3(fwd[None, None, :] + xs * right[None, None, :] + ys * up[None, None, :])), (ro := cam_pos))
    if scene.mode == 'city_grid':
        rgb_f = _render_city_grid(scene, ro, rd, rw, rh)
    else:
        _ = ((yy := np.linspace(0.0, 1.0, rh, dtype=np.float32)[:, None, None]), (bg_t := (np.array(scene.bg_top_rgb, dtype=np.float32) / 255.0)), (bg_b := (np.array(
          scene.bg_bottom_rgb, dtype=np.float32) / 255.0)), (rgb_f := np.broadcast_to(bg_t * (1.0 - yy) + bg_b * yy, (rh, rw, 3)).copy()), (best_t := np.full((rh, rw), np.inf,
          dtype=np.float32)), (hit_f := (rd[..., 1] < -0.0001)), (tf := np.where(hit_f, -ro[1] / np.where(hit_f, rd[..., 1], -1.0), np.inf)), (valid_f := (hit_f & (tf > 0.01) & (
          tf < 18.0))), (fp := (ro + rd * np.where(valid_f, tf, 0.0)[..., None])), (dist_shadow := np.hypot(fp[..., 0] * 1.1, fp[..., 2] * 1.45)), (ao := np.clip(0.46 + 0.54 *
          np.clip((dist_shadow - 0.25) / 0.72, 0.0, 1.0), 0.45, 1.0)), (horizon_fade := np.clip((tf - 3.5) / 8.0, 0.0, 1.0)), (fl_c := (np.array(scene.floor_rgb, dtype=np.float32)
          / 255.0 * ao[..., None])), (fl_c := (fl_c * (1.0 - horizon_fade[..., None]) + bg_b * horizon_fade[..., None])), (rgb_f := np.where(valid_f[..., None], fl_c, rgb_f)), (
          best_t := np.where(valid_f, tf, best_t)))
        bw, bh, bd = scene.box_size
        _ = ((bmin := np.array([-bw * 0.5, 0.0, -bd * 0.5], dtype=np.float32)), (bmax := np.array([bw * 0.5, bh, bd * 0.5], dtype=np.float32)))
        hit_b, tb, nb = _intersect_aabb(ro, rd, bmin, bmax)
        closer_b = hit_b & (tb < best_t)
        if np.any(closer_b):
            _ = ((pb := (ro + rd * np.where(closer_b, tb, 0.0)[..., None])), (tex := (_tex_cache if _tex_cache is not None else _load_front_texture(scene.front_texture))), (
              prim := (np.array(scene.primary_rgb, dtype=np.float32) / 255.0)), (acc := (np.array(scene.accent_rgb, dtype=np.float32) / 255.0)), (cream := np.array([0.96, 0.94,
              0.9], dtype=np.float32)), (is_front := (nb[..., 2] > 0.7)), (u_coord := np.clip((pb[..., 0] - bmin[0]) / max(bw, 1e-05), 0.0, 0.999)), (v_coord := np.clip(1.0 - (pb[
              ..., 1] - bmin[1]) / max(bh, 1e-05), 0.0, 0.999)))
            if tex is not None:
                th, tw = tex.shape[:2]
                _ = ((tx := np.clip((u_coord * tw).astype(np.int32), 0, tw - 1)), (ty := np.clip((v_coord * th).astype(np.int32), 0, th - 1)), (front_albedo := tex[ty, tx]))
            else:
                _ = ((curve := (0.42 + 0.08 * np.sin(v_coord * math.pi))), (emblem := ((u_coord - 0.5) ** 2 + (v_coord - 0.76) ** 2 < 0.032)), (front_albedo := np.where(u_coord[
                ..., None] < curve[..., None], cream, prim)), (front_albedo := np.where(emblem[..., None], acc, front_albedo)))
            _ = ((albedo := np.where(is_front[..., None], front_albedo, prim * 0.92)), (shaded := _shade_3point(albedo, nb, -rd, shininess=44.0, spec_strength=0.3)), (
              rgb_f := np.where(closer_b[..., None], shaded, rgb_f)), (best_t := np.where(closer_b, tb, best_t)))
        if scene.mode == 'primitives':
            _ = ((ang := (2.0 * math.pi * u)), (sp_c := np.array([0.62 * math.cos(ang), 0.34 + 0.14 * math.sin(ang * 2.0), 0.48 * math.sin(ang)], dtype=np.float32)))
            hit_s, ts, ns = _intersect_sphere(ro, rd, sp_c, 0.22)
            closer_s = hit_s & (ts < best_t)
            if np.any(closer_s):
                _ = ((acc := (np.array(scene.accent_rgb, dtype=np.float32) / 255.0)), (sh_s := _shade_3point(acc, ns, -rd, shininess=72.0, spec_strength=0.55)), (
                rgb_f := np.where(closer_s[..., None], sh_s, rgb_f)))
    bgr = cv2.cvtColor(np.clip(rgb_f * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    if scene.hi_bit_pixel:
        return ((up := cv2.resize(bgr, (scene.width, scene.height), interpolation=cv2.INTER_NEAREST)), apply_hi_bit_pixel_shader(up, pixel_scale=scene.pixel_scale,
          levels=scene.palette_levels, dither_strength=scene.dither_strength))[-1]
    return cv2.resize(bgr, (scene.width, scene.height), interpolation=cv2.INTER_CUBIC) if (rw, rh) != (scene.width, scene.height) else bgr
def render_png_sequence(scene: Mini3DScene, out_dir: Path, *, frames: int=12) -> list[Path]:
    _ = ((out_dir := Path(out_dir)), out_dir.mkdir(parents=True, exist_ok=True), (tex := _load_front_texture(scene.front_texture)), (written := []))
    for i in range(frames):
        _ = ((fr := render_frame(scene, i, frames, _tex_cache=tex)), (p := (out_dir / f'frame_{i:04d}.png')))
        ok, buf = cv2.imencode('.png', fr)
        if not ok:
            raise RuntimeError(f'failed to encode PNG {p}')
        _ = (buf.tofile(str(p)), written.append(p))
    return written
def render_video(scene: Mini3DScene, out_mp4: Path, *, frames: int=48, fps: int=24) -> dict[str, Any]:
    _ = ((out_mp4 := Path(out_mp4)), out_mp4.parent.mkdir(parents=True, exist_ok=True), (tex := _load_front_texture(scene.front_texture)))
    with Encoder(out_mp4, scene.width, scene.height, fps, frames=frames) as enc:
        _ = [enc.write(render_frame(scene, i, frames, _tex_cache=tex).tobytes()) for i in range(frames)]
    return {'engine': 'mini3d_cpu', 'mode': scene.mode, 'trajectory': scene.trajectory, 'hi_bit_pixel': scene.hi_bit_pixel, 'seamless_loop': scene.seamless_loop, 'width':
      scene.width, 'height': scene.height, 'fps': fps, 'frames': frames, 'output': str(out_mp4), 'sha256': sha256_file(out_mp4)}
GestureKind, Direction8 = (Literal['idle', 'wave', 'present', 'nod', 'celebrate'], Literal['S', 'SW', 'W', 'NW', 'N', 'NE', 'E', 'SE'])
DIRECTIONS_8: tuple[Direction8, ...] = ('S', 'SW', 'W', 'NW', 'N', 'NE', 'E', 'SE')
ARKIT_52_BLENDSHAPES: tuple[str, ...] = ('browDownLeft', 'browDownRight', 'browInnerUp', 'browOuterUpLeft', 'browOuterUpRight', 'cheekPuff', 'cheekSquintLeft', 'cheekSquintRight',
  'eyeBlinkLeft', 'eyeBlinkRight', 'eyeLookDownLeft', 'eyeLookDownRight', 'eyeLookInLeft', 'eyeLookInRight', 'eyeLookOutLeft', 'eyeLookOutRight', 'eyeLookUpLeft',
  'eyeLookUpRight', 'eyeSquintLeft', 'eyeSquintRight', 'eyeWideLeft', 'eyeWideRight', 'jawForward', 'jawLeft', 'jawOpen', 'jawRight', 'mouthClose', 'mouthDimpleLeft',
  'mouthDimpleRight', 'mouthFrownLeft', 'mouthFrownRight', 'mouthFunnel', 'mouthLeft', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'mouthPressLeft', 'mouthPressRight',
  'mouthPucker', 'mouthRight', 'mouthRollLower', 'mouthRollUpper', 'mouthShrugLower', 'mouthShrugUpper', 'mouthSmileLeft', 'mouthSmileRight', 'mouthStretchLeft',
  'mouthStretchRight', 'mouthUpperUpLeft', 'mouthUpperUpRight', 'noseSneerLeft', 'noseSneerRight', 'tongueOut')
EXPRESSION_PRESETS: dict[str, dict[str, float]] = {'neutral': {}, 'happy': {'mouthSmileLeft': 0.78, 'mouthSmileRight': 0.78, 'cheekSquintLeft': 0.42, 'cheekSquintRight': 0.42,
  'eyeSquintLeft': 0.22, 'eyeSquintRight': 0.22}, 'surprised': {'browInnerUp': 0.85, 'browOuterUpLeft': 0.75, 'browOuterUpRight': 0.75, 'eyeWideLeft': 0.8, 'eyeWideRight': 0.8,
  'jawOpen': 0.55}, 'wink_left': {'eyeBlinkLeft': 1.0, 'mouthSmileLeft': 0.65, 'mouthSmileRight': 0.55, 'cheekSquintLeft': 0.5}, 'focused': {'browDownLeft': 0.45, 'browDownRight':
  0.45, 'eyeSquintLeft': 0.3, 'eyeSquintRight': 0.3, 'mouthPressLeft': 0.25, 'mouthPressRight': 0.25}, 'talking': {'jawOpen': 0.48, 'mouthSmileLeft': 0.28, 'mouthSmileRight':
  0.28, 'browInnerUp': 0.18}, 'thoughtful': {'browInnerUp': 0.35, 'eyeLookUpLeft': 0.45, 'eyeLookUpRight': 0.45, 'mouthPucker': 0.25}, 'proud': {'mouthSmileLeft': 0.6,
  'mouthSmileRight': 0.6, 'browOuterUpLeft': 0.3, 'browOuterUpRight': 0.3}}
def expression_weights(preset: str='neutral', overrides: dict[str, float] | None=None) -> dict[str, float]:
    if preset not in EXPRESSION_PRESETS:
        raise ValueError(f"unknown expression preset {preset!r}; choose {', '.join(EXPRESSION_PRESETS)}")
    _ = ((weights := {k: 0.0 for k in ARKIT_52_BLENDSHAPES}), weights.update(EXPRESSION_PRESETS[preset]))
    if overrides:
        for k, v in overrides.items():
            if k not in weights:
                raise ValueError(f'unknown ARKit blendshape {k!r}')
            weights[k] = float(np.clip(v, 0.0, 1.0))
    return weights
def blend_expressions(a: dict[str, float], b: dict[str, float], alpha: float) -> dict[str, float]:
    return ((t := float(np.clip(alpha, 0.0, 1.0))), {k: round(float(a.get(k, 0.0) * (1.0 - t) + b.get(k, 0.0) * t), 4) for k in ARKIT_52_BLENDSHAPES})[-1]
def audio_rms_envelope(wav_path: Path | str, *, fps: int=24, frames: int | None=None) -> np.ndarray:
    p = Path(wav_path)
    with wave.open(str(p), 'rb') as wf:
        _ = ((sr := wf.getframerate()), (ch := wf.getnchannels()), (sw := wf.getsampwidth()), (raw := wf.readframes(wf.getnframes())))
    if sw != 2:
        raise ValueError(f'expected 16-bit PCM WAV, got {sw * 8}-bit: {p}')
    pcm = np.frombuffer(raw, dtype='<i2').astype(np.float32) / 32768.0
    _ = ((pcm := (pcm.reshape(-1, ch).mean(axis=1) if ch > 1 else pcm)), (n_frames := (frames if frames is not None else max(1, int(math.ceil(len(pcm) / float(sr) * fps))))), (
      hop := max(1, int(round(sr / float(fps))))), (env := np.zeros(n_frames, dtype=np.float32)))
    for i in range(n_frames):
        _ = ((s0 := (i * hop)), (seg := pcm[s0:min(len(pcm), s0 + hop)]))
        if len(seg):
            env[i] = float(np.sqrt(np.mean(seg * seg)))
    peak = float(np.max(env))
    return ((env := (np.clip(env / (peak * 0.85), 0.0, 1.0) if peak > 1e-06 else env)), env)[-1]
@dataclass
class PuppetLayer:
    name: str
    rgba: np.ndarray
    z_order: int = 0
    pivot: tuple[float, float] = (0.5, 0.5)
@dataclass
class Puppet2DRig:
    width: int = 540
    height: int = 960
    bg_top_bgr: tuple[int, int, int] = (242, 232, 224)
    bg_bottom_bgr: tuple[int, int, int] = (212, 194, 182)
    layers: list[PuppetLayer] = field(default_factory=list)
    blink_period_s: float = 3.4
    breath_hz: float = 0.28
def _alpha_blit(canvas_bgr: np.ndarray, layer_rgba: np.ndarray, dx: float=0.0, dy: float=0.0, angle_deg: float=0.0, sx: float=1.0, sy: float=1.0, pivot: tuple[float, float]=(0.5,
  0.5)) -> None:
    (h, w), (lh, lw) = (canvas_bgr.shape[:2], layer_rgba.shape[:2])
    px, py = (pivot[0] * lw, pivot[1] * lh)
    mat = cv2.getRotationMatrix2D((px, py), angle_deg, 1.0)
    mat[0, 0] *= sx
    mat[0, 1] *= sx
    mat[1, 0] *= sy
    mat[1, 1] *= sy
    _ = (mat.__setitem__((0, 2), px * (1.0 - mat[0, 0]) - py * mat[0, 1] + dx + (w - lw) * 0.5), mat.__setitem__((1, 2), -px * mat[1, 0] + py * (1.0 - mat[1, 1]) + dy + (h - lh) *
      0.5), (warped := cv2.warpAffine(layer_rgba, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))), (alpha := (warped[..., 3:4]
      .astype(np.float32) / 255.0)), (fg_bgr := warped[..., [2, 1, 0]].astype(np.float32)))
    canvas_bgr[:] = np.clip(fg_bgr * alpha + canvas_bgr.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)
def make_demo_character_rig(width: int=540, height: int=960) -> Puppet2DRig:
    cx, cy = (width // 2, int(height * 0.5))
    def _blank() -> np.ndarray:
        return np.zeros((height, width, 4), dtype=np.uint8)
    return ((hair_back := _blank()), cv2.ellipse(hair_back, (cx, cy - int(height * 0.06)), (int(width * 0.25), int(height * 0.2)), 0, 0, 360, (48, 42, 68, 255), -1, cv2.LINE_AA),
      (body := _blank()), (pts := np.array([[cx - int(width * 0.22), height], [cx - int(width * 0.17), cy + int(height * 0.08)], [cx + int(width * 0.17), cy + int(height * 0.08)],
      [cx + int(width * 0.22), height]], dtype=np.int32)), cv2.fillConvexPoly(body, pts, (226, 212, 192, 255), cv2.LINE_AA), cv2.circle(body, (cx, cy + int(height * 0.08)), int(
      width * 0.07), (246, 224, 206, 255), -1, cv2.LINE_AA), (arm := _blank()), cv2.line(arm, (cx + int(width * 0.14), cy + int(height * 0.13)), (cx + int(width * 0.27), cy + int(
      height * 0.02)), (226, 212, 192, 255), int(width * 0.06), cv2.LINE_AA), cv2.circle(arm, (cx + int(width * 0.28), cy + int(height * 0.01)), int(width * 0.036), (246, 224,
      206, 255), -1, cv2.LINE_AA), (head := _blank()), cv2.ellipse(head, (cx, cy - int(height * 0.07)), (int(width * 0.17), int(height * 0.115)), 0, 0, 360, (248, 226, 208, 255),
      -1, cv2.LINE_AA), cv2.circle(head, (cx - int(width * 0.09), cy - int(height * 0.045)), int(width * 0.024), (244, 178, 172, 145), -1, cv2.LINE_AA), cv2.circle(head, (cx +
      int(width * 0.09), cy - int(height * 0.045)), int(width * 0.024), (244, 178, 172, 145), -1, cv2.LINE_AA), (hair_front := _blank()), cv2.ellipse(hair_front, (cx, cy - int(
      height * 0.13)), (int(width * 0.19), int(height * 0.075)), 0, 175, 365, (56, 48, 78, 255), -1, cv2.LINE_AA), Puppet2DRig(width=width, height=height, layers=[PuppetLayer(
      'hair_back', hair_back, z_order=0, pivot=(0.5, 0.36)), PuppetLayer('body', body, z_order=1, pivot=(0.5, 0.85)), PuppetLayer('arm', arm, z_order=2, pivot=(0.64, 0.63)),
      PuppetLayer('head', head, z_order=3, pivot=(0.5, 0.56)), PuppetLayer('hair_front', hair_front, z_order=5, pivot=(0.5, 0.35))]))[-1]
def render_puppet_frame(rig: Puppet2DRig, frame_idx: int, *, fps: int=24, expression: dict[str, float] | None=None, gesture: GestureKind='wave', mouth_open:
  float=0.0) -> np.ndarray:
    _ = ((t := (frame_idx / float(max(1, fps)))), (expr := (expression if expression is not None else expression_weights('happy'))), (yy := np.linspace(0.0, 1.0, rig.height,
      dtype=np.float32)[:, None, None]), (bt := np.array(rig.bg_top_bgr, dtype=np.float32)), (bb := np.array(rig.bg_bottom_bgr, dtype=np.float32)), (canvas := np.clip(
      np.broadcast_to(bt * (1.0 - yy) + bb * yy, (rig.height, rig.width, 3)), 0, 255).astype(np.uint8).copy()), (breath := math.sin(2.0 * math.pi * rig.breath_hz * t)), (
      head_tilt := (3.2 * math.sin(2.0 * math.pi * 0.35 * t) + (4.0 * math.sin(2.0 * math.pi * 1.4 * t) if gesture == 'nod' else 0.0))), (hair_sway := (4.6 * math.sin(2.0 *
      math.pi * 0.35 * t - 0.55))), (arm_angle := (18.0 * math.sin(2.0 * math.pi * 1.8 * t) if gesture == 'wave' else 10.0 * math.sin(2.0 * math.pi * 0.9 * t) if gesture ==
      'present' else 22.0 * abs(math.sin(2.0 * math.pi * 2.0 * t)) if gesture == 'celebrate' else 2.5 * breath)), (phase := (t % max(0.8, rig.blink_period_s))), (auto_blink := (
      math.sin(math.pi * (phase / 0.16)) if phase < 0.16 else 0.0)), (blink_l := max(auto_blink, float(expr.get('eyeBlinkLeft', 0.0)))), (blink_r := max(auto_blink, float(
      expr.get('eyeBlinkRight', 0.0)))), (jaw := float(np.clip(max(mouth_open, expr.get('jawOpen', 0.0)), 0.0, 1.0))), (smile := (0.5 * (float(expr.get('mouthSmileLeft', 0.0)) +
      float(expr.get('mouthSmileRight', 0.0))))))
    for layer in sorted(rig.layers, key=lambda x: x.z_order):
        if layer.name == 'hair_back':
            _alpha_blit(canvas, layer.rgba, dx=hair_sway * 0.8, dy=breath * 2.5, angle_deg=hair_sway * 0.6, pivot=layer.pivot)
        elif layer.name == 'body':
            _alpha_blit(canvas, layer.rgba, dy=breath * 3.0, sy=1.0 + 0.012 * breath, pivot=layer.pivot)
        elif layer.name == 'arm':
            _alpha_blit(canvas, layer.rgba, dy=breath * 3.0, angle_deg=arm_angle, pivot=layer.pivot)
        elif layer.name == 'head':
            _ = (_alpha_blit(canvas, layer.rgba, dy=breath * 4.0, angle_deg=head_tilt, pivot=layer.pivot), (cx := int(rig.width * 0.5 - head_tilt * 0.9)), (cy := int(rig.height *
              0.43 + breath * 4.0)), (ex_off := int(rig.width * 0.068)), (eye_r := max(4, int(rig.width * 0.022))))
            for side, blk in ((-1, blink_l), (1, blink_r)):
                _ = ((ex := (cx + side * ex_off)), (eh := max(1, int(round(eye_r * (1.0 - 0.92 * blk))))))
                if eh <= 2:
                    cv2.line(canvas, (ex - eye_r, cy), (ex + eye_r, cy), (38, 34, 48), 3, cv2.LINE_AA)
                else:
                    _ = (
                        cv2.ellipse(canvas, (ex, cy), (eye_r, eh), 0, 0, 360, (38, 34, 48), -1, cv2.LINE_AA),
                        cv2.circle(canvas, (ex - eye_r // 3, cy - eh // 3), max(2, eye_r // 3), (255, 255, 255), -1, cv2.LINE_AA),
                    )
            _ = ((my := (cy + int(rig.height * 0.042))), (mw := max(8, int(rig.width * (0.032 + 0.014 * smile)))), (mh := max(2, int(rig.width * 0.028 * jaw))))
            if jaw > 0.14:
                _ = (cv2.ellipse(canvas, (cx, my), (mw, mh), 0, 0, 360, (112, 74, 152), -1, cv2.LINE_AA), cv2.ellipse(canvas, (cx, my), (mw, mh), 0, 0, 360, (56, 42, 62), 2,
                cv2.LINE_AA))
            else:
                cv2.ellipse(canvas, (cx, my - int(4 * smile)), (mw, max(3, int(7 * smile + 2))), 0, 15, 165, (64, 46, 62), 3, cv2.LINE_AA)
        elif layer.name == 'hair_front':
            _alpha_blit(canvas, layer.rgba, dx=hair_sway * 0.5, dy=breath * 4.0, angle_deg=head_tilt + hair_sway * 0.4, pivot=layer.pivot)
        else:
            _alpha_blit(canvas, layer.rgba, dy=breath * 2.0, pivot=layer.pivot)
    return canvas
def render_puppet_video(rig: Puppet2DRig, out_mp4: Path, *, frames: int=48, fps: int=24, audio_wav: Path | str | None=None, expression: str='happy', gesture:
  GestureKind='wave') -> dict[str, Any]:
    _ = ((out_mp4 := Path(out_mp4)), out_mp4.parent.mkdir(parents=True, exist_ok=True), (expr := expression_weights(expression)), (env := (audio_rms_envelope(audio_wav, fps=fps,
      frames=frames) if audio_wav else np.zeros(frames, dtype=np.float32))))
    with Encoder(out_mp4, rig.width, rig.height, fps, frames=frames) as enc:
        _ = [enc.write(render_puppet_frame(rig, i, fps=fps, expression=expr, gesture=gesture, mouth_open=float(env[i])).tobytes()) for i in range(frames)]
    return {'engine': 'puppet2d_cpu', 'expression': expression, 'gesture': gesture, 'lip_sync_audio': str(audio_wav) if audio_wav else None, 'width': rig.width, 'height':
      rig.height, 'fps': fps, 'frames': frames, 'output': str(out_mp4), 'sha256': sha256_file(out_mp4)}
@dataclass(frozen=True)
class SpriteSheet8Dir:
    sheet_rgba: np.ndarray
    cols: int = 4
    @property
    def cell_h(self) -> int:
        return self.sheet_rgba.shape[0] // 8
    @property
    def cell_w(self) -> int:
        return self.sheet_rgba.shape[1] // self.cols
    def frame(self, direction: Direction8, step: int, *, scale: int=8) -> np.ndarray:
        _ = ((row := DIRECTIONS_8.index(direction)), (col := (step % self.cols)))
        y0, x0 = (row * self.cell_h, col * self.cell_w)
        return ((tile := self.sheet_rgba[y0:y0 + self.cell_h, x0:x0 + self.cell_w]), (sc := max(1, int(scale))), tile.copy() if sc == 1 else cv2.resize(tile, (self.cell_w * sc,
          self.cell_h * sc), interpolation=cv2.INTER_NEAREST))[-1]
def make_demo_8dir_spritesheet(cell_size: int=24, cols: int=4) -> SpriteSheet8Dir:
    sheet = np.zeros((cell_size * 8, cell_size * cols, 4), dtype=np.uint8)
    for r, d in enumerate(DIRECTIONS_8):
        for c in range(cols):
            _ = ((tile := np.zeros((cell_size, cell_size, 4), dtype=np.uint8)), (bob := (1 if c % 2 == 1 else 0)))
            tile[4 + bob:11 + bob, 8:16], tile[11 + bob:18 + bob, 7:17], eye_x = ((245, 218, 192, 255), (54, 108, 196, 255), 10 if 'W' in d else 13 if 'E' in d else 11)
            if 'N' not in d:
                tile[7 + bob:9 + bob, eye_x - 1:eye_x + 3] = (32, 32, 46, 255)
            else:
                tile[4 + bob:9 + bob, 8:16] = (52, 44, 72, 255)
            _ = ((lx := (8 + (1 if c == 1 else 0))), (rx := (13 - (1 if c == 3 else 0))))
            tile[18:22, lx:lx + 3], tile[18:22, rx:rx + 3] = ((42, 46, 62, 255), (42, 46, 62, 255))
            sheet[r * cell_size:(r + 1) * cell_size, c * cell_size:(c + 1) * cell_size] = tile
    return SpriteSheet8Dir(sheet_rgba=sheet, cols=cols)
BlenderPipeline = Literal['product_cinema', 'cinematic_city', 'spatial_room', 'character_turnaround']
_HEADER = ('"""Auto-generated deterministic ReelForge headless Blender script.\nRun with:\n    b'
  'lender -b --factory-startup --python-exit-code 1 -P <script.py>\n"""\nfrom __future_' '_ import annotations\nimport math\nimport random\nfrom pathlib import Path\nimport b'
  'py\ndef _reset_scene(width: int, height: int, fps: int, frames: int, out_path: str, ' 'engine: str) -> bpy.types.Scene:\n    bpy.ops.wm.read_factory_settings(use_empty=Tru'
  'e)\n    sc = bpy.context.scene\n    sc.render.engine = engine\n    sc.render.resolut' 'ion_x = width\n    sc.render.resolution_y = height\n    sc.render.resolution_percent'
  'age = 100\n    sc.render.fps = fps\n    sc.frame_start = 1\n    sc.frame_end = frame' 's\n    sc.render.filepath = out_path\n    sc.render.image_settings.file_format = "FF'
  'MPEG"\n    sc.render.ffmpeg.format = "MPEG4"\n    sc.render.ffmpeg.codec = "H264"\n ' '   if engine == "CYCLES":\n        sc.cycles.device = "CPU"\n        sc.cycles.sampl'
  'es = 48\n        sc.cycles.use_denoising = True\n        sc.cycles.pixel_filter_type' ' = "BLACKMAN_HARRIS"\n        sc.cycles.filter_width = 1.0\n    for vt in ("Khronos '
  'PBR Neutral", "AgX", "Filmic", "Standard"):\n        try:\n            sc.view_setti' 'ngs.view_transform = vt\n            break\n        except Exception:\n            c'
  'ontinue\n    return sc\ndef _make_material(name: str, rgb: tuple[float, float, float' '], roughness: float = 0.35, metallic: float = 0.0, emission: float = 0.0):\n    mat '
  '= bpy.data.materials.new(name=name)\n    mat.use_nodes = True\n    bsdf = mat.node_t' 'ree.nodes.get("Principled BSDF")\n    if bsdf is not None:\n        bsdf.inputs["Bas'
  'e Color"].default_value = (*rgb, 1.0)\n        bsdf.inputs["Roughness"].default_valu' 'e = roughness\n        bsdf.inputs["Metallic"].default_value = metallic\n        if '
  'emission > 0.0 and "Emission Strength" in bsdf.inputs:\n            bsdf.inputs["Emi' 'ssion Color"].default_value = (*rgb, 1.0)\n            bsdf.inputs["Emission Strengt'
  'h"].default_value = emission\n    return mat\ndef _add_area_light(name: str, loc: tu' 'ple[float, float, float], energy: float, size: float, target: tuple[float, float, fl'
  'oat]):\n    ld = bpy.data.lights.new(name=name, type="AREA")\n    ld.energy = energy' '\n    ld.size = size\n    obj = bpy.data.objects.new(name=name, object_data=ld)\n   '
  ' bpy.context.scene.collection.objects.link(obj)\n    obj.location = loc\n    directi' 'on = tuple(t - p for t, p in zip(target, loc))\n    rot = bpy.mathutils.Vector(direc'
  'tion).to_track_quat("-Z", "Y") if hasattr(bpy, "mathutils") else None\n    if rot is' ' not None:\n        obj.rotation_euler = rot.to_euler()\n    return obj\ndef _aim_ca'
  'mera(cam_obj, target_obj) -> None:\n    con = cam_obj.constraints.new(type="TRACK_TO' '")\n    con.target = target_obj\n    con.track_axis = "TRACK_NEGATIVE_Z"\n    con.up'
  '_axis = "UP_Y"\n')
def _compile_product_cinema(cfg: dict[str, Any]) -> str:
    return ((cfg_json := json.dumps(cfg, ensure_ascii=False, sort_keys=True)), _HEADER + (f'\nCONFIG = {cfg_json}' +
      '\ndef build() -> None:\n    sc = _reset_scene(\n        int(CONFIG.get("width", 1080' ')),\n        int(CONFIG.get("height", 1920)),\n        int(CONFIG.get("fps", 24)),\n'
      '        int(CONFIG.get("frames", 96)),\n        str(CONFIG.get("output", "product_ci' 'nema.mp4")),\n        str(CONFIG.get("engine", "CYCLES")),\n    )\n    # Studio pede'
      'stal + hero product box (metric dimensions in meters)\n    w, d, h = CONFIG.get("box' '_m", [0.085, 0.042, 0.125])\n    bpy.ops.mesh.primitive_plane_add(size=2.4, location'
      '=(0.0, 0.0, 0.0))\n    floor = bpy.context.active_object\n    floor.data.materials.a' 'ppend(_make_material("StudioFloor", (0.28, 0.24, 0.20), roughness=0.55))\n    bpy.op'
      's.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, h * 0.5))\n    hero = bpy.co' 'ntext.active_object\n    hero.name = "HeroProduct"\n    hero.scale = (w * 0.5, d * 0'
      '.5, h * 0.5)\n    hero.data.materials.append(_make_material("HeroPack", tuple(CONFIG' '.get("primary_rgb", [0.85, 0.34, 0.14])), roughness=0.28))\n    # 3-point softbox li'
      'ghting\n    _add_area_light("KeyLight", (0.55, -0.65, 0.52), 18.0, 0.45, (0.0, 0.0, ' 'h * 0.5))\n    _add_area_light("FillLight", (-0.65, -0.45, 0.38), 7.5, 0.60, (0.0, 0'
      '.0, h * 0.5))\n    _add_area_light("RimLight", (-0.15, 0.72, 0.48), 11.0, 0.35, (0.0' ', 0.0, h * 0.5))\n    # Continuous orbital hero camera with beat-synced focal marker'
      's\n    cam_data = bpy.data.cameras.new("HeroCam")\n    cam_data.lens = float(CONFIG.' 'get("lens_mm", 65.0))\n    cam_obj = bpy.data.objects.new("HeroCam", cam_data)\n    '
      'sc.collection.objects.link(cam_obj)\n    sc.camera = cam_obj\n    _aim_camera(cam_ob' 'j, hero)\n    frames = sc.frame_end\n    for f in (1, frames // 3, (2 * frames) // 3'
      ', frames):\n        u = (f - 1) / float(max(1, frames - 1))\n        ang = -0.48 + 0' '.96 * u\n        rad = 0.52 - 0.10 * u\n        cam_obj.location = (rad * math.sin(a'
      'ng), -rad * math.cos(ang), h * 0.56 + 0.03 * u)\n        cam_obj.keyframe_insert(dat' 'a_path="location", frame=f)\n    if CONFIG.get("render_on_run", False):\n        bpy'
      '.ops.render.render(animation=True)\nif __name__ == "__main__":\n    build()\n'))[-1]
def _compile_cinematic_city(cfg: dict[str, Any]) -> str:
    cfg_json = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    return _HEADER + (f'\nCONFIG = {cfg_json}' + '\ndef build() -> None:\n    sc = _reset_scene(\n        int(CONFIG.get("width", 1080'
      ')),\n        int(CONFIG.get("height", 1920)),\n        int(CONFIG.get("fps", 24)),\n' '        int(CONFIG.get("frames", 120)),\n        str(CONFIG.get("output", "cinematic'
      '_city.mp4")),\n        str(CONFIG.get("engine", "BLENDER_EEVEE_NEXT")),\n    )\n    ' 'rng = random.Random(int(CONFIG.get("seed", 42)))\n    grid_n = int(CONFIG.get("grid_'
      'n", 6))\n    mat_tower = _make_material("TowerGlass", (0.10, 0.13, 0.18), roughness=' '0.22, metallic=0.65)\n    mat_glow = _make_material("WindowGlow", (1.0, 0.78, 0.45),'
      ' roughness=0.2, emission=3.5)\n    bpy.ops.mesh.primitive_plane_add(size=160.0, loca' 'tion=(0.0, 0.0, 0.0))\n    bpy.context.active_object.data.materials.append(_make_mat'
      'erial("Asphalt", (0.06, 0.07, 0.09), roughness=0.65))\n    for ix in range(-grid_n /' '/ 2, grid_n // 2):\n        if ix == 0:\n            continue\n        for iy in ran'
      'ge(-grid_n // 2, grid_n // 2):\n            bw = rng.uniform(5.0, 8.5)\n            ' 'bd = rng.uniform(5.0, 8.5)\n            bh = rng.uniform(14.0, 46.0)\n            bp'
      'y.ops.mesh.primitive_cube_add(size=1.0, location=(ix * 14.0, iy * 14.0, bh * 0.5))\n' '            tower = bpy.context.active_object\n            tower.scale = (bw * 0.5, '
      'bd * 0.5, bh * 0.5)\n            tower.data.materials.append(mat_glow if rng.random(' ') < 0.18 else mat_tower)\n    # Golden-hour directional sun\n    sun_d = bpy.data.li'
      'ghts.new(name="CitySun", type="SUN")\n    sun_d.energy = 4.2\n    sun_o = bpy.data.o' 'bjects.new("CitySun", sun_d)\n    sc.collection.objects.link(sun_o)\n    sun_o.rotat'
      'ion_euler = (math.radians(68.0), math.radians(12.0), math.radians(-35.0))\n    targe' 't = bpy.data.objects.new("FlyTarget", None)\n    sc.collection.objects.link(target)'
      '\n    target.location = (0.0, 12.0, 12.0)\n    cam_d = bpy.data.cameras.new("CityCam' '")\n    cam_d.lens = float(CONFIG.get("lens_mm", 28.0))\n    cam_o = bpy.data.object'
      's.new("CityCam", cam_d)\n    sc.collection.objects.link(cam_o)\n    sc.camera = cam_' 'o\n    _aim_camera(cam_o, target)\n    cam_o.location = (0.0, -48.0, 26.0)\n    cam_'
      'o.keyframe_insert(data_path="location", frame=1)\n    cam_o.location = (0.0, 10.0, 1' '6.0)\n    cam_o.keyframe_insert(data_path="location", frame=sc.frame_end)\n    if CO'
      'NFIG.get("render_on_run", False):\n        bpy.ops.render.render(animation=True)\nif' ' __name__ == "__main__":\n    build()\n')
def _compile_spatial_room(cfg: dict[str, Any]) -> str:
    return ((cfg_json := json.dumps(cfg, ensure_ascii=False, sort_keys=True)), _HEADER + (f'\nCONFIG = {cfg_json}' +
      '\ndef build() -> None:\n    sc = _reset_scene(\n        int(CONFIG.get("width", 1080' ')),\n        int(CONFIG.get("height", 1920)),\n        int(CONFIG.get("fps", 24)),\n'
      '        int(CONFIG.get("frames", 96)),\n        str(CONFIG.get("output", "spatial_ro' 'om.mp4")),\n        str(CONFIG.get("engine", "CYCLES")),\n    )\n    # True metric-s'
      'cale room dimensions (width, depth, height in meters)\n    rw, rd, rh = CONFIG.get("' 'room_m", [4.2, 5.0, 2.8])\n    wall_mat = _make_material("PlasterWall", (0.88, 0.85,'
      ' 0.80), roughness=0.72)\n    wood_mat = _make_material("OakFloor", (0.45, 0.32, 0.20' '), roughness=0.45)\n    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0.0, 0.'
      '0, 0.0))\n    fl = bpy.context.active_object\n    fl.scale = (rw, rd, 1.0)\n    fl.d' 'ata.materials.append(wood_mat)\n    bpy.ops.mesh.primitive_cube_add(size=1.0, locati'
      'on=(0.0, rd * 0.5, rh * 0.5))\n    back_w = bpy.context.active_object\n    back_w.sc' 'ale = (rw * 0.5, 0.08, rh * 0.5)\n    back_w.data.materials.append(wall_mat)\n    # '
      'Metric desk (1.40m x 0.70m x 0.75m)\n    bpy.ops.mesh.primitive_cube_add(size=1.0, l' 'ocation=(0.0, 0.6, 0.73))\n    desk = bpy.context.active_object\n    desk.name = "Me'
      'tricDesk"\n    desk.scale = (0.70, 0.35, 0.025)\n    desk.data.materials.append(wood' '_mat)\n    _add_area_light("WindowPortal", (-rw * 0.48, 0.2, 1.65), 140.0, 1.4, (0.0'
      ', 0.6, 0.75))\n    cam_d = bpy.data.cameras.new("SpatialCam")\n    cam_d.lens = floa' 't(CONFIG.get("lens_mm", 35.0))\n    cam_o = bpy.data.objects.new("SpatialCam", cam_d'
      ')\n    sc.collection.objects.link(cam_o)\n    sc.camera = cam_o\n    _aim_camera(cam' '_o, desk)\n    cam_o.location = (-0.85, -1.65, 1.42)\n    cam_o.keyframe_insert(data'
      '_path="location", frame=1)\n    cam_o.location = (0.55, -1.15, 1.32)\n    cam_o.keyf' 'rame_insert(data_path="location", frame=sc.frame_end)\n    if CONFIG.get("render_on_'
      'run", False):\n        bpy.ops.render.render(animation=True)\nif __name__ == "__main' '__":\n    build()\n'))[-1]
def _compile_character_turnaround(cfg: dict[str, Any]) -> str:
    return ((cfg_json := json.dumps(cfg, ensure_ascii=False, sort_keys=True)), (shapes_json := json.dumps(list(ARKIT_52_BLENDSHAPES), ensure_ascii=False)), _HEADER + (
      f'\nCONFIG = {cfg_json}\nBLENDSHAPES_52 = {shapes_json}' + '\ndef build() -> None:\n    sc = _reset_scene(\n        int(CONFIG.get("width", 1080'
      ')),\n        int(CONFIG.get("height", 1920)),\n        int(CONFIG.get("fps", 24)),\n' '        int(CONFIG.get("frames", 96)),\n        str(CONFIG.get("output", "character_'
      'turnaround.mp4")),\n        str(CONFIG.get("engine", "BLENDER_EEVEE_NEXT")),\n    )' '\n    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14, location=(0.0, 0.0, 1.52))\n'
      '    head = bpy.context.active_object\n    head.name = "CharacterHead"\n    head.data' '.materials.append(_make_material("SkinMat", (0.94, 0.80, 0.72), roughness=0.42))\n  '
      '  # Register Basis + 52 ARKit-compatible shape keys for facial animation verificatio' 'n\n    head.shape_key_add(name="Basis", from_mix=False)\n    for sk_name in BLENDSHA'
      'PES_52:\n        head.shape_key_add(name=sk_name, from_mix=False)\n    bpy.ops.mesh.' 'primitive_cylinder_add(radius=0.18, depth=0.95, location=(0.0, 0.0, 0.88))\n    tors'
      'o = bpy.context.active_object\n    torso.name = "CharacterTorso"\n    torso.data.mat' 'erials.append(_make_material("OutfitMat", (0.20, 0.36, 0.62), roughness=0.55))\n    '
      '_add_area_light("TurnKey", (1.2, -1.4, 2.2), 110.0, 0.9, (0.0, 0.0, 1.25))\n    _add' '_area_light("TurnFill", (-1.3, -1.0, 1.7), 55.0, 1.1, (0.0, 0.0, 1.25))\n    _add_ar'
      'ea_light("TurnRim", (0.0, 1.6, 2.0), 75.0, 0.8, (0.0, 0.0, 1.25))\n    cam_d = bpy.d' 'ata.cameras.new("TurnCam")\n    cam_d.lens = float(CONFIG.get("lens_mm", 55.0))\n   '
      ' cam_o = bpy.data.objects.new("TurnCam", cam_d)\n    sc.collection.objects.link(cam_' 'o)\n    sc.camera = cam_o\n    _aim_camera(cam_o, head)\n    frames = sc.frame_end\n'
      '    for step in range(9):\n        f = 1 + round((frames - 1) * step / 8.0)\n       ' ' ang = 2.0 * math.pi * (step / 8.0)\n        cam_o.location = (2.1 * math.sin(ang), '
      '-2.1 * math.cos(ang), 1.48)\n        cam_o.keyframe_insert(data_path="location", fra' 'me=f)\n    if CONFIG.get("render_on_run", False):\n        bpy.ops.render.render(ani'
      'mation=True)\nif __name__ == "__main__":\n    build()\n'))[-1]
_COMPILERS = {'product_cinema': _compile_product_cinema, 'cinematic_city': _compile_cinematic_city, 'spatial_room': _compile_spatial_room, 'character_turnaround':
  _compile_character_turnaround}
def compile_blender_script(pipeline: BlenderPipeline, spec: dict[str, Any] | None=None, *, out_path: Path | str | None=None) -> dict[str, Any]:
    if pipeline not in _COMPILERS:
        raise ValueError(f"unknown Blender pipeline {pipeline!r}; choose {', '.join(_COMPILERS)}")
    _ = ((cfg := dict(spec or {})), (source := _COMPILERS[pipeline](cfg)), (tree := ast.parse(source, filename=f'reelforge_{pipeline}.py')))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in {'system', 'popen'}:
            raise RuntimeError(f'unsafe call {node.attr} detected in compiled Blender script')
    written = None
    if out_path is not None:
        _ = ((p := Path(out_path)), p.parent.mkdir(parents=True, exist_ok=True), p.write_text(source, encoding='utf-8'), (written := str(p)))
    return {'pipeline': pipeline, 'ast_valid': True, 'lines': len(source.splitlines()), 'bytes': len(source.encode('utf-8')), 'output': written, 'source': source}
def scene_script() -> str:
    return ((cells := [''.join(c['source']) for c in json.loads(BLENDER.read_text(encoding='utf-8'))['cells']]), next(c for c in cells if c.startswith('SCENE = r"""')).split(
      '"""')[1])[-1]
class BlenderLocalBackend(RenderBackend):
    name = 'blender_local'
    kinds = frozenset({'scene3d'})
    def __init__(self, out_dir: Path, blender: str | None=None, device: Literal['CPU', 'GPU']='CPU', timeout_s: float=6 * 3600):
        self.out_dir, self.device, self.timeout_s = (Path(out_dir).resolve(), device, timeout_s)
        self.blender = blender or os.environ.get('REELFORGE_BLENDER') or shutil.which('blender')
    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        try:
            BlenderParams(**job.params)
        except (ValueError, TypeError) as e:
            out.append(str(e))
        return out
    def command(self, job: JobSpec) -> list[str]:
        return ((d := (self.out_dir / job.id)), [self.blender or 'blender', '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(d / 'scene.py'), '--', str(
          d / 'job.json'), str(d / 'frames'), str(d), self.device])[-1]
    def workflow(self, job: JobSpec) -> str:
        return scene_script()
    def plan(self, job: JobSpec) -> RenderResult:
        return (self.check(job), RenderResult(job_id=job.id, backend=self.name, status='planned', metadata={'job': job_document(job), 'command': self.command(job)}))[-1]
    def submit(self, job: JobSpec) -> RenderResult:
        meta = self.plan(job).metadata
        if not self.blender:
            raise BackendError('Blender not found; install it or set REELFORGE_BLENDER. ColabBackend renders the same job in the cloud')
        folder, doc = (self.out_dir / job.id, json.dumps(meta['job'], ensure_ascii=False))
        frames, saved = (folder / 'frames', folder / 'job.json')
        if (model := meta['job']['model_glb']):
            if not (folder / model).is_file():
                raise BackendError(f'put {model} in the job folder first')
        if saved.is_file() and saved.read_text(encoding='utf-8') != doc:
            raise BackendError(f'{job.id} was rendered with other parameters; use a new job id')
        _ = (frames.mkdir(parents=True, exist_ok=True), saved.write_text(doc, encoding='utf-8', newline='\n'), (folder / 'scene.py').write_text(scene_script(), encoding='utf-8',
          newline='\n'))
        with open(folder / 'blender.log', 'wb') as log:
            code = subprocess.run(meta['command'], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, timeout=self.timeout_s).returncode
        files = sorted(frames.glob('*.png'))
        if code or len(files) != job.num_frames:
            raise BackendError(f'Blender exit code {code}, {len(files)} of {job.num_frames}' + ' frames; see blender.log in the job folder')
        out = self.out_dir / f'{job.id}.mp4'
        with Encoder(out, job.width, job.height, job.fps, images=True) as enc:
            _ = [enc.write(f.read_bytes()) for f in files]
        if (got := probe(out)['frames']) != job.num_frames:
            raise BackendError(f'encoded {got} frames, expected {job.num_frames}')
        return RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata=meta)
