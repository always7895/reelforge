"""Deterministic motion graphics in NumPy: no browser, no GPU, no model. Every frame is a pure function of seed and time.

Effects: nebula (warped noise and parallax stars), caustics (NumPy port of the shader in shaders.js), ribbons (layered light curves)
and network (orbiting data points). For real 3D geometry and GLSL use the threejs backend.
"""
from __future__ import annotations

import inspect
import os
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import Field

from reelforge import memory
from reelforge.media import Encoder, probe

from .base import BackendError, JobSpec, RenderBackend, RenderResult, Strict
from .threejs_fx import HEX, rgb


class ProceduralSpec(Strict):
    effect: Literal["nebula", "caustics", "ribbons", "network"]
    dark: str = Field(default="#0A1024", pattern=HEX)
    mid: str = Field(default="#3B4CCA", pattern=HEX)
    light: str = Field(default="#8FE3FF", pattern=HEX)
    speed: float = Field(default=1.0, gt=0, le=4)


def _bgr(color: str) -> np.ndarray:
    return np.array(rgb(color)[::-1], np.float32)


def _grade(x: np.ndarray, s: ProceduralSpec) -> np.ndarray:
    """Map 0..1 to dark, mid, light; anything above 1 burns towards white."""
    x = x[..., None]
    out = _bgr(s.dark) + (_bgr(s.mid) - _bgr(s.dark)) * np.clip(x * 2, 0, 1) + (_bgr(s.light) - _bgr(s.mid)) * np.clip(x * 2 - 1, 0, 1)
    return out + 255 * np.clip(x - 1, 0, 1)


def _grade_lut(s: ProceduralSpec, max_val: float = 2.0, steps: int = 2048) -> tuple[np.ndarray, float]:
    """Precomputed 1D BGR LUT for 0..max_val mapping to dark/mid/light + specular burn."""
    xs = np.linspace(0.0, max_val, steps, dtype=np.float32)
    lut = _grade(xs, s).astype(np.float32)
    return lut, (steps - 1) / max_val


def _apply_lut(x: np.ndarray, lut: np.ndarray, scale: float) -> np.ndarray:
    idx = np.clip((x * scale + 0.5).astype(np.int32), 0, len(lut) - 1)
    return lut[idx]


def _noise(rng: np.random.Generator, size: int = 512) -> np.ndarray:
    """Tileable fractal noise, 0..1."""
    out = np.zeros((size, size), np.float32)
    for cells, gain in ((4, 1.0), (8, 0.55), (16, 0.3), (32, 0.16), (64, 0.08)):
        lattice = np.pad(rng.random((cells, cells), np.float32), 4, mode="wrap")
        k = size // cells
        out += gain * cv2.resize(lattice, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)[4 * k:-4 * k, 4 * k:-4 * k]
    return cv2.normalize(out, None, 0, 1, cv2.NORM_MINMAX)


def painter(s: ProceduralSpec, width: int, height: int, seed: int) -> Callable[[float], np.ndarray]:
    """Return paint(seconds) -> BGR uint8 frame. Soft layers are drawn small, points at full size."""
    rng = np.random.default_rng(seed)
    k = 3 if s.effect == "nebula" else 2
    w, h = width // k, height // k
    unit = min(w, h)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    u, v = (x - w / 2) / unit, (y - h / 2) / unit  # short side spans -0.5..0.5

    def full(soft: np.ndarray) -> np.ndarray:
        return cv2.resize(soft, (width, height), interpolation=cv2.INTER_LINEAR)

    def done(img: np.ndarray) -> np.ndarray:
        return np.clip(img + 0.5, 0, 255).astype(np.uint8)

    if s.effect == "nebula":
        tex, n = _noise(rng), 512

        def sample(px, py):
            return cv2.remap(tex, np.mod(px * n, n).astype(np.float32), np.mod(py * n, n).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

        count = 220
        sx, sy, depth, phase = rng.random(count), rng.random(count), 0.3 + 0.7 * rng.random(count) ** 2, rng.random(count) * 6.283

        def paint(t):
            t *= s.speed
            warp = sample(u * 0.35 + t * 0.05, v * 0.35 - t * 0.03)
            a = sample(u * 0.42 + warp * 0.35 - t * 0.07, v * 0.42 + warp * 0.3 + t * 0.09)
            b = sample(u * 0.8 - warp * 0.25 + 0.5, v * 0.8 + t * 0.12)
            glow = np.exp(-((u - 0.12 * np.sin(t)) ** 2 + (v * 0.6 + 0.08 * np.cos(t * 0.8)) ** 2) * 6)
            img = full(_grade(np.clip((a - 0.35) * 1.7, 0, 1) * (0.55 + 0.5 * b) + glow * 0.55 * a, s))
            stars = np.zeros_like(img)
            for px, py, d, p in zip(sx, sy, depth, phase):
                at = (int((px * width + t * d * 0.05 * width) % width * 16), int((py * height + t * d * 0.09 * height) % height * 16))
                shine = 255 * d * (0.7 + 0.3 * np.sin(t * 3 + p))
                cv2.circle(stars, at, int(d * width / 480 * 16), (shine,) * 3, -1, cv2.LINE_AA, 4)
            return done(img + stars)
    elif s.effect == "caustics":
        waves = ((0.80, 0.60, 3.1, 0.90), (-0.35, 0.94, 4.3, -0.75), (-0.98, 0.20, 5.7, 1.10), (0.28, -0.96, 7.9, 0.60))
        px, py = u * 4.2, v * 4.2
        pre_waves = [(dx * dx, dx * dy, dy * dy, -k, (dx * px + dy * py) * k, speed) for dx, dy, k, speed in waves]
        vignette = (0.75 * np.exp(-(u * u + v * v * 0.35) * 1.2)).astype(np.float32)
        lut, lscale = _grade_lut(s, 1.4)

        def paint(t):
            t *= s.speed * 1.6
            xx = np.zeros_like(u)
            xy = np.zeros_like(u)
            yy = np.zeros_like(u)
            for dxx, dxy, dyy, nk, ph0, speed in pre_waves:  # analytic derivative of the ray map used by shaders.js
                g = nk * np.sin(ph0 + t * speed)
                xx += dxx * g
                xy += dxy * g
                yy += dyy * g
            jacobian = (1 + 0.16 * xx) * (1 + 0.16 * yy) - (0.16 * xy) ** 2
            light = np.minimum(0.12 / (np.abs(jacobian) + 0.05), 2.0)
            soft = light + 0.5 * cv2.GaussianBlur(light, (0, 0), unit / 40)
            return done(full(_apply_lut(np.clip(soft * vignette, 0, 1.4), lut, lscale)))
    elif s.effect == "ribbons":
        curves = [(rng.uniform(-0.55, 0.55), rng.uniform(2, 5), rng.uniform(0.6, 1.6), rng.random() * 6.283, rng.uniform(0.012, 0.05)) for _ in range(9)]
        u_row = u[0:1, :]
        v_col = (v[:, 0:1] * 0.75).astype(np.float32)
        lut, lscale = _grade_lut(s, 1.35)

        def paint(t):
            t *= s.speed * 1.5
            soft = np.zeros((h, w), np.float32)
            for base, k, speed, p, width_ in curves:
                line = (base + 0.16 * np.sin(u_row * k + t * speed + p) + 0.07 * np.sin(u_row * k * 2.3 - t * speed * 1.4)).astype(np.float32)
                gap = v_col - line
                inv_w = np.float32(1.0 / width_)
                soft += 0.55 * np.exp(-(gap * inv_w) ** 2) + 0.20 * np.exp(-np.abs(gap) * (inv_w / np.float32(3.5)))
            mod = (0.75 + 0.25 * np.sin(u_row * 6.0 - t * 2.0)).astype(np.float32)
            return done(full(_apply_lut(np.minimum(soft * mod, 1.35), lut, lscale)))
    else:
        count = 90
        radius, angle, tilt, pace = 0.12 + 0.42 * rng.random(count) ** 0.7, rng.random(count) * 6.283, rng.uniform(-0.5, 0.5, count), rng.uniform(0.35, 0.9, count)
        mid_bgr, light_bgr = _bgr(s.mid), _bgr(s.light)

        def paint(t):
            t *= s.speed
            a = angle + t * pace
            z = np.sin(a)
            pts = np.stack([(0.5 + radius * np.cos(a) * 0.95) * width, height / 2 + (radius * z * 0.55 + tilt * radius * 1.6 + 0.1 * tilt * np.sin(t)) * width], 1)
            img = np.zeros((height, width, 3), np.float32)
            gaps = np.linalg.norm(pts[:, None] - pts[None], axis=2)
            reach = width * 0.13
            for i, j in zip(*np.nonzero(np.triu(gaps < reach, 1))):
                ends = (tuple(int(c * 16) for c in pts[k]) for k in (i, j))
                cv2.line(img, *ends, (mid_bgr * float(1 - gaps[i, j] / reach) * 1.3).tolist(), max(1, width // 540), cv2.LINE_AA, 4)
            for p, d in zip(pts, z):
                cv2.circle(img, tuple(int(c * 16) for c in p), int((2.2 + 1.8 * d) * width / 360 * 16), (light_bgr * float(0.7 + 0.3 * d)).tolist(), -1, cv2.LINE_AA, 4)
            small = cv2.resize(img, (width // 8, height // 8), interpolation=cv2.INTER_AREA)
            halo = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (width, height), interpolation=cv2.INTER_LINEAR)
            back = full(_grade(0.22 * np.exp(-((u + 0.15 * np.sin(t)) ** 2 + (v - 0.15 * np.cos(t)) ** 2) * 5), s))
            return done(back + img + 1.6 * halo)
    return paint


class ProceduralBackend(RenderBackend):
    """job.params holds the ProceduralSpec fields. Size, fps, length and seed come from the job."""
    name = "procedural"
    kinds = frozenset({"fx"})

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
        self.check(job)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata={"spec": ProceduralSpec(**job.params).model_dump()})

    def submit(self, job: JobSpec) -> RenderResult:
        meta, out = self.plan(job).metadata, self.out_dir / f"{job.id}.mp4"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        paint = painter(ProceduralSpec(**job.params), job.width, job.height, job.seed)
        fps = job.fps
        workers = 2 if memory.low() else min(8, os.cpu_count() or 1)
        workers = min(workers, max(1, job.num_frames))
        with Encoder(out, job.width, job.height, fps) as enc:
            if workers <= 1 or job.num_frames <= 1:
                for i in range(job.num_frames):
                    enc.write(paint(i / fps).tobytes())
            else:
                # Bounded sliding-window pool: strictly writes frames in 0..num_frames-1 order with O(workers) RAM.
                window = workers * 2
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    pending = deque(pool.submit(lambda idx: paint(idx / fps).tobytes(), i) for i in range(min(window, job.num_frames)))
                    nxt = len(pending)
                    while pending:
                        enc.write(pending.popleft().result())
                        if nxt < job.num_frames:
                            pending.append(pool.submit(lambda idx: paint(idx / fps).tobytes(), nxt))
                            nxt += 1
        if (got := probe(out)["frames"]) != job.num_frames:
            raise BackendError(f"{job.id}: encoded {got} frames, expected {job.num_frames}")
        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out,), metadata=meta)
