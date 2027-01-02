from __future__ import annotations

import base64
import hashlib
import io
import math
import os
import queue
import subprocess
import tempfile
import threading
import uuid
import wave
from collections import OrderedDict
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, ClassVar, Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from reelforge.backends._http_media import HTTPVideoWorkerBase, atomic_write_verified_media, post_media_json, validate_service_url
from reelforge.backends.base import BackendError, Quiet, Strict
from reelforge.backends.registry import liveportrait_license, model_license
from reelforge.media import _Limit, atomic_write_json, conform, is_media, kill_tree, luminance, probe, run, sha256_file, tool, total_s
from reelforge.qa import lip_sync_gate

CROSS, TransitionKind, CHARCOAL_BGR = (frozenset({'dissolve', 'slide', 'slide_cover', 'luma_wipe', 'match_zoom'}), Literal['flash', 'zoom', 'whip', 'dissolve', 'slide',
  'dip_dark', 'slide_cover', 'luma_wipe', 'match_zoom', 'glitch_cut'], 26.0)
class Transition(Strict):
    kind: TransitionKind
    frames: int = Field(default=6, ge=2, le=12)
    @property
    def handle(self) -> int:
        return self.frames if self.kind in CROSS else 0
def _glitch_cut(frame: np.ndarray, t: Transition, n: int) -> np.ndarray:
    (h, w), env, out, bands = (frame.shape[:2], math.sin(math.pi * (n + 1) / (t.frames + 1)), frame.copy(), 5)
    _ = ((band_h := max(1, h // bands)), (base_shift := max(2, round(0.055 * w * env))))
    for k in range(bands):
        _ = ((y0 := (k * band_h)), (y1 := (h if k == bands - 1 else (k + 1) * band_h)), (sign := (1 if (k + n) % 2 == 0 else -1)), (shift := (sign * max(1, round(base_shift * (
          0.5 + 0.5 * (k % 3 + 1) / 3.0))))))
        out[y0:y1] = np.roll(frame[y0:y1], shift, axis=1)
    dx = max(1, min(5, round(0.008 * w * env)))
    out[:, dx:, 0] = out[:, :-dx, 0]
    out[:, :-dx, 2] = out[:, dx:, 2]
    _ = ((orig_l := float(luminance(frame[::4, ::4, ::-1]).mean())), (new_l := float(luminance(out[::4, ::4, ::-1]).mean())), (delta := abs(new_l - orig_l)))
    if delta >= 0.06:
        _ = ((blend := (0.05 / max(delta, 1e-06))), (out := cv2.addWeighted(out, blend, frame, 1.0 - blend, 0)))
    return out
def own(frame: np.ndarray, t: Transition, n: int) -> np.ndarray:
    left, (h, w) = ((1 - n / t.frames) ** 2, frame.shape[:2])
    if t.kind == 'flash':
        return cv2.addWeighted(frame, 1 - 0.8 * left, frame, 0, 255 * 0.8 * left)
    if t.kind == 'zoom':
        return cv2.warpAffine(frame, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 0.4 * left), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if t.kind == 'dip_dark':
        return ((dark := (0.85 * (1.0 - n / t.frames))), (blended := (frame.astype(np.float32) * (1.0 - dark) + CHARCOAL_BGR * dark)), np.rint(np.clip(blended, 0.0, 255.0))
          .astype(np.uint8))[-1]
    if t.kind == 'glitch_cut':
        return _glitch_cut(frame, t, n)
    return ((moved := cv2.warpAffine(frame, np.float32([[1, 0, 0.6 * w * left], [0, 1, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)), cv2.blur(moved, (1 +
      2 * round(0.06 * w * left), 1)))[-1]
def cross(before: np.ndarray, frame: np.ndarray, t: Transition, n: int) -> np.ndarray:
    part, (h, w) = ((n + 1) / (t.frames + 1), frame.shape[:2])
    if t.kind == 'dissolve':
        return cv2.addWeighted(before, 1 - part, frame, part, 0)
    if t.kind == 'slide':
        return ((x := round(w * (1 - part) ** 2)), np.concatenate([before[:, w - x:], frame[:, :w - x]], axis=1))[-1]
    if t.kind == 'slide_cover':
        return ((x := round(w * (1 - part) ** 2)), np.concatenate([before[:, :x], frame[:, :w - x]], axis=1))[-1]
    if t.kind == 'luma_wipe':
        return ((luma := (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0)), (ramp := np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]), (key := (0.85 *
          luma + 0.15 * ramp)), (soft := 0.2), (lo := ((1.0 - part) * (1.0 + soft) - soft)), (alpha := np.clip((key - lo) / soft, 0.0, 1.0)[..., None]), np.rint(before.astype(
          np.float32) * (1.0 - alpha) + frame.astype(np.float32) * alpha).astype(np.uint8))[-1]
    return ((e := (part * part * (3.0 - 2.0 * part))), (b_z := cv2.warpAffine(before, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0 + 0.3 * e), (w, h), flags=cv2.INTER_LINEAR,
      borderMode=cv2.BORDER_REFLECT)), (f_z := cv2.warpAffine(frame, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0 + 0.3 * (1.0 - e)), (w, h), flags=cv2.INTER_LINEAR,
      borderMode=cv2.BORDER_REFLECT)), cv2.addWeighted(b_z, 1.0 - e, f_z, e, 0))[-1]
def own_matte(matte: np.ndarray, t: Transition, n: int) -> np.ndarray:
    left, (h, w) = ((1 - n / t.frames) ** 2, matte.shape[:2])
    if t.kind in ('flash', 'dip_dark'):
        return matte
    if t.kind == 'zoom':
        return cv2.warpAffine(matte, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 0.4 * left), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if t.kind == 'glitch_cut':
        _ = ((env := math.sin(math.pi * (n + 1) / (t.frames + 1))), (out := matte.copy()), (bands := 5), (band_h := max(1, h // bands)), (base_shift := max(2, round(0.055 * w *
          env))))
        for k in range(bands):
            _ = ((y0 := (k * band_h)), (y1 := (h if k == bands - 1 else (k + 1) * band_h)), (sign := (1 if (k + n) % 2 == 0 else -1)), (shift := (sign * max(1, round(base_shift *
              (0.5 + 0.5 * (k % 3 + 1) / 3.0))))))
            out[y0:y1] = np.roll(matte[y0:y1], shift, axis=1)
        return out
    return ((moved := cv2.warpAffine(matte, np.float32([[1, 0, 0.6 * w * left], [0, 1, 0]]), (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)), cv2.blur(moved, (1 +
      2 * round(0.06 * w * left), 1)))[-1]
def cross_matte(before: np.ndarray, matte: np.ndarray, t: Transition, n: int, *, video_frame: np.ndarray | None=None) -> np.ndarray:
    part, (h, w) = ((n + 1) / (t.frames + 1), matte.shape[:2])
    if t.kind == 'dissolve':
        return cv2.addWeighted(before, 1 - part, matte, part, 0)
    if t.kind == 'slide':
        return ((x := round(w * (1 - part) ** 2)), np.concatenate([before[:, w - x:], matte[:, :w - x]], axis=1))[-1]
    if t.kind == 'slide_cover':
        return ((x := round(w * (1 - part) ** 2)), np.concatenate([before[:, :x], matte[:, :w - x]], axis=1))[-1]
    if t.kind == 'luma_wipe':
        return ((luma := (cv2.cvtColor(video_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0 if video_frame is not None else matte.astype(np.float32) / 255.0)), (
          ramp := np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]), (key := (0.85 * luma + 0.15 * ramp)), (soft := 0.2), (lo := ((1.0 - part) * (1.0 + soft) - soft)), (
          alpha := np.clip((key - lo) / soft, 0.0, 1.0)), np.rint(before.astype(np.float32) * (1.0 - alpha) + matte.astype(np.float32) * alpha).astype(np.uint8))[-1]
    return ((e := (part * part * (3.0 - 2.0 * part))), (b_z := cv2.warpAffine(before, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0 + 0.3 * e), (w, h), flags=cv2.INTER_LINEAR,
      borderMode=cv2.BORDER_REFLECT)), (f_z := cv2.warpAffine(matte, cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1.0 + 0.3 * (1.0 - e)), (w, h), flags=cv2.INTER_LINEAR,
      borderMode=cv2.BORDER_REFLECT)), cv2.addWeighted(b_z, 1.0 - e, f_z, e, 0))[-1]
MAX_GRAIN, MAX_BYTES, SIZE, BUILT_IN_LUTS, BuiltInLut, Letterbox = (3.0, 24 * 1024 ** 2, 33, ('warm_film', 'cool_tech', 'mono', 'teal_orange', 'bleach_bypass', 'pastel_airy',
  'cel_vivid', 'commercial_clean'), Literal['warm_film', 'cool_tech', 'mono', 'teal_orange', 'bleach_bypass', 'pastel_airy', 'cel_vivid', 'commercial_clean'], Literal['none',
  '2.39:1', '1.85:1'])
class Look(Quiet):
    lut: BuiltInLut | Path | None = None
    grain: float = Field(default=0.0, ge=0, le=MAX_GRAIN)
    seed: int = Field(default=0, ge=0, le=2 ** 32 - 1)
    letterbox: Letterbox = 'none'
    match_cuts: bool = False
    NEW: ClassVar[frozenset[str]] = frozenset({'letterbox', 'match_cuts'})
    @model_validator(mode='after')
    def _suffix(self):
        if isinstance(self.lut, Path) and self.lut.suffix.lower() != '.cube':
            raise ValueError(f"unknown lut {self.lut.name}: give {', '.join(BUILT_IN_LUTS)} or a .cube file")
        return self
    def errors(self) -> list[str]:
        if not isinstance(self.lut, Path):
            return []
        try:
            read_cube(self.lut)
        except (OSError, ValueError) as e:
            return [f'lut {self.lut.name}: {e}' if self.lut.is_file() else f'missing lut {self.lut.name}']
        return []
@lru_cache(maxsize=16)
def _read_cube_cached(resolved: str, size: int, mtime_ns: int) -> np.ndarray:
    path = Path(resolved)
    if size > MAX_BYTES:
        raise ValueError('the file is too large')
    n, rows = (0, [])
    for number, line in enumerate(path.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
        x = line.split('#')[0].split()
        if not x or x[0] == 'TITLE':
            continue
        try:
            if x[0] == 'LUT_3D_SIZE' and (not n) and (len(x) == 2):
                n = int(x[1])
                if not 2 <= n <= 65:
                    raise ValueError
            elif x[0] in ('DOMAIN_MIN', 'DOMAIN_MAX') and list(map(float, x[1:])) == [float(x[0] == 'DOMAIN_MAX')] * 3:
                continue
            elif n and len(x) == 3 and (len(rows) < n ** 3):
                rows.append([float(v) for v in x])
            else:
                raise ValueError
        except ValueError:
            raise ValueError(f'line {number} is not part of a 3D table of size 2 to 65 with a domain of 0 to 1') from None
    if not n or len(rows) != n ** 3:
        raise ValueError(f"{len(rows)} rows, expected {(n ** 3 if n else 'LUT_3D_SIZE first')}")
    table = np.array(rows)
    if not np.isfinite(table).all() or table.min() < -0.01 or table.max() > 1.01:
        raise ValueError('values outside 0 to 1')
    return ((out := table.clip(0, 1)), out.setflags(write=False), out)[-1]
def read_cube(path: Path) -> np.ndarray:
    return ((st := path.stat()), _read_cube_cached(str(path.resolve()), st.st_size, st.st_mtime_ns).copy())[-1]
@lru_cache(maxsize=16)
def _built_in_cached(name: str) -> np.ndarray:
    b, g, r = np.meshgrid(*[np.linspace(0, 1, SIZE)] * 3, indexing='ij')
    _ = ((x := np.stack([r, g, b], axis=-1).reshape(-1, 3)), (y := (x @ [0.2126, 0.7152, 0.0722])[:, None]))
    if name == 'mono':
        out = np.repeat(y * y * (3 - 2 * y) * 0.5 + y * 0.5, 3, axis=1)
    elif name in ('warm_film', 'cool_tech'):
        curve, (low, high) = (0.65 * x + 0.35 * x * x * (3 - 2 * x), {'warm_film': ([-0.01, 0.01, 0.03], [0.05, 0.015, -0.05]), 'cool_tech': ([-0.02, 0.005, 0.035], [-0.03, 0.01,
          0.03])}[name])
        out = (curve + (1 - y) ** 2 * y * 4 * np.array(low) + y * np.array(high)).clip(0, 1)
    else:
        s_curve = x * x * (3 - 2 * x)
        if name == 'teal_orange':
            _ = ((curve := (0.6 * x + 0.4 * s_curve)), (sat := (y + 1.08 * (curve - y))), (out := (sat + (1 - y) ** 2 * y * 4 * np.array([-0.045, 0.02, 0.055]) + y * np.array([
              0.06, 0.015, -0.06])).clip(0, 1)))
        elif name == 'bleach_bypass':
            _ = ((desat := (0.55 * x + 0.45 * y)), (s_desat := (desat * desat * (3 - 2 * desat))), (out := (0.35 * desat + 0.65 * s_desat + (1 - y) ** 2 * y * 4 * np.array([-
              0.015, 0.0, 0.02])).clip(0, 1)))
        elif name == 'pastel_airy':
            _ = ((lifted := (0.05 + 0.93 * x)), (soft := (0.82 * lifted + 0.18 * (0.05 + 0.93 * y))), (out := (soft + y * np.array([0.02, 0.015, 0.005])).clip(0, 1)))
        elif name == 'cel_vivid':
            _ = ((vivid := (y + 1.25 * (x - y)).clip(0, 1)), (s_vivid := (vivid * vivid * (3 - 2 * vivid))), (out := (0.75 * vivid + 0.25 * s_vivid + y * np.array([0.015, 0.01,
              0.01])).clip(0, 1)))
        elif name == 'commercial_clean':
            _ = ((curve := (0.8 * x + 0.2 * s_curve)), (clean := (y + 1.08 * (curve - y))), (out := (clean + y * np.array([0.01, 0.01, 0.01])).clip(0, 1)))
        else:
            raise ValueError(f'unknown built-in lut {name!r}')
    return (out.setflags(write=False), out)[-1]
def built_in(name: str) -> np.ndarray:
    return _built_in_cached(name).copy()
def active_window(width: int, height: int, letterbox: str) -> tuple[int, int]:
    _ = ((ratios := {'2.39:1': 2.39, '1.85:1': 1.85}), (ratio := ratios.get(letterbox)))
    if not ratio or width <= 0 or height <= 0:
        return (0, height)
    active_h = max(2, min(height, int(round(width / ratio))))
    if active_h >= height:
        return (0, height)
    return ((bar := ((height - active_h) // 2)), (bar, height - bar))[-1]
def apply_letterbox(frame: np.ndarray, letterbox: str) -> np.ndarray:
    if letterbox == 'none':
        return frame
    h, w = frame.shape[:2]
    y0, y1 = active_window(w, h, letterbox)
    if y0 == 0 and y1 == h:
        return frame
    out = frame.copy()
    out[:y0], out[y1:] = (0, 0)
    return out
def match_cut_gains(ref_bgr: np.ndarray, cur_bgr: np.ndarray) -> tuple[float, float, float]:
    _ = ((ref_ycc := cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)), (cur_ycc := cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)), (gains := []))
    for ch in range(3):
        _ = ((r_m := max(1.0, float(ref_ycc[..., ch].mean()))), (c_m := max(1.0, float(cur_ycc[..., ch].mean()))), gains.append(float(np.clip(r_m / c_m, 0.88, 1.12))))
    return (gains[0], gains[1], gains[2])
def apply_cut_gains(frame_bgr: np.ndarray, gains: tuple[float, float, float]) -> np.ndarray:
    if gains == (1.0, 1.0, 1.0):
        return frame_bgr
    return ((ycc := cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)), ycc.__setitem__((..., 0), np.clip(ycc[..., 0] * gains[0], 0.0, 255.0)), ycc.__setitem__((...,
      1), np.clip(ycc[..., 1] * gains[1], 0.0, 255.0)), ycc.__setitem__((..., 2), np.clip(ycc[..., 2] * gains[2], 0.0, 255.0)), cv2.cvtColor(np.rint(ycc).astype(np.uint8),
      cv2.COLOR_YCrCb2BGR))[-1]
def _match_cuts_stream(frames: Iterator[tuple[int, np.ndarray]], cut_starts: frozenset[int] | set[int] | None=None) -> Iterator[tuple[int, np.ndarray]]:
    _ = ((ref_frame := None), (prev_frame := None), (gains := (1.0, 1.0, 1.0)))
    for i, f in frames:
        if ref_frame is None:
            _ = ((ref_frame := f.copy()), (gains := (1.0, 1.0, 1.0)))
        elif cut_starts is not None:
            if i in cut_starts:
                gains = match_cut_gains(ref_frame, f)
        elif prev_frame is not None and float(np.abs(f.astype(np.int16) - prev_frame).mean()) > 25.0:
            gains = match_cut_gains(ref_frame, f)
        prev_frame = f
        yield (i, apply_cut_gains(f, gains))
_CUBE_CACHE_LOCK = threading.Lock()
_CUBE_BYTES_CACHE: OrderedDict[tuple[tuple[int, ...], bytes], bytes] = OrderedDict()
def _cube_bytes(table: np.ndarray) -> bytes:
    _ = ((arr := np.ascontiguousarray(table, dtype=np.float64)), (key := (arr.shape, hashlib.blake2b(arr.tobytes(), digest_size=16).digest())))
    with _CUBE_CACHE_LOCK:
        if (cached := _CUBE_BYTES_CACHE.get(key)) is not None:
            return (_CUBE_BYTES_CACHE.move_to_end(key), cached)[-1]
    _ = ((buf := io.BytesIO()), buf.write(f'LUT_3D_SIZE {round(len(arr) ** (1 / 3))}\n'.encode('ascii')), np.savetxt(buf, arr, fmt='%.6f'), (data := buf.getvalue()))
    with _CUBE_CACHE_LOCK:
        _ = (_CUBE_BYTES_CACHE.__setitem__(key, data), _CUBE_BYTES_CACHE.move_to_end(key))
        while len(_CUBE_BYTES_CACHE) > 16:
            _CUBE_BYTES_CACHE.popitem(last=False)
    return data
def _through(table: np.ndarray, frames: Iterator[tuple[int, np.ndarray]], width: int, height: int) -> Iterator[tuple[int, np.ndarray]]:
    _ = ((ffmpeg := tool('ffmpeg')), (ffmpeg := (str(Path(ffmpeg).resolve()) if Path(ffmpeg).is_file() else ffmpeg)))
    (size, numbers, trouble), cube_data = ((width * height * 3, queue.SimpleQueue(), []), _cube_bytes(table))
    with tempfile.TemporaryDirectory() as folder:
        _ = ((Path(folder) / 'look.cube').write_bytes(cube_data), (p := subprocess.Popen([ffmpeg, '-v', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}',
          '-i', '-', '-vf', 'lut3d=file=look.cube:interp=tetrahedral', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdin=subprocess.PIPE,
          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=folder)))
        def feed():
            try:
                for i, f in frames:
                    _ = (p.stdin.write(f.tobytes()), numbers.put(i))
            except OSError:
                pass
            except BaseException as e:
                trouble.append(e)
            finally:
                frames.close()
                try:
                    p.stdin.close()
                except OSError:
                    pass
        feeder, limit = (threading.Thread(target=feed, daemon=True), _Limit(p))
        feeder.start()
        def read() -> bytes:
            with limit.within(total_s()):
                return p.stdout.read(size)
        try:
            while len(buf := read()) == size:
                yield (numbers.get(), np.frombuffer(buf, np.uint8).reshape(height, width, 3))
            feeder.join()
            if trouble:
                raise trouble[0]
            if limit.hit:
                raise RuntimeError(f'ffmpeg lut3d gave no more frames for {limit.hit:g} s') from limit.cause()
            if buf or p.wait() or (not numbers.empty()):
                raise RuntimeError('ffmpeg lut3d ended early')
        finally:
            _ = (kill_tree(p), p.stdout.close(), p.wait(), feeder.join(), limit.cancel())
def sigma(strength: float, width: int, height: int) -> float:
    return strength * min(1.0, min(width, height) / 1080)
_TILE = 512
@lru_cache(maxsize=8)
def _grain_mother(seed: int, sig_key: float) -> tuple[np.ndarray, np.ndarray]:
    return ((raw := (np.random.default_rng(seed).standard_normal((_TILE, _TILE), np.float32) * np.float32(sig_key))), (hp := np.rint(raw - cv2.blur(raw, (3, 3),
      borderType=cv2.BORDER_WRAP)).astype(np.int16)), (pos := np.repeat(np.clip(hp, 0, 255).astype(np.uint8)[..., None], 3, axis=2)), (neg := np.repeat(np.clip(-hp, 0, 255)
      .astype(np.uint8)[..., None], 3, axis=2)), (pos, neg))[-1]
@lru_cache(maxsize=8)
def _grain_strips(seed: int, sig_key: float, width: int, flip: int) -> tuple[np.ndarray, np.ndarray]:
    pos, neg = _grain_mother(seed, sig_key)
    if flip == 1:
        pos, neg = (pos[::-1], neg[::-1])
    elif flip == 2:
        pos, neg = (pos[:, ::-1], neg[:, ::-1])
    elif flip == 3:
        pos, neg = (pos[::-1, ::-1], neg[::-1, ::-1])
    return ((reps := ((width + _TILE) // _TILE + 1)), (pw := np.ascontiguousarray(np.tile(pos, (1, reps, 1))[:, :width + _TILE])), (nw := np.ascontiguousarray(np.tile(neg, (1,
      reps, 1))[:, :width + _TILE])), (pw, nw))[-1]
def grain(frame: np.ndarray, look: Look, index: int, *, out: np.ndarray | None=None) -> np.ndarray:
    h, w = frame.shape[:2]
    sig = sigma(look.grain, w, h)
    if sig <= 0:
        return (np.copyto(out, frame), out)[-1] if out is not None and out.shape == frame.shape and (out.dtype == frame.dtype) else frame.copy()
    rng = np.random.default_rng([look.seed, index])
    dy, dx, flip = (int(rng.integers(0, _TILE)), int(rng.integers(0, _TILE)), int(rng.integers(0, 4)))
    (pw, nw), dst_full, (y, ty) = (_grain_strips(look.seed, round(sig, 6), w, flip), out if out is not None and out.shape == frame.shape and (out.dtype == frame.dtype) else
      np.empty_like(frame), (0, dy))
    while y < h:
        _ = ((bh := min(h - y, _TILE - ty)), (dst := dst_full[y:y + bh]), cv2.add(frame[y:y + bh], pw[ty:ty + bh, dx:dx + w], dst=dst), cv2.subtract(dst, nw[ty:ty + bh, dx:dx + w]
          , dst=dst))
        y += bh
        ty = 0
    return dst_full
def graded(look: Look | None, frames: Iterator[tuple[int, np.ndarray]], width: int, height: int, *, cut_starts: frozenset[int] | set[int] | None=None) -> Iterator[tuple[int,
  np.ndarray]]:
    if look and look.lut:
        frames = _through(read_cube(look.lut) if isinstance(look.lut, Path) else built_in(look.lut), frames, width, height)
    if look and look.match_cuts:
        frames = _match_cuts_stream(frames, cut_starts=cut_starts)
    if look and look.grain:
        frames = ((i, grain(f, look, i)) for i, f in frames)
    if look and look.letterbox != 'none':
        _ = ((lb := look.letterbox), (frames := ((i, apply_letterbox(f, lb)) for i, f in frames)))
    return frames
MAX_ENHANCE_BYTES = 512 * 1024 * 1024
def _enhance__validate_safe_url(endpoint: str, label: str='enhance') -> tuple[str, bool]:
    return validate_service_url(endpoint, label=label)
def _write_verified_video(data: bytes, dest: Path) -> Path:
    out, _ = atomic_write_verified_media(data, dest, label='enhance', max_bytes=MAX_ENHANCE_BYTES, default_suffix='.mp4')
    return out
class _HTTPEnhanceAdapter(HTTPVideoWorkerBase):
    provider_id: str = 'enhance'
    model_key: str = 'unknown'
    route_path: str = '/v1/enhance'
    max_bytes = MAX_ENHANCE_BYTES
    def rights(self) -> dict[str, str]:
        return ((lic := model_license(self.model_key)), {'tier': lic.tier, 'commercial_use': lic.commercial_use, 'license_id': lic.license_id, 'caveat': lic.note})[-1]
    def _post_clip(self, source: Path, dest: Path, params: dict[str, Any], *, require_same_frames: bool=False) -> dict[str, Any]:
        src, src_sha, video_b64 = self._read_video_b64(source)
        _ = ((src_info := probe(src)), (raw := self._post_video_payload({**params, 'provider': self.provider_id, 'source_sha256': src_sha, 'video_base64': video_b64},
          json_b64_keys=('video_base64', 'output_base64'))), (out := _write_verified_video(raw, dest)), (info := probe(out)))
        if require_same_frames and int(info['frames']) < int(src_info['frames']):
            out.unlink(missing_ok=True)
            raise BackendError(f'{self.provider_id}: upscaled clip dropped frames (got ' + f"{info['frames']}, source had {src_info['frames']})")
        return {'provider': self.provider_id, 'path': str(out), 'sha256': sha256_file(out), 'width': int(info['width']), 'height': int(info['height']), 'fps': info['fps'],
          'frames': int(info['frames']), 'rights': self.rights(), 'status': 'HOLD'}
class _HTTPScaleAdapter(_HTTPEnhanceAdapter):
    def upscale(self, source: Path, dest: Path, *, scale: int=2) -> dict[str, Any]:
        if scale not in (1, 2, 4):
            raise ValueError(f'{self.provider_id}: unsupported scale {scale!r}, choose 1, 2 or 4')
        return self._post_clip(source, dest, {'scale': scale}, require_same_frames=True)
class SeedVR2UpscaleAdapter(_HTTPScaleAdapter):
    provider_id, model_key, route_path = ('seedvr2', 'seedvr2', '/v1/upscale/seedvr2')
class RealESRGANUpscaleAdapter(_HTTPScaleAdapter):
    provider_id, model_key, route_path = ('realesrgan', 'realesrgan', '/v1/upscale/realesrgan')
class PracticalRIFEAdapter(_HTTPEnhanceAdapter):
    provider_id, model_key, route_path = ('practical_rife', 'practical_rife', '/v1/vfi/practical-rife')
    def interpolate(self, source: Path, dest: Path, *, target_fps: int) -> dict[str, Any]:
        if not 24 <= target_fps <= 60:
            raise ValueError(f'practical_rife: target_fps must be within [24, 60], got {target_fps}')
        return self._post_clip(source, dest, {'target_fps': target_fps})
def enhance_shot_clip(source: Path, dest: Path, *, target_width: int, target_height: int, target_fps: int, target_frames: int, scale: int=1, vfi_fps: int | None=None,
  upscale_adapter: SeedVR2UpscaleAdapter | RealESRGANUpscaleAdapter | None=None, vfi_adapter: PracticalRIFEAdapter | None=None) -> dict[str, Any]:
    if scale not in (1, 2, 4):
        raise ValueError(f'enhance_shot_clip: unsupported scale {scale!r}, choose 1, 2 or 4')
    if target_frames < 1:
        raise ValueError(f'enhance_shot_clip: target_frames must be >= 1, got {target_frames}')
    src, out = (Path(source), Path(dest))
    if not src.is_file() or not is_media(src):
        raise BackendError(f'enhance_shot_clip: invalid source {src.name}')
    out.parent.mkdir(parents=True, exist_ok=True)
    current, steps, temps = (src, [], [])
    try:
        if upscale_adapter is not None and scale > 1:
            _ = ((up_tmp := out.with_name(f'{out.stem}.up.{uuid.uuid4().hex[:6]}.mp4')), temps.append(up_tmp), steps.append(upscale_adapter.upscale(current, up_tmp, scale=scale)),
              (current := up_tmp))
        if vfi_adapter is not None and vfi_fps is not None:
            _ = ((vfi_tmp := out.with_name(f'{out.stem}.vfi.{uuid.uuid4().hex[:6]}.mp4')), temps.append(vfi_tmp), steps.append(vfi_adapter.interpolate(current, vfi_tmp,
              target_fps=vfi_fps)), (current := vfi_tmp))
        _ = ((part := out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix or '.mp4'}")), temps.append(part), conform(current, part, target_width, target_height,
          target_fps, target_frames, in_s=0.0, hold=True), (info := probe(part)))
        if int(info['frames']) != target_frames or info['fps'] != f'{target_fps}/1':
            raise BackendError('enhance_shot_clip: frame conservation broken (got ' + f"{info['frames']}f @ {info['fps']}, expected {target_frames}f @ " + f'{target_fps}/1)')
        return (os.replace(part, out), {'path': str(out), 'sha256': sha256_file(out), 'width': int(info['width']), 'height': int(info['height']), 'fps': info['fps'], 'frames':
          int(info['frames']), 'steps': steps, 'status': 'HOLD'})[-1]
    finally:
        _ = [t.unlink(missing_ok=True) for t in temps]
MAX_MATTE_BYTES = 512 * 1024 * 1024
def _matting__validate_safe_url(endpoint: str, label: str='matting') -> tuple[str, bool]:
    return validate_service_url(endpoint, label=label)
def verify_matte(video_path: Path, matte_path: Path, *, fps: int | None=None) -> dict[str, Any]:
    vp, mp = (Path(video_path), Path(matte_path))
    if not vp.is_file() or not is_media(vp):
        raise BackendError(f'matting: source video invalid or missing: {vp.name}')
    if not mp.is_file() or not is_media(mp):
        raise BackendError(f'matting: matte video invalid or missing: {mp.name}')
    vinfo, minfo = (probe(vp), probe(mp))
    want_fps = f'{fps}/1' if fps is not None else vinfo['fps']
    if minfo['fps'] != want_fps:
        raise BackendError(f"matting: matte fps {minfo['fps']} does not match expected {want_fps}")
    if int(minfo['frames']) < int(vinfo['frames']):
        raise BackendError(f"matting: matte has {minfo['frames']} frames, fewer than clip ({vinfo['frames']})")
    return {'frames': int(minfo['frames']), 'fps': minfo['fps'], 'width': int(minfo['width']), 'height': int(minfo['height']), 'sha256': sha256_file(mp)}
def _write_verified_matte(data: bytes, video_path: Path, dest: Path, *, fps: int | None=None) -> dict[str, Any]:
    _, meta = atomic_write_verified_media(data, dest, label='matting', max_bytes=MAX_MATTE_BYTES, default_suffix='.mp4', verify_fn=lambda p: verify_matte(video_path, p, fps=fps))
    return meta
class _HTTPMatteAdapter(HTTPVideoWorkerBase):
    provider_id: str = 'matting'
    route_path: str = '/matte'
    max_bytes = MAX_MATTE_BYTES
    def __init__(self, endpoint: str, *, api_key_env: str='', timeout_s: float=180.0):
        super().__init__(endpoint, api_key_env=api_key_env, timeout_s=timeout_s)
    def _rights(self) -> dict[str, str]:
        raise NotImplementedError
    def extract_matte(self, video_path: Path, dest: Path, *, fps: int | None=None, subject_prompt: str='foreground main subject', extra_params: dict[str, Any] |
      None=None) -> dict[str, Any]:
        vp, vid_sha, vid_b64 = self._read_video_b64(video_path)
        return ((raw := self._post_video_payload({**(extra_params or {}), 'provider': self.provider_id, 'subject_prompt': subject_prompt, 'video_sha256': vid_sha, 'video_base64':
          vid_b64}, json_b64_keys=('matte_base64', 'output_base64'))), (meta := _write_verified_matte(raw, vp, dest, fps=fps)), (rights := self._rights()), (sidecar := Path(dest)
          .with_suffix('.matte.json')), atomic_write_json(sidecar, {'provider': self.provider_id, 'sha256': meta['sha256'], 'rights': rights, 'status': 'HOLD'}), {'provider':
          self.provider_id, 'path': str(Path(dest)), 'sidecar': str(sidecar), 'rights': rights, 'status': 'HOLD', **meta})[-1]
class SAM2BiRefNetMatteAdapter(_HTTPMatteAdapter):
    provider_id, route_path = ('sam2_birefnet', '/v1/matte/sam2-birefnet')
    def _rights(self) -> dict[str, str]:
        sam, bi = (model_license('sam2'), model_license('birefnet'))
        return {'tier': 'L1', 'commercial_use': 'allowed' if sam.commercial_use == 'allowed' and bi.commercial_use == 'allowed' else 'unknown', 'license_id':
          f'{sam.license_id}+{bi.license_id}', 'caveat': f'{sam.note}; {bi.note}'}
class MatAnyoneMatteAdapter(_HTTPMatteAdapter):
    provider_id, route_path = ('matanyone', '/v1/matte/matanyone')
    def _rights(self) -> dict[str, str]:
        return ((lic := model_license('matanyone')), {'tier': lic.tier, 'commercial_use': lic.commercial_use, 'license_id': lic.license_id, 'caveat': lic.note})[-1]
MAX_VIDEO_BYTES, AUDIO_RATE_48K, AUDIO_RATE_16K, MIN_HEAD_PAD_S, MIN_TAIL_PAD_S, DetectorKind = (512 * 1024 * 1024, 48000, 16000, 0.2, 0.24, Literal['yunet', 'mediapipe',
  'insightface'])
def _read_audio_48k_stereo(path: Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'missing driving audio {p.name}')
    if p.suffix.lower() == '.wav':
        try:
            with wave.open(str(p), 'rb') as w:
                sr, sw, ch = (w.getframerate(), w.getsampwidth(), w.getnchannels())
                if sr == AUDIO_RATE_48K and sw == 2 and (ch in (1, 2)):
                    return (
                        (raw := w.readframes(w.getnframes())),
                        (x := (np.frombuffer(raw, "<i2").reshape(-1, ch).astype(np.float32) / 32768.0)),
                        np.repeat(x, 2, axis=1) if ch == 1 else x,
                    )[-1]
        except (wave.Error, EOFError):
            pass
    raw = run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', str(p), '-map', '0:a:0', '-ac', '2', '-ar', str(AUDIO_RATE_48K), '-f', 'f32le', '-']).stdout
    if not raw:
        raise ValueError(f'driving audio {p.name} decoded to 0 samples')
    return np.frombuffer(raw, '<f4').reshape(-1, 2).copy()
def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int) -> Path:
    _ = ((path := Path(path)), path.parent.mkdir(parents=True, exist_ok=True), (arr := np.asarray(samples, dtype=np.float32)), (ch := (1 if arr.ndim == 1 else arr.shape[1])), (
      pcm := (np.clip(arr, -1.0, 1.0) * 32767.0).astype('<i2')))
    with wave.open(str(path), 'wb') as wf:
        _ = (wf.setnchannels(ch), wf.setsampwidth(2), wf.setframerate(int(sr)), wf.writeframes(pcm.tobytes()))
    return path
def _downsample_48k_to_16k_mono(stereo_48k: np.ndarray) -> np.ndarray:
    mono = stereo_48k.mean(axis=1).astype(np.float64)
    if mono.size == 0:
        return np.zeros(0, dtype=np.float32)
    _ = ((taps := 31), (mid := (taps // 2)), (n := (np.arange(taps, dtype=np.float64) - mid)), (fc := (7200.0 / AUDIO_RATE_48K)), (h := (2.0 * fc * np.sinc(2.0 * fc * n) *
      np.hanning(taps))))
    h /= h.sum()
    return ((filtered := np.convolve(mono, h, mode='same')), filtered[::3].astype(np.float32))[-1]
def pad_audio_to_4n_plus_1(audio_wav: Path | str, out_48k_wav: Path | str, out_16k_wav: Path | str | None=None, *, fps: int=25, head_pad_s: float=MIN_HEAD_PAD_S, tail_pad_s:
  float=MIN_TAIL_PAD_S, max_frames: int=161) -> dict[str, Any]:
    if fps <= 0:
        raise ValueError('fps must be positive')
    if head_pad_s < MIN_HEAD_PAD_S - 1e-09:
        raise ValueError(f'head_pad_s ({head_pad_s}) must be >= {MIN_HEAD_PAD_S:.2f}s to prevent opening mouth pop')
    if tail_pad_s < MIN_TAIL_PAD_S - 1e-09:
        raise ValueError(f'tail_pad_s ({tail_pad_s}) must be >= {MIN_TAIL_PAD_S:.2f}s to prevent closing cut-off')
    if max_frames < 5 or (max_frames - 1) % 4 != 0:
        raise ValueError(f'max_frames ({max_frames}) must be 4n+1 and >= 5')
    _ = ((src_48k := _read_audio_48k_stereo(Path(audio_wav))), (src_s := (len(src_48k) / AUDIO_RATE_48K)), (min_total_s := (src_s + float(head_pad_s) + float(tail_pad_s))), (
      raw_frames := max(5, int(math.ceil(min_total_s * fps)))), (rem := ((raw_frames - 1) % 4)), (target_frames := (raw_frames if rem == 0 else raw_frames + (4 - rem))), (
      target_s := (target_frames / float(fps))), (target_samples := int(round(target_s * AUDIO_RATE_48K))), (head_n := int(round(float(head_pad_s) * AUDIO_RATE_48K))), (
      tail_n := max(0, target_samples - head_n - len(src_48k))), (padded_48k := np.zeros((head_n + len(src_48k) + tail_n, 2), dtype=np.float32)))
    padded_48k[head_n:head_n + len(src_48k)] = src_48k
    _ = ((p48 := _write_pcm16_wav(Path(out_48k_wav), padded_48k, AUDIO_RATE_48K)), (p16 := None))
    if out_16k_wav is not None:
        _ = ((mono_16k := _downsample_48k_to_16k_mono(padded_48k)), (p16 := _write_pcm16_wav(Path(out_16k_wav), mono_16k, AUDIO_RATE_16K)))
    return ((exceeds := (target_frames > max_frames)), (warning := (f'num_frames={target_frames} exceeds max_frames={max_frames}' +
      ' (two-window budget); split dialogue or increase max_frames' if exceeds else '')), {'source_duration_s': round(src_s, 6), 'head_pad_s': round(head_n / AUDIO_RATE_48K, 6),
      'tail_pad_s': round(tail_n / AUDIO_RATE_48K, 6), 'padded_duration_s': round(len(padded_48k) / AUDIO_RATE_48K, 6), 'fps': int(fps), 'num_frames': int(target_frames),
      'max_frames': int(max_frames), 'exceeds_max_frames': exceeds, 'warning': warning, 'wav_48k': str(p48), 'wav_16k_mono': str(p16) if p16 is not None else None,
      'wav_48k_sha256': sha256_file(p48)})[-1]
def require_biometric_consent(provider: str, consent_recorded: bool) -> None:
    if not consent_recorded:
        raise BackendError(f'{provider}' + ': face/likeness lip-sync requires explicit consent_recorded=True (applies to commercial and noncommercial)')
class _BaseLipSyncAdapter:
    name: str = ''
    env_url: str = ''
    env_key: str = ''
    endpoint_path: str = '/v1/lipsync'
    def __init__(self, base_url: str | None=None, *, allow_local_gpu: bool=False):
        _ = (setattr(self, 'base_url', (base_url or os.environ.get(self.env_url, '')).strip()), setattr(self, 'allow_local_gpu', bool(allow_local_gpu)))
    def _rights(self, detector: DetectorKind='yunet') -> dict[str, str]:
        return ((lic := (liveportrait_license(detector) if detector == 'insightface' or self.name == 'liveportrait' else model_license(self.name))), {'commercial_use':
          lic.commercial_use, 'license_id': lic.license_id, 'caveat': f'{lic.note}; likeness_and_voice_consent_recorded'})[-1]
    def animate(self, face_or_video: Path, audio: Path, out: Path, *, consent_recorded: bool=False, detector: DetectorKind='yunet', fps: int=24, max_lag_ms: float=45.0, run_qa:
      bool=True) -> dict[str, Any]:
        require_biometric_consent(self.name, consent_recorded)
        if not self.base_url:
            raise BackendError(f'set {self.env_url} for {self.name}')
        face_p, audio_p = (Path(face_or_video), Path(audio))
        if not face_p.is_file():
            raise FileNotFoundError(f'missing face/source media {face_p.name}')
        if not audio_p.is_file():
            raise FileNotFoundError(f'missing driving audio {audio_p.name}')
        url, _ = validate_service_url(self.base_url, self.endpoint_path, label='lipsync adapter', allow_local_gpu=self.allow_local_gpu)
        raw = post_media_json(url, {'model': self.name, 'detector': detector, 'fps': int(fps), 'face_name': face_p.name, 'face_b64': base64.b64encode(face_p.read_bytes()).decode(
          'ascii'), 'audio_name': audio_p.name, 'audio_b64': base64.b64encode(audio_p.read_bytes()).decode('ascii')}, label='lipsync service',
          accept='video/mp4, application/octet-stream', token_env=self.env_key, timeout=600.0, max_bytes=MAX_VIDEO_BYTES)
        dest, _ = atomic_write_verified_media(raw, Path(out), label=self.name, max_bytes=MAX_VIDEO_BYTES, default_suffix='.mp4')
        return ((qa := (lip_sync_gate.run_gate(dest, max_lag_ms=max_lag_ms) if run_qa else {'verdict': 'SKIPPED'})), {'provider': self.name, 'detector': detector, 'path': str(
          dest), 'sha256': sha256_file(dest), 'consent_recorded': True, 'rights': self._rights(detector), 'lip_sync_gate': qa})[-1]
class EchoMimicAdapter(_BaseLipSyncAdapter):
    name, env_url, env_key = ('echomimic', 'REELFORGE_ECHOMIMIC_URL', 'REELFORGE_ECHOMIMIC_KEY')
class InfiniteTalkAdapter(_BaseLipSyncAdapter):
    name, env_url, env_key = ('infinitetalk', 'REELFORGE_INFINITETALK_URL', 'REELFORGE_INFINITETALK_KEY')
class LivePortraitAdapter(_BaseLipSyncAdapter):
    name, env_url, env_key = ('liveportrait', 'REELFORGE_LIVEPORTRAIT_URL', 'REELFORGE_LIVEPORTRAIT_KEY')
