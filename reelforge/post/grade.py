"""The look of a film: a colour table, then grain. Both work on the finished picture under the text, so contrast is solved on what viewers see.

lut: a built-in name, or a .cube file. FFmpeg never sees your file or its name: it is read here, checked, and written again under a fixed name in
a temporary folder. The built-in tables are computed from the formulas below. A .cube has a licence of its own; provenance.json does not list it.
"""
from __future__ import annotations

import hashlib
import io
import queue
import subprocess
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal

import cv2
import numpy as np
from pydantic import Field, model_validator

from reelforge.backends.base import Quiet
from reelforge.media import _Limit, kill_tree, tool, total_s

MAX_GRAIN = 3.0  # above this, grain would hide a still picture from the static and frozen background checks
MAX_BYTES = 24 * 1024**2
SIZE = 33
BUILT_IN_LUTS = (
    "warm_film",
    "cool_tech",
    "mono",
    "teal_orange",
    "bleach_bypass",
    "pastel_airy",
    "cel_vivid",
    "commercial_clean",
)
BuiltInLut = Literal[
    "warm_film",
    "cool_tech",
    "mono",
    "teal_orange",
    "bleach_bypass",
    "pastel_airy",
    "cel_vivid",
    "commercial_clean",
]
Letterbox = Literal["none", "2.39:1", "1.85:1"]


class Look(Quiet):
    lut: BuiltInLut | Path | None = None  # Path, so the MCP server can keep it inside its folder
    grain: float = Field(default=0.0, ge=0, le=MAX_GRAIN)  # sigma in 8-bit steps at 1080p, less for smaller films
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    letterbox: Letterbox = "none"
    match_cuts: bool = False
    NEW: ClassVar[frozenset[str]] = frozenset({"letterbox", "match_cuts"})

    @model_validator(mode="after")
    def _suffix(self):
        if isinstance(self.lut, Path) and self.lut.suffix.lower() != ".cube":
            raise ValueError(f"unknown lut {self.lut.name}: give {', '.join(BUILT_IN_LUTS)} or a .cube file")
        return self

    def errors(self) -> list[str]:
        if not isinstance(self.lut, Path):
            return []
        try:
            read_cube(self.lut)
        except (OSError, ValueError) as e:
            return [f"lut {self.lut.name}: {e}" if self.lut.is_file() else f"missing lut {self.lut.name}"]
        return []


@lru_cache(maxsize=16)
def _read_cube_cached(resolved: str, size: int, mtime_ns: int) -> np.ndarray:
    path = Path(resolved)
    if size > MAX_BYTES:
        raise ValueError("the file is too large")
    n, rows = 0, []
    for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        x = line.split("#")[0].split()
        if not x or x[0] == "TITLE":
            continue
        try:
            if x[0] == "LUT_3D_SIZE" and not n and len(x) == 2:
                n = int(x[1])
                if not 2 <= n <= 65:
                    raise ValueError
            elif x[0] in ("DOMAIN_MIN", "DOMAIN_MAX") and list(map(float, x[1:])) == [float(x[0] == "DOMAIN_MAX")] * 3:
                continue
            elif n and len(x) == 3 and len(rows) < n**3:
                rows.append([float(v) for v in x])
            else:
                raise ValueError
        except ValueError:
            raise ValueError(f"line {number} is not part of a 3D table of size 2 to 65 with a domain of 0 to 1") from None
    if not n or len(rows) != n**3:
        raise ValueError(f"{len(rows)} rows, expected {n**3 if n else 'LUT_3D_SIZE first'}")
    table = np.array(rows)
    if not np.isfinite(table).all() or table.min() < -0.01 or table.max() > 1.01:
        raise ValueError("values outside 0 to 1")
    out = table.clip(0, 1)
    out.setflags(write=False)
    return out


def read_cube(path: Path) -> np.ndarray:
    """The table as (n^3, 3), red fastest. Only the plain form is read: one 3D table with inputs and outputs from 0 to 1."""
    st = path.stat()
    return _read_cube_cached(str(path.resolve()), st.st_size, st.st_mtime_ns).copy()


@lru_cache(maxsize=16)
def _built_in_cached(name: str) -> np.ndarray:
    b, g, r = np.meshgrid(*[np.linspace(0, 1, SIZE)] * 3, indexing="ij")
    x = np.stack([r, g, b], axis=-1).reshape(-1, 3)
    y = (x @ [0.2126, 0.7152, 0.0722])[:, None]
    if name == "mono":
        out = np.repeat(y * y * (3 - 2 * y) * 0.5 + y * 0.5, 3, axis=1)
    elif name in ("warm_film", "cool_tech"):
        curve = 0.65 * x + 0.35 * x * x * (3 - 2 * x)  # a mild S
        low, high = {"warm_film": ([-0.01, 0.01, 0.03], [0.05, 0.015, -0.05]), "cool_tech": ([-0.02, 0.005, 0.035], [-0.03, 0.01, 0.03])}[name]
        out = (curve + (1 - y) ** 2 * y * 4 * np.array(low) + y * np.array(high)).clip(0, 1)
    else:
        s_curve = x * x * (3 - 2 * x)
        if name == "teal_orange":
            curve = 0.60 * x + 0.40 * s_curve
            sat = y + 1.08 * (curve - y)
            out = (sat + (1 - y) ** 2 * y * 4 * np.array([-0.045, 0.02, 0.055]) + y * np.array([0.06, 0.015, -0.06])).clip(0, 1)
        elif name == "bleach_bypass":
            desat = 0.55 * x + 0.45 * y
            s_desat = desat * desat * (3 - 2 * desat)
            out = (0.35 * desat + 0.65 * s_desat + (1 - y) ** 2 * y * 4 * np.array([-0.015, 0.0, 0.02])).clip(0, 1)
        elif name == "pastel_airy":
            lifted = 0.05 + 0.93 * x
            soft = 0.82 * lifted + 0.18 * (0.05 + 0.93 * y)
            out = (soft + y * np.array([0.02, 0.015, 0.005])).clip(0, 1)
        elif name == "cel_vivid":
            vivid = (y + 1.25 * (x - y)).clip(0, 1)
            s_vivid = vivid * vivid * (3 - 2 * vivid)
            out = (0.75 * vivid + 0.25 * s_vivid + y * np.array([0.015, 0.01, 0.01])).clip(0, 1)
        elif name == "commercial_clean":
            curve = 0.80 * x + 0.20 * s_curve
            clean = y + 1.08 * (curve - y)
            out = (clean + y * np.array([0.01, 0.01, 0.01])).clip(0, 1)
        else:
            raise ValueError(f"unknown built-in lut {name!r}")
    out.setflags(write=False)
    return out


def built_in(name: str) -> np.ndarray:
    return _built_in_cached(name).copy()


def active_window(width: int, height: int, letterbox: str) -> tuple[int, int]:
    """Return (y0, y1) vertical slice of the active image inside deterministic letterbox bars."""
    ratios = {"2.39:1": 2.39, "1.85:1": 1.85}
    ratio = ratios.get(letterbox)
    if not ratio or width <= 0 or height <= 0:
        return 0, height
    active_h = max(2, min(height, int(round(width / ratio))))
    if active_h >= height:
        return 0, height
    bar = (height - active_h) // 2
    return bar, height - bar


def apply_letterbox(frame: np.ndarray, letterbox: str) -> np.ndarray:
    """Paint deterministic black letterbox bars when letterbox != 'none'."""
    if letterbox == "none":
        return frame
    h, w = frame.shape[:2]
    y0, y1 = active_window(w, h, letterbox)
    if y0 == 0 and y1 == h:
        return frame
    out = frame.copy()
    out[:y0] = 0
    out[y1:] = 0
    return out


def match_cut_gains(ref_bgr: np.ndarray, cur_bgr: np.ndarray) -> tuple[float, float, float]:
    """Compute bounded +-12% YCrCb luma/chroma matching gains from ref_bgr to cur_bgr."""
    ref_ycc = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    cur_ycc = cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    gains: list[float] = []
    for ch in range(3):
        r_m = max(1.0, float(ref_ycc[..., ch].mean()))
        c_m = max(1.0, float(cur_ycc[..., ch].mean()))
        gains.append(float(np.clip(r_m / c_m, 0.88, 1.12)))
    return gains[0], gains[1], gains[2]


def apply_cut_gains(frame_bgr: np.ndarray, gains: tuple[float, float, float]) -> np.ndarray:
    """Apply bounded YCrCb luma/chroma gains to a BGR uint8 frame."""
    if gains == (1.0, 1.0, 1.0):
        return frame_bgr
    ycc = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    ycc[..., 0] = np.clip(ycc[..., 0] * gains[0], 0.0, 255.0)
    ycc[..., 1] = np.clip(ycc[..., 1] * gains[1], 0.0, 255.0)
    ycc[..., 2] = np.clip(ycc[..., 2] * gains[2], 0.0, 255.0)
    return cv2.cvtColor(np.rint(ycc).astype(np.uint8), cv2.COLOR_YCrCb2BGR)


def _match_cuts_stream(
    frames: Iterator[tuple[int, np.ndarray]],
    cut_starts: frozenset[int] | set[int] | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    """Bounded +-12% cross-cut luma/chroma matching, constant per cut so intra-shot motion never flickers."""
    ref_frame: np.ndarray | None = None
    prev_frame: np.ndarray | None = None
    gains: tuple[float, float, float] = (1.0, 1.0, 1.0)
    for i, f in frames:
        if ref_frame is None:
            ref_frame = f.copy()
            gains = (1.0, 1.0, 1.0)
        elif cut_starts is not None:
            if i in cut_starts:
                gains = match_cut_gains(ref_frame, f)
        elif prev_frame is not None and float(np.abs(f.astype(np.int16) - prev_frame).mean()) > 25.0:
            gains = match_cut_gains(ref_frame, f)
        prev_frame = f
        yield i, apply_cut_gains(f, gains)


_CUBE_CACHE_LOCK = threading.Lock()
_CUBE_BYTES_CACHE: OrderedDict[tuple[tuple[int, ...], bytes], bytes] = OrderedDict()


def _cube_bytes(table: np.ndarray) -> bytes:
    """Serialize 3D LUT table to bit-exact ASCII .cube bytes with bounded in-memory LRU caching."""
    arr = np.ascontiguousarray(table, dtype=np.float64)
    key = (arr.shape, hashlib.blake2b(arr.tobytes(), digest_size=16).digest())
    with _CUBE_CACHE_LOCK:
        if (cached := _CUBE_BYTES_CACHE.get(key)) is not None:
            _CUBE_BYTES_CACHE.move_to_end(key)
            return cached
    buf = io.BytesIO()
    buf.write(f"LUT_3D_SIZE {round(len(arr) ** (1 / 3))}\n".encode("ascii"))
    np.savetxt(buf, arr, fmt="%.6f")
    data = buf.getvalue()
    with _CUBE_CACHE_LOCK:
        _CUBE_BYTES_CACHE[key] = data
        _CUBE_BYTES_CACHE.move_to_end(key)
        while len(_CUBE_BYTES_CACHE) > 16:
            _CUBE_BYTES_CACHE.popitem(last=False)
    return data


def _through(table: np.ndarray, frames: Iterator[tuple[int, np.ndarray]], width: int, height: int) -> Iterator[tuple[int, np.ndarray]]:
    """FFmpeg lut3d as a filter between two pipes. A thread feeds it, because it holds frames back before it answers."""
    ffmpeg = tool("ffmpeg")
    ffmpeg = str(Path(ffmpeg).resolve()) if Path(ffmpeg).is_file() else ffmpeg
    size, numbers, trouble = width * height * 3, queue.SimpleQueue(), []
    cube_data = _cube_bytes(table)
    with tempfile.TemporaryDirectory() as folder:
        (Path(folder) / "look.cube").write_bytes(cube_data)
        p = subprocess.Popen([ffmpeg, "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-i", "-", "-vf", "lut3d=file=look.cube:interp=tetrahedral",
                              "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, cwd=folder)

        def feed():
            try:
                for i, f in frames:
                    p.stdin.write(f.tobytes())
                    numbers.put(i)
            except OSError:
                pass  # FFmpeg ended, or nobody reads any more
            except BaseException as e:  # raised again below, in the thread that reads
                trouble.append(e)
            finally:
                frames.close()
                try:
                    p.stdin.close()
                except OSError:
                    pass

        feeder, limit = threading.Thread(target=feed, daemon=True), _Limit(p)
        feeder.start()

        def read() -> bytes:
            with limit.within(total_s()):  # the long limit, because the wait includes the source of the frames, which has a shorter one of its own
                return p.stdout.read(size)

        try:
            while len(buf := read()) == size:
                yield numbers.get(), np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            feeder.join()
            if trouble:
                raise trouble[0]
            if limit.hit:
                raise RuntimeError(f"ffmpeg lut3d gave no more frames for {limit.hit:g} s") from limit.cause()
            if buf or p.wait() or not numbers.empty():
                raise RuntimeError("ffmpeg lut3d ended early")
        finally:
            kill_tree(p)
            p.stdout.close()
            p.wait()
            feeder.join()
            limit.cancel()


def sigma(strength: float, width: int, height: int) -> float:
    """A smaller film is scaled down less for viewing and for the gates, so the same grain would show more in it."""
    return strength * min(1.0, min(width, height) / 1080)


_TILE = 512


@lru_cache(maxsize=8)
def _grain_mother(seed: int, sig_key: float) -> tuple[np.ndarray, np.ndarray]:
    """512x512 int16 zero-mean high-pass mother tile split into uint8 (pos, neg) for AVX2 saturating add/sub."""
    raw = np.random.default_rng(seed).standard_normal((_TILE, _TILE), np.float32) * np.float32(sig_key)
    hp = np.rint(raw - cv2.blur(raw, (3, 3), borderType=cv2.BORDER_WRAP)).astype(np.int16)
    pos = np.repeat(np.clip(hp, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    neg = np.repeat(np.clip(-hp, 0, 255).astype(np.uint8)[..., None], 3, axis=2)
    return pos, neg


@lru_cache(maxsize=8)
def _grain_strips(seed: int, sig_key: float, width: int, flip: int) -> tuple[np.ndarray, np.ndarray]:
    """Full-width horizontal strip (512, width + 512, 3) uint8 so 4K grain needs only 5 contiguous SIMD calls."""
    pos, neg = _grain_mother(seed, sig_key)
    if flip == 1:
        pos, neg = pos[::-1], neg[::-1]
    elif flip == 2:
        pos, neg = pos[:, ::-1], neg[:, ::-1]
    elif flip == 3:
        pos, neg = pos[::-1, ::-1], neg[::-1, ::-1]
    reps = (width + _TILE) // _TILE + 1
    pw = np.ascontiguousarray(np.tile(pos, (1, reps, 1))[:, :width + _TILE])
    nw = np.ascontiguousarray(np.tile(neg, (1, reps, 1))[:, :width + _TILE])
    return pw, nw


def grain(frame: np.ndarray, look: Look, index: int, *, out: np.ndarray | None = None) -> np.ndarray:
    """The same seed and master frame give the same grain, in every pass of the solver and in the film."""
    h, w = frame.shape[:2]
    sig = sigma(look.grain, w, h)
    if sig <= 0:
        if out is not None and out.shape == frame.shape and out.dtype == frame.dtype:
            np.copyto(out, frame)
            return out
        return frame.copy()
    # fine grain only: cached 512x512 zero-mean high-pass mother tile cancels out when the gates shrink the picture
    rng = np.random.default_rng([look.seed, index])
    dy, dx, flip = int(rng.integers(0, _TILE)), int(rng.integers(0, _TILE)), int(rng.integers(0, 4))
    pw, nw = _grain_strips(look.seed, round(sig, 6), w, flip)
    dst_full = out if (out is not None and out.shape == frame.shape and out.dtype == frame.dtype) else np.empty_like(frame)
    y, ty = 0, dy
    while y < h:
        bh = min(h - y, _TILE - ty)
        dst = dst_full[y:y + bh]
        cv2.add(frame[y:y + bh], pw[ty:ty + bh, dx:dx + w], dst=dst)
        cv2.subtract(dst, nw[ty:ty + bh, dx:dx + w], dst=dst)
        y += bh
        ty = 0
    return dst_full


def graded(
    look: Look | None,
    frames: Iterator[tuple[int, np.ndarray]],
    width: int,
    height: int,
    *,
    cut_starts: frozenset[int] | set[int] | None = None,
) -> Iterator[tuple[int, np.ndarray]]:
    if look and look.lut:
        frames = _through(read_cube(look.lut) if isinstance(look.lut, Path) else built_in(look.lut), frames, width, height)
    if look and look.match_cuts:
        frames = _match_cuts_stream(frames, cut_starts=cut_starts)
    if look and look.grain:
        frames = ((i, grain(f, look, i)) for i, f in frames)
    if look and look.letterbox != "none":
        lb = look.letterbox
        frames = ((i, apply_letterbox(f, lb)) for i, f in frames)
    return frames
