"""Frame-by-frame technical gate: format, static runs, frozen backgrounds, black and duplicate frames, flashes, loudness, mono downmix, comparison.

  python -m reelforge.qa.vqa_gate VIDEO [--ref REFERENCE] [--timeline TIMELINE.json] [--json]

--ref is for the same film in another file: before and after an encode, or an old and a new render. It compares every
frame (SSIM, PSNR, spots, brightness, flicker) and the level, delay, length and content of the sound. The limits for brightness, flicker and sound are
uncalibrated starting points. A reference without sound is a warning, because then the sound was not compared.

With a timeline, still pictures inside cuts marked "camera": "locked" (tripod, slides) are warnings. Everywhere else they fail the film.

A PASS covers measurable defects only. It does not replace watching the film at 100% size.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field

from reelforge.backends.base import Strict
from reelforge.media import _times, audio_seconds, decode, kill_tree, probe, run, tool
from reelforge.post.grade import active_window

from . import flash_gate
from .stream_bus import (
    CHUNK_SIZE,
    OVERLAP,
    DuplicateTracker,
    FrozenBgTracker,
    StaticRunTracker,
    build_card_masks,
    filter_cadence_duplicates,
    iter_chunks,
)

SMALL = (180, 320)  # short side, long side of the analysis size
RATE = 48000  # of the sound comparison


class Thresholds(Strict):
    """Starting points, not calibrated against human ratings. Tune them on your own footage."""
    width: int = 1080
    height: int = 1920
    fps: int = 24
    total_frames: int | None = None
    max_static_s: float = Field(default=1.0, gt=0)
    static_mad: float = 0.6       # mean gray difference to the first frame of the run
    max_frozen_bg_s: float = Field(default=1.0, ge=0)  # 0 turns the check off
    frozen_bg_mad: float = 0.8
    pulse_frames: int = Field(default=4, ge=0)
    black_mean: float = 20
    black_p99: float = 40         # both must be dark, so low-key scenes are not flagged
    dup_mad: float = 0.02
    dup_ratio: float = 0.05       # a frame that moves less than 5% of its neighbours is a stuck frame
    max_duplicates: int = 0
    lufs: tuple[float, float] = (-16.0, -13.0)
    max_true_peak: float = -1.0
    max_mono_loss_lu: float = 4.5  # lost when a phone sums the channels; unrelated channels lose 3, cancelling ones far more
    min_ssim: float = 0.95
    min_psnr: float = 35.0
    # against a reference
    max_tile_shift: float = 12.0         # mean gray of a tile of 16x16; a small spot hardly moves SSIM and PSNR of a whole frame
    max_luma_shift: float = 1.5          # mean gray of a frame, 0 to 255
    max_flicker: float = 1.0             # change of that difference from one frame to the next
    max_gain_db: float = 0.1
    max_delay_ms: float = 10.0           # sound against picture
    max_audio_length_diff_s: float = 0.05
    max_window_error_db: float = -10.0   # what is left of half a second when level and delay are taken out; 0: a different sound


def static_runs(gray: np.ndarray, limit: int, mad: float) -> list[tuple[int, int]]:
    """Inclusive runs longer than `limit` frames. Comparing with the run's first frame ignores noise and catches slow drift as motion."""
    out, start = [], 0
    for i in range(1, len(gray) + 1):
        if i == len(gray) or np.abs(gray[i].astype(np.int16) - gray[start]).mean() > mad:
            if i - start > limit:
                out.append((start, i - 1))
            start = i
    return out


def locked_spans(timeline) -> list[tuple[int, int]]:
    """Inclusive frame ranges of the cuts of a Timeline whose camera is locked."""
    return [(c.first, c.last) for c in timeline.cuts if c.camera == "locked"] if timeline else []


def plate_2d_spans(timeline) -> list[tuple[int, int]]:
    """Inclusive frame ranges of cuts whose camera is '2d_plate' (static 2D background plate with moving subject)."""
    return [(c.first, c.last) for c in timeline.cuts if c.camera == "2d_plate"] if timeline else []


def cadence_spans(timeline) -> list[tuple[int, int, int]]:
    """(first, last, cadence) spans for all cuts in a Timeline."""
    return [(c.first, c.last, getattr(c, "cadence", 1)) for c in timeline.cuts] if timeline else []


def stepped_ramp_spans(timeline) -> list[tuple[int, int]]:
    """Inclusive frame ranges of cuts using SpeedRampSpec(shutter_blend=False) where deliberate frame holds occur."""
    return [
        (c.first, c.last)
        for c in timeline.cuts
        if getattr(c, "speed_ramp", None) is not None and not c.speed_ramp.shutter_blend
    ] if timeline else []


def active_crop_bounds(width: int, height: int, timeline) -> tuple[int, int] | None:
    """Return (y0, y1) active-window crop bounds when timeline.look.letterbox is 2.39:1 or 1.85:1, else None."""
    lb = timeline.look.letterbox if (timeline and getattr(timeline, "look", None)) else "none"
    if lb not in ("2.39:1", "1.85:1"):
        return None
    y0, y1 = active_window(width, height, lb)
    if y0 <= 0 and y1 >= height:
        return None
    pad = 2 if (y1 - y0 > 12) else 0
    return y0 + pad, y1 - pad


def split_by_camera(runs: list[tuple[int, int]], locked: list[tuple[int, int]], limit: int) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """(defects, warnings). A run is a defect when more than `limit` frames of it lie outside locked shots."""
    out: tuple[list, list] = ([], [])
    for a, b in runs:
        inside = sum(max(0, min(b, y) - max(a, x) + 1) for x, y in locked)
        out[b - a + 1 - inside <= limit].append((a, b))
    return out


def background_change(gray: np.ndarray, anchor: np.ndarray, tiles: np.ndarray, mad: float) -> float:
    """Share of background tiles that differ from the anchor frame."""
    d = cv2.resize(cv2.absdiff(gray, anchor).astype(np.float32), tiles.shape[::-1], interpolation=cv2.INTER_AREA)
    return float((d[tiles] > mad).mean())


def background_tiles(frame: np.ndarray, grid: tuple[int, int] = (32, 18)) -> np.ndarray:
    """Tiles of the outer 11% of the short side that have texture. Flat tiles are left out: an empty wall looks the same frozen or live."""
    grid = grid if frame.shape[0] >= frame.shape[1] else grid[::-1]
    f = frame.astype(np.float32)
    mean, square = (cv2.resize(x, grid[::-1], interpolation=cv2.INTER_AREA) for x in (f, f * f))
    ring = np.ones(grid, bool)
    ring[2:-2, 2:-2] = False
    return ring & (square - mean * mean > 4)


def detect_frozen_background(gray: np.ndarray, limit: int, mad: float = 0.8, pulse_frames: int = 4, subject: float = 0.35) -> list[tuple[int, int]]:
    """Inclusive runs longer than `limit` frames in which the border of the picture is a still image, whatever the subject does.

    static_runs() misses this defect because a moving subject changes the frame mean. H.264 re-encodes a still background every few
    frames, so it jumps and then returns to the same picture. A jump of up to `pulse_frames` frames that returns to the run's first
    frame therefore stays inside the run; real motion does not return. subject: share of the border that
    may change because the subject or its light reaches it. Frames with too little border texture are not judged."""
    out, start, n = [], 0, len(gray)
    while start < n:
        tiles = background_tiles(gray[start])
        last, i = start, start + 1
        if tiles.sum() >= 26:
            while i < n and i - last <= pulse_frames + 1:
                if background_change(gray[i], gray[start], tiles, mad) <= subject:
                    last = i
                i += 1
        if last - start + 1 > limit:
            out.append((start, last))
        start = last + 1
    return out


def _p99_lt(frame: np.ndarray, limit: float) -> bool:
    """Bit-exact check for np.percentile(frame, 99) < limit in O(N) using 256-bin histogram for uint8."""
    n = frame.size
    if n == 0:
        return True
    idx_f = 0.99 * (n - 1)
    lo = int(idx_f)
    hi = min(lo + 1, n - 1)
    if frame.dtype == np.uint8:
        counts = np.bincount(frame.ravel(), minlength=256)
        cs = np.cumsum(counts)
        v_lo = int(np.searchsorted(cs, lo + 1))
        v_hi = int(np.searchsorted(cs, hi + 1))
        return v_lo + (v_hi - v_lo) * (idx_f - lo) < limit
    part = np.partition(frame.ravel(), (lo, hi))
    return float(part[lo]) + (float(part[hi]) - float(part[lo])) * (idx_f - lo) < limit


def black_frames(gray: np.ndarray, mean: float, p99: float) -> list[int]:
    if len(gray) == 0:
        return []
    if isinstance(gray, np.ndarray) and gray.ndim == 3:
        cand = np.flatnonzero(gray.mean(axis=(1, 2)) < mean)
        return [int(i) for i in cand if _p99_lt(gray[int(i)], p99)]
    return [i for i, f in enumerate(gray) if f.mean() < mean and _p99_lt(f, p99)]


def duplicate_frames(gray: np.ndarray, mad: float, ratio: float, *, cadence: int = 1) -> list[int]:
    if len(gray) < 2:
        return []
    d = np.array([np.abs(b.astype(np.int16) - a).mean() for a, b in zip(gray, gray[1:])])
    near = np.minimum(np.r_[d[1:], d[-1:]], np.r_[d[:1], d[:-1]])
    raw = [int(i) + 1 for i in np.flatnonzero((d < mad) | (d < ratio * near))]
    return filter_cadence_duplicates(raw, [(0, len(gray) - 1, cadence)]) if cadence > 1 else raw


def _parse_ebur128_summary(block: str) -> dict[str, float]:
    return {
        "lufs": float(re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", block)[1]),
        "true_peak": float(re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", block)[1]),
    }


def loudness(video, *, mono: bool = False) -> dict[str, float]:
    """EBU R128 integrated loudness and true peak. mono=True measures the average of all channels."""
    n = probe(video)["channels"]
    pan = f"pan=mono|c0={'+'.join(f'{1 / n:.6f}*c{i}' for i in range(n))}," if mono else ""
    log = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video), "-map", "0:a:0", "-af", f"{pan}ebur128=peak=true:framelog=quiet",
               "-f", "null", "-"]).stderr.decode("utf-8", "replace")
    return _parse_ebur128_summary(log[log.rfind("Summary:"):])


def _loudness_both(video, channels: int) -> tuple[dict[str, float], dict[str, float]]:
    """Measure stereo + mono EBU R128 in a single FFmpeg asplit pass (2x faster, bit-exact)."""
    pan = f"pan=mono|c0={'+'.join(f'{1 / channels:.6f}*c{i}' for i in range(channels))}"
    graph = f"[0:a:0]asplit=2[st][mo];[st]ebur128=peak=true:framelog=quiet[o1];[mo]{pan},ebur128=peak=true:framelog=quiet[o2]"
    log = run([
        tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video),
        "-filter_complex", graph, "-map", "[o1]", "-map", "[o2]", "-f", "null", "-",
    ]).stderr.decode("utf-8", "replace")
    # Match filter node index from "[Parsed_ebur128_<idx> @ ...]" so teardown order never swaps stereo/mono.
    by_idx: dict[int, dict[str, float]] = {}
    for m in re.finditer(r"\[Parsed_ebur128_(\d+)\s+@[^\]]+\]\s*Summary:.*?Peak:\s+(?:-?[\d.]+|-inf) dBFS", log, re.S):
        by_idx[int(m.group(1))] = _parse_ebur128_summary(m.group(0))
    if len(by_idx) >= 2:
        ordered = [by_idx[k] for k in sorted(by_idx)]
        return ordered[0], ordered[1]
    return loudness(video), loudness(video, mono=True)


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    """Mean SSIM of two uint8 gray images: Gaussian window, sigma 1.5, as in Wang et al. 2004 (float32 fast path)."""
    x, y = a.astype(np.float32), b.astype(np.float32)
    g = lambda im: cv2.GaussianBlur(im, (11, 11), 1.5)  # noqa: E731
    mx, my = g(x), g(y)
    vx, vy, cov = g(x * x) - mx * mx, g(y * y) - my * my, g(x * y) - mx * my
    c1, c2 = np.float32((0.01 * 255) ** 2), np.float32((0.03 * 255) ** 2)
    s = ((2.0 * mx * my + c1) * (2.0 * cov + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))
    return float(s[5:-5, 5:-5].mean(dtype=np.float64))


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = np.mean((a.astype(np.float64) - b) ** 2)
    return 100.0 if mse == 0 else float(min(100.0, 10 * np.log10(255**2 / mse)))


def _sound(video, channels: int, copyts: bool, *, start_s: float = 0.0, duration_s: float | None = None) -> np.ndarray:
    """Samples by channels, with silence where the stream starts after time 0. Bounded by duration_s when given."""
    cmd = [tool("ffmpeg"), "-v", "error", "-nostdin"]
    if start_s > 0:
        cmd += ["-ss", f"{start_s:.6f}"]
    elif copyts:
        cmd += ["-copyts"]
    cmd += ["-i", str(video), "-map", "0:a:0"]
    if start_s == 0:
        cmd += ["-af", f"aresample={RATE}:async=1:first_pts=0"]
    else:
        cmd += ["-ar", str(RATE)]
    if duration_s is not None:
        cmd += ["-t", f"{duration_s:.6f}"]
    cmd += ["-ac", str(channels), "-f", "f32le", "-"]
    raw = run(cmd).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, channels)


def _sound_stream(video, channels: int, copyts: bool, *, chunk_samples: int = RATE * 10):
    """Yield aligned float32 audio chunks of shape (N, channels) via FFmpeg pipe without buffering the whole file."""
    cmd = [tool("ffmpeg"), "-v", "error", "-nostdin", *(["-copyts"] if copyts else []), "-i", str(video), "-map", "0:a:0",
           "-af", f"aresample={RATE}:async=1:first_pts=0", "-ac", str(channels), "-f", "f32le", "-"]
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = channels * 4
    want = chunk_samples * frame_bytes
    rem = b""
    try:
        while True:
            buf = p.stdout.read(want)
            if not buf:
                break
            data = rem + buf
            usable = (len(data) // frame_bytes) * frame_bytes
            rem = data[usable:]
            if usable:
                yield np.frombuffer(data[:usable], "<f4").reshape(-1, channels)
    finally:
        p.stdout.close()
        kill_tree(p)
        p.wait()


def sound_delay(a: np.ndarray, b: np.ndarray, reach: int) -> int:
    """By how many samples b is late, at most `reach`. Each lag is judged by its own overlap, so a steady tone that starts late is found as well."""
    n = min(len(a), len(b))
    if n < 2:
        return 0
    reach = min(reach, n // 2)
    a, b, size = a[:n].astype(np.float64), b[:n].astype(np.float64), 1 << (n + reach).bit_length()
    product = sum(np.fft.irfft(np.conj(np.fft.rfft(a[:, c], size)) * np.fft.rfft(b[:, c], size), size) for c in range(a.shape[1]))
    lags = np.arange(-reach, reach + 1)
    ea, eb = (np.r_[0, np.cumsum((x ** 2).sum(1))] for x in (a, b))
    late, early = np.maximum(lags, 0), np.maximum(-lags, 0)
    energy = (ea[n - late] - ea[early]) * (eb[n - early] - eb[late])
    if energy.max() <= 1e-12:  # one of them is silent
        return 0
    score = product[lags] / np.sqrt(np.maximum(energy, energy.max() * 1e-6))
    if score[reach] > score.max() - 1e-3:
        return 0
    return int(min(lags[score > score.max() - 1e-5], key=abs))  # a steady tone also fits itself one wave later


def tile_shift(a: np.ndarray, b: np.ndarray) -> float:
    d = b.astype(np.float32) - a
    return float(np.abs(cv2.resize(d, (max(1, d.shape[1] // 16), max(1, d.shape[0] // 16)), interpolation=cv2.INTER_AREA)).max())


def compare_sound(reference, video, channels: int) -> dict:
    """Bounded-RAM audio comparison: front/mid/back 30 s windows for sound_delay + streaming chunked window error."""
    at = [_times(str(p), (st := Path(p).stat()).st_size, st.st_mtime_ns) for p in (reference, video)]
    known = all(at)
    # Measure delay over front/mid/back 30 s windows (avoids multi-GB FFT on long-form films)
    dur_s = min(audio_seconds(reference), audio_seconds(video))
    win_s = 30.0
    starts = [0.0]
    if dur_s > 75.0:
        starts += [max(0.0, dur_s / 2.0 - win_s / 2.0), max(0.0, dur_s - win_s)]
    lags = []
    for s0 in starts:
        wa = _sound(reference, channels, known and s0 == 0.0, start_s=s0, duration_s=win_s)
        wb = _sound(video, channels, known and s0 == 0.0, start_s=s0, duration_s=win_s)
        lags.append(sound_delay(wa, wb, 2 * RATE))
    late = int(round(float(np.median(lags)))) if len(lags) > 1 else lags[0]
    picture = at[1][0] - at[0][0] if known else 0.0

    # Stream both audio tracks in chunks to compute exact gain and per-half-second window errors in O(duration) scalars
    win_n = RATE // 2
    it_a = _sound_stream(reference, channels, known)
    it_b = _sound_stream(video, channels, known)
    skip_a, skip_b = max(0, -late), max(0, late)
    len_a = len_b = 0
    buf_a = np.empty((0, channels), np.float32)
    buf_b = np.empty((0, channels), np.float32)
    done_a = done_b = False

    def pull(it, buf, skip_rem, total_len, done):
        while not done and len(buf) < win_n:
            try:
                chunk = next(it)
            except StopIteration:
                done = True
                break
            total_len += len(chunk)
            if skip_rem > 0:
                drop = min(skip_rem, len(chunk))
                skip_rem -= drop
                chunk = chunk[drop:]
            if len(chunk):
                buf = np.concatenate([buf, chunk], axis=0) if len(buf) else chunk
        return buf, skip_rem, total_len, done

    sum_x2 = sum_y2 = 0.0
    n_aligned = 0
    windows: list[tuple[int, float, float, float, int]] = []
    try:
        while True:
            buf_a, skip_a, len_a, done_a = pull(it_a, buf_a, skip_a, len_a, done_a)
            buf_b, skip_b, len_b, done_b = pull(it_b, buf_b, skip_b, len_b, done_b)
            take = min(len(buf_a), len(buf_b))
            if take == 0:
                break
            pos = 0
            while pos < take:
                step = min(win_n, take - pos)
                u = buf_a[pos:pos + step].astype(np.float64)
                v = buf_b[pos:pos + step].astype(np.float64)
                sx2 = float((u * u).sum())
                sy2 = float((v * v).sum())
                sxy = float((u * v).sum())
                elems = step * channels
                windows.append((n_aligned, sx2, sy2, sxy, elems))
                sum_x2 += sx2
                sum_y2 += sy2
                n_aligned += step
                pos += step
            buf_a, buf_b = buf_a[take:], buf_b[take:]
        # Drain remaining lengths for exact length_diff_s
        for chunk in it_a:
            len_a += len(chunk)
        for chunk in it_b:
            len_b += len(chunk)
    finally:
        it_a.close()
        it_b.close()

    tiny = 1e-12
    total_elems = max(1, n_aligned * channels)
    power_a = (sum_x2 / total_elems) + tiny if n_aligned else tiny
    power_b = (sum_y2 / total_elems) + tiny if n_aligned else tiny
    gain = 10 * np.log10(power_b / power_a)
    g = 10 ** (gain / 20)
    g2 = g * g
    worst = {"at_s": 0.0, "error_db": -120.0}
    for idx_s, sx2, sy2, sxy, elems in windows:
        mean_u2 = (g2 * sx2) / elems
        mean_v2 = sy2 / elems
        loud = max(mean_u2, mean_v2)
        if loud > 1e-5:
            diff2 = max(0.0, (sy2 - 2.0 * g * sxy + g2 * sx2) / elems)
            e = 10 * np.log10(diff2 / loud + tiny)
            if e > worst["error_db"]:
                worst = {"at_s": round(idx_s / RATE, 2), "error_db": round(float(e), 1)}
    return {"length_diff_s": round((len_b - len_a) / RATE, 4), "gain_db": round(float(gain), 3), "delay_ms": round(1000 * (late / RATE - picture), 2), "worst_window": worst}


def _score_pair(xy: tuple[np.ndarray, np.ndarray]) -> tuple[float, float, float, float]:
    x, y = xy
    return (ssim(x, y), psnr(x, y), tile_shift(x, y), float(y.mean() - x.mean()))


def compare(reference, video, t: Thresholds) -> dict:
    """Full-size luma comparison, and the sound. Different size or length is an error, never a misaligned score."""
    a, b = probe(reference), probe(video)
    if any(a[k] != b[k] for k in ("width", "height", "fps", "frames")):
        raise ValueError(f"reference and video differ in format: {a} / {b}")
    pairs = zip(decode(reference, a["width"], a["height"], gray=True), decode(video, a["width"], a["height"], gray=True), strict=True)
    scores: list[tuple[float, float, float, float]] = []
    do_audio = bool(a["channels"]) and a["channels"] == b["channels"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        audio_fut = pool.submit(compare_sound, reference, video, a["channels"]) if do_audio else None
        batch: list[tuple[np.ndarray, np.ndarray]] = []
        for pair in pairs:
            batch.append(pair)
            if len(batch) >= 16:
                scores.extend(pool.map(_score_pair, batch))
                batch.clear()
        if batch:
            scores.extend(pool.map(_score_pair, batch))
        audio_res = audio_fut.result() if audio_fut is not None else None
    bad = [i for i, (s, p, d, _) in enumerate(scores) if s < t.min_ssim or p < t.min_psnr or d > t.max_tile_shift]
    shift = np.array([x for *_, x in scores])
    flicker = np.abs(np.diff(shift, prepend=shift[:1]))
    r = {"ssim_min": min(s for s, *_ in scores), "psnr_min": min(p for _, p, *_ in scores), "tile_shift_max": round(max(d for *_, d, _ in scores), 3), "bad_frames": bad,
         "luma_shift_max": round(float(np.abs(shift).max()), 3), "flicker_max": round(float(flicker.max()), 3), "audio": "not_compared"}
    fails = [msg for wrong, msg in (
        (bad, f"{len(bad)} frames differ (SSIM below {t.min_ssim}, PSNR below {t.min_psnr} or a spot), the first is {bad[:1]}"),
        (r["luma_shift_max"] > t.max_luma_shift, f"brightness is off by {r['luma_shift_max']} at frame {np.abs(shift).argmax()}, maximum {t.max_luma_shift}"),
        (r["flicker_max"] > t.max_flicker, f"brightness jumps by {r['flicker_max']} at frame {flicker.argmax()}, maximum {t.max_flicker}")) if wrong]
    warnings = []
    if not a["channels"]:
        warnings.append("the reference has no sound, so the sound was not compared")
    elif a["channels"] != b["channels"]:
        fails.append(f"the sound has {b['channels']} channels, the reference {a['channels']}")
    else:
        assert audio_res is not None
        r["audio"] = s = audio_res
        fails += [msg for wrong, msg in (
            (abs(s["length_diff_s"]) > t.max_audio_length_diff_s, f"the length of the sound differs by {s['length_diff_s']} s, maximum {t.max_audio_length_diff_s}"),
            (abs(s["gain_db"]) > t.max_gain_db, f"the sound differs by {s['gain_db']} dB in level, maximum {t.max_gain_db}"),
            (abs(s["delay_ms"]) > t.max_delay_ms, f"the sound is {s['delay_ms']} ms late against the picture, maximum {t.max_delay_ms}"),
            (s["worst_window"]["error_db"] > t.max_window_error_db, f"a different sound at {s['worst_window']['at_s']} s")) if wrong]
    return r | {"fails": [f"reference: {x}" for x in fails], "warnings": [f"reference: {x}" for x in warnings]}


def run_gate(video, t: Thresholds | None = None, reference=None, timeline=None, *, _bus: dict | None = None) -> dict:
    """timeline: the Timeline of the film, to tell locked shots from frozen pictures."""
    t, info = t or Thresholds(), (_bus["info"] if _bus and "info" in _bus else probe(video))
    if timeline and timeline.total_frames != info["frames"]:
        raise ValueError("the timeline does not describe this video")
    locked, plate_2d, cadences = locked_spans(timeline), plate_2d_spans(timeline), cadence_spans(timeline)
    stepped_ramps = stepped_ramp_spans(timeline)
    still, frozen = round(t.max_static_s * t.fps), round(t.max_frozen_bg_s * t.fps)
    if _bus is not None and "vqa_static_runs" in _bus:
        raw_static = _bus["vqa_static_runs"]
        raw_frozen = _bus["vqa_frozen_runs"]
        blacks = list(_bus["vqa_blacks"])
        repeated = _bus["vqa_dup_tr"].finish(cadence_spans=cadences or None)
        flash_res = _bus["flash"]
    else:
        size = SMALL if info["width"] <= info["height"] else SMALL[::-1]
        aw, ah = size
        crop_y = active_crop_bounds(aw, ah, timeline)
        card_boxes = build_card_masks(timeline, aw, ah, crop_y=crop_y) if timeline is not None else None
        static_tr = StaticRunTracker(still, t.static_mad, card_boxes=card_boxes)
        frozen_tr = FrozenBgTracker(frozen, t.frozen_bg_mad, t.pulse_frames)
        dup_tr = DuplicateTracker(t.dup_mad, t.dup_ratio, card_boxes=card_boxes)
        blacks = []
        # Single-pass 1024-frame sliding chunk streaming (peak < 80 MB regardless of film length)
        for start_idx, block, tail_len, _ in iter_chunks(decode(video, *size, gray=True), chunk_size=CHUNK_SIZE, overlap=OVERLAP):
            fresh = block[tail_len:]
            if crop_y is not None:
                cy0, cy1 = crop_y
                fresh = fresh[:, cy0:cy1]
            base = start_idx + tail_len
            for offset in black_frames(fresh, t.black_mean, t.black_p99):
                blacks.append(base + offset)
            for frame in fresh:
                static_tr.push(frame)
                frozen_tr.push(frame)
                dup_tr.push(frame)
        raw_static = static_tr.finish()
        raw_frozen = frozen_tr.finish() if frozen else []
        repeated = dup_tr.finish(cadence_spans=cadences or None)
        flash_res = flash_gate.run_gate(video, info)
    static, held = split_by_camera(raw_static, locked, still)
    non_locked_bg, held_background = split_by_camera(raw_frozen, locked, frozen)
    background, plate_2d_background = split_by_camera(non_locked_bg, plate_2d, frozen)
    exempt_dup = [*locked, *stepped_ramps]
    duplicates = [i for i in repeated if not any(a <= i <= b for a, b in exempt_dup)]  # a slide or stepped speed-ramp repeats its own picture
    r = {"video": Path(video).name, **info, "static": static, "frozen_background": background, "black": blacks, "duplicates": duplicates,
         "flash": flash_res}
    warnings = [f"{what} in a locked shot: {x}" for what, x in ((f"static longer than {t.max_static_s:g} s", held),
                                                              (f"background still longer than {t.max_frozen_bg_s:g} s", held_background),
                                                              ("repeated frames", sorted(set(repeated) - set(duplicates))[:10])) if x]
    if plate_2d_background:
        warnings.append(f"background still longer than {t.max_frozen_bg_s:g} s in a 2d_plate shot: {plate_2d_background}")
    fails = [msg for bad, msg in (
        ((info["width"], info["height"]) != (t.width, t.height), f"size {info['width']}x{info['height']}, expected {t.width}x{t.height}"),
        (info["fps"] != f"{t.fps}/1" or not info["cfr"], f"frame rate {info['fps']} is not a constant {t.fps}"),
        (t.total_frames is not None and info["frames"] != t.total_frames, f"{info['frames']} frames, expected {t.total_frames}"),
        (r["static"], f"static longer than {t.max_static_s:g} s: {r['static']}"),
        (r["frozen_background"], f"background frozen longer than {t.max_frozen_bg_s:g} s: {r['frozen_background']}"),
        (r["black"], f"black frames {r['black'][:10]}"),
        (len(r["duplicates"]) > t.max_duplicates, f"duplicate frames {r['duplicates'][:10]}"),
        (not info["channels"], "no audio stream")) if bad] + r["flash"]["fails"]
    if info["channels"]:
        r["loudness"], r["mono"] = full, mono = _loudness_both(video, info["channels"])
        lo, hi = t.lufs
        if not lo <= full["lufs"] <= hi:
            fails.append(f"loudness {full['lufs']} LUFS, expected {lo} to {hi}")
        for name, x in (("true peak", full), ("mono peak", mono)):
            if x["true_peak"] > t.max_true_peak:
                fails.append(f"{name} {x['true_peak']} dBTP, maximum {t.max_true_peak}")
        # An R128 sum of two equal channels reads 3 LU above their average, so that much is expected and not a loss.
        expected = 10 * np.log10(info["channels"])
        if np.isfinite(full["lufs"]) and np.isfinite(mono["lufs"]):
            r["mono_loss_lu"] = round(full["lufs"] - mono["lufs"] - expected, 2)
        elif np.isfinite(full["lufs"]):
            r["mono_loss_lu"] = 99.0  # total phase cancellation (-inf mono) kept JSON-finite
        else:
            r["mono_loss_lu"] = 0.0
        if r["mono_loss_lu"] > t.max_mono_loss_lu:
            fails.append(f"mono downmix loses {r['mono_loss_lu']} LU: channels cancel")
    if reference:
        r["reference"] = compare(reference, video, t)
        fails += r["reference"]["fails"]
        warnings += r["reference"]["warnings"]
    return r | {"fails": fails, "warnings": warnings, "verdict": "FAIL" if fails else "PASS"}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", type=Path)
    ap.add_argument("--ref", type=Path, help="the same film in another file: picture, brightness, flicker and sound have to match")
    ap.add_argument("--size", default="1080x1920", help="WIDTHxHEIGHT")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--max-frozen-bg", type=float, default=1.0, metavar="SECONDS", help="0 turns the check off")
    ap.add_argument("--timeline", type=Path, help='cuts with "camera": "locked" only warn about still pictures')
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    try:
        w, h = map(int, a.size.split("x"))
        timeline = None
        if a.timeline:
            from reelforge.post.master_assembler import Timeline
            timeline = Timeline.model_validate_json(a.timeline.read_bytes())
        r = run_gate(a.video, Thresholds(width=w, height=h, fps=a.fps, max_frozen_bg_s=a.max_frozen_bg), a.ref, timeline)
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as e:
        print("error:", *str(e).split(), file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else
          "\n".join([f"{r['verdict']} {r['video']} {r['frames']} frames", *r["fails"], *(f"warning: {x}" for x in r["warnings"])]))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
