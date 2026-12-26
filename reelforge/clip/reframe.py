"""Turn a wide film into 9:16 and keep the active speaker in the picture.

  reelforge reframe FILM.mp4 --out VERTICAL.mp4 [--size 1080x1920] [--layout single|auto|split] [--report FILE.json]

Uses bundled YuNet ONNX (OpenCV 4 & 5) with Haar fallback. Follows the active speaker via mouth-minus-head motion
with hysteresis when multiple faces appear, falls back to motion then detail without faces, smooths with an exact
analytic critically-damped 2nd-order spring (zero overshoot, velocity reset at every shot cut), and optionally
renders shot-level 2-speaker top/bottom split screens (--layout auto|split).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Literal

import cv2
import numpy as np

from reelforge.media import Encoder, atomic_write_json, decode, probe, run, tool

from .clipper import shot_changes
from .faces import Box, detector, detector_name

LOOK_HZ = 6          # how often a frame is searched
HOLD_S = 1.0         # a face that is lost for a moment is waited for
SPEAKER_HOLD_S = 1.2 # minimum dwell before switching active speaker between two faces
TAU_S = 0.45         # time constant of the critically-damped spring
DEAD = 0.06          # dead zone to each side, as a share of the crop


def smooth(targets: np.ndarray, fps: float, dead: float, cuts: tuple[int, ...] = (), tau_s: float = TAU_S, max_speed: float | None = None) -> np.ndarray:
    """Analytic critically-damped 2nd-order spring (unconditionally stable, zero overshoot).

    At every cut in `cuts`, position jumps to the median of the next half-second and velocity resets to 0.
    """
    if len(targets) == 0:
        return np.empty(0, dtype=np.float64)
    dt = 1.0 / max(1e-6, fps)
    w0 = 2.0 / max(1e-6, tau_s)
    decay = math.exp(-w0 * dt)
    out = np.empty(len(targets), dtype=np.float64)
    starts = {0, *cuts}
    aim = pos = float(targets[0])
    vel = 0.0
    for i, t in enumerate(targets):
        if i in starts:
            stop = min([len(targets), i + max(1, round(fps / 2)), *(c for c in cuts if c > i)])
            aim = pos = float(np.median(targets[i:stop]))
            vel = 0.0
        if abs(t - aim) > dead:
            aim = float(t) - math.copysign(dead, float(t) - aim)
        d = pos - aim
        tmp = vel + w0 * d
        pos = aim + (d + tmp * dt) * decay
        vel = (vel - w0 * tmp * dt) * decay
        if max_speed is not None and abs(vel) > max_speed:
            vel = math.copysign(max_speed, vel)
        out[i] = pos
    return out


def _centre(weight: np.ndarray) -> float:
    """Centre of gravity along the axis, 0..1."""
    return float((weight * (np.arange(len(weight)) + 0.5)).sum() / weight.sum() / len(weight))


def _moving(gray: np.ndarray, before: np.ndarray, axis: int) -> float | None:
    d = cv2.absdiff(gray, before).astype(np.float32)
    d[d < 12] = 0  # noise and compression
    return _centre(d.sum(axis=axis)) if (d > 0).mean() > 0.002 else None


def _detail(gray: np.ndarray, axis: int) -> float | None:
    d = np.abs(cv2.Laplacian(cv2.GaussianBlur(gray, (0, 0), 1.5), cv2.CV_32F)).sum(axis=axis)
    return _centre(d) if d.sum() / gray.size > 0.5 else None


def _mouth_activity(gray: np.ndarray, before: np.ndarray | None, box: Box) -> float:
    """MAR-enhanced lower-third mouth ROI motion & vertical aperture variance minus upper-face rigid head motion."""
    if before is None or gray.shape != before.shape:
        return 0.0
    x, y, bw, bh = box
    h, w = gray.shape[:2]
    x0, x1 = max(0, x + bw // 5), min(w, x + bw - bw // 5)
    my0, my1 = max(0, y + int(bh * 0.62)), min(h, y + bh)
    uy0, uy1 = max(0, y), min(h, y + int(bh * 0.48))
    if x1 <= x0 + 2 or my1 <= my0 + 2 or uy1 <= uy0 + 2:
        return 0.0
    m_cur = gray[my0:my1, x0:x1]
    m_prev = before[my0:my1, x0:x1]
    m_diff = float(cv2.absdiff(m_cur, m_prev).mean())
    # Vertical intensity profile delta approximates mouth opening (MAR) variation independent of horizontal sway
    mar_delta = float(np.abs(m_cur.mean(axis=1) - m_prev.mean(axis=1)).std())
    u_diff = float(cv2.absdiff(gray[uy0:uy1, x0:x1], before[uy0:uy1, x0:x1]).mean())
    return max(0.0, (m_diff + 0.35 * mar_delta) - 0.85 * u_diff)


def _pair_is_split_worthy(boxes: list[Box], w: int, crop_w: float) -> tuple[Box, Box] | None:
    """Return (left_box, right_box) if two prominent faces sit too far apart for one 9:16 crop."""
    if len(boxes) < 2:
        return None
    top2 = sorted(boxes, key=lambda b: b[2] * b[3], reverse=True)[:2]
    a1, a2 = top2[0][2] * top2[0][3], top2[1][2] * top2[1][3]
    if a2 / max(1, a1) < 0.35:
        return None
    left, right = sorted(top2, key=lambda b: b[0] + b[2] / 2)
    span = (right[0] + right[2] / 2) - (left[0] + left[2] / 2)
    return (left, right) if span > 0.85 * crop_w else None


def follow(
    video,
    info: dict,
    fps: float,
    axis: int,
    cuts: list[int],
    faces: Callable[[np.ndarray], list[Box]] | None,
    *,
    crop_ratio: float = 0.5625,
) -> tuple[np.ndarray, dict[str, int], dict[int, tuple[float, float]]]:
    """Where to look (0..1) per frame, look breakdown, and shot-start -> (left_x, right_x) split map."""
    scale = min(1.0, 640 / max(info["width"], info["height"]))
    w, h = round(info["width"] * scale), round(info["height"] * scale)
    every, starts = max(1, round(fps / LOOK_HZ)), set(cuts)
    shot_starts = sorted({0, *cuts})
    at: list[int] = []
    spots: list[float] = []
    used = {"face": 0, "motion": 0, "detail": 0, "hold": 0}
    last, seen, before = 0.5, -math.inf, None
    last_switch = -math.inf
    cur_shot = 0
    shot_total: dict[int, int] = {s: 0 for s in shot_starts}
    shot_pairs: dict[int, list[tuple[float, float]]] = {s: [] for s in shot_starts}
    crop_w_scaled = w * crop_ratio if axis == 0 else w

    for i, gray in enumerate(decode(video, w, h, gray=True)):
        if i in starts:
            cur_shot = i
            seen, before = -math.inf, None
            last_switch = -math.inf
        elif i % every:
            continue
        shot_total[cur_shot] = shot_total.get(cur_shot, 0) + 1
        spot, how = None, "hold"
        boxes = faces(gray) if faces else []
        if boxes:
            size = w if axis == 0 else h
            if axis == 0 and (pair := _pair_is_split_worthy(boxes, w, crop_w_scaled)):
                lx = (pair[0][0] + pair[0][2] / 2) / w
                rx = (pair[1][0] + pair[1][2] / 2) / w
                shot_pairs.setdefault(cur_shot, []).append((lx, rx))
            near = seen > -math.inf
            if len(boxes) >= 2 and before is not None:
                scored = [(b, _mouth_activity(gray, before, b), (b[axis] + b[axis + 2] / 2) / size) for b in boxes]
                best_b, best_m, best_c = max(scored, key=lambda t: (t[1], t[0][2] * t[0][3]))
                cur_b, cur_m, cur_c = min(scored, key=lambda t: abs(t[2] - last))
                if near and abs(best_c - cur_c) > 0.08:
                    # Hysteresis: require clear mouth advantage AND dwell >= SPEAKER_HOLD_S
                    if best_m > cur_m + 1.5 and (i - last_switch) >= SPEAKER_HOLD_S * fps:
                        pick_c = best_c
                        last_switch = i
                    else:
                        pick_c = cur_c
                else:
                    pick_c = best_c if best_m > 1.0 else max(boxes, key=lambda b: b[2] * b[3] * (math.exp(-6 * abs((b[axis] + b[axis + 2] / 2) / size - last)) if near else 1))
                    if not isinstance(pick_c, float):
                        pick_c = (pick_c[axis] + pick_c[axis + 2] / 2) / size
                spot, how, seen = float(pick_c), "face", i
            else:
                x = max(boxes, key=lambda b: b[2] * b[3] * (math.exp(-6 * abs((b[axis] + b[axis + 2] / 2) / size - last)) if near else 1))
                spot, how, seen = (x[axis] + x[axis + 2] / 2) / size, "face", i
        elif i - seen > HOLD_S * fps:
            if before is not None and (spot := _moving(gray, before, axis)) is not None:
                how = "motion"
            elif i in starts or i == 0:
                spot = _detail(gray, axis)
                how = "detail" if spot is not None else "hold"
                last = 0.5 if spot is None else last
        last = last if spot is None else spot
        used[how] += 1
        at.append(i)
        spots.append(last)
        before = gray

    split_shots: dict[int, tuple[float, float]] = {}
    for s, pairs in shot_pairs.items():
        tot = max(1, shot_total.get(s, 1))
        if len(pairs) / tot >= 0.60:
            split_shots[s] = (float(np.median([p[0] for p in pairs])), float(np.median([p[1] for p in pairs])))
    return np.array(spots)[np.searchsorted(at, np.arange(info["frames"]), "right") - 1], used, split_shots


def _steady(video: Path, info: dict, folder: Path) -> tuple[Path, dict]:
    """The film itself, or a copy with a constant frame rate and upright pixels, as phones often record neither."""
    log = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video), "-map", "0:v:0", "-frames:v", "1", "-f", "null", "-"]).stderr.decode("utf-8", "replace")
    turned = re.search(r"rotation of (-?[\d.]+)", log.split("Output #0")[0])
    if info["cfr"] and not (turned and float(turned[1])):
        return video, info
    num, den = map(int, info["fps"].split("/"))
    fps = info["fps"] if info["cfr"] else min(60, max(1, round(num / den)))
    copy = folder / "steady.mp4"
    run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(video), "-map", "0:v:0", "-vf", f"fps={fps}:start_time=0", "-an", "-c:v", "libx264", "-crf", "10",
         "-preset", "fast", "-pix_fmt", "yuv420p", str(copy)], out=copy)
    return copy, probe(copy)


def _split_frame(frame: np.ndarray, left_x: float, right_x: float, width: int, height: int) -> np.ndarray:
    """Render left speaker on top half and right speaker on bottom half (width x height)."""
    h, w = frame.shape[:2]
    half_h = height // 2
    tile_w = min(w, max(2, round(h * width / half_h)))
    tile_h = min(h, max(2, round(tile_w * half_h / width)))
    half_tile = tile_w / 2.0
    lx = float(np.clip(left_x * w, half_tile, max(half_tile, w - half_tile)))
    rx = float(np.clip(right_x * w, half_tile, max(half_tile, w - half_tile)))
    interp = cv2.INTER_AREA if tile_w > width else cv2.INTER_LANCZOS4
    top = cv2.resize(cv2.getRectSubPix(frame, (tile_w, tile_h), (lx - 0.5, h / 2 - 0.5)), (width, half_h), interpolation=interp)
    bot = cv2.resize(cv2.getRectSubPix(frame, (tile_w, tile_h), (rx - 0.5, h / 2 - 0.5)), (width, height - half_h), interpolation=interp)
    out = np.vstack([top, bot])
    div = max(2, round(height * 0.002))
    out[max(0, half_h - div // 2) : min(height, half_h + (div + 1) // 2), :] = 24
    return out


def reframe(
    video,
    out,
    *,
    width: int = 1080,
    height: int = 1920,
    faces: Callable[[np.ndarray], list[Box]] | None = None,
    dead: float = DEAD,
    tau_s: float = TAU_S,
    layout: Literal["single", "auto", "split"] = "single",
) -> dict:
    """Write the vertical film. faces: your own detector; default is bundled YuNet ONNX (Haar fallback)."""
    video, out = Path(video), Path(out)
    if width * 16 != height * 9 or width % 2 or height % 2:
        raise ValueError(f"{width}x{height} is not 9:16 with even sides; use 1080x1920, 720x1280 or 540x960")
    if out.resolve() == video.resolve():
        raise ValueError("the output would replace the film")
    if not 0 <= dead < 0.5 or tau_s <= 0:
        raise ValueError("dead has to be from 0 to below 0.5, and tau_s above 0")
    if layout not in ("single", "auto", "split"):
        raise ValueError("layout must be single, auto or split")
    custom_faces = faces is not None
    if not custom_faces:
        faces = detector()
    det_label = "custom" if custom_faces else (detector_name() or ("found" if faces else "missing"))
    sound = probe(video)
    with tempfile.TemporaryDirectory(dir=out.parent) as t:
        source, info = _steady(video, sound, Path(t))
        w, h, fps = info["width"], info["height"], Fraction(info["fps"])
        cw, ch = (round(h * 9 / 16), h) if w * 16 >= h * 9 else (w, round(w * 16 / 9))
        axis = 0 if cw < w else 1
        size, crop = (w, cw) if axis == 0 else (h, ch)
        cuts = shot_changes(source, info)
        looks, used, split_shots = follow(source, info, float(fps), axis, cuts, faces, crop_ratio=cw / max(1, w))
        if layout == "single":
            active_splits: dict[int, tuple[float, float]] = {}
        elif layout == "split":
            active_splits = {s: split_shots.get(s, (0.28, 0.72)) for s in sorted({0, *cuts})} if axis == 0 else {}
        else:
            active_splits = split_shots if axis == 0 else {}
        raw = np.clip(looks * size, crop / 2, size - crop / 2)
        path = np.clip(smooth(raw, float(fps), dead * crop, tuple(cuts), tau_s, max_speed=1.5 * crop), crop / 2, size - crop / 2)
        silent = Path(t) / "picture.mp4"
        shrink = cv2.INTER_AREA if cw > width else cv2.INTER_LANCZOS4
        cur_shot = 0
        cut_set = set(cuts)
        with Encoder(silent, width, height, fps) as enc:
            for idx, (f, c) in enumerate(zip(decode(source, w, h), path, strict=True)):
                if idx in cut_set:
                    cur_shot = idx
                if cur_shot in active_splits:
                    lx, rx = active_splits[cur_shot]
                    enc.write(_split_frame(f, lx, rx, width, height).tobytes())
                else:
                    middle = (c - 0.5, h / 2 - 0.5) if axis == 0 else (w / 2 - 0.5, c - 0.5)
                    enc.write(cv2.resize(cv2.getRectSubPix(f, (cw, ch), middle), (width, height), interpolation=shrink).tobytes())
        try:
            codec = ["-c:a", "copy"] if sound["audio_codec"] == "aac" else ["-c:a", "aac", "-b:a", "192k"]
            run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(silent), "-i", str(video), "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy", *codec,
                 "-map_metadata", "-1", "-map_chapters", "-1", "-movflags", "+faststart", str(out)], out=out)
            got = probe(out)
            if (got["width"], got["height"], got["frames"], bool(got["channels"])) != (width, height, info["frames"], bool(sound["channels"])):
                raise RuntimeError(f"the result has {got['width']}x{got['height']}, {got['frames']} frames, {got['channels']} channels")
        except RuntimeError:
            out.unlink(missing_ok=True)
            raise
    step = np.abs(np.diff(path)) / crop if len(path) > 1 else np.zeros(1)
    step[[c - 1 for c in cuts]] = 0
    r = {"video": out.name, "width": width, "height": height, "fps": got["fps"], "frames": got["frames"], "audio": got["audio_codec"], "crop": [cw, ch], "shot_changes": cuts,
         "layout": layout, "split_shots": sorted(active_splits), "looks": used, "face_detector": det_label,
         "largest_step": round(float(step.max()), 5), "travel": {"wanted": round(float(np.abs(np.diff(raw)).sum() / crop), 3), "smoothed": round(float(step.sum()), 3)},
         "path": [round(float(x), 2) for x in path]}
    return r


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge reframe", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--size", default="1080x1920", help="9:16")
    ap.add_argument("--dead-zone", type=float, default=DEAD, help="how far the subject may move before the picture does, as a share of its width")
    ap.add_argument("--layout", choices=("single", "auto", "split"), default="single", help="single speaker, auto 2-speaker split per shot, or forced split")
    ap.add_argument("--report", type=Path, help="write everything, with the position in every frame, to this JSON file")
    a = ap.parse_args(argv)
    try:
        width, height = map(int, a.size.lower().split("x"))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        r = reframe(a.video, a.out, width=width, height=height, dead=a.dead_zone, layout=a.layout)
        if a.report:
            atomic_write_json(a.report, r)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({k: v for k, v in r.items() if k != "path"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
