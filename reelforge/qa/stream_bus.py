"""Single-pass 1024-frame sliding-chunk (8-frame overlap) streaming QA bus.

Prevents OOM on long-form (600s+ / 1080p / 4K) videos by keeping memory bounded (< 80 MB)
across `vqa_gate`, `flash_gate`, `structure_gate`, and `visual_rhythm_gate` while preserving
exact mathematical equivalence with their full-array reference implementations.
"""
from __future__ import annotations

import inspect
import math
from collections import deque
from collections.abc import Iterator, Sequence
from itertools import islice

import cv2
import numpy as np

CHUNK_SIZE = 1024
OVERLAP = 8

CardMaskBox = tuple[int, int, int, tuple[int, int, int, int], tuple[int, int, int, int]]


def flat_tile_share(gray: np.ndarray, *, tile: int = 8, max_var: float = 4.0) -> float:
    """Share of non-overlapping 8x8 tiles whose pixel variance is <= max_var."""
    h, w = gray.shape[:2]
    th, tw = h // tile, w // tile
    if th == 0 or tw == 0:
        return 0.0
    blocks = gray[:th * tile, :tw * tile].reshape(th, tile, tw, tile).astype(np.float32)
    mean = blocks.mean(axis=(1, 3))
    var = (blocks * blocks).mean(axis=(1, 3)) - mean * mean
    return float((var <= max_var).mean())


def build_card_masks(
    timeline,
    width: int,
    height: int,
    *,
    crop_y: tuple[int, int] | None = None,
    font: str | None = None,
) -> list[CardMaskBox]:
    """Build lightweight card glyph bounding boxes in analysis coordinates (width, height).

    Masks ONLY `layer.lines` glyph bboxes + `rim + stroke` (+ `shift` while `i < card.settled`)
    and NEVER `layer.crop` / `edge_band`.
    """
    if timeline is None or not getattr(timeline, "cards", ()):
        return []
    from reelforge.post.master_assembler import CardLayer, captions

    sx = width / max(1, timeline.width)
    sy = height / max(1, timeline.height)
    cy0, cy1 = crop_y if crop_y is not None else (0, height)
    out_h = max(1, cy1 - cy0)
    boxes: list[CardMaskBox] = []
    for card in timeline.cards:
        if card.mode == "karaoke" and (not card.words or not card.words.is_file()):
            continue
        for part, words in captions(card, timeline.fps):
            layer = CardLayer(part, timeline, font, words)
            margin = layer.rim + layer.stroke
            motion_kind = getattr(part, "motion", "none")
            for lx0, ly0, lx1, ly1 in layer.lines:
                ax0 = max(0, int(math.floor((lx0 - margin) * sx)))
                ay0 = max(0, int(math.floor((ly0 - margin) * sy)) - cy0)
                ax1 = min(width, int(math.ceil((lx1 + margin) * sx)))
                ay1 = min(out_h, int(math.ceil((ly1 + margin) * sy)) - cy0)
                if motion_kind == "slam":
                    pad_x = int(math.ceil(0.20 * max(1, lx1 - lx0) * sx))
                    pad_y = int(math.ceil(0.20 * max(1, ly1 - ly0) * sy))
                    mx0 = max(0, ax0 - pad_x)
                    my0 = max(0, ay0 - pad_y)
                    mx1 = min(width, ax1 + pad_x)
                    my1 = min(out_h, ay1 + pad_y)
                elif motion_kind == "stagger":
                    shift_px = max(layer.shift, round(0.30 * max(1, ly1 - ly0)))
                    mx0, my0, mx1 = ax0, ay0, ax1
                    my1 = min(out_h, int(math.ceil((ly1 + margin + shift_px) * sy)) - cy0)
                else:
                    mx0, my0, mx1 = ax0, ay0, ax1
                    my1 = min(out_h, int(math.ceil((ly1 + margin + layer.shift) * sy)) - cy0)
                if mx1 > mx0 and my1 > my0:
                    boxes.append((part.first, part.last, part.settled, (ax0, ay0, ax1, max(ay0, ay1)), (mx0, my0, mx1, my1)))
    return boxes


def card_mask_for_frames(boxes: list[CardMaskBox], shape: tuple[int, int], *indices: int) -> np.ndarray:
    """Boolean mask (True inside card glyph bboxes) for the union of active cards at `indices`."""
    mask = np.zeros(shape, dtype=bool)
    if not boxes:
        return mask
    for first, last, settled, settled_box, rise_box in boxes:
        for idx in indices:
            if first <= idx <= last:
                x0, y0, x1, y1 = rise_box if idx < settled else settled_box
                if x1 > x0 and y1 > y0:
                    mask[y0:y1, x0:x1] = True
    return mask


def sparse_active_motion(
    frame: np.ndarray,
    anchor: np.ndarray,
    *,
    mad_thresh: float,
    card_mask: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Style-aware motion test: standard MAD on textured footage, active-stroke motion on sparse canvases.

    Sparse-canvas mode activates ONLY when flat_tile_share(8x8 var <= 4.0) >= 0.80 on both frames.
    Returns `(is_moving, effective_motion_score)`.
    """
    if flat_tile_share(frame) < 0.80 or flat_tile_share(anchor) < 0.80:
        diff = np.abs(frame.astype(np.int16) - anchor.astype(np.int16))
        if card_mask is not None:
            outside = ~card_mask
            if not outside.any():
                return False, 0.0
            mad = float(diff[outside].mean())
        else:
            mad = float(diff.mean())
        return mad > mad_thresh, mad

    diff = np.abs(frame.astype(np.int16) - anchor.astype(np.int16))
    if card_mask is not None:
        outside = ~card_mask
        if not outside.any():
            return False, 0.0
        vals = diff[outside]
        out_mad = float(vals.mean())
        active_px = int((vals >= 12).sum())
        k = max(1, vals.size // 50)
        top2_mean = float(np.partition(vals, vals.size - k)[-k:].mean())
        stroke_moving = active_px >= 200 and top2_mean > 12.0
        moving = stroke_moving or (out_mad > mad_thresh)
        eff = max(out_mad, mad_thresh + 0.5) if stroke_moving else out_mad
        return moving, eff

    # Without Timeline: reject subtitle-only motion confined to <= 2 horizontal bands on dead sparse canvases
    active_mask = diff >= 12
    active_px = int(active_mask.sum())
    flat = diff.ravel()
    k = max(1, flat.size // 50)
    top2_mean = float(np.partition(flat, flat.size - k)[-k:].mean())
    bands = np.array_split(active_mask, 12, axis=0)
    counts = [int(b.sum()) for b in bands]
    best_pair_idx = max(range(11), key=lambda j: counts[j] + counts[j + 1])
    rem_after_top2_adj = active_px - (counts[best_pair_idx] + counts[best_pair_idx + 1])
    band_min = max(20, int(0.12 * active_px))
    active_bands = sum(1 for c in counts if c >= band_min)
    spread_ok = (active_bands >= 3) or (rem_after_top2_adj >= 120)
    if active_px >= 200 and top2_mean > 12.0 and spread_ok:
        mad = float(flat.mean())
        return True, max(mad, mad_thresh + 0.5)
    if active_px > 0 and not spread_ok:
        diff_bands = np.array_split(diff, 12, axis=0)
        outside_parts = [b[b < 12] for j, b in enumerate(diff_bands) if j not in (best_pair_idx, best_pair_idx + 1)]
        out_mad = float(sum(float(b.sum()) for b in outside_parts) / max(1, sum(b.size for b in outside_parts)))
        return out_mad > mad_thresh, out_mad
    mad = float(flat.mean())
    return mad > mad_thresh, mad


def filter_cadence_duplicates(
    raw_dups: list[int],
    cadence_spans: list[tuple[int, int, int]] | None,
) -> list[int]:
    """Allow up to k - 1 consecutive hold frames in cuts with cadence k in {2, 3}.

    >= k consecutive hold frames remain flagged as duplicate_frames defects.
    """
    if not raw_dups or not cadence_spans:
        return raw_dups

    def cut_info(idx: int) -> tuple[int, int]:
        for ci, (a, b, k) in enumerate(cadence_spans):
            if a <= idx <= b:
                return ci, k
        return -1, 1

    out: list[int] = []
    prev_i = -2
    prev_ci = -999
    run = 0
    for i in raw_dups:
        ci, k = cut_info(i)
        if i == prev_i + 1 and ci == prev_ci:
            run += 1
        else:
            run = 1
        prev_i, prev_ci = i, ci
        if run >= k:
            out.append(i)
    return out


def iter_chunks(
    frames: Iterator[np.ndarray],
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
) -> Iterator[tuple[int, np.ndarray, int, bool]]:
    """Yield `(start_idx, block_array, tail_len, is_last)` from a frame iterator.

    Uses a 1-frame lookahead peek so `is_last` is exact even when total frames is an exact multiple of `chunk_size`.
    Each block holds at most `chunk_size + overlap` frames (<= ~60 MB for 180x320 gray).
    """
    if chunk_size < 1 or overlap < 0:
        raise ValueError("chunk_size must be >= 1 and overlap >= 0")
    it = iter(frames)
    tail: list[np.ndarray] = []
    at = 0
    peek = next(it, None)
    while peek is not None:
        new = [peek, *islice(it, chunk_size - 1)]
        peek = next(it, None)
        block = np.stack([*tail, *new])
        start_idx = at - len(tail)
        is_last = peek is None
        yield start_idx, block, len(tail), is_last
        at += len(new)
        tail = list(block[-overlap:]) if overlap else []


class StaticRunTracker:
    """Exact streaming equivalent of `vqa_gate.static_runs` in O(1) memory, with sparse-canvas stroke motion support."""

    def __init__(self, limit: int, mad: float, *, card_boxes: list[CardMaskBox] | None = None):
        self.limit = limit
        self.mad = mad
        self.card_boxes = card_boxes
        self.start = 0
        self.anchor: np.ndarray | None = None
        self.count = 0
        self.runs: list[tuple[int, int]] = []

    def push(self, frame: np.ndarray) -> None:
        i = self.count
        if self.anchor is None:
            self.anchor = frame.copy()
            self.start = 0
        else:
            cm = card_mask_for_frames(self.card_boxes, frame.shape, i, self.start) if self.card_boxes is not None else None
            moving, _ = sparse_active_motion(frame, self.anchor, mad_thresh=self.mad, card_mask=cm)
            if moving:
                if i - self.start > self.limit:
                    self.runs.append((self.start, i - 1))
                self.start = i
                self.anchor = frame.copy()
        self.count += 1

    def finish(self) -> list[tuple[int, int]]:
        if self.count > 0 and self.count - self.start > self.limit:
            self.runs.append((self.start, self.count - 1))
        return self.runs


class FrozenBgTracker:
    """Exact streaming equivalent of `vqa_gate.detect_frozen_background` using a tiny ring buffer."""

    def __init__(self, limit: int, mad: float = 0.8, pulse_frames: int = 4, subject: float = 0.35):
        self.limit = limit
        self.mad = mad
        self.pulse_frames = pulse_frames
        self.subject = subject
        self.runs: list[tuple[int, int]] = []
        self._buf: dict[int, np.ndarray] = {}
        self._start = 0
        self._last = 0
        self._cursor = 0
        self._tiles: np.ndarray | None = None
        self._anchor: np.ndarray | None = None
        self._has_texture = False
        self._n = 0

    def _begin(self, idx: int) -> None:
        from reelforge.qa.vqa_gate import background_tiles

        self._start = idx
        self._last = idx
        self._cursor = idx + 1
        self._anchor = self._buf[idx]
        self._tiles = background_tiles(self._anchor)
        self._has_texture = int(self._tiles.sum()) >= 26

    def _advance_from_buf(self, up_to: int) -> None:
        from reelforge.qa.vqa_gate import background_change

        while self._cursor <= up_to:
            i = self._cursor
            if not self._has_texture or i - self._last > self.pulse_frames + 1:
                if self._last - self._start + 1 > self.limit:
                    self.runs.append((self._start, self._last))
                next_start = self._last + 1
                for k in [k for k in self._buf if k < next_start]:
                    del self._buf[k]
                if next_start > up_to:
                    self._anchor = None
                    return
                self._begin(next_start)
                continue
            if background_change(self._buf[i], self._anchor, self._tiles, self.mad) <= self.subject:
                self._last = i
            self._cursor += 1
        keep_from = self._last + 1
        for k in [k for k in self._buf if k < keep_from and k != self._start]:
            del self._buf[k]

    def push(self, frame: np.ndarray) -> None:
        if self.limit <= 0:
            self._n += 1
            return
        i = self._n
        self._n += 1
        self._buf[i] = frame.copy()
        if self._anchor is None:
            self._begin(i)
            return
        self._advance_from_buf(i)

    def finish(self) -> list[tuple[int, int]]:
        if self.limit <= 0 or self._n == 0:
            return []
        while self._anchor is not None and self._start < self._n:
            if self._last - self._start + 1 > self.limit:
                self.runs.append((self._start, self._last))
            next_start = self._last + 1
            if next_start >= self._n:
                break
            for k in [k for k in self._buf if k < next_start]:
                del self._buf[k]
            self._begin(next_start)
            self._advance_from_buf(self._n - 1)
        self._buf.clear()
        return self.runs


class DuplicateTracker:
    """Exact streaming equivalent of `vqa_gate.duplicate_frames` in O(1) memory."""

    def __init__(self, mad: float, ratio: float, *, card_boxes: list[CardMaskBox] | None = None):
        self.mad = mad
        self.ratio = ratio
        self.card_boxes = card_boxes
        self._prev: np.ndarray | None = None
        self._diffs: list[float] = []
        self._count = 0

    def push(self, frame: np.ndarray) -> None:
        idx = self._count
        if self._prev is not None:
            diff = np.abs(frame.astype(np.int16) - self._prev.astype(np.int16))
            if self.card_boxes:
                cm = card_mask_for_frames(self.card_boxes, frame.shape, idx, idx - 1)
                outside = ~cm
                d_val = float(diff[outside].mean()) if outside.any() else 0.0
            else:
                d_val = float(diff.mean())
            self._diffs.append(d_val)
        self._prev = frame
        self._count += 1

    def finish(self, *, cadence_spans: list[tuple[int, int, int]] | None = None) -> list[int]:
        if not self._diffs:
            return []
        d = np.asarray(self._diffs, dtype=np.float64)
        near = np.minimum(np.r_[d[1:], d[-1:]], np.r_[d[:1], d[:-1]])
        raw = [int(i) + 1 for i in np.flatnonzero((d < self.mad) | (d < self.ratio * near))]
        return filter_cadence_duplicates(raw, cadence_spans)


class _TurnFlashState:
    """Streaming state for WCAG `turns()` + `flashes()` in O(fps) memory (~14 KB)."""

    def __init__(self, fps: float, step: float, *, dark_limit: float | None = None, use_pure: bool = False):
        self.n = max(1, round(fps))
        self.together = max(1, round(fps / 8))
        self.step = step
        self.dark_limit = dark_limit
        self.use_pure = use_pure
        self._init = False
        self.max_val = 0.0
        self.max_at = 0
        self.count = 0

    def push(self, val: np.ndarray, pure: np.ndarray | None = None) -> float:
        i = self.count
        self.count += 1
        if not self._init:
            rows, cols = val.shape
            self.field = (max(1, round(cols / 3)), max(1, round(rows / 3)))
            self.low = val.copy()
            self.high = val.copy()
            self.way = np.zeros((rows, cols), np.int8)
            self.low_pure = pure.copy() if self.use_pure and pure is not None else None
            self.high_pure = pure.copy() if self.use_pure and pure is not None else None
            self.last = np.zeros((rows, cols), np.float32)
            self.age = np.full((rows, cols), self.n)
            self.state = np.zeros((rows, cols), np.int8)
            self.recent = np.zeros((rows, cols), np.int32)
            self.window: deque[np.ndarray] = deque()
            self._init = True
            t = np.zeros((rows, cols), np.int8)
        else:
            new_low = val <= self.low
            new_high = val >= self.high
            self.low = np.minimum(self.low, val)
            self.high = np.maximum(self.high, val)
            if self.use_pure and pure is not None:
                self.low_pure = np.where(new_low, pure, self.low_pure)
                self.high_pure = np.where(new_high, pure, self.high_pure)
                up = (self.way <= 0) & (val - self.low >= self.step) & (pure | self.low_pure)
                down = (self.way >= 0) & (self.high - val >= self.step) & (pure | self.high_pure) & ~up
            else:
                up = (self.way <= 0) & (val - self.low >= self.step) & (self.low < self.dark_limit if self.dark_limit is not None else True)
                down = (self.way >= 0) & (self.high - val >= self.step) & (val < self.dark_limit if self.dark_limit is not None else True) & ~up
            turned = up | down
            self.way[up], self.way[down] = 1, -1
            t = np.where(turned, self.way, 0).astype(np.int8)
            reset_low = turned | ((self.way < 0) & (val <= self.low))
            reset_high = turned | ((self.way > 0) & (val >= self.high))
            self.low = np.where(reset_low, val, self.low)
            self.high = np.where(reset_high, val, self.high)
            if self.use_pure and pure is not None:
                self.low_pure = np.where(reset_low, pure, self.low_pure)
                self.high_pure = np.where(reset_high, pure, self.high_pure)

        self.last = np.where(t != 0, t, self.last).astype(np.float32)
        self.age = np.where(t != 0, 0, self.age + 1)
        share = cv2.boxFilter(np.where(self.age < self.together, self.last, 0).astype(np.float32), -1, self.field, borderType=cv2.BORDER_CONSTANT)
        now = np.where(share >= 0.25 - 1e-4, 1, np.where(share <= -0.25 + 1e-4, -1, 0))
        ev = (now != 0) & (now != self.state)
        self.state = np.where(ev, now, self.state)
        self.recent += ev
        self.window.append(ev)
        if len(self.window) > self.n:
            self.recent -= self.window.popleft()
        cur = float(self.recent.max()) / 2.0
        if cur > self.max_val:
            self.max_val = cur
            self.max_at = i
        return cur


def stream_flash(frames: Iterator[np.ndarray], fps: float) -> tuple[float, int, float]:
    """Streaming WCAG flash detector. Returns `(worst_flashes, at_frame, worst_red)` in < 2 MB RAM."""
    from reelforge.qa.flash_gate import tiles

    plain = _TurnFlashState(fps, 0.1, dark_limit=0.8)
    warm = _TurnFlashState(fps, 20.0, use_pure=True)
    worst_val, worst_at = 0.0, 0
    for idx, f in enumerate(frames):
        light, red, pure = tiles(f)
        p = plain.push(light)
        w = warm.push(red, pure)
        m = p if p >= w else w
        if m > worst_val:
            worst_val, worst_at = m, idx
    return worst_val, worst_at, warm.max_val


def detect_gradual_cuts(
    gray_block: np.ndarray,
    hard_cuts: Sequence[int] = (),
    *,
    span: int = 12,
    sim_thresh: float = 0.50,
    min_gap: int = 12,
) -> list[int]:
    """Detect gradual dissolve / whip-pan transitions over `span` frames not already caught as hard cuts."""
    n = len(gray_block)
    if n <= span + 2:
        return []
    from reelforge.qa.structure_gate import _similarity_half

    half = [cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for x in gray_block]
    hard_set = set(hard_cuts)
    found: list[int] = []
    i = span // 2
    while i < n - span // 2:
        if any(abs(i - hc) <= span for hc in hard_set) or any(abs(i - fc) < min_gap for fc in found):
            i += 1
            continue
        before = half[i - span // 2]
        after = half[i + span // 2]
        long_sim = _similarity_half(before, after)
        if long_sim < sim_thresh:
            # Verify smooth inter-frame steps across the transition (dissolve/whip) rather than one noisy frame
            local_sims = [_similarity_half(half[k], half[k + 1]) for k in range(i - span // 2, i + span // 2)]
            if local_sims and min(local_sims) >= 0.40 and float(np.mean(local_sims)) < 0.995:
                # Pick center of steepest change inside window
                steep = int(np.argmin(local_sims))
                found.append(i - span // 2 + steep + 1)
                i += min_gap
                continue
        i += 2
    return found


def stream_cuts(
    frames: Iterator[np.ndarray],
    *,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = OVERLAP,
    detect_gradual: bool = False,
) -> list[int]:
    """Chunked cut detection matching `structure_gate.detect_cuts` with bounded memory and optional dissolve/whip detection."""
    from reelforge.qa.structure_gate import detect_cuts

    eff_overlap = max(overlap, 16) if detect_gradual else overlap
    out: set[int] = set()
    for start_idx, block, tail_len, is_last in iter_chunks(frames, chunk_size=chunk_size, overlap=eff_overlap):
        hard = detect_cuts(block)
        margin = min(4, tail_len)
        for c in hard:
            if c >= margin and (c < len(block) - 4 or is_last):
                out.add(start_idx + c)
        if detect_gradual:
            g_margin = min(8, tail_len)
            for c in detect_gradual_cuts(block, hard):
                if c >= g_margin and (c < len(block) - 8 or is_last):
                    out.add(start_idx + c)
    return sorted(out)


def run_gates_single_pass(
    video,
    *,
    vqa_t=None,
    struct_p=None,
    hook_p=None,
    rhythm_preset: str | None = None,
    rhythm_policy=None,
    timeline=None,
    words=None,
    font: str | None = None,
    need_vqa: bool = True,
    need_structure: bool = True,
    need_hook: bool = True,
    need_rhythm: bool = False,
    need_blueprint: bool = False,
    frame_iter: Iterator[np.ndarray] | None = None,
    info: dict | None = None,
    limits=None,
    policy=None,
    words_path=None,
) -> dict | tuple[dict, dict, dict]:
    """Single-pass BGR streaming QA bus feeding vqa, flash, structure, hook, rhythm, and blueprint in ONE decode."""
    from reelforge.media import decode, probe
    from reelforge.qa import flash_gate, hook_gate, structure_gate, visual_rhythm_gate, vqa_gate
    from reelforge.qa.vqa_gate import SMALL, active_crop_bounds, black_frames

    tuple_mode = limits is not None or policy is not None or words_path is not None
    if tuple_mode:
        vqa_t = vqa_t or limits
        struct_p = struct_p or policy
        words = words or words_path
        need_vqa = need_structure = need_hook = True
        need_rhythm = need_blueprint = False

    info = info or probe(video)
    num, den = map(int, info["fps"].split("/"))
    fps = num / den
    total = int(info["frames"])
    size = SMALL if info["width"] <= info["height"] else SMALL[::-1]
    aw, ah = size

    vt = vqa_t or vqa_gate.Thresholds(width=info["width"], height=info["height"], fps=max(1, round(fps)))
    sp = struct_p or structure_gate.StructurePolicy()
    hp = hook_p or hook_gate.HookPolicy()

    crop_y = active_crop_bounds(aw, ah, timeline)
    still_vqa = round(vt.max_static_s * vt.fps)
    frozen_vqa = round(vt.max_frozen_bg_s * vt.fps)
    still_struct = round(sp.max_static_s * fps)
    card_boxes = build_card_masks(timeline, aw, ah, crop_y=crop_y, font=font) if timeline is not None else None

    vqa_static_tr = StaticRunTracker(still_vqa, vt.static_mad, card_boxes=card_boxes) if need_vqa else None
    vqa_frozen_tr = FrozenBgTracker(frozen_vqa, vt.frozen_bg_mad, vt.pulse_frames) if need_vqa else None
    vqa_dup_tr = DuplicateTracker(vt.dup_mad, vt.dup_ratio, card_boxes=card_boxes) if need_vqa else None
    vqa_blacks: list[int] = []

    plain_fl = _TurnFlashState(fps, 0.1, dark_limit=0.8) if need_vqa else None
    warm_fl = _TurnFlashState(fps, 20.0, use_pure=True) if need_vqa else None
    fl_worst, fl_at = 0.0, 0

    same_static = need_vqa and need_structure and (still_vqa == still_struct) and (vt.static_mad == sp.static_mad)
    struct_static_tr = None if (same_static or not need_structure) else StaticRunTracker(still_struct, sp.static_mad, card_boxes=card_boxes)
    struct_hook_n = min(total, round(sp.hook_s * fps))
    struct_hook_diffs: list[float] = [0.0]
    prev_struct_hook: np.ndarray | None = None

    hook_black_n = min(total, round(hp.black_s * fps))
    hook_blacks: list[int] = []

    rhythm_hook_n = max(2, round(1.5 * fps))
    rhythm_hook_diffs: list[float] = []
    prev_rhythm_hook: np.ndarray | None = None
    tl_spans = [(c.first, c.last) for c in timeline.cuts] if timeline is not None else None
    tl_mid_set = {(a + b) // 2 for a, b in tl_spans} if tl_spans is not None else None
    mid_hists: dict[int, np.ndarray] = {}
    all_hists: list[np.ndarray] = []

    bp_hook_n = min(total, max(2, round(3.0 * fps)))
    bp_hook_diffs: list[float] = []
    bp_all_diffs: list[float] = []
    bp_bright_sum = 0.0
    bp_std_sum = 0.0
    bp_prev: np.ndarray | None = None
    bp_first_motion_s: float | None = None

    need_cuts = (need_structure and timeline is None) or (need_rhythm and timeline is None) or need_blueprint
    detected_cuts: set[int] = set()
    gray_tail: list[np.ndarray] = []
    rhythm_crop_y = crop_y
    rhythm_crop_checked = timeline is not None
    counted = 0

    src_iter = frame_iter if frame_iter is not None else decode(video, *size, gray=False)
    for start_idx, block_bgr, _tail_len, is_last in iter_chunks(src_iter, chunk_size=256, overlap=0):
        if need_rhythm and not rhythm_crop_checked:
            rhythm_crop_y = visual_rhythm_gate._detect_letterbox_crop(block_bgr)
            rhythm_crop_checked = True
        full_gray = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in block_bgr])
        active_gray = full_gray[:, crop_y[0] : crop_y[1]] if crop_y is not None else full_gray

        if need_cuts:
            cut_src = full_gray[:, rhythm_crop_y[0] : rhythm_crop_y[1]] if (rhythm_crop_y is not None and need_rhythm and timeline is None) else full_gray
            g_tail_len = len(gray_tail)
            g_block = np.concatenate([np.stack(gray_tail), cut_src], axis=0) if gray_tail else cut_src
            g_start = start_idx - g_tail_len
            for c in structure_gate.detect_cuts(g_block):
                if c >= min(4, g_tail_len) and (c < len(g_block) - 4 or is_last):
                    detected_cuts.add(g_start + c)
            gray_tail = list(g_block[-OVERLAP:])

        if need_vqa or need_hook:
            blk_offsets = black_frames(active_gray, vt.black_mean, vt.black_p99)
            for off in blk_offsets:
                f_idx = start_idx + off
                if need_vqa:
                    vqa_blacks.append(f_idx)
                if need_hook and f_idx < hook_black_n:
                    hook_blacks.append(f_idx)

        for j in range(len(block_bgr)):
            idx = start_idx + j
            bgr = block_bgr[j]
            g_act = active_gray[j]
            g_full = full_gray[j]

            if need_vqa:
                assert vqa_static_tr is not None and vqa_frozen_tr is not None and vqa_dup_tr is not None
                assert plain_fl is not None and warm_fl is not None
                vqa_static_tr.push(g_act)
                vqa_frozen_tr.push(g_act)
                vqa_dup_tr.push(g_act)
                light, red, pure = flash_gate.tiles(bgr)
                pf = plain_fl.push(light)
                wf = warm_fl.push(red, pure)
                m_fl = pf if pf >= wf else wf
                if m_fl > fl_worst:
                    fl_worst, fl_at = m_fl, idx

            if need_structure:
                if idx < struct_hook_n:
                    if prev_struct_hook is not None:
                        cm = card_mask_for_frames(card_boxes, g_act.shape, idx, idx - 1) if card_boxes is not None else None
                        _, eff = sparse_active_motion(g_act, prev_struct_hook, mad_thresh=sp.motion_mad, card_mask=cm)
                        struct_hook_diffs.append(eff)
                    prev_struct_hook = g_act
                if struct_static_tr is not None:
                    struct_static_tr.push(g_act)

            if need_rhythm:
                act_bgr = bgr[rhythm_crop_y[0] : rhythm_crop_y[1]] if rhythm_crop_y is not None else bgr
                if idx < rhythm_hook_n:
                    g_rh = g_full[rhythm_crop_y[0] : rhythm_crop_y[1]] if rhythm_crop_y is not None else g_full
                    if prev_rhythm_hook is not None:
                        rhythm_hook_diffs.append(float(np.abs(g_rh.astype(np.int16) - prev_rhythm_hook).mean()))
                    prev_rhythm_hook = g_rh
                if tl_mid_set is not None:
                    if idx in tl_mid_set:
                        mid_hists[idx] = visual_rhythm_gate._frame_hist(act_bgr)
                else:
                    all_hists.append(visual_rhythm_gate._frame_hist(act_bgr))

            if need_blueprint:
                bp_bright_sum += float(g_full.mean())
                bp_std_sum += float(g_full.std())
                if bp_prev is not None:
                    d_bp = float(np.abs(g_full.astype(np.int16) - bp_prev).mean())
                    bp_all_diffs.append(d_bp)
                    if idx < bp_hook_n:
                        bp_hook_diffs.append(d_bp)
                    if bp_first_motion_s is None and d_bp > 0.8:
                        bp_first_motion_s = round((idx - 1) / fps, 3)
                bp_prev = g_full

            counted += 1

    cuts_sorted = sorted(detected_cuts)
    bus: dict = {"info": info, "total_frames": counted, "detected_cuts": cuts_sorted}
    if need_vqa:
        assert vqa_static_tr is not None and vqa_frozen_tr is not None and vqa_dup_tr is not None and warm_fl is not None
        vqa_static_runs = vqa_static_tr.finish()
        fl_fails = (
            [f"FLASH_LIMIT: {fl_worst:g} flashes in the second that ends at {fl_at * den / num:.2f} s, maximum {flash_gate.MAX_FLASHES} (WCAG 2.3.1)"]
            if fl_worst > flash_gate.MAX_FLASHES
            else []
        )
        bus |= {
            "vqa_static_runs": vqa_static_runs,
            "vqa_frozen_runs": vqa_frozen_tr.finish() if frozen_vqa else [],
            "vqa_blacks": vqa_blacks,
            "vqa_dup_tr": vqa_dup_tr,
            "flash": {"most_in_one_second": fl_worst, "red": float(warm_fl.max_val), "limit": flash_gate.MAX_FLASHES, "fails": fl_fails},
        }
    if need_structure:
        bus |= {
            "struct_hook_diffs": struct_hook_diffs,
            "struct_static_runs": bus["vqa_static_runs"] if same_static else struct_static_tr.finish(),  # type: ignore[union-attr]
        }
    if need_hook:
        bus |= {"hook_black": hook_blacks, "hook_black_s": hp.black_s}
    if need_rhythm:
        if tl_spans is not None:
            r_spans = tl_spans
            r_hists = [mid_hists[(a + b) // 2] for a, b in r_spans]
        else:
            edges = [0, *cuts_sorted, counted]
            r_spans = [(a, b - 1) for a, b in zip(edges, edges[1:]) if b > a]
            r_hists = [all_hists[(a + b) // 2] for a, b in r_spans]
        bus |= {"rhythm_spans": r_spans, "rhythm_hists": r_hists, "rhythm_hook_diffs": rhythm_hook_diffs}
    if need_blueprint:
        bus["blueprint_video"] = {
            "counted": counted,
            "cuts": cuts_sorted,
            "hook_diffs": bp_hook_diffs,
            "all_diffs": bp_all_diffs,
            "bright_sum": bp_bright_sum,
            "std_sum": bp_std_sum,
            "first_motion_s": bp_first_motion_s,
            "hook_n": bp_hook_n,
        }

    def _accepts_bus(fn) -> bool:
        params = inspect.signature(fn).parameters
        return "_bus" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    out: dict = {"bus": bus}
    if need_vqa:
        if _accepts_bus(vqa_gate.run_gate):
            out["vqa"] = vqa_gate.run_gate(video, vt, timeline=timeline, _bus=bus)
        else:
            out["vqa"] = vqa_gate.run_gate(video, vt)
    if need_structure:
        if _accepts_bus(structure_gate.run_gate):
            out["structure"] = structure_gate.run_gate(video, sp, timeline=timeline, font=font, _bus=bus)
        else:
            out["structure"] = structure_gate.run_gate(video, sp)
    if need_hook:
        if _accepts_bus(hook_gate.run_gate):
            out["hook"] = hook_gate.run_gate(video, timeline=timeline, words=words, policy=hp, _bus=bus)
        else:
            out["hook"] = hook_gate.run_gate(video, timeline, words)
    if need_rhythm:
        out["rhythm"] = visual_rhythm_gate.check_video(
            video,
            preset=rhythm_preset or "viral_short",  # type: ignore[arg-type]
            policy=rhythm_policy,
            _bus=bus,
        )
    if tuple_mode:
        return out["vqa"], out["structure"], out["hook"]
    return out
