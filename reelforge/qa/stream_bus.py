'Physical Foley loudness, material-proxy and mix realism gate.'
from __future__ import annotations

import argparse
import inspect
import json
import math
import re
import sys
import wave
from collections import deque
from collections.abc import Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from reelforge.backends.base import Strict
from reelforge.media import decode, probe, run, tool

CHUNK_SIZE, OVERLAP, CardMaskBox = (1024, 8, tuple[int, int, int, tuple[int, int, int, int], tuple[int, int, int, int]])
def flat_tile_share(gray: np.ndarray, *, tile: int=8, max_var: float=4.0) -> float:
    h, w = gray.shape[:2]
    th, tw = (h // tile, w // tile)
    if th == 0 or tw == 0:
        return 0.0
    return ((blocks := gray[:th * tile, :tw * tile].reshape(th, tile, tw, tile).astype(np.float32)), (mean := blocks.mean(axis=(1, 3))), (var := ((blocks * blocks).mean(axis=(1,
      3)) - mean * mean)), float((var <= max_var).mean()))[-1]
def build_card_masks(timeline, width: int, height: int, *, crop_y: tuple[int, int] | None=None, font: str | None=None) -> list[CardMaskBox]:
    if timeline is None or not getattr(timeline, 'cards', ()):
        return []
    from reelforge.post.master_assembler import CardLayer, captions
    _ = ((sx := (width / max(1, timeline.width))), (sy := (height / max(1, timeline.height))))
    cy0, cy1 = crop_y if crop_y is not None else (0, height)
    _ = ((out_h := max(1, cy1 - cy0)), (boxes := []))
    for card in timeline.cards:
        if card.mode == 'karaoke' and (not card.words or not card.words.is_file()):
            continue
        for part, words in captions(card, timeline.fps):
            _ = ((layer := CardLayer(part, timeline, font, words)), (margin := (layer.rim + layer.stroke)), (motion_kind := getattr(part, 'motion', 'none')))
            for lx0, ly0, lx1, ly1 in layer.lines:
                _ = ((ax0 := max(0, int(math.floor((lx0 - margin) * sx)))), (ay0 := max(0, int(math.floor((ly0 - margin) * sy)) - cy0)), (ax1 := min(width, int(math.ceil((lx1 +
                margin) * sx)))), (ay1 := min(out_h, int(math.ceil((ly1 + margin) * sy)) - cy0)))
                if motion_kind == 'slam':
                    _ = (
                        (pad_x := int(math.ceil(0.2 * max(1, lx1 - lx0) * sx))),
                        (pad_y := int(math.ceil(0.2 * max(1, ly1 - ly0) * sy))),
                        (mx0 := max(0, ax0 - pad_x)),
                        (my0 := max(0, ay0 - pad_y)),
                        (mx1 := min(width, ax1 + pad_x)),
                        (my1 := min(out_h, ay1 + pad_y)),
                    )
                elif motion_kind == 'stagger':
                    shift_px, (mx0, my0, mx1) = (max(layer.shift, round(0.3 * max(1, ly1 - ly0))), (ax0, ay0, ax1))
                    my1 = min(out_h, int(math.ceil((ly1 + margin + shift_px) * sy)) - cy0)
                else:
                    (mx0, my0, mx1), my1 = ((ax0, ay0, ax1), min(out_h, int(math.ceil((ly1 + margin + layer.shift) * sy)) - cy0))
                _ = boxes.append((part.first, part.last, part.settled, (ax0, ay0, ax1, max(ay0, ay1)), (mx0, my0, mx1, my1))) if mx1 > mx0 and my1 > my0 else None
    return boxes
def card_mask_for_frames(boxes: list[CardMaskBox], shape: tuple[int, int], *indices: int) -> np.ndarray:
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
def sparse_active_motion(frame: np.ndarray, anchor: np.ndarray, *, mad_thresh: float, card_mask: np.ndarray | None=None) -> tuple[bool, float]:
    if flat_tile_share(frame) < 0.8 or flat_tile_share(anchor) < 0.8:
        diff = np.abs(frame.astype(np.int16) - anchor.astype(np.int16))
        if card_mask is not None:
            outside = ~card_mask
            if not outside.any():
                return (False, 0.0)
            mad = float(diff[outside].mean())
        else:
            mad = float(diff.mean())
        return (mad > mad_thresh, mad)
    diff = np.abs(frame.astype(np.int16) - anchor.astype(np.int16))
    if card_mask is not None:
        outside = ~card_mask
        if not outside.any():
            return (False, 0.0)
        return ((vals := diff[outside]), (out_mad := float(vals.mean())), (active_px := int((vals >= 12).sum())), (k := max(1, vals.size // 50)), (top2_mean := float(np.partition(
          vals, vals.size - k)[-k:].mean())), (stroke_moving := (active_px >= 200 and top2_mean > 12.0)), (moving := (stroke_moving or out_mad > mad_thresh)), (eff := (max(
          out_mad, mad_thresh + 0.5) if stroke_moving else out_mad)), (moving, eff))[-1]
    _ = ((active_mask := (diff >= 12)), (active_px := int(active_mask.sum())), (flat := diff.ravel()), (k := max(1, flat.size // 50)), (top2_mean := float(np.partition(flat,
      flat.size - k)[-k:].mean())), (bands := np.array_split(active_mask, 12, axis=0)), (counts := [int(b.sum()) for b in bands]), (best_pair_idx := max(range(11), key=lambda j:
      counts[j] + counts[j + 1])), (rem_after_top2_adj := (active_px - (counts[best_pair_idx] + counts[best_pair_idx + 1]))), (band_min := max(20, int(0.12 * active_px))), (
      active_bands := sum(1 for c in counts if c >= band_min)), (spread_ok := (active_bands >= 3 or rem_after_top2_adj >= 120)))
    if active_px >= 200 and top2_mean > 12.0 and spread_ok:
        return ((mad := float(flat.mean())), (True, max(mad, mad_thresh + 0.5)))[-1]
    if active_px > 0 and (not spread_ok):
        return ((diff_bands := np.array_split(diff, 12, axis=0)), (outside_parts := [b[b < 12] for j, b in enumerate(diff_bands) if j not in (best_pair_idx, best_pair_idx + 1)]),
          (out_mad := float(sum(float(b.sum()) for b in outside_parts) / max(1, sum(b.size for b in outside_parts)))), (out_mad > mad_thresh, out_mad))[-1]
    return ((mad := float(flat.mean())), (mad > mad_thresh, mad))[-1]
def filter_cadence_duplicates(raw_dups: list[int], cadence_spans: list[tuple[int, int, int]] | None) -> list[int]:
    if not raw_dups or not cadence_spans:
        return raw_dups
    def cut_info(idx: int) -> tuple[int, int]:
        for ci, (a, b, k) in enumerate(cadence_spans):
            if a <= idx <= b:
                return (ci, k)
        return (-1, 1)
    _ = ((out := []), (prev_i := (-2)), (prev_ci := (-999)), (run := 0))
    for i in raw_dups:
        ci, k = cut_info(i)
        if i == prev_i + 1 and ci == prev_ci:
            run += 1
        else:
            run = 1
        prev_i, prev_ci = (i, ci)
        _ = out.append(i) if run >= k else None
    return out
def iter_chunks(frames: Iterator[np.ndarray], *, chunk_size: int=CHUNK_SIZE, overlap: int=OVERLAP) -> Iterator[tuple[int, np.ndarray, int, bool]]:
    if chunk_size < 1 or overlap < 0:
        raise ValueError('chunk_size must be >= 1 and overlap >= 0')
    _ = ((it := iter(frames)), (tail := []), (at := 0), (peek := next(it, None)))
    while peek is not None:
        new, peek = ([peek, *islice(it, chunk_size - 1)], next(it, None))
        _ = ((block := np.stack([*tail, *new])), (start_idx := (at - len(tail))), (is_last := (peek is None)))
        yield (start_idx, block, len(tail), is_last)
        at += len(new)
        tail = list(block[-overlap:]) if overlap else []
class StaticRunTracker:
    def __init__(self, limit: int, mad: float, *, card_boxes: list[CardMaskBox] | None=None):
        _ = (setattr(self, 'limit', limit), setattr(self, 'mad', mad), setattr(self, 'card_boxes', card_boxes), setattr(self, 'start', 0))
        self.anchor: np.ndarray | None = None
        self.count = 0
        self.runs: list[tuple[int, int]] = []
    def push(self, frame: np.ndarray) -> None:
        i = self.count
        if self.anchor is None:
            _ = (setattr(self, 'anchor', frame.copy()), setattr(self, 'start', 0))
        else:
            cm = card_mask_for_frames(self.card_boxes, frame.shape, i, self.start) if self.card_boxes is not None else None
            moving, _ = sparse_active_motion(frame, self.anchor, mad_thresh=self.mad, card_mask=cm)
            if moving:
                _ = (self.runs.append((self.start, i - 1)) if i - self.start > self.limit else None, setattr(self, 'start', i), setattr(self, 'anchor', frame.copy()))
        self.count += 1
    def finish(self) -> list[tuple[int, int]]:
        return (self.runs.append((self.start, self.count - 1)) if self.count > 0 and self.count - self.start > self.limit else None, self.runs)[-1]
class FrozenBgTracker:
    def __init__(self, limit: int, mad: float=0.8, pulse_frames: int=4, subject: float=0.35):
        _ = (setattr(self, 'limit', limit), setattr(self, 'mad', mad), setattr(self, 'pulse_frames', pulse_frames), setattr(self, 'subject', subject))
        self.runs: list[tuple[int, int]] = []
        self._buf: dict[int, np.ndarray] = {}
        _ = (setattr(self, '_start', 0), setattr(self, '_last', 0), setattr(self, '_cursor', 0))
        self._tiles: np.ndarray | None = None
        self._anchor: np.ndarray | None = None
        _ = (setattr(self, '_has_texture', False), setattr(self, '_n', 0))
    def _begin(self, idx: int) -> None:
        from reelforge.qa.vqa_gate import background_tiles
        _ = (setattr(self, '_start', idx), setattr(self, '_last', idx), setattr(self, '_cursor', idx + 1), setattr(self, '_anchor', self._buf[idx]), setattr(self, '_tiles',
          background_tiles(self._anchor)), setattr(self, '_has_texture', int(self._tiles.sum()) >= 26))
    def _advance_from_buf(self, up_to: int) -> None:
        from reelforge.qa.vqa_gate import background_change
        while self._cursor <= up_to:
            i = self._cursor
            if not self._has_texture or i - self._last > self.pulse_frames + 1:
                _ = (self.runs.append((self._start, self._last)) if self._last - self._start + 1 > self.limit else None, (next_start := (self._last + 1)))
                for k in [k for k in self._buf if k < next_start]:
                    del self._buf[k]
                if next_start > up_to:
                    return (setattr(self, '_anchor', None), None)[-1]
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
            return (self._begin(i), None)[-1]
        self._advance_from_buf(i)
    def finish(self) -> list[tuple[int, int]]:
        if self.limit <= 0 or self._n == 0:
            return []
        while self._anchor is not None and self._start < self._n:
            _ = (self.runs.append((self._start, self._last)) if self._last - self._start + 1 > self.limit else None, (next_start := (self._last + 1)))
            if next_start >= self._n:
                break
            for k in [k for k in self._buf if k < next_start]:
                del self._buf[k]
            _ = (self._begin(next_start), self._advance_from_buf(self._n - 1))
        return (self._buf.clear(), self.runs)[-1]
class DuplicateTracker:
    def __init__(self, mad: float, ratio: float, *, card_boxes: list[CardMaskBox] | None=None):
        _ = (setattr(self, 'mad', mad), setattr(self, 'ratio', ratio), setattr(self, 'card_boxes', card_boxes))
        self._prev: np.ndarray | None = None
        self._diffs: list[float] = []
        self._count = 0
    def push(self, frame: np.ndarray) -> None:
        idx = self._count
        if self._prev is not None:
            diff = np.abs(frame.astype(np.int16) - self._prev.astype(np.int16))
            if self.card_boxes:
                _ = ((cm := card_mask_for_frames(self.card_boxes, frame.shape, idx, idx - 1)), (outside := (~cm)), (d_val := (float(diff[outside].mean()) if outside.any() else
                0.0)))
            else:
                d_val = float(diff.mean())
            self._diffs.append(d_val)
        self._prev = frame
        self._count += 1
    def finish(self, *, cadence_spans: list[tuple[int, int, int]] | None=None) -> list[int]:
        if not self._diffs:
            return []
        return ((d := np.asarray(self._diffs, dtype=np.float64)), (near := np.minimum(np.r_[d[1:], d[-1:]], np.r_[d[:1], d[:-1]])), (raw := [int(i) + 1 for i in np.flatnonzero((
          d < self.mad) | (d < self.ratio * near))]), filter_cadence_duplicates(raw, cadence_spans))[-1]
class _TurnFlashState:
    def __init__(self, fps: float, step: float, *, dark_limit: float | None=None, use_pure: bool=False):
        _ = (setattr(self, 'n', max(1, round(fps))), setattr(self, 'together', max(1, round(fps / 8))), setattr(self, 'step', step), setattr(self, 'dark_limit', dark_limit),
          setattr(self, 'use_pure', use_pure), setattr(self, '_init', False), setattr(self, 'max_val', 0.0), setattr(self, 'max_at', 0), setattr(self, 'count', 0))
    def push(self, val: np.ndarray, pure: np.ndarray | None=None) -> float:
        i = self.count
        self.count += 1
        if not self._init:
            rows, cols = val.shape
            _ = (setattr(self, 'field', (max(1, round(cols / 3)), max(1, round(rows / 3)))), setattr(self, 'low', val.copy()), setattr(self, 'high', val.copy()), setattr(self,
              'way', np.zeros((rows, cols), np.int8)), setattr(self, 'low_pure', pure.copy() if self.use_pure and pure is not None else None), setattr(self, 'high_pure',
              pure.copy() if self.use_pure and pure is not None else None), setattr(self, 'last', np.zeros((rows, cols), np.float32)), setattr(self, 'age', np.full((rows, cols),
              self.n)), setattr(self, 'state', np.zeros((rows, cols), np.int8)), setattr(self, 'recent', np.zeros((rows, cols), np.int32)))
            self.window: deque[np.ndarray] = deque()
            _ = (setattr(self, '_init', True), (t := np.zeros((rows, cols), np.int8)))
        else:
            _ = ((new_low := (val <= self.low)), (new_high := (val >= self.high)), setattr(self, 'low', np.minimum(self.low, val)), setattr(self, 'high', np.maximum(self.high,
              val)))
            if self.use_pure and pure is not None:
                _ = (setattr(self, 'low_pure', np.where(new_low, pure, self.low_pure)), setattr(self, 'high_pure', np.where(new_high, pure, self.high_pure)), (up := ((self.way <=
                0) & (val - self.low >= self.step) & (pure | self.low_pure))), (down := ((self.way >= 0) & (self.high - val >= self.step) & (pure | self.high_pure) & ~up)))
            else:
                _ = ((up := ((self.way <= 0) & (val - self.low >= self.step) & (self.low < self.dark_limit if self.dark_limit is not None else True))), (down := ((self.way >= 0) &
                (self.high - val >= self.step) & (val < self.dark_limit if self.dark_limit is not None else True) & ~up)))
            turned = up | down
            self.way[up], self.way[down] = (1, -1)
            _ = ((t := np.where(turned, self.way, 0).astype(np.int8)), (reset_low := (turned | (self.way < 0) & (val <= self.low))), (reset_high := (turned | (self.way > 0) & (
              val >= self.high))), setattr(self, 'low', np.where(reset_low, val, self.low)), setattr(self, 'high', np.where(reset_high, val, self.high)))
            if self.use_pure and pure is not None:
                _ = (setattr(self, 'low_pure', np.where(reset_low, pure, self.low_pure)), setattr(self, 'high_pure', np.where(reset_high, pure, self.high_pure)))
        _ = (setattr(self, 'last', np.where(t != 0, t, self.last).astype(np.float32)), setattr(self, 'age', np.where(t != 0, 0, self.age + 1)), (share := cv2.boxFilter(np.where(
          self.age < self.together, self.last, 0).astype(np.float32), -1, self.field, borderType=cv2.BORDER_CONSTANT)), (now := np.where(share >= 0.25 - 0.0001, 1, np.where(
          share <= -0.25 + 0.0001, -1, 0))), (ev := ((now != 0) & (now != self.state))), setattr(self, 'state', np.where(ev, now, self.state)))
        self.recent += ev
        self.window.append(ev)
        if len(self.window) > self.n:
            self.recent -= self.window.popleft()
        cur = float(self.recent.max()) / 2.0
        if cur > self.max_val:
            _ = (setattr(self, 'max_val', cur), setattr(self, 'max_at', i))
        return cur
def stream_flash(frames: Iterator[np.ndarray], fps: float) -> tuple[float, int, float]:
    from reelforge.qa.flash_gate import tiles
    _ = ((plain := _TurnFlashState(fps, 0.1, dark_limit=0.8)), (warm := _TurnFlashState(fps, 20.0, use_pure=True)))
    worst_val, worst_at = (0.0, 0)
    for idx, f in enumerate(frames):
        light, red, pure = tiles(f)
        _ = ((p := plain.push(light)), (w := warm.push(red, pure)), (m := (p if p >= w else w)))
        if m > worst_val:
            worst_val, worst_at = (m, idx)
    return (worst_val, worst_at, warm.max_val)
def detect_gradual_cuts(gray_block: np.ndarray, hard_cuts: Sequence[int]=(), *, span: int=12, sim_thresh: float=0.5, min_gap: int=12) -> list[int]:
    n = len(gray_block)
    if n <= span + 2:
        return []
    from reelforge.qa.structure_gate import _similarity_half
    _ = ((half := [cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for x in gray_block]), (hard_set := set(hard_cuts)), (found := []), (i := (span // 2)))
    while i < n - span // 2:
        if any(abs(i - hc) <= span for hc in hard_set) or any(abs(i - fc) < min_gap for fc in found):
            i += 1
            continue
        _ = ((before := half[i - span // 2]), (after := half[i + span // 2]), (long_sim := _similarity_half(before, after)))
        if long_sim < sim_thresh:
            local_sims = [_similarity_half(half[k], half[k + 1]) for k in range(i - span // 2, i + span // 2)]
            if local_sims and min(local_sims) >= 0.4 and (float(np.mean(local_sims)) < 0.995):
                _ = ((steep := int(np.argmin(local_sims))), found.append(i - span // 2 + steep + 1))
                i += min_gap
                continue
        i += 2
    return found
def stream_cuts(frames: Iterator[np.ndarray], *, chunk_size: int=CHUNK_SIZE, overlap: int=OVERLAP, detect_gradual: bool=False) -> list[int]:
    from reelforge.qa.structure_gate import detect_cuts
    _ = ((eff_overlap := (max(overlap, 16) if detect_gradual else overlap)), (out := set()))
    for start_idx, block, tail_len, is_last in iter_chunks(frames, chunk_size=chunk_size, overlap=eff_overlap):
        _ = ((hard := detect_cuts(block)), (margin := min(4, tail_len)))
        for c in hard:
            _ = out.add(start_idx + c) if c >= margin and (c < len(block) - 4 or is_last) else None
        if detect_gradual:
            g_margin = min(8, tail_len)
            for c in detect_gradual_cuts(block, hard):
                _ = out.add(start_idx + c) if c >= g_margin and (c < len(block) - 8 or is_last) else None
    return sorted(out)
def run_gates_single_pass(video, *, vqa_t=None, struct_p=None, hook_p=None, rhythm_preset: str | None=None, rhythm_policy=None, timeline=None, words=None, font: str | None=None,
  need_vqa: bool=True, need_structure: bool=True, need_hook: bool=True, need_rhythm: bool=False, need_blueprint: bool=False, frame_iter: Iterator[np.ndarray] | None=None, info:
  dict | None=None, limits=None, policy=None, words_path=None) -> dict | tuple[dict, dict, dict]:
    from reelforge.media import decode, probe
    from reelforge.qa import flash_gate, hook_gate, structure_gate, visual_rhythm_gate, vqa_gate
    from reelforge.qa.vqa_gate import SMALL, active_crop_bounds, black_frames
    tuple_mode = limits is not None or policy is not None or words_path is not None
    if tuple_mode:
        _ = ((vqa_t := (vqa_t or limits)), (struct_p := (struct_p or policy)), (words := (words or words_path)))
        need_vqa = need_structure = need_hook = True
        need_rhythm = need_blueprint = False
    info = info or probe(video)
    num, den = map(int, info['fps'].split('/'))
    _ = ((fps := (num / den)), (total := int(info['frames'])), (size := (SMALL if info['width'] <= info['height'] else SMALL[::-1])))
    (aw, ah), vt, sp, hp = (size, vqa_t or vqa_gate.Thresholds(width=info['width'], height=info['height'], fps=max(1, round(fps))), struct_p or structure_gate.StructurePolicy(),
      hook_p or hook_gate.HookPolicy())
    _ = ((crop_y := active_crop_bounds(aw, ah, timeline)), (still_vqa := round(vt.max_static_s * vt.fps)), (frozen_vqa := round(vt.max_frozen_bg_s * vt.fps)), (
      still_struct := round(sp.max_static_s * fps)), (card_boxes := (build_card_masks(timeline, aw, ah, crop_y=crop_y, font=font) if timeline is not None else None)), (
      vqa_static_tr := (StaticRunTracker(still_vqa, vt.static_mad, card_boxes=card_boxes) if need_vqa else None)), (vqa_frozen_tr := (FrozenBgTracker(frozen_vqa, vt.frozen_bg_mad,
      vt.pulse_frames) if need_vqa else None)), (vqa_dup_tr := (DuplicateTracker(vt.dup_mad, vt.dup_ratio, card_boxes=card_boxes) if need_vqa else None)), (vqa_blacks := []), (
      plain_fl := (_TurnFlashState(fps, 0.1, dark_limit=0.8) if need_vqa else None)), (warm_fl := (_TurnFlashState(fps, 20.0, use_pure=True) if need_vqa else None)))
    (fl_worst, fl_at), same_static = ((0.0, 0), need_vqa and need_structure and (still_vqa == still_struct) and (vt.static_mad == sp.static_mad))
    _ = ((struct_static_tr := (None if same_static or not need_structure else StaticRunTracker(still_struct, sp.static_mad, card_boxes=card_boxes))), (struct_hook_n := min(total,
      round(sp.hook_s * fps))), (struct_hook_diffs := [0.0]), (prev_struct_hook := None), (hook_black_n := min(total, round(hp.black_s * fps))), (hook_blacks := []), (
      rhythm_hook_n := max(2, round(1.5 * fps))), (rhythm_hook_diffs := []), (prev_rhythm_hook := None), (tl_spans := ([(c.first, c.last) for c in timeline.cuts] if timeline is
      not None else None)), (tl_mid_set := ({(a + b) // 2 for a, b in tl_spans} if tl_spans is not None else None)), (mid_hists := {}), (all_hists := []), (bp_hook_n := min(total,
      max(2, round(3.0 * fps)))), (bp_hook_diffs := []), (bp_all_diffs := []), (bp_bright_sum := 0.0), (bp_std_sum := 0.0), (bp_prev := None), (bp_first_motion_s := None), (
      need_cuts := (need_structure and timeline is None or (need_rhythm and timeline is None) or need_blueprint)), (detected_cuts := set()), (gray_tail := []), (
      rhythm_crop_y := crop_y), (rhythm_crop_checked := (timeline is not None)), (counted := 0), (src_iter := (frame_iter if frame_iter is not None else decode(video, *size,
      gray=False))))
    for start_idx, block_bgr, _tail_len, is_last in iter_chunks(src_iter, chunk_size=256, overlap=0):
        if need_rhythm and (not rhythm_crop_checked):
            _ = ((rhythm_crop_y := visual_rhythm_gate._detect_letterbox_crop(block_bgr)), (rhythm_crop_checked := True))
        _ = ((full_gray := np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in block_bgr])), (active_gray := (full_gray[:, crop_y[0]:crop_y[1]] if crop_y is not None else
          full_gray)))
        if need_cuts:
            _ = ((cut_src := (full_gray[:, rhythm_crop_y[0]:rhythm_crop_y[1]] if rhythm_crop_y is not None and need_rhythm and (timeline is None) else full_gray)), (
              g_tail_len := len(gray_tail)), (g_block := (np.concatenate([np.stack(gray_tail), cut_src], axis=0) if gray_tail else cut_src)), (g_start := (start_idx - g_tail_len))
              )
            for c in structure_gate.detect_cuts(g_block):
                _ = detected_cuts.add(g_start + c) if c >= min(4, g_tail_len) and (c < len(g_block) - 4 or is_last) else None
            gray_tail = list(g_block[-OVERLAP:])
        if need_vqa or need_hook:
            blk_offsets = black_frames(active_gray, vt.black_mean, vt.black_p99)
            for off in blk_offsets:
                _ = ((f_idx := (start_idx + off)), vqa_blacks.append(f_idx) if need_vqa else None, hook_blacks.append(f_idx) if need_hook and f_idx < hook_black_n else None)
        for j in range(len(block_bgr)):
            _ = ((idx := (start_idx + j)), (bgr := block_bgr[j]), (g_act := active_gray[j]), (g_full := full_gray[j]))
            if need_vqa:
                assert vqa_static_tr is not None and vqa_frozen_tr is not None and (vqa_dup_tr is not None)
                assert plain_fl is not None and warm_fl is not None
                _ = (vqa_static_tr.push(g_act), vqa_frozen_tr.push(g_act), vqa_dup_tr.push(g_act))
                light, red, pure = flash_gate.tiles(bgr)
                _ = ((pf := plain_fl.push(light)), (wf := warm_fl.push(red, pure)), (m_fl := (pf if pf >= wf else wf)))
                if m_fl > fl_worst:
                    fl_worst, fl_at = (m_fl, idx)
            if need_structure:
                if idx < struct_hook_n:
                    if prev_struct_hook is not None:
                        cm = card_mask_for_frames(card_boxes, g_act.shape, idx, idx - 1) if card_boxes is not None else None
                        _, eff = sparse_active_motion(g_act, prev_struct_hook, mad_thresh=sp.motion_mad, card_mask=cm)
                        struct_hook_diffs.append(eff)
                    prev_struct_hook = g_act
                _ = struct_static_tr.push(g_act) if struct_static_tr is not None else None
            if need_rhythm:
                act_bgr = bgr[rhythm_crop_y[0]:rhythm_crop_y[1]] if rhythm_crop_y is not None else bgr
                if idx < rhythm_hook_n:
                    _ = (
                        (g_rh := (g_full[rhythm_crop_y[0] : rhythm_crop_y[1]] if rhythm_crop_y is not None else g_full)),
                        rhythm_hook_diffs.append(float(np.abs(g_rh.astype(np.int16) - prev_rhythm_hook).mean())) if prev_rhythm_hook is not None else None,
                        (prev_rhythm_hook := g_rh),
                    )
                if tl_mid_set is not None:
                    if idx in tl_mid_set:
                        mid_hists[idx] = visual_rhythm_gate._frame_hist(act_bgr)
                else:
                    all_hists.append(visual_rhythm_gate._frame_hist(act_bgr))
            if need_blueprint:
                bp_bright_sum += float(g_full.mean())
                bp_std_sum += float(g_full.std())
                if bp_prev is not None:
                    _ = ((d_bp := float(np.abs(g_full.astype(np.int16) - bp_prev).mean())), bp_all_diffs.append(d_bp), bp_hook_diffs.append(d_bp) if idx < bp_hook_n else None)
                    if bp_first_motion_s is None and d_bp > 0.8:
                        bp_first_motion_s = round((idx - 1) / fps, 3)
                bp_prev = g_full
            counted += 1
    _ = ((cuts_sorted := sorted(detected_cuts)), (bus := {'info': info, 'total_frames': counted, 'detected_cuts': cuts_sorted}))
    if need_vqa:
        assert vqa_static_tr is not None and vqa_frozen_tr is not None and (vqa_dup_tr is not None) and (warm_fl is not None)
        _ = ((vqa_static_runs := vqa_static_tr.finish()), (fl_fails := ([f'FLASH_LIMIT: {fl_worst:g} flashes in the second that ends at ' +
          f'{fl_at * den / num:.2f} s, maximum {flash_gate.MAX_FLASHES}' + ' (WCAG 2.3.1)'] if fl_worst > flash_gate.MAX_FLASHES else [])))
        bus |= {'vqa_static_runs': vqa_static_runs, 'vqa_frozen_runs': vqa_frozen_tr.finish() if frozen_vqa else [], 'vqa_blacks': vqa_blacks, 'vqa_dup_tr': vqa_dup_tr, 'flash': {
          'most_in_one_second': fl_worst, 'red': float(warm_fl.max_val), 'limit': flash_gate.MAX_FLASHES, 'fails': fl_fails}}
    if need_structure:
        bus |= {'struct_hook_diffs': struct_hook_diffs, 'struct_static_runs': bus['vqa_static_runs'] if same_static else struct_static_tr.finish()}
    if need_hook:
        bus |= {'hook_black': hook_blacks, 'hook_black_s': hp.black_s}
    if need_rhythm:
        if tl_spans is not None:
            _ = ((r_spans := tl_spans), (r_hists := [mid_hists[(a + b) // 2] for a, b in r_spans]))
        else:
            edges = [0, *cuts_sorted, counted]
            _ = ((r_spans := [(a, b - 1) for a, b in zip(edges, edges[1:]) if b > a]), (r_hists := [all_hists[(a + b) // 2] for a, b in r_spans]))
        bus |= {'rhythm_spans': r_spans, 'rhythm_hists': r_hists, 'rhythm_hook_diffs': rhythm_hook_diffs}
    if need_blueprint:
        bus['blueprint_video'] = {'counted': counted, 'cuts': cuts_sorted, 'hook_diffs': bp_hook_diffs, 'all_diffs': bp_all_diffs, 'bright_sum': bp_bright_sum, 'std_sum':
          bp_std_sum, 'first_motion_s': bp_first_motion_s, 'hook_n': bp_hook_n}
    def _accepts_bus(fn) -> bool:
        return ((params := inspect.signature(fn).parameters), '_bus' in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()))[-1]
    out = {'bus': bus}
    if need_vqa:
        if _accepts_bus(vqa_gate.run_gate):
            out['vqa'] = vqa_gate.run_gate(video, vt, timeline=timeline, _bus=bus)
        else:
            out['vqa'] = vqa_gate.run_gate(video, vt)
    if need_structure:
        if _accepts_bus(structure_gate.run_gate):
            out['structure'] = structure_gate.run_gate(video, sp, timeline=timeline, font=font, _bus=bus)
        else:
            out['structure'] = structure_gate.run_gate(video, sp)
    if need_hook:
        if _accepts_bus(hook_gate.run_gate):
            out['hook'] = hook_gate.run_gate(video, timeline=timeline, words=words, policy=hp, _bus=bus)
        else:
            out['hook'] = hook_gate.run_gate(video, timeline, words)
    if need_rhythm:
        out['rhythm'] = visual_rhythm_gate.check_video(video, preset=rhythm_preset or 'viral_short', policy=rhythm_policy, _bus=bus)
    return (out['vqa'], out['structure'], out['hook']) if tuple_mode else out
SMALL, TILE, MAX_FLASHES, AREA = ((180, 320), 10, 3, 0.25)
_LINEAR = np.where((_x := (np.arange(256) / 255)) <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4).astype(np.float32)
def tiles(frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = frame_bgr.shape[:2]
    b, g, r = cv2.split(cv2.resize(_LINEAR[frame_bgr], (w // TILE, h // TILE), interpolation=cv2.INTER_AREA))
    return (0.2126 * r + 0.7152 * g + 0.0722 * b, np.maximum(r - g - b, 0) * 320, r >= 0.8 * (r + g + b + 1e-06))
def turns(x: np.ndarray, step: float, counts, *, pure: np.ndarray | None=None) -> np.ndarray:
    out, (low, high), way, low_pure, high_pure = (np.zeros(x.shape, np.int8), (x[0].copy(), x[0].copy()), np.zeros(x.shape[1:], np.int8), pure[0].copy() if pure is not None else
      None, pure[0].copy() if pure is not None else None)
    for i in range(1, len(x)):
        _ = ((v := x[i]), (new_low := (v <= low)), (new_high := (v >= high)))
        low, high = (np.minimum(low, v), np.maximum(high, v))
        if pure is not None:
            _ = ((p := pure[i]), (low_pure := np.where(new_low, p, low_pure)), (high_pure := np.where(new_high, p, high_pure)), (up := ((way <= 0) & (v - low >= step) & (p |
              low_pure) & counts(i, low))), (down := ((way >= 0) & (high - v >= step) & (p | high_pure) & counts(i, v) & ~up)))
        else:
            _ = ((up := ((way <= 0) & (v - low >= step) & counts(i, low))), (down := ((way >= 0) & (high - v >= step) & counts(i, v) & ~up)))
        turned = up | down
        way[up], way[down] = (1, -1)
        _ = (out.__setitem__(i, np.where(turned, way, 0)), (reset_low := (turned | (way < 0) & (v <= low))), (reset_high := (turned | (way > 0) & (v >= high))))
        low, high = (np.where(reset_low, v, low), np.where(reset_high, v, high))
        if pure is not None:
            _ = ((low_pure := np.where(reset_low, p, low_pure)), (high_pure := np.where(reset_high, p, high_pure)))
    return out
def flashes(turned: np.ndarray, fps: float) -> np.ndarray:
    n, together, (rows, columns) = (max(1, round(fps)), max(1, round(fps / 8)), turned.shape[1:])
    field, (last, age, state), (events, out), recent = ((max(1, round(columns / 3)), max(1, round(rows / 3))), (np.zeros((rows, columns), np.float32), np.full((rows, columns), n),
      np.zeros((rows, columns), np.int8)), (np.zeros(turned.shape, bool), np.zeros(len(turned))), np.zeros((rows, columns), np.int32))
    for i, t in enumerate(turned):
        last, age = (np.where(t != 0, t, last).astype(np.float32), np.where(t != 0, 0, age + 1))
        _ = ((share := cv2.boxFilter(np.where(age < together, last, 0).astype(np.float32), -1, field, borderType=cv2.BORDER_CONSTANT)), (now := np.where(share >= AREA - 0.0001, 1,
          np.where(share <= -AREA + 0.0001, -1, 0))), events.__setitem__(i, (now != 0) & (now != state)), (state := np.where(events[i], now, state)))
        recent += events[i]
        if i >= n:
            recent -= events[i - n]
        out[i] = recent.max() / 2
    return out
def run_gate(video, info: dict | None=None) -> dict:
    from .stream_bus import stream_flash
    info = info or probe(video)
    num, den = map(int, info['fps'].split('/'))
    _ = ((fps := (num / den)), (size := (SMALL if info['width'] <= info['height'] else SMALL[::-1])))
    most, at, warm_max = stream_flash(decode(video, *size), fps)
    return ((fails := ([f'FLASH_LIMIT: {most:g} flashes in the second that ends at ' + f'{at * den / num:.2f} s, maximum {MAX_FLASHES} (WCAG 2.3.1)'] if most > MAX_FLASHES else []
      )), {'most_in_one_second': most, 'red': float(warm_max), 'limit': MAX_FLASHES, 'fails': fails})[-1]
RATE, Material = (48000, Literal['soft_organic', 'liquid', 'crisp_contact', 'impact', 'ambience'])
CEILINGS: dict[str, dict[str, float]] = {'soft_organic': {'max_rms_dbfs': -26.0, 'max_peak_dbfs': -18.0, 'max_over_bgm_db': 3.0, 'max_hf_ratio': 0.45, 'max_sub80_ratio': 0.15},
  'ambience': {'max_rms_dbfs': -24.0, 'max_peak_dbfs': -16.0, 'max_over_bgm_db': 2.0, 'max_hf_ratio': 0.5, 'max_sub80_ratio': 0.25}, 'liquid': {'max_rms_dbfs': -18.0,
  'max_peak_dbfs': -10.0, 'max_over_bgm_db': 8.0, 'max_hf_ratio': 0.65, 'max_sub80_ratio': 0.2}, 'crisp_contact': {'max_rms_dbfs': -16.0, 'max_peak_dbfs': -8.0, 'max_over_bgm_db':
  10.0, 'max_hf_ratio': 0.7, 'max_sub80_ratio': 0.2}, 'impact': {'max_rms_dbfs': -12.0, 'max_peak_dbfs': -3.0, 'max_over_bgm_db': 14.0, 'max_hf_ratio': 0.8, 'max_sub80_ratio':
  0.85}}
MATERIAL_ALIASES: dict[str, Material] = {'husk': 'soft_organic', 'corn_husk': 'soft_organic', 'leaf': 'soft_organic', 'leaves': 'soft_organic', 'foliage': 'soft_organic', 'paper':
  'soft_organic', 'fabric': 'soft_organic', 'powder': 'soft_organic', 'seeds': 'soft_organic', 'grains': 'soft_organic', 'petals': 'soft_organic', 'brush': 'soft_organic', 'pour':
  'liquid', 'water': 'liquid', 'splash': 'liquid', 'drip': 'liquid', 'simmer': 'liquid', 'bubble': 'liquid', 'glass': 'crisp_contact', 'ceramic': 'crisp_contact', 'wood':
  'crisp_contact', 'stone': 'crisp_contact', 'ice': 'crisp_contact', 'pod': 'crisp_contact', 'snap': 'crisp_contact', 'slam': 'impact', 'thud': 'impact', 'boom': 'impact', 'drop':
  'impact', 'hit': 'impact', 'wind': 'ambience', 'room': 'ambience', 'ocean': 'ambience', 'field': 'ambience'}
BANNED_PROXIES: dict[str, tuple[str, ...]] = {'soft_organic': ('wrapper', 'plastic', 'chip_bag', 'cellophane', 'foil', 'crinkle_bag', 'metal_scrape', 'gunshot', 'explosion',
  'chop_wood'), 'liquid': ('wrapper', 'plastic', 'static_noise', 'white_noise', 'metal_clang', 'gunshot'), 'ambience': ('wrapper', 'plastic', 'alarm', 'siren', 'gunshot')}
class FoleyCue(Strict):
    id: str = Field(min_length=1)
    material: str = Field(min_length=1)
    source_name: str = ''
    stem: Path | None = None
    gain_dbfs: float | None = None
def resolve_material(name: str) -> Material:
    key = name.strip().lower().replace('-', '_').replace(' ', '_')
    if key in CEILINGS:
        return key
    if key in MATERIAL_ALIASES:
        return MATERIAL_ALIASES[key]
    raise ValueError(f"unknown foley material {name!r}; choose {', '.join(sorted(CEILINGS))} or an alias")
def _load_mono(path: Path) -> tuple[np.ndarray, int]:
    p = Path(path)
    if p.suffix.lower() == '.wav':
        try:
            with wave.open(str(p), 'rb') as w:
                if w.getsampwidth() == 2:
                    return (
                        (raw := w.readframes(w.getnframes())),
                        (x := (np.frombuffer(raw, "<i2").reshape(-1, w.getnchannels()).astype(np.float32) / 32768.0)),
                        (x.mean(axis=1), w.getframerate()),
                    )[-1]
        except (wave.Error, EOFError):
            pass
    return ((raw := run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', str(p), '-map', '0:a:0', '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-']).stdout), (np.frombuffer(raw,
      '<f4'), RATE))[-1]
def analyze_waveform(x: np.ndarray, sr: int=RATE) -> dict[str, float]:
    if len(x) == 0:
        return {'rms_dbfs': -120.0, 'peak_dbfs': -120.0, 'active_rms_dbfs': -120.0, 'sub80_ratio': 0.0, 'hf6k_ratio': 0.0}
    _ = ((x := np.asarray(x, dtype=np.float32)), (peak := float(np.max(np.abs(x)))), (rms := float(np.sqrt(np.mean(x * x)))), (win := max(1, sr // 20)), (n_win := (len(x) // win)))
    if n_win >= 1:
        _ = ((w := x[:n_win * win].reshape(n_win, win)), (win_rms := np.sqrt(np.mean(w * w, axis=1))), (active := win_rms[win_rms > 0.001]), (active_rms := (float(np.sqrt(np.mean(
          active * active))) if len(active) else rms)))
    else:
        active_rms = rms
    n_fft = min(len(x), sr * 4)
    if n_fft >= 64:
        _ = ((spec := (np.abs(np.fft.rfft(x[:n_fft] * np.hanning(n_fft))) ** 2)), (freqs := np.fft.rfftfreq(n_fft, 1.0 / sr)), (total := (float(spec.sum()) + 1e-12)), (sub80 := (
          float(spec[freqs < 80.0].sum()) / total)), (mid := (float(spec[(freqs >= 200.0) & (freqs <= 2000.0)].sum()) + 1e-12)), (hf6k := float(spec[freqs >= 6000.0].sum())), (
          hf_ratio := (hf6k / (hf6k + mid))))
    else:
        sub80, hf_ratio = (0.0, 0.0)
    def to_db(v: float) -> float:
        return round(20.0 * math.log10(max(v, 1e-06)), 2)
    return {'rms_dbfs': to_db(rms), 'active_rms_dbfs': to_db(active_rms), 'peak_dbfs': to_db(peak), 'sub80_ratio': round(sub80, 4), 'hf6k_ratio': round(hf_ratio, 4)}
def check_proxy_name(material: Material, source_name: str) -> list[str]:
    return ((low := re.sub('[^a-z0-9]+', '_', source_name.lower())), (banned := BANNED_PROXIES.get(material, ())), (hits := [tok for tok in banned if tok in low]), [
      f'WRONG_MATERIAL_PROXY: {source_name!r} ({hits}) is acoustically incompatible with {material}'] if hits else [])[-1]
def check_foley(material_name: str, *, stem: Path | None=None, samples: np.ndarray | None=None, sr: int=RATE, source_name: str='', gain_dbfs: float | None=None, bgm_rms_dbfs:
  float | None=None) -> dict[str, Any]:
    _ = ((mat := resolve_material(material_name)), (limits := CEILINGS[mat]), (fails := []), (warnings := []), (src_label := (source_name or (Path(stem).name if stem else ''))))
    if src_label:
        fails += check_proxy_name(mat, src_label)
    metrics = {}
    if samples is not None or stem is not None:
        x, rate = (samples, sr) if samples is not None else _load_mono(Path(stem))
        _ = ((metrics := analyze_waveform(x, rate)), (eff_rms := metrics['active_rms_dbfs']), fails.append(f'FOLEY_TOO_LOUD: {mat} active RMS {eff_rms:.1f}' +
          f" dBFS exceeds physical ceiling {limits['max_rms_dbfs']:.1f} dBFS") if eff_rms > limits['max_rms_dbfs'] else None, fails.append(
          f"FOLEY_PEAK_TOO_HIGH: {mat} peak {metrics['peak_dbfs']:.1f}" + f" dBFS exceeds ceiling {limits['max_peak_dbfs']:.1f} dBFS") if metrics['peak_dbfs'] > limits[
          'max_peak_dbfs'] else None, fails.append(f'FOLEY_OVERPOWERS_BGM: {mat} ({eff_rms:.1f} dBFS) exceeds BGM (' + f'{bgm_rms_dbfs:.1f} dBFS) by {eff_rms - bgm_rms_dbfs:.1f}'
          + f" dB (max +{limits['max_over_bgm_db']:.1f} dB)") if bgm_rms_dbfs is not None and eff_rms > bgm_rms_dbfs + limits['max_over_bgm_db'] else None, fails.append(
          f'PLASTIC_HF_HARSHNESS: {mat} >6kHz share ' + f"{metrics['hf6k_ratio']:.2f} exceeds {limits['max_hf_ratio']:.2f}" + ' (sounds crinkly/artificial)') if metrics[
          'hf6k_ratio'] > limits['max_hf_ratio'] and eff_rms > -50.0 else None, warnings.append(
          f"LOW_END_RUMBLE: {mat} has {metrics['sub80_ratio']:.2f} energy below 80 Hz; apply 80 Hz HPF") if metrics['sub80_ratio'] > limits['max_sub80_ratio'] and eff_rms > -
          50.0 else None)
    elif gain_dbfs is not None:
        _ = ((metrics := {'declared_gain_dbfs': round(gain_dbfs, 2)}), fails.append(f'FOLEY_GAIN_TOO_HIGH: declared {mat} gain {gain_dbfs:.1f}' +
          f" dBFS exceeds physical ceiling {limits['max_rms_dbfs']:.1f} dBFS") if gain_dbfs > limits['max_rms_dbfs'] else None, fails.append(
          f'FOLEY_OVERPOWERS_BGM: declared {mat} gain {gain_dbfs:.1f}' + f" dBFS exceeds BGM + {limits['max_over_bgm_db']:.1f} dB") if bgm_rms_dbfs is not None and gain_dbfs >
          bgm_rms_dbfs + limits['max_over_bgm_db'] else None)
    return {'material': mat, 'source_name': src_label, 'limits': limits, 'metrics': metrics, 'fails': fails, 'warnings': warnings, 'verdict': 'FAIL' if fails else 'PASS'}
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge audio-realism', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('--stem',
      type=Path, help='Foley audio file (wav/ogg/mp3/mp4)'), ap.add_argument('--material', help=f"material class ({', '.join(sorted(CEILINGS))}) or alias (husk, leaf, pour, ...)")
      , ap.add_argument('--source-name', default='', help='original SFX filename or tag to audit for wrong-material proxies'), ap.add_argument('--bgm', type=Path,
      help='optional BGM bed file to check relative loudness balance'), ap.add_argument('--manifest', type=Path,
      help='JSON list of cues: [{id, material, source_name, stem, gain_dbfs}]'), (a := ap.parse_args(argv)))
    try:
        bgm_rms = analyze_waveform(*_load_mono(a.bgm))['active_rms_dbfs'] if a.bgm else None
        if a.manifest:
            _ = ((cues := [FoleyCue.model_validate(c) for c in json.loads(a.manifest.read_text(encoding='utf-8'))]), (results := [{'id': c.id, **check_foley(c.material,
              stem=c.stem, source_name=c.source_name, gain_dbfs=c.gain_dbfs, bgm_rms_dbfs=bgm_rms)} for c in cues]), (fails := [f"{r['id']}: {f}" for r in results for f in r[
              'fails']]), (out := {'bgm_rms_dbfs': bgm_rms, 'cues': results, 'fails': fails, 'verdict': 'FAIL' if fails else 'PASS'}))
        else:
            _ = (ap.error('provide --material (or --manifest)') if not a.material else None, (out := check_foley(a.material, stem=a.stem, source_name=a.source_name,
              bgm_rms_dbfs=bgm_rms)))
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(out, ensure_ascii=False, indent=1)), 1 if out['verdict'] == 'FAIL' else 0)[-1]
