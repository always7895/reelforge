from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from reelforge.media import atomic_write_json
from reelforge.qa.safezone_gate import PLATFORM_SAFE_ZONES

_U64_MASK, _REMOTE_CONTAINER_RX, _UNSAFE_WEIGHT_EXTS, _SAFE_WEIGHT_EXTS, _CJK_RX = ((1 << 64) - 1, re.compile('^/(?:content|workspace|kaggle)(?:/|$)', re.I), frozenset({'.ckpt',
  '.pt', '.pth', '.bin', '.pkl', '.pickle'}), frozenset({'.safetensors', '.gguf', '.onnx'}), re.compile('[\\u3400-\\u9fff\\uf900-\\ufaff]'))
def _build_dct32_top8() -> np.ndarray:
    return ((n := np.arange(32, dtype=np.float64)), (k := np.arange(8, dtype=np.float64)[:, None]), (alpha := np.where(k == 0, math.sqrt(1.0 / 32.0), math.sqrt(2.0 / 32.0))),
      alpha * np.cos(math.pi * (2.0 * n + 1.0) * k / 64.0))[-1]
_DCT32_8 = _build_dct32_top8()
_DCT32_8_T, _POW2_64 = (_DCT32_8.T, 1 << np.arange(64, dtype=np.uint64))
def _to_gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY) if img.shape[2] == 4 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
def _to_bgr(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGRA2BGR) if img.shape[2] == 4 else img
def compute_phash64(img: np.ndarray) -> int:
    return ((gray32 := cv2.resize(_to_gray(img), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float64)), (dct8 := (_DCT32_8 @ gray32 @ _DCT32_8_T).reshape(-1)), (
      dct8 := np.where(np.abs(dct8) < 1e-06, 0.0, dct8)), (med := float(np.median(dct8[1:]))), (vals := dct8.copy()), vals.__setitem__(0, med), (bits := (vals > med + 1e-09)
      .astype(np.uint64)), int(np.bitwise_or.reduce(bits * _POW2_64)) & _U64_MASK)[-1]
def hamming_distance64(a: int, b: int) -> int:
    return ((int(a) ^ int(b)) & _U64_MASK).bit_count()
def compute_hsv_hist(img: np.ndarray) -> np.ndarray:
    return ((hsv := cv2.cvtColor(_to_bgr(img), cv2.COLOR_BGR2HSV)), (hb := np.minimum(7, hsv[:, :, 0].astype(np.int32) * 8 // 180)), (sb := (hsv[:, :, 1].astype(np.int32) >> 6)),
      (vb := (hsv[:, :, 2].astype(np.int32) >> 6)), (idx := (hb << 4 | sb << 2 | vb)), (hist := np.bincount(idx.ravel(), minlength=128).astype(np.float64)), (norm := float(
      np.linalg.norm(hist))), hist / (norm if norm > 1e-12 else 1.0))[-1]
def cosine_similarity(h1: np.ndarray, h2: np.ndarray) -> float:
    return float(np.clip(np.dot(h1, h2), 0.0, 1.0))
class SignatureCache:
    def __init__(self, cache_path: Path | None=None) -> None:
        self.cache_path = Path(cache_path) if cache_path else None
        self._mem: dict[str, tuple[int, int, float, int, np.ndarray]] = {}
        if self.cache_path and self.cache_path.is_file():
            try:
                _ = ((raw := json.loads(self.cache_path.read_text(encoding='utf-8'))), (now_m := time.monotonic()))
                for k, v in (raw.get('entries') or {}).items():
                    self._mem[k] = (int(v[0]), int(v[1]), now_m, int(v[2]), np.asarray(v[3], dtype=np.float64))
            except (OSError, ValueError, KeyError, TypeError):
                self._mem.clear()
    def signature_for_path(self, path: Path | str) -> tuple[int, np.ndarray]:
        _ = ((p_str := os.fspath(path)), (key := os.path.normcase(os.path.abspath(p_str))), (now_m := time.monotonic()), (hit := self._mem.get(key)))
        if hit is not None and now_m - hit[2] < 0.05:
            return (hit[3], hit[4])
        st = os.stat(p_str)
        if hit is not None and hit[0] == st.st_mtime_ns and (hit[1] == st.st_size):
            return (self._mem.__setitem__(key, (hit[0], hit[1], now_m, hit[3], hit[4])), (hit[3], hit[4]))[-1]
        _ = ((buf := np.fromfile(p_str, dtype=np.uint8)), (img := cv2.imdecode(buf, cv2.IMREAD_COLOR)))
        if img is None:
            cap = cv2.VideoCapture(p_str)
            try:
                _ = ((total := max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))), cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2))
                ok, frame = cap.read()
                if not ok or frame is None:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok, frame = cap.read()
                if not ok or frame is None:
                    raise ValueError(f'cannot decode visual asset: {Path(p_str).name}')
                img = frame
            finally:
                cap.release()
        return ((ph := compute_phash64(img)), (hist := compute_hsv_hist(img)), self._mem.__setitem__(key, (st.st_mtime_ns, st.st_size, now_m, ph, hist)), (ph, hist))[-1]
    def save(self) -> None:
        if not self.cache_path:
            return
        _ = ((payload := {'schema': 'reelforge_sig_cache/v8', 'entries': {k: [v[0], v[1], v[3], v[4].tolist()] for k, v in self._mem.items()}}), atomic_write_json(self.cache_path,
          payload))
def check_visual_semantic_dedup(items: Sequence[Mapping[str, Any]], *, hamming_max: int=8, hist_cos_max: float=0.94, cache: SignatureCache | None=None) -> dict[str, Any]:
    _ = ((sig_cache := (cache or SignatureCache())), (sigs := []))
    for idx, it in enumerate(items):
        _ = ((cid := str(it.get('id') or f'cut_{idx}')), (fid := str(it.get('film_id') or 'film_0')), (shared := bool(it.get('shared_sting', False))), (src := (Path(str(it.get(
          'source_clip') or '')).stem.lower().strip() if it.get('source_clip') else '')), (scene := str(it.get('scene_tag') or '').strip().lower()), (props := frozenset(str(t)
          .strip().lower() for t in it.get('prop_tags') or () if str(t).strip())))
        if it.get('frame') is not None:
            frm = np.asarray(it['frame'])
            ph, hist = (compute_phash64(frm), compute_hsv_hist(frm))
        elif it.get('path'):
            ph, hist = sig_cache.signature_for_path(Path(str(it['path'])))
        else:
            ph, hist = (-1, np.zeros(128, dtype=np.float64))
        sigs.append((cid, fid, ph, hist, src, scene, props, shared))
    _ = ((fails := []), (collisions := []), (n := len(sigs)))
    for i in range(n):
        id_i, fid_i, ph_i, hist_i, src_i, sc_i, pr_i, sh_i = sigs[i]
        for j in range(i + 1, n):
            id_j, fid_j, ph_j, hist_j, src_j, sc_j, pr_j, sh_j = sigs[j]
            if sh_i and sh_j:
                continue
            _ = ((reasons := []), (hd := (hamming_distance64(ph_i, ph_j) if ph_i >= 0 and ph_j >= 0 else 64)), (cos := (cosine_similarity(hist_i, hist_j) if ph_i >= 0 and ph_j >=
              0 else 0.0)))
            if src_i and src_i == src_j:
                _ = ((code := ('FAIL_CROSS_FILM_SOURCE_REUSE' if fid_i != fid_j else 'FAIL_INTRA_FILM_SOURCE_REUSE')), reasons.append(f'{code}({src_i})'))
            if hd <= hamming_max:
                reasons.append(f'FAIL_VISUAL_PHASH_DUPLICATE(hamming={hd}<={hamming_max})')
            elif cos >= hist_cos_max and (hd <= hamming_max + 8 or (sc_i and sc_i == sc_j)):
                reasons.append(f'FAIL_VISUAL_HIST_DUPLICATE(cos={cos:.4f}>={hist_cos_max})')
            _ = reasons.append(f'FAIL_SEMANTIC_SCENE_COLLISION(scene={sc_i},props={sorted(pr_i)})') if sc_i and sc_i == sc_j and pr_i and (pr_i == pr_j) else None
            if reasons:
                _ = (collisions.append({'a': id_i, 'film_a': fid_i, 'b': id_j, 'film_b': fid_j, 'hamming': hd, 'hist_cosine': round(cos, 4), 'reasons': reasons}), fails.append(
                f"{id_i} vs {id_j}: {'; '.join(reasons)}"))
    return (sig_cache.save() if cache is not None else None, {'verdict': 'FAIL' if fails else 'PASS', 'checked': n, 'collisions': collisions, 'fails': fails})[-1]
def check_object_permanence(frames: Sequence[np.ndarray], roi_box: tuple[float, float, float, float], *, transition_spans: Sequence[tuple[int, int]]=(), drop_ratio_max:
  float=0.45, max_jump_norm: float=0.28) -> dict[str, Any]:
    x0, y0, x1, y1 = roi_box
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f'invalid normalized roi_box {roi_box}')
    if len(frames) < 3:
        return {'verdict': 'PASS', 'frames': len(frames), 'fails': [], 'events': []}
    _ = ((in_trans := {f for a, b in transition_spans for f in range(max(0, a), min(len(frames), b + 1))}), (areas := []), (edges := []), (centroids := []))
    for frm in frames:
        g = _to_gray(frm).astype(np.float32)
        h, w = g.shape
        px0, py0 = (int(round(x0 * w)), int(round(y0 * h)))
        px1, py1 = (max(px0 + 2, int(round(x1 * w))), max(py0 + 2, int(round(y1 * h))))
        _ = ((roi := g[py0:py1, px0:px1]), (gx := cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)), (gy := cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)), (mag := np.hypot(gx, gy)), (
          border := np.concatenate([roi[0, :], roi[-1, :], roi[:, 0], roi[:, -1]])), (bg_med := float(np.median(border))), (fg := ((mag > 16.0) | (np.abs(roi - bg_med) > 18.0))),
          (area := float(np.count_nonzero(fg))), edges.append(float(mag.mean())), areas.append(area))
        if area > 0:
            (ys, xs), (rh, rw) = (np.nonzero(fg), roi.shape)
            centroids.append((float(xs.mean()) / max(1.0, rw), float(ys.mean()) / max(1.0, rh)))
        else:
            centroids.append((0.5, 0.5))
    valid_idx = [i for i in range(len(frames)) if i not in in_trans]
    if len(valid_idx) < 3:
        return {'verdict': 'PASS', 'frames': len(frames), 'fails': [], 'events': []}
    _ = ((seed_n := max(2, min(5, len(valid_idx) // 2))), (ref_area := max(1.0, float(np.median([areas[i] for i in valid_idx[:seed_n]])))), (ref_edge := max(0.001, float(
      np.median([edges[i] for i in valid_idx[:seed_n]])))), (keep_floor := (1.0 - float(drop_ratio_max))), (dropped := [i not in in_trans and areas[i] < keep_floor * ref_area and
      (edges[i] < keep_floor * ref_edge) for i in range(len(frames))]), (fails := []), (events := []), (i := 0), (n := len(frames)))
    while i < n:
        if not dropped[i]:
            i += 1
            continue
        j = i
        while j < n and dropped[j]:
            j += 1
        _ = ((span_len := (j - i)), (code := ('FAIL_OBJECT_FLICKER' if span_len == 1 and j < n and (areas[j] >= 0.7 * ref_area) else 'FAIL_OBJECT_VANISHED')), events.append({
          'code': code, 'first_f': i, 'last_f': j - 1, 'min_area_ratio': round(min(areas[k] for k in range(i, j)) / ref_area, 3)}), fails.append(f'{code}: frames {i}..{j - 1}'),
          (i := j))
    for k in range(1, len(valid_idx)):
        prev_f, cur_f = (valid_idx[k - 1], valid_idx[k])
        if cur_f != prev_f + 1 or dropped[prev_f] or dropped[cur_f]:
            continue
        if areas[prev_f] >= 0.55 * ref_area and areas[cur_f] >= 0.55 * ref_area:
            dist = math.hypot(centroids[cur_f][0] - centroids[prev_f][0], centroids[cur_f][1] - centroids[prev_f][1])
            if dist > max_jump_norm:
                _ = (events.append({'code': 'FAIL_OBJECT_TELEPORT', 'frame': cur_f, 'jump_norm': round(dist, 3)}), fails.append(
                f'FAIL_OBJECT_TELEPORT: frame {cur_f} jump={dist:.3f}>{max_jump_norm}'))
    return {'verdict': 'FAIL' if fails else 'PASS', 'ref_area': round(ref_area, 2), 'ref_edge': round(ref_edge, 3), 'events': events, 'fails': fails}
def measure_eye_openness(frame: np.ndarray, eye_boxes: Sequence[tuple[float, float, float, float]] | None=None) -> float:
    g = _to_gray(frame).astype(np.float32)
    (h, w), boxes, scores = (g.shape, tuple(eye_boxes) if eye_boxes else ((0.3, 0.28, 0.46, 0.38), (0.54, 0.28, 0.7, 0.38)), [])
    for x0, y0, x1, y1 in boxes:
        px0, py0 = (max(0, int(round(x0 * w))), max(0, int(round(y0 * h))))
        px1, py1 = (min(w, max(px0 + 4, int(round(x1 * w)))), min(h, max(py0 + 4, int(round(y1 * h)))))
        patch = g[py0:py1, px0:px1]
        if patch.size == 0:
            continue
        _ = ((p75 := float(np.percentile(patch, 75))), (dark := (patch < max(15.0, p75 * 0.62))), (col_spans := dark.sum(axis=0)), (v_span := (float(np.percentile(col_spans, 85))
          if col_spans.size else 0.0)), (ear := (v_span / max(1.0, float(patch.shape[1]) * 0.55))), scores.append(float(np.clip(ear, 0.0, 1.0))))
    return round(float(np.mean(scores)) if scores else 0.0, 4)
def pick_eyes_open_cover_frame(frames: Sequence[np.ndarray], eye_boxes: Sequence[tuple[float, float, float, float]] | None=None, *, min_ear: float=0.2) -> dict[str, Any]:
    if not frames:
        raise ValueError('frames cannot be empty')
    _ = ((candidates := []), (grays := [_to_gray(f).astype(np.float32) for f in frames]))
    for idx, (frm, g) in enumerate(zip(frames, grays)):
        _ = ((ear := measure_eye_openness(frm, eye_boxes)), (sharp := float(cv2.Laplacian(g, cv2.CV_32F).var())), (blur_mad := (float(np.mean(np.abs(g - grays[max(0, idx - 1)])))
          if idx > 0 else 0.0)), (score := round(ear * 100.0 + math.log1p(max(0.0, sharp)) * 8.0 - blur_mad * 0.35, 4)), candidates.append({'frame_idx': idx, 'ear_proxy': ear,
          'sharpness': round(sharp, 2), 'eyes_open': ear >= min_ear, 'score': score}))
    return ((open_pool := [c for c in candidates if c['eyes_open']]), (chosen := max(open_pool or candidates, key=lambda c: c['score'])), {'selected_frame': chosen['frame_idx'],
      'eyes_open': chosen['eyes_open'], 'ear_proxy': chosen['ear_proxy'], 'score': chosen['score'], 'candidates': len(candidates)})[-1]
def check_non_speaking_lip_lock(frames: Sequence[np.ndarray], mouth_box: tuple[float, float, float, float]=(0.38, 0.52, 0.62, 0.68), *, is_speaking: bool=False,
  max_silent_mouth_mad: float=3.2) -> dict[str, Any]:
    if is_speaking or len(frames) < 3:
        return {'verdict': 'PASS', 'is_speaking': is_speaking, 'mouth_mad': 0.0, 'fails': []}
    (x0, y0, x1, y1), patches, bg_mads, prev_g = (mouth_box, [], [], None)
    for frm in frames:
        g = _to_gray(frm).astype(np.float32)
        h, w = g.shape
        px0, py0 = (int(round(x0 * w)), int(round(y0 * h)))
        px1, py1 = (max(px0 + 2, int(round(x1 * w))), max(py0 + 2, int(round(y1 * h))))
        _ = (patches.append(g[py0:py1, px0:px1]), bg_mads.append(float(np.mean(np.abs(g[:max(2, py0), :] - prev_g[:max(2, py0), :])))) if prev_g is not None else None, (
          prev_g := g))
    return ((mouth_diffs := [float(np.mean(np.abs(patches[i] - patches[i - 1]))) for i in range(1, len(patches))]), (per_frame_net := [max(0.0, mouth_diffs[i] - bg_mads[i] * 1.05)
      for i in range(len(mouth_diffs))]), (net_mad := (float(np.percentile(per_frame_net, 85)) if per_frame_net else 0.0)), (fails := ([
      f'FAIL_NON_SPEAKING_VENTRILOQUISM: net_mouth_mad={net_mad:.2f}>{max_silent_mouth_mad}'] if net_mad > max_silent_mouth_mad else [])), {'verdict': 'FAIL' if fails else 'PASS',
      'is_speaking': False, 'mouth_mad': round(net_mad, 3), 'fails': fails})[-1]
def check_speech_rate_budget(text_or_words: str | int, seconds: float, *, min_wps: float=2.5, max_wps: float=3.0) -> dict[str, Any]:
    if seconds <= 0:
        raise ValueError('seconds must be positive')
    if isinstance(text_or_words, int):
        word_equiv = float(text_or_words)
    else:
        _ = ((txt := text_or_words.strip()), (cjk_n := len(_CJK_RX.findall(txt))), (ascii_words := len([w for w in _CJK_RX.sub(' ', txt).split() if w])), (word_equiv := (
          ascii_words + cjk_n / 1.6)))
    return ((wps := (word_equiv / seconds)), (ok := (min_wps <= wps <= max_wps)), {'verdict': 'PASS' if ok else 'WARN', 'word_equiv': round(word_equiv, 2), 'seconds': round(
      seconds, 3), 'wps': round(wps, 3), 'in_budget': ok})[-1]
def adaptive_geiru_tail_trim(frames: Sequence[np.ndarray], *, geiru_period: int=17, min_keep_frames: int=12, eye_boxes: Sequence[tuple[float, float, float, float]] | None=None,
  mouth_box: tuple[float, float, float, float] | None=None, is_speaking: bool=True, min_ear: float=0.18, action_label: str='natural_hold') -> dict[str, Any]:
    n = len(frames)
    if n == 0:
        raise ValueError('frames cannot be empty')
    _ = ((keep_floor := min(n, max(1, min_keep_frames))), (grays := [_to_gray(f).astype(np.float32) for f in frames]), (mads := ([0.0] + [float(np.mean(np.abs(grays[i] - grays[i -
      1]))) for i in range(1, n)])), (med_mad := max(0.25, float(np.median(mads[1:])) if n > 1 else 1.0)), (ears := ([measure_eye_openness(f, eye_boxes) for f in frames] if
      eye_boxes is not None else [0.35] * n)), (trim_head_f := 0))
    while trim_head_f < n - keep_floor and (ears[trim_head_f] < min_ear or (trim_head_f > 0 and mads[trim_head_f] < 0.05 * med_mad)):
        trim_head_f += 1
    _ = ((src_end_f := n), (tail_scan_start := max(trim_head_f + keep_floor, n * 2 // 3)))
    for idx in range(tail_scan_start, n):
        _ = ((is_geiru_seam := (geiru_period > 1 and idx % geiru_period in (0, geiru_period - 1))), (stiff_or_lurch := (mads[idx] < 0.06 * med_mad or (is_geiru_seam and mads[idx]
          > 3.2 * med_mad))), (blink_drop := (eye_boxes is not None and ears[idx] < min_ear)), (mouth_pop := False))
        if not is_speaking and mouth_box is not None and (idx > 0):
            (x0, y0, x1, y1), (h, w) = (mouth_box, grays[idx].shape)
            _ = ((p_cur := grays[idx][int(y0 * h):max(int(y0 * h) + 2, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 2, int(x1 * w))]), (p_prv := grays[idx - 1][int(y0 * h):max(int(
              y0 * h) + 2, int(y1 * h)), int(x0 * w):max(int(x0 * w) + 2, int(x1 * w))]), (mouth_pop := (float(np.mean(np.abs(p_cur - p_prv))) > 3.4)))
        if stiff_or_lurch or blink_drop or mouth_pop:
            src_end_f = idx
            break
    return ((last_idx := max(trim_head_f, src_end_f - 1)), (gx := (float(np.mean(grays[last_idx][:, 1:] - grays[last_idx][:, :-1])) if grays[last_idx].shape[1] > 1 else 0.0)), (
      direction := ('steady' if mads[last_idx] < 0.4 else 'rightward_drift' if gx >= 0 else 'leftward_drift')), (state := {'last_frame': {'frame_idx': last_idx, 'luma_mean':
      round(float(grays[last_idx].mean()), 2), 'ear_proxy': ears[last_idx]}, 'motion': {'tail_mad': round(mads[last_idx], 3), 'median_mad': round(med_mad, 3), 'direction':
      direction}, 'action_in_progress': {'label': action_label, 'is_speaking': is_speaking}, 'continuity': {'safe_window': [trim_head_f, src_end_f], 'geiru_period': geiru_period},
      'end_of_prev_clip_outranks_plan': True}), {'trim_head_f': trim_head_f, 'src_end_f': src_end_f, 'kept_frames': src_end_f - trim_head_f, 'tail_continuity_state': state})[-1]
def align_24_to_25_cadence(frames: Sequence[np.ndarray], *, target_frames: int) -> list[np.ndarray]:
    if target_frames <= 0:
        raise ValueError('target_frames must be positive')
    n = len(frames)
    if n == 0:
        raise ValueError('frames cannot be empty')
    if n >= target_frames:
        return [frames[i].copy() for i in range(target_frames)]
    if n == 1:
        return [frames[0].copy() for _ in range(target_frames)]
    _ = ((out := []), (denom := float(max(1, target_frames - 1))))
    for i in range(target_frames):
        _ = ((pos := (i * (n - 1) / denom)), (i0 := min(n - 2, int(math.floor(pos)))), (alpha := (pos - i0)))
        if alpha <= 1e-06:
            out.append(frames[i0].copy())
        else:
            _ = out.append(frames[i0 + 1].copy()) if alpha >= 1.0 - 1e-06 else out.append(cv2.addWeighted(frames[i0], 1.0 - alpha, frames[i0 + 1], alpha, 0.0))
    return out
def linear_zoom_pan_crop(image: np.ndarray, num_frames: int, *, zoom_start: float=1.0, zoom_end: float=1.08) -> list[np.ndarray]:
    if num_frames <= 0:
        raise ValueError('num_frames must be positive')
    if zoom_start <= 0 or zoom_end <= 0:
        raise ValueError('zoom factors must be positive')
    (h, w), scales = (image.shape[:2], np.linspace(float(zoom_start), float(zoom_end), num_frames, dtype=np.float64))
    (cx, cy), out = (((w - 1) * 0.5, (h - 1) * 0.5), [])
    for s in scales:
        _ = ((mat := np.array([[s, 0.0, cx * (1.0 - s)], [0.0, s, cy * (1.0 - s)]], dtype=np.float32)), out.append(cv2.warpAffine(image, mat, (w, h), flags=cv2.INTER_LINEAR,
          borderMode=cv2.BORDER_REFLECT_101)))
    return out
def verify_d65_packaging_contract(payload: Mapping[str, Any]) -> dict[str, Any]:
    _ = ((fails := []), (active_ids := {str(x) for x in payload.get('active_skus') or ()}), (frozen_ids := {str(x) for x in payload.get('frozen_skus') or ()}), fails.append(
      f'FAIL_FROZEN_ARCHIVE_CONTAMINATION: active & frozen overlap {overlap}') if (overlap := sorted(active_ids & frozen_ids)) else None, (referenced := {str(x) for x in
      payload.get('referenced_skus') or ()}), fails.append(f'FAIL_FROZEN_ARCHIVE_CONTAMINATION: deliverable references frozen SKU {leaked_frozen}') if (leaked_frozen := sorted(
      referenced & frozen_ids)) else None)
    for p_raw in payload.get('deliverable_paths') or ():
        _ = ((p_str := str(p_raw).strip().replace('\\', '/')), fails.append(f'FAIL_REMOTE_CONTAINER_PATH_LEAK: {p_str}') if _REMOTE_CONTAINER_RX.search(p_str) else None)
    for w_raw in payload.get('model_weights') or ():
        _ = ((w_str := str(w_raw).strip().lower()), (ext := Path(w_str).suffix), fails.append(f'FAIL_UNSAFE_PICKLE_WEIGHT: {Path(w_str).name} (require .safetensors/.gguf/.onnx)')
          if ext in _UNSAFE_WEIGHT_EXTS or (ext and ext not in _SAFE_WEIGHT_EXTS) else None)
    _ = ((gpu_tier := str(payload.get('gpu_tier') or '').strip().upper()), (weight_dtype := str(payload.get('weight_training_dtype') or '').strip().lower()), (cast_dtype := str(
      payload.get('runtime_dtype') or '').strip().lower()), fails.append('FAIL_T4_BF16_TO_FP16_OVERFLOW: bf16-trained weights cast to fp16 on T4 overflow; use'
      ' int8 or L4/A100 bf16') if gpu_tier in ('T4', 'SM75', 'TURING') and weight_dtype == 'bf16' and (cast_dtype in ('fp16', 'float16')) else None)
    for spec in payload.get('packaging_specs') or ():
        if isinstance(spec, Mapping):
            _ = ((decl := spec.get('declared_units')), (prompt_n := spec.get('prompt_units')), fails.append(
              f"FAIL_PACKAGING_TRUTH_MISMATCH: {spec.get('sku', 'sku')} declared={decl} != prompt={prompt_n}") if decl is not None and prompt_n is not None and (int(decl) != int(
              prompt_n)) else None)
    return (fails.append('FAIL_HOLD_PROMOTED_WITHOUT_APPROVAL: auto_publish_allowed must remain False') if payload.get('auto_publish_allowed') is True else None, {'verdict':
      'FAIL' if fails else 'PASS', 'fails': fails})[-1]
def _to_mono_f64(pcm: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float64)
    return ((arr := (arr.mean(axis=1) if arr.ndim == 2 else arr)), arr.reshape(-1))[-1]
def _frame_dbfs(mono: np.ndarray, sr: int, win_ms: float=20.0) -> np.ndarray:
    _ = ((win := max(16, int(round(sr * win_ms / 1000.0)))), (n_win := (len(mono) // win)))
    if n_win == 0:
        return ((rms2 := (float(np.mean(mono * mono)) if mono.size else 0.0)), np.array([10.0 * math.log10(max(rms2, 1e-10))], dtype=np.float64))[-1]
    return ((trimmed := mono[:n_win * win].reshape(n_win, win)), (rms2_arr := np.mean(trimmed * trimmed, axis=1)), 10.0 * np.log10(np.maximum(rms2_arr, 1e-10)))[-1]
def probe_audio_seam(clip_a: np.ndarray, clip_b: np.ndarray, *, sr: int=48000, overlap_a: np.ndarray | None=None, overlap_b: np.ndarray | None=None, max_step_db: float=9.0,
  vacuum_dbfs: float=-72.0, max_p10_step_db: float=14.0) -> dict[str, Any]:
    _ = ((a := _to_mono_f64(clip_a)), (b := _to_mono_f64(clip_b)), (tail_n := min(len(a), max(64, int(sr * 0.4)))), (head_n := min(len(b), max(64, int(sr * 0.4)))), (a_seg := (a[-
      tail_n:] if tail_n else np.zeros(64, dtype=np.float64))), (b_seg := (b[:head_n] if head_n else np.zeros(64, dtype=np.float64))), (db_a := _frame_dbfs(a_seg, sr)), (
      db_b := _frame_dbfs(b_seg, sr)), (rms_a := (10.0 * math.log10(max(float(np.mean(a_seg * a_seg)), 1e-10)))), (rms_b := (10.0 * math.log10(max(float(np.mean(b_seg * b_seg)),
      1e-10)))), (broadband_step_db := abs(rms_b - rms_a)), (p10_a := float(np.percentile(db_a, 10))), (p10_b := float(np.percentile(db_b, 10))), (p10_step_db := abs(p10_b -
      p10_a)), (seam_w := min(len(a_seg), len(b_seg), max(32, int(sr * 0.04)))), (sa := (a_seg[-seam_w:] - float(np.mean(a_seg[-seam_w:])))), (sb := (b_seg[:seam_w] - float(
      np.mean(b_seg[:seam_w])))), (denom := float(np.linalg.norm(sa) * np.linalg.norm(sb))))
    if denom > 1e-09:
        _ = ((xc := (np.correlate(sa, sb, mode='full') / denom)), (best_idx := int(np.argmax(xc))), (lag_samples := (best_idx - (seam_w - 1))), (corr := float(np.clip(xc[best_idx]
          , -1.0, 1.0))))
    else:
        lag_samples, corr = (0, 0.0)
    _ = ((lag_ms := (lag_samples * 1000.0 / max(1, sr))), (echo_corr := 0.0))
    if overlap_a is not None and overlap_b is not None:
        oa, ob = (_to_mono_f64(overlap_a), _to_mono_f64(overlap_b))
        m = min(len(oa), len(ob))
        if m >= int(sr * 0.08):
            _ = ((env_a := np.abs(oa[:m])), (env_b := np.abs(ob[:m])), (win := max(8, sr // 200)), (ea := env_a[:m // win * win].reshape(-1, win).mean(axis=1)), (eb := env_b[:
              m // win * win].reshape(-1, win).mean(axis=1)), (ea := (ea - ea.mean())), (eb := (eb - eb.mean())), (ed := float(np.linalg.norm(ea) * np.linalg.norm(eb))))
            if ed > 1e-09:
                _ = ((exc := (np.correlate(eb, ea, mode='full') / ed)), (center := (len(ea) - 1)), (min_lag := max(1, int(0.025 * (sr / win)))), (max_lag := min(len(ea) - 1, int(
                0.24 * (sr / win)))))
                if max_lag >= min_lag:
                    _ = (
                        (span := np.concatenate([exc[center - max_lag : center - min_lag + 1], exc[center + min_lag : center + max_lag + 1]])),
                        (echo_corr := (float(np.max(span)) if span.size else 0.0)),
                    )
    return ((fails := []), fails.append(f'FAIL_BROADBAND_SEAM_STEP: step={broadband_step_db:.2f}dB>{max_step_db}dB') if broadband_step_db > max_step_db else None, fails.append(
      f'FAIL_ACOUSTIC_VACUUM_DROP: p10=({p10_a:.1f},{p10_b:.1f})dBFS step={p10_step_db:.1f}dB') if min(p10_a, p10_b) <= vacuum_dbfs and p10_step_db > max_p10_step_db else None,
      fails.append(f'FAIL_JL_CUT_DOUBLE_ECHO: syllable_echo_corr={echo_corr:.3f}>=0.72') if echo_corr >= 0.72 else None, {'verdict': 'FAIL' if fails else 'PASS', 'lag_ms': round(
      lag_ms, 3), 'corr': round(corr, 4), 'broadband_step_db': round(broadband_step_db, 3), 'p10_floor_a_dbfs': round(p10_a, 2), 'p10_floor_b_dbfs': round(p10_b, 2),
      'p10_floor_step_db': round(p10_step_db, 2), 'echo_corr': round(echo_corr, 4), 'fails': fails})[-1]
def layout_founder_chyron(width: int=1080, height: int=1920, *, safe_zones: Mapping[str, Mapping[str, float]]=PLATFORM_SAFE_ZONES, face_chin_y: float | None=None, subtitle_box:
  tuple[float, float, float, float] | None=None, first_f: int=10, last_f: int=130) -> dict[str, Any]:
    if width < 64 or height < 64 or last_f < first_f or (first_f < 0):
        raise ValueError('invalid frame dimensions (require >=64x64) or chyron frame span')
    _ = ((sx0 := max((float(z['left']) for z in safe_zones.values()))), (sy0 := max(float(z['top']) for z in safe_zones.values())), (sx1 := (1.0 - max(float(z['right']) for
      z in safe_zones.values()))), (sy1 := (1.0 - max(float(z['bottom']) for z in safe_zones.values()))), (h_norm := 0.05), (w_norm := min(0.623, max(0.2, sx1 - sx0 - 0.04))),
      (x0 := round(sx0 + 0.02, 4)), (x1 := round(min(sx1, x0 + w_norm), 4)), (min_y0 := sy0))
    min_y0 = max(min_y0, float(face_chin_y) + 0.025) if face_chin_y is not None else min_y0
    if min_y0 + h_norm > sy1 + 1e-09:
        raise ValueError('cannot place chyron below face_chin_y inside 5-platform safe zone')
    _ = ((target_y0 := max(0.605, min_y0)), (y0 := min(sy1 - h_norm, max(min_y0, target_y0))), (y1 := (y0 + h_norm)))
    if subtitle_box is not None:
        sub_x0, sub_y0, sub_x1, sub_y1 = subtitle_box
        _ = ((x_overlaps := (not (x1 <= sub_x0 or x0 >= sub_x1))), (y_overlaps := (not (y1 <= sub_y0 or y0 >= sub_y1))))
        if x_overlaps and y_overlaps:
            if sub_y0 - h_norm - 0.015 >= min_y0 - 1e-09:
                _ = ((y1 := (sub_y0 - 0.015)), (y0 := (y1 - h_norm)))
            elif sub_y1 + 0.015 + h_norm <= sy1 + 1e-09 and sub_y1 + 0.015 >= min_y0 - 1e-09:
                _ = ((y0 := (sub_y1 + 0.015)), (y1 := (y0 + h_norm)))
            else:
                raise ValueError('cannot place non-colliding chyron inside 5-platform safe zone with given face_chin_y and subtitle_box')
    _ = ((box_norm := (round(x0, 4), round(y0, 4), round(x1, 4), round(y1, 4))), (box_px := [int(math.ceil(box_norm[0] * width)), int(math.ceil(box_norm[1] * height)), int(
      math.floor(box_norm[2] * width)), int(math.floor(box_norm[3] * height))]))
    if box_px[2] <= box_px[0] or box_px[3] <= box_px[1]:
        raise ValueError('pixel chyron box collapsed at low resolution')
    return {'box_norm': box_norm, 'box_px': box_px, 'first_f': first_f, 'last_f': last_f, 'backing': 'optical_scrim_3px_bar', 'accent_bar_px': 3, 'scrim_sigma': 14.0}
def render_founder_chyron(frame_bgr: np.ndarray, layout: Mapping[str, Any], *, accent_bgr: tuple[int, int, int]=(210, 195, 165), scrim_alpha: float=0.34) -> np.ndarray:
    out = frame_bgr.copy()
    (h, w), (x0, y0, x1, y1) = (out.shape[:2], [int(v) for v in layout['box_px']])
    x0, y0 = (max(0, x0), max(0, y0))
    (x1, y1), mask = ((min(w, max(x0 + 6, x1)), min(h, max(y0 + 6, y1))), np.zeros((h, w), dtype=np.float32))
    mask[y0:y1, x0:x1] = float(np.clip(scrim_alpha, 0.0, 0.75))
    _ = ((sigma := float(layout.get('scrim_sigma', 14.0))), (ksize := (int(sigma * 3) | 1)), (mask := cv2.GaussianBlur(mask, (ksize, ksize), sigmaX=sigma, sigmaY=sigma)), (
      out_f := (out.astype(np.float32) * (1.0 - mask[:, :, None]))), (out := np.clip(out_f, 0, 255).astype(np.uint8)), (bar_w := max(2, int(layout.get('accent_bar_px', 3)))))
    out[y0:y1, x0:min(w, x0 + bar_w)] = np.asarray(accent_bgr, dtype=np.uint8)
    return out
def sweep_interval_collisions(overlays: Sequence[Mapping[str, Any]], *, safe_zones: Mapping[str, Mapping[str, float]]=PLATFORM_SAFE_ZONES) -> dict[str, Any]:
    _ = ((sx0 := max((float(z['left']) for z in safe_zones.values()))), (sy0 := max(float(z['top']) for z in safe_zones.values())), (sx1 := (1.0 - max(float(z['right']) for
      z in safe_zones.values()))), (sy1 := (1.0 - max(float(z['bottom']) for z in safe_zones.values()))), (norm_items := []), (safe_fails := []))
    for idx, ov in enumerate(overlays):
        oid, (f0, f1), (bx0, by0, bx1, by1) = (str(ov.get('id') or f'ov_{idx}'), (int(ov['first_f']), int(ov['last_f'])), [float(v) for v in ov['box_norm']])
        _ = (safe_fails.append(f'SAFEZONE_VIOLATION:{oid}') if bx0 < sx0 - 1e-06 or by0 < sy0 - 1e-06 or bx1 > sx1 + 1e-06 or (by1 > sy1 + 1e-06) else None, norm_items.append((f0,
          f1, oid, bx0, by0, bx1, by1)))
    _ = (norm_items.sort(key=lambda t: (t[0], t[1], t[2])), (active := []), (overlaps := set()))
    for cur in norm_items:
        f0, _f1, oid, bx0, by0, bx1, by1 = cur
        active = [a for a in active if a[1] >= f0]
        for a in active:
            if not (bx1 <= a[3] or bx0 >= a[5] or by1 <= a[4] or (by0 >= a[6])):
                _ = ((pair := ((a[2], oid) if a[2] <= oid else (oid, a[2]))), overlaps.add(pair))
        active.append(cur)
    return ((overlap_fails := [f'OVERLAY_COLLISION:{a}&{b}' for a, b in sorted(overlaps)]), (fails := (sorted(safe_fails) + overlap_fails)), {'verdict': 'FAIL' if fails else
      'PASS', 'safe_fails': sorted(safe_fails), 'overlaps': sorted(overlaps), 'fails': fails})[-1]
def apply_rcas(img_bgr: np.ndarray, amount: float=0.35) -> np.ndarray:
    amt = float(np.clip(amount, 0.0, 1.0))
    if amt <= 1e-06:
        return img_bgr.copy()
    return ((limit := (0.25 - 1.0 / 16.0)), (c := (img_bgr.astype(np.float32) * (1.0 / 255.0))), (pad := np.pad(c, ((1, 1), (1, 1), (0, 0)), mode='edge')), (n := pad[:-2, 1:-1, :]
      ), (s := pad[2:, 1:-1, :]), (w := pad[1:-1, :-2, :]), (e := pad[1:-1, 2:, :]), (mn4 := np.minimum(np.minimum(n, s), np.minimum(w, e))), (mx4 := np.maximum(np.maximum(n, s),
      np.maximum(w, e))), (mn := np.minimum(mn4, c)), (mx := np.maximum(mx4, c)), (hit_min := (mn / (4.0 * mx + 1e-06))), (hit_max := ((1.0 - mx) / (4.0 * mn - 4.0 - 1e-06))), (
      lobe := (np.maximum(-limit, np.minimum(hit_min, hit_max)) * amt)), (isolated := (((c > mx4) | (c < mn4)) & (mx4 - mn4 < 0.06))), (lobe := np.where(isolated, lobe * 0.5,
      lobe)), (sharp := ((lobe * (n + s + w + e) + c) / (4.0 * lobe + 1.0))), (clamped := np.clip(sharp, mn, mx)), np.rint(np.clip(clamped, 0.0, 1.0) * 255.0).astype(np.uint8))[-
      1]
def main(argv: Sequence[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge sota-gate', description='ReelForge v8.0.0 SOTA QA & naturalness gate.')), ap.add_argument('--contract-json', type=Path,
      help='verify D65 packaging & model truth contract JSON'), ap.add_argument('--dedup-json', type=Path, help='run visual + semantic cross-film zero-duplicate check'),
      ap.add_argument('--chyron-preview', action='store_true', help='emit 5-platform safe-zone Founder Chyron layout JSON'), ap.add_argument('--width', type=int, default=1080),
      ap.add_argument('--height', type=int, default=1920), (a := ap.parse_args(list(sys.argv[1:] if argv is None else argv))), (out := {}), (fails := []))
    if a.contract_json:
        _ = ((res := verify_d65_packaging_contract(json.loads(a.contract_json.read_text(encoding='utf-8')))), out.__setitem__('d65_contract', res), fails.extend(res['fails']))
    if a.dedup_json:
        _ = ((res := check_visual_semantic_dedup(json.loads(a.dedup_json.read_text(encoding='utf-8')))), out.__setitem__('dedup', res), fails.extend(res['fails']))
    if a.chyron_preview or not out:
        out['chyron_layout'] = layout_founder_chyron(a.width, a.height)
    return (out.__setitem__('verdict', 'FAIL' if fails else 'PASS'), print(json.dumps(out, ensure_ascii=False, indent=2)), 1 if fails else 0)[-1]
if __name__ == '__main__':
    sys.exit(main())
