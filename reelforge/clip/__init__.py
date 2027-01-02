from __future__ import annotations

import importlib as _importlib
from collections import deque
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from reelforge.media import decode

Box, YUNET_ONNX = (tuple[int, int, int, int], Path(__file__).parent / 'models' / 'face_detection_yunet_2023mar.onnx')
def yunet(*, score_threshold: float=0.6, nms_threshold: float=0.3, top_k: int=5000) -> Callable[[np.ndarray], list[Box]] | None:
    if not hasattr(cv2, 'FaceDetectorYN') or not YUNET_ONNX.is_file():
        return None
    raw = YUNET_ONNX.read_bytes()
    try:
        model = cv2.FaceDetectorYN.create('onnx', bytearray(raw), bytearray(), (320, 320), score_threshold, nms_threshold, top_k)
    except Exception:
        return None
    last_size = [(320, 320)]
    def find(image: np.ndarray) -> list[Box]:
        if image is None or image.size == 0:
            return []
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        bgr = np.clip(bgr, 0, 255).astype(np.uint8) if bgr.dtype != np.uint8 else bgr
        h, w = bgr.shape[:2]
        if w < 16 or h < 16:
            return []
        if last_size[0] != (w, h):
            model.setInputSize((w, h))
            last_size[0] = (w, h)
        _, faces = model.detect(bgr)
        if faces is None or len(faces) == 0:
            return []
        least = max(20, min(w, h) // 16)
        out = []
        for row in faces:
            x, y, bw, bh = (int(round(float(row[0]))), int(round(float(row[1]))), int(round(float(row[2]))), int(round(float(row[3]))))
            x0, y0 = (max(0, x), max(0, y))
            x1, y1 = (min(w, x + bw), min(h, y + bh))
            cw, ch = (x1 - x0, y1 - y0)
            if cw >= least and ch >= least:
                out.append((x0, y0, cw, ch))
        return out
    return find
def haar() -> Callable[[np.ndarray], list[Box]] | None:
    if not hasattr(cv2, 'CascadeClassifier') or not hasattr(cv2, 'data'):
        return None
    path = Path(cv2.data.haarcascades) / 'haarcascade_frontalface_default.xml'
    if not path.is_file():
        return None
    text = path.read_text(encoding='utf-8')
    model, store = (cv2.CascadeClassifier(), cv2.FileStorage(text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY))
    if not model.read(store.getFirstTopLevelNode()):
        return None
    def find(gray: np.ndarray) -> list[Box]:
        return ((g := (cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY) if gray.ndim == 3 else gray)), (least := max(24, min(g.shape) // 10)), [tuple(int(v) for v in b) for b in
          model.detectMultiScale(g, 1.1, 6, minSize=(least, least))])[-1]
    return find
def detector() -> Callable[[np.ndarray], list[Box]] | None:
    return yunet() or haar()
def detector_name() -> str:
    return 'YuNet ONNX (bundled)' if yunet() is not None else 'Haar cascade (OpenCV)' if haar() is not None else ''
def detect_adaptive_cuts(video, info: dict, *, window: int=15, mad_k: float=6.0, min_score: float=18.0, min_scene_frames: int=12, flash_sim: float=0.85, detect_gradual:
  bool=False) -> list[int]:
    if info['frames'] < 4:
        return []
    _ = ((size := ((96, 160) if info['width'] <= info['height'] else (160, 96))), (ring := deque(maxlen=2)), (grad_ring := deque(maxlen=14)), (diffs := []), (flash_flags := []), (
      gradual_cands := []))
    def _hsv_luma_diff(a: np.ndarray, b: np.ndarray) -> float:
        return ((ha := cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.float32)), (hb := cv2.cvtColor(b, cv2.COLOR_BGR2HSV).astype(np.float32)), (dh := (np.minimum(np.abs(ha[..., 0]
          - hb[..., 0]), 180.0 - np.abs(ha[..., 0] - hb[..., 0])) * (255.0 / 90.0))), (ds := np.abs(ha[..., 1] - hb[..., 1])), (dv := np.abs(ha[..., 2] - hb[..., 2])), float((
          0.25 * dh + 0.25 * ds + 0.5 * dv).mean()))[-1]
    def _luma_corr(a: np.ndarray, b: np.ndarray) -> float:
        _ = ((ga := cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()), (gb := cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel()))
        ga -= ga.mean()
        gb -= gb.mean()
        return ((den := float(np.linalg.norm(ga) * np.linalg.norm(gb))), float(np.dot(ga, gb) / den) if den > 1e-06 else 1.0 if _hsv_luma_diff(a, b) < min_score * 0.5 else 0.0)[-1]
    for idx, frame in enumerate(decode(video, *size)):
        if len(ring) >= 1:
            _ = (diffs.append(_hsv_luma_diff(ring[-1], frame)), flash_flags.append(False))
        if len(ring) == 2:
            if _luma_corr(ring[0], frame) >= flash_sim and diffs[-1] >= min_score and (diffs[-2] >= min_score):
                _ = (flash_flags.__setitem__(-1, True), flash_flags.__setitem__(-2, True))
        ring.append(frame)
        if detect_gradual:
            grad_ring.append(frame)
            if len(grad_ring) == grad_ring.maxlen and idx % 2 == 0:
                _ = ((long_d := _hsv_luma_diff(grad_ring[0], grad_ring[-1])), (long_c := _luma_corr(grad_ring[0], grad_ring[-1])), (win_diffs := diffs[max(0, len(diffs) - 12):]))
                if long_d >= min_score * 1.1 and long_c < 0.55 and win_diffs and (max(win_diffs) < min_score):
                    _ = (
                        (center := (idx - len(grad_ring) // 2)),
                        gradual_cands.append(center) if center >= min_scene_frames and (not gradual_cands or center - gradual_cands[-1] >= min_scene_frames) else None,
                    )
    if not diffs:
        return []
    _ = ((arr := np.asarray(diffs, dtype=np.float32)), (half := max(3, window // 2)), (cuts := []), (last_cut := (-min_scene_frames)))
    for i, val in enumerate(arr):
        frame_idx = i + 1
        if flash_flags[i] or val < min_score or frame_idx - last_cut < min_scene_frames:
            continue
        lo, hi = (max(0, i - half), min(len(arr), i + half + 1))
        nb = np.concatenate([arr[lo:i], arr[i + 1:hi]])
        if len(nb) < 2:
            continue
        _ = ((med := float(np.median(nb))), (mad := (float(np.median(np.abs(nb - med))) + 1.0)))
        if val > med + mad_k * mad and val > med * 2.2:
            _ = (cuts.append(frame_idx), (last_cut := frame_idx))
    if detect_gradual and gradual_cands:
        for gc in gradual_cands:
            _ = cuts.append(gc) if all(abs(gc - hc) >= min_scene_frames for hc in cuts) else None
        cuts.sort()
    return cuts
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
