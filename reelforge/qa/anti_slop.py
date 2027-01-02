from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from reelforge.qa.enforced_rules import find_ai_cliches

_IMAGE_EXTS, _EMOJI_RX, _CATALOG_DRONE_TERMS, _ALL_CAPS_LINE_RX = ({'.png', '.jpg', '.jpeg', '.webp', '.bmp'}, re.compile('[\\U0001F300-\\U0001FAFF\\u2600-\\u27BF]'), ('本產品',
  '嚴選頂級', '每顆含', '成分標示', '全網最低', '點擊下方連結購買', 'revolutionary solution', 'cutting-edge technology', 'seamless experience', 'elevate your workflow',
  'next-generation platform'), re.compile('^[A-Z0-9\\s!?.,:/-]{16,}$'))
@dataclass(frozen=True)
class AntiSlopReport:
    verdict: Literal['PASS', 'WARN', 'FAIL_AI_SLOP']
    score: float
    checks: dict[str, dict[str, Any]]
    hard_defects: tuple[str, ...]
    warnings: tuple[str, ...]
    fixes: tuple[dict[str, str], ...]
    forecast: dict[str, Any]
    def to_dict(self) -> dict[str, Any]:
        return {'verdict': self.verdict, 'score': round(self.score, 2), 'checks': dict(self.checks), 'hard_defects': list(self.hard_defects), 'warnings': list(self.warnings),
          'fixes': [dict(f) for f in self.fixes], 'forecast': dict(self.forecast)}
def _resize_work(frame_bgr: np.ndarray, target_w: int=320) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError('empty frame')
    if w == target_w:
        return frame_bgr
    return ((nh := max(16, int(round(h * (target_w / float(w)))))), cv2.resize(frame_bgr, (target_w, nh), interpolation=cv2.INTER_AREA if target_w < w else cv2.INTER_LINEAR))[-1]
def _load_frames(video: Path | None, images: Path | Sequence[np.ndarray] | None, max_samples: int=24) -> list[np.ndarray]:
    frames = []
    if video is not None:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError(f'cannot open video: {video}')
        try:
            _ = ((total := int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)), (stride := (max(1, total // max_samples) if total > max_samples * 2 else 1)), (idx := 0))
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                _ = frames.append(_resize_work(fr)) if idx % stride == 0 else None
                idx += 1
        finally:
            cap.release()
        if len(frames) > max_samples:
            _ = ((picks := np.linspace(0, len(frames) - 1, max_samples, dtype=int)), (frames := [frames[i] for i in picks]))
        return frames
    if images is not None:
        if isinstance(images, Path):
            if images.is_dir():
                for p in sorted(images.iterdir()):
                    if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
                        _ = ((im := cv2.imread(str(p), cv2.IMREAD_COLOR)), frames.append(_resize_work(im)) if im is not None else None)
            else:
                _ = ((im := cv2.imread(str(images), cv2.IMREAD_COLOR)), frames.append(_resize_work(im)) if im is not None else None)
        else:
            for item in images:
                _ = ((arr := (cv2.cvtColor(item, cv2.COLOR_GRAY2BGR) if item.ndim == 2 else item)), frames.append(_resize_work(arr)))
    return frames
def _check_gradient_blob(frames: list[np.ndarray]) -> tuple[dict[str, Any], float, list[str], list[dict[str, str]]]:
    if not frames:
        return ({'skipped': True}, 100.0, [], [])
    _ = ((neon_ratios := []), (smooth_ratios := []))
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h, s, v = (hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2])
        _ = ((neon_mask := ((h >= 98) & (h <= 168) & (s >= 140) & (v >= 80))), neon_ratios.append(float(np.mean(neon_mask))), (gray := cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(
          np.float32)), (lap := np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))), smooth_ratios.append(float(np.mean(lap < 4.5))))
    _ = ((med_neon := float(np.median(neon_ratios))), (med_smooth := float(np.median(smooth_ratios))), (defects := []), (fixes := []), (slop_score := 100.0))
    if med_neon > 0.34 and med_smooth > 0.68:
        _ = ((slop_score := max(15.0, 100.0 - (med_neon - 0.25) * 140.0)), defects.append('AI_SLOP_PURPLE_NEON_GRADIENT'), fixes.append({'check': 'slop_gradient_blob', 'defect':
          'AI_SLOP_PURPLE_NEON_GRADIENT', 'action': 'Replace generic purple/cyan smooth neon glow gradients with physically grounded stud'
          'io lighting, natural textures, and disciplined 2-tone palette contrast.'}))
    return ({'median_neon_purple_ratio': round(med_neon, 3), 'median_smooth_area_ratio': round(med_smooth, 3)}, slop_score, defects, fixes)
def _check_symmetry_slideshow(frames: list[np.ndarray], style_id: str) -> tuple[dict[str, Any], float, list[str], list[dict[str, str]]]:
    if not frames:
        return ({'skipped': True}, 100.0, [], [])
    _ = ((allow_sym := ('symmetrical' in style_id.lower())), (sym_corrs := []))
    for f in frames:
        _ = ((g := cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)), (flip := np.fliplr(g)), (g_std := float(np.std(g))))
        if g_std < 2.0:
            sym_corrs.append(1.0)
        else:
            _ = ((corr := float(np.mean((g - np.mean(g)) * (flip - np.mean(flip))) / (g_std * g_std))), sym_corrs.append(corr))
    stagnant = 0.0
    if len(frames) >= 3:
        _ = ((mads := [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))]), (stagnant := float(np.mean([m <
          0.6 for m in mads]))))
    _ = ((med_sym := float(np.median(sym_corrs))), (defects := []), (fixes := []), (score := 100.0))
    if not allow_sym and med_sym > 0.94 and (stagnant > 0.4) or stagnant > 0.78:
        _ = ((score := max(25.0, 90.0 - stagnant * 70.0)), defects.append('AI_SLOP_SLIDESHOW_STIFFNESS'), fixes.append({'check': 'mechanical_symmetry_slideshow', 'defect':
          'AI_SLOP_SLIDESHOW_STIFFNESS', 'action': 'Break rigid mirror-symmetric slide stillness with asymmetric rule-of-thirds staging ' 'and continuous spring camera motion.'}))
    return ({'median_mirror_symmetry': round(med_sym, 3), 'stagnant_transition_ratio': round(stagnant, 3), 'symmetry_allowed': allow_sym}, score, defects, fixes)
def _check_copy_slop(texts: Sequence[str]) -> tuple[dict[str, Any], float, list[str], list[str], list[dict[str, str]]]:
    joined = '\n'.join(t.strip() for t in texts if t and t.strip())
    if not joined:
        return ({'texts_checked': 0}, 100.0, [], [], [])
    _ = ((cliches := find_ai_cliches(joined)), (emojis := _EMOJI_RX.findall(joined)), (low := joined.lower()), (catalog_hits := [term for term in _CATALOG_DRONE_TERMS if
      term.lower() in low]), (all_caps_lines := [ln.strip() for ln in joined.splitlines() if _ALL_CAPS_LINE_RX.match(ln.strip())]), (pen := (len(cliches) * 18.0 + max(0, len(
      emojis) - 1) * 12.0 + len(catalog_hits) * 15.0 + len(all_caps_lines) * 10.0)), (score := max(10.0, 100.0 - pen)), (defects := []), (warnings := []), (fixes := []))
    if len(cliches) >= 1 or len(emojis) >= 3 or len(catalog_hits) >= 2:
        _ = (defects.append('AI_SLOP_COPY_CLICHE_OR_EMOJI'), fixes.append({'check': 'copy_slop_audit', 'defect': 'AI_SLOP_COPY_CLICHE_OR_EMOJI', 'action':
          'Remove generic AI opener cliches, catalog-drone filler, and emoji bullet clutter; re' 'place with concise concrete sensory phrasing.'}))
    else:
        _ = warnings.append('COPY_SLOP_MINOR_WARN') if emojis or all_caps_lines or catalog_hits else None
    return ({'texts_checked': len(texts), 'cliche_hits': cliches, 'emoji_count': len(emojis), 'catalog_drone_hits': catalog_hits, 'all_caps_lines': len(all_caps_lines)}, score,
      defects, warnings, fixes)
def _check_card_clutter(frames: list[np.ndarray]) -> tuple[dict[str, Any], float, list[str], list[dict[str, str]]]:
    if not frames:
        return ({'skipped': True}, 100.0, [], [])
    rect_counts = []
    for f in frames:
        _ = ((gray := cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)), (edges := cv2.Canny(gray, 90, 210)))
        (contours, _), boxes, (h, w) = (cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE), 0, gray.shape[:2])
        frame_area = float(h * w)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < frame_area * 0.008 or area > frame_area * 0.35:
                continue
            _ = ((peri := cv2.arcLength(cnt, True)), (approx := cv2.approxPolyDP(cnt, 0.04 * peri, True)))
            if 4 <= len(approx) <= 8:
                _, _, bw, bh = cv2.boundingRect(approx)
                aspect = bw / float(max(1, bh))
                if aspect >= 2.2:
                    boxes += 1
        rect_counts.append(boxes)
    _ = ((med_boxes := float(np.median(rect_counts))), (defects := []), (fixes := []), (score := 100.0))
    if med_boxes >= 6.0:
        _ = ((score := max(25.0, 100.0 - (med_boxes - 4.0) * 14.0)), defects.append('AI_SLOP_CARD_CLUTTER'), fixes.append({'check': 'clutter_badge_overload', 'defect':
          'AI_SLOP_CARD_CLUTTER', 'action': 'Remove redundant pill badges and stacked rectangular card boxes; preserve clean nega' 'tive space around one focal visual.'}))
    return ({'median_pill_or_banner_boxes': round(med_boxes, 2)}, score, defects, fixes)
def _fingerprint_frames(frames: list[np.ndarray]) -> list[float]:
    if not frames:
        return []
    acc = np.zeros(32, dtype=np.float32)
    for f in frames:
        _ = ((hsv := cv2.cvtColor(f, cv2.COLOR_BGR2HSV)), (hist := cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten().astype(np.float32)), (nrm := float(
          np.linalg.norm(hist))))
        if nrm > 1e-06:
            acc += hist / nrm
    nrm_acc = float(np.linalg.norm(acc))
    if nrm_acc > 1e-06:
        acc /= nrm_acc
    return [round(float(x), 5) for x in acc]
def _check_history_diversity(frames: list[np.ndarray], history_dir: Path | None) -> tuple[dict[str, Any], list[str]]:
    fp = _fingerprint_frames(frames)
    if not fp or history_dir is None or (not Path(history_dir).is_dir()):
        return ({'compared': 0, 'max_similarity': 0.0, 'fingerprint_len': len(fp), 'fingerprint': fp}, [])
    _ = ((vec := np.array(fp, dtype=np.float32)), (max_sim := 0.0), (compared := 0))
    for p in sorted(Path(history_dir).glob('*.json')):
        try:
            _ = ((obj := json.loads(p.read_text(encoding='utf-8'))), (other := (obj.get('palette_fingerprint') or obj.get('checks', {}).get('cross_project_diversity', {}).get(
              'fingerprint'))))
            if isinstance(other, list) and len(other) == len(fp):
                _ = ((ovec := np.array(other, dtype=np.float32)), (denom := float(np.linalg.norm(vec) * np.linalg.norm(ovec))))
                if denom > 1e-06:
                    max_sim = max(max_sim, float(np.dot(vec, ovec) / denom))
                    compared += 1
        except (OSError, ValueError, TypeError):
            continue
    return ((warnings := (['TEMPLATE_MONOTONY_WARN'] if max_sim > 0.92 else [])), ({'compared': compared, 'max_similarity': round(max_sim, 4), 'fingerprint': fp}, warnings))[-1]
def audit_anti_slop(*, video: Path | None=None, images: Path | Sequence[np.ndarray] | None=None, texts: Sequence[str]=(), style_id: str='', history_dir: Path | None=None, strict:
  bool=False) -> AntiSlopReport:
    frames = _load_frames(video, images)
    (c1, s1, d1, f1), (c2, s2, d2, f2), (c3, s3, d3, w3, f3), (c4, s4, d4, f4), (c5, w5), weights = (_check_gradient_blob(frames), _check_symmetry_slideshow(frames, style_id),
      _check_copy_slop(texts), _check_card_clutter(frames), _check_history_diversity(frames, history_dir), (0.3, 0.25, 0.25, 0.2))
    _ = ((score := (s1 * weights[0] + s2 * weights[1] + s3 * weights[2] + s4 * weights[3])), (hard_defects := tuple(d1 + d2 + d3 + d4)), (warnings := tuple(w3 + w5)), (
      fixes := tuple(f1 + f2 + f3 + f4)))
    return ((verdict := ('FAIL_AI_SLOP' if hard_defects or score < 80.0 or (strict and warnings) else 'WARN' if warnings else 'PASS')), AntiSlopReport(verdict=verdict,
      score=score, checks={'slop_gradient_blob': c1, 'mechanical_symmetry_slideshow': c2, 'copy_slop_audit': c3, 'clutter_badge_overload': c4, 'cross_project_diversity': c5},
      hard_defects=hard_defects, warnings=warnings, fixes=fixes, forecast={'status': 'UNVERIFIED', 'note':
      'Anti-slop checks measure visual and copy craft originality; real reach requires live' ' A/B testing.'}))[-1]
def main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge anti-slop', description='5-dimension pure-CPU anti-AI-slop aesthetic gate.')), ap.add_argument('--video', type=Path,
      default=None, help='video file to audit'), ap.add_argument('--images', type=Path, default=None, help='image file or directory to audit'), ap.add_argument('--timeline',
      type=Path, default=None, help='optional timeline.json to extract card texts'), ap.add_argument('--text', action='append', default=[], help='copy text to audit (repeatable)')
      , ap.add_argument('--style', default='', help='optional style id (e.g. wes_symmetrical_pastel)'), ap.add_argument('--history-dir', type=Path, default=None,
      help='optional directory of previous reports for monotony check'), ap.add_argument('--strict', action='store_true', help='treat warnings as FAIL_AI_SLOP'), ap.add_argument(
      '--json', action='store_true', dest='as_json', help='emit JSON output'), (args := ap.parse_args(argv)))
    try:
        texts = list(args.text)
        if args.timeline and args.timeline.is_file():
            tl = json.loads(args.timeline.read_text(encoding='utf-8'))
            for c in tl.get('cards', []):
                _ = texts.append(str(c['text'])) if isinstance(c, dict) and c.get('text') else None
        return ((rep := audit_anti_slop(video=args.video, images=args.images, texts=texts, style_id=args.style, history_dir=args.history_dir, strict=args.strict)), print(
          json.dumps(rep.to_dict(), ensure_ascii=False, indent=2)), 0 if rep.verdict != 'FAIL_AI_SLOP' else 2)[-1]
    except (ValueError, OSError, json.JSONDecodeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
if __name__ == '__main__':
    sys.exit(main())
