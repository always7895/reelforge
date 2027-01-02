from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field

from reelforge.audio.words import Words
from reelforge.backends.base import Strict
from reelforge.clip.faces import Box
from reelforge.clip.faces import detector as face_detector_default
from reelforge.media import _line, atomic_write_json, is_media, kill_tree, probe, run, tool
from reelforge.post.master_assembler import MIN_CONTRAST, CardLayer, Timeline, captions
from reelforge.qa import enforced_rules, structure_gate, vqa_gate
from reelforge.qa.stream_bus import CHUNK_SIZE, OVERLAP, iter_chunks, run_gates_single_pass
from reelforge.qa.structure_gate import FORECAST, detect_cuts
from reelforge.qa.vqa_gate import SMALL

TRACK_TARGETS: dict[str, dict[str, tuple[float, float]]] = {'short_drama': {'cut_rate_per_min': (14.0, 36.0), 'median_shot_s': (1.5, 4.0), 'rhythm_cv': (0.18, 0.9),
  'hook_3s_motion_mad': (1.2, 40.0)}, 'product_craft': {'cut_rate_per_min': (12.0, 32.0), 'median_shot_s': (1.8, 4.5), 'rhythm_cv': (0.15, 0.85), 'hook_3s_motion_mad': (1.0, 35.0)
  }, 'model_lifestyle': {'cut_rate_per_min': (14.0, 38.0), 'median_shot_s': (1.4, 3.8), 'rhythm_cv': (0.15, 0.9), 'hook_3s_motion_mad': (1.2, 40.0)}, 'explainer_edu': {
  'cut_rate_per_min': (10.0, 28.0), 'median_shot_s': (2.0, 5.5), 'rhythm_cv': (0.15, 0.85), 'hook_3s_motion_mad': (0.9, 35.0)}, 'unboxing_review': {'cut_rate_per_min': (12.0,
  34.0), 'median_shot_s': (1.6, 4.5), 'rhythm_cv': (0.15, 0.9), 'hook_3s_motion_mad': (1.0, 35.0)}, 'long_doc': {'cut_rate_per_min': (4.0, 18.0), 'median_shot_s': (3.0, 12.0),
  'rhythm_cv': (0.12, 1.1), 'hook_3s_motion_mad': (0.8, 35.0), 'window_45_90s_cut_rate': (3.0, 20.0)}}
GREETING_ANTIPATTERNS = ('\\bhey\\s+guys\\b', '\\bhi\\s+everyone\\b', '\\bhello\\s+everyone\\b', '\\bwelcome\\s+back\\b', "\\bin\\s+today'?s\\s+video\\b", '大家好', '哈囉大家',
  '歡迎回到', '今天我們要來')
_GREETING_RX = re.compile('|'.join(GREETING_ANTIPATTERNS), re.I)
class ReferenceBlueprint(Strict):
    source_name: str
    width: int
    height: int
    aspect_ratio: str
    fps: float
    duration_s: float
    total_frames: int
    cuts_count: int
    cut_rate_per_min: float
    median_shot_s: float
    rhythm_cv: float
    hook_3s_motion_mad: float
    first_motion_s: float | None
    opening_cuts_3s: int
    rolling_window_45_90s_cut_rate: float | None = None
    audio_lufs: float | None = None
    audio_true_peak: float | None = None
    speech_ratio_est: float | None = None
    brightness_mean: float
    contrast_std: float
    dominant_motion_profile: str
    forecast: dict[str, Any] = Field(default_factory=lambda: dict(FORECAST))
def _ensure_local_media(video_path: Path | str) -> Path:
    raw = str(video_path)
    if re.match('^[a-zA-Z][a-zA-Z0-9+.-]+:[\\\\/]', raw):
        raise ValueError('analyze_reference accepts local files only; URLs and network streams are forbidden')
    p = Path(video_path)
    if not p.is_file():
        raise FileNotFoundError(f'local video file not found: {p}')
    if not is_media(p):
        raise ValueError(f'{p.name} is not a recognized local video/audio file (playlists/scripts are refused)')
    return p
def _decode_local_stream(video: Path, width: int, height: int, *, gray: bool=True):
    import tempfile as _tf

    from reelforge.media import _Limit, stall_s, total_s
    _ = ((pix := ('gray' if gray else 'bgr24')), (ch := (1 if gray else 3)), (cmd := [tool('ffmpeg'), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe', '-i', str(
      video), '-map', '0:v:0', '-vf', f'scale={width}:{height}:flags=area', '-fps_mode', 'passthrough', '-f', 'rawvideo', '-pix_fmt', pix, '-']), (err_f := _tf.TemporaryFile()), (
      p := subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=err_f)), (size := (width * height * ch)), (step := stall_s()), (limit := _Limit(p,
      total_s())))
    try:
        while True:
            with limit.within(step):
                buf = p.stdout.read(size)
            if len(buf) != size:
                break
            yield np.frombuffer(buf, np.uint8).reshape((height, width) if gray else (height, width, 3))
        with limit.within(step):
            code = p.wait()
        if (cause := limit.cause()):
            raise RuntimeError(f'ffmpeg local decode stalled/timed out after {cause.timeout:g}s') from cause
        if code:
            _ = (err_f.seek(0), (err := _line(err_f.read())))
            raise RuntimeError(f'ffmpeg local decode failed: {err}')
    finally:
        _ = (limit.cancel(), p.stdout.close(), kill_tree(p), p.wait(), err_f.close())
def _decode_local_gray(video: Path, width: int, height: int):
    return _decode_local_stream(video, width, height, gray=True)
def _audio_numeric_stats(video: Path) -> tuple[float | None, float | None, float | None]:
    _ = ((log := run([tool('ffmpeg'), '-hide_banner', '-nostdin', '-protocol_whitelist', 'file,pipe', '-i', str(video), '-map', '0:a:0', '-af', 'ebur128=peak=true:framelog=quiet',
      '-f', 'null', '-']).stderr.decode('utf-8', 'replace')), (s := log[log.rfind('Summary:'):]), (m_i := re.search('I:\\s+(-?[\\d.]+|-inf) LUFS', s)), (m_p := re.search(
      'Peak:\\s+(-?[\\d.]+|-inf) dBFS', s)), (lufs := (float(m_i[1]) if m_i and m_i[1] != '-inf' else None)), (peak := (float(m_p[1]) if m_p and m_p[1] != '-inf' else None)), (
      raw := run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-protocol_whitelist', 'file,pipe', '-i', str(video), '-map', '0:a:0', '-ac', '1', '-ar', '8000', '-f', 's16le', '-'])
      .stdout), (arr := (np.frombuffer(raw, '<i2').astype(np.float32) / 32768.0)), (win := 800), (n_win := (len(arr) // win)))
    if n_win == 0:
        return (lufs, peak, 0.0)
    return ((rms := np.sqrt((arr[:n_win * win].reshape(n_win, win) ** 2).mean(axis=1) + 1e-12)), (active := float((20.0 * np.log10(rms) > -38.0).mean())), (lufs, peak, round(
      active, 3)))[-1]
def _build_blueprint_from_stats(video: Path, info: dict, *, counted: int, cuts: list[int], hook_diffs: list[float], all_diffs: list[float], bright_sum: float, std_sum: float,
  first_motion_s: float | None, hook_n: int) -> dict[str, Any]:
    num, den = map(int, info['fps'].split('/'))
    _ = ((fps := (num / den)), (duration_s := round(info['frames'] / fps, 3)), (lengths_f := np.diff([0, *cuts, max(1, counted)])), (lengths_s := (lengths_f / fps)), (
      rhythm_cv := (round(float(lengths_s.std() / lengths_s.mean()), 3) if len(lengths_s) > 1 and lengths_s.mean() > 0 else 0.0)), (median_shot_s := round(float(np.median(
      lengths_s)), 3)), (cut_rate := round(len(cuts) / max(duration_s / 60.0, 1e-06), 2)), (opening_cuts := sum(c < hook_n for c in cuts)), (hook_mad := (round(float(np.mean(
      hook_diffs)), 3) if hook_diffs else 0.0)), (win_45_90 := None))
    if duration_s >= 45.0:
        _ = ((win_end := min(duration_s, 90.0)), (win_dur_min := max((win_end - 45.0) / 60.0, 1e-06)), (win_cuts := sum(45.0 <= c / fps <= win_end for c in cuts)), (
          win_45_90 := round(win_cuts / win_dur_min, 2)))
    lufs = peak = speech_ratio = None
    if info['channels']:
        lufs, peak, speech_ratio = _audio_numeric_stats(video)
    return ((mean_m := (float(np.mean(all_diffs)) if all_diffs else 0.0)), (profile := ('high_kinetic' if mean_m >= 6.0 else 'moderate_motion' if mean_m >= 1.5 else 'calm_static')
      ), (ratio := (info['width'] / info['height'])), (aspect := ('16:9' if abs(ratio - 16 / 9) < 0.05 else '9:16' if abs(ratio - 9 / 16) < 0.05 else
      f"{info['width']}:{info['height']}")), (bp := ReferenceBlueprint(source_name=video.name, width=info['width'], height=info['height'], aspect_ratio=aspect, fps=round(fps, 3),
      duration_s=duration_s, total_frames=counted, cuts_count=len(cuts), cut_rate_per_min=cut_rate, median_shot_s=median_shot_s, rhythm_cv=rhythm_cv, hook_3s_motion_mad=hook_mad,
      first_motion_s=first_motion_s, opening_cuts_3s=opening_cuts, rolling_window_45_90s_cut_rate=win_45_90, audio_lufs=lufs, audio_true_peak=peak, speech_ratio_est=speech_ratio,
      brightness_mean=round(bright_sum / max(1, counted), 2), contrast_std=round(std_sum / max(1, counted), 2), dominant_motion_profile=profile)), bp.model_dump(mode='json'))[-1]
def analyze_reference(video_path: Path | str) -> dict[str, Any]:
    _ = ((video := _ensure_local_media(video_path)), (info := probe(video)))
    num, den = map(int, info['fps'].split('/'))
    _ = ((fps := (num / den)), (total := info['frames']), (size := (SMALL if info['width'] <= info['height'] else SMALL[::-1])), (hook_n := min(total, max(2, round(3.0 * fps)))),
      (hook_diffs := []), (all_diffs := []), (bright_sum := 0.0), (std_sum := 0.0), (prev := None), (first_motion_s := None), (detected_cuts := set()), (counted := 0))
    for start_idx, block, tail_len, is_last in iter_chunks(_decode_local_gray(video, *size), chunk_size=CHUNK_SIZE, overlap=OVERLAP):
        for c in detect_cuts(block):
            _ = detected_cuts.add(start_idx + c) if c >= min(4, tail_len) and (c < len(block) - 4 or is_last) else None
        _ = ((fresh := block[tail_len:]), (base := (start_idx + tail_len)))
        for j, frame in enumerate(fresh):
            idx = base + j
            bright_sum += float(frame.mean())
            std_sum += float(frame.std())
            if prev is not None:
                _ = ((d := float(np.abs(frame.astype(np.int16) - prev).mean())), all_diffs.append(d), hook_diffs.append(d) if idx < hook_n else None)
                if first_motion_s is None and d > 0.8:
                    first_motion_s = round((idx - 1) / fps, 3)
            prev = frame
            counted += 1
    return _build_blueprint_from_stats(video, info, counted=counted, cuts=sorted(detected_cuts), hook_diffs=hook_diffs, all_diffs=all_diffs, bright_sum=bright_sum,
      std_sum=std_sum, first_motion_s=first_motion_s, hook_n=hook_n)
def _box_intersection(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    (ix0, iy0), (ix1, iy1) = ((max(a[0], b[0]), max(a[1], b[1])), (min(a[2], b[2]), min(a[3], b[3])))
    return max(0, ix1 - ix0) * max(0, iy1 - iy0)
def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    inter = _box_intersection(a, b)
    if inter <= 0:
        return 0.0
    return ((area_a := (max(0, a[2] - a[0]) * max(0, a[3] - a[1]))), (area_b := (max(0, b[2] - b[0]) * max(0, b[3] - b[1]))), (union := (area_a + area_b - inter)),
      inter / union if union > 0 else 0.0)[-1]
def face_occlusion_ratio(face_box: tuple[int, int, int, int], card_box: tuple[int, int, int, int]) -> float:
    return ((area_f := (max(0, face_box[2] - face_box[0]) * max(0, face_box[3] - face_box[1]))), _box_intersection(face_box, card_box) / area_f if area_f > 0 else 0.0)[-1]
def detect_face_card_occlusion(
    video_path: Path,
    tl: Timeline,
    *,
    face_detector: Callable[[np.ndarray], list[Box]] | None = None,
    iou_threshold: float = 0.05,
    face_coverage_threshold: float = 0.15,
    max_samples_per_card: int = 5,
    font: str | None = None,
) -> dict[str, Any]:
    detector = face_detector or face_detector_default()
    if detector is None:
        return {'status': 'SKIP', 'detail': 'Face detector (YuNet ONNX / Haar) unavailable', 'collisions': [], 'advice': ''}
    if not tl.cards:
        return {'status': 'PASS', 'detail': 'no cards in timeline', 'collisions': [], 'advice': ''}
    from reelforge.media import decode
    card_specs = []
    for card in tl.cards:
        if card.layer == 'behind_subject':
            continue
        if card.mode == 'karaoke' and (not card.words or not card.words.is_file()):
            continue
        for part, words in captions(card, tl.fps):
            layer = CardLayer(part, tl, font, words)
            if layer.lines:
                cbox = (min(b[0] for b in layer.lines), min(b[1] for b in layer.lines), max(b[2] for b in layer.lines), max(b[3] for b in layer.lines))
            else:
                cbox = layer.box
            _ = ((span := max(1, part.last - part.first + 1)), (step := max(1, span // max_samples_per_card)), (sample_idx := list(range(part.first, part.last + 1, step))[:
              max_samples_per_card]), card_specs.append((part, layer.shown, cbox, set(sample_idx))))
    wanted = sorted({i for *_, s in card_specs for i in s})
    if not wanted:
        return {'status': 'PASS', 'detail': 'no active foreground card frames', 'collisions': [], 'advice': ''}
    scale = min(1.0, 640 / max(tl.width, tl.height))
    sw, sh = (max(32, round(tl.width * scale)), max(32, round(tl.height * scale)))
    (sx, sy), wanted_set, max_frame, collisions = ((tl.width / sw, tl.height / sh), set(wanted), wanted[-1], [])
    for idx, gray in enumerate(decode(video_path, sw, sh, gray=True, count=max_frame + 1)):
        if idx not in wanted_set:
            continue
        faces_small = detector(gray)
        if not faces_small:
            continue
        faces_full = [(round(x * sx), round(y * sy), round((x + w) * sx), round((y + h) * sy)) for x, y, w, h in faces_small]
        for part, shown, cbox, sset in card_specs:
            if idx not in sset:
                continue
            for fbox in faces_full:
                _ = ((iou := box_iou(fbox, cbox)), (fcov := face_occlusion_ratio(fbox, cbox)))
                if iou > iou_threshold or fcov > face_coverage_threshold:
                    _ = (
                        (face_cy := ((fbox[1] + fbox[3]) / 2.0)),
                        (suggest := ("bottom" if face_cy < tl.height * 0.5 else "top")),
                        collisions.append(
                            {
                                "frame": idx,
                                "card": shown[:40],
                                "position": part.position,
                                "iou": round(iou, 4),
                                "face_coverage": round(fcov, 4),
                                "face_box": list(fbox),
                                "card_box": list(cbox),
                                "suggested_position": suggest,
                            }
                        ),
                    )
    if collisions:
        return ((worst := max(collisions, key=lambda x: (x['face_coverage'], x['iou']))), {'status': 'FAIL', 'detail':
          f'FACE_CARD_OCCLUSION: {len(collisions)} hit(s), worst face_cov=' + f"{worst['face_coverage']:.2f} (IoU={worst['iou']:.3f}) on " +
          f"{worst['card']!r} at frame {worst['frame']}", 'collisions': collisions[:20], 'advice': f"Move card {worst['card']!r} from {worst['position']!r} to " +
          f"{worst['suggested_position']!r} to avoid face overlap"})[-1]
    return {'status': 'PASS', 'detail': f'0 face-card collisions across {len(wanted)} sampled frame(s)', 'collisions': [], 'advice': ''}
def check_opening_greeting(words_path: Path | None) -> dict[str, Any]:
    if not words_path or not Path(words_path).is_file():
        return {'status': 'SKIP', 'detail': 'no words.json provided', 'advice': ''}
    _ = ((words := Words.model_validate_json(Path(words_path).read_bytes())), (early := ' '.join(w.word for w in words.words if w.start_s < 3.0)))
    if (m := _GREETING_RX.search(early)):
        return {'status': 'WARN', 'detail': f'OPENING_GREETING_ANTIPATTERN: first 3s contains filler greeting {m.group(0)!r}', 'advice':
          'Replace greeting with the core visual question or physical contrast in the first 1.5s'}
    return {'status': 'PASS', 'detail': 'first 3s free of greeting anti-patterns', 'advice': ''}
def evaluate_alignment(video_path: Path | str, timeline_path: Path | str | None=None, *, track: str='explainer_edu', compliance_hook: Callable[[dict[str, Any]], list[str]] |
  None=None, words_path: Path | str | None=None, blueprint: dict[str, Any] | None=None, face_detector: Callable[[np.ndarray], list[Box]] | None=None, use_vlm: bool=False,
  check_lip_sync: bool=False) -> dict[str, Any]:
    if track not in TRACK_TARGETS:
        raise ValueError(f"unknown track {track!r}; choose {', '.join(TRACK_TARGETS)}")
    _ = ((video := _ensure_local_media(video_path)), (tl := (Timeline.model_validate_json(Path(timeline_path).read_bytes()) if timeline_path else None)), (info := probe(video)))
    num, den = map(int, info['fps'].split('/'))
    _ = ((fps_f := (num / den)), (fps_int := max(1, round(fps_f))), (duration_est := (info['frames'] / fps_f)), (size := (SMALL if info['width'] <= info['height'] else SMALL[::-1]
      )), (struct_pol := structure_gate.StructurePolicy(min_shots=1 if duration_est < 6.0 else 3)), (w_path := (Path(words_path) if words_path else next((c.words for c in
      tl.cards if c.words), None) if tl else None)), (preset := ('documentary' if track == 'long_doc' or duration_est >= 60.0 else 'viral_short')), (
      sp_out := run_gates_single_pass(video, vqa_t=vqa_gate.Thresholds(width=info['width'], height=info['height'], fps=fps_int), struct_p=struct_pol, rhythm_preset=preset,
      timeline=tl, words=w_path, need_vqa=True, need_structure=True, need_hook=True, need_rhythm=True, need_blueprint=True, frame_iter=_decode_local_stream(video, *size,
      gray=False), info=info)), (bp_v := sp_out['bus']['blueprint_video']), (ref := _build_blueprint_from_stats(video, info, **bp_v)), (vqa_res := sp_out['vqa']), (
      struct_res := sp_out['structure']), (hook_res := sp_out['hook']), (rhythm_res := sp_out['rhythm']), (targets := dict(TRACK_TARGETS[track])))
    if blueprint:
        for k in ('cut_rate_per_min', 'median_shot_s', 'rhythm_cv', 'hook_3s_motion_mad'):
            if isinstance(blueprint.get(k), (int, float)):
                _ = ((v := float(blueprint[k])), targets.__setitem__(k, (round(v * 0.6, 3), round(v * 1.5, 3))))
    gates = []
    def add_gate(gid: str, status: str, detail: str, advice: str='') -> None:
        gates.append({'id': gid, 'status': status, 'detail': detail, 'advice': advice})
    _ = ((want_aspect := ('16:9' if track == 'long_doc' else '9:16' if ref['height'] > ref['width'] else ref['aspect_ratio'])), (fmt_ok := (bool(info['cfr']) and ref[
      'aspect_ratio'] == want_aspect)), add_gate('FORMAT_AND_CFR', 'PASS' if fmt_ok else 'FAIL', f"{info['width']}x{info['height']} ({ref['aspect_ratio']}), cfr={info['cfr']}",
      '' if fmt_ok else f'Conform to constant frame rate and {want_aspect}'), add_gate('HOOK_OPENING_BLACK', 'FAIL' if hook_res['black'] else 'PASS',
      f"black frames in first 3s: {hook_res['black'][:5]}" if hook_res['black'] else 'no black frames in first 3s', 'Trim black lead-in frames before frame 0' if hook_res['black']
      else ''), (h_fails := [f for f in struct_res['fails'] if f.startswith('hook:')]), add_gate('HOOK_MOTION_DENSITY', 'FAIL' if h_fails else 'PASS', '; '.join(h_fails) if
      h_fails else f"density={struct_res['hook']['density']}, first_motion_s=" + f"{struct_res['hook']['first_motion_s']}", 'Start physical motion within 0.25s' if h_fails else
      ''), (fl := vqa_res['flash']), add_gate('FLASH_SAFETY', 'FAIL' if fl['fails'] else 'PASS', '; '.join(fl['fails']) if fl['fails'] else
      f"max {fl['most_in_one_second']:g} flashes/s (limit {fl['limit']})", 'Reduce high-contrast strobing or saturated red flashes' if fl['fails'] else ''), add_gate(
      'FROZEN_BACKGROUND', 'FAIL' if vqa_res['frozen_background'] else 'PASS', f"frozen runs: {vqa_res['frozen_background']}" if vqa_res['frozen_background'] else
      'no frozen background runs', "Use moving background or mark intentional tripod shots camera='locked'" if vqa_res['frozen_background'] else ''), add_gate('DUPLICATE_FRAMES',
      'FAIL' if vqa_res['duplicates'] else 'PASS', f"duplicate frames: {vqa_res['duplicates'][:10]}" if vqa_res['duplicates'] else '0 duplicate frames',
      'Conform source frame rate without frame duplication' if vqa_res['duplicates'] else ''), (aud_fails := [f for f in vqa_res['fails'] if any(k in f for k in ('no audio',
      'loudness', 'peak', 'mono'))]), add_gate('AUDIO_LOUDNESS_AND_MONO', 'FAIL' if aud_fails else 'PASS', '; '.join(aud_fails) if aud_fails else
      f"loudness={vqa_res.get('loudness', {}).get('lufs')}" + f" LUFS, mono_loss={vqa_res.get('mono_loss_lu')} LU", 'Master audio to -14 LUFS, <= -1 dBTP, mono-safe' if
      aud_fails else ''))
    if tl and tl.cards:
        _ = ((c_fails := [f for f in struct_res['fails'] if f.startswith('contrast:')]), add_gate('TEXT_CONTRAST_WCAG', 'FAIL' if c_fails else 'PASS', '; '.join(c_fails) if
          c_fails else f"contrast={struct_res.get('contrast')}", f'Keep all card layers >= {MIN_CONTRAST} WCAG contrast' if c_fails else ''))
    else:
        add_gate('TEXT_CONTRAST_WCAG', 'SKIP', 'no timeline with cards provided')
    _ = ((r_issues := list(rhythm_res['fails'])), (w45 := ref['rolling_window_45_90s_cut_rate']))
    if (track == 'long_doc' or ref['duration_s'] >= 90.0) and w45 is not None:
        lo45, hi45 = targets.get('window_45_90s_cut_rate', (3.0, 20.0))
        _ = r_issues.append(f'WINDOW_45_90S_CUT_RATE: {w45}/min outside [{lo45}, {hi45}]') if not lo45 <= w45 <= hi45 else None
    add_gate('VISUAL_RHYTHM_VARIETY', 'FAIL' if r_issues else 'PASS', '; '.join(r_issues) if r_issues else
      f"entropy={rhythm_res['variety_entropy']}, cv={rhythm_res['rhythm_cv']}, 45-90s_rate={w45}", 'Vary shot subjects and maintain steady visual switches in 45-90s window' if
      r_issues else '')
    if tl and tl.cards:
        _ = ((occ := detect_face_card_occlusion(video, tl, face_detector=face_detector)), add_gate('FACE_CARD_OCCLUSION', occ['status'], occ['detail'], occ['advice']))
    else:
        _ = ((occ := {'status': 'SKIP', 'collisions': []}), add_gate('FACE_CARD_OCCLUSION', 'SKIP', 'no timeline with cards provided'))
    _ = ((greet := check_opening_greeting(w_path)), add_gate('OPENING_GREETING_ANTIPATTERN', greet['status'], greet['detail'], greet['advice']), (comp_fails := []), (
      texts_to_check := ' '.join([*(c.text for c in (tl.cards if tl else ())), *(c.second_line for c in (tl.cards if tl else ()))])))
    if w_path and Path(w_path).is_file():
        texts_to_check += ' ' + ' '.join(w.word for w in Words.model_validate_json(Path(w_path).read_bytes()).words)
    _ = comp_fails.append(f'UNVERIFIED_VIEW_CLAIM: {hype}') if (hype := sorted({m.group(0).lower() for m in enforced_rules._HYPE_RX.finditer(texts_to_check)})) else None
    if compliance_hook:
        comp_fails += list(compliance_hook({'video': str(video), 'track': track, 'blueprint': ref, 'text': texts_to_check}))
    if comp_fails:
        add_gate('COMPLIANCE_AND_HYPE_GUARD', 'FAIL', '; '.join(comp_fails), 'Remove hype claims and resolve compliance findings')
    elif use_vlm:
        add_gate('COMPLIANCE_AND_HYPE_GUARD', 'REVIEW', 'VLM visual review requested; advisory REVIEW only, never auto-approves', 'Inspect frames manually')
    else:
        add_gate('COMPLIANCE_AND_HYPE_GUARD', 'PASS', '0 compliance or hype-claim violations')
    alignment = {}
    for metric, (lo, hi) in targets.items():
        _ = ((val := ref.get('rolling_window_45_90s_cut_rate' if metric == 'window_45_90s_cut_rate' else metric)), alignment.__setitem__(metric, {'measured': val, 'target_range':
          [lo, hi], 'in_range': lo <= val <= hi if val is not None else None}))
    _ = ((fails := [f"{g['id']}: {g['detail']}" for g in gates if g['status'] == 'FAIL']), (warnings := [f"{g['id']}: {g['detail']}" for g in gates if g['status'] in ('WARN',
      'REVIEW')]), (lip_sync_res := None))
    if check_lip_sync:
        from reelforge.qa import lip_sync_gate
        lip_sync_res = lip_sync_gate.run_gate(video, face_detector=face_detector)
        if lip_sync_res['fails']:
            fails += lip_sync_res['fails']
    out = {'video': video.name, 'track': track, 'blueprint': ref, 'alignment': alignment, 'gates': gates, 'face_card_occlusion': occ, 'fails': fails, 'warnings': warnings,
      'verdict': 'FAIL' if fails else 'PASS', 'forecast': dict(FORECAST)}
    if lip_sync_res is not None:
        out['lip_sync'] = lip_sync_res
    return out
def calibrate(reports_dir: Path | str, analytics_summary_path: Path | str, *, track: str | None=None, min_samples: int=20, min_views: int=1000) -> dict[str, Any]:
    rdir, apath = (Path(reports_dir), Path(analytics_summary_path))
    if not rdir.is_dir():
        raise FileNotFoundError(f'reports directory not found: {rdir}')
    if not apath.is_file():
        raise FileNotFoundError(f'analytics summary not found: {apath}')
    _ = ((analytics := json.loads(apath.read_text(encoding='utf-8'))), (videos := analytics.get('videos', [])), (by_key := {}))
    for v in videos:
        for key in (v.get('id'), v.get('title'), Path(str(v.get('id', ''))).stem):
            if key:
                by_key[str(key).casefold()] = v
    _ = ((matched := []), (seen_videos := set()))
    for p in sorted(rdir.glob('*.json')):
        try:
            rep = json.loads(p.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if not isinstance(rep, dict) or 'blueprint' not in rep:
            continue
        if track and rep.get('track') != track:
            continue
        _ = ((bp := rep['blueprint']), (candidates := (rep.get('video_id'), rep.get('video'), Path(str(rep.get('video', ''))).stem, p.stem, bp.get('source_name'), Path(str(bp.get(
          'source_name', ''))).stem)), (stat := next((by_key[str(c).casefold()] for c in candidates if c and str(c).casefold() in by_key), None)))
        if not stat or (stat.get('views') or 0) < min_views:
            continue
        canon_key = str(stat.get('id') or stat.get('title') or bp.get('source_name') or p.stem).casefold()
        if canon_key in seen_videos:
            continue
        _ = (seen_videos.add(canon_key), matched.append((bp, stat)))
    n = len(matched)
    if n < min_samples:
        return {'status': 'INSUFFICIENT_SAMPLE', 'track': track or 'all', 'valid_samples': n, 'required_samples': min_samples, 'min_views': min_views, 'targets': None, 'note':
          f'Need at least {min_samples} distinct videos with >= {min_views}' + f' views each; found {n}. Keeping editorial defaults.', 'forecast': dict(FORECAST)}
    ret_lists = [[float(st[k]) for k in ('retention_3s', 'average_viewed', 'completion') if st.get(k) is not None] for _, st in matched]
    if all(ret_lists):
        scores = [float(np.mean(parts)) for parts in ret_lists]
    else:
        _ = ((log_views := [float(np.log1p(max(0.0, float(st.get('views') or 0)))) for _, st in matched]), (max_lv := max(max(log_views), 1.0)), (scores := [0.6 * float(np.mean(
          parts)) + 0.4 * (lv / max_lv) if parts else 0.4 * (lv / max_lv) for parts, lv in zip(ret_lists, log_views)]))
    _ = ((order := np.argsort(scores)[::-1]), (top_k := max(5, int(np.ceil(n * 0.4)))), (top_bps := [matched[int(i)][0] for i in order[:top_k]]), (fitted := {}))
    for metric in ('cut_rate_per_min', 'median_shot_s', 'rhythm_cv', 'hook_3s_motion_mad', 'rolling_window_45_90s_cut_rate'):
        vals = np.asarray([float(b[metric]) for b in top_bps if b.get(metric) is not None], dtype=np.float64)
        if len(vals) >= 5:
            lo, hi = np.quantile(vals, [0.2, 0.8])
            fitted[metric] = [round(float(lo), 3), round(float(hi), 3)]
    return {'status': 'CALIBRATED', 'track': track or 'all', 'valid_samples': n, 'top_cohort_size': top_k, 'min_views': min_views, 'targets': fitted, 'note':
      'Fitted from past channel exports using pure NumPy quantiles. Past correlation is not' ' proof of future reach.', 'forecast': dict(FORECAST)}
def main_analyze_ref(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge analyze-ref', description='Extract pure numeric structural blueprint from a local reference video.')), ap.add_argument(
      'video', type=Path), ap.add_argument('--out', type=Path, help='optional JSON path to save the blueprint'), (a := ap.parse_args(argv)))
    try:
        bp = analyze_reference(a.video)
        if a.out:
            _ = (a.out.parent.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out, bp))
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(bp, ensure_ascii=False, indent=1)), 0)[-1]
def main_benchmark(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge benchmark', description='Run 12-gate structural alignment & face-card occlusion benchmark.')), ap.add_argument('video',
      type=Path), ap.add_argument('--timeline', type=Path), ap.add_argument('--track', choices=tuple(TRACK_TARGETS), default='explainer_edu'), ap.add_argument('--words',
      type=Path), ap.add_argument('--blueprint', type=Path, help='optional ReferenceBlueprint JSON from analyze-ref'), ap.add_argument('--use-vlm', action='store_true',
      help='mark VLM review slot as REVIEW (advisory only)'), ap.add_argument('--lip-sync', action='store_true', help='also run CPU lip-activity sync check'), ap.add_argument(
      '--out', type=Path, help='optional JSON path to save benchmark report'), ap.add_argument('--json', action='store_true'), (a := ap.parse_args(argv)))
    try:
        _ = ((bp := (json.loads(a.blueprint.read_text(encoding='utf-8')) if a.blueprint else None)), (r := evaluate_alignment(a.video, a.timeline, track=a.track,
          words_path=a.words, blueprint=bp, use_vlm=a.use_vlm, check_lip_sync=a.lip_sync)))
        if a.out:
            _ = (a.out.parent.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out, r))
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)) if a.json or not a.out else print(
      f"{r['verdict']} {r['video']} ({len(r['fails'])} fails, {len(r['warnings'])} warnings)"), 1 if r['fails'] else 0)[-1]
def main_calibrate(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge calibrate', description='Calibrate track structural targets from real reports + analytics_summary.json.')),
      ap.add_argument('--reports', type=Path, required=True, help='folder containing benchmark report JSONs'), ap.add_argument('--analytics', type=Path, required=True,
      help='analytics_summary.json from reelforge analytics'), ap.add_argument('--track', choices=tuple(TRACK_TARGETS), default=None), ap.add_argument('--min-samples', type=int,
      default=20), ap.add_argument('--min-views', type=int, default=1000), ap.add_argument('--out', type=Path, help='optional JSON path to save calibrated targets'), (
      a := ap.parse_args(argv)))
    try:
        r = calibrate(a.reports, a.analytics, track=a.track, min_samples=a.min_samples, min_views=a.min_views)
        if a.out:
            _ = (a.out.parent.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out, r))
    except (ValueError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
def main(argv=None) -> int:
    return main_benchmark(argv)
