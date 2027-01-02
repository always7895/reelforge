'Platform UI safe-zone occlusion gate for 9:16 vertical short-form video (Shorts, TikTok, Reels, Xiaohongshu, Douyin).'
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from reelforge.audio.words import SINGLE, Words, join
from reelforge.backends.base import Strict
from reelforge.backends.flow import FlowPolicy
from reelforge.backends.registry import model_license
from reelforge.clip.beatsync import Beats, find_beats
from reelforge.media import atomic_write_json, decode, is_media, probe, run, tool
from reelforge.orchestration.cpm_dag import Task, critical_path, index, schedule, verify_schedule
from reelforge.post.master_assembler import Timeline, captions
from reelforge.qa.audio_realism_gate import check_foley
from reelforge.qa.enforced_rules import lint_prompt
from reelforge.qa.stream_bus import OVERLAP, iter_chunks
from reelforge.qa.structure_gate import FORECAST, detect_cuts, rhythm
from reelforge.qa.vqa_gate import SMALL, Thresholds, active_crop_bounds, black_frames

PLATFORM_SAFE_ZONES: dict[str, dict[str, float]] = {'youtube_shorts': {'top': 0.1, 'bottom': 0.2, 'left': 0.05, 'right': 0.16}, 'tiktok': {'top': 0.12, 'bottom': 0.24, 'left':
  0.05, 'right': 0.18}, 'instagram_reels': {'top': 0.12, 'bottom': 0.22, 'left': 0.05, 'right': 0.16}, 'xiaohongshu': {'top': 0.11, 'bottom': 0.2, 'left': 0.05, 'right': 0.15},
  'douyin': {'top': 0.12, 'bottom': 0.24, 'left': 0.05, 'right': 0.18}}
def check_box(box: tuple[float, float, float, float], platforms: Sequence[str]=()) -> dict[str, Any]:
    x0, y0, x1, y1 = box
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        raise ValueError(f'invalid normalized box {box}; require 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1')
    targets = list(PLATFORM_SAFE_ZONES) if not platforms or 'all' in platforms else list(platforms)
    if (bad := [p for p in targets if p not in PLATFORM_SAFE_ZONES]):
        raise ValueError(f"unknown platform(s): {bad}; choose {', '.join(PLATFORM_SAFE_ZONES)}")
    _ = ((per_platform := {}), (fails := []))
    for p in targets:
        _ = ((z := PLATFORM_SAFE_ZONES[p]), (hits := []), hits.append(f"top UI zone (y0={y0:.2f} < {z['top']:.2f})") if y0 < z['top'] else None, hits.append(
          f"bottom caption/bar zone (y1={y1:.2f} > {1.0 - z['bottom']:.2f})") if y1 > 1.0 - z['bottom'] else None, hits.append(f"left margin (x0={x0:.2f} < {z['left']:.2f})") if
          x0 < z['left'] else None, hits.append(f"right action buttons (x1={x1:.2f} > {1.0 - z['right']:.2f})") if x1 > 1.0 - z['right'] else None, per_platform.__setitem__(p, {
          'ok': not hits, 'collisions': hits}), fails.append(f"{p}: {'; '.join(hits)}") if hits else None)
    return {'box': [round(v, 3) for v in box], 'platforms': per_platform, 'fails': fails, 'verdict': 'FAIL' if fails else 'PASS'}
def check_timeline(tl: Timeline, platforms: Sequence[str]=()) -> dict[str, Any]:
    _ = ((sa := tl.safe_area), (area_box := (sa.left, sa.top, 1.0 - sa.right, 1.0 - sa.bottom)), (area_res := check_box(area_box, platforms)), (warnings := []), warnings.append(
      'NON_VERTICAL_FRAME: platform safe-zone presets are calibrated for 9:16 vertical video') if tl.width >= tl.height else None)
    for idx, c in enumerate(tl.cards, 1):
        if c.position == 'bottom' and sa.bottom < 0.2:
            warnings.append(f'card[{idx}] at bottom with safe_area.bottom={sa.bottom:.2f}' + ' may touch TikTok/Douyin bottom chrome')
    return {'safe_area_box': area_res['box'], 'platforms': area_res['platforms'], 'fails': area_res['fails'], 'warnings': warnings, 'verdict': area_res['verdict']}
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge safezone', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('--timeline',
      type=Path, help='Timeline JSON to inspect'), ap.add_argument('--box', help='normalized x0,y0,x1,y1 box (e.g. 0.08,0.14,0.80,0.74)'), ap.add_argument('--platforms',
      default='all', help="comma-separated platforms or 'all'"), (a := ap.parse_args(argv)))
    try:
        plats = [p.strip() for p in a.platforms.split(',') if p.strip()]
        if a.timeline:
            _ = ((tl := Timeline.model_validate_json(a.timeline.read_bytes())), (res := check_timeline(tl, plats)))
        elif a.box:
            vals = tuple(float(v) for v in a.box.split(','))
            if len(vals) != 4:
                raise ValueError('--box needs 4 comma-separated floats: x0,y0,x1,y1')
            res = check_box(vals, plats)
        else:
            ap.error('provide --timeline TIMELINE.json or --box x0,y0,x1,y1')
    except (ValueError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(res, ensure_ascii=False, indent=1)), 1 if res['verdict'] == 'FAIL' else 0)[-1]
if __name__ == '__main__':
    sys.exit(main())
class HookPolicy(Strict):
    black_s: float = Field(default=3.0, gt=0)
    max_text_s: float = Field(default=0.5, ge=0)
    max_voice_s: float = Field(default=0.5, ge=0)
    max_cjk_per_s: float = Field(default=9.0, gt=0)
    max_latin_per_s: float = Field(default=4.0, gt=0)
    silent_s: float = Field(default=1.0, gt=0)
    silent_db: float = -50.0
def density(text: str, seconds: float) -> dict[str, float]:
    return ((latin := re.findall("[^\\W_]+(?:['’.-][^\\W_]+)*", SINGLE.sub(' ', text))), {'cjk_per_s': round(len(SINGLE.findall(text)) / seconds, 2), 'latin_per_s': round(len(
      latin) / seconds, 2)})[-1]
def _hook_gate_run_gate(video, timeline: Timeline | None=None, words: Path | None=None, policy: HookPolicy | None=None, *, _bus: dict | None=None) -> dict:
    p, info, t = (policy or HookPolicy(), _bus['info'] if _bus and 'info' in _bus else probe(video), Thresholds())
    num, den = map(int, info['fps'].split('/'))
    fps = num / den
    if _bus is not None and 'hook_black' in _bus and (_bus.get('hook_black_s') == p.black_s):
        hook_blacks = list(_bus['hook_black'])
    else:
        _ = ((size := (SMALL if info['width'] <= info['height'] else SMALL[::-1])), (gray := list(decode(video, *size, gray=True, count=min(info['frames'], round(p.black_s * fps))
          ))), (crop_y := active_crop_bounds(size[0], size[1], timeline)))
        if crop_y is not None:
            cy0, cy1 = crop_y
            gray = [f[cy0:cy1] for f in gray]
        hook_blacks = black_frames(gray, t.black_mean, t.black_p99)
    r, fails, warnings, unmeasured = ({'black': hook_blacks}, [], [], [])
    _ = (fails.append(f"HOOK_BLACK: black frames {r['black'][:10]} in the first {p.black_s:g} s") if r['black'] else None, (texts := ([(c,
      f'{join(w.word for w in ws) or c.text} {c.second_line}'.strip()) for card in timeline.cards for c, ws in captions(card, timeline.fps)] if timeline else [])))
    if texts:
        _ = (r.__setitem__('text_s', round(min((c.settled for c, _ in texts)) / fps, 3)), warnings.append(
          f"HOOK_TEXT_LATE: the first text stands at {r['text_s']:g} s, {p.max_text_s:g} s is the limit") if r['text_s'] > p.max_text_s else None, r.__setitem__('density', [{
          'text': x} | density(x, (c.last - c.first + 1) / fps) for c, x in texts if c.first < p.black_s * fps]))
        warnings += [f"HOOK_TEXT_DENSE: {d['text']!r} asks for {d[k]:g} {unit} per second, {limit:g} is the limit" for d in r['density'] for k, unit, limit in (('cjk_per_s',
          'characters', p.max_cjk_per_s), ('latin_per_s', 'words', p.max_latin_per_s)) if d[k] > limit]
    else:
        unmeasured.append('HOOK_TEXT_LATE, HOOK_TEXT_DENSE: need a timeline with cards')
    _ = ((words := (words or next((c.words for c in timeline.cards if c.words), None) if timeline else words)), (spoken := (Words.model_validate_json(Path(words).read_bytes()) if
      words else None)))
    if not spoken:
        unmeasured.append('HOOK_VOICE_LATE: needs words.json')
    elif spoken.timing_source == 'script_estimated':
        unmeasured.append('HOOK_VOICE_LATE: the word times are estimated from the script')
    else:
        _ = (r.__setitem__('voice_s', spoken.words[0].start_s), warnings.append(f"HOOK_VOICE_LATE: the first word comes at {r['voice_s']:g} s, " +
          f'{p.max_voice_s:g} s is the limit') if r['voice_s'] > p.max_voice_s else None)
    level = -np.inf
    if info['channels']:
        _ = ((raw := run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', str(video), '-map', '0:a:0', '-t', f'{p.silent_s:g}', '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'])
          .stdout), (x := np.frombuffer(raw, '<f4').astype(np.float64)), (level := (10 * np.log10(max([1e-12, *(np.mean(x[i:i + 800] ** 2) for i in range(0, len(x), 800))])))))
    return (r.__setitem__('opening_db', round(float(level), 1) if np.isfinite(level) else None), warnings.append(f'HOOK_SILENT: nothing is heard in the first {p.silent_s:g} s') if
      level < p.silent_db else None, r | {'fails': fails, 'warnings': warnings, 'unmeasured': unmeasured, 'verdict': 'FAIL' if fails else 'PASS', 'limits': 'UNVERIFIED',
      'forecast': dict(FORECAST)})[-1]
def _hook_gate_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge hook-gate', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('video',
      type=Path), ap.add_argument('--timeline', type=Path), ap.add_argument('--words', type=Path, help='default: the words of the captions in the timeline'), ap.add_argument(
      '--json', action='store_true'), (a := ap.parse_args(argv)))
    try:
        r = _hook_gate_run_gate(a.video, Timeline.model_validate_json(a.timeline.read_bytes()) if a.timeline else None, a.words)
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else '\n'.join([r['verdict'], *r['fails'], *(f'warning: {x}' for x in r['warnings']), *(
      f'not measured: {x}' for x in r['unmeasured']), 'limits of the warnings: UNVERIFIED'])), 1 if r['fails'] else 0)[-1]
def audit_production_plan(plan: dict[str, Any], *, preset: PresetName='viral_short') -> dict[str, Any]:
    _ = ((fails := []), (warnings := []), (report := {'name': plan.get('name', 'unnamed'), 'preset': preset, 'forecast': FORECAST}), (cuts := (plan.get('cuts') or [])))
    if cuts:
        _ = ((labels := [str(c.get('subject', c.get('id', 'unknown'))) for c in cuts]), (durs := [float(c['seconds']) for c in cuts]), (pol := PRESETS[preset].model_copy(update={
          'single_subject_ok': bool(plan.get('single_subject_ok', False))})), (r_res := analyze_sequence(labels, durs, pol)), report.__setitem__('rhythm', r_res))
        fails += r_res['fails']
        warnings += r_res['warnings']
    _ = ((bgm_rms := plan.get('bgm_rms_dbfs')), (foley_cues := (plan.get('foley_cues') or [])))
    if foley_cues:
        f_results = []
        for cue in foley_cues:
            _ = ((res := check_foley(cue['material'], stem=Path(cue['stem']) if cue.get('stem') else None, source_name=str(cue.get('source_name', '')), gain_dbfs=cue.get(
              'gain_dbfs'), bgm_rms_dbfs=bgm_rms)), f_results.append({'id': cue.get('id', ''), **res}))
            fails += [f"foley[{cue.get('id', '')}]: {f}" for f in res['fails']]
            warnings += [f"foley[{cue.get('id', '')}]: {w}" for w in res['warnings']]
        report['audio_realism'] = {'checked': len(f_results), 'failed': sum(1 for r in f_results if r['verdict'] == 'FAIL'), 'cues': f_results}
    prompts = plan.get('prompts') or []
    if prompts:
        p_results = []
        for item in prompts:
            _ = ((text := (item if isinstance(item, str) else str(item.get('prompt', '')))), (cause := ('' if isinstance(item, str) else str(item.get('cause', '')))), (
              res := lint_prompt(text, cause=cause)), p_results.append({'id': '' if isinstance(item, str) else item.get('id', ''), **res}))
            fails += res['fails']
            warnings += res['warnings']
        report['prompts'] = {'checked': len(p_results), 'failed': sum(1 for r in p_results if r['verdict'] == 'FAIL'), 'items': p_results}
    _ = ((intended_use := str(plan.get('intended_use', 'commercial')).strip().lower()), (raw_models := (plan.get('models') or [])))
    if raw_models:
        m_items = []
        for item in raw_models:
            _ = ((name := (item if isinstance(item, str) else str(item.get('model', '')))), (override := ('' if isinstance(item, str) else str(item.get('commercial_override', ''))
              )), (lic := model_license(name)), (blocked := (intended_use == 'commercial' and lic.tier == 'L3' and (not ('Commercial-Override:' in override and 'https://' in
              override)))), m_items.append({'model': name, 'tier': lic.tier, 'commercial_use': lic.commercial_use, 'blocked': blocked}), fails.append(
              f'L3_NONCOMMERCIAL_MODEL: {name!r} ({lic.license_id}) is forbidden in commercial plans') if blocked else None)
        report['licenses'] = {'intended_use': intended_use, 'checked': len(m_items), 'items': m_items}
    biometrics = plan.get('biometric_actions') or []
    if biometrics:
        b_items = []
        for act in biometrics:
            _ = ((aid := str(act.get('id', act.get('kind', 'biometric')))), (ok := (act.get('consent_recorded') is True)), b_items.append({'id': aid, 'kind': str(act.get('kind',
              '')), 'consent_recorded': ok}), fails.append(f'BIOMETRIC_CONSENT_REQUIRED: {aid!r} requires explicit consent_recorded=True') if not ok else None)
        report['biometrics'] = {'checked': len(b_items), 'items': b_items}
    transitions = [str(t) for t in plan.get('transitions') or [] if str(t).strip()]
    _ = ((transitions := ([str(c['transition']) for c in cuts if c.get('transition')] if not transitions and cuts else transitions)), (uniq_trans := sorted(set(transitions))),
      warnings.append(f'EXCESSIVE_TRANSITION_VARIETY: plan uses {len(uniq_trans)}' + f' transition kinds {uniq_trans} (recommended <= 2)') if len(uniq_trans) > 2 else None, (
      raw_tasks := (plan.get('tasks') or [])))
    if raw_tasks:
        _ = ((tasks := [Task.model_validate(t) for t in raw_tasks]), (dag := index(tasks)), (pol := (FlowPolicy.model_validate(plan['flow_policy']) if plan.get('flow_policy') else
          FlowPolicy())), (budget := plan.get('credit_budget')), (slots := schedule(dag, policy=pol, budget=budget)), (v_errs := verify_schedule(dag, slots, policy=pol,
          budget=budget)))
        if v_errs:
            fails += [f'schedule: {e}' for e in v_errs]
        _ = ((cp := critical_path(dag)), report.__setitem__('schedule', {'tasks': len(slots), 'makespan_s': round(max((s.end for s in slots), default=0.0), 2), 'critical_path_s':
          round(cp['makespan_s'], 2), 'total_credits': sum(t.credits for t in tasks), 'verified': not v_errs, 'slots': [s.model_dump(mode='json') for s in slots]}))
    return (report.__setitem__('fails', fails), report.__setitem__('warnings', warnings), report.__setitem__('verdict', 'FAIL' if fails else 'PASS'), report)[-1]
def _production_audit_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge audit-production', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('plan',
      type=Path, help='JSON production plan with cuts, foley_cues, prompts, models, biometric_actions and/o' 'r tasks'), ap.add_argument('--preset', choices=('viral_short',
      'documentary'), default='viral_short'), ap.add_argument('--out', type=Path, help='optional path to write full JSON audit report'), (a := ap.parse_args(argv)))
    try:
        _ = ((data := json.loads(a.plan.read_text(encoding='utf-8'))), (res := audit_production_plan(data, preset=a.preset)))
        if a.out:
            _ = (a.out.parent.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out, res))
    except (ValueError, OSError, KeyError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(res, ensure_ascii=False, indent=1)), 1 if res['verdict'] == 'FAIL' else 0)[-1]
RHYTHM_PROFILES: dict[str, dict[str, float]] = {'shorts_social': {'max_entry_delay_s': 0.5, 'min_bpm': 85.0, 'max_bpm': 175.0, 'min_confidence': 0.22, 'max_median_err_ms': 45.0,
  'max_drift_frames': 2.0, 'min_speed': 0.98}, 'documentary_interview': {'max_entry_delay_s': 2.0, 'min_bpm': 60.0, 'max_bpm': 180.0, 'min_confidence': 0.12, 'max_median_err_ms':
  90.0, 'max_drift_frames': 4.0, 'min_speed': 0.98}, 'broadcast_ebu': {'max_entry_delay_s': 1.5, 'min_bpm': 60.0, 'max_bpm': 180.0, 'min_confidence': 0.15, 'max_median_err_ms':
  75.0, 'max_drift_frames': 3.0, 'min_speed': 0.98}}
def check_cut_beat_alignment(cut_times_s: Sequence[float], beats_s: Sequence[float], *, fps: float=24.0, max_median_err_ms: float=45.0, max_drift_frames: float=2.0) -> dict[str,
  Any]:
    inner_cuts = [float(t) for t in cut_times_s if float(t) > 0.0001]
    if not inner_cuts or not beats_s:
        return {'cuts_checked': len(inner_cuts), 'median_err_ms': 0.0, 'max_err_ms': 0.0, 'cumulative_drift_frames': 0.0, 'fails': []}
    _ = ((beat_arr := np.asarray(sorted((float(b) for b in beats_s)), dtype=np.float64)), (signed_errs_s := []), (abs_errs_ms := []))
    for ct in inner_cuts:
        _ = ((idx := int(np.argmin(np.abs(beat_arr - ct)))), (diff := (ct - float(beat_arr[idx]))), signed_errs_s.append(diff), abs_errs_ms.append(abs(diff) * 1000.0))
    _ = ((med_ms := float(np.median(abs_errs_ms))), (max_ms := float(np.max(abs_errs_ms))))
    if len(signed_errs_s) >= 2:
        _ = ((mid := (len(signed_errs_s) // 2)), (drift_s := abs(float(np.median(signed_errs_s[mid:])) - float(np.median(signed_errs_s[:mid])))))
    else:
        drift_s = abs(signed_errs_s[0])
    return ((drift_frames := (drift_s * float(fps))), (fails := []), fails.append(f'CUT_OFF_BEAT_MEDIAN: median cut-to-beat error {med_ms:.1f}' +
      f' ms exceeds {max_median_err_ms:.1f} ms') if med_ms > max_median_err_ms else None, fails.append(f'CUT_BEAT_DRIFT: cumulative cut drift {drift_frames:.2f}' +
      f' frames exceeds {max_drift_frames:.2f} frames') if drift_frames > max_drift_frames else None, {'cuts_checked': len(inner_cuts), 'median_err_ms': round(med_ms, 2),
      'max_err_ms': round(max_ms, 2), 'cumulative_drift_frames': round(drift_frames, 3), 'fails': fails})[-1]
def check_timeline_speeds(timeline_data: dict[str, Any], *, min_speed: float=0.98) -> dict[str, Any]:
    _ = ((cuts := (timeline_data.get('cuts') or timeline_data.get('shots') or [])), (violations := []), (checked := 0))
    for idx, c in enumerate(cuts):
        if not isinstance(c, dict):
            continue
        checked += 1
        _ = ((allow := bool(c.get('allow_slowmo', False))), (speed := c.get('speed')))
        if speed is None and c.get('source_frames') and (c.get('first') is not None) and (c.get('last') is not None):
            out_f = int(c['last']) - int(c['first']) + 1
            if out_f > 0:
                speed = float(c['source_frames']) / float(out_f)
        _ = ((eff_speed := (1.0 if speed is None else float(speed))), violations.append({'id': str(c.get('id', f'cut_{idx}')), 'speed': round(eff_speed, 4) if math.isfinite(
          eff_speed) else 0.0, 'min_speed': min_speed}) if not allow and (not math.isfinite(eff_speed) or eff_speed < min_speed) else None)
    return ((fails := [f"UNINTENDED_SLOWMO: cut {v['id']!r} speed {v['speed']:.3f}x < " + f'{min_speed:.2f}x (set allow_slowmo=true if intentional)' for v in violations]), {
      'cuts_checked': checked, 'violations': violations, 'fails': fails})[-1]
def _shorts_rhythm_gate_run_gate(video_path: Path | str, *, timeline_path: Path | str | None=None, profile: str='shorts_social', beats_override: Beats | None=None,
  cut_times_override: Sequence[float] | None=None) -> dict[str, Any]:
    if profile not in RHYTHM_PROFILES:
        raise ValueError(f"unknown rhythm profile {profile!r}; choose {', '.join(RHYTHM_PROFILES)}")
    vid = Path(video_path)
    if not vid.is_file() or not is_media(vid):
        raise ValueError(f'video file missing or not valid media: {vid}')
    _ = ((cfg := RHYTHM_PROFILES[profile]), (info := probe(vid)))
    num, den = map(int, info['fps'].split('/'))
    _ = ((fps := (num / den)), (fails := []), (warnings := []), (beats_obj := beats_override))
    if beats_obj is None:
        if int(info.get('channels', 0)) <= 0:
            return {'video': vid.name, 'profile': profile, 'verdict': 'FAIL', 'fails': ['NO_AUDIO_TRACK: cannot verify groove or beat-sync without audio stream'], 'warnings': []}
        try:
            beats_obj = find_beats(vid)
        except ValueError as e:
            return {'video': vid.name, 'profile': profile, 'verdict': 'FAIL', 'fails': [f'FLAT_OR_BEATLESS_AUDIO: {e}'], 'warnings': []}
    _ = ((entry_delay_s := (float(beats_obj.beats[0]) if beats_obj.beats else float('inf'))), fails.append(
      f"LATE_BEAT_ENTRY: first beat at {entry_delay_s:.2f}s exceeds {cfg['max_entry_delay_s']:.2f}s") if entry_delay_s > cfg['max_entry_delay_s'] else None, fails.append(
      f'LOW_BEAT_CONFIDENCE: pulse confidence {beats_obj.confidence:.3f}' + f" below {cfg['min_confidence']:.2f}") if beats_obj.confidence < cfg['min_confidence'] else None,
      fails.append(f'BPM_OUT_OF_BAND: effective BPM {beats_obj.bpm:.1f} outside [' + f"{cfg['min_bpm']:.0f}, {cfg['max_bpm']:.0f}]") if beats_obj.bpm < cfg['min_bpm'] or
      beats_obj.bpm > cfg['max_bpm'] else None, (speed_report := {'cuts_checked': 0, 'violations': [], 'fails': []}), (cut_times := []))
    if cut_times_override is not None:
        cut_times = [float(t) for t in cut_times_override]
    elif timeline_path is not None:
        _ = ((tl_data := json.loads(Path(timeline_path).read_text(encoding='utf-8'))), (speed_report := check_timeline_speeds(tl_data, min_speed=cfg['min_speed'])), fails.extend(
          speed_report['fails']), (tl_fps := float(tl_data.get('fps') or fps)), (cuts := (tl_data.get('cuts') or [])), (cut_times := [float(c['first']) / tl_fps for c in cuts if
          isinstance(c, dict) and c.get('first', 0) > 0]))
    else:
        _ = ((detected := detect_cuts(vid, info)), (cut_times := [float(f) / fps for f in detected if f > 0]))
    return ((align := check_cut_beat_alignment(cut_times, beats_obj.beats, fps=fps, max_median_err_ms=cfg['max_median_err_ms'], max_drift_frames=cfg['max_drift_frames'])),
      fails.extend(align['fails']), {'video': vid.name, 'profile': profile, 'bpm': beats_obj.bpm, 'beat_confidence': beats_obj.confidence, 'entry_delay_s': round(entry_delay_s, 4)
      , 'beats_count': len(beats_obj.beats), 'alignment': align, 'speed_check': speed_report, 'fails': fails, 'warnings': warnings, 'verdict': 'FAIL' if fails else 'PASS'})[-1]
def _shorts_rhythm_gate_main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge shorts-rhythm', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('video',
      type=Path), ap.add_argument('--timeline', type=Path, default=None), ap.add_argument('--profile', default='shorts_social', choices=tuple(RHYTHM_PROFILES)), ap.add_argument(
      '--json', action='store_true'), (a := ap.parse_args(argv)))
    try:
        r = _shorts_rhythm_gate_run_gate(a.video, timeline_path=a.timeline, profile=a.profile)
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 1 if r['fails'] else 0)[-1]
_D65_WHITE, _SRGB_TO_XYZ, _BRADFORD = (np.array([0.95047, 1.0, 1.08883], dtype=np.float64), np.array([[0.4124564, 0.3575761, 0.1804375], [0.2126729, 0.7151522, 0.072175], [
  0.0193339, 0.119192, 0.9503041]], dtype=np.float64), np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]], dtype=np.float64))
_BRADFORD_INV = np.linalg.inv(_BRADFORD)
def srgb_to_xyz_d65(rgb: np.ndarray, *, normalized: bool | None=None) -> np.ndarray:
    _ = ((raw := np.asarray(rgb)), (arr := raw.astype(np.float32)))
    return ((arr := (arr / 255.0 if normalized is False else arr / 255.0 if normalized is None and (arr.max(initial=0.0) > 1.0001 or raw.dtype == np.uint8) else arr)), (
      arr := np.clip(arr, 0.0, 1.0).astype(np.float64)), (linear := np.where(arr <= 0.04045, arr / 12.92, ((arr + 0.055) / 1.055) ** 2.4)), linear @ _SRGB_TO_XYZ.T)[-1]
def bradford_adapt_xyz(xyz: np.ndarray, src_white_xyz: np.ndarray, dst_white_xyz: np.ndarray=_D65_WHITE) -> np.ndarray:
    _ = ((src_w := np.asarray(src_white_xyz, dtype=np.float64)), (dst_w := np.asarray(dst_white_xyz, dtype=np.float64)))
    return ((src_w := (src_w / src_w[1] if src_w[1] > 1e-09 else src_w)), (cone_src := (_BRADFORD @ src_w)), (cone_dst := (_BRADFORD @ dst_w)), (scale := np.diag(
      cone_dst / np.maximum(cone_src, 1e-09))), (mat := (_BRADFORD_INV @ scale @ _BRADFORD)), np.asarray(xyz, dtype=np.float64) @ mat.T)[-1]
def xyz_to_lab_d65(xyz: np.ndarray) -> np.ndarray:
    return ((scaled := (np.asarray(xyz, dtype=np.float64) / _D65_WHITE)), (eps := (216.0 / 24389.0)), (kappa := (24389.0 / 27.0)), (f := np.where(scaled > eps, np.cbrt(np.maximum(
      scaled, 0.0)), (kappa * scaled + 16.0) / 116.0)), (L := (116.0 * f[..., 1] - 16.0)), (a := (500.0 * (f[..., 0] - f[..., 1]))), (b := (200.0 * (f[..., 1] - f[..., 2]))),
      np.stack([L, a, b], axis=-1))[-1]
def rgb_to_lab_d65(rgb: np.ndarray, *, white_ref_rgb: np.ndarray | None=None, normalized: bool | None=None) -> np.ndarray:
    xyz = srgb_to_xyz_d65(rgb, normalized=normalized)
    if white_ref_rgb is not None:
        _ = ((src_white := srgb_to_xyz_d65(np.asarray(white_ref_rgb, dtype=np.float32), normalized=normalized)), (xyz := bradford_adapt_xyz(xyz, src_white)))
    return xyz_to_lab_d65(xyz)
def ciede2000(lab1: Sequence[float] | np.ndarray, lab2: Sequence[float] | np.ndarray) -> float:
    (L1, a1, b1), (L2, a2, b2) = (map(float, lab1), map(float, lab2))
    _ = ((C1 := math.hypot(a1, b1)), (C2 := math.hypot(a2, b2)), (C_bar := (0.5 * (C1 + C2))), (C_bar7 := (C_bar ** 7)), (G := (0.5 * (1.0 - math.sqrt(C_bar7 / (C_bar7 +
      25.0 ** 7))) if C_bar > 0 else 0.0)))
    a1p, a2p = ((1.0 + G) * a1, (1.0 + G) * a2)
    C1p, C2p = (math.hypot(a1p, b1), math.hypot(a2p, b2))
    def _hp(ap: float, bp: float) -> float:
        if abs(ap) < 1e-12 and abs(bp) < 1e-12:
            return 0.0
        return ((ang := math.degrees(math.atan2(bp, ap))), ang + 360.0 if ang < 0.0 else ang)[-1]
    (h1p, h2p), dLp, dCp = ((_hp(a1p, b1), _hp(a2p, b2)), L2 - L1, C2p - C1p)
    if C1p * C2p == 0.0:
        dhp = 0.0
    else:
        _ = ((dh := (h2p - h1p)), (dhp := (dh if abs(dh) <= 180.0 else dh - 360.0 if dh > 180.0 else dh + 360.0)))
    _ = ((dHp := (2.0 * math.sqrt(C1p * C2p) * math.sin(math.radians(0.5 * dhp)))), (L_bar_p := (0.5 * (L1 + L2))), (C_bar_p := (0.5 * (C1p + C2p))))
    return ((h_bar_p := (h1p + h2p if C1p * C2p == 0.0 else 0.5 * (h1p + h2p) if abs(h1p - h2p) <= 180.0 else 0.5 * (h1p + h2p + 360.0) if h1p + h2p < 360.0 else 0.5 * (h1p +
      h2p - 360.0))), (T := (1.0 - 0.17 * math.cos(math.radians(h_bar_p - 30.0)) + 0.24 * math.cos(math.radians(2.0 * h_bar_p)) + 0.32 * math.cos(math.radians(3.0 * h_bar_p + 6.0)
      ) - 0.2 * math.cos(math.radians(4.0 * h_bar_p - 63.0)))), (d_theta := (30.0 * math.exp(-((h_bar_p - 275.0) / 25.0) ** 2))), (C_bar_p7 := (C_bar_p ** 7)), (R_C := (2.0 *
      math.sqrt(C_bar_p7 / (C_bar_p7 + 25.0 ** 7)))), (L50_sq := ((L_bar_p - 50.0) ** 2)), (S_L := (1.0 + 0.015 * L50_sq / math.sqrt(20.0 + L50_sq))), (S_C := (1.0 + 0.045 *
      C_bar_p)), (S_H := (1.0 + 0.015 * C_bar_p * T)), (R_T := (-math.sin(math.radians(2.0 * d_theta)) * R_C)), (term_L := (dLp / S_L)), (term_C := (dCp / S_C)), (term_H := (
      dHp / S_H)), math.sqrt(term_L * term_L + term_C * term_C + term_H * term_H + R_T * term_C * term_H))[-1]
def _mean_roi_rgb(frame_bgr: np.ndarray, roi: tuple[float, float, float, float]) -> np.ndarray:
    (h, w), (x0, y0, x1, y1) = (frame_bgr.shape[:2], roi)
    return ((ix0 := max(0, min(w - 1, int(round(x0 * w))))), (iy0 := max(0, min(h - 1, int(round(y0 * h))))), (ix1 := max(ix0 + 1, min(w, int(round(x1 * w))))), (iy1 := max(iy0 +
      1, min(h, int(round(y1 * h))))), (patch_bgr := frame_bgr[iy0:iy1, ix0:ix1].astype(np.float32)), (mean_bgr := patch_bgr.mean(axis=(0, 1))), np.array([mean_bgr[2], mean_bgr[1]
      , mean_bgr[0]], dtype=np.float32))[-1]
def cielab_color_truth_check(frame_bgr: np.ndarray, ref_rgb: tuple[float, float, float], *, roi: tuple[float, float, float, float]=(0.25, 0.25, 0.75, 0.75), white_ref_roi: tuple[
  float, float, float, float] | None=None, cgi_passthrough: bool=False, max_de00: float | None=None) -> dict[str, Any]:
    _ = ((limit := ((1.0 if cgi_passthrough else 3.5) if max_de00 is None else float(max_de00))), (measured_rgb := _mean_roi_rgb(frame_bgr, roi)), (white_rgb := (_mean_roi_rgb(
      frame_bgr, white_ref_roi) if white_ref_roi is not None else None)), (lab_meas := rgb_to_lab_d65(measured_rgb, white_ref_rgb=white_rgb, normalized=False)), (
      lab_ref := rgb_to_lab_d65(np.asarray(ref_rgb, dtype=np.float32), normalized=False)), (de00 := ciede2000(lab_meas, lab_ref)), (fails := []))
    if de00 > limit:
        _ = ((code := ('CGI_LUT_CONTAMINATION' if cgi_passthrough else 'COLOR_TRUTH_SHIFT')), fails.append(f'{code}: CIEDE2000 ΔE00={de00:.3f} exceeds limit {limit:.2f}'))
    return {'measured_rgb': [round(float(v), 2) for v in measured_rgb], 'reference_rgb': [round(float(v), 2) for v in ref_rgb], 'white_adapted': white_ref_roi is not None,
      'lab_measured': [round(float(v), 3) for v in lab_meas], 'lab_reference': [round(float(v), 3) for v in lab_ref], 'delta_e00': round(float(de00), 4), 'max_de00': limit,
      'cgi_passthrough': cgi_passthrough, 'fails': fails, 'verdict': 'FAIL' if fails else 'PASS'}
def _is_auto_hard_cut(prev_bgr: np.ndarray, cur_bgr: np.ndarray) -> bool:
    _ = ((hsv0 := cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2HSV)), (hsv1 := cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2HSV)), (h0 := cv2.calcHist([hsv0], [0, 1], None, [16, 8], [0, 180, 0,
      256]).astype(np.float32)), (h1 := cv2.calcHist([hsv1], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)), cv2.normalize(h0, h0, alpha=1.0, norm_type=cv2.NORM_L1),
      cv2.normalize(h1, h1, alpha=1.0, norm_type=cv2.NORM_L1), (bhatt := float(cv2.compareHist(h0, h1, cv2.HISTCMP_BHATTACHARYYA))))
    if bhatt > 0.35:
        return True
    _ = ((g0 := cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)), (g1 := cv2.cvtColor(cur_bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)))
    s0, s1 = (float(g0.std()), float(g1.std()))
    if s0 > 2.0 and s1 > 2.0:
        ncc = float(np.mean((g0 - g0.mean()) / s0 * ((g1 - g1.mean()) / s1)))
        if ncc < 0.85:
            return True
    return False
def exposure_jump_check(frames_bgr: Sequence[np.ndarray], *, cut_frames: Sequence[int] | None=None, mad_floor: float=3.5, spike_ratio: float=3.2, luma_rel_thresh:
  float=0.15) -> dict[str, Any]:
    n = len(frames_bgr)
    if n < 4:
        return {'frames_analyzed': n, 'jumps': [], 'max_within_shot_mad': 0.0, 'fails': [], 'verdict': 'PASS'}
    _ = ((masked := set()), (auto_cuts := []))
    if cut_frames is not None:
        for cf in cut_frames:
            for d in range(-2, 3):
                _ = masked.add(int(cf) + d) if 0 <= int(cf) + d < n else None
    else:
        for t in range(1, n):
            if _is_auto_hard_cut(frames_bgr[t - 1], frames_bgr[t]):
                auto_cuts.append(t)
                for d in range(-2, 3):
                    _ = masked.add(t + d) if 0 <= t + d < n else None
    _ = ((mads := np.zeros(n, dtype=np.float64)), (y_med := np.zeros(n, dtype=np.float64)), (prev_gray := None))
    for t, f in enumerate(frames_bgr):
        _ = ((gray := cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float64)), y_med.__setitem__(t, float(np.median(gray))))
        if prev_gray is not None:
            mads[t] = float(np.abs(gray - prev_gray).mean())
        prev_gray = gray
    _ = ((jumps := []), (max_mad := 0.0))
    for t in range(1, n - 1):
        if t in masked:
            continue
        mad_t = float(mads[t])
        if mad_t > max_mad:
            max_mad = mad_t
        _ = ((neighbors := [float(mads[t + k]) for k in range(-5, 6) if k != 0 and 1 <= t + k < n and (t + k not in masked)]), (m_t := (float(np.median(neighbors)) if
          neighbors else 0.0)), (spike_thresh := max(mad_floor, spike_ratio * m_t)), (denom := max(float(y_med[t - 1]), 16.0)), (step_rel := (abs(float(y_med[t]) - float(y_med[t -
          1])) / denom)), (pulse_rel := (abs(float(y_med[t]) - 0.5 * (float(y_med[t - 1]) + float(y_med[t + 1]))) / denom)), jumps.append({'frame': t, 'mad': round(mad_t, 3),
          'local_median_mad': round(m_t, 3), 'spike_threshold': round(spike_thresh, 3), 'luma_step_rel': round(step_rel, 4), 'luma_pulse_rel': round(pulse_rel, 4), 'y_prev':
          round(float(y_med[t - 1]), 2), 'y_curr': round(float(y_med[t]), 2), 'y_next': round(float(y_med[t + 1]), 2)}) if mad_t > spike_thresh and (step_rel >= luma_rel_thresh or
          pulse_rel >= luma_rel_thresh) else None)
    return ((fails := [f"EXPOSURE_FLASH_JUMP: frame {j['frame']} MAD={j['mad']:.2f} (> " + f"{j['spike_threshold']:.2f}) with luma jump step=" +
      f"{j['luma_step_rel']:.1%} / pulse={j['luma_pulse_rel']:.1%}" for j in jumps]), {'frames_analyzed': n, 'auto_cuts_masked': auto_cuts, 'max_within_shot_mad': round(max_mad,
      3), 'jumps': jumps, 'fails': fails, 'verdict': 'FAIL' if fails else 'PASS'})[-1]
def _color_truth_gate_run_gate(video_path: Path | str, *, timeline_path: Path | str | None=None, ref_rgb: tuple[float, float, float] | None=None, roi: tuple[float, float, float,
  float]=(0.25, 0.25, 0.75, 0.75), white_ref_roi: tuple[float, float, float, float] | None=None, cgi_passthrough: bool=False, max_de00: float | None=None, sample_frame: int |
  None=None) -> dict[str, Any]:
    vid = Path(video_path)
    if not vid.is_file() or not is_media(vid):
        raise ValueError(f'video file missing or not valid media: {vid}')
    _ = ((info := probe(vid)), (scale := min(1.0, 320.0 / max(1, max(info['width'], info['height'])))), (sw := max(32, round(info['width'] * scale / 2) * 2)), (sh := max(32,
      round(info['height'] * scale / 2) * 2)), (frames := list(decode(vid, sw, sh, gray=False))), (cut_frames := None))
    if timeline_path is not None:
        _ = ((tl := json.loads(Path(timeline_path).read_text(encoding='utf-8'))), (cut_frames := [int(c['first']) for c in tl.get('cuts') or [] if isinstance(c, dict) and int(
          c.get('first', 0)) > 0]))
    _ = ((exp := exposure_jump_check(frames, cut_frames=cut_frames)), (fails := list(exp['fails'])), (color_res := None))
    if ref_rgb is not None and frames:
        _ = ((idx := (len(frames) // 2 if sample_frame is None else max(0, min(len(frames) - 1, int(sample_frame))))), (color_res := cielab_color_truth_check(frames[idx], ref_rgb,
          roi=roi, white_ref_roi=white_ref_roi, cgi_passthrough=cgi_passthrough, max_de00=max_de00)), fails.extend(color_res['fails']))
    return {'video': vid.name, 'exposure_check': exp, 'color_truth': color_res, 'fails': fails, 'verdict': 'FAIL' if fails else 'PASS'}
def _parse_csv_floats(text: str, n: int) -> tuple[float, ...]:
    parts = [float(x.strip()) for x in text.split(',')]
    if len(parts) != n:
        raise ValueError(f'expected {n} comma-separated numbers, got {text!r}')
    return tuple(parts)
def _color_truth_gate_main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge color-truth', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('video',
      type=Path), ap.add_argument('--timeline', type=Path, default=None), ap.add_argument('--ref-rgb', default=None, help='target sRGB R,G,B (0..255)'), ap.add_argument('--roi',
      default='0.25,0.25,0.75,0.75', help='normalized x0,y0,x1,y1'), ap.add_argument('--white-ref-roi', default=None,
      help='optional normalized x0,y0,x1,y1 for Bradford adaptation'), ap.add_argument('--cgi-passthrough', action='store_true'), ap.add_argument('--max-de00', type=float,
      default=None), ap.add_argument('--json', action='store_true'), (a := ap.parse_args(argv)))
    try:
        _ = ((ref := (_parse_csv_floats(a.ref_rgb, 3) if a.ref_rgb else None)), (roi := _parse_csv_floats(a.roi, 4)), (wroi := (_parse_csv_floats(a.white_ref_roi, 4) if
          a.white_ref_roi else None)), (r := _color_truth_gate_run_gate(a.video, timeline_path=a.timeline, ref_rgb=ref, roi=roi, white_ref_roi=wroi,
          cgi_passthrough=a.cgi_passthrough, max_de00=a.max_de00)))
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 1 if r['fails'] else 0)[-1]
PresetName = Literal['viral_short', 'documentary']
class RhythmPolicy(Strict):
    max_consecutive_same: int = Field(default=2, ge=1)
    max_dominant_share: float = Field(default=0.45, gt=0, le=1.0)
    min_variety_entropy: float = Field(default=0.55, ge=0, le=1.0)
    min_rhythm_cv: float = Field(default=0.15, ge=0)
    max_median_shot_s: float = Field(default=3.0, gt=0)
    max_total_s: float = Field(default=45.0, gt=0)
    min_opening_motion_mad: float = Field(default=1.0, ge=0)
    single_subject_ok: bool = False
PRESETS: dict[PresetName, RhythmPolicy] = {'viral_short': RhythmPolicy(max_consecutive_same=2, max_dominant_share=0.45, min_variety_entropy=0.55, min_rhythm_cv=0.15,
  max_median_shot_s=2.6, max_total_s=35.0), 'documentary': RhythmPolicy(max_consecutive_same=3, max_dominant_share=0.6, min_variety_entropy=0.4, min_rhythm_cv=0.1,
  max_median_shot_s=4.5, max_total_s=90.0)}
_STOP = {'the', 'and', 'with', 'from', 'into', 'shot', 'close', 'wide', 'frame', 'light', 'camera'}
def _subject_key(text: str) -> str:
    return ((tokens := [t for t in re.findall('[a-z]{3,}|[\\u4e00-\\u9fff]{2,}', text.lower()) if t not in _STOP]), '_'.join(tokens[:3]) if tokens else 'unknown')[-1]
def analyze_sequence(labels: Sequence[str], durations_s: Sequence[float], policy: RhythmPolicy) -> dict[str, Any]:
    if len(labels) != len(durations_s) or not labels:
        raise ValueError('labels and durations_s must be non-empty and equal length')
    _ = ((total_s := float(sum(durations_s))), (n := len(labels)))
    max_run, cur_run, max_run_label = (1, 1, labels[0])
    for prev, cur in zip(labels, labels[1:]):
        if cur == prev:
            cur_run += 1
            if cur_run > max_run:
                max_run, max_run_label = (cur_run, cur)
        else:
            cur_run = 1
    time_by = {}
    for lab, dur in zip(labels, durations_s):
        time_by[lab] = time_by.get(lab, 0.0) + float(dur)
    dom_label, dom_s = max(time_by.items(), key=lambda kv: kv[1])
    _ = ((dom_share := (dom_s / max(total_s, 1e-06))), (k := len(time_by)))
    if k <= 1:
        entropy = 0.0
    else:
        _ = ((probs := [s / max(total_s, 1e-06) for s in time_by.values() if s > 0]), (entropy := (-sum(p * math.log(p) for p in probs) / math.log(k))))
    _ = ((arr := np.asarray(durations_s, dtype=np.float64)), (cv := (float(arr.std() / arr.mean()) if arr.mean() > 0 else 0.0)), (med_s := float(np.median(arr))), (fails := []), (
      warnings := []))
    if not policy.single_subject_ok and n >= 4:
        _ = (fails.append(f'CONSECUTIVE_SUBJECT_REPEAT: {max_run} consecutive cuts of ' + f'{max_run_label!r} (max {policy.max_consecutive_same})') if max_run >
          policy.max_consecutive_same else None, fails.append(f'SUBJECT_DOMINANCE_MONOTONY: {dom_label!r} takes {dom_share:.0%}' +
          f' of runtime (max {policy.max_dominant_share:.0%})') if dom_share > policy.max_dominant_share else None, warnings.append(
          f'LOW_VISUAL_VARIETY: normalized entropy {entropy:.2f} below {policy.min_variety_entropy:.2f}') if entropy < policy.min_variety_entropy else None)
    return (warnings.append(f'METRONOME_PACING: shot length CV {cv:.3f} below {policy.min_rhythm_cv:.2f}') if n >= 3 and cv < policy.min_rhythm_cv else None, warnings.append(
      f'SLOW_SHOT_PACE: median shot {med_s:.2f}s exceeds preset target ' + f'{policy.max_median_shot_s:.2f}s') if med_s > policy.max_median_shot_s else None, warnings.append(
      f'OVER_PRESET_LENGTH: total {total_s:.1f}s exceeds preset target {policy.max_total_s:.1f}s') if total_s > policy.max_total_s else None, {'shots': n, 'total_s': round(
      total_s, 2), 'unique_clusters': k, 'max_consecutive_same': max_run, 'max_consecutive_label': max_run_label, 'dominant_label': dom_label, 'dominant_share': round(dom_share,
      3), 'variety_entropy': round(entropy, 3), 'rhythm_cv': round(cv, 3), 'median_shot_s': round(med_s, 2), 'cluster_counts': dict(Counter(labels)), 'fails': fails, 'warnings':
      warnings, 'verdict': 'FAIL' if fails else 'PASS', 'forecast': FORECAST})[-1]
def _frame_hist(frame_bgr: np.ndarray) -> np.ndarray:
    _ = ((hsv := cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)), (h := cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).astype(np.float32)), cv2.normalize(h, h), (
      h_vec := h.ravel()), (mean_sat := float(hsv[..., 1].mean())), (gray := cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)), (dom_bg := (float(cv2.calcHist([gray], [0], None, [16],
      [0, 256]).max()) / max(1, gray.size))))
    if mean_sat < 18.0 or dom_bg > 0.7:
        _ = ((luma_grid := (cv2.resize(gray.astype(np.float32), (4, 4), interpolation=cv2.INTER_AREA).ravel() / 255.0 * 0.25)), (gx := cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)),
          (gy := cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)), (edge_grid := cv2.resize(cv2.magnitude(gx, gy), (4, 4), interpolation=cv2.INTER_AREA).ravel().astype(np.float32)), (
          e_norm := float(np.linalg.norm(edge_grid))))
        return ((edge_grid := (edge_grid / e_norm * 2.0 if e_norm > 1e-06 else edge_grid)), np.concatenate([(h_vec * 0.35).astype(np.float32), luma_grid.astype(np.float32),
          edge_grid]).astype(np.float32))[-1]
    return h_vec
def _cluster_hists(hists: list[np.ndarray], corr_threshold: float=0.88) -> list[str]:
    _ = ((reps := []), (labels := []))
    for h in hists:
        matched = None
        for idx, rep in enumerate(reps):
            if h.shape != rep.shape:
                continue
            if float(cv2.compareHist(h, rep, cv2.HISTCMP_CORREL)) >= corr_threshold:
                matched = f'cluster_{idx}'
                break
        if matched is None:
            _ = ((matched := f'cluster_{len(reps)}'), reps.append(h))
        labels.append(matched)
    return labels
def _cluster_shot_frames(shot_frames: list[np.ndarray], corr_threshold: float=0.88) -> list[str]:
    return _cluster_hists([_frame_hist(f) for f in shot_frames], corr_threshold)
def check_brief(brief_path: Path, preset: PresetName='viral_short', policy: RhythmPolicy | None=None) -> dict[str, Any]:
    from reelforge.pipeline.autopilot import Brief
    _ = ((raw := json.loads(Path(brief_path).read_text(encoding='utf-8'))), (brief := Brief.model_validate(raw)), (pol := (policy or PRESETS[preset])))
    shots, labels, durs = ([brief.hooks[0], *brief.shots], [], [])
    for s in shots:
        _ = ((tag := (s.params.get('subject_tag') or s.params.get('effect') or _subject_key(s.picture))), labels.append(str(tag)), durs.append(float(s.seconds)))
    return {'source': Path(brief_path).name, 'preset': preset, **analyze_sequence(labels, durs, pol)}
def _detect_letterbox_crop(block_bgr: np.ndarray) -> tuple[int, int] | None:
    if len(block_bgr) == 0:
        return None
    _ = ((h := block_bgr.shape[1]), (step := max(1, len(block_bgr) // 16)), (row_max := block_bgr[::step].max(axis=(0, 2, 3))), (max_bar := int(h * 0.44)), (bar := 0))
    while bar < max_bar and int(row_max[bar]) <= 6 and (int(row_max[h - 1 - bar]) <= 6):
        bar += 1
    if bar < max(8, int(h * 0.08)):
        return None
    if int(row_max[bar:h - bar].max()) < 32:
        return None
    return ((pad := (2 if h - 2 * bar > 12 else 0)), (bar + pad, h - bar - pad))[-1]
def check_video(video_path: Path, *, timeline_path: Path | None=None, preset: PresetName='viral_short', policy: RhythmPolicy | None=None, _bus: dict | None=None) -> dict[str,
  Any]:
    _ = ((pol := (policy or PRESETS[preset])), (info := (_bus['info'] if _bus and 'info' in _bus else probe(video_path))))
    num, den = map(int, info['fps'].split('/'))
    _ = ((fps := (num / den)), (size := (SMALL if info['width'] <= info['height'] else SMALL[::-1])), (hook_n := max(2, round(1.5 * fps))), (hook_diffs := []), (prev_hook := None))
    if _bus is not None and 'rhythm_spans' in _bus and ('rhythm_hists' in _bus):
        _ = ((spans := _bus['rhythm_spans']), (shot_hists := _bus['rhythm_hists']), (hook_diffs := list(_bus.get('rhythm_hook_diffs', ()))), (total_frames := int(_bus[
          'total_frames'])))
    elif timeline_path:
        from reelforge.post.master_assembler import Timeline
        _ = ((tl := Timeline.model_validate_json(Path(timeline_path).read_bytes())), (crop_y := active_crop_bounds(size[0], size[1], tl)), (spans := [(c.first, c.last) for c in
          tl.cuts]), (mid_set := {(a + b) // 2 for a, b in spans}), (mid_hists := {}), (total_frames := 0))
        for idx, bgr_f in enumerate(decode(video_path, *size, gray=False)):
            total_frames += 1
            active_f = bgr_f[crop_y[0]:crop_y[1]] if crop_y is not None else bgr_f
            if idx < hook_n:
                _ = ((g := cv2.cvtColor(active_f, cv2.COLOR_BGR2GRAY)), hook_diffs.append(float(np.abs(g.astype(np.int16) - prev_hook).mean())) if prev_hook is not None else None,
                (prev_hook := g))
            if idx in mid_set:
                mid_hists[idx] = _frame_hist(active_f)
        shot_hists = [mid_hists[(a + b) // 2] for a, b in spans]
    else:
        _ = ((all_hists := []), (detected_cuts := set()), (total_frames := 0), (gray_tail := []), (crop_y := None), (crop_checked := False))
        for start_idx, block_bgr, _tail_len, is_last in iter_chunks(decode(video_path, *size, gray=False), chunk_size=256, overlap=0):
            if not crop_checked:
                _ = ((crop_y := _detect_letterbox_crop(block_bgr)), (crop_checked := True))
            _ = ((active_block := (block_bgr[:, crop_y[0]:crop_y[1]] if crop_y is not None else block_bgr)), (fresh_gray := np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in
              active_block])), (g_tail_len := len(gray_tail)), (g_block := (np.concatenate([np.stack(gray_tail), fresh_gray], axis=0) if gray_tail else fresh_gray)), (g_start := (
              start_idx - g_tail_len)))
            for c in detect_cuts(g_block):
                _ = detected_cuts.add(g_start + c) if c >= min(4, g_tail_len) and (c < len(g_block) - 4 or is_last) else None
            gray_tail = list(g_block[-OVERLAP:])
            for j, f_bgr in enumerate(active_block):
                idx = start_idx + j
                if idx < hook_n:
                    _ = ((g := fresh_gray[j]), hook_diffs.append(float(np.abs(g.astype(np.int16) - prev_hook).mean())) if prev_hook is not None else None, (prev_hook := g))
                all_hists.append(_frame_hist(f_bgr))
            total_frames += len(active_block)
        cuts = sorted(detected_cuts)
        edges = [0, *cuts, total_frames]
        _ = ((spans := [(a, b - 1) for a, b in zip(edges, edges[1:]) if b > a]), (shot_hists := [all_hists[(a + b) // 2] for a, b in spans]))
    return ((labels := _cluster_hists(shot_hists)), (durs := [(b - a + 1) / fps for a, b in spans]), (res := analyze_sequence(labels, durs, pol)), (opening_mad := (round(float(
      np.mean(hook_diffs)), 3) if hook_diffs else 0.0)), res.__setitem__('opening_1_5s_motion_mad', opening_mad), res.__setitem__('rhythm_detail', rhythm([a for a, _ in spans[1:]]
      , total_frames, fps)), res['warnings'].append(f'LOW_OPENING_ENERGY: first 1.5s mean motion {opening_mad:.2f}' + f' below {pol.min_opening_motion_mad:.2f}') if opening_mad <
      pol.min_opening_motion_mad else None, {'source': Path(video_path).name, 'preset': preset, **res})[-1]
def _visual_rhythm_gate_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge rhythm', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('video', type=Path,
      nargs='?', help='video file to analyze'), ap.add_argument('--brief', type=Path, help='pre-render brief.json to analyze'), ap.add_argument('--timeline', type=Path,
      help='optional timeline.json for exact cut boundaries'), ap.add_argument('--preset', choices=('viral_short', 'documentary'), default='viral_short'), ap.add_argument(
      '--single-subject-ok', action='store_true', help='opt out of monotony fails for intentional single-subject films'), (a := ap.parse_args(argv)))
    try:
        pol = PRESETS[a.preset].model_copy(update={'single_subject_ok': a.single_subject_ok})
        if a.brief:
            out = check_brief(a.brief, preset=a.preset, policy=pol)
        elif a.video:
            out = check_video(a.video, timeline_path=a.timeline, preset=a.preset, policy=pol)
        else:
            ap.error('provide VIDEO or --brief BRIEF.json')
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(out, ensure_ascii=False, indent=1)), 1 if out['verdict'] == 'FAIL' else 0)[-1]
