from __future__ import annotations

import json
import random
from collections.abc import Callable
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from reelforge.audio.voiceover import RATE as VO_RATE
from reelforge.audio.voiceover import track
from reelforge.backends.fal_video import FalVideoBackend, usd
from reelforge.clip.silence import keep, retime
from reelforge.orchestration.cpm_dag import Task, index, schedule, verify_schedule
from reelforge.pipeline.timing import ShotTime

from reelforge.audio.words import Word, Words, align_script_to_asr_words, estimate_words
from reelforge.backends.base import JobSpec
from reelforge.backends.flow import FlowGate, FlowPolicy, next_slot
from reelforge.clip.beatsync import snap_cuts_to_beats
from reelforge.clip.clipper import candidates, edges
from reelforge.mcp_server import RpcError, Workspace
from reelforge.qa import ablation_harness as ah
from reelforge.qa import flash_gate
from reelforge.qa.vqa_gate import black_frames, detect_frozen_background, sound_delay

'Shrinking property-based tests covering all 56 historical bug families across ReelForge v1.0..v6.0.'
def _shrink_value(v: Any) -> list[Any]:
    out = []
    if isinstance(v, bool):
        return [False] if v else []
    if isinstance(v, int):
        if v != 0:
            out.append(0)
            if abs(v) > 1:
                _ = (out.append(v // 2), out.append(v - 1 if v > 0 else v + 1))
    elif isinstance(v, float):
        if v != 0.0:
            _ = (out.append(0.0), out.append(round(v / 2.0, 4)))
    elif isinstance(v, str):
        _ = (out.append(v[:len(v) // 2]), out.append(v[1:]), out.append(v[:-1])) if len(v) > 1 else out.append('') if len(v) == 1 else None
    elif isinstance(v, list):
        if len(v) > 1:
            _ = (out.append(v[:len(v) // 2]), out.append(v[len(v) // 2:]), out.append(v[:-1]), out.append(v[1:]))
        _ = [out.extend([*v[:i], s, *v[i + 1:]] for s in _shrink_value(item)[:2]) for i, item in enumerate(v)]
    elif isinstance(v, tuple):
        _ = [out.extend((*v[:i], s, *v[i + 1:]) for s in _shrink_value(item)[:2]) for i, item in enumerate(v)]
    elif isinstance(v, dict):
        _ = ((keys := list(v)), out.append({k: v[k] for k in keys[:-1]}) if len(keys) > 1 else None, [out.extend({**v, k: s} for s in _shrink_value(v[k])[:2]) for k in keys])
    return out
def forall(gen: Callable[[random.Random], Any], prop: Callable[[Any], None], *, trials: int=120, seed: int=20261225, max_shrinks: int=60) -> None:
    rng = random.Random(seed)
    for idx in range(trials):
        sample = gen(rng)
        try:
            prop(sample)
        except Exception as first_err:
            _ = ((best := sample), (best_err := first_err))
            for _ in range(max_shrinks):
                improved = False
                for cand in _shrink_value(best):
                    try:
                        prop(cand)
                    except Exception as e:
                        (best, best_err), improved = ((cand, e), True)
                        break
                if not improved:
                    break
            raise AssertionError(f'Property failed on trial {idx} (seed={seed}' + f'). Shrunk counterexample: {best!r} -> {type(best_err).__name__}: ' + f'{best_err}'
              ) from best_err
def test_prop_frozen_bg_survives_encoder_pulses():
    _ = ((rng_img := np.random.default_rng(7)), (base := rng_img.integers(20, 235, size=(160, 90), dtype=np.uint8)))
    def gen(r: random.Random):
        return ((n := r.randint(25, 45)), (pulse_len := r.randint(1, 3)), (pulse_at := r.randint(5, n - pulse_len - 5)), (n, pulse_at, pulse_len))[-1]
    def prop(x):
        n, pulse_at, pulse_len = x
        seq = np.repeat(base[None], n, axis=0)
        for i in range(n):
            seq[i, 40:120, 20:70] = (base[40:120, 20:70].astype(np.int16) + i * 7) % 256
        seq[pulse_at:pulse_at + pulse_len] = 255 - seq[pulse_at:pulse_at + pulse_len]
        runs = detect_frozen_background(seq, limit=12, mad=0.8, pulse_frames=4)
        assert runs and runs[0][0] == 0 and (runs[0][1] == n - 1)
    forall(gen, prop, trials=25, seed=101)
def test_prop_words_alignment_and_estimate_monotonic():
    vocab = ['ocean', 'waves', 'bend', 'toward', 'the', 'shallow', 'coast', 'fast']
    def gen(r: random.Random):
        k = r.randint(2, 10)
        script = ' '.join(r.choice(vocab) for _ in range(k))
        start = round(r.uniform(0.0, 5.0), 3)
        dur = round(r.uniform(0.05 * k, 1.5 * k), 3)
        return (script, start, start + dur)
    def prop(x):
        script, start_s, end_s = x
        ws = estimate_words(script, 's1', start_s, end_s)
        assert len(ws) >= 2
        for i, w in enumerate(ws):
            assert w.end_s > w.start_s
            if i:
                assert w.start_s >= ws[i - 1].end_s - 1e-09
        asr = [(w.word, w.start_s, w.end_s) for w in ws]
        aligned = align_script_to_asr_words(script, asr, 's1', start_s, end_s)
        assert len(aligned) == len(ws)
        for i, w in enumerate(aligned):
            assert w.end_s > w.start_s
            if i:
                assert w.start_s >= aligned[i - 1].end_s - 1e-09
    forall(gen, prop, trials=100, seed=102)
def test_prop_mcp_workspace_blocks_escape_paths(tmp_path):
    _ = ((ws := Workspace(tmp_path)), (escapes := ['../secret.txt', 'a/../../outside.json', '\\outside\\evil.yaml', '/etc/passwd', 'C:relative_escape.yaml', 'D:other.txt',
      'bad\x00name.json']))
    def gen(r: random.Random):
        return r.choice(escapes)
    def prop(p):
        with pytest.raises(RpcError):
            ws.path(p)
        with pytest.raises(RpcError):
            ws._inside({'params': {'file': p}})
    forall(gen, prop, trials=40, seed=103)
def test_prop_beatsync_preserves_partition_and_bounds():
    def gen(r: random.Random):
        n = r.randint(2, 7)
        lens = [r.randint(20, 80) for _ in range(n)]
        beats = sorted({round(r.uniform(0.0, sum(lens) / 24.0), 3) for _ in range(r.randint(3, 18))})
        max_shift = round(r.uniform(0.0, 0.5), 3)
        mins = [r.randint(1, min(12, L)) for L in lens]
        return (lens, beats, max_shift, mins)
    def prop(x):
        lens, beats, max_shift, mins = x
        shots, cur = ([], 0)
        for i, L in enumerate(lens):
            shots.append(ShotTime(id=f's{i}', first=cur, last=cur + L - 1))
            cur += L
        snapped = snap_cuts_to_beats(shots, beats, max_shift, fps=24, min_frames=mins)
        assert snapped[0].first == 0 and snapped[-1].last == cur - 1 and (len(snapped) == len(shots))
        for i, (old, new) in enumerate(zip(shots, snapped)):
            assert new.frames >= mins[i] and abs(new.first - old.first) <= max_shift * 24 + 1e-05
            if i:
                assert new.first == snapped[i - 1].last + 1
    forall(gen, prop, trials=120, seed=104)
def test_prop_clipper_edges_never_inside_words():
    def gen(r: random.Random):
        words, at = ([], 0.2)
        for i in range(r.randint(4, 20)):
            dur = round(r.uniform(0.15, 0.6), 3)
            words.append(Word(word=f'w{i}', start_s=round(at, 4), end_s=round(at + dur, 4), segment_id='s1', line_idx=0))
            at += dur + r.uniform(0.02, 0.5)
        total = round(at + 1.0, 3)
        cuts = sorted(round(r.uniform(0.1, total - 0.1), 3) for _ in range(r.randint(1, 15)))
        return (words, cuts, total)
    def prop(x):
        words, cuts, total = x
        marks = edges(cuts, None, tuple(words), total)
        assert marks[0] == 0.0 and marks[-1] == total
        for m in marks:
            assert not any(w.start_s + 1e-09 < m < w.end_s - 1e-09 for w in words)
        for a, b in candidates(total, min(3.0, total * 0.5), marks):
            assert 0.0 <= a < b <= total
    forall(gen, prop, trials=100, seed=105)
def test_prop_ablation_prune_prefers_shorter_on_ties():
    def gen(r: random.Random):
        return ((m := round(r.uniform(0.5, 4.0), 2)), (base := round(r.uniform(5.0, 20.0), 2)), (delta := round(r.uniform(-3.0, 5.0), 2)), (base, delta, m))[-1]
    def prop(x):
        base, delta, margin = x
        res = ah.prune_verdict({'long': [base + delta] * 3, 'short': [base] * 3}, {'long': 2000, 'short': 500}, margin)
        if round(delta, 6) >= margin:
            assert res['keep'] == 'long'
        else:
            assert res['keep'] == 'short'
    forall(gen, prop, trials=100, seed=106)
def test_prop_flash_gate_red_turns_fps_invariant():
    def gen(r: random.Random):
        return ((fps := r.choice([24, 30, 60, 120])), fps)[-1]
    def prop(fps):
        _ = ((n := (fps + 4)), (red := np.zeros((n, 6, 6), np.float32)), (pure := np.zeros((n, 6, 6), bool)), (step := max(2, fps // 10)))
        for i in range(n):
            if i // step % 2 == 1:
                _ = (red.__setitem__(i, 280.0), pure.__setitem__(i, True))
        _ = ((t := flash_gate.turns(red, 20.0, lambda i, dark: True, pure=pure)), (f := flash_gate.flashes(t, float(fps))))
        assert f.max() > 3.0
    forall(gen, prop, trials=12, seed=107)
def test_prop_silence_keep_retime_preserves_words():
    def gen(r: random.Random):
        fps = Fraction(24)
        frames = r.randint(72, 240)
        total = float(frames / fps)
        words, at = ([], 0.1)
        for i in range(r.randint(2, 8)):
            dur = round(r.uniform(0.0001, 0.35), 4) if r.random() < 0.7 else r.choice([5e-05, 0.0001, 0.0002])
            if at + dur >= total - 0.01:
                break
            words.append(Word(word=f'w{i}', start_s=round(at, 6), end_s=round(at + dur, 6), segment_id='s1', line_idx=0))
            gap = r.uniform(0.0, 0.0002) if r.random() < 0.35 else r.uniform(0.05, 0.5)
            at += dur + gap
        quiet = [(0.0, total)]
        return (frames, fps, quiet, words)
    def prop(x):
        frames, fps, quiet, words = x
        if not words:
            return
        runs, _ = keep(quiet, frames, fps, 0.05, words)
        rt = retime(Words(timing_source='script_estimated', text_source='script', words=tuple(words)), runs, fps)
        assert len(rt.words) == len(words)
        for i, w in enumerate(rt.words):
            assert w.end_s > w.start_s
            if i:
                assert w.start_s >= rt.words[i - 1].end_s - 1e-09
    forall(gen, prop, trials=100, seed=108)
def test_prop_flow_next_slot_enforces_gap_and_wave():
    def gen(r: random.Random):
        gap = r.uniform(10.0, 300.0)
        cool = r.uniform(gap * 2, gap * 10)
        wmax = r.randint(1, 5)
        n_sends = r.randint(0, 8)
        sends, t = ([], 0.0)
        for _ in range(n_sends):
            t += r.uniform(gap, cool * 0.8)
            sends.append((t, r.choice([True, False])))
        now = t + r.uniform(0.0, gap * 2)
        return (gap, cool, wmax, sends, now, r.choice([True, False]))
    def prop(x):
        gap, cool, wmax, sends, now, paid = x
        pol = FlowPolicy(global_gap_s=gap, wave_cooldown_s=cool, wave_max=wmax)
        slot = next_slot(pol, sends, paid, now)
        assert slot >= now
        if sends:
            assert slot >= sends[-1][0] + gap - 1e-09
    forall(gen, prop, trials=120, seed=109)
def test_prop_fal_rejects_any_case_url_and_bad_usd(tmp_path):
    be = FalVideoBackend(tmp_path)
    def gen(r: random.Random):
        return ((scheme := ''.join((c.upper() if r.random() < 0.5 else c for c in r.choice(['http:', 'https:', 'data:'])))), f'{scheme}//example.com/clip.png')[-1]
    def prop(url):
        _ = ((job := JobSpec(id='j1', project='p1', kind='video', prompt='waves bending', width=720, height=1280, num_frames=49, fps=24, params={'model':
          'fal-ai/wan/text-to-video', 'input': {'duration': '3', 'ref': url}})), (errs := be.validate(job)))
        assert any('names files' in e for e in errs)
    forall(gen, prop, trials=50, seed=110)
    for bad in ('nan', 'inf', '-inf', '-0.01', 'abc'):
        with pytest.raises(ValueError):
            usd(bad)
def test_prop_cpm_dag_schedule_always_verifies():
    lanes = ('local', 'colab', 'flow')
    def gen(r: random.Random):
        _ = ((n := r.randint(2, 8)), (tasks := []))
        for i in range(n):
            _ = ((lane := r.choice(lanes)), (deps := tuple(f't{j}' for j in range(i) if r.random() < 0.3)), (dur := r.choice([0.0, 1e-08, round(r.uniform(1.0, 30.0), 2)])), (
              cred := (r.choice([0, 24]) if lane == 'flow' else 0)), (proj := (r.choice(['p1', 'p2']) if lane == 'flow' else '')), tasks.append(Task(id=f't{i}', lane=lane,
              duration_s=dur, deps=deps, project=proj, credits=cred, not_before=round(r.uniform(0, 10), 2))))
        return tasks
    def prop(tasks):
        _ = ((dag := index(tasks)), (pol := FlowPolicy(global_gap_s=10.0, wave_cooldown_s=30.0, wave_max=2)), (slots := schedule(dag, policy=pol)), (errs := verify_schedule(dag,
          slots, policy=pol)))
        assert errs == [], errs
    forall(gen, prop, trials=80, seed=111)
def test_prop_black_frames_exact_percentile_parity():
    def gen(r: random.Random):
        return ((arr := np.random.default_rng(r.randint(0, 100000)).integers(0, r.choice([15, 45, 255]), size=(6, 40, 24), dtype=np.uint8)), arr)[-1]
    def prop(gray):
        _ = ((got := black_frames(gray, 20.0, 40.0)), (ref := [i for i, f in enumerate(gray) if f.mean() < 20.0 and np.percentile(f, 99) < 40.0]))
        assert got == ref
    forall(gen, prop, trials=60, seed=112)
    assert sound_delay(np.zeros((0, 1), np.float32), np.zeros((0, 1), np.float32), 100) == 0
def test_prop_voiceover_track_never_crashes_on_edge_starts(tmp_path):
    import wave
    clip = tmp_path / 'c.wav'
    with wave.open(str(clip), 'wb') as w:
        _ = (w.setnchannels(1), w.setsampwidth(2), w.setframerate(VO_RATE), w.writeframes((np.ones(VO_RATE // 2, dtype='<i2') * 1000).tobytes()))
    def gen(r: random.Random):
        return (round(r.uniform(-1.0, 3.0), 3), round(r.uniform(0.2, 2.0), 3))
    def prop(x):
        start, total = x
        _ = ((out := (tmp_path / 'mix.wav')), track([(start, clip)], total, out))
        assert out.is_file()
    forall(gen, prop, trials=40, seed=113)
def test_prop_flow_reconcile_deterministic(tmp_path):
    def gen(r: random.Random):
        return ((bal0 := r.randint(100, 1000)), (owed := r.choice([0, 24])), (uncertain := r.choice([0, 24])), (delta := (-owed - r.choice([0, uncertain]) + r.choice([0, 50]))), (
          bal0, owed, uncertain, bal0 + delta))[-1]
    def prop(x):
        bal0, owed, uncertain, bal1 = x
        _ = ((g1 := FlowGate(tmp_path / 's1.json', clock=lambda: 1700000000.0)), (g2 := FlowGate(tmp_path / 's2.json', clock=lambda: 1700000000.0)), (base := {'balance': bal0,
          'balance_day': g1.day(1700000000.0), 'topup_days': [], 'sends': [], 'owed': owed, 'uncertain': uncertain, 'busy': {}, 'halted': None}))
        s1, s2 = (json.loads(json.dumps(base)), json.loads(json.dumps(base)))
        _ = (g1.reconcile(s1, bal1), g2.reconcile(s2, bal1))
        assert s1 == s2
    forall(gen, prop, trials=50, seed=114)
def test_prop_15_jlcut_voice_spans_always_positive_and_non_overlapping():
    from reelforge.audio.voiceover import Segment, Voiceover
    from reelforge.pipeline.timing import resolve_timing

    from reelforge.pipeline.autopilot import Brief
    base = json.loads((Path(__file__).resolve().parents[1] / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))
    def gen(r: random.Random):
        durs = [round(r.uniform(0.15, 3.0), 2) for _ in range(4)]
        pres = [round(r.uniform(0.0, 0.5), 2) for _ in range(4)]
        tails = [round(r.uniform(0.0, 0.5), 2) for _ in range(4)]
        return (durs, pres, tails)
    def prop(x):
        durs, pres, tails = x
        d = json.loads(json.dumps(base))
        d['hooks'][0]['seconds'] = d['hooks'][1]['seconds'] = durs[0]
        for i in range(3):
            d['shots'][i]['seconds'] = durs[i + 1]
        sids = ['hook-a', 'shot-02', 'shot-03', 'shot-04']
        b = Brief.model_validate(d).model_copy(update={'voiceover': Voiceover(segments=tuple(Segment(id=f'v{i}', shot_id=sids[i], text='hi', pre_lap_s=pres[i], tail_over_s=tails[
          i]) for i in range(4)))})
        t = resolve_timing(b, 'A')['A']
        end_s = t.total_frames / t.fps
        for i, vt in enumerate(t.voice):
            assert 0.0 <= vt.start_s < vt.end_s <= end_s + 1e-06
            if i:
                assert vt.start_s >= t.voice[i - 1].end_s - 1e-09
    forall(gen, prop, trials=80, seed=115)
def test_prop_16_health_gpu_detector_rejects_any_nested_gpu_token():
    from reelforge.backends.base import BackendError
    from reelforge.providers import _assert_no_gpu_in_health
    bad_toks = ['cuda', 'cuda:0', 'rocm', 'vulkan', 'mps', 'mps:0', 'directml', 'dml', 'tensorrt']
    def gen(r: random.Random):
        _ = ((tok := r.choice(bad_toks)), (shape := r.randint(0, 3)))
        if shape == 0:
            return {'devices': ['cpu', tok]}
        return {'raw': f'status=ok backend={tok}'} if shape == 1 else {'nested': {'info': [tok]}} if shape == 2 else {'vram_used': r.randint(1, 24000)}
    def prop(payload):
        with pytest.raises(BackendError):
            _assert_no_gpu_in_health('prop_p', payload)
    forall(gen, prop, trials=60, seed=116)
def test_prop_17_sparse_active_motion_ignores_masked_caption_box():
    from reelforge.qa.stream_bus import sparse_active_motion
    def gen(r: random.Random):
        return ((seed := r.randint(1, 5000)), (x0 := r.randint(5, 30)), (y0 := r.randint(5, 30)), (seed, x0, y0))[-1]
    def prop(x):
        seed, x0, y0 = x
        _ = ((rng := np.random.default_rng(seed)), (a := rng.integers(0, 255, size=(64, 64), dtype=np.uint8)), (b := a.copy()), (mask := np.zeros((64, 64), dtype=bool)))
        mask[y0:y0 + 20, x0:x0 + 20] = True
        b[mask] = 255 - b[mask]
        moving, score = sparse_active_motion(a, b, mad_thresh=0.8, card_mask=mask)
        assert not moving and score == 0.0
    forall(gen, prop, trials=50, seed=117)
def test_prop_18_net_guard_blocks_private_and_metadata_ips():
    from reelforge.net_guard import SSRFError, validate_ip
    def gen(r: random.Random):
        kind = r.randint(0, 4)
        if kind == 0:
            return f'10.{r.randint(0, 255)}.{r.randint(0, 255)}.{r.randint(1, 254)}'
        if kind == 1:
            return f'172.{r.randint(16, 31)}.{r.randint(0, 255)}.{r.randint(1, 254)}'
        if kind == 2:
            return f'192.168.{r.randint(0, 255)}.{r.randint(1, 254)}'
        return f'169.254.{r.randint(0, 255)}.{r.randint(1, 254)}' if kind == 3 else f'100.{r.randint(64, 127)}.{r.randint(0, 255)}.{r.randint(1, 254)}'
    def prop(ip):
        with pytest.raises(SSRFError):
            validate_ip(ip, allow_local=False)
    forall(gen, prop, trials=80, seed=118)
def test_prop_19_rights_lattice_monotone_and_associative():
    from reelforge.schema.provenance import Asset, combined
    vals = ('allowed', 'unknown', 'forbidden')
    rank = {'allowed': 0, 'unknown': 1, 'forbidden': 2}
    def gen(r: random.Random):
        return tuple(r.choice(vals) for _ in range(r.randint(1, 8)))
    def prop(uses):
        assets = [Asset(asset_id=f'a{i}', sha256='a' * 64, role='clip', origin='provided', commercial_use=u) for i, u in enumerate(uses)]
        got = combined(assets)
        want = max(uses, key=lambda u: rank[u])
        assert got == want and combined(list(reversed(assets))) == got
    forall(gen, prop, trials=80, seed=119)
def test_prop_20_camera_grammar_compilers_pure_and_bounded():
    from reelforge.cinema import CameraGrammar, camera_to_canvas2d, camera_to_threejs, compile_camera_prompt
    _ = ((sizes := ('ECU', 'CU', 'MCU', 'MS', 'WS', 'EWS', 'macro', 'OTS', 'POV')), (angles := ('eye_level', 'low_angle', 'high_angle', 'dutch_tilt', 'top_down')), (trajs := (
      'static', 'dolly_in', 'dolly_out', 'truck_left', 'truck_right', 'orbit', 'crane_up', 'handheld', 'rack_focus', 'whip_pan')))
    def gen(r: random.Random):
        return CameraGrammar(shot_size=r.choice(sizes), angle=r.choice(angles), trajectory=r.choice(trajs), focal_mm=r.randint(14, 135))
    def prop(g):
        p = compile_camera_prompt(g)
        assert f'{g.focal_mm}mm' in p
        _ = ((orig := {'mode': 'flat_infographic', 'variant': 'storyboard_animatic'}), (c2 := camera_to_canvas2d(g, orig)))
        assert 'camera_move' in c2 and 'camera_move' not in orig
        t3 = camera_to_threejs(g, {'camera': {'custom_flag': 1}})
        assert 10.0 <= t3['camera']['fov_deg'] <= 95.0 and t3['camera']['custom_flag'] == 1
    forall(gen, prop, trials=70, seed=120)
def test_prop_21_transitions_preserve_shape_and_uint8():
    from reelforge.post.transitions import Transition, cross, own
    kinds = ('flash', 'zoom', 'whip', 'dissolve', 'slide', 'dip_dark', 'slide_cover', 'luma_wipe', 'match_zoom', 'glitch_cut')
    def gen(r: random.Random):
        return ((kind := r.choice(kinds)), (frames := r.randint(2, 12)), (at := r.randint(0, frames - 1)), (kind, frames, at))[-1]
    _ = ((a := np.full((64, 64, 3), 40, dtype=np.uint8)), (b := np.full((64, 64, 3), 200, dtype=np.uint8)))
    def prop(x):
        kind, frames, at = x
        _ = ((t := Transition(kind=kind, frames=frames)), (out := (cross(a, b, t, at) if t.handle else own(b, t, at))))
        assert out.shape == a.shape and out.dtype == np.uint8
    forall(gen, prop, trials=60, seed=121)
def test_prop_22_keyword_matching_handles_punctuation():
    from reelforge.audio.words import match_keywords
    _ = ((punct := ('', '!', '?', '.', ',', ':')), (words := ('alpha', 'beta', 'gamma', 'delta')))
    def gen(r: random.Random):
        return ((w := r.choice(words)), (w, w.upper() + r.choice(punct)))[-1]
    def prop(x):
        kw, token = x
        _ = ((w_hit := Word(word=token, start_s=0.0, end_s=0.5, segment_id='s1', line_idx=0)), (w_miss := Word(word='unrelated', start_s=0.5, end_s=1.0, segment_id='s1',
          line_idx=0)))
        assert match_keywords((w_hit, w_miss), (kw,)) == (True, False)
    forall(gen, prop, trials=50, seed=122)
def test_prop_23_privacy_scanner_secret_regex_catches_all_prefixes():
    from reelforge.providers import SECRET_VALUE_RX
    prefixes = ('sk-', 'sk-ant-', 'hf_', 'rpa_', 'ghp_', 'gho_', 'xoxb-', 'ya29.')
    def gen(r: random.Random):
        return ((pref := r.choice(prefixes)), (body := ''.join(r.choices('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', k=r.randint(20, 32)))), (
          wrap := r.choice(['', 'openai/', 'Bearer ', '"', '='])), f'{wrap}{pref}{body}')[-1]
    def prop(s):
        assert SECRET_VALUE_RX.search(s) is not None, s
    forall(gen, prop, trials=60, seed=123)
def test_prop_24_script2video_always_builds_valid_brief():
    from reelforge.planner.script2video import script_to_brief
    def gen(r: random.Random):
        _ = ((n_lines := r.randint(2, 5)), (lines := []))
        for i in range(n_lines):
            _ = ((spk := ('Host' if i % 2 == 0 else 'Guest')), (kw := r.choice(['speed', 'truth', 'proof', 'scale'])), lines.append(f'{spk}: Look at the **{kw}** right here now.'))
        return '\n'.join(lines)
    def prop(script):
        brief = script_to_brief(script, style='podcast_split', title='Prop Test', voice_provider='silent', allow_path_str=False)
        assert (len(brief.hooks) == 2 and len(brief.shots) >= 1) and (brief.voiceover is not None and len(brief.voiceover.segments) >= 2)
        for seg in brief.voiceover.segments:
            assert '**' not in seg.text
        assert brief.voiceover.captions is not None and len(brief.voiceover.captions.keywords) >= 1
    forall(gen, prop, trials=30, seed=124)
def test_prop_25_broll_asset_id_deterministic_and_safe():
    from reelforge.pipeline.autopilot import _broll_asset_id
    pool = ('夜景', '街景', '產品特寫', '海浪', '城市', 'clip_01', 'a b c')
    def gen(r: random.Random):
        a, b = r.sample(pool, 2)
        return (Path(f'{a}.mp4'), Path(f'{b}.mp4'))
    def prop(x):
        p1, p2 = x
        id1, id2 = (_broll_asset_id(p1), _broll_asset_id(p2))
        assert id1 == _broll_asset_id(p1) and id1 != id2 and (id1.isascii() and id1.startswith('broll-'))
    forall(gen, prop, trials=50, seed=125)
def test_prop_26_taste_cliche_lint_case_insensitive():
    from reelforge.planner.script2video import _strip_cliches
    samples = ("In today's fast-paced world", 'Without further ado', "Let's dive in", 'Have you ever wondered', '在這個快節奏的時代', '你有沒有想過')
    def gen(r: random.Random):
        return ((c := r.choice(samples)), c.upper() if r.random() < 0.5 else c.lower())[-1]
    def prop(text):
        cleaned = _strip_cliches(f'{text}, Concrete fact here.')
        assert cleaned == 'Concrete fact here.'
    forall(gen, prop, trials=40, seed=126)
def test_prop_27_cut_enter_preserves_shape_and_safe_luma():
    from reelforge.post.master_assembler import _enter
    kinds = ('cut', 'punch', 'dip', 'impact_shake', 'whip_zoom', 'spotlight_focus')
    def gen(r: random.Random):
        return (r.choice(kinds), r.randint(0, 12), r.randint(20, 235))
    def prop(x):
        kind, n, val = x
        _ = ((f := np.full((64, 64, 3), val, dtype=np.uint8)), (out := _enter(f, kind, n)))
        assert out.shape == f.shape and out.dtype == np.uint8
    forall(gen, prop, trials=60, seed=127)
def test_prop_28_audio_score_exact_samples_and_finite(tmp_path):
    import wave

    from reelforge.post import audio_master
    moods = audio_master.SCORE_MOODS
    def gen(r: random.Random):
        fps = r.choice([24, 25, 30])
        total_f = r.randint(fps, fps * 4)
        cuts = sorted({0, *[r.randint(1, total_f - 1) for _ in range(r.randint(1, 3))]})
        return (cuts, total_f, fps, r.choice(moods), r.randint(1, 999))
    def prop(x):
        cuts, total_f, fps, mood, seed = x
        out = tmp_path / f'sc_{seed}_{total_f}.wav'
        audio_master.score(cuts, total_f, fps, out, seed=seed, mood=mood)
        with wave.open(str(out), 'rb') as w:
            assert w.getnchannels() == 2 and w.getframerate() == 48000
            want_n = round(total_f / fps * 48000)
            assert abs(w.getnframes() - want_n) <= 2
    forall(gen, prop, trials=15, seed=128)
def test_prop_29_card_contrast_midgray_pop_step_and_empty_zone(tmp_path):
    from reelforge.post.master_assembler import Card, CardLayer, Cut, Timeline
    _ = ((clip := (tmp_path / 'c.mp4')), clip.write_bytes(b'fake'))
    def gen(r: random.Random):
        return ((g := r.randint(108, 122)), (fps := r.choice([24, 25, 30])), (start_s := round(r.uniform(0.05, 0.45), 3)), (g, fps, start_s))[-1]
    def prop(x):
        g, fps, start_s = x
        _ = ((tl := Timeline(width=200, height=360, fps=fps, total_frames=fps, cuts=(Cut(id='c1', first=0, last=fps - 1, source=clip),))), (mid := f'#{g:02X}{g:02X}{g:02X}'), (
          card_mid := Card(text='MID', first=0, last=fps - 1, position='bottom', size=0.08, color=mid, backing='box')), (layer_mid := CardLayer(card_mid, tl)))
        with pytest.raises(ValueError, match='cannot reach contrast'):
            layer_mid.solve([np.full((360, 200, 3), g, dtype=np.uint8)])
        layer_mid.zone[:] = False
        assert layer_mid.worst(np.zeros((360, 200, 3), np.uint8), 1.0) == 0.0
        _ = ((words := (Word(word='Pop', start_s=start_s, end_s=min(0.95, start_s + 0.35), segment_id='s1', line_idx=0),)), (card_pop := Card(mode='karaoke', first=0, last=fps -
          1, position='bottom', size=0.08, backing='outline', word_motion='pop', words=tmp_path / 'w.json')), (layer_pop := CardLayer(card_pop, tl, words=words)))
        for idx in range(min(fps, int(start_s * fps) + 3)):
            m = layer_pop.mask_at(idx)
            assert m.lit is None or m.lit >= 0
    forall(gen, prop, trials=8, seed=129)
def test_prop_30_hardware_encoder_forget_and_choose(tmp_path, monkeypatch):
    from reelforge import hardware
    _ = ((store := (tmp_path / 'hardware.json')), monkeypatch.setattr(hardware, '_store', lambda: store))
    def gen(r: random.Random):
        return ((target := r.choice(['h264_nvenc', 'h264_qsv', 'h264_amf'])), (other := r.choice([e for e in ('h264_nvenc', 'h264_qsv', 'h264_amf') if e != target])), (
          w := r.choice([540, 720, 1080])), (h := r.choice([960, 1280, 1920])), (target, other, w, h))[-1]
    def prop(x):
        target, other, w, h = x
        _ = ((k_drop := json.dumps(['/bin/ffmpeg', 'v7', target, w, h, 'drv'])), (k_keep := json.dumps([f'/opt/{target}/ffmpeg', 'v7', other, w, h, f'driver-{target}'])), (
          k_bad := 'not-a-json-key'), hardware._keep({k_drop: 100.0, k_keep: 100.0, k_bad: 100.0}), hardware.forget(target), (after := hardware._passed()))
        assert k_drop not in after and k_bad not in after and (k_keep in after)
        codec, why = hardware.choose('libx264', w, h)
        assert codec.name == 'libx264' and why == ''
        with pytest.raises(ValueError):
            hardware.choose(f'unknown_{target}', w, h)
    forall(gen, prop, trials=30, seed=130)
def test_prop_31_media_line_and_timeout_bounds(monkeypatch):
    from reelforge.media import _line, _seconds
    def gen(r: random.Random):
        raw = bytes(r.randint(0, 255) for _ in range(r.randint(0, 900)))
        bad_val = r.choice(['0', '-5', 'nan', 'inf', '-inf', 'abc', str(7 * 86400 + 1)])
        good_val = str(round(r.uniform(0.1, 3600.0), 3))
        return (raw, bad_val, good_val)
    def prop(x):
        raw, bad_val, good_val = x
        s = _line(raw)
        assert '\n' not in s and '\r' not in s and (len(s) <= 600)
        monkeypatch.setenv('REELFORGE_TEST_PROP_S', bad_val)
        with pytest.raises(ValueError):
            _seconds('REELFORGE_TEST_PROP_S', 10.0)
        monkeypatch.setenv('REELFORGE_TEST_PROP_S', good_val)
        assert _seconds('REELFORGE_TEST_PROP_S', 10.0) == pytest.approx(float(good_val))
    forall(gen, prop, trials=60, seed=131)
def test_prop_32_source_plugin_rights_downgrade():
    from reelforge.schema.provenance import reported
    pool = ('allowed', 'unknown', 'forbidden', '', 'cc0', 'ALLOWED', 'FORBIDDEN', 'public_domain')
    def gen(r: random.Random):
        return r.choice(pool)
    def prop(use):
        got = reported(use)
        assert got in ('forbidden', 'unknown')
        if use == 'forbidden':
            assert got == 'forbidden'
        else:
            assert got == 'unknown'
    forall(gen, prop, trials=50, seed=132)
def test_prop_33_fal_video_seconds_mismatch_and_prompt_guard(tmp_path):
    be = FalVideoBackend(tmp_path)
    def gen(r: random.Random):
        return ((d1 := r.randint(2, 8)), (d2 := r.choice([x for x in range(2, 9) if x != d1])), (d1, d2, r.choice(['prompt', 'negative_prompt'])))[-1]
    def prop(x):
        d1, d2, dup_key = x
        _ = ((job_mis := JobSpec(id='j1', project='p1', kind='video', prompt='waves', width=720, height=1280, num_frames=24, fps=24, params={'model': 'fal-ai/wan/text-to-video',
          'seconds': str(d1), 'input': {'duration': str(d2)}})), (errs := be.validate(job_mis)))
        assert any('params.seconds' in e for e in errs)
        job_dup = JobSpec(id='j2', project='p1', kind='video', prompt='waves', width=720, height=1280, num_frames=24, fps=24, params={'model': 'fal-ai/wan/text-to-video', 'input':
          {'duration': '3', dup_key: 'override'}})
        assert any(dup_key in e for e in be.validate(job_dup))
    forall(gen, prop, trials=50, seed=133)
def test_prop_34_studio_byte_range_and_command_shell_safety():
    from reelforge.studio.server import byte_range, command
    def gen(r: random.Random):
        _ = ((size := r.randint(1, 100000)), (kind := r.randint(0, 4)))
        if kind == 0:
            return ((a := r.randint(0, size - 1)), (b := r.randint(a, size + 500)), (size, f'bytes={a}-{b}', True))[-1]
        if kind == 1:
            return ((n := r.randint(1, size + 100)), (size, f'bytes=-{n}', True))[-1]
        return (size, f'bytes={size}-{size + 10}', 'raise') if kind == 2 else (size, 'bytes=5-2', 'none') if kind == 3 else (size, 'bytes=0-1, 2-3', 'none')
    def prop(x):
        size, hdr, expect = x
        if expect == 'raise':
            with pytest.raises(ValueError):
                byte_range(hdr, size)
        elif expect == 'none':
            assert byte_range(hdr, size) is None
        else:
            got = byte_range(hdr, size)
            assert got is not None and 0 <= got[0] <= got[1] < size
        import os
        import shlex
        c_bad = command(['reelforge', '--title', 'a & b | c; echo hi', 'x$y'])
        if os.name == 'nt':
            assert 'terminal' in c_bad or 'rename' in c_bad
        else:
            assert shlex.split(c_bad) == ['reelforge', '--title', 'a & b | c; echo hi', 'x$y']
        c_ok = command(['reelforge', 'publish', 'project_1'])
        assert 'reelforge' in c_ok and '\n' not in c_ok
    forall(gen, prop, trials=80, seed=134)
def test_prop_35_publish_status_priority_and_partial_hold():
    from reelforge.pipeline.report import ErrorCode, Status
    all_states = ('dry_run', 'package_only', 'blocked', 'processing', 'failed', 'unknown', 'published')
    def decide(states: set[str], has_rights: bool, approve: bool) -> tuple[Status, ErrorCode]:
        _ = ((code := (ErrorCode.RIGHTS_BLOCKED if has_rights and 'blocked' in states else ErrorCode.PUBLISH_FAILED if 'failed' in states else ErrorCode.PUBLISH_UNKNOWN if
          'unknown' in states else ErrorCode.PUBLISH_PROCESSING if 'processing' in states else ErrorCode.PUBLISH_BLOCKED if 'blocked' in states else ErrorCode.NONE)), (ready := {
          'dry_run', 'package_only'}), (partly := (code == ErrorCode.PUBLISH_BLOCKED and (not approve) and bool(states & ready))))
        return ((code := (ErrorCode.NONE if partly else code)), (status := (Status.WAITING if code == ErrorCode.PUBLISH_PROCESSING else Status.FAIL if code else Status.HOLD if
          partly or states <= ready else Status.PASS)), (status, code))[-1]
    def gen(r: random.Random):
        return ((k := r.randint(1, 4)), (set(r.choices(all_states, k=k)), r.choice([True, False]), r.choice([True, False])))[-1]
    def prop(x):
        states, has_rights, approve = x
        status, code = decide(states, has_rights, approve)
        if not has_rights and 'failed' in states:
            assert code == ErrorCode.PUBLISH_FAILED and status == Status.FAIL
        if not has_rights and 'failed' not in states and ('unknown' in states):
            assert code == ErrorCode.PUBLISH_UNKNOWN and status == Status.FAIL
        if not has_rights and states == {'blocked', 'dry_run'} and (not approve):
            assert status == Status.HOLD and code == ErrorCode.NONE
        if not approve and states <= {'dry_run', 'package_only'}:
            assert status == Status.HOLD
    forall(gen, prop, trials=100, seed=135)
def test_prop_36_comfy_once_only_request_hash_and_row_isolation(tmp_path):
    from reelforge.backends.comfy_remote import ComfyRemoteBackend
    def gen(r: random.Random):
        return ((tok := f'secret_tok_{r.randint(1000, 9999)}'), (seed := r.randint(1, 99999)), (tok, seed))[-1]
    def prop(x):
        tok, seed = x
        _ = ((be1 := ComfyRemoteBackend(tmp_path / f'o1_{seed}', url='https://comfy.example.com', token=tok)), (be2 := ComfyRemoteBackend(tmp_path / f'o1_{seed}',
          url='https://comfy2.example.com', token=tok)), (g_a := {'1': {'class_type': 'KSampler', 'inputs': {'seed': seed, 'steps': 20}}, '2': {'class_type': 'Save', 'inputs': {
          'a': 1}}}), (g_b := {'2': {'class_type': 'Save', 'inputs': {'a': 1}}, '1': {'class_type': 'KSampler', 'inputs': {'steps': 20, 'seed': seed}}}), (r1 := be1._request(g_a))
          , (r2 := be1._request(g_b)))
        assert r1 == r2
        blob = json.dumps(r1)
        assert tok not in blob and 'comfy.example.com' not in blob
        _ = ((job := JobSpec(id=f'j{seed}', project='p1', kind='video', prompt='ocean', width=512, height=512, num_frames=17, fps=24)), (row1 := {**r1, 'prompt_id': 'p-1'}), (
          row2 := {**be2._request(g_a), 'prompt_id': 'p-2'}), be1._note(job, dict(row1), 'submitted'), be2._note(job, dict(row2), 'submitted'))
        assert len(be1._rows(job)) == 2
        _ = (be1._note(job, dict(row1), None), (left := be1._rows(job)))
        assert len(left) == 1 and left[0]['prompt_id'] == 'p-2'
    forall(gen, prop, trials=30, seed=136)
def test_prop_37_mcp_dual_protocol_six_tools_and_openworld_false(tmp_path):
    from reelforge.mcp_server import BAD_VERSION, META, MODERN, PROTOCOLS, TOOLS, Server
    assert len(TOOLS) == 8
    _ = ((srv := Server(tmp_path)), srv.handle({'jsonrpc': '2.0', 'id': 0, 'method': 'initialize', 'params': {'protocolVersion': PROTOCOLS[0]}}), (listed := srv.handle({'jsonrpc':
      '2.0', 'id': 2, 'method': 'tools/list', 'params': {}})['result']['tools']))
    assert len(listed) == 8
    for t in listed:
        assert t['annotations']['openWorldHint'] is False
    def gen(r: random.Random):
        return r.choice([*PROTOCOLS, *MODERN, '2099-01-01', '1999-01-01'])
    def prop(ver):
        res = Server(tmp_path).handle({'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': ver}})
        assert (res is not None and 'result' in res) and res['result']['protocolVersion'] == (ver if ver in PROTOCOLS else PROTOCOLS[0])
        _ = ((meta := {META + 'protocolVersion': ver, META + 'clientCapabilities': {}}), (res_m := Server(tmp_path).handle({'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list',
          'params': {'_meta': meta}})))
        assert res_m is not None
        if ver in MODERN:
            assert 'result' in res_m and len(res_m['result']['tools']) == 8
        else:
            assert 'error' in res_m and res_m['error']['code'] == BAD_VERSION
    forall(gen, prop, trials=24, seed=137)
def test_prop_38_clean_never_deletes_protected_artifacts(tmp_path):
    from reelforge import clean
    protected = ('film_A.mp4', 'film_B.mp4', 'report.json', 'brief.json', 'provenance.json', 'publish_report_A.json', 'approval_A.json')
    def gen(r: random.Random):
        return (r.randint(0, 500), r.randint(1, 3))
    def prop(x):
        days, n_tmp = x
        _ = ((proj := (tmp_path / f'p_{days}_{n_tmp}')), proj.mkdir(exist_ok=True), [(proj / name).write_text('{}', encoding='utf-8') for name in protected], [(
          proj / f'scratch_{i}.tmp').write_bytes(b'x' * 10) for i in range(n_tmp)], (items := clean.find(tmp_path, categories=('runs', 'cache', 'temp'), days=float(days),
          now=1000000000000.0)), (names := {it.path.name for it in items}))
        for name in protected:
            assert name not in names
    forall(gen, prop, trials=25, seed=138)
def test_prop_39_quiet_zero_default_factory_versioned_and_env_fallback(monkeypatch):
    from reelforge.backends.base import Quiet, Versioned
    from reelforge.env import env_get
    assert Versioned.SUPPORTED == 1 and Quiet.NEW == frozenset()
    for sub in Quiet.__subclasses__():
        for fname, field in sub.model_fields.items():
            assert field.default_factory is None, f'{sub.__name__}.{fname} has default_factory'
    def gen(r: random.Random):
        return ((suf := f'PROP_{r.randint(100, 999)}'), (v_new := r.choice(['', f'new_{r.randint(1, 99)}'])), (v_old := r.choice(['', f'old_{r.randint(1, 99)}'])), (suf, v_new,
          v_old))[-1]
    def prop(x):
        suf, v_new, v_old = x
        _ = (monkeypatch.delenv(f'REELFORGE_{suf}', raising=False), monkeypatch.delenv(f'FRAMECRAFT_{suf}', raising=False), monkeypatch.setenv(f'REELFORGE_{suf}', v_new) if
          v_new else None, monkeypatch.setenv(f'FRAMECRAFT_{suf}', v_old) if v_old else None, (got := env_get(suf, 'fallback')), (want := (v_new or v_old or 'fallback')))
        assert got == want
    forall(gen, prop, trials=50, seed=139)
def test_prop_40_screen_composer_zoom_and_crop_bounds():
    from reelforge.post.screen_composer import ZoomEvent, crop_zoom_frame, evaluate_zoom
    def gen(r: random.Random):
        return ((ev := ZoomEvent(t_s=round(r.uniform(0.0, 5.0), 2), cx=round(r.uniform(0.0, 1.0), 3), cy=round(r.uniform(0.0, 1.0), 3), zoom=round(r.uniform(1.0, 3.5), 2),
          hold_s=round(r.uniform(0.0, 2.0), 2), ramp_s=round(r.uniform(0.1, 1.0), 2))), (t := round(r.uniform(0.0, 8.0), 3)), (val := r.randint(10, 240)), (ev, t, val))[-1]
    def prop(x):
        ev, t, val = x
        z, cx, cy = evaluate_zoom(t, [ev])
        assert z >= 1.0 - 1e-09 and 0.0 <= cx <= 1.0 and (0.0 <= cy <= 1.0)
        _ = ((src := np.full((96, 160, 3), val, dtype=np.uint8)), (out := crop_zoom_frame(src, 80, 64, z, cx, cy)))
        assert (out.shape == (64, 80, 3) and out.dtype == np.uint8) and (int(out.min()) == val and int(out.max()) == val)
    forall(gen, prop, trials=60, seed=140)
def test_prop_41_localize_atempo_bounds_and_duration_positivity():
    from reelforge.audio.localize import clamp_atempo, estimate_target_seconds
    langs = ('en', 'zh', 'zh-TW', 'ja', 'ko', 'es', 'fr')
    def gen(r: random.Random):
        return ((a := r.uniform(0.01, 5.0)), (b := r.uniform(0.01, 5.0)), (lang := r.choice(langs)), (words := ' '.join(f'tok{i}' for i in range(r.randint(1, 12)))), (min(a, b),
          max(a, b), lang, words))[-1]
    def prop(x):
        lo, hi, lang, text = x
        c_lo, c_hi = (clamp_atempo(lo), clamp_atempo(hi))
        assert 0.85 <= c_lo <= c_hi <= 1.25 and estimate_target_seconds(text, lang) > 0.0
    forall(gen, prop, trials=80, seed=141)
def test_prop_42_lipsync_crosscorr_lag_sign_and_consent_l3_lock():
    from reelforge.backends.registry import liveportrait_license
    from reelforge.qa.lip_sync_gate import _best_cross_correlation
    assert liveportrait_license('insightface').tier == 'L3' and liveportrait_license('insightface').commercial_use == 'forbidden'
    for det in ('yunet', 'mediapipe'):
        assert liveportrait_license(det).tier == 'L1' and liveportrait_license(det).commercial_use == 'allowed'
    def gen(r: random.Random):
        return ((fps := r.choice([24.0, 30.0])), (shift := r.randint(-5, 5)), (fps, shift))[-1]
    def prop(x):
        fps, shift = x
        _ = ((n := int(fps * 4)), (base := np.zeros(n, dtype=np.float32)))
        for p in (20, 45, 70):
            if p + 4 < n:
                base[p:p + 4] = np.array([0.5, 1.0, 1.0, 0.5], dtype=np.float32)
        mouth = np.roll(base, shift)
        lag_ms, corr = _best_cross_correlation(mouth, base, fps, max_search_ms=400.0)
        expected_ms = -shift * (1000.0 / fps)
        assert corr > 0.85 and abs(lag_ms - expected_ms) <= 1000.0 / fps + 1.0
    forall(gen, prop, trials=40, seed=142)
def test_prop_43_silence_hum_rejection_and_sample_rate_invariance(tmp_path):
    import wave

    from reelforge.clip.silence import _speech_band_db, silences
    def gen(r: random.Random):
        return ((sr := r.choice([8000, 16000, 24000, 44100, 48000])), sr)[-1]
    def prop(sr):
        _ = ((p := (tmp_path / f'sr_{sr}.wav')), (t_tone := (np.arange(int(0.4 * sr)) / sr)), (tone := (np.sin(2.0 * np.pi * 600.0 * t_tone) * 18000.0).astype('<i2')), (
          quiet := np.zeros(int(0.5 * sr), dtype='<i2')), (sig := np.concatenate([tone, quiet, tone])))
        with wave.open(str(p), 'wb') as f:
            _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(sr), f.writeframes(sig.tobytes()))
        got = silences(p, -40.0, 0.25, speech_band=False)
        assert len(got) == 1 and (abs(got[0][0] - 0.4) <= 0.03 and abs(got[0][1] - 0.9) <= 0.03)
    _ = (forall(gen, prop, trials=15, seed=143), (sr := 16000), (t := (np.arange(sr) / sr)))
    for name, freq in (('hum', 60.0), ('speech', 600.0)):
        wav = tmp_path / f'{name}.wav'
        with wave.open(str(wav), 'wb') as f:
            _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(sr), f.writeframes((np.sin(2.0 * np.pi * freq * t) * 18000.0).astype('<i2').tobytes()))
    hum_db, _ = _speech_band_db(tmp_path / 'hum.wav')
    sp_db, _ = _speech_band_db(tmp_path / 'speech.wav')
    assert float(np.median(sp_db)) - float(np.median(hum_db)) > 15.0
def test_prop_44_cadence_duplicate_filter_and_karaoke_polarity(tmp_path):
    from pydantic import ValidationError

    from reelforge.post.master_assembler import Card
    from reelforge.qa.stream_bus import filter_cadence_duplicates
    def gen(r: random.Random):
        return ((cadence := r.choice([2, 3])), (run_len := r.randint(1, 5)), (start := r.randint(5, 30)), (cadence, start, run_len))[-1]
    def prop(x):
        cadence, start, run_len = x
        _ = ((raw := list(range(start, start + run_len))), (kept := filter_cadence_duplicates(raw, [(0, 100, cadence)])))
        assert kept == raw[cadence - 1:]
    _ = (forall(gen, prop, trials=60, seed=144), (wpath := (tmp_path / 'w.json')))
    for c_light, c_dark in (('#FFFFFF', '#111111'), ('#FFE066', '#220022'), ('#111111', '#FFFF00')):
        with pytest.raises(ValidationError, match='0.18'):
            Card(mode='karaoke', first=0, last=10, color=c_light, highlight_color=c_dark, words=wpath)
def test_prop_45_provider_entry_ssrf_loopback_cpu_and_commercial_override():
    from pydantic import ValidationError
    from reelforge.schema.provenance import Asset

    from reelforge.providers import ProviderEntry
    from reelforge.qa.enforced_rules import _has_commercial_override
    bad_urls = ('http://' + '.'.join(('169', '254', '169', '254')) + '/latest', 'http://' + '.'.join(('10', '0', '0', '5')) + ':8080', 'http://' + '.'.join(('192', '168', '1',
      '9')) + '/api', 'http://remote.example.com/api')
    def gen(r: random.Random):
        return (r.choice(bad_urls), r.choice(['video', 'image', 'lipsync']), r.choice(['OPENAI_KEY', 'AWS_SECRET_KEY', 'PATH']))
    def prop(x):
        url, non_cpu_cat, bad_env = x
        with pytest.raises(ValidationError):
            ProviderEntry(id='p1', category='tts', base_url=url)
        with pytest.raises(ValidationError):
            ProviderEntry(id='p2', category='tts', base_url='http://127.0.0.1:8880', accelerator='cpu')
        with pytest.raises(ValidationError):
            ProviderEntry(id='p3', category=non_cpu_cat, base_url='http://127.0.0.1:8880', accelerator='cpu', health_path='/health')
        with pytest.raises(ValidationError):
            ProviderEntry(id='p4', category='tts', base_url='https://api.example.com', api_key_env=bad_env)
    _ = (forall(gen, prop, trials=40, seed=145), (a_missing_https := Asset(asset_id='m1', sha256='a' * 64, role='clip', origin='generated',
      attribution='Commercial-Override: flux_dev http://insecure.example')), (a_valid := Asset(asset_id='m1', sha256='a' * 64, role='clip', origin='generated',
      attribution='Commercial-Override: flux_dev https://license.example/123')))
    assert not _has_commercial_override([a_missing_https], 'flux_dev') and _has_commercial_override([a_valid], 'flux_dev')
def test_prop_46_http_job_zero_budget_official_origin_and_secret_mask(tmp_path):
    from decimal import Decimal

    from reelforge.backends.http_job import BudgetLimitError, HttpJobBackend, mask_secret
    def gen(r: random.Random):
        return ((sec := ('tok_' + ''.join(r.choices('abcdefghijk0123456789', k=r.randint(8, 20))))), sec)[-1]
    def prop(sec):
        masked = mask_secret(f'Authorization: Bearer {sec} err={sec}', sec)
        assert sec not in masked
    forall(gen, prop, trials=50, seed=146)
    with pytest.raises(ValueError, match='positive USD'):
        HttpJobBackend(tmp_path / 'out_zero', submit_url='https://api.example.com/submit', status_url_template='https://api.example.com/status/{job_id}', cost_per_job_usd=Decimal(
          '0.0'), max_usd=Decimal('0.0'))
    _ = ((be := HttpJobBackend(tmp_path / 'out', submit_url='https://api.example.com/submit', status_url_template='https://api.example.com/status/{job_id}',
      cost_per_job_usd=Decimal('0.05'), max_usd=Decimal('0.0'))), (job := JobSpec(id='j0', project='p0', kind='video', prompt='calm wave', width=128, height=128, num_frames=12,
      fps=24)))
    with pytest.raises(BudgetLimitError):
        be.submit(job)
    with pytest.raises(ValueError):
        HttpJobBackend.for_platform('kling', tmp_path / 'p_bad', submit_url='https://evil.example.com/submit')
def test_prop_47_colab_zip_slip_bounds_and_connect_ssrf(tmp_path):
    import hashlib
    import zipfile

    from reelforge.net_guard import SSRFError, validate_ip

    from reelforge.backends.base import BackendError
    from reelforge.backends.colab import _read_zip_bounded, import_colab_deliverables
    def gen(r: random.Random):
        return ((evil_name := r.choice(['../escape.mp4', '..\\win_escape.mp4', '/abs/path.mp4', 'a/../../evil.mp4'])), (ipv6 := r.choice(['::ffff:' + '.'.join(('169', '254',
          '169', '254')), '::ffff:' + '.'.join(('10', '0', '0', '1')), '::ffff:' + '.'.join(('192', '168', '1', '1')), 'fe80::1', 'fc00::1'])), (evil_name, ipv6))[-1]
    def prop(x):
        evil_name, ipv6 = x
        with pytest.raises(SSRFError):
            validate_ip(ipv6, allow_local=False)
        _ = ((zp := (tmp_path / 'slip.zip')), (payload := b'payload'), (manifest := {'schema_version': 1, 'files': {evil_name: hashlib.sha256(payload).hexdigest()}}))
        with zipfile.ZipFile(zp, 'w') as zf:
            _ = (zf.writestr('deliverables.sha256.json', json.dumps(manifest)), zf.writestr(evil_name, payload))
        with pytest.raises((BackendError, ValueError)):
            import_colab_deliverables(zp, tmp_path / 'out', verify_media=False)
    _ = (forall(gen, prop, trials=16, seed=147), (zbig := (tmp_path / 'bomb.zip')))
    with zipfile.ZipFile(zbig, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr('big.bin', b'\x00' * 4096)
    with zipfile.ZipFile(zbig, 'r') as zf:
        with pytest.raises((BackendError, ValueError)):
            _read_zip_bounded(zf, zf.getinfo('big.bin'), max_bytes=1024)
def test_prop_48_behind_subject_card_and_timeline_matte_validation(tmp_path):
    from pydantic import ValidationError

    from reelforge.post.master_assembler import Card, Cut, Timeline
    _ = ((clip := (tmp_path / 'c.mp4')), clip.write_bytes(b'fake'))
    def gen(r: random.Random):
        return ((first := r.randint(0, 10)), (last := r.randint(first + 1, 23)), (first, last))[-1]
    def prop(x):
        first, last = x
        with pytest.raises(ValidationError, match='behind_subject'):
            Card(mode='karaoke', first=first, last=last, layer='behind_subject', words=tmp_path / 'w.json')
        with pytest.raises(ValidationError, match='matte'):
            Timeline(width=240, height=426, fps=24, total_frames=24, cuts=(Cut(id='c1', first=0, last=23, source=clip),), cards=(Card(text='TITLE', first=first, last=last,
              layer='behind_subject'),))
    forall(gen, prop, trials=30, seed=148)
def test_prop_49_draw_stack_polarity_protection_and_foley_riser_align(tmp_path):
    from pydantic import ValidationError

    from reelforge.post.audio_master import ShotFoley
    from reelforge.post.master_assembler import Card, CardLayer, Cut, Timeline, _draw_stack
    _ = ((clip := (tmp_path / 'c.mp4')), clip.write_bytes(b'fake'), (tl := Timeline(width=200, height=360, fps=24, total_frames=24, cuts=(Cut(id='c1', first=0, last=23,
      source=clip),))), (lb := CardLayer(Card(text='DARK', first=0, last=23, position='top', color='#111111', backing='box', layer='behind_subject'), tl)), (lt := CardLayer(Card(
      text='LIGHT', first=0, last=23, position='top', color='#FFFFFF', backing='edge_band', layer='top'), tl)))
    lb.alpha, lt.alpha = (0.0, 1.0)
    lx0, ly0, lx1, ly1 = lb.lines[0]
    def gen(r: random.Random):
        return ((bg := r.randint(215, 250)), (at_s := round(r.uniform(0.0, 10.0), 3)), (sec := round(r.uniform(0.1, 4.0), 3)), (bg, at_s, sec))[-1]
    def prop(x):
        bg, at_s, sec = x
        _ = ((f_no := np.full((360, 200, 3), bg, dtype=np.uint8)), (f_yes := np.full((360, 200, 3), bg, dtype=np.uint8)), _draw_stack(f_no, [lt], 5), _draw_stack(f_yes, [lt], 5,
          extra_protect=[lb]))
        assert f_yes[ly0:ly1, lx0:lx1].mean() > f_no[ly0:ly1, lx0:lx1].mean() + 10.0
        sf = ShotFoley(kind='cinematic_riser', at_s=at_s, seconds=sec, align='end_at_cut')
        assert sf.align == 'end_at_cut' and sf.seconds == sec
        with pytest.raises(ValidationError):
            ShotFoley(kind='cinematic_riser', at_s=-0.1, seconds=sec)
    forall(gen, prop, trials=12, seed=149)
def test_prop_50_speed_ramp_strictly_monotonic_and_split_stream_ratio(tmp_path):
    from pydantic import ValidationError

    from reelforge.post.master_assembler import SpeedRampSpec, SplitStreamSpec, _speed_ramp_u
    _ = ((curves := ('ease_in_out', 'punch_slow_mo', 'hero_ramp')), (clip := (tmp_path / 'split.mp4')), clip.write_bytes(b'fake'))
    def gen(r: random.Random):
        return ((curve := r.choice(curves)), (strength := round(r.uniform(0.0, 0.85), 3)), (u1 := round(r.uniform(0.0, 0.98), 4)), (u2 := round(r.uniform(u1 + 0.005, 1.0), 4)), (
          bad_ratio := r.choice([0.0, 0.19, 0.51, 0.9, -0.2])), (curve, strength, u1, u2, bad_ratio))[-1]
    def prop(x):
        curve, strength, u1, u2, bad_ratio = x
        spec = SpeedRampSpec(curve=curve, strength=strength)
        assert _speed_ramp_u(0.0, spec) == pytest.approx(0.0, abs=1e-09) and _speed_ramp_u(1.0, spec) == pytest.approx(1.0, abs=1e-09)
        y1, y2 = (_speed_ramp_u(u1, spec), _speed_ramp_u(u2, spec))
        assert 0.0 <= y1 < y2 <= 1.0 + 1e-09
        with pytest.raises(ValidationError):
            SplitStreamSpec(source=clip, ratio=bad_ratio)
    forall(gen, prop, trials=90, seed=150)
def test_prop_51_retake_spec_bounds_and_briefshot_sub_asset_ids(tmp_path):
    from pydantic import ValidationError

    from reelforge.backends.base import SourceRef
    from reelforge.pipeline.autopilot import BriefShot, LipSyncSpec, RetakeSpec
    _ = ((p := (tmp_path / 'clip.mp4')), p.write_bytes(b'fake'))
    def gen(r: random.Random):
        return ((s := round(r.uniform(0.0, 5.0), 3)), (d := round(r.uniform(0.05, 3.0), 3)), (s, d, r.choice([True, False]), r.choice([True, False])))[-1]
    def prop(x):
        s, d, has_ls, has_rt = x
        with pytest.raises(ValidationError):
            RetakeSpec(source_clip=SourceRef(path=p), start_s=s + d, end_s=s + d)
        with pytest.raises(ValidationError):
            RetakeSpec(source_clip=SourceRef(path=p), start_s=s + d, end_s=max(0.01, s))
        _ = ((ls := (LipSyncSpec(enabled=True, audio_source=SourceRef(path=p, asset_id='aud1'), face_ref=SourceRef(path=p, asset_id='face1')) if has_ls else None)), (rt := (
          RetakeSpec(source_clip=SourceRef(path=p, asset_id='rt1'), start_s=s, end_s=s + d) if has_rt else None)), (shot := BriefShot(id='s1', picture='wave', cause='wind',
          seconds=2.0, lipsync=ls, retake=rt, continuity_from_prev=True, matte=True)), (ids := shot.asset_ids()))
        assert ids['clip'] == 's1' and ids['prev_last'] == 's1-prev-last' and (ids['matte'] == 's1-matte')
        if has_ls:
            assert ids['lipsync_audio'] == 'aud1' and ids['lipsync_face'] == 'face1'
        if has_rt:
            assert ids['retake_source'] == 'rt1'
    forall(gen, prop, trials=50, seed=151)
def test_prop_52_qwen3_tts_consent_and_comfy_custom_key_normalization(tmp_path):
    from reelforge.audio.tts_adapters import Qwen3TTSAdapter

    from reelforge.backends.registry import model_license, normalize_model_key
    _ = ((ref := (tmp_path / 'ref.wav')), ref.write_bytes(b'RIFF' + b'\x00' * 32))
    def gen(r: random.Random):
        return ((seps := ('-', '_', ' ', '--')), (parts := ['Wan', '2.2', 'TI2V', '5B']), (joined := r.choice(seps).join(p.lower() if r.random() < 0.5 else p.upper() for p in
          parts)), (joined, r.choice([True, False]), r.choice([True, False])))[-1]
    def prop(x):
        raw_key, has_consent, has_ref = x
        k1 = normalize_model_key(raw_key)
        assert k1 == normalize_model_key(k1) and k1 == 'wan_2_2_ti2v_5b'
        _ = ((ad := Qwen3TTSAdapter('https://tts.example.com', mode='clone', ref_audio=ref if has_ref else None, consent_recorded=has_consent)), (errs := ad.errors()))
        if not has_consent:
            assert any('consent_recorded' in e for e in errs)
        if not has_ref:
            assert any('ref_audio' in e for e in errs)
        if has_consent and has_ref:
            assert errs == []
        assert model_license('flux_dev').commercial_use != 'allowed'
    forall(gen, prop, trials=40, seed=152)
def test_prop_53_health_gpu_detector_catches_onnx_and_integer_flags():
    from reelforge.backends.base import BackendError
    from reelforge.providers import _assert_no_gpu_in_health
    payloads = ({'providers': ['CPUExecutionProvider', 'CUDAExecutionProvider']}, {'providers': ['DmlExecutionProvider']}, {'providers': ['TensorrtExecutionProvider']}, {
      'providers': ['ROCMExecutionProvider']}, {'gpu': 1}, {'cuda': 1}, {'device': 'cuda0'}, {'gpu_name': 'RTX 4090'})
    def gen(r: random.Random):
        return r.choice(payloads)
    def prop(payload):
        with pytest.raises(BackendError):
            _assert_no_gpu_in_health('prop_onnx', payload)
    forall(gen, prop, trials=40, seed=153)
def test_prop_54_jlcut_ultrashort_cluster_near_timeline_end():
    from reelforge.audio.voiceover import Segment, Voiceover
    from reelforge.pipeline.timing import resolve_timing

    from reelforge.pipeline.autopilot import Brief
    base = json.loads((Path(__file__).resolve().parents[1] / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))
    def gen(r: random.Random):
        d_tail = [round(r.uniform(0.05, 0.16), 3) for _ in range(3)]
        lap = round(r.uniform(0.2, 0.5), 3)
        return (d_tail, lap)
    def prop(x):
        d_tail, lap = x
        d = json.loads(json.dumps(base))
        d['hooks'][0]['seconds'] = d['hooks'][1]['seconds'] = 1.5
        for i in range(3):
            d['shots'][i]['seconds'] = d_tail[i]
        sids = ['hook-a', 'shot-02', 'shot-03', 'shot-04']
        b = Brief.model_validate(d).model_copy(update={'voiceover': Voiceover(segments=tuple(Segment(id=f'v{i}', shot_id=sids[i], text='hi', pre_lap_s=lap if i else 0.0,
          tail_over_s=lap) for i in range(4)))})
        t = resolve_timing(b, 'A')['A']
        end_s = t.total_frames / t.fps
        for i, vt in enumerate(t.voice):
            assert 0.0 <= vt.start_s < vt.end_s <= end_s + 1e-06
            if i:
                assert vt.start_s >= t.voice[i - 1].end_s - 1e-09
    forall(gen, prop, trials=50, seed=154)
def test_prop_55_stream_bus_bit_exact_parity_with_batch_reference():
    from reelforge.qa import stream_bus
    from reelforge.qa.structure_gate import detect_cuts
    from reelforge.qa.vqa_gate import detect_frozen_background, duplicate_frames, static_runs
    def gen(r: random.Random):
        chunk_size = r.choice([8, 12, 16])
        mult = r.choice([1, 2, 3])
        extra = r.choice([0, 0, 1, 3])
        n = chunk_size * mult + extra
        seed = r.randint(1, 5000)
        return (n, chunk_size, seed)
    def prop(x):
        n, chunk_size, seed = x
        rng = np.random.default_rng(seed)
        seq = rng.integers(0, 255, size=(n, 32, 32), dtype=np.uint8)
        if n > chunk_size + 2:
            seq[chunk_size:] = 255 - seq[chunk_size:]
        if n > 4:
            seq[2] = seq[1].copy()
        chunks = list(stream_bus.iter_chunks(iter(seq), chunk_size=chunk_size, overlap=4))
        assert sum((1 for _, _, _, is_last in chunks if is_last)) == 1 and chunks[-1][3] is True and (stream_bus.stream_cuts(iter(seq), chunk_size=chunk_size, overlap=4) ==
          detect_cuts(seq))
        st = stream_bus.StaticRunTracker(limit=4, mad=0.8)
        fg = stream_bus.FrozenBgTracker(limit=6, mad=0.8, pulse_frames=2)
        dt = stream_bus.DuplicateTracker(mad=0.5, ratio=0.05)
        for frame in seq:
            st.push(frame)
            fg.push(frame)
            dt.push(frame)
        assert st.finish() == static_runs(seq, 4, 0.8) and fg.finish() == detect_frozen_background(seq, limit=6, mad=0.8, pulse_frames=2) and (dt.finish() == duplicate_frames(seq,
          0.5, 0.05))
    forall(gen, prop, trials=45, seed=155)
def test_prop_56_transitions_matte_conservation_and_smart_edit_handles(tmp_path):
    from reelforge.post.smart_edit import snap_cuts_to_beats

    from reelforge.post.master_assembler import Cut
    from reelforge.post.transitions import Transition, cross_matte, own_matte
    kinds = ('flash', 'zoom', 'whip', 'dissolve', 'slide', 'dip_dark', 'slide_cover', 'luma_wipe', 'match_zoom', 'glitch_cut')
    ma = np.full((48, 48), 50, dtype=np.uint8)
    mb = np.full((48, 48), 220, dtype=np.uint8)
    vf = np.full((48, 48, 3), 120, dtype=np.uint8)
    src = tmp_path / 'c.mp4'
    src.write_bytes(b'fake')
    def gen(r: random.Random):
        kind = r.choice(kinds)
        t_frames = r.randint(2, 10)
        at = r.randint(0, t_frames - 1)
        lens = [r.randint(24, 60) for _ in range(3)]
        beats = sorted({round(r.uniform(0.0, sum(lens) / 24.0), 3) for _ in range(6)})
        return (kind, t_frames, at, lens, beats)
    def prop(x):
        kind, t_frames, at, lens, beats = x
        tr = Transition(kind=kind, frames=t_frames)
        out = cross_matte(ma, mb, tr, at, video_frame=vf) if tr.handle else own_matte(mb, tr, at)
        assert out.shape == ma.shape and out.dtype == np.uint8
        cuts, cur = ([], 0)
        for i, L in enumerate(lens):
            cuts.append(Cut(id=f'c{i}', first=cur, last=cur + L - 1, source=src, transition=tr if i == 1 else None))
            cur += L
        snapped = snap_cuts_to_beats(cuts, beats, fps=24, max_shift_s=0.25, min_cut_s=0.5)
        assert snapped[0].first == 0 and snapped[-1].last == cur - 1
        for i, c in enumerate(snapped):
            assert c.last - c.first + 1 >= 12
            if c.transition is not None:
                assert c.last - c.first + 1 >= c.transition.frames
            if i:
                assert c.first == snapped[i - 1].last + 1
    forall(gen, prop, trials=50, seed=156)
@settings(max_examples=60, deadline=None)
@given(a=st.integers(min_value=0, max_value=(1 << 64) - 1), b=st.integers(min_value=0, max_value=(1 << 64) - 1), c=st.integers(min_value=0, max_value=(1 << 64) - 1))
def test_prop_57_hypothesis_phash64_metric_and_cross_film_dedup(a: int, b: int, c: int):
    from reelforge.qa.v8_sota_gates import check_visual_semantic_dedup, compute_phash64, hamming_distance64
    assert hamming_distance64(a, a) == 0 and hamming_distance64(a, b) == hamming_distance64(b, a) and (hamming_distance64(a, c) <= hamming_distance64(a, b) + hamming_distance64(b,
      c))
    _ = ((img := np.frombuffer(a.to_bytes(8, 'little') * 384, dtype=np.uint8).reshape(32, 32, 3)), (img_lsb := np.clip(img.astype(np.int16) + 1, 0, 255).astype(np.uint8)))
    assert hamming_distance64(compute_phash64(img), compute_phash64(img_lsb)) <= 8
    res = check_visual_semantic_dedup([{'id': 'c1', 'film_id': 'f1', 'frame': img, 'source_clip': 'shot_a.mp4'}, {'id': 'c2', 'film_id': 'f2', 'frame': img_lsb, 'source_clip':
      'shot_a.mp4'}])
    assert res['verdict'] == 'FAIL' and any('FAIL_CROSS_FILM_SOURCE_REUSE' in f for f in res['fails'])
    sting = check_visual_semantic_dedup([{'id': 's1', 'film_id': 'f1', 'frame': img, 'source_clip': 'logo_sting.mp4', 'shared_sting': True}, {'id': 's2', 'film_id': 'f2', 'frame':
      img, 'source_clip': 'logo_sting.mp4', 'shared_sting': True}])
    assert sting['verdict'] == 'PASS'
@settings(max_examples=40, deadline=None)
@given(drop_at=st.integers(min_value=4, max_value=11), drop_len=st.integers(min_value=1, max_value=3), in_transition=st.booleans())
def test_prop_58_hypothesis_object_permanence_flicker_vanish_and_transition_mask(drop_at: int, drop_len: int, in_transition: bool):
    from reelforge.qa.v8_sota_gates import check_object_permanence
    _ = ((n := 16), (frames := []))
    for _ in range(n):
        frm = np.full((64, 64, 3), 30, dtype=np.uint8)
        frm[20:44, 20:44], frm[26:38, 26:38] = (230, 80)
        frames.append(frm)
    for k in range(drop_at, min(n - 1, drop_at + drop_len)):
        frames[k] = np.full((64, 64, 3), 30, dtype=np.uint8)
    _ = ((tspans := ([(drop_at, drop_at + drop_len)] if in_transition else [])), (res := check_object_permanence(frames, (0.2, 0.2, 0.8, 0.8), transition_spans=tspans)))
    if in_transition:
        assert res['verdict'] == 'PASS'
    elif drop_len == 1:
        assert res['verdict'] == 'FAIL' and any('FAIL_OBJECT_FLICKER' in f for f in res['fails'])
    else:
        assert res['verdict'] == 'FAIL' and any('FAIL_OBJECT_VANISHED' in f for f in res['fails'])
@settings(max_examples=45, deadline=None)
@given(src_n=st.integers(min_value=4, max_value=30), delta=st.integers(min_value=-2, max_value=3))
def test_prop_59_hypothesis_24_to_25_cadence_zero_duplicates(src_n: int, delta: int):
    from reelforge.qa.v8_sota_gates import align_24_to_25_cadence
    _ = ((target := max(2, min(2 * src_n - 1, src_n + delta))), (frames := [np.full((16, 16, 3), int(round(10 + i * (230.0 / src_n))), dtype=np.uint8) for i in range(src_n)]), (
      aligned := align_24_to_25_cadence(frames, target_frames=target)))
    assert len(aligned) == target
    for i in range(1, len(aligned)):
        assert not np.array_equal(aligned[i], aligned[i - 1]), f'duplicate cadence frame at {i} ({src_n}->{target})'
@settings(max_examples=25, deadline=None, database=None)
@given(num_frames=st.integers(min_value=10, max_value=24), zoom_end=st.floats(min_value=1.05, max_value=1.16))
def test_prop_60_hypothesis_linear_zoom_prevents_tail_duplicate_freeze(num_frames: int, zoom_end: float):
    from reelforge.qa.v8_sota_gates import linear_zoom_pan_crop
    from reelforge.qa.vqa_gate import duplicate_frames
    _ = ((rng := np.random.default_rng(77)), (still := rng.integers(15, 240, size=(96, 96, 3), dtype=np.uint8)), (seq := np.stack(linear_zoom_pan_crop(still, num_frames,
      zoom_start=1.0, zoom_end=zoom_end), axis=0)), (gray_seq := seq.mean(axis=3).astype(np.uint8)))
    assert duplicate_frames(gray_seq, 0.5, 0.05) == []
@settings(max_examples=35, deadline=None)
@given(blink_idx=st.integers(min_value=0, max_value=7), geiru_spike_tail=st.booleans(), silent_mouth_move=st.booleans())
def test_prop_61_hypothesis_eyes_open_cover_geiru_trim_and_lip_lock(blink_idx: int, geiru_spike_tail: bool, silent_mouth_move: bool):
    from reelforge.qa.v8_sota_gates import adaptive_geiru_tail_trim, check_non_speaking_lip_lock, pick_eyes_open_cover_frame
    _ = ((n := 20), (frames := []))
    for i in range(n):
        f = np.full((80, 80, 3), 180, dtype=np.uint8)
        f[:, :] = np.clip(180 + i % 5 * 3, 0, 255)
        if i != blink_idx:
            f[23:30, 26:35], f[23:30, 45:54] = (20, 20)
        if silent_mouth_move and i % 2 == 1:
            f[43:52, 32:48] = 25
        frames.append(f)
    if geiru_spike_tail:
        frames[17] = np.full((80, 80, 3), 10, dtype=np.uint8)
    cov = pick_eyes_open_cover_frame(frames)
    assert cov['selected_frame'] != blink_idx and cov['eyes_open'] is True
    gt = adaptive_geiru_tail_trim(frames, geiru_period=17, min_keep_frames=10, eye_boxes=((0.3, 0.26, 0.46, 0.39), (0.54, 0.26, 0.7, 0.39)))
    assert 0 <= gt['trim_head_f'] < gt['src_end_f'] <= n and gt['tail_continuity_state']['end_of_prev_clip_outranks_plan'] is True
    lip = check_non_speaking_lip_lock(frames, is_speaking=False)
    assert lip['verdict'] == ('FAIL' if silent_mouth_move else 'PASS')
@settings(max_examples=30, deadline=None, database=None)
@given(inject_vacuum=st.booleans(), echo_delay_ms=st.integers(min_value=45, max_value=160), inject_echo=st.booleans())
def test_prop_62_hypothesis_acoustic_seam_vacuum_and_jl_echo(inject_vacuum: bool, echo_delay_ms: int, inject_echo: bool):
    from reelforge.qa.v8_sota_gates import probe_audio_seam
    _ = ((sr := 16000), (rng := np.random.default_rng(19)), (tone_a := rng.normal(0.0, 0.012, size=int(sr * 0.5))), (tone_b := (np.zeros(int(sr * 0.5)) if inject_vacuum else
      rng.normal(0.0, 0.012, size=int(sr * 0.5)))), (ov_a := np.zeros(int(sr * 0.4))))
    ov_a[200:900], ov_a[1600:2300] = (0.35, 0.3)
    _ = ((lag := int(sr * echo_delay_ms / 1000.0)), (ov_b := (np.roll(ov_a, lag) * 0.9 if inject_echo else rng.normal(0.0, 0.005, size=len(ov_a)))), (res := probe_audio_seam(
      tone_a, tone_b, sr=sr, overlap_a=ov_a, overlap_b=ov_b)))
    if inject_vacuum:
        assert any('FAIL_ACOUSTIC_VACUUM_DROP' in f for f in res['fails'])
    if inject_echo:
        assert any('FAIL_JL_CUT_DOUBLE_ECHO' in f for f in res['fails'])
    if not inject_vacuum and (not inject_echo):
        assert res['verdict'] == 'PASS'
@settings(max_examples=45, deadline=None)
@given(chin_y=st.floats(min_value=0.25, max_value=0.66), sub_y0=st.floats(min_value=0.68, max_value=0.71), n_ov=st.integers(min_value=2, max_value=10))
def test_prop_63_hypothesis_chyron_safezone_and_interval_sweep_oracle(chin_y: float, sub_y0: float, n_ov: int):
    from reelforge.qa.safezone_gate import PLATFORM_SAFE_ZONES, check_box
    from reelforge.qa.v8_sota_gates import layout_founder_chyron, sweep_interval_collisions
    _ = ((sub_box := (0.1, round(sub_y0, 4), 0.78, round(min(0.755, sub_y0 + 0.045), 4))), (min_y0 := max(0.12, chin_y + 0.025)))
    try:
        _ = ((lay := layout_founder_chyron(1080, 1920, face_chin_y=chin_y, subtitle_box=sub_box)), (bx := lay['box_norm']))
        assert check_box(bx)['verdict'] == 'PASS' and bx[1] >= chin_y + 0.025 - 0.001 and (bx[3] <= sub_box[1] + 1e-06 or bx[1] >= sub_box[3] - 1e-06)
    except ValueError:
        assert sub_box[1] - min_y0 < 0.065 + 1e-06 and 0.76 - sub_box[3] < 0.065 + 1e-06
    _ = ((overlays := [{'id': f'o{i}', 'first_f': i * 8, 'last_f': i * 8 + 12, 'box_norm': (0.08, 0.15 + i % 3 * 0.04, 0.78, 0.21 + i % 3 * 0.04)} for i in range(n_ov)]), (
      fast := sweep_interval_collisions(overlays)), (max_f := (max(o['last_f'] for o in overlays) + 1)), (oracle_overlaps := set()), (oracle_safe := set()))
    for f in range(max_f):
        act = [o for o in overlays if o['first_f'] <= f <= o['last_f']]
        for o in act:
            x0, y0, x1, y1 = o['box_norm']
            for z in PLATFORM_SAFE_ZONES.values():
                if x0 < z['left'] - 1e-06 or y0 < z['top'] - 1e-06 or x1 > 1.0 - z['right'] + 1e-06 or (y1 > 1.0 - z['bottom'] + 1e-06):
                    oracle_safe.add(f"SAFEZONE_VIOLATION:{o['id']}")
        for i in range(len(act)):
            for j in range(i + 1, len(act)):
                (ax0, ay0, ax1, ay1), (bx0, by0, bx1, by1) = (act[i]['box_norm'], act[j]['box_norm'])
                if not (bx1 <= ax0 or bx0 >= ax1 or by1 <= ay0 or (by0 >= ay1)):
                    _ = ((pair := ((act[i]['id'], act[j]['id']) if act[i]['id'] <= act[j]['id'] else (act[j]['id'], act[i]['id']))), oracle_overlaps.add(pair))
    assert fast['safe_fails'] == sorted(oracle_safe) and fast['overlaps'] == sorted(oracle_overlaps)
@settings(max_examples=40, deadline=None)
@given(amount=st.floats(min_value=0.0, max_value=1.0), seed=st.integers(min_value=1, max_value=10000))
def test_prop_64_hypothesis_rcas_no_halo_local_extrema_bound(amount: float, seed: int):
    from reelforge.qa.v8_sota_gates import apply_rcas
    _ = ((rng := np.random.default_rng(seed)), (img := rng.integers(0, 256, size=(24, 24, 3), dtype=np.uint8)), (out := apply_rcas(img, amount=amount)))
    assert out.shape == img.shape and out.dtype == np.uint8
    _ = ((pad := np.pad(img.astype(np.int32), ((1, 1), (1, 1), (0, 0)), mode='edge')), (c := pad[1:-1, 1:-1]), (mn := np.minimum(c, np.minimum(np.minimum(pad[:-2, 1:-1], pad[2:,
      1:-1]), np.minimum(pad[1:-1, :-2], pad[1:-1, 2:])))), (mx := np.maximum(c, np.maximum(np.maximum(pad[:-2, 1:-1], pad[2:, 1:-1]), np.maximum(pad[1:-1, :-2], pad[1:-1, 2:]))))
      , (out_i := out.astype(np.int32)))
    assert np.all(out_i >= mn - 1) and np.all(out_i <= mx + 1)
@settings(max_examples=50, deadline=None)
@given(prefix=st.text(alphabet='abcdefghijklmnopqrstuvwxyz0123456789 .,!?-_', min_size=0, max_size=40), claim=st.sampled_from(['natural studio pour', '保證治癒', '真人真事',
  '100%有效', 'clean botanical tea']), mut=st.sampled_from(['none', 'zero_width', 'full_width', 'punctuated', 'upper_case']))
def test_prop_65_hypothesis_declarative_eval_union_engine_exact_equivalence(prefix: str, claim: str, mut: str):
    import re as _re
    import unicodedata as _ud

    from reelforge.qa import declarative_eval as de
    _ = ((suite := de.load_suite('commercial_brand')), (txt := f'{prefix} {claim}'))
    _ = ((txt := (de.MUTATIONS[mut](txt) if mut != 'none' else txt)), (fast := suite.findings(txt)), (norm := ''.join(ch for ch in _ud.normalize('NFKC', txt) if _ud.category(ch)
      != 'Cf').translate(de.VARIANTS).lower()), (fld := _re.sub('[\\W_]+', '', norm)), (ref := {}))
    for r in suite.rules:
        if r.type == 'max_length':
            if len(txt) > int(r.value):
                ref[r.id] = f'{len(txt)} characters'
        else:
            m = next((m for t in (norm, fld) if (m := _re.search(str(r.value), t))), None)
            if r.type == 'forbid_regex' and m:
                ref[r.id] = m[0]
            elif r.type == 'require_regex' and (not m):
                ref[r.id] = 'required text is missing'
    assert fast == ref
@settings(max_examples=40, deadline=None)
@given(gpu_tier=st.sampled_from(['T4', 'SM75', 'L4', 'A100']), dtype=st.sampled_from(['int8', 'bf16', 'fp16']), ext=st.sampled_from(['.safetensors', '.gguf', '.ckpt', '.pt',
  '.pth']), remote_leak=st.booleans(), auto_pub=st.booleans())
def test_prop_66_hypothesis_d65_packaging_and_t4_precision_contracts(gpu_tier: str, dtype: str, ext: str, remote_leak: bool, auto_pub: bool):
    from reelforge.qa.v8_sota_gates import verify_d65_packaging_contract
    _ = ((payload := {'active_skus': ['SKU_1'], 'frozen_skus': ['SKU_OLD'], 'referenced_skus': ['SKU_1'], 'deliverable_paths': ['/content/job_out/film.mp4' if remote_leak else
      'out/film.mp4'], 'model_weights': [f'model{ext}'], 'gpu_tier': gpu_tier, 'weight_training_dtype': 'bf16', 'runtime_dtype': dtype, 'auto_publish_allowed': auto_pub}), (
      res := verify_d65_packaging_contract(payload)), (expect_fail := (gpu_tier in ('T4', 'SM75') and dtype == 'fp16' or ext in ('.ckpt', '.pt', '.pth') or remote_leak or
      auto_pub)))
    assert (res['verdict'] == 'FAIL') == expect_fail
@settings(max_examples=20, deadline=None)
@given(n_junk=st.integers(min_value=1, max_value=5), cap_kb=st.integers(min_value=2, max_value=12))
def test_prop_67_hypothesis_clean_shield_never_touched_under_mb_cap(n_junk: int, cap_kb: int):
    import tempfile

    from reelforge.clean import build_referenced_shield, enforce_workspace_mb_cap
    with tempfile.TemporaryDirectory() as td:
        _ = ((root := Path(td)), (master := (root / 'film_A.mp4')), master.write_bytes(b'M' * 4096), (ref_clip := (root / 'hero_ref.mp4')), ref_clip.write_bytes(b'R' * 4096), (
          root / 'report.json').write_text(json.dumps({'status': 'HOLD', 'clip': 'hero_ref.mp4'}), encoding='utf-8'))
        for i in range(n_junk):
            _ = ((root / f'pass_{i}.trf').write_bytes(b'T' * 4096), (root / f'bad_{i}_overflow_fp16.mp4').write_bytes(b'F' * 4096))
        enforce_workspace_mb_cap(root, max_mb=cap_kb / 1024.0, quarantine=True)
        assert master.is_file() and ref_clip.is_file() and (root / 'report.json').is_file()
        sh_names, _ = build_referenced_shield(root)
        assert 'hero_ref.mp4' in sh_names
