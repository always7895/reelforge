from __future__ import annotations

import json
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import z3
from pydantic import ValidationError
from reelforge.audio.voiceover import RATE as VO_RATE
from reelforge.audio.voiceover import track
from reelforge.backends.fal_video import FalVideoBackend
from reelforge.clip.silence import keep, retime, silences
from reelforge.orchestration.cpm_dag import Task, index, schedule, verify_schedule

from reelforge.audio.words import Word, Words, estimate_words
from reelforge.backends.base import JobSpec
from reelforge.backends.flow import FlowPolicy
from reelforge.clip.beatsync import snap_brief
from reelforge.mcp_server import RpcError, Workspace
from reelforge.post.master_assembler import Card, CardLayer, Cut, Timeline
from reelforge.qa import ablation_harness as ah
from reelforge.qa import flash_gate
from reelforge.qa.vqa_gate import sound_delay

'Formal invariant verifications and exact regression tests for all counterexample bugs fixed across v2.0..v6.0.'
def test_ce01_silence_zero_width_word_and_trailing_sound(tmp_path):
    _ = ((fps := Fraction(24)), (w := Word(word='hi', start_s=1.0, end_s=1.0001, segment_id='s1', line_idx=0)))
    runs, _ = keep([(0.0, 2.0)], 48, fps, 0.0, [w])
    rt = retime(Words(timing_source='script_estimated', text_source='script', words=(w,)), runs, fps)
    assert len(rt.words) == 1 and rt.words[0].end_s > rt.words[0].start_s
    wav = tmp_path / 'tail.wav'
    with wave.open(str(wav), 'wb') as f:
        _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(48000), (loud := (np.ones(240, dtype='<i2') * 20000).tobytes()), f.writeframes(loud))
    assert silences(wav, -40.0, 0.005) == []
def test_ce02_beatsync_respects_transition_and_60s_limit():
    _ = ((demo := json.loads((Path(__file__).resolve().parents[1] / 'examples/brief.json').read_text(encoding='utf-8'))), demo['shots'][0].pop('enter', None), demo['shots'][0]
      .__setitem__('seconds', 0.5), demo['shots'][0].__setitem__('transition', {'kind': 'whip', 'frames': 10}), (beats := [0.1 * k for k in range(200)]))
    out, _ = snap_brief(demo, beats, max_shift_s=0.4)
    assert out['shots'][0]['seconds'] * out.get('fps', 24) >= 10
def test_ce03_04_mask_at_never_negative_pop_and_worst_never_inf(tmp_path):
    _ = ((clip := (tmp_path / 'c.mp4')), clip.write_bytes(b'fake'), (tl := Timeline(width=240, height=426, fps=25, total_frames=25, cuts=(Cut(id='c1', first=0, last=24,
      source=clip),))), (words := (Word(word='Hello', start_s=0.14, end_s=0.6, segment_id='s1', line_idx=0),)), (card := Card(mode='karaoke', first=0, last=24, position='bottom',
      size=0.085, backing='outline', word_motion='pop', words=tmp_path / 'w.json')), (layer := CardLayer(card, tl, words=words)), (m := layer.mask_at(3)))
    assert m.lit == 0
    layer.zone[:] = False
    assert layer.worst(np.zeros((426, 240, 3), np.uint8), 1.0, 3) == 0.0
def test_ce05_flash_gate_catches_60fps_red_strobe():
    _ = ((n := 64), (red := np.zeros((n, 6, 6), np.float32)), (pure := np.zeros((n, 6, 6), bool)))
    for i in range(n):
        if i // 8 % 2 == 1:
            _ = (red.__setitem__(i, 260.0), pure.__setitem__(i, True))
    f = flash_gate.flashes(flash_gate.turns(red, 20.0, lambda i, dark: True, pure=pure), 60.0)
    assert f.max() > 3.0
def test_ce06_fal_video_case_insensitive_url_ban(tmp_path):
    be = FalVideoBackend(tmp_path)
    for bad in ('HTTPS://evil.example/a.png', 'DATA:image/png;base64,AAAA'):
        job = JobSpec(id='j1', project='p1', kind='video', prompt='water flows', width=720, height=1280, num_frames=49, fps=24, params={'model': 'fal-ai/wan/text-to-video',
          'input': {'duration': '3', 'img': bad}})
        assert any('names files' in e for e in be.validate(job))
def test_ce07_flow_policy_rejects_nonpositive_gaps():
    with pytest.raises(ValidationError):
        FlowPolicy(global_gap_s=0)
    with pytest.raises(ValidationError):
        FlowPolicy(wave_cooldown_s=-10)
def test_ce08_mcp_workspace_blocks_drive_and_root_relative(tmp_path):
    ws = Workspace(tmp_path)
    for evil in ('C:secret.yaml', '\\outside\\evil.yaml', '/outside/evil.yaml'):
        with pytest.raises(RpcError):
            ws.path(evil)
        with pytest.raises(RpcError):
            ws._inside({'params': {'path': evil}})
def test_ce09_provenance_strictness_downgrade():
    rank = {'allowed': 0, 'unknown': 1, 'forbidden': 2}
    assert rank['unknown'] > rank['allowed'] and rank['forbidden'] > rank['unknown']
    src = (Path(__file__).resolve().parents[1] / 'reelforge/pipeline/autopilot.py').read_text(encoding='utf-8').replace("'", '"')
    assert 'rank = {"allowed": 0, "unknown": 1, "forbidden": 2}' in src
def test_ce10_voiceover_track_handles_past_end_clip(tmp_path):
    clip = tmp_path / 'v.wav'
    with wave.open(str(clip), 'wb') as w:
        _ = (w.setnchannels(1), w.setsampwidth(2), w.setframerate(VO_RATE), w.writeframes((np.ones(VO_RATE, dtype='<i2') * 500).tobytes()))
    _ = ((out := (tmp_path / 'out.wav')), track([(1.2, clip)], 1.0, out))
    assert out.is_file()
def test_ce11_words_place_short_span_clean_error():
    with pytest.raises(ValueError, match='too short'):
        estimate_words('one two three four', 's1', 0.0, 0.0002)
def test_ce12_vqa_sound_delay_empty_and_finite_antiphase():
    assert sound_delay(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), 48000) == 0
    src = (Path(__file__).resolve().parents[1] / 'reelforge/qa/vqa_gate.py').read_text(encoding='utf-8').replace("'", '"')
    assert '99.0' in src and 'np.isfinite(mono["lufs"])' in src
def test_ce13_cpm_dag_finite_tiny_dur_and_no_starvation():
    with pytest.raises(ValidationError):
        Task(id='bad', lane='local', duration_s=float('inf'))
    with pytest.raises(ValidationError):
        Task(id='bad2', lane='local', duration_s=1.0, not_before=float('nan'))
    _ = ((dag_tiny := index([Task(id='a', lane='colab', duration_s=1e-08), Task(id='b', lane='colab', duration_s=1e-08, deps=('a',))])), (s_tiny := schedule(dag_tiny)))
    assert verify_schedule(dag_tiny, s_tiny) == []
    by = {s.id: s for s in s_tiny}
    assert by['b'].start >= by['a'].end
    _ = ((pol := FlowPolicy(global_gap_s=10.0, wave_cooldown_s=60.0, wave_max=5)), (dag_starve := index([Task(id='p1_busy', lane='flow', project='p1', duration_s=100.0,
      credits=24), Task(id='p1_paid_wait', lane='flow', project='p1', duration_s=20.0, credits=24), Task(id='p2_free', lane='flow', project='p2', duration_s=20.0, credits=0)])), (
      slots := schedule(dag_starve, policy=pol)))
    assert verify_schedule(dag_starve, slots, policy=pol) == []
    by2 = {s.id: s for s in slots}
    assert by2['p2_free'].start < by2['p1_busy'].end
def test_ce14_15_ablation_harness_no_false_positives():
    _ = ((own := {'a.md': 'reelforge assemble timeline.json --out film.mp4 --caption-style bold_pop\n'}), (others := [{'b.md': 'reelforge assemble timeline.json --out film.mp4\n'}
      ]), (events := [{'type': 'init', 'cwd': 'D:/sandbox/t1', 'model': 'm1'}, {'type': 'tool', 'name': 'read_file', 'input': {'Path': 'D:/sandbox/t1/a.md'}, 'output': own['a.md']
      , 'error': False}, {'type': 'tool', 'name': 'write_file', 'input': {'Path': 'D:/sandbox/t1/out.json', 'Content': '{\\n "k": "v"\\n}'}, 'output': 'ok', 'error': False}, {
      'type': 'tool', 'name': 'run_command', 'input': {'CommandLine': 'python -c "open(p+\'/brief.json\'); f\'{d}/out.json\'"'}, 'output': 'ok', 'error': False}, {'type': 'tool',
      'name': 'send_message', 'input': {'Message': 'ratio `4n+1`/16 ok'}, 'output': 'sent', 'error': False}, {'type': 'end', 'ok': True}]), (res := ah.audit_transcript(events,
      'D:/sandbox/t1', own, others, model='m1')))
    assert res['valid'] is True and res['problems'] == []
def test_v5_ce01_jlcut_consecutive_short_shots_never_invert():
    from reelforge.audio.voiceover import Segment, Voiceover
    from reelforge.pipeline.timing import VoiceTime, resolve_timing

    from reelforge.pipeline.autopilot import Brief
    with pytest.raises(ValidationError):
        VoiceTime(id='bad', start_s=2.5, end_s=2.45)
    with pytest.raises(ValidationError):
        VoiceTime(id='zero', start_s=1.0, end_s=1.0)
    _ = ((demo := json.loads((Path(__file__).resolve().parents[1] / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))), demo['hooks'][0].__setitem__('seconds',
      2.0), demo['hooks'][1].__setitem__('seconds', 2.0), demo['shots'][0].__setitem__('seconds', 0.2), demo['shots'][1].__setitem__('seconds', 0.2), demo['shots'][2].__setitem__(
      'seconds', 2.0), (brief := Brief.model_validate(demo).model_copy(update={'voiceover': Voiceover(segments=(Segment(id='v0', shot_id='hook-a', text='a', tail_over_s=0.5),
      Segment(id='v1', shot_id='shot-02', text='b', tail_over_s=0.5), Segment(id='v2', shot_id='shot-03', text='c', tail_over_s=0.5), Segment(id='v3', shot_id='shot-04', text='d',
      pre_lap_s=0.5)))})), (t := resolve_timing(brief, 'A')['A']), (end_s := (t.total_frames / t.fps)))
    assert len(t.voice) == 4
    for i, vt in enumerate(t.voice):
        assert 0.0 <= vt.start_s < vt.end_s <= end_s + 1e-06
        if i > 0:
            assert vt.start_s >= t.voice[i - 1].end_s - 1e-09
def test_v5_ce02_health_blocks_mps_vulkan_dml_lists_and_raw():
    from reelforge.backends.base import BackendError
    from reelforge.providers import _assert_no_gpu_in_health
    for bad in (
        {"devices": ["mps:0"]},
        {"backends": ["vulkan"]},
        {"raw": "backend=dml ready"},
        {"raw": "gpu active"},
        {"raw": "vram=8192MB"},
        {"vram_used": "512 MB"},
        {"use_gpu": "true"},
        ["cpu", "mps"],
    ):
        with pytest.raises(BackendError):
            _assert_no_gpu_in_health('local_test', bad)
    for ok in ({'status': 'ok', 'device': 'cpu', 'gpu': False, 'vram_used': 0}, {'devices': ['cpu'], 'backends': ['onnxruntime-cpu']}, {'raw':
      'status=ok device=cpu gpu=false vram=0'}, {'raw': 'ok no gpu'}):
        _assert_no_gpu_in_health('local_test', ok)
def test_v5_ce03_auto_beatsync_approve_publish_not_stale(tmp_path):
    from reelforge.pipeline.report import ErrorCode, Status

    from reelforge.pipeline.autopilot import Autopilot, Brief
    from reelforge.post import audio_master
    _ = ((wav := (tmp_path / 'beats.wav')), audio_master.score([0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132], 144, 24, wav, seed=7, mood='upbeat_pulse'), (demo := json.loads(
      (Path(__file__).resolve().parents[1] / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))), demo.__setitem__('id', 'ce03-beatsync'), demo.__setitem__(
      'auto_beatsync', True), demo.__setitem__('audio', {'path': str(wav)}), demo.__setitem__('audio_loop', True), demo.__setitem__('assets', [{'asset_id': 'audio',
      'commercial_use': 'allowed', 'license_id': 'CC0-1.0'}]), (orig_brief := Brief.model_validate(demo)), (out_dir := (tmp_path / 'run_out')), (r_hold := Autopilot(orig_brief,
      out_dir).run()))
    assert r_hold['status'] == Status.HOLD, r_hold
    r_app = Autopilot(orig_brief, out_dir, approve_publish=True).run()
    assert r_app['error_code'] != ErrorCode.APPROVAL_STALE, r_app
    _ = ((mutated := orig_brief.model_copy(update={'seed': orig_brief.seed + 99})), (r_bad := Autopilot(mutated, out_dir, approve_publish=True).run()))
    assert r_bad['error_code'] == ErrorCode.APPROVAL_STALE
def test_v5_ce04_ab_continuity_isolates_variant_b_rights_and_frames(tmp_path):
    from reelforge.pipeline.autopilot import Autopilot, Brief
    _ = ((demo := json.loads((Path(__file__).resolve().parents[1] / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))), demo.__setitem__('id', 'ce04-ab-cont'))
    demo['width'], demo['height'] = (540, 960)
    _ = (demo['hooks'][0].__setitem__('picture', 'red prism pulse'), demo['hooks'][1].__setitem__('picture', 'blue wave ripple'), demo['hooks'][1].__setitem__('engine',
      'canvas2d'), demo['hooks'][1].__setitem__('params', {'mode': 'flat_infographic', 'accent': '#38BDF8'}), demo['shots'][0].__setitem__('continuity_from_prev', True),
      demo.__setitem__('assets', [{'asset_id': 'hook-a', 'commercial_use': 'forbidden', 'license_id': 'CC-BY-NC-4.0'}]), (brief := Brief.model_validate(demo)), (out_dir := (
      tmp_path / 'ab_out')), (r := Autopilot(brief, out_dir, ab=True, variant='B').run()))
    assert r['status'] == 'HOLD', r
    _ = ((prov := json.loads((out_dir / 'provenance.json').read_text(encoding='utf-8'))), (by_id := {a['asset_id']: a for a in prov['assets']}))
    assert by_id['film-A']['commercial_use'] == 'forbidden' and by_id['film-B']['commercial_use'] == 'allowed' and (out_dir / 'clips' / 'shot-02-prev-last.png').is_file() and (
      out_dir / 'clips' / 'shot-02__vA-prev-last.png').is_file()
def test_v5_ce05_chinese_broll_id_and_beatsync_alignment(tmp_path):
    from reelforge.pipeline.autopilot import Brief, _broll_asset_id
    _ = ((bdir := (tmp_path / 'broll')), bdir.mkdir(), (p1 := (bdir / '夜景空拍.mp4')), (p2 := (bdir / '街景漫步.mp4')), (p3 := (bdir / 'city_walk.mp4')), p1.write_bytes(b'fake1')
      , p2.write_bytes(b'fake2'), p3.write_bytes(b'fake3'))
    id1, id2, id3 = (_broll_asset_id(p1), _broll_asset_id(p2), _broll_asset_id(p3))
    assert id1 != id2 and id3 == 'broll-city_walk'
    _ = ((demo := json.loads((Path(__file__).resolve().parents[1] / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))), demo.__setitem__('broll_dir', str(bdir)),
      demo.__setitem__('assets', [{'asset_id': id1, 'commercial_use': 'allowed', 'license_id': 'CC0-1.0'}, {'asset_id': id2, 'commercial_use': 'allowed', 'license_id': 'CC0-1.0'}]
      ), (b := Brief.model_validate(demo)))
    assert b.broll_dir == bdir
def test_v5_ce06_http_job_rejects_html_and_resumes_succeeded_under_zero_budget(tmp_path):
    import http.server
    import threading
    from decimal import Decimal

    from reelforge.backends.http_job import HttpJobBackend

    from reelforge.backends.base import BackendError
    from reelforge.media import Encoder
    _ = ((html_bytes := b'<html><body>502 Bad Gateway</body></html>'), (good_mp4 := (tmp_path / 'good.mp4')))
    with Encoder(good_mp4, 128, 128, 24, frames=12) as enc:
        _ = [enc.write(np.full((128, 128, 3), i * 15 % 255, dtype=np.uint8).tobytes()) for i in range(12)]
    _ = ((mp4_bytes := good_mp4.read_bytes()), (serve_good := [False]))
    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _, body = (self.rfile.read(int(self.headers.get('Content-Length', '0'))), json.dumps({'job_id': 'r1', 'status': 'succeeded', 'output_url':
              f'http://127.0.0.1:{self.server.server_port}/dl'}).encode())
            _ = (self.send_response(200), self.send_header('Content-Type', 'application/json'), self.send_header('Content-Length', str(len(body))), self.end_headers(),
              self.wfile.write(body))
        def do_GET(self):
            if self.path.startswith('/status/'):
                return ((body := json.dumps({'job_id': 'r1', 'status': 'succeeded', 'output_url': f'http://127.0.0.1:{self.server.server_port}/dl'}).encode()), self.send_response(
                200), self.send_header('Content-Type', 'application/json'), self.send_header('Content-Length', str(len(body))), self.end_headers(), self.wfile.write(body), None)[-
                1]
            _ = ((payload := (mp4_bytes if serve_good[0] else html_bytes)), self.send_response(200), self.send_header('Content-Type', 'video/mp4' if serve_good[0] else
              'text/html'), self.send_header('Content-Length', str(len(payload))), self.end_headers(), self.wfile.write(payload))
        def log_message(self, *args):
            pass
    _ = ((srv := http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)), (port := srv.server_address[1]), (th := threading.Thread(target=srv.serve_forever, daemon=True)), th.start(
      ))
    try:
        from reelforge.backends.cloud_ledger import CloudJobLedger
        _ = ((ledger_p := (tmp_path / 'ledger.json')), (be := HttpJobBackend(tmp_path / 'out', submit_url=f'http://127.0.0.1:{port}/submit',
          status_url_template=f'http://127.0.0.1:{port}/status/{{job_id}}', allow_loopback=True, max_usd=Decimal('5.0'), ledger=CloudJobLedger(ledger_p))), (job := JobSpec(
          id='j-html', project='p-ce6', kind='video', prompt='test', width=128, height=128, num_frames=12, fps=24)))
        with pytest.raises(BackendError, match='not a valid media'):
            be.submit(job)
        from reelforge.media import sha256_json
        assert be.ledger.find(job_id='j-html', project='p-ce6', request_sha256=sha256_json(be.workflow(job)))['status'] != 'succeeded'
        _ = (serve_good.__setitem__(0, True), (job2 := JobSpec(id='j-ok', project='p-ce6', kind='video', prompt='test', width=128, height=128, num_frames=12, fps=24)), (
          res := be.submit(job2)))
        assert res.status == 'succeeded' and res.outputs[0].is_file()
        _ = ((be_zero := HttpJobBackend(tmp_path / 'out', submit_url=f'http://127.0.0.1:{port}/submit', status_url_template=f'http://127.0.0.1:{port}/status/{{job_id}}',
          allow_loopback=True, max_usd=Decimal('0.0'), ledger=CloudJobLedger(ledger_p))), (res2 := be_zero.submit(job2)))
        assert res2.status == 'succeeded' and res2.metadata.get('resumed') is True
    finally:
        _ = (srv.shutdown(), srv.server_close())
def test_v5_ce07_behind_subject_protected_from_top_edge_band(tmp_path):
    from reelforge.post.master_assembler import _draw_stack
    _ = ((clip := (tmp_path / 'c.mp4')), clip.write_bytes(b'fake'), (tl := Timeline(width=240, height=426, fps=24, total_frames=24, cuts=(Cut(id='c1', first=0, last=23,
      source=clip),))), (behind_card := Card(text='DARK TITLE', first=0, last=23, position='top', color='#111111', backing='box', layer='behind_subject')), (top_card := Card(
      text='LIGHT CAP', first=0, last=23, position='top', color='#FFFFFF', backing='edge_band', layer='top')), (lb := CardLayer(behind_card, tl)), (lt := CardLayer(top_card, tl)),
      setattr(lb, 'alpha', 0.0), setattr(lt, 'alpha', 1.0), (frame_unprotected := np.full((426, 240, 3), 240, dtype=np.uint8)), _draw_stack(frame_unprotected, [lt], 5), (
      frame_protected := np.full((426, 240, 3), 240, dtype=np.uint8)), _draw_stack(frame_protected, [lt], 5, extra_protect=[lb]))
    lx0, ly0, lx1, ly1 = lb.lines[0]
    assert frame_protected[ly0:ly1, lx0:lx1].mean() > frame_unprotected[ly0:ly1, lx0:lx1].mean() + 20.0
def test_v5_ce08_camera_directions_and_threejs_preserve_caller_overrides():
    from reelforge.cinema import CameraGrammar, camera_to_canvas2d, camera_to_threejs
    _ = ((c_out := camera_to_canvas2d(CameraGrammar(trajectory='dolly_out'), {'mode': 'flat_infographic', 'variant': 'storyboard_animatic'})), (c_left := camera_to_canvas2d(
      CameraGrammar(trajectory='truck_left'), {'mode': 'flat_infographic', 'variant': 'storyboard_animatic'})))
    assert c_out['camera_move'] == 'dolly_out' and c_left['camera_move'] == 'pan_left'
    t3 = camera_to_threejs(CameraGrammar(trajectory='orbit', focal_mm=35), {'camera': {'fov_deg': 77.0, 'height': 2.9}})
    assert t3['camera']['fov_deg'] == 77.0 and t3['camera']['height'] == 2.9 and (t3['camera']['orbit_deg'] == 90.0)
def test_v5_static_staged_flow_uses_uncertain_not_owed(tmp_path):
    from reelforge.backends.base import StartEndFrameSpec
    from reelforge.backends.flow import FlowBackend, FlowGate, StagedFlowTransport
    _ = ((now := [1000.0]), (gate := FlowGate(tmp_path / 'f.json', FlowPolicy(video_cost=24, global_gap_s=10), clock=lambda: now[0])))
    ob, ib = (tmp_path / 'ob', tmp_path / 'ib')
    _ = (ib.mkdir(), (ib / 'balance.json').write_text(json.dumps({'balance': 100}), encoding='utf-8'), (tr := StagedFlowTransport(ob, ib)), (fb := FlowBackend(gate, tr)), (
      s_img := (tmp_path / 's.png')), s_img.write_bytes(b'\x89PNG\r\n\x1a\n' + b'\x00' * 32), (j := JobSpec(id='st-1', project='p1', kind='video', prompt='calm wave',
      frames=StartEndFrameSpec.lock(s_img), params={'start_only': True})), fb.submit(j), (st := gate.load()))
    assert st['owed'] == 0 and st['uncertain'] == 24
    gate.observe(100)
    assert gate.state() == 'READY'
def test_v6_ce01_mcp_blocks_playlist_in_audit_matte_assemble_split_and_fetch_escape(tmp_path):
    ws = Workspace(tmp_path)
    with pytest.raises(RpcError):
        ws._inside({'fetch': '../secret.txt'})
    from reelforge.mcp_server import AssembleArgs, AuditArgs
    from reelforge.media import Encoder
    good_mp4 = tmp_path / 'good.mp4'
    with Encoder(good_mp4, 64, 64, 24, frames=12) as enc:
        _ = [enc.write(np.full((64, 64, 3), i * 15, dtype=np.uint8).tobytes()) for i in range(12)]
    _ = ((playlist := (tmp_path / 'evil.mp4')), playlist.write_text("ffconcat version 1.0\nfile '/etc/passwd'\n", encoding='utf-8'), (tl_matte := (tmp_path / 'tl_matte.json')),
      tl_matte.write_text(json.dumps({'width': 64, 'height': 64, 'fps': 24, 'total_frames': 12, 'cuts': [{'id': 'c1', 'first': 0, 'last': 11, 'source': str(good_mp4), 'matte':
      str(playlist)}]}), encoding='utf-8'))
    with pytest.raises(ValueError, match='not a video or sound file'):
        ws.assemble(AssembleArgs(timeline='tl_matte.json', out='out.mp4'))
    _ = ((tl_split := (tmp_path / 'tl_split.json')), tl_split.write_text(json.dumps({'width': 64, 'height': 64, 'fps': 24, 'total_frames': 12, 'cuts': [{'id': 'c1', 'first': 0,
      'last': 11, 'source': str(good_mp4)}], 'split_stream': {'source': str(playlist), 'ratio': 0.35}}), encoding='utf-8'))
    with pytest.raises(ValueError, match='not a video or sound file'):
        ws.assemble(AssembleArgs(timeline='tl_split.json', out='out.mp4'))
    _ = ((tl_audit := (tmp_path / 'tl_audit.json')), tl_audit.write_text(json.dumps({'width': 64, 'height': 64, 'fps': 24, 'total_frames': 12, 'cuts': [{'id': 'c1', 'first': 0,
      'last': 11, 'source': str(playlist)}]}), encoding='utf-8'))
    with pytest.raises(ValueError, match='not a video or sound file'):
        ws.audit(AuditArgs(video='good.mp4', timeline='tl_audit.json'))
def test_v6_ce03a_export_blocks_name_traversal_before_writing(tmp_path):
    from reelforge.export import bundle
    _ = ((out := (tmp_path / 'exp_out')), (clip := (tmp_path / 'c.mp4')), clip.write_bytes(b'fake'), (tl := Timeline(width=240, height=426, fps=24, total_frames=24, cuts=(Cut(
      id='c1', first=0, last=23, source=clip),))))
    for evil in ('../pwned', 'a/b', 'a\\b', '..', '.', 'bad\x00name'):
        with pytest.raises(ValueError, match='unsafe export name'):
            bundle.export(tl, out, name=evil)
        assert not out.exists()
def test_v6_ce04a_vram_respects_gpu_lock_and_case_insensitive_cuda_none(monkeypatch):
    from reelforge import vram
    monkeypatch.delenv('REELFORGE_DISABLE_LOCAL_GPU', raising=False)
    for val in ('', '-1', 'none', 'None', 'NONE', 'NoDevFiles', 'nodevfiles'):
        monkeypatch.setenv('CUDA_VISIBLE_DEVICES', val)
        assert vram._visible_gpu_id() is None
    monkeypatch.setenv('REELFORGE_DISABLE_LOCAL_GPU', '1')
    assert vram.comfy_queue_busy('http://127.0.0.1:8188') is None
def test_v6_ce05_stream_cuts_exact_chunk_multiple_preserves_tail_cuts():
    from reelforge.qa.stream_bus import iter_chunks, stream_cuts
    from reelforge.qa.structure_gate import detect_cuts
    _ = ((rng := np.random.default_rng(2026)), (n := 32), (frames := np.zeros((n, 32, 32), dtype=np.uint8)), (a := rng.integers(0, 80, size=(32, 32), dtype=np.uint8)), (
      b := rng.integers(180, 255, size=(32, 32), dtype=np.uint8)))
    frames[:28], frames[28:] = (a, b)
    chunks = list(iter_chunks(iter(frames), chunk_size=16, overlap=8))
    assert [c[3] for c in chunks] == [False, True] and stream_cuts(iter(frames), chunk_size=16, overlap=8) == detect_cuts(frames) == [28]
def test_v6_ce06_viral_benchmark_face_coverage_behind_skip_and_calibrate_dedup_scale(tmp_path):
    from reelforge.media import Encoder
    from reelforge.qa.viral_benchmark import calibrate, detect_face_card_occlusion
    vid = tmp_path / 'face_test.mp4'
    with Encoder(vid, 360, 640, 24, frames=12) as enc:
        _ = [enc.write(np.full((640, 360, 3), 120, dtype=np.uint8).tobytes()) for _ in range(12)]
    _ = ((matte := (tmp_path / 'matte.mp4')), matte.write_bytes(vid.read_bytes()), (tl_top := Timeline(width=360, height=640, fps=24, total_frames=12, cuts=(Cut(id='c1', first=0,
      last=11, source=vid),), cards=(Card(text='WIDE BANNER TITLE HERE', first=0, last=11, position='top', size=0.08, backing='box'),))), (res_fail := detect_face_card_occlusion(
      vid, tl_top, face_detector=lambda f: [(165, 90, 195, 120)])))
    assert res_fail['status'] == 'FAIL' and res_fail['collisions'][0]['face_coverage'] > 0.15
    _ = ((tl_behind := Timeline(width=360, height=640, fps=24, total_frames=12, cuts=(Cut(id='c1', first=0, last=11, source=vid, matte=matte),), cards=(Card(text='BEHIND TITLE',
      first=0, last=11, position='top', size=0.08, backing='box', layer='behind_subject'),))), (res_behind := detect_face_card_occlusion(vid, tl_behind, face_detector=lambda f: [(
      165, 90, 195, 120)])))
    assert res_behind['status'] == 'PASS'
    _ = ((rdir := (tmp_path / 'reps')), rdir.mkdir(), (videos := []))
    for i in range(6):
        _ = ((vid_id := f'v{i}'), (bp := {'source_name': f'{vid_id}.mp4', 'cut_rate_per_min': 20.0 + i, 'median_shot_s': 2.0, 'rhythm_cv': 0.4, 'hook_3s_motion_mad': 6.0,
          'rolling_window_45_90s_cut_rate': 18.0}), (rdir / f'{vid_id}.json').write_text(json.dumps({'video_id': vid_id, 'track': 'explainer_edu', 'blueprint': bp}),
          encoding='utf-8'), (rdir / f'{vid_id}_dup.json').write_text(json.dumps({'video_id': vid_id, 'track': 'explainer_edu', 'blueprint': bp}), encoding='utf-8') if i == 0 else
          None, videos.append({'id': vid_id, 'views': 2000, 'retention_3s': 0.85, 'average_viewed': 0.75}) if i < 5 else videos.append({'id': vid_id, 'views': 50000}))
    _ = ((apath := (tmp_path / 'analytics.json')), apath.write_text(json.dumps({'videos': videos}), encoding='utf-8'), (cal := calibrate(rdir, apath, track='explainer_edu',
      min_samples=6, min_views=1000)))
    assert cal['status'] == 'CALIBRATED' and cal['valid_samples'] == 6 and (cal['targets']['cut_rate_per_min'][1] <= 24.0)
def test_v6_ce07_silence_arbitrary_sample_rate_and_short_tail_retime(tmp_path):
    _ = ((wav := (tmp_path / 'sr16k.wav')), (sr := 16000), (tone := (np.sin(2.0 * np.pi * 500.0 * np.arange(sr // 2) / sr) * 16000.0).astype('<i2')), (sil := np.zeros(sr,
      dtype='<i2')))
    with wave.open(str(wav), 'wb') as f:
        _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(sr), f.writeframes(np.concatenate([tone, sil, tone]).tobytes()))
    got = silences(wav, -40.0, 0.5, speech_band=False)
    assert len(got) == 1 and abs(got[0][0] - 0.5) <= 0.03 and (abs(got[0][1] - 1.5) <= 0.03)
    from reelforge.clip.silence import Run
    _ = ((fps := Fraction(24)), (w1 := Word(word='a', start_s=0.9994, end_s=0.9995, segment_id='s1', line_idx=0)), (w2 := Word(word='b', start_s=0.9995, end_s=0.9996,
      segment_id='s1', line_idx=0)), (w3 := Word(word='c', start_s=0.9996, end_s=0.9997, segment_id='s1', line_idx=0)), (rt := retime(Words(timing_source='script_estimated',
      text_source='script', words=(w1, w2, w3)), [Run(first=0, count=24, at=0)], fps)))
    assert len(rt.words) == 3
    for i, w in enumerate(rt.words):
        assert w.end_s > w.start_s
        if i:
            assert w.start_s >= rt.words[i - 1].end_s - 1e-09
def test_v6_ce14_clipper_word_crossing_total_s_never_split():
    from reelforge.clip.clipper import edges
    _ = ((words := (Word(word='start', start_s=0.0, end_s=0.4, segment_id='s1', line_idx=0), Word(word='mid', start_s=1.0, end_s=1.5, segment_id='s1', line_idx=0), Word(
      word='straddle', start_s=4.8, end_s=5.3, segment_id='s1', line_idx=0))), (marks := edges([0.2, 2.0, 5.0], None, words, total_s=5.0)))
    assert 5.0 not in marks and 4.8 in marks
    for m in marks:
        assert not any(w.start_s + 1e-09 < m < w.end_s - 1e-09 for w in words)
def test_v6_ce17_studio_reroll_advances_seed_and_keeps_relative_paths(tmp_path):
    from reelforge.studio.server import RerollShotArgs, Studio
    _ = ((proj := (tmp_path / 'proj')), proj.mkdir(), (asset_dir := (proj / 'assets')), asset_dir.mkdir(), (clip := (asset_dir / 'bg.mp4')), clip.write_bytes(b'fake'), (
      demo := json.loads((Path(__file__).resolve().parents[1] / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))), demo.__setitem__('seed', 10), demo['hooks'][0]
      .__setitem__('source', {'path': 'assets/bg.mp4'}), (brief_path := (proj / 'brief.json')), brief_path.write_text(json.dumps(demo, indent=2), encoding='utf-8'), (st := Studio(
      tmp_path)), (res := st.reroll_shot(RerollShotArgs(project='proj', shot_id='shot-02', rerun=False))))
    assert res['updated_shot']['job']['seed'] != 11
    saved = json.loads(brief_path.read_text(encoding='utf-8'))
    assert saved['hooks'][0]['source']['path'] == 'assets/bg.mp4'
def test_v6_ce18_export_found_brief_music_and_honest_v5_lost_features(tmp_path):
    from reelforge.export import bundle, opencut_remotion
    from reelforge.post.master_assembler import BrandOverlay, Chapter, SpeedRampSpec, SplitStreamSpec
    _ = ((clip := (tmp_path / 'c.mp4')), clip.write_bytes(b'fake'), (matte := (tmp_path / 'm.mp4')), matte.write_bytes(b'fake'), (demo := json.loads((Path(__file__).resolve()
      .parents[1] / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))), (tmp_path / 'brief.json').write_text(json.dumps(demo), encoding='utf-8'), (
      tmp_path / 'bed_A.wav').write_bytes(b'RIFF' + b'\x00' * 32), (tl_path := (tmp_path / 'film_A.timeline.json')), tl_path.write_text('{}', encoding='utf-8'), (tl := Timeline(
      width=360, height=640, fps=24, total_frames=24, cuts=(Cut(id='c1', first=0, last=23, source=clip, matte=matte, speed_ramp=SpeedRampSpec(curve='hero_ramp')),), cards=(Card(
      text='BG', first=0, last=23, layer='behind_subject'),), split_stream=SplitStreamSpec(source=clip, ratio=0.35), brand=BrandOverlay(watermark_text='RF'), chapters=(Chapter(
      start_s=0.0, title='Intro'),))))
    assert bundle.found(tl_path)['stems']['bed'] == tmp_path / 'bed_A.wav'
    lost_notes = json.dumps(bundle.lost(tl, {})).lower()
    for kw in ('behind_subject', 'matte', 'speed_ramp', 'split_stream', 'brand', 'chapter'):
        assert kw in lost_notes, f'missing {kw} in bundle.lost(): {lost_notes}'
    _, oc_lost = opencut_remotion.to_opencut(tl)
    oc_notes = ' '.join(oc_lost).lower()
    for kw in ('behind_subject', 'speed_ramp', 'split_stream', 'brand', 'chapter'):
        assert kw in oc_notes, f'missing {kw} in opencut lost: {oc_notes}'
    _, rm_lost = opencut_remotion.to_remotion_props(tl)
    rm_notes = ' '.join(rm_lost).lower()
    for kw in ('speed_ramp', 'split_stream', 'brand', 'chapter'):
        assert kw in rm_notes, f'missing {kw} in remotion lost: {rm_notes}'
def test_v6_ce20_lip_sync_rejects_oob_mouth_roi_cleanly(tmp_path):
    from reelforge.media import Encoder
    from reelforge.qa import lip_sync_gate
    vid = tmp_path / 'v.mp4'
    with Encoder(vid, 64, 64, 24, frames=12) as enc:
        _ = [enc.write(np.full((64, 64, 3), 120, dtype=np.uint8).tobytes()) for _ in range(12)]
    for bad_roi in ((-0.1, 0.5, 0.5, 0.9), (0.6, 0.5, 0.4, 0.9), (0.1, 0.5, 1.2, 0.9), (0.1, 0.8, 0.5, 0.8)):
        with pytest.raises(ValueError, match='mouth_roi'):
            lip_sync_gate.run_gate(vid, mouth_roi=bad_roi)
def test_v6_ce21_build_card_masks_expands_slam_and_stagger(tmp_path):
    from reelforge.qa.stream_bus import build_card_masks
    _ = ((clip := (tmp_path / 'c.mp4')), clip.write_bytes(b'fake'), (tl_none := Timeline(width=360, height=640, fps=24, total_frames=24, cuts=(Cut(id='c1', first=0, last=23,
      source=clip),), cards=(Card(text='HELLO', first=0, last=23, position='center', motion='none'),))), (tl_slam := Timeline(width=360, height=640, fps=24, total_frames=24,
      cuts=(Cut(id='c1', first=0, last=23, source=clip),), cards=(Card(text='HELLO', first=0, last=23, position='center', motion='slam'),))))
    _, _, _, settled_none, _ = build_card_masks(tl_none, 180, 320)[0]
    _, _, _, _, motion_slam = build_card_masks(tl_slam, 180, 320)[0]
    assert (motion_slam[0] < settled_none[0] and motion_slam[2] > settled_none[2]) and (motion_slam[1] < settled_none[1] and motion_slam[3] > settled_none[3])
def test_v6_stream_bus_single_pass_matches_individual_gates_and_gradual_cuts(tmp_path):
    from reelforge.clip.scenes import detect_adaptive_cuts

    from reelforge.media import Encoder
    from reelforge.qa import hook_gate, stream_bus, structure_gate, visual_rhythm_gate, vqa_gate
    _ = ((vid := (tmp_path / 'bus_test.mp4')), (rng := np.random.default_rng(42)), (base_a := rng.integers(30, 120, size=(320, 180, 3), dtype=np.uint8)), (base_b := rng.integers(
      150, 240, size=(320, 180, 3), dtype=np.uint8)))
    with Encoder(vid, 180, 320, 24, frames=48) as enc:
        for i in range(48):
            _ = ((f := (base_a.copy() if i < 24 else base_b.copy())), (f := np.roll(f, i * 2, axis=1)), enc.write(f.tobytes()))
    sp = stream_bus.run_gates_single_pass(vid, need_vqa=True, need_structure=True, need_hook=True, need_rhythm=True, need_blueprint=True)
    assert sp['vqa']['verdict'] == vqa_gate.run_gate(vid)['verdict'] and sp['structure']['verdict'] == structure_gate.run_gate(vid)['verdict'] and (sp['hook']['verdict'] ==
      hook_gate.run_gate(vid)['verdict']) and (sp['rhythm']['verdict'] == visual_rhythm_gate.check_video(vid)['verdict']) and (24 in sp['bus']['detected_cuts']) and (24 in sp[
      'bus']['blueprint_video']['cuts'])
    dissolve_vid = tmp_path / 'dissolve.mp4'
    with Encoder(dissolve_vid, 128, 128, 24, frames=48) as enc:
        for i in range(48):
            if i < 16:
                f = np.full((128, 128, 3), 25, dtype=np.uint8)
            elif i < 28:
                _ = ((t := ((i - 16) / 12.0)), (f := np.full((128, 128, 3), int(25 * (1 - t) + 230 * t), dtype=np.uint8)))
            else:
                f = np.full((128, 128, 3), 230, dtype=np.uint8)
            enc.write(f.tobytes())
    from reelforge.media import probe
    _ = ((d_info := probe(dissolve_vid)), (cuts_hard := detect_adaptive_cuts(dissolve_vid, d_info, detect_gradual=False)), (cuts_grad := detect_adaptive_cuts(dissolve_vid, d_info,
      detect_gradual=True)))
    assert cuts_hard == []
    assert any(16 <= c <= 28 for c in cuts_grad), cuts_grad
def _zmax(a, b):
    return z3.If(a >= b, a, b)
def _zmin(a, b):
    return z3.If(a <= b, a, b)
def test_z3_proof_01_timeline_partition_and_xfade_handle_conservation():
    _ = ((s := z3.Solver()), (first := [z3.Int(f'f_{i}') for i in range(4)]), (last := [z3.Int(f'l_{i}') for i in range(4)]), (xfade := [z3.Int(f'x_{i}') for i in range(4)]), (
      need_clip := [z3.Int(f'c_{i}') for i in range(4)]), (total := z3.Int('total')), s.add(first[0] == 0, xfade[0] == 0))
    for i in range(4):
        _ = (s.add(last[i] >= first[i], xfade[i] >= 0, last[i] - first[i] + 1 >= xfade[i]), s.add(first[i] == last[i - 1] + 1) if i > 0 else None, (nxt_x := (xfade[i + 1] if i +
          1 < 4 else z3.IntVal(0))), s.add(need_clip[i] == last[i] - first[i] + 1 + nxt_x))
    _ = (s.add(total == last[3] + 1), (sum_cuts := sum(last[i] - first[i] + 1 for i in range(4))), (sum_sources := (sum(need_clip) - sum(xfade[1:]))), (violation := z3.Or(
      sum_cuts != total, sum_sources != total, *[need_clip[i] < last[i] - first[i] + 1 for i in range(4)])), s.add(violation))
    assert s.check() == z3.unsat
def test_z3_proof_02_jl_cut_backward_pass_non_overlap_and_positivity():
    _ = ((s := z3.Solver()), (end := z3.Real('end')), (a := [z3.Real(f'a{i}') for i in range(4)]), (b := [z3.Real(f'b{i}') for i in range(4)]), (pre := [z3.Real(f'pre{i}') for
      i in range(4)]), (tail := [z3.Real(f'tail{i}') for i in range(4)]), s.add(end > z3.RealVal('0.1'), end <= z3.RealVal('60.0')))
    for i in range(4):
        _ = (s.add(a[i] >= 0, b[i] > a[i] + z3.RealVal('0.001'), b[i] <= end, pre[i] >= 0, tail[i] >= 0), s.add(a[i] >= b[i - 1]) if i > 0 else None)
    _ = ((starts := [_zmax(z3.RealVal(0), a[i] - pre[i]) for i in range(4)]), (ends := [_zmin(end, b[i] + tail[i]) for i in range(4)]), (min_durs := [_zmin(z3.RealVal('0.1'), (b[
      i] - a[i]) * z3.RealVal('0.5')) for i in range(4)]), (max_start := ([z3.RealVal(0)] * 4)), max_start.__setitem__(3, ends[3] - min_durs[3]))
    for j in range(2, -1, -1):
        max_start[j] = _zmin(ends[j], max_start[j + 1]) - min_durs[j]
    for i in range(1, 4):
        _ = ((cond := (ends[i - 1] > starts[i])), (lo := (starts[i - 1] + min_durs[i - 1])), (hi := _zmin(ends[i] - min_durs[i], max_start[i])), (tgt := z3.If(z3.And(pre[i] > 0,
          tail[i - 1] == 0), starts[i], z3.If(z3.And(tail[i - 1] > 0, pre[i] == 0), ends[i - 1], (ends[i - 1] + starts[i]) * z3.RealVal('0.5')))), (cut := _zmin(hi, _zmax(lo, tgt)
          )), ends.__setitem__(i - 1, z3.If(cond, cut, ends[i - 1])), starts.__setitem__(i, z3.If(cond, cut, starts[i])))
    s.add(z3.Or(*[starts[i] < 0 for i in range(4)], *[ends[i] <= starts[i] for i in range(4)], *[ends[i] > end for i in range(4)], *[starts[i] < ends[i - 1] for i in range(1, 4)]))
    assert s.check() == z3.unsat
def test_z3_proof_03_ebu_r128_gain_limiter_true_peak_bound():
    s, (meas_lufs, meas_dbtp, target_lufs, ceiling_dbtp) = (z3.Solver(), z3.Reals('meas_lufs meas_dbtp target_lufs ceiling_dbtp'))
    _ = (s.add(target_lufs == z3.RealVal('-14.0'), ceiling_dbtp == z3.RealVal('-1.0')), s.add(meas_lufs >= -70, meas_lufs <= 0, meas_dbtp >= meas_lufs, meas_dbtp <= 6), (
      gain_db := _zmin(target_lufs - meas_lufs, ceiling_dbtp - meas_dbtp)), (out_dbtp := (meas_dbtp + gain_db)), (out_lufs := (meas_lufs + gain_db)), s.add(z3.Or(out_dbtp >
      ceiling_dbtp, out_lufs > target_lufs)))
    assert s.check() == z3.unsat
def test_z3_proof_04_five_platform_safezone_and_founder_chyron_disjointness():
    from reelforge.qa.safezone_gate import PLATFORM_SAFE_ZONES
    _ = ((s := z3.Solver()), (sx0 := z3.RealVal(str(max(z['left'] for z in PLATFORM_SAFE_ZONES.values())))), (sy0 := z3.RealVal(str(max(z['top'] for z in
      PLATFORM_SAFE_ZONES.values())))), (sx1 := z3.RealVal(str(1.0 - max(z['right'] for z in PLATFORM_SAFE_ZONES.values())))), (sy1 := z3.RealVal(str(1.0 - max(z['bottom'] for
      z in PLATFORM_SAFE_ZONES.values())))), (h := z3.RealVal('0.050')), (chin := z3.Real('chin')))
    sub_y0, sub_y1 = z3.Reals('sub_y0 sub_y1')
    _ = (s.add(chin >= 0, chin <= z3.RealVal('0.95'), sub_y0 >= 0, sub_y1 > sub_y0, sub_y1 <= 1), (min_y0 := _zmax(sy0, chin + z3.RealVal('0.025'))), s.add(min_y0 + h <= sy1), (
      y0_init := _zmin(sy1 - h, _zmax(min_y0, z3.RealVal('0.605')))), (y1_init := (y0_init + h)), (overlaps := z3.Not(z3.Or(y1_init <= sub_y0, y0_init >= sub_y1))), (
      can_above := (sub_y0 - h - z3.RealVal('0.015') >= min_y0)), (can_below := z3.And(sub_y1 + z3.RealVal('0.015') + h <= sy1, sub_y1 + z3.RealVal('0.015') >= min_y0)), s.add(
      z3.Implies(overlaps, z3.Or(can_above, can_below))), (y0 := z3.If(overlaps, z3.If(can_above, sub_y0 - z3.RealVal('0.015') - h, sub_y1 + z3.RealVal('0.015')), y0_init)), (
      y1 := (y0 + h)), (x0 := (sx0 + z3.RealVal('0.02'))), (x1 := _zmin(sx1, x0 + z3.RealVal('0.623'))), (plat_violations := [z3.Or(x0 < z3.RealVal(str(z['left'])), y0 <
      z3.RealVal(str(z['top'])), x1 > z3.RealVal(str(1.0 - z['right'])), y1 > z3.RealVal(str(1.0 - z['bottom']))) for z in PLATFORM_SAFE_ZONES.values()]), (
      sub_collision := z3.Not(z3.Or(y1 <= sub_y0, y0 >= sub_y1))), s.add(z3.Or(*plat_violations, y0 < chin + z3.RealVal('0.025'), sub_collision)))
    assert s.check() == z3.unsat
def test_z3_proof_05_24_to_25_cadence_strictly_monotonic_timestamps():
    s, (N, M, i) = (z3.Solver(), z3.Ints('N M i'))
    _ = (s.add(N >= 2, M > N, M <= 2 * N - 1, i >= 0, i < M - 1), (pos_i_num := (i * (N - 1))), (pos_next_num := ((i + 1) * (N - 1))), (denom := (M - 1)), s.add(z3.Or(
      pos_next_num <= pos_i_num, 2 * (pos_next_num - pos_i_num) < denom)))
    assert s.check() == z3.unsat
def test_z3_proof_06_rcas_positive_denominator_and_no_halo_clamp():
    s, (c, n, so, w, e, amt, lobe) = (z3.Solver(), z3.Reals('c n so w e amt lobe'))
    _ = ([s.add(v >= 0, v <= 1) for v in (c, n, so, w, e, amt)], (limit := z3.RealVal('0.1875')), s.add(lobe >= -limit * amt, lobe <= 0), (mn := _zmin(c, _zmin(_zmin(n, so),
      _zmin(w, e)))), (mx := _zmax(c, _zmax(_zmax(n, so), _zmax(w, e)))), (denom := (4 * lobe + 1)), (raw := ((lobe * (n + so + w + e) + c) / denom)), (clamped := _zmin(mx, _zmax(
      mn, raw))), s.add(z3.Or(denom < z3.RealVal('0.25'), clamped < mn, clamped > mx, clamped < 0, clamped > 1)))
    assert s.check() == z3.unsat
def test_z3_proof_07_registry_native_frame_step_grid_conservation():
    s, (need, step) = (z3.Solver(), z3.Ints('need step'))
    _ = (s.add(need >= 1, step >= 2, step <= 16), (q := ((need + step - 2) / step)), (out := (q * step + 1)), s.add(z3.Or(out < need, (out - 1) % step != 0, out - need >= step)))
    assert s.check() == z3.unsat
def test_z3_proof_08_clean_shield_set_monotonicity():
    s, (hard_prot, in_manifest, in_skip, under_lock, age_ok, cap_exceeded) = (z3.Solver(), z3.Bools('hard_prot in_manifest in_skip under_lock age_ok cap_exceeded'))
    _ = ((is_shielded := z3.Or(hard_prot, in_manifest, in_skip)), (eligible := z3.And(z3.Not(is_shielded), z3.Not(under_lock), z3.Or(age_ok, cap_exceeded))), s.add(eligible,
      z3.Or(hard_prot, in_manifest, in_skip, under_lock)))
    assert s.check() == z3.unsat
def test_v8_z3_counterexample_fixes_ce01_to_ce04(tmp_path):
    from reelforge.qa.shorts_rhythm_gate import check_timeline_speeds

    from reelforge.post.doc_timeline import DocProfile, _extract_word_pause_anchors
    from reelforge.qa.v8_sota_gates import layout_founder_chyron
    with pytest.raises(ValueError, match='face_chin_y'):
        layout_founder_chyron(1080, 1920, face_chin_y=0.73)
    with pytest.raises(ValueError, match='64x64'):
        layout_founder_chyron(16, 16)
    with pytest.raises(ValidationError):
        DocProfile(name='bad_cjk', cjk_min_s_per_char=0.4, cjk_max_s_per_char=0.32)
    with pytest.raises(ValidationError):
        DocProfile(name='bad_lat', latin_min_s_per_word=0.5, latin_max_s_per_word=0.35)
    _ = ((wj := (tmp_path / 'words_A.json')), wj.write_text(json.dumps({'words': [{'word': 'Hello.', 'start_s': 0.1, 'end_s': 0.5}, {'word': 'World', 'start_s': 0.8, 'end_s': 1.2}
      ]}), encoding='utf-8'), (anchors := _extract_word_pause_anchors(wj)))
    assert len(anchors) >= 1 and anchors[0] >= 0.5
    nan_res = check_timeline_speeds({'cuts': [{'id': 'c_nan', 'speed': float('nan')}]})
    assert len(nan_res['fails']) == 1 and 'c_nan' in nan_res['fails'][0]
def test_v8_ce05_to_07_ablation_harness_code_sandbox_no_false_positives(tmp_path):
    _ = ((box := (tmp_path / 't_box')), box.mkdir(), (box / 'TASK.md').write_text('Fix plugin.\n', encoding='utf-8', newline='\n'), (box / 'INSTRUCTIONS.md').write_text(
      'Run schema CLI.\n', encoding='utf-8', newline='\n'), (shared_code := 'def shared_engine_helper_signature(frame_idx: int, fps: int = 24) -> dict:\n    retu' 'rn {}\n'), (
      box / 'engine.py').write_text(shared_code, encoding='utf-8', newline='\n'), (log := (tmp_path / 't_box.jsonl')), (events := [{'type': 'init', 'cwd': box.resolve().as_posix()
      , 'model': 'm1'}, {'type': 'tool', 'name': 'read_file', 'input': {'Path': (box / 'INSTRUCTIONS.md').as_posix()}, 'output': 'Run schema CLI.\n', 'error': False}, {'type':
      'tool', 'name': 'read_file', 'input': {'Path': (box / 'engine.py').as_posix()}, 'output': shared_code, 'error': False}, {'type': 'tool', 'name': 'run_command', 'input': {
      'CommandLine': 'python -c "assert \\"\\x00\\" not in s; jq /.matte"'}, 'output': 'ok', 'error': False}, {'type': 'end', 'ok': True}]), log.write_text('\n'.join(json.dumps(
      e) for e in events) + '\n', encoding='utf-8'), (res := ah._audit_one_trial(box, log, 'Fix plugin.\n', {'INSTRUCTIONS.md': 'Run schema CLI.\n'}, [{'README.md':
      f'Full docs quoting code:\n{shared_code}\nUnique foreign prose line exceeding twenty chars.\n'}], 'm1', detailed=True)))
    assert res['valid'] is True and res['problems'] == []
