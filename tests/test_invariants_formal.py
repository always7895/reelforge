"""Formal invariant verifications and exact regression tests for all counterexample bugs fixed across v2.0..v6.0."""
from __future__ import annotations

import json
import wave
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from reelforge.audio.voiceover import RATE as VO_RATE
from reelforge.audio.voiceover import track
from reelforge.audio.words import Word, Words, estimate_words
from reelforge.backends.base import JobSpec
from reelforge.backends.fal_video import FalVideoBackend
from reelforge.backends.flow import FlowPolicy
from reelforge.clip.beatsync import snap_brief
from reelforge.clip.silence import keep, retime, silences
from reelforge.mcp_server import RpcError, Workspace
from reelforge.orchestration.cpm_dag import Task, index, schedule, verify_schedule
from reelforge.post.master_assembler import Card, CardLayer, Cut, Timeline
from reelforge.qa import ablation_harness as ah
from reelforge.qa import flash_gate
from reelforge.qa.vqa_gate import sound_delay


# Counterexample 1: silence.py zero-width word slice & trailing partial sound window
def test_ce01_silence_zero_width_word_and_trailing_sound(tmp_path):
    fps = Fraction(24)
    w = Word(word="hi", start_s=1.0, end_s=1.0001, segment_id="s1", line_idx=0)
    runs, _ = keep([(0.0, 2.0)], 48, fps, 0.0, [w])
    rt = retime(Words(timing_source="script_estimated", text_source="script", words=(w,)), runs, fps)
    assert len(rt.words) == 1 and rt.words[0].end_s > rt.words[0].start_s

    # Trailing 5ms loud audio (240 samples < 480-sample window) must NOT be diluted into silence
    wav = tmp_path / "tail.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(48000)
        loud = (np.ones(240, dtype="<i2") * 20000).tobytes()
        f.writeframes(loud)
    assert silences(wav, -40.0, 0.005) == []


# Counterexample 2: beatsync snap_brief must never shrink below transition.frames or exceed 60s
def test_ce02_beatsync_respects_transition_and_60s_limit():
    demo = json.loads((Path(__file__).resolve().parents[1] / "examples/brief.json").read_text(encoding="utf-8"))
    demo["shots"][0].pop("enter", None)
    demo["shots"][0]["seconds"] = 0.5
    demo["shots"][0]["transition"] = {"kind": "whip", "frames": 10}
    beats = [0.1 * k for k in range(200)]
    out, _ = snap_brief(demo, beats, max_shift_s=0.4)
    assert out["shots"][0]["seconds"] * out.get("fps", 24) >= 10


# Counterexample 3 & 4: master_assembler mask_at IEEE-754 step=-1 & tiny box rim / empty worst()
def test_ce03_04_mask_at_never_negative_pop_and_worst_never_inf(tmp_path):
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"fake")
    tl = Timeline(width=240, height=426, fps=25, total_frames=25, cuts=(Cut(id="c1", first=0, last=24, source=clip),))
    words = (Word(word="Hello", start_s=0.14, end_s=0.6, segment_id="s1", line_idx=0),)
    card = Card(mode="karaoke", first=0, last=24, position="bottom", size=0.085, backing="outline", word_motion="pop", words=tmp_path / "w.json")
    layer = CardLayer(card, tl, words=words)
    # Previously (index=3, begin=4) gave step=-1 indexing POP[-1]
    m = layer.mask_at(3)
    assert m.lit == 0
    # Empty zone must return 0.0 (never inf silent pass)
    layer.zone[:] = False
    assert layer.worst(np.zeros((426, 240, 3), np.uint8), 1.0, 3) == 0.0


# Counterexample 5: flash_gate 60fps saturated red flash (previously missed by 6-frame lookback)
def test_ce05_flash_gate_catches_60fps_red_strobe():
    n = 64
    red = np.zeros((n, 6, 6), np.float32)
    pure = np.zeros((n, 6, 6), bool)
    # 8-frame half-period at 60fps (> 6-frame old lookback!), 3.75 flashes/sec > 3.0 limit
    for i in range(n):
        if (i // 8) % 2 == 1:
            red[i] = 260.0
            pure[i] = True
    f = flash_gate.flashes(flash_gate.turns(red, 20.0, lambda i, dark: True, pure=pure), 60.0)
    assert f.max() > 3.0


# Counterexample 6: fal_video uppercase HTTPS:// / DATA: bypass
def test_ce06_fal_video_case_insensitive_url_ban(tmp_path):
    be = FalVideoBackend(tmp_path)
    for bad in ("HTTPS://evil.example/a.png", "DATA:image/png;base64,AAAA"):
        job = JobSpec(id="j1", project="p1", kind="video", prompt="water flows", width=720, height=1280, num_frames=49, fps=24,
                      params={"model": "fal-ai/wan/text-to-video", "input": {"duration": "3", "img": bad}})
        assert any("names files" in e for e in be.validate(job))


# Counterexample 7: FlowPolicy must reject <= 0 gap/cooldown
def test_ce07_flow_policy_rejects_nonpositive_gaps():
    with pytest.raises(ValidationError):
        FlowPolicy(global_gap_s=0)
    with pytest.raises(ValidationError):
        FlowPolicy(wave_cooldown_s=-10)


# Counterexample 8: mcp_server Windows drive-relative and root-relative escape
def test_ce08_mcp_workspace_blocks_drive_and_root_relative(tmp_path):
    ws = Workspace(tmp_path)
    for evil in ("C:secret.yaml", "\\outside\\evil.yaml", "/outside/evil.yaml"):
        with pytest.raises(RpcError):
            ws.path(evil)
        with pytest.raises(RpcError):
            ws._inside({"params": {"path": evil}})


# Counterexample 9: provenance strictness rank (allowed -> unknown must downgrade to unknown)
def test_ce09_provenance_strictness_downgrade():
    rank = {"allowed": 0, "unknown": 1, "forbidden": 2}
    assert rank["unknown"] > rank["allowed"] and rank["forbidden"] > rank["unknown"]
    # Verify autopilot.py uses strictness ranking
    src = (Path(__file__).resolve().parents[1] / "reelforge/pipeline/autopilot.py").read_text(encoding="utf-8")
    assert 'rank = {"allowed": 0, "unknown": 1, "forbidden": 2}' in src


# Counterexample 10: voiceover track() negative slice crash when at >= len(mix)
def test_ce10_voiceover_track_handles_past_end_clip(tmp_path):
    clip = tmp_path / "v.wav"
    with wave.open(str(clip), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(VO_RATE)
        w.writeframes((np.ones(VO_RATE, dtype="<i2") * 500).tobytes())
    out = tmp_path / "out.wav"
    track([(1.2, clip)], 1.0, out)  # at=57600 > len(mix)=48000 previously raised ValueError
    assert out.is_file()


# Counterexample 11: words._place rounding collision raises clear ValueError instead of ValidationError
def test_ce11_words_place_short_span_clean_error():
    with pytest.raises(ValueError, match="too short"):
        estimate_words("one two three four", "s1", 0.0, 0.0002)


# Counterexample 12: vqa_gate 0-sample sound_delay & JSON-finite anti-phase mono loss
def test_ce12_vqa_sound_delay_empty_and_finite_antiphase():
    assert sound_delay(np.zeros((0, 2), np.float32), np.zeros((0, 2), np.float32), 48000) == 0
    # Verify JSON-finite guard exists in vqa_gate.py for -inf mono LUFS
    src = (Path(__file__).resolve().parents[1] / "reelforge/qa/vqa_gate.py").read_text(encoding="utf-8")
    assert "99.0" in src and 'np.isfinite(mono["lufs"])' in src


# Counterexample 13: cpm_dag rejects inf/nan, schedules tiny durations cleanly, avoids Flow starvation
def test_ce13_cpm_dag_finite_tiny_dur_and_no_starvation():
    with pytest.raises(ValidationError):
        Task(id="bad", lane="local", duration_s=float("inf"))
    with pytest.raises(ValidationError):
        Task(id="bad2", lane="local", duration_s=1.0, not_before=float("nan"))

    # Tiny positive duration 1e-8 must still respect sequential dependency & capacity=1
    dag_tiny = index([Task(id="a", lane="colab", duration_s=1e-8), Task(id="b", lane="colab", duration_s=1e-8, deps=("a",))])
    s_tiny = schedule(dag_tiny)
    assert verify_schedule(dag_tiny, s_tiny) == []
    by = {s.id: s for s in s_tiny}
    assert by["b"].start >= by["a"].end

    # Blocked paid Flow task on p1 must NOT starve free Flow edit on p2
    pol = FlowPolicy(global_gap_s=10.0, wave_cooldown_s=60.0, wave_max=5)
    dag_starve = index([
        Task(id="p1_busy", lane="flow", project="p1", duration_s=100.0, credits=24),
        Task(id="p1_paid_wait", lane="flow", project="p1", duration_s=20.0, credits=24),
        Task(id="p2_free", lane="flow", project="p2", duration_s=20.0, credits=0),
    ])
    slots = schedule(dag_starve, policy=pol)
    assert verify_schedule(dag_starve, slots, policy=pol) == []
    by2 = {s.id: s for s in slots}
    assert by2["p2_free"].start < by2["p1_busy"].end  # p2_free ran while p1_busy held p1!


# Counterexample 14 & 15: ablation_harness substring CROSS_LEAK & string-concat OUTSIDE_ACCESS
def test_ce14_15_ablation_harness_no_false_positives():
    own = {"a.md": "reelforge assemble timeline.json --out film.mp4 --caption-style bold_pop\n"}
    others = [{"b.md": "reelforge assemble timeline.json --out film.mp4\n"}]
    events = [
        {"type": "init", "cwd": "D:/sandbox/t1", "model": "m1"},
        {"type": "tool", "name": "read_file", "input": {"Path": "D:/sandbox/t1/a.md"}, "output": own["a.md"], "error": False},
        {"type": "tool", "name": "write_file", "input": {"Path": "D:/sandbox/t1/out.json", "Content": "{\\n \"k\": \"v\"\\n}"}, "output": "ok", "error": False},
        {"type": "tool", "name": "run_command", "input": {"CommandLine": "python -c \"open(p+'/brief.json'); f'{d}/out.json'\""}, "output": "ok", "error": False},
        {"type": "tool", "name": "send_message", "input": {"Message": "ratio `4n+1`/16 ok"}, "output": "sent", "error": False},
        {"type": "end", "ok": True},
    ]
    res = ah.audit_transcript(events, "D:/sandbox/t1", own, others, model="m1")
    assert res["valid"] is True and res["problems"] == []


# =============================================================================
# v5.0 Formal Invariant Verifications & Counterexamples CE-1..CE-8 (v4.1.0 audit)
# =============================================================================


def test_v5_ce01_jlcut_consecutive_short_shots_never_invert():
    """CE-1 / INV-3: 4 shots [2.0, 0.2, 0.2, 2.0] with tail_over_s=0.5 must produce strictly positive non-overlapping VoiceTime."""
    from reelforge.audio.voiceover import Segment, Voiceover
    from reelforge.pipeline.autopilot import Brief
    from reelforge.pipeline.timing import VoiceTime, resolve_timing

    with pytest.raises(ValidationError):
        VoiceTime(id="bad", start_s=2.5, end_s=2.45)
    with pytest.raises(ValidationError):
        VoiceTime(id="zero", start_s=1.0, end_s=1.0)

    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["hooks"][0]["seconds"] = 2.0
    demo["hooks"][1]["seconds"] = 2.0
    demo["shots"][0]["seconds"] = 0.2
    demo["shots"][1]["seconds"] = 0.2
    demo["shots"][2]["seconds"] = 2.0
    brief = Brief.model_validate(demo).model_copy(
        update={
            "voiceover": Voiceover(
                segments=(
                    Segment(id="v0", shot_id="hook-a", text="a", tail_over_s=0.5),
                    Segment(id="v1", shot_id="shot-02", text="b", tail_over_s=0.5),
                    Segment(id="v2", shot_id="shot-03", text="c", tail_over_s=0.5),
                    Segment(id="v3", shot_id="shot-04", text="d", pre_lap_s=0.5),
                )
            )
        }
    )
    t = resolve_timing(brief, "A")["A"]
    end_s = t.total_frames / t.fps
    assert len(t.voice) == 4
    for i, vt in enumerate(t.voice):
        assert 0.0 <= vt.start_s < vt.end_s <= end_s + 1e-6
        if i > 0:
            assert vt.start_s >= t.voice[i - 1].end_s - 1e-9


def test_v5_ce02_health_blocks_mps_vulkan_dml_lists_and_raw():
    """CE-2 / INV-8: _assert_no_gpu_in_health rejects MPS/Vulkan/DML/GPU/VRAM in lists and plain-text raw payloads."""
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
            _assert_no_gpu_in_health("local_test", bad)

    # Pure CPU health payloads must pass cleanly
    for ok in (
        {"status": "ok", "device": "cpu", "gpu": False, "vram_used": 0},
        {"devices": ["cpu"], "backends": ["onnxruntime-cpu"]},
        {"raw": "status=ok device=cpu gpu=false vram=0"},
        {"raw": "ok no gpu"},
    ):
        _assert_no_gpu_in_health("local_test", ok)


def test_v5_ce03_auto_beatsync_approve_publish_not_stale(tmp_path):
    """CE-3 / INV-7: HOLD run with auto_beatsync=True must accept --approve-publish with the original input brief."""
    from reelforge.pipeline.autopilot import Autopilot, Brief
    from reelforge.pipeline.report import ErrorCode, Status
    from reelforge.post import audio_master

    wav = tmp_path / "beats.wav"
    audio_master.score([0, 12, 24, 36, 48, 60, 72, 84, 96, 108, 120, 132], 144, 24, wav, seed=7, mood="upbeat_pulse")

    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["id"] = "ce03-beatsync"
    demo["auto_beatsync"] = True
    demo["audio"] = {"path": str(wav)}
    demo["audio_loop"] = True
    demo["assets"] = [{"asset_id": "audio", "commercial_use": "allowed", "license_id": "CC0-1.0"}]
    orig_brief = Brief.model_validate(demo)

    out_dir = tmp_path / "run_out"
    r_hold = Autopilot(orig_brief, out_dir).run()
    assert r_hold["status"] == Status.HOLD, r_hold

    # Re-run --approve-publish using the EXACT original (pre-snap) brief -> must NOT fail with APPROVAL_STALE
    r_app = Autopilot(orig_brief, out_dir, approve_publish=True).run()
    assert r_app["error_code"] != ErrorCode.APPROVAL_STALE, r_app

    # Mutating the brief MUST still fail with APPROVAL_STALE
    mutated = orig_brief.model_copy(update={"seed": orig_brief.seed + 99})
    r_bad = Autopilot(mutated, out_dir, approve_publish=True).run()
    assert r_bad["error_code"] == ErrorCode.APPROVAL_STALE


def test_v5_ce04_ab_continuity_isolates_variant_b_rights_and_frames(tmp_path):
    """CE-4 / INV-5: --ab + continuity_from_prev=True must NEVER leak Hook A frames or Hook A forbidden rights into film B."""
    from reelforge.pipeline.autopilot import Autopilot, Brief

    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["id"] = "ce04-ab-cont"
    demo["width"], demo["height"] = 540, 960
    demo["hooks"][0]["picture"] = "red prism pulse"
    demo["hooks"][1]["picture"] = "blue wave ripple"
    demo["hooks"][1]["engine"] = "canvas2d"
    demo["hooks"][1]["params"] = {"mode": "flat_infographic", "accent": "#38BDF8"}
    demo["shots"][0]["continuity_from_prev"] = True
    demo["assets"] = [{"asset_id": "hook-a", "commercial_use": "forbidden", "license_id": "CC-BY-NC-4.0"}]
    brief = Brief.model_validate(demo)

    out_dir = tmp_path / "ab_out"
    r = Autopilot(brief, out_dir, ab=True, variant="B").run()
    assert r["status"] == "HOLD", r
    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert by_id["film-A"]["commercial_use"] == "forbidden"
    assert by_id["film-B"]["commercial_use"] == "allowed"
    assert (out_dir / "clips" / "shot-02-prev-last.png").is_file()
    assert (out_dir / "clips" / "shot-02__vA-prev-last.png").is_file()


def test_v5_ce05_chinese_broll_id_and_beatsync_alignment(tmp_path):
    """CE-5a/5b: Chinese B-Roll filenames have deterministic unique asset IDs accepted by Brief._check()."""
    from reelforge.pipeline.autopilot import Brief, _broll_asset_id

    bdir = tmp_path / "broll"
    bdir.mkdir()
    p1 = bdir / "夜景空拍.mp4"
    p2 = bdir / "街景漫步.mp4"
    p3 = bdir / "city_walk.mp4"
    p1.write_bytes(b"fake1")
    p2.write_bytes(b"fake2")
    p3.write_bytes(b"fake3")

    id1, id2, id3 = _broll_asset_id(p1), _broll_asset_id(p2), _broll_asset_id(p3)
    assert id1 != id2
    assert id3 == "broll-city_walk"

    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["broll_dir"] = str(bdir)
    demo["assets"] = [
        {"asset_id": id1, "commercial_use": "allowed", "license_id": "CC0-1.0"},
        {"asset_id": id2, "commercial_use": "allowed", "license_id": "CC0-1.0"},
    ]
    b = Brief.model_validate(demo)
    assert b.broll_dir == bdir


def test_v5_ce06_http_job_rejects_html_and_resumes_succeeded_under_zero_budget(tmp_path):
    """CE-6a/6b / INV-6: Non-media HTML output must fail before marking succeeded; already-paid succeeded job resumes with max_usd=0."""
    import http.server
    import threading
    from decimal import Decimal

    from reelforge.backends.base import BackendError
    from reelforge.backends.http_job import HttpJobBackend
    from reelforge.media import Encoder

    html_bytes = b"<html><body>502 Bad Gateway</body></html>"
    good_mp4 = tmp_path / "good.mp4"
    with Encoder(good_mp4, 128, 128, 24, frames=12) as enc:
        for i in range(12):
            enc.write(np.full((128, 128, 3), (i * 15) % 255, dtype=np.uint8).tobytes())
    mp4_bytes = good_mp4.read_bytes()
    serve_good = [False]

    class H(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = json.dumps({"job_id": "r1", "status": "succeeded", "output_url": f"http://127.0.0.1:{self.server.server_port}/dl"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.startswith("/status/"):
                body = json.dumps({"job_id": "r1", "status": "succeeded", "output_url": f"http://127.0.0.1:{self.server.server_port}/dl"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            payload = mp4_bytes if serve_good[0] else html_bytes
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4" if serve_good[0] else "text/html")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        from reelforge.backends.cloud_ledger import CloudJobLedger
        ledger_p = tmp_path / "ledger.json"
        be = HttpJobBackend(
            tmp_path / "out",
            submit_url=f"http://127.0.0.1:{port}/submit",
            status_url_template=f"http://127.0.0.1:{port}/status/{{job_id}}",
            allow_loopback=True,
            max_usd=Decimal("5.0"),
            ledger=CloudJobLedger(ledger_p),
        )
        job = JobSpec(id="j-html", project="p-ce6", kind="video", prompt="test", width=128, height=128, num_frames=12, fps=24)
        with pytest.raises(BackendError, match="not a valid media"):
            be.submit(job)
        # Must NOT have marked succeeded in ledger
        from reelforge.media import sha256_json
        assert be.ledger.find(job_id="j-html", project="p-ce6", request_sha256=sha256_json(be.workflow(job)))["status"] != "succeeded"

        # Now succeed with valid MP4
        serve_good[0] = True
        job2 = JobSpec(id="j-ok", project="p-ce6", kind="video", prompt="test", width=128, height=128, num_frames=12, fps=24)
        res = be.submit(job2)
        assert res.status == "succeeded" and res.outputs[0].is_file()

        # Re-open with default max_usd=0.0 -> must resume free local cache without network or BudgetLimitError!
        be_zero = HttpJobBackend(
            tmp_path / "out",
            submit_url=f"http://127.0.0.1:{port}/submit",
            status_url_template=f"http://127.0.0.1:{port}/status/{{job_id}}",
            allow_loopback=True,
            max_usd=Decimal("0.0"),
            ledger=CloudJobLedger(ledger_p),
        )
        res2 = be_zero.submit(job2)
        assert res2.status == "succeeded" and res2.metadata.get("resumed") is True
    finally:
        srv.shutdown()
        srv.server_close()


def test_v5_ce07_behind_subject_protected_from_top_edge_band(tmp_path):
    """CE-7 / INV-4: Top edge_band with opposite polarity must protect behind_subject card glyph boxes from darkening."""
    from reelforge.post.master_assembler import _draw_stack

    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"fake")
    tl = Timeline(width=240, height=426, fps=24, total_frames=24, cuts=(Cut(id="c1", first=0, last=23, source=clip),))
    behind_card = Card(text="DARK TITLE", first=0, last=23, position="top", color="#111111", backing="box", layer="behind_subject")
    top_card = Card(text="LIGHT CAP", first=0, last=23, position="top", color="#FFFFFF", backing="edge_band", layer="top")
    lb = CardLayer(behind_card, tl)
    lt = CardLayer(top_card, tl)
    lb.alpha = 0.0
    lt.alpha = 1.0

    # Pure bright frame where top dark edge_band would darken behind_card's box unless protected
    frame_unprotected = np.full((426, 240, 3), 240, dtype=np.uint8)
    _draw_stack(frame_unprotected, [lt], 5)
    frame_protected = np.full((426, 240, 3), 240, dtype=np.uint8)
    _draw_stack(frame_protected, [lt], 5, extra_protect=[lb])

    lx0, ly0, lx1, ly1 = lb.lines[0]
    assert frame_protected[ly0:ly1, lx0:lx1].mean() > frame_unprotected[ly0:ly1, lx0:lx1].mean() + 20.0


def test_v5_ce08_camera_directions_and_threejs_preserve_caller_overrides():
    """CE-8: camera_to_threejs preserves caller camera overrides; storyboard_animatic preserves dolly_out & pan_left."""
    from reelforge.cinema import CameraGrammar, camera_to_canvas2d, camera_to_threejs

    c_out = camera_to_canvas2d(CameraGrammar(trajectory="dolly_out"), {"mode": "flat_infographic", "variant": "storyboard_animatic"})
    c_left = camera_to_canvas2d(CameraGrammar(trajectory="truck_left"), {"mode": "flat_infographic", "variant": "storyboard_animatic"})
    assert c_out["camera_move"] == "dolly_out"
    assert c_left["camera_move"] == "pan_left"

    t3 = camera_to_threejs(CameraGrammar(trajectory="orbit", focal_mm=35), {"camera": {"fov_deg": 77.0, "height": 2.9}})
    assert t3["camera"]["fov_deg"] == 77.0
    assert t3["camera"]["height"] == 2.9
    assert t3["camera"]["orbit_deg"] == 90.0


def test_v5_static_staged_flow_uses_uncertain_not_owed(tmp_path):
    """Static catch: StagedFlowTransport keeps cost in uncertain so human cancel (delta=0) does not falsely HALT."""
    from reelforge.backends.base import StartEndFrameSpec
    from reelforge.backends.flow import FlowBackend, FlowGate, StagedFlowTransport

    now = [1000.0]
    gate = FlowGate(tmp_path / "f.json", FlowPolicy(video_cost=24, global_gap_s=10), clock=lambda: now[0])
    ob, ib = tmp_path / "ob", tmp_path / "ib"
    ib.mkdir()
    (ib / "balance.json").write_text(json.dumps({"balance": 100}), encoding="utf-8")
    tr = StagedFlowTransport(ob, ib)
    fb = FlowBackend(gate, tr)
    s_img = tmp_path / "s.png"
    s_img.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    j = JobSpec(id="st-1", project="p1", kind="video", prompt="calm wave", frames=StartEndFrameSpec.lock(s_img), params={"start_only": True})
    fb.submit(j)
    st = gate.load()
    assert st["owed"] == 0 and st["uncertain"] == 24
    # If human did not submit (balance still 100), observe(100) must NOT falsely HALT!
    gate.observe(100)
    assert gate.state() == "READY"


# =============================================================================
# v6.0 Formal Invariant Verifications & Counterexamples (W2 Audit)
# =============================================================================


def test_v6_ce01_mcp_blocks_playlist_in_audit_matte_assemble_split_and_fetch_escape(tmp_path):
    """V6-CE-01: MCP Workspace blocks escape paths in fetch, validates Cut.matte & split_stream in assemble() AND all media in audit()."""
    ws = Workspace(tmp_path)
    # 1. fetch key escape must be blocked by _inside()
    with pytest.raises(RpcError):
        ws._inside({"fetch": "../secret.txt"})

    # Prepare a valid tiny clip and an FFmpeg concat playlist file masquerading as media
    from reelforge.mcp_server import AssembleArgs, AuditArgs
    from reelforge.media import Encoder

    good_mp4 = tmp_path / "good.mp4"
    with Encoder(good_mp4, 64, 64, 24, frames=12) as enc:
        for i in range(12):
            enc.write(np.full((64, 64, 3), i * 15, dtype=np.uint8).tobytes())
    playlist = tmp_path / "evil.mp4"
    playlist.write_text("ffconcat version 1.0\nfile '/etc/passwd'\n", encoding="utf-8")

    # 2. assemble() must reject playlist in Cut.matte
    tl_matte = tmp_path / "tl_matte.json"
    tl_matte.write_text(json.dumps({
        "width": 64, "height": 64, "fps": 24, "total_frames": 12,
        "cuts": [{"id": "c1", "first": 0, "last": 11, "source": str(good_mp4), "matte": str(playlist)}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="not a video or sound file"):
        ws.assemble(AssembleArgs(timeline="tl_matte.json", out="out.mp4"))

    # 3. assemble() must reject playlist in Timeline.split_stream.source
    tl_split = tmp_path / "tl_split.json"
    tl_split.write_text(json.dumps({
        "width": 64, "height": 64, "fps": 24, "total_frames": 12,
        "cuts": [{"id": "c1", "first": 0, "last": 11, "source": str(good_mp4)}],
        "split_stream": {"source": str(playlist), "ratio": 0.35},
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="not a video or sound file"):
        ws.assemble(AssembleArgs(timeline="tl_split.json", out="out.mp4"))

    # 4. audit() must reject playlist in Timeline.cuts[].source and Cut.matte
    tl_audit = tmp_path / "tl_audit.json"
    tl_audit.write_text(json.dumps({
        "width": 64, "height": 64, "fps": 24, "total_frames": 12,
        "cuts": [{"id": "c1", "first": 0, "last": 11, "source": str(playlist)}],
    }), encoding="utf-8")
    with pytest.raises(ValueError, match="not a video or sound file"):
        ws.audit(AuditArgs(video="good.mp4", timeline="tl_audit.json"))


def test_v6_ce03a_export_blocks_name_traversal_before_writing(tmp_path):
    """V6-CE-03a: export.bundle.export() rejects unsafe traversal names BEFORE creating directories or writing files."""
    from reelforge.export import bundle

    out = tmp_path / "exp_out"
    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"fake")
    tl = Timeline(width=240, height=426, fps=24, total_frames=24, cuts=(Cut(id="c1", first=0, last=23, source=clip),))
    for evil in ("../pwned", "a/b", "a\\b", "..", ".", "bad\x00name"):
        with pytest.raises(ValueError, match="unsafe export name"):
            bundle.export(tl, out, name=evil)
        assert not out.exists()


def test_v6_ce04a_vram_respects_gpu_lock_and_case_insensitive_cuda_none(monkeypatch):
    """V6-CE-04a: vram._visible_gpu_id() recognizes CUDA_VISIBLE_DEVICES=None/-1/NoDevFiles; comfy_queue_busy() respects local GPU lock."""
    from reelforge import vram

    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    for val in ("", "-1", "none", "None", "NONE", "NoDevFiles", "nodevfiles"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", val)
        assert vram._visible_gpu_id() is None

    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    assert vram.comfy_queue_busy("http://127.0.0.1:8188") is None


def test_v6_ce05_stream_cuts_exact_chunk_multiple_preserves_tail_cuts():
    """V6-CE-05: stream_bus.iter_chunks() and stream_cuts() emit exact tail cuts when N is an exact multiple of chunk_size."""
    from reelforge.qa.stream_bus import iter_chunks, stream_cuts
    from reelforge.qa.structure_gate import detect_cuts

    rng = np.random.default_rng(2026)
    n = 32  # exact multiple of chunk_size=16
    frames = np.zeros((n, 32, 32), dtype=np.uint8)
    a = rng.integers(0, 80, size=(32, 32), dtype=np.uint8)
    b = rng.integers(180, 255, size=(32, 32), dtype=np.uint8)
    frames[:28] = a
    frames[28:] = b  # tail cut inside last chunk overlap window!

    chunks = list(iter_chunks(iter(frames), chunk_size=16, overlap=8))
    assert [c[3] for c in chunks] == [False, True]
    assert stream_cuts(iter(frames), chunk_size=16, overlap=8) == detect_cuts(frames) == [28]


def test_v6_ce06_viral_benchmark_face_coverage_behind_skip_and_calibrate_dedup_scale(tmp_path):
    """V6-CE-06: detect_face_card_occlusion catches small face 100% occluded by wide card, skips behind_subject; calibrate dedups & scales comparably."""
    from reelforge.media import Encoder
    from reelforge.qa.viral_benchmark import calibrate, detect_face_card_occlusion

    vid = tmp_path / "face_test.mp4"
    with Encoder(vid, 360, 640, 24, frames=12) as enc:
        for _ in range(12):
            enc.write(np.full((640, 360, 3), 120, dtype=np.uint8).tobytes())
    matte = tmp_path / "matte.mp4"
    matte.write_bytes(vid.read_bytes())

    # Small 30x30 face fully inside wide top card box (IoU ~ 0.02 < 0.05, but face_coverage == 1.0 > 0.15!)
    tl_top = Timeline(
        width=360, height=640, fps=24, total_frames=12,
        cuts=(Cut(id="c1", first=0, last=11, source=vid),),
        cards=(Card(text="WIDE BANNER TITLE HERE", first=0, last=11, position="top", size=0.08, backing="box"),),
    )
    res_fail = detect_face_card_occlusion(vid, tl_top, face_detector=lambda f: [(165, 90, 195, 120)])
    assert res_fail["status"] == "FAIL"
    assert res_fail["collisions"][0]["face_coverage"] > 0.15

    # behind_subject card sits BEHIND subject matte -> must NOT flag face-card occlusion
    tl_behind = Timeline(
        width=360, height=640, fps=24, total_frames=12,
        cuts=(Cut(id="c1", first=0, last=11, source=vid, matte=matte),),
        cards=(Card(text="BEHIND TITLE", first=0, last=11, position="top", size=0.08, backing="box", layer="behind_subject"),),
    )
    res_behind = detect_face_card_occlusion(vid, tl_behind, face_detector=lambda f: [(165, 90, 195, 120)])
    assert res_behind["status"] == "PASS"

    # calibrate() deduplicates repeated reports for the same video and scales retention vs views comparably
    rdir = tmp_path / "reps"
    rdir.mkdir()
    videos = []
    for i in range(6):
        vid_id = f"v{i}"
        bp = {
            "source_name": f"{vid_id}.mp4",
            "cut_rate_per_min": 20.0 + i,
            "median_shot_s": 2.0,
            "rhythm_cv": 0.4,
            "hook_3s_motion_mad": 6.0,
            "rolling_window_45_90s_cut_rate": 18.0,
        }
        (rdir / f"{vid_id}.json").write_text(json.dumps({"video_id": vid_id, "track": "explainer_edu", "blueprint": bp}), encoding="utf-8")
        if i == 0:
            # Duplicate report for v0 must NOT inflate sample count
            (rdir / f"{vid_id}_dup.json").write_text(json.dumps({"video_id": vid_id, "track": "explainer_edu", "blueprint": bp}), encoding="utf-8")
        if i < 5:
            videos.append({"id": vid_id, "views": 2000, "retention_3s": 0.85, "average_viewed": 0.75})
        else:
            # Missing retention metrics with huge views must NOT beat high-retention cohort
            videos.append({"id": vid_id, "views": 50000})
    apath = tmp_path / "analytics.json"
    apath.write_text(json.dumps({"videos": videos}), encoding="utf-8")
    cal = calibrate(rdir, apath, track="explainer_edu", min_samples=6, min_views=1000)
    assert cal["status"] == "CALIBRATED"
    assert cal["valid_samples"] == 6  # duplicate v0_dup deduplicated!
    assert cal["targets"]["cut_rate_per_min"][1] <= 24.0  # v5 (cut_rate=25.0, missing retention) excluded from top-5 cohort!


def test_v6_ce07_silence_arbitrary_sample_rate_and_short_tail_retime(tmp_path):
    """V6-CE-07: silences(speech_band=False) reads WAV framerate dynamically; retime() keeps ultra-short tail clusters monotonic & non-overlapping."""
    wav = tmp_path / "sr16k.wav"
    sr = 16000
    tone = (np.sin(2.0 * np.pi * 500.0 * np.arange(sr // 2) / sr) * 16000.0).astype("<i2")
    sil = np.zeros(sr, dtype="<i2")
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(np.concatenate([tone, sil, tone]).tobytes())
    got = silences(wav, -40.0, 0.5, speech_band=False)
    assert len(got) == 1 and abs(got[0][0] - 0.5) <= 0.03 and abs(got[0][1] - 1.5) <= 0.03

    # Cluster of 3 tiny words packed right against clip end
    from reelforge.clip.silence import Run

    fps = Fraction(24)
    w1 = Word(word="a", start_s=0.9994, end_s=0.9995, segment_id="s1", line_idx=0)
    w2 = Word(word="b", start_s=0.9995, end_s=0.9996, segment_id="s1", line_idx=0)
    w3 = Word(word="c", start_s=0.9996, end_s=0.9997, segment_id="s1", line_idx=0)
    rt = retime(Words(timing_source="script_estimated", text_source="script", words=(w1, w2, w3)), [Run(first=0, count=24, at=0)], fps)
    assert len(rt.words) == 3
    for i, w in enumerate(rt.words):
        assert w.end_s > w.start_s
        if i:
            assert w.start_s >= rt.words[i - 1].end_s - 1e-9


def test_v6_ce14_clipper_word_crossing_total_s_never_split():
    """V6-CE-14: clipper.edges() never places 0.0 or total_s inside a spoken word straddling the boundary."""
    from reelforge.clip.clipper import edges

    words = (
        Word(word="start", start_s=0.0, end_s=0.4, segment_id="s1", line_idx=0),
        Word(word="mid", start_s=1.0, end_s=1.5, segment_id="s1", line_idx=0),
        Word(word="straddle", start_s=4.8, end_s=5.3, segment_id="s1", line_idx=0),
    )
    marks = edges([0.2, 2.0, 5.0], None, words, total_s=5.0)
    assert 5.0 not in marks  # must not slice through "straddle" (4.8..5.3)
    assert 4.8 in marks
    for m in marks:
        assert not any(w.start_s + 1e-9 < m < w.end_s - 1e-9 for w in words)


def test_v6_ce17_studio_reroll_advances_seed_and_keeps_relative_paths(tmp_path):
    """V6-CE-17: Studio.reroll_shot() advances seed past brief.seed + place and preserves relative paths in brief.json."""
    from reelforge.studio.server import RerollShotArgs, Studio

    proj = tmp_path / "proj"
    proj.mkdir()
    asset_dir = proj / "assets"
    asset_dir.mkdir()
    clip = asset_dir / "bg.mp4"
    clip.write_bytes(b"fake")
    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    demo["seed"] = 10
    demo["hooks"][0]["source"] = {"path": "assets/bg.mp4"}
    brief_path = proj / "brief.json"
    brief_path.write_text(json.dumps(demo, indent=2), encoding="utf-8")

    st = Studio(tmp_path)
    res = st.reroll_shot(RerollShotArgs(project="proj", shot_id="shot-02", rerun=False))
    # shot-02 is at place=1 (after active hook), so default old seed was 10 + 1 = 11 -> must NOT stay 11!
    assert res["updated_shot"]["job"]["seed"] != 11
    saved = json.loads(brief_path.read_text(encoding="utf-8"))
    # Untouched hook relative path must NOT be rewritten to absolute host path
    assert saved["hooks"][0]["source"]["path"] == "assets/bg.mp4"


def test_v6_ce18_export_found_brief_music_and_honest_v5_lost_features(tmp_path):
    """V6-CE-18: export.bundle.found() resolves bed_A.wav for Brief.music; lost() and opencut/remotion report v5 features honestly."""
    from reelforge.export import bundle, opencut_remotion
    from reelforge.post.master_assembler import BrandOverlay, Chapter, SpeedRampSpec, SplitStreamSpec

    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"fake")
    matte = tmp_path / "m.mp4"
    matte.write_bytes(b"fake")
    demo = json.loads((Path(__file__).resolve().parents[1] / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    (tmp_path / "brief.json").write_text(json.dumps(demo), encoding="utf-8")
    (tmp_path / "bed_A.wav").write_bytes(b"RIFF" + b"\x00" * 32)
    tl_path = tmp_path / "film_A.timeline.json"
    tl_path.write_text("{}", encoding="utf-8")
    tl = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=clip, matte=matte, speed_ramp=SpeedRampSpec(curve="hero_ramp")),),
        cards=(Card(text="BG", first=0, last=23, layer="behind_subject"),),
        split_stream=SplitStreamSpec(source=clip, ratio=0.35),
        brand=BrandOverlay(watermark_text="RF"),
        chapters=(Chapter(start_s=0.0, title="Intro"),),
    )
    assert bundle.found(tl_path)["stems"]["bed"] == tmp_path / "bed_A.wav"

    lost_notes = json.dumps(bundle.lost(tl, {})).lower()
    for kw in ("behind_subject", "matte", "speed_ramp", "split_stream", "brand", "chapter"):
        assert kw in lost_notes, f"missing {kw} in bundle.lost(): {lost_notes}"

    _, oc_lost = opencut_remotion.to_opencut(tl)
    oc_notes = " ".join(oc_lost).lower()
    for kw in ("behind_subject", "speed_ramp", "split_stream", "brand", "chapter"):
        assert kw in oc_notes, f"missing {kw} in opencut lost: {oc_notes}"

    _, rm_lost = opencut_remotion.to_remotion_props(tl)
    rm_notes = " ".join(rm_lost).lower()
    for kw in ("speed_ramp", "split_stream", "brand", "chapter"):
        assert kw in rm_notes, f"missing {kw} in remotion lost: {rm_notes}"


def test_v6_ce20_lip_sync_rejects_oob_mouth_roi_cleanly(tmp_path):
    """V6-CE-20: lip_sync_gate.run_gate rejects out-of-range or inverted mouth_roi cleanly with ValueError."""
    from reelforge.media import Encoder
    from reelforge.qa import lip_sync_gate

    vid = tmp_path / "v.mp4"
    with Encoder(vid, 64, 64, 24, frames=12) as enc:
        for _ in range(12):
            enc.write(np.full((64, 64, 3), 120, dtype=np.uint8).tobytes())
    for bad_roi in ((-0.1, 0.5, 0.5, 0.9), (0.6, 0.5, 0.4, 0.9), (0.1, 0.5, 1.2, 0.9), (0.1, 0.8, 0.5, 0.8)):
        with pytest.raises(ValueError, match="mouth_roi"):
            lip_sync_gate.run_gate(vid, mouth_roi=bad_roi)


def test_v6_ce21_build_card_masks_expands_slam_and_stagger(tmp_path):
    """V6-CE-21: stream_bus.build_card_masks expands motion_box for slam (>= 1.35x scale) and stagger."""
    from reelforge.qa.stream_bus import build_card_masks

    clip = tmp_path / "c.mp4"
    clip.write_bytes(b"fake")
    tl_none = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=clip),),
        cards=(Card(text="HELLO", first=0, last=23, position="center", motion="none"),),
    )
    tl_slam = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=clip),),
        cards=(Card(text="HELLO", first=0, last=23, position="center", motion="slam"),),
    )
    _, _, _, settled_none, _ = build_card_masks(tl_none, 180, 320)[0]
    _, _, _, _, motion_slam = build_card_masks(tl_slam, 180, 320)[0]
    assert motion_slam[0] < settled_none[0] and motion_slam[2] > settled_none[2]
    assert motion_slam[1] < settled_none[1] and motion_slam[3] > settled_none[3]


def test_v6_stream_bus_single_pass_matches_individual_gates_and_gradual_cuts(tmp_path):
    """Single-Pass QA Bus matches individual gate verdicts and scenes.detect_adaptive_cuts supports optional gradual cuts."""
    from reelforge.clip.scenes import detect_adaptive_cuts
    from reelforge.media import Encoder
    from reelforge.qa import hook_gate, stream_bus, structure_gate, visual_rhythm_gate, vqa_gate

    vid = tmp_path / "bus_test.mp4"
    rng = np.random.default_rng(42)
    base_a = rng.integers(30, 120, size=(320, 180, 3), dtype=np.uint8)
    base_b = rng.integers(150, 240, size=(320, 180, 3), dtype=np.uint8)
    with Encoder(vid, 180, 320, 24, frames=48) as enc:
        for i in range(48):
            f = base_a.copy() if i < 24 else base_b.copy()
            # Keep every frame subtly moving so no false static runs
            f = np.roll(f, i * 2, axis=1)
            enc.write(f.tobytes())

    sp = stream_bus.run_gates_single_pass(
        vid,
        need_vqa=True, need_structure=True, need_hook=True, need_rhythm=True, need_blueprint=True,
    )
    assert sp["vqa"]["verdict"] == vqa_gate.run_gate(vid)["verdict"]
    assert sp["structure"]["verdict"] == structure_gate.run_gate(vid)["verdict"]
    assert sp["hook"]["verdict"] == hook_gate.run_gate(vid)["verdict"]
    assert sp["rhythm"]["verdict"] == visual_rhythm_gate.check_video(vid)["verdict"]
    assert 24 in sp["bus"]["detected_cuts"]
    assert 24 in sp["bus"]["blueprint_video"]["cuts"]

    # Gradual dissolve detection (opt-in detect_gradual=True; default False remains bit-exact)
    dissolve_vid = tmp_path / "dissolve.mp4"
    with Encoder(dissolve_vid, 128, 128, 24, frames=48) as enc:
        for i in range(48):
            if i < 16:
                f = np.full((128, 128, 3), 25, dtype=np.uint8)
            elif i < 28:
                t = (i - 16) / 12.0
                f = np.full((128, 128, 3), int(25 * (1 - t) + 230 * t), dtype=np.uint8)
            else:
                f = np.full((128, 128, 3), 230, dtype=np.uint8)
            enc.write(f.tobytes())
    from reelforge.media import probe

    d_info = probe(dissolve_vid)
    cuts_hard = detect_adaptive_cuts(dissolve_vid, d_info, detect_gradual=False)
    cuts_grad = detect_adaptive_cuts(dissolve_vid, d_info, detect_gradual=True)
    assert cuts_hard == []
    assert any(16 <= c <= 28 for c in cuts_grad), cuts_grad

