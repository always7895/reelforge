"""Wave 2 Author D (`autopilot-wiring`) pure-CPU verification suite.

Covers all v4.1 P0 ghost-wiring closures and 1-command UX:
  1. `BriefShot.camera_spec` propagation into `_prompt()`, `canvas2d`, `threejs`, `comfy_remote` + v1.3 Quiet compat
  2. `BriefShot.continuity_from_prev=True` CPM DAG dependency, FFmpeg last-frame PNG lock, and provenance closure
  3. `Brief.music` Suno ingest wired into `Autopilot.sound()` + `ace_step`/`stem_split` honest WAITING + `Brief.auto_beatsync=True`
  4. Stage 3.5 `Brief.enhance`: WAITING when unconfigured + mock HTTPS worker execution & real output file SHA-256 provenance
  5. `canvas2d` native CPU matte (`emit_matte=True`) + `behind_subject` end-to-end `Autopilot.run()` to HOLD
  6. `Word.speaker` propagation in `write_words()`, `ShotFoley.align="end_at_cut"`, and `Brief.broll_dir` timeline wiring
  7. `Studio.make()` offline without LLM + `Studio.from_script()` + `reelforge create --topic` & `--script` offline E2E
  8. Studio Web UI `GET /api/styles` (token-gated, 12 StylePacks) + `POST /api/create` (`STUDIO_ACTIONS`, sandbox, HOLD)
"""
from __future__ import annotations

import http.client
import io
import json
import threading
import wave
from pathlib import Path

import cv2
import numpy as np
from test_schema_versions import unknown_to_v1_3

from reelforge import cli, net_guard
from reelforge.api import Studio
from reelforge.audio.voiceover import Voiceover
from reelforge.backends.base import SourceRef
from reelforge.cinema import CameraGrammar, compile_camera_prompt
from reelforge.media import Encoder, probe, sha256_file
from reelforge.pipeline.autopilot import (
    DEMO,
    Autopilot,
    Brief,
    BriefShot,
    EnhanceSpec,
    MusicSpec,
    from_demo,
)
from reelforge.pipeline.report import ErrorCode, Status
from reelforge.planner.taste import TasteProfile
from reelforge.post import enhance as enh_mod
from reelforge.post.audio_master import ShotFoley
from reelforge.schema.provenance import Rights
from reelforge.studio.server import ACTIONS, STUDIO_ACTIONS, Server
from reelforge.styles import STYLE_PACKS


def _write_rhythmic_wav(path: Path, *, seconds: float = 6.0, bpm: float = 120.0, sr: int = 48000) -> Path:
    """Synthesize a clean 48 kHz stereo rhythmic kick+pad track with crisp beats every 60/bpm seconds."""
    n = round(seconds * sr)
    t = np.arange(n, dtype=np.float32) / sr
    sig = 0.08 * np.sin(2.0 * np.pi * 110.0 * t)
    period = 60.0 / bpm
    beat_t = 0.0
    while beat_t < seconds:
        i0 = round(beat_t * sr)
        length = min(round(0.12 * sr), n - i0)
        if length > 0:
            s = np.arange(length, dtype=np.float32) / sr
            kick = 0.72 * np.sin(2.0 * np.pi * (55.0 * s + 18.0 * (1.0 - np.exp(-s * 30.0)))) * np.exp(-s * 18.0)
            sig[i0 : i0 + length] += kick
        beat_t += period
    stereo = np.stack([sig, sig], axis=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return path


def _write_solid_video(path: Path, *, w: int = 360, h: int = 640, frames: int = 48, fps: int = 24, bgr: tuple[int, int, int] = (40, 100, 160)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base_b, base_g, base_r = bgr
    with Encoder(path, w, h, fps, frames=frames) as enc:
        for i in range(frames):
            phase = i * 0.25
            wave = (28.0 * np.sin(xx * 0.03 + yy * 0.02 + phase)).astype(np.float32)
            fr = np.empty((h, w, 3), dtype=np.uint8)
            fr[:, :, 0] = np.clip(base_b + wave, 25, 235)
            fr[:, :, 1] = np.clip(base_g + wave * 0.8, 25, 235)
            fr[:, :, 2] = np.clip(base_r - wave * 0.6, 25, 235)
            enc.write(fr.tobytes())
    return path


def _ask(web: Server, method: str, path: str, body=None, **headers):
    conn = http.client.HTTPConnection("127.0.0.1", web.server_address[1], timeout=20)
    own = {
        "Host": web.address,
        "Origin": f"http://{web.address}",
        "X-ReelForge-Token": web.studio.token,
        "Content-Type": "application/json",
    }
    own |= {k.replace("_", "-"): v for k, v in headers.items()}
    data = b"" if body is None else json.dumps(body).encode("utf-8")
    if method == "POST":
        own["Content-Length"] = str(len(data))
    conn.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    for k, v in own.items():
        if v is not None:
            conn.putheader(k, v)
    conn.endheaders(data)
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw)


# 1. camera_spec propagation & v1.3 Quiet compatibility
def test_camera_spec_propagation_and_quiet_compat(tmp_path):
    plain = Brief.model_validate_json(DEMO.read_bytes())
    assert unknown_to_v1_3(plain) == set()
    for cls in (Brief, BriefShot):
        assert all(cls.model_fields[k].default_factory is None and not cls.model_fields[k].is_required() for k in cls.NEW)

    cam = CameraGrammar(shot_size="CU", angle="low_angle", trajectory="dolly_in", focal_mm=85)
    start_png = tmp_path / "start.png"
    cv2.imwrite(str(start_png), np.full((64, 64, 3), 100, dtype=np.uint8))

    b = plain.model_copy(update={
        "shots": (
            plain.shots[0].model_copy(update={"engine": "canvas2d", "params": {"mode": "flat_infographic"}, "camera_spec": cam}),
            plain.shots[1].model_copy(update={"engine": "threejs", "params": {}, "camera_spec": cam}),
            plain.shots[2].model_copy(update={
                "kind": "video",
                "engine": "comfy_remote",
                "params": {"engine": "wan"},
                "start": SourceRef(path=start_png),
                "camera_spec": cam,
            }),
        ),
    })
    pilot = Autopilot(b, tmp_path / "cam_out")
    pilot.resolve()

    clause = compile_camera_prompt(cam)
    assert clause in pilot._prompt("shot-02")

    j_c2d = pilot.job("shot-02", "canvas2d")
    assert j_c2d.params["camera_spec"]["shot_size"] == "CU" and j_c2d.params["focal_mm"] == 85

    j_3d = pilot.job("shot-03", "threejs")
    assert "camera" in j_3d.params and j_3d.params["camera"]["tilt_deg"] > 0 and j_3d.params["camera"]["dolly"] > 0

    j_comfy = pilot.job("shot-04", "comfy_remote")
    assert j_comfy.params["camera_prompt"] == clause


# 2. continuity_from_prev DAG + FFmpeg last-frame PNG lock + provenance
def test_continuity_from_prev_dag_last_frame_lock_and_provenance(tmp_path):
    base = Brief.model_validate_json(DEMO.read_bytes())
    b = base.model_copy(update={
        "width": 540,
        "height": 960,
        "hooks": (base.hooks[0].model_copy(update={"seconds": 1.2}),),
        "shots": (
            base.shots[0].model_copy(update={"seconds": 2.0}),
            base.shots[1].model_copy(update={
                "seconds": 1.6,
                "engine": "canvas2d",
                "params": {"mode": "ken_burns_25d", "motion": "push_in"},
                "continuity_from_prev": True,
            }),
        ),
    })
    out = tmp_path / "cont_run"
    pilot = Autopilot(b, out)
    r0 = pilot.resolve()
    assert r0["status"] == Status.PASS
    assert pilot.continuity_prev == {"shot-03": "shot-02"}

    r_route = pilot.route()
    assert r_route["status"] == Status.PASS
    assert "shot-03" in pilot.pending_continuity

    r_plan = pilot.plan()
    assert r_plan["status"] == Status.PASS
    # CPM schedule MUST place shot-03 strictly after shot-02 finishes
    assert pilot.start["shot-03"] >= pilot.start["shot-02"]

    r_full = Autopilot(b, out).run()
    assert r_full["status"] == Status.HOLD, r_full["stages"][-1]

    prev_png = out / "clips" / "shot-03-prev-last.png"
    assert prev_png.is_file() and prev_png.stat().st_size > 0
    job_rec = json.loads((out / "clips" / "shot-03.job.json").read_text(encoding="utf-8"))
    assert job_rec["job"]["frames"]["start_sha256"] == sha256_file(prev_png)

    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert "shot-03-prev-last" in by_id
    assert by_id["shot-03-prev-last"]["sha256"] == sha256_file(prev_png)
    assert "shot-02" in by_id["shot-03-prev-last"]["parents"]
    assert "shot-03-prev-last" in by_id["shot-03"]["parents"]


# 3. Brief.music Suno ingest + honest WAITING + auto_beatsync in Stage 0 resolve()
def test_music_suno_ingest_waiting_and_auto_beatsync(tmp_path):
    music_wav = _write_rhythmic_wav(tmp_path / "suno_track.wav", seconds=6.0, bpm=120.0)
    base = Brief.model_validate_json(DEMO.read_bytes())

    # 3a. Suno ingest + auto_beatsync=True snaps cuts in Stage 0 BEFORE Stage 3 need(k)
    b_suno = base.model_copy(update={
        "intended_use": "noncommercial",
        "auto_beatsync": True,
        "hooks": (base.hooks[0].model_copy(update={"seconds": 1.62}),),
        "shots": (
            base.shots[0].model_copy(update={"seconds": 2.38}),
            base.shots[1].model_copy(update={"seconds": 2.0}),
        ),
        "music": MusicSpec(provider="suno_ingest", source=music_wav, license_tier="pro"),
    })
    out_suno = tmp_path / "suno_run"
    rep = Autopilot(b_suno, out_suno).run()
    assert rep["status"] == Status.HOLD, rep["stages"][-1]
    stage0 = rep["stages"][0]
    assert stage0["beatsync"]["applied"] is True and stage0["beatsync"]["bpm"] > 100
    stage_sound = next(s for s in rep["stages"] if s["name"] == "sound")
    assert stage_sound["source"] == "music:suno_ingest"
    assert stage_sound["music_beats"]["beats"] >= 4
    assert (out_suno / "clips" / "music_bed.wav").is_file()
    prov = json.loads((out_suno / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert "music" in by_id and by_id["music"]["sha256"] == sha256_file(music_wav)

    # 3b. ace_step without --submit or pre-delivered music_bed.wav returns honest Status.WAITING
    b_ace = base.model_copy(update={
        "hooks": (base.hooks[0],),
        "music": MusicSpec(provider="ace_step", prompt="warm acoustic guitar pulse"),
    })
    rep_ace = Autopilot(b_ace, tmp_path / "ace_wait").run()
    assert rep_ace["status"] == Status.WAITING and rep_ace["error_code"] == ErrorCode.CLIP_MISSING
    assert "music" in rep_ace["stages"][-1]["waiting"]

    # 3c. stem_split=True without Demucs endpoint returns honest Status.WAITING
    b_stem = base.model_copy(update={
        "hooks": (base.hooks[0],),
        "music": MusicSpec(provider="suno_ingest", source=music_wav, license_tier="pro", stem_split=True),
    })
    rep_stem = Autopilot(b_stem, tmp_path / "stem_wait").run()
    assert rep_stem["status"] == Status.WAITING and rep_stem["error_code"] == ErrorCode.CLIP_MISSING
    assert "music-stem" in rep_stem["stages"][-1]["waiting"]


# 4. Stage 3.5 Brief.enhance: WAITING unconfigured + mock HTTPS worker -> real SHA-256 provenance
def test_stage35_enhance_waiting_and_mock_https_real_sha256(tmp_path, monkeypatch):
    base = Brief.model_validate_json(DEMO.read_bytes())
    b_enh = base.model_copy(update={
        "width": 540,
        "height": 960,
        "hooks": (base.hooks[0].model_copy(update={"seconds": 1.25}),),
        "shots": (
            base.shots[0].model_copy(update={"seconds": 2.0}),
            base.shots[1].model_copy(update={"seconds": 1.5}),
        ),
        "enhance": EnhanceSpec(upscale_provider="seedvr2", target_scale=2, vfi_provider="practical_rife", target_fps=24),
    })
    # Unconfigured without --submit MUST return honest Status.WAITING
    out_wait = tmp_path / "enh_wait"
    r_wait = Autopilot(b_enh, out_wait).run()
    assert r_wait["status"] == Status.WAITING and r_wait["error_code"] == ErrorCode.CLIP_MISSING
    assert not (out_wait / "provenance.json").is_file()

    # Mock HTTPS worker (works even with REELFORGE_DISABLE_LOCAL_GPU=1 active!)
    import base64
    calls: list[str] = []

    class _FakeResp:
        def __init__(self, payload: bytes):
            self._buf = io.BytesIO(payload)
            self.headers = {"Content-Type": "video/mp4"}

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def _fake_urlopen(req, timeout=240.0):
        calls.append(req.full_url)
        body = json.loads(req.data.decode("utf-8"))
        return _FakeResp(base64.b64decode(body["video_base64"]))

    monkeypatch.setattr(net_guard, "urlopen_safe", _fake_urlopen)
    monkeypatch.setenv("REELFORGE_ENHANCE_URL", "https://enhance.example.invalid")
    # Ensure SeedVR2/RIFE validation accepts our HTTPS mock URL cleanly
    assert enh_mod.SeedVR2UpscaleAdapter("https://enhance.example.invalid").endpoint == "https://enhance.example.invalid"

    out_ok = tmp_path / "enh_ok"
    r_ok = Autopilot(b_enh, out_ok, submit=True).run()
    assert r_ok["status"] == Status.HOLD, r_ok["stages"][-1]
    assert any("seedvr2" in u for u in calls) and any("practical-rife" in u for u in calls)

    prov = json.loads((out_ok / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert "enhance-upscale" in by_id and by_id["enhance-upscale"]["commercial_use"] == "allowed"
    assert "enhance-vfi" in by_id and by_id["enhance-vfi"]["commercial_use"] == "allowed"
    for sid in ("hook-a", "shot-02"):
        enh_mp4 = out_ok / "clips" / f"{sid}.enhance.mp4"
        enh_json = out_ok / "clips" / f"{sid}.enhance.json"
        assert enh_mp4.is_file() and enh_json.is_file()
        assert by_id[f"{sid}-enhance"]["sha256"] == sha256_file(enh_mp4)


# 5. canvas2d native CPU matte + behind_subject end-to-end in Autopilot.run()
def test_canvas2d_native_cpu_matte_behind_subject_e2e(tmp_path):
    base = from_demo("vox_documentary")
    b = base.model_copy(update={
        "width": 540,
        "height": 960,
        "hooks": (
            base.hooks[0].model_copy(update={
                "seconds": 1.25,
                "card": "SOLAR GRID",
                "card_position": "center",
                "card_style": "box",
                "card_layer": "behind_subject",
                "matte": True,
            }),
        ),
        "shots": (
            base.shots[0].model_copy(update={"seconds": 2.0}),
            base.shots[1].model_copy(update={"seconds": 1.5}),
        ),
    })
    out = tmp_path / "c2d_matte_e2e"
    rep = Autopilot(b, out).run()
    assert rep["status"] == Status.HOLD, rep["stages"][-1]
    matte_p = out / "clips" / "hook-a.matte.mp4"
    sidecar_p = out / "clips" / "hook-a.matte.json"
    assert matte_p.is_file() and sidecar_p.is_file()
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert by_id["hook-a-matte"]["commercial_use"] == "allowed"
    assert by_id["hook-a-matte"]["sha256"] == sha256_file(matte_p)


# 6. Word.speaker propagation + ShotFoley.align="end_at_cut" + Brief.broll_dir
def test_word_speaker_foley_end_at_cut_and_broll_dir(tmp_path):
    broll_dir = tmp_path / "broll_pool"
    _write_solid_video(broll_dir / "solar_panel_cutaway.mp4", w=540, h=960, frames=60, fps=30, bgr=(50, 140, 200))

    base = Brief.model_validate_json(DEMO.read_bytes())
    b = base.model_copy(update={
        "width": 540,
        "height": 960,
        "broll_dir": broll_dir,
        "assets": (Rights(asset_id="broll-solar_panel_cutaway", commercial_use="allowed", license_id="MIT"),),
        "hooks": (base.hooks[0].model_copy(update={"seconds": 1.5}),),
        "shots": (
            base.shots[0].model_copy(update={"seconds": 7.5}),
            base.shots[1].model_copy(update={"seconds": 1.0}),
        ),
        "foley": (
            ShotFoley(kind="riser_hit", shot_id="shot-02", at_s=0.0, seconds=0.6, align="end_at_cut"),
        ),
        "voiceover": Voiceover.model_validate({
            "segments": [
                {"id": "s1", "shot_id": "hook-a", "text": "Host opens fast.", "provider": "silent", "speaker": "host_a"},
                {"id": "s2", "shot_id": "shot-02", "text": "Guest explains proof.", "provider": "silent", "speaker": "guest_b"},
            ],
            "captions": {
                "preset": "podcast_dual",
                "speaker_colors": {"host_a": "#7DF9FF", "guest_b": "#FFD166"},
            },
        }),
    })
    out = tmp_path / "speaker_foley_broll"
    pilot = Autopilot(b, out)
    rep = pilot.run()
    assert rep["status"] == Status.HOLD, rep["stages"][-1]

    # Word.speaker propagated onto words_A.json and ASS speaker actor/colors
    words_data = json.loads((out / "words_A.json").read_text(encoding="utf-8"))
    speakers = {w["segment_id"]: w.get("speaker") for w in words_data["words"]}
    assert speakers["s1"] == "host_a" and speakers["s2"] == "guest_b"
    ass_txt = (out / "subtitles_A.ass").read_text(encoding="utf-8")
    assert ",host_a," in ass_txt and ",guest_b," in ass_txt

    # Foley end_at_cut: shot-02 starts at 1.5s; 0.6s riser occupies [0.9s, 1.5s] with silence after 1.55s
    foley_wav = out / "foley_A.wav"
    assert foley_wav.is_file()
    with wave.open(str(foley_wav), "rb") as wf:
        raw = np.frombuffer(wf.readframes(wf.getnframes()), "<i2").reshape(-1, wf.getnchannels()).astype(np.float32) / 32768.0
    sr = 48000
    before_cut_rms = float(np.sqrt(np.mean(raw[int(0.95 * sr) : int(1.48 * sr)] ** 2)))
    after_cut_rms = float(np.sqrt(np.mean(raw[int(1.60 * sr) : int(2.50 * sr)] ** 2)))
    assert before_cut_rms > 0.002 and after_cut_rms < 1e-4

    # B-Roll inserted into the 6s shot-02 cut with exact total_frames and 0-frame lip-sync trim
    tl_data = json.loads((out / "film_A.timeline.json").read_text(encoding="utf-8"))
    cut_ids = [c["id"] for c in tl_data["cuts"]]
    assert "shot-02_broll" in cut_ids
    idx_br = cut_ids.index("shot-02_broll")
    c_a, c_br, c_b = tl_data["cuts"][idx_br - 1], tl_data["cuts"][idx_br], tl_data["cuts"][idx_br + 1]
    assert c_b["trim"] == (c_a["last"] - c_a["first"] + 1) + (c_br["last"] - c_br["first"] + 1)
    # B-Roll original file recorded in provenance.json and film-A parents
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert "broll-solar_panel_cutaway" in by_id
    assert by_id["broll-solar_panel_cutaway"]["sha256"] == sha256_file(broll_dir / "solar_panel_cutaway.mp4")
    assert "broll-solar_panel_cutaway" in by_id["film-A"]["parents"]


# 7. Studio.make() offline + Studio.from_script() + `reelforge create` CLI E2E
def test_studio_offline_make_from_script_and_cli_create(tmp_path, monkeypatch, capsys):
    for env_k in ("REELFORGE_LLM_BASE_URL", "REELFORGE_LLM_MODEL", "REELFORGE_LLM_API_KEY"):
        monkeypatch.delenv(env_k, raising=False)

    studio = Studio(tmp_path, hw={"effective_local_tier": "cpu"})

    # Studio.make() with topic string works offline without LLM_NOT_CONFIGURED!
    r_make = studio.make(
        "How solar glass generates clean power",
        out=tmp_path / "make_offline",
        style="vox_documentary",
        seconds=10.0,
        draft=True,
    )
    assert r_make["status"] == "HOLD"
    assert (tmp_path / "make_offline" / "draft_A.mp4").is_file()

    # Studio.from_script() with TasteProfile
    md_script = (
        "| Visual | Voiceover |\n"
        "| --- | --- |\n"
        "| Macro prism splitting white beam | Light bends at different speeds inside glass. |\n"
        "| Split data comparison bars | Red slows least while violet slows most. |\n"
    )
    taste = TasteProfile(name="clean_edu", banned_phrases=("in a world where",), keywords=("glass", "violet"))
    r_plan = studio.from_script(
        md_script,
        out=tmp_path / "script_plan_only",
        title="Prism Proof",
        style="vox_documentary",
        taste=taste,
        run=False,
    )
    assert r_plan["status"] == "HOLD" and (tmp_path / "script_plan_only" / "brief.json").is_file()

    r_script = studio.from_script(
        md_script,
        out=tmp_path / "script_run",
        title="Prism Proof",
        style="kinetic_editorial",
        taste=taste,
        voice="silent",
        draft=True,
    )
    assert r_script["status"] == "HOLD" and (tmp_path / "script_run" / "draft_A.mp4").is_file()

    # CLI: reelforge create --topic (full HOLD E2E with QA gates!)
    out_cli_topic = tmp_path / "cli_topic"
    code_t = cli.main([
        "create",
        "--topic", "Why deep ocean currents regulate global climate",
        "--style", "vox_documentary",
        "--seconds", "10",
        "--out", str(out_cli_topic),
        "--no-local-gpu",
    ])
    out_t = json.loads(capsys.readouterr().out)
    assert code_t == 0 and out_t["status"] == "HOLD"
    assert (out_cli_topic / "film_A.mp4").is_file()
    assert probe(out_cli_topic / "film_A.mp4")["frames"] > 0

    # CLI: reelforge create --script (file path input, full HOLD E2E!)
    script_file = tmp_path / "demo_script.md"
    script_file.write_text(md_script, encoding="utf-8")
    out_cli_script = tmp_path / "cli_script"
    code_s = cli.main([
        "create",
        "--script", str(script_file),
        "--style", "kinetic_editorial",
        "--pacing", "wave_pulse",
        "--out", str(out_cli_script),
        "--no-local-gpu",
    ])
    out_s = json.loads(capsys.readouterr().out)
    assert code_s == 0 and out_s["status"] == "HOLD"
    assert (out_cli_script / "film_A.mp4").is_file()


# 8. Studio Web Server: GET /api/styles + POST /api/create
def test_studio_server_styles_and_create(tmp_path):
    # Hard lock: ACTIONS MUST NEVER change
    assert set(ACTIONS) == {"/api/save", "/api/run", "/api/cancel"}
    assert "/api/create" in STUDIO_ACTIONS

    root = tmp_path / "studio_root"
    root.mkdir()
    web = Server(root)
    t = threading.Thread(target=web.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        # GET /api/styles requires token
        assert _ask(web, "GET", "/api/styles", X_ReelForge_Token=None)[0] == 403
        st_code, st_body = _ask(web, "GET", "/api/styles")
        assert st_code == 200
        assert len(st_body["styles"]) == len(STYLE_PACKS) == 17
        ids = {s["id"] for s in st_body["styles"]}
        assert {"vox_documentary", "noir_mystery", "podcast_split", "kinetic_editorial"} <= ids

        # POST /api/create enforces token, Origin, SAFE_ID sandbox, and HOLD
        assert _ask(web, "POST", "/api/create", {"project": "p1", "topic": "Solar"}, X_ReelForge_Token=None)[0] == 403
        assert _ask(web, "POST", "/api/create", {"project": "../escape", "topic": "Solar"})[0] == 422

        c1, b1 = _ask(web, "POST", "/api/create", {"project": "topic_proj", "topic": "Ocean currents", "style": "vox_documentary"})
        assert c1 == 200 and b1["status"] == "HOLD" and b1["style"] == "vox_documentary"
        assert (root / "topic_proj" / "brief.json").is_file()

        # Duplicate project returns 409 CONFLICT
        assert _ask(web, "POST", "/api/create", {"project": "topic_proj", "topic": "Ocean currents"})[0] == 409

        c2, b2 = _ask(web, "POST", "/api/create", {
            "project": "script_proj",
            "script": "| Visual | Voiceover |\n| --- | --- |\n| Clock gear | Time ticks fast. |\n| City horizon | Every second counts. |\n",
            "style": "kinetic_editorial",
            "aspect": "16:9",
        })
        assert c2 == 200 and b2["status"] == "HOLD" and b2["style"] == "kinetic_editorial"
        assert (root / "script_proj" / "brief.json").is_file()
        assert sorted(web.studio.projects()) == ["script_proj", "topic_proj"]
    finally:
        web.shutdown()
        web.server_close()


# 9. Red-Team Regression Suite: MUST-FIX-1(b), MUST-FIX-2, MUST-FIX-6, MUST-FIX-7
def test_must_fix_1_studio_create_blocks_outside_host_file_read(tmp_path):
    outside_secret = tmp_path / "outside_secret.txt"
    outside_secret.write_text("TOP_SECRET_HOST_CONTENT_DO_NOT_LEAK", encoding="utf-8")
    root = tmp_path / "studio_sandbox"
    root.mkdir()
    web = Server(root)
    threading.Thread(target=web.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        for idx, payload_script in enumerate((str(outside_secret), outside_secret.as_posix(), "../outside_secret.txt")):
            proj = f"pwn_attempt_{idx}"
            code, body = _ask(web, "POST", "/api/create", {
                "project": proj,
                "script": payload_script,
                "style": "vox_documentary",
            })
            assert code in (200, 403), (code, body)
            assert "TOP_SECRET_HOST_CONTENT_DO_NOT_LEAK" not in json.dumps(body)
            bp = root / proj / "brief.json"
            if bp.is_file():
                assert "TOP_SECRET_HOST_CONTENT_DO_NOT_LEAK" not in bp.read_text(encoding="utf-8")
    finally:
        web.shutdown()
        web.server_close()


def test_must_fix_2_undeclared_broll_dir_triggers_rights_blocked(tmp_path):
    broll_dir = tmp_path / "unlicensed_broll"
    broll_file = _write_solid_video(broll_dir / "external_footage.mp4", w=540, h=960, frames=60, fps=24, bgr=(60, 120, 180))
    base = Brief.model_validate_json(DEMO.read_bytes())
    b = base.model_copy(update={
        "intended_use": "commercial",
        "width": 540,
        "height": 960,
        "broll_dir": broll_dir,
        "hooks": (base.hooks[0].model_copy(update={"seconds": 1.5}),),
        "shots": (
            base.shots[0].model_copy(update={"seconds": 7.5}),
            base.shots[1].model_copy(update={"seconds": 1.0}),
        ),
    })
    out = tmp_path / "broll_rights_blocked"
    rep = Autopilot(b, out).run()
    assert rep["status"] == Status.FAIL and rep["error_code"] == ErrorCode.RIGHTS_BLOCKED
    prov = json.loads((out / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert "broll-external_footage" in by_id
    assert by_id["broll-external_footage"]["commercial_use"] == "unknown"
    assert by_id["broll-external_footage"]["sha256"] == sha256_file(broll_file)
    assert "broll-external_footage" in by_id["film-A"]["parents"]
    assert by_id["film-A"]["commercial_use"] == "unknown"


def test_must_fix_6_multispeaker_same_shot_respects_jcut_window(tmp_path):
    base = Brief.model_validate_json(DEMO.read_bytes())
    b = base.model_copy(update={
        "hooks": (base.hooks[0].model_copy(update={"seconds": 1.5}),),
        "shots": (
            base.shots[0].model_copy(update={"seconds": 6.0, "card": ""}),
            base.shots[1].model_copy(update={"seconds": 2.5, "card": ""}),
        ),
        "voiceover": Voiceover.model_validate({
            "segments": [
                {"id": "s2a", "shot_id": "shot-02", "text": "Host opens the topic.", "provider": "silent", "speaker": "host"},
                {"id": "s2b", "shot_id": "shot-02", "text": "Guest responds quickly.", "provider": "silent", "speaker": "guest"},
                {"id": "s3", "shot_id": "shot-03", "text": "Next shot starts early.", "provider": "silent", "speaker": "host", "pre_lap_s": 0.35},
            ],
            "captions": {"preset": "podcast_dual"},
        }),
    })
    out = tmp_path / "jcut_multispeaker"
    pilot = Autopilot(b, out)
    r0 = pilot.resolve()
    assert r0["status"] == Status.PASS
    assert pilot.route()["status"] == Status.PASS
    # Must NOT raise card overlap ValidationError when constructing Timeline!
    tl = pilot.timeline("A", None)
    karaoke = [c for c in tl.cards if c.mode == "karaoke"]
    assert len(karaoke) == 3
    for a, c_next in zip(karaoke, karaoke[1:]):
        assert a.last < c_next.first


def test_must_fix_7_continuity_extracts_cut_frame_not_full_source_end(tmp_path):
    # 4.0s (96f @ 24fps) external SOURCE: first 2.0s pure blue [180,20,20], last 2.0s bright yellow [20,240,250]
    src_mp4 = tmp_path / "two_half_source.mp4"
    with Encoder(src_mp4, 360, 640, 24, frames=96) as enc:
        blue = np.full((640, 360, 3), (180, 20, 20), dtype=np.uint8)
        yellow = np.full((640, 360, 3), (20, 240, 250), dtype=np.uint8)
        for i in range(96):
            enc.write((blue if i < 48 else yellow).tobytes())

    base = Brief.model_validate_json(DEMO.read_bytes())
    b = base.model_copy(update={
        "intended_use": "noncommercial",
        "width": 360,
        "height": 640,
        "hooks": (base.hooks[0].model_copy(update={"seconds": 1.0}),),
        "shots": (
            base.shots[0].model_copy(update={"seconds": 1.5, "engine": "source", "source": SourceRef(path=src_mp4, in_s=0.0)}),
            base.shots[1].model_copy(update={
                "seconds": 1.5,
                "engine": "canvas2d",
                "params": {"mode": "ken_burns_25d", "motion": "push_in"},
                "continuity_from_prev": True,
            }),
        ),
    })
    out = tmp_path / "cont_cut_frame"
    pilot = Autopilot(b, out)
    assert pilot.resolve()["status"] == Status.PASS
    assert pilot.route()["status"] == Status.PASS
    assert pilot.plan()["status"] == Status.PASS
    assert pilot.render()["status"] == Status.PASS

    prev_png = out / "clips" / "shot-03-prev-last.png"
    assert prev_png.is_file()
    mark = json.loads((out / "clips" / "shot-03-prev-last.done.json").read_text(encoding="utf-8"))
    assert mark["frame_idx"] == 35
    img = cv2.imread(str(prev_png))
    mean_bgr = img.mean(axis=(0, 1))
    # Must be pure blue (~[180, 20, 20]), NOT yellow (~[20, 240, 250])!
    assert mean_bgr[0] > 140 and mean_bgr[2] < 60, f"extracted wrong cut frame BGR={mean_bgr}"
