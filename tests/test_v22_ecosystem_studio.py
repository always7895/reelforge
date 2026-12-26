"""Comprehensive test suite for ReelForge v2.2.0 (M2.1-M2.6)."""
from __future__ import annotations

import ast
import base64
import http.client
import importlib.util
import io
import json
import math
import shutil
import threading
import wave
from decimal import Decimal
from pathlib import Path

import cv2
import numpy as np
import privacy_scan as ps
import pytest
from conftest import ROOT, moving, needs_ffmpeg
from test_assembler import FONT, needs_font

import reelforge
from reelforge import cli, doctor, net_guard
from reelforge.audio import localize as loc_mod
from reelforge.audio.words import Words, estimate_words
from reelforge.backends.base import BackendError, JobSpec, StartEndFrameSpec, cache_key
from reelforge.backends.http_job import BudgetLimitError, HttpJobBackend, mask_secret
from reelforge.backends.registry import BACKENDS, route_candidates
from reelforge.backends.swarmui import SwarmUIBackend
from reelforge.mcp_server import TOOLS as MCP_TOOLS
from reelforge.media import Encoder, atomic_write_json, probe, write_image
from reelforge.pipeline.autopilot import DEMO
from reelforge.post import screen_composer
from reelforge.qa import enforced_rules, lip_sync_gate, viral_benchmark
from reelforge.studio.server import Server


class _FakeHTTPResp:
    def __init__(self, payload: bytes, status: int = 200):
        self._buf = io.BytesIO(payload)
        self.status = status

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _write_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> Path:
    pcm = np.clip(samples, -1.0, 1.0)
    if pcm.ndim == 1:
        pcm = np.stack([pcm, pcm], axis=1)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((pcm * 32767.0).astype("<i2").tobytes())
    return path


def _make_lip_video(
    out: Path,
    *,
    fps: int = 24,
    seconds: float = 3.0,
    audio_shift_ms: float = 0.0,
    static_mouth: bool = False,
    silent_audio: bool = False,
) -> Path:
    """Synthesize a clean talking-head clip with clear mouth opening bursts aligned (or shifted) with speech bursts."""
    w, h = 160, 160
    n_frames = round(fps * seconds)
    sr = 48000
    n_samples = round(seconds * sr)

    # Burst pattern (in seconds): 3 crisp syllables so cross-correlation has an unambiguous peak
    bursts = [(0.35, 0.70), (1.15, 1.55), (2.00, 2.40)]

    # Build audio waveform shifted by audio_shift_ms
    t_aud = np.arange(n_samples, dtype=np.float64) / sr
    aud = np.zeros(n_samples, dtype=np.float64)
    if not silent_audio:
        shift_s = audio_shift_ms / 1000.0
        for a, b in bursts:
            a2, b2 = a + shift_s, b + shift_s
            mask = (t_aud >= a2) & (t_aud <= b2)
            # Smooth raised-cosine envelope + speech-like harmonic sum
            if mask.any():
                u = (t_aud[mask] - a2) / max(1e-6, b2 - a2)
                env = np.sin(np.pi * u)
                aud[mask] += 0.35 * env * (
                    0.6 * np.sin(2 * np.pi * 240 * t_aud[mask])
                    + 0.4 * np.sin(2 * np.pi * 680 * t_aud[mask])
                )

    wav_path = out.with_suffix(".wav")
    _write_wav(wav_path, aud, sr=sr)

    with Encoder(out, w, h, fps, audio=wav_path, frames=n_frames) as enc:
        for i in range(n_frames):
            t = i / fps
            frame = np.full((h, w, 3), 180, dtype=np.uint8)
            # Draw face oval in center
            cv2.ellipse(frame, (80, 80), (48, 58), 0, 0, 360, (210, 195, 185), -1)
            cv2.circle(frame, (62, 62), 5, (30, 30, 30), -1)
            cv2.circle(frame, (98, 62), 5, (30, 30, 30), -1)
            # Mouth oscillation driven by bursts -> high mouth frame-diff during bursts
            open_amt = 0.0
            if not static_mouth:
                for a, b in bursts:
                    if a <= t <= b:
                        u = (t - a) / max(1e-6, b - a)
                        # Alternating rapid articulation inside burst creates strong frame-to-frame mouth diff
                        open_amt = math.sin(math.pi * u) * (0.45 + 0.55 * abs(math.sin(6.0 * math.pi * u)))
                        break
            rx = 16
            ry = max(2, int(round(2 + open_amt * 14)))
            cv2.ellipse(frame, (80, 112), (rx, ry), 0, 0, 360, (25, 25, 25), -1)
            enc.write(frame.tobytes())
    wav_path.unlink(missing_ok=True)
    return out


# ==================== M2.6: Version, Hard Locks & Backward Compatibility ====================
def test_m26_version_and_hard_locks():
    assert reelforge.__version__ == "6.0.0"
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert 'version = "6.0.0"' in pyproject
    block = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
    deps = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert len(deps) == 5
    assert len(MCP_TOOLS) == 6
    # JobSpec cache_key remains identical to v1.3 / v2.1
    j = JobSpec(id="a", project="p", kind="fx", params={"effect": "nebula"})
    assert cache_key("procedural", j, None) == "ab53146feccefead17c24ff57e30d076aa4aa60ea0b7bd5218dd2bfd4c4dabb3"
    # net_guard exposes both build_safe_opener and urlopen_safe
    assert callable(net_guard.build_safe_opener) and callable(net_guard.urlopen_safe)
    # Zero hype claims in metadata and docs
    meta = json.loads((ROOT / "GITHUB_METADATA_BILINGUAL.json").read_text(encoding="utf-8"))
    assert meta["release"]["tag"] == "v6.0.0"
    assert not enforced_rules._HYPE_RX.search(meta["release"]["notes"])


# ==================== M2.1: SwarmUIBackend & HttpJobBackend ====================
def test_m21_swarmui_roundtrip_and_local_gpu_isolation(tmp_path, monkeypatch):
    # 1. Local loopback SwarmUI is blocked when REELFORGE_DISABLE_LOCAL_GPU=1, while remote HTTPS stays available
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    monkeypatch.setenv("REELFORGE_SWARMUI_URL", "http://127.0.0.1:7801")
    local_sw = SwarmUIBackend(tmp_path / "local")
    avail, reason = local_sw.availability()
    assert not avail and "local GPU is disabled" in reason
    img_job = JobSpec(id="s1", project="p", kind="image", prompt="ceramic cup on wood", width=512, height=512)
    with pytest.raises(BackendError, match="local GPU is disabled"):
        local_sw.submit(img_job)
    # route_candidates skips local swarmui when GPU is locked
    rc = route_candidates("video")
    assert "swarmui" in rc["skipped"]

    # Remote HTTPS SwarmUI stays available even when REELFORGE_DISABLE_LOCAL_GPU=1
    monkeypatch.setenv("REELFORGE_SWARMUI_URL", "https://swarm.example.com")
    remote_sw = SwarmUIBackend(tmp_path / "remote")
    assert remote_sw.availability()[0] is True
    assert "swarmui" not in route_candidates("video")["skipped"]

    # Plain HTTP remote URL is refused
    http_sw = SwarmUIBackend(tmp_path / "plain", url="http://swarm.example.com")
    assert http_sw.availability()[0] is False
    with pytest.raises(BackendError, match="https"):
        http_sw.submit(img_job)

    # 2. Offline mock HTTP transport round-trip for image (data URI) and video (relative path)
    calls = []
    png_bytes = b"\x89PNG\r\n\x1a\n" + b"0" * 32
    mp4_bytes = b"\x00\x00\x00\x18ftypmp42" + b"1" * 64

    def mock_open(req, timeout=60):
        body = json.loads(req.data.decode("utf-8")) if req.data else None
        calls.append((req.full_url, req.get_method(), dict(req.header_items()), body))
        if req.full_url.endswith("/API/GetNewSession"):
            return _FakeHTTPResp(json.dumps({"session_id": "sess_abc123"}).encode())
        if req.full_url.endswith("/API/GenerateText2Image"):
            assert body["session_id"] == "sess_abc123"
            b64 = base64.b64encode(png_bytes).decode()
            return _FakeHTTPResp(json.dumps({"images": [f"data:image/png;base64,{b64}"]}).encode())
        if req.full_url.endswith("/API/GenerateVideo"):
            assert body["session_id"] == "sess_abc123"
            return _FakeHTTPResp(json.dumps({"videos": ["View/local/raw/../../clip.mp4"]}).encode())
        if "/View/local/raw/" in req.full_url:
            return _FakeHTTPResp(mp4_bytes)
        raise AssertionError(f"unexpected URL {req.full_url}")

    sw = SwarmUIBackend(tmp_path / "out", url="https://swarm.example.com", token="secret-swarm-tok", opener=mock_open)
    r_img = sw.submit(img_job)
    assert r_img.status == "succeeded" and r_img.outputs[0].name == "s1.png" and r_img.outputs[0].read_bytes() == png_bytes

    vid_job = JobSpec(id="v1", project="p", kind="video", prompt="steam rises", width=512, height=512, num_frames=25, fps=24)
    r_vid = sw.submit(vid_job)
    assert r_vid.status == "succeeded" and r_vid.outputs[0].name == "v1.mp4" and r_vid.outputs[0].read_bytes() == mp4_bytes
    assert not list((tmp_path / "out").rglob("clip.mp4"))  # never uses server filename

    # Cross-origin artifact URL is refused
    def evil_open(req, timeout=60):
        if req.full_url.endswith("/API/GetNewSession"):
            return _FakeHTTPResp(b'{"session_id": "s"}')
        return _FakeHTTPResp(b'{"images": ["https://evil.example.com/x.png"]}')

    sw_evil = SwarmUIBackend(tmp_path / "evil", url="https://swarm.example.com", opener=evil_open)
    with pytest.raises(BackendError, match="different host"):
        sw_evil.submit(img_job)

    # Doctor includes swarmui & http_job without leaking secret values
    monkeypatch.setenv("REELFORGE_SWARMUI_TOKEN", "s3cret-swarm-val")
    doc = doctor.report()
    names = {c["check"] for c in doc["checks"]}
    assert "engine swarmui" in names and "engine http_job" in names
    assert "s3cret-swarm-val" not in json.dumps(doc)


def test_m21_http_job_budget_lock_dry_run_and_masked_errors(tmp_path, monkeypatch):
    assert "http_job" in BACKENDS and "swarmui" in BACKENDS
    job = JobSpec(id="h1", project="p", kind="video", prompt="ocean waves", width=720, height=1280, num_frames=48, fps=24)

    # 1. Default max_usd=0.0 MUST reject before any network call
    def fail_if_called(*a, **k):
        raise AssertionError("network must NOT be touched when budget lock rejects")

    locked = HttpJobBackend(
        tmp_path / "out",
        submit_url="https://api.example.com/v1/jobs",
        status_url_template="https://api.example.com/v1/jobs/{job_id}",
        cost_per_job_usd=Decimal("0.40"),
        opener=fail_if_called,
    )
    assert locked.max_usd == Decimal("0.0")
    with pytest.raises(BudgetLimitError, match="--max-usd"):
        locked.submit(job)

    # 2. dry_run=True returns structured estimate report without touching network
    est = locked.submit(job, dry_run=True)
    assert est.status == "planned" and est.metadata["dry_run"] is True
    assert est.metadata["estimated_usd"] == "0.4000" and est.metadata["within_budget"] is False

    # 3. Sufficient --max-usd executes Submit -> Poll -> Download cleanly; auth NOT sent to third-party CDN
    fake_tok = "tok-" + "test-value-999"
    monkeypatch.setenv("REELFORGE_HTTP_JOB_API_KEY", fake_tok)
    seen_reqs = []
    polls = {"n": 0}
    video_bytes = b"\x00\x00\x00\x18ftypmp42" + b"A" * 80

    def mock_open(req, timeout=60):
        seen_reqs.append((req.full_url, dict(req.header_items())))
        if req.full_url == "https://api.example.com/v1/jobs":
            return _FakeHTTPResp(b'{"job_id": "rem_42", "status": "queued"}')
        if req.full_url == "https://api.example.com/v1/jobs/rem_42":
            polls["n"] += 1
            if polls["n"] == 1:
                return _FakeHTTPResp(b'{"job_id": "rem_42", "status": "running"}')
            return _FakeHTTPResp(b'{"job_id": "rem_42", "status": "succeeded", "output_url": "https://cdn.example.net/out.mp4"}')
        if req.full_url == "https://cdn.example.net/out.mp4":
            return _FakeHTTPResp(video_bytes)
        raise AssertionError(req.full_url)

    ok_backend = HttpJobBackend(
        tmp_path / "ok",
        submit_url="https://api.example.com/v1/jobs",
        status_url_template="https://api.example.com/v1/jobs/{job_id}",
        cost_per_job_usd="0.40",
        max_usd="1.00",
        poll_s=0.0,
        sleep=lambda _: None,
        opener=mock_open,
    )
    res = ok_backend.submit(job)
    assert res.status == "succeeded" and res.outputs[0].read_bytes() == video_bytes
    assert res.metadata["remote_id"] == "rem_42"
    # Auth header sent to api.example.com, NOT to cdn.example.net
    assert any(h.get("Authorization") == f"Bearer {fake_tok}" for u, h in seen_reqs if "api.example.com" in u)
    assert all("Authorization" not in h for u, h in seen_reqs if "cdn.example.net" in u)

    # 4. Token masking in errors
    def err_open(req, timeout=60):
        raise OSError(f"failed with token {fake_tok} Authorization: " + "Bearer " + fake_tok)

    err_backend = HttpJobBackend(
        tmp_path / "err",
        submit_url="https://api.example.com/v1/jobs",
        status_url_template="https://api.example.com/v1/jobs/{job_id}",
        cost_per_job_usd="0.10",
        max_usd="1.00",
        opener=err_open,
    )
    with pytest.raises(BackendError) as ei:
        err_backend.submit(job.model_copy(update={"id": "h_err"}))
    assert fake_tok not in str(ei.value) and "***" in str(ei.value)
    assert "tok123" not in mask_secret("Authorization: " + "Bearer " + "tok123", "tok123")


# ==================== M2.2: Tella-Style Audio-Preserving ScreenComposer ====================
def test_m22_zoom_easing_and_boundary_clamping():
    evs = [screen_composer.ZoomEvent(t_s=0.5, cx=0.0, cy=1.0, zoom=2.0, hold_s=0.5, ramp_s=0.25)]
    assert screen_composer.evaluate_zoom(0.0, evs) == (1.0, 0.5, 0.5)
    z_mid, cx_mid, cy_mid = screen_composer.evaluate_zoom(0.625, evs)
    assert 1.4 <= z_mid <= 1.6 and 0.2 <= cx_mid <= 0.3 and 0.7 <= cy_mid <= 0.8
    assert screen_composer.evaluate_zoom(0.9, evs) == (2.0, 0.0, 1.0)
    assert screen_composer.evaluate_zoom(2.0, evs) == (1.0, 0.5, 0.5)

    # Boundary clamping: solid frame with distinct border must never produce black out-of-bounds pixels
    src = np.full((180, 320, 3), 150, np.uint8)
    for cx, cy in ((0.0, 0.0), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)):
        out = screen_composer.crop_zoom_frame(src, 320, 180, 2.5, cx, cy)
        assert out.shape == (180, 320, 3) and int(out.min()) == 150


@needs_ffmpeg
@needs_font
def test_m22_screen_composer_preserves_audio_zoom_pip_cards_and_cli(make_video, tmp_path, capsys):
    # 1. Source WITH audio -> preserved & normalized near -14 LUFS (never silently dropped!)
    src_voiced = make_video(moving(48, 320, 180), audio="aevalsrc=0.2*sin(2*PI*330*t)|0.2*sin(2*PI*330*t):s=48000")
    pip_cam = make_video(moving(48, 120, 120, start=20))
    bgm = _write_wav(tmp_path / "bgm.wav", 0.15 * np.sin(2 * np.pi * 140 * np.arange(48000 * 3) / 48000))

    zooms = [{"t_s": 0.4, "cx": 0.75, "cy": 0.25, "zoom": 1.8, "hold_s": 0.6, "ramp_s": 0.25}]
    cards = [{"text": "Step 1: Inspect", "start_s": 0.1, "end_s": 1.5, "position": "bottom", "backing": "edge_band"}]

    out_169 = tmp_path / "screen_169.mp4"
    r1 = screen_composer.compose_screen(
        src_voiced,
        out_169,
        aspect="16:9",
        size=(640, 360),
        bg_style="gradient",
        zoom_events=zooms,
        pip_video=pip_cam,
        pip_shape="circle",
        pip_corner="bottom-right",
        step_cards=cards,
        font_path=FONT,
    )
    assert r1["audio_mode"] == "preserved_normalized"
    assert r1["output_audio_channels"] == 2 and probe(out_169)["channels"] == 2
    assert r1["audio"]["lufs"] is not None and abs(r1["audio"]["lufs"] - (-14.0)) <= 1.0
    assert r1["max_zoom_applied"] >= 1.75 and r1["pip_enabled"] is True and r1["cards_count"] == 1
    # PiP bottom-right stays strictly above bottom card safe band
    px, py, pw, ph = r1["pip_box"]
    assert py + ph <= int(360 * 0.80)

    # 2. Source WITH audio + BGM -> sidechain ducking active & audio preserved
    out_916 = tmp_path / "screen_916.mp4"
    r2 = screen_composer.compose_screen(
        src_voiced, out_916, aspect="9:16", size=(360, 640), bg_style="blur", bgm_path=bgm,
    )
    assert r2["audio_mode"] == "preserved_with_bgm_ducking" and r2["output_audio_channels"] == 2
    assert r2["width"] == 360 and r2["height"] == 640

    # 3. Genuinely silent source (no audio stream) -> explicit audio_mode == "silent_source"
    src_silent = make_video(moving(24, 320, 180), audio=None)
    out_silent = tmp_path / "screen_silent.mp4"
    r3 = screen_composer.compose_screen(src_silent, out_silent, aspect="16:9", size=(320, 180))
    assert r3["audio_mode"] == "silent_source" and r3["output_audio_channels"] == 0

    # 4. CLI `reelforge screen` works end-to-end
    z_json = tmp_path / "zooms.json"
    atomic_write_json(z_json, zooms)
    cli_out = tmp_path / "cli_screen.mp4"
    assert cli.main(["screen", str(src_voiced), "-o", str(cli_out), "--size", "320x180", "--zoom-events", str(z_json)]) == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["audio_mode"] == "preserved_normalized" and cli_out.is_file()


# ==================== M2.3: Safe Plugin Bridge Templates ====================
def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_m23_plugin_bridge_templates_and_docs(tmp_path, monkeypatch):
    pdir = ROOT / "examples/plugins"
    py_files = [
        pdir / "flow_bridge_template.py",
        pdir / "colab_notebook_bridge_template.py",
        pdir / "blender_cli_bridge_template.py",
    ]
    wf_file = pdir / "comfyui_workflow_template.json"
    for f in [*py_files, wf_file]:
        assert f.is_file(), f
        text = f.read_text(encoding="utf-8")
        assert ps.scan_text(text) == [], f"privacy finding in {f.name}"
        if f.suffix == ".py":
            ast.parse(text)
            assert "shell=True" not in text

    wf = json.loads(wf_file.read_text(encoding="utf-8"))
    assert "_reelforge_bindings" in wf and "workflow" in wf and wf["_reelforge_bindings"]["rights"]["commercial_use"] == "unknown"

    # Exercise templates inside sandbox
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    job_file = ws / "job.json"
    write_image(ws / "s.png", np.full((32, 32, 3), 100, np.uint8))
    write_image(ws / "e.png", np.full((32, 32, 3), 200, np.uint8))
    frames = StartEndFrameSpec.lock(ws / "s.png", ws / "e.png")
    job = JobSpec(id="j1", project="demo", kind="video", prompt="river flow", width=32, height=64, num_frames=5, fps=16, frames=frames)
    atomic_write_json(job_file, job.model_dump(mode="json"))

    flow_mod = _load_module(py_files[0], "flow_tpl")
    loaded = flow_mod.load_safe_job(job_file, ws)
    assert loaded["id"] == "j1" and set(loaded) <= flow_mod.ALLOWED_JOB_FIELDS
    with pytest.raises(ValueError, match="outside workspace"):
        flow_mod.load_safe_job(outside, ws)

    colab_mod = _load_module(py_files[1], "colab_tpl")
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "")
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    staged = colab_mod.stage_colab_bundle(job_file, ws, ws / "colab_out")
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    assert staged["status"] == "HOLD" and staged["local_gpu_disabled"] is True
    assert len(staged["bundle_files"]) == 3

    blender_mod = _load_module(py_files[2], "blender_tpl")
    script = ws / "scene.py"
    script.write_text("print('ok')\n", encoding="utf-8")
    cmd = blender_mod.build_blender_command(job_file, script, ws, blender_bin="blender")
    assert "--" in cmd and cmd[cmd.index("--") + 1] == str(job_file.resolve())
    bad_ext = ws / "scene.sh"
    bad_ext.write_text("echo hi", encoding="utf-8")
    with pytest.raises(ValueError, match="disallowed file extension"):
        blender_mod.build_blender_command(job_file, bad_ext, ws)
    with pytest.raises(ValueError, match="escapes workspace"):
        blender_mod.build_blender_command(outside, script, ws)

    # docs/PLUGINS.md documents all 4 templates & SwarmUI
    doc_text = (ROOT / "docs/PLUGINS.md").read_text(encoding="utf-8")
    for needle in ("flow_bridge_template.py", "colab_notebook_bridge_template.py", "blender_cli_bridge_template.py", "comfyui_workflow_template.json", "SwarmUI"):
        assert needle in doc_text


# ==================== M2.4: Studio Single-Shot Reroll & 12-Gate Benchmark ====================
def _studio_ask(web, method, path, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", web.server_address[1], timeout=30)
    own = {
        "Host": web.address,
        "Origin": f"http://{web.address}",
        "X-ReelForge-Token": web.studio.token,
        "Content-Type": "application/json",
    }
    own |= {k.replace("_", "-"): v for k, v in headers.items()}
    c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    data = b"" if body is None else json.dumps(body).encode("utf-8")
    if method == "POST":
        own["Content-Length"] = str(len(data))
    for k, v in own.items():
        if v is not None:
            c.putheader(k, v)
    c.endheaders(data)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, json.loads(raw)


@needs_ffmpeg
def test_m24_studio_reroll_shot_and_benchmark(tmp_path, make_video):
    root = tmp_path / "studio_root"
    proj = root / "demo_proj"
    proj.mkdir(parents=True)
    shutil.copyfile(DEMO, proj / "brief.json")
    # Put a real video as film_A.mp4 and a valid local replacement asset inside root
    film_src = make_video(moving(48, 360, 640), audio="aevalsrc=0.2*sin(2*PI*440*t)|0.2*sin(2*PI*440*t):s=48000")
    shutil.copyfile(film_src, proj / "film_A.mp4")
    replacement = make_video(moving(48, 360, 640, start=10))
    shutil.copyfile(replacement, proj / "custom_clip.mp4")
    outside = tmp_path / "outside_clip.mp4"
    shutil.copyfile(replacement, outside)

    s = Server(root)
    threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        # 1. Security checks on new endpoints (bad Origin, bad Token, bad Host)
        for path in ("/api/reroll-shot", "/api/benchmark"):
            assert _studio_ask(s, "POST", path, {"project_dir": "demo_proj", "shot_id": "shot-02"}, Origin="http://evil.example")[0] == 403
            assert _studio_ask(s, "POST", path, {"project_dir": "demo_proj", "shot_id": "shot-02"}, X_ReelForge_Token="wrong")[0] == 403
            assert _studio_ask(s, "POST", path, {"project_dir": "demo_proj", "shot_id": "shot-02"}, Host="evil.example")[0] == 403
        assert _studio_ask(s, "GET", "/api/benchmark?name=demo_proj", X_ReelForge_Token="wrong")[0] == 403

        # Sandbox escape refused
        assert _studio_ask(s, "POST", "/api/reroll-shot", {"project_dir": "../outside", "shot_id": "shot-02", "rerun": False})[0] == 404
        assert _studio_ask(s, "POST", "/api/reroll-shot", {"project_dir": "demo_proj", "shot_id": "shot-02", "asset_path": str(outside), "rerun": False})[0] == 403

        # Capture original sibling shots before reroll
        before = json.loads((proj / "brief.json").read_text(encoding="utf-8"))
        # Reroll ONLY shot-02 with seed & prompt_override (rerun=False keeps test fast and deterministic)
        code, res = _studio_ask(
            s,
            "POST",
            "/api/reroll-shot",
            {"project_dir": "demo_proj", "shot_id": "shot-02", "seed": 777, "prompt_override": "Refined nebula flow", "rerun": False},
        )
        assert code == 200 and res["status"] == "HOLD" and res["shot_id"] == "shot-02"
        assert res["updated_shot"]["picture"] == "Refined nebula flow"
        assert res["updated_shot"]["job"]["seed"] == 777
        assert (proj / res["backup"]).is_file()
        assert (proj / "reroll_history/reroll_log.json").is_file()

        after = json.loads((proj / "brief.json").read_text(encoding="utf-8"))
        # Other shots untouched!
        assert after["hooks"][0]["picture"] == before["hooks"][0]["picture"]
        assert after["shots"][1]["picture"] == before["shots"][1]["picture"]

        # Reroll with sandboxed asset_path updates ONLY target shot to engine="source"
        code2, res2 = _studio_ask(
            s,
            "POST",
            "/api/reroll-shot",
            {"project_dir": "demo_proj", "shot_id": "shot-03", "asset_path": "demo_proj/custom_clip.mp4", "rerun": False},
        )
        assert code2 == 200 and res2["status"] == "HOLD" and res2["updated_shot"]["engine"] == "source"

        # 2. Benchmark endpoint (both POST and GET) returns 12 gates & UNVERIFIED forecast
        b_code, b_res = _studio_ask(s, "POST", "/api/benchmark", {"project_dir": "demo_proj", "variant": "A", "track": "explainer_edu"})
        assert b_code == 200 and len(b_res["gates"]) == 12 and b_res["forecast"]["status"] == "UNVERIFIED"
        g_code, g_res = _studio_ask(s, "GET", "/api/benchmark?name=demo_proj&variant=A&track=explainer_edu")
        assert g_code == 200 and len(g_res["gates"]) == 12 and g_res["forecast"]["status"] == "UNVERIFIED"

        # 3. Frontend contains new controls with zero unsafe patterns
        html = (ROOT / "reelforge/studio/index.html").read_text(encoding="utf-8")
        js = (ROOT / "reelforge/studio/app.js").read_text(encoding="utf-8")
        assert 'id="reroll-btn"' in html and 'id="bench-btn"' in html
        assert "/api/reroll-shot" in js and "/api/benchmark" in js
    finally:
        s.shutdown()
        s.server_close()


# ==================== M2.5: Isochronous Localization & Lip-Activity Sync Gate ====================
@needs_ffmpeg
def test_m25_localize_isochronous_clamping_srt_llm_and_remix(make_video, tmp_path, capsys):
    # 1. SRT input with one normal cue and one severely overflowing translation
    srt_file = tmp_path / "src.srt"
    srt_file.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\nLight bends in water.\n\n"
        "2\n00:00:02,000 --> 00:00:03,200\nWatch it glow.\n",
        encoding="utf-8",
    )
    translations = {
        "seg_001": "水の中で光が曲がります。",
        # Deliberately way too long for a 1.2s slot -> must clamp atempo to 1.25 and emit DURATION_OVERFLOW_WARN
        "seg_002": "この非常に長い日本語の説明文は一秒二の短いカット枠には到底収まらないため必ず短縮提案と警告が出ます。",
    }
    out_dir = tmp_path / "loc_ja"
    res = loc_mod.localize(srt_file, "ja", out_dir, translations=translations)
    assert res["target_lang"] == "ja" and res["atempo_bounds"] == [0.85, 1.25]
    s1, s2 = res["segments"]
    assert 0.85 <= s1["clamped_atempo"] <= 1.25
    assert s2["raw_tempo"] > 1.25 and s2["clamped_atempo"] == 1.25
    assert s2["status"] == "DURATION_OVERFLOW_WARN" and "DURATION_OVERFLOW_WARN" in s2["warnings"]
    assert "Shorten by" in s2["trim_advice"]
    # Original cut timestamps strictly preserved (never overflows cut boundaries!)
    assert (s1["start_s"], s1["end_s"]) == (0.0, 2.0) and (s2["start_s"], s2["end_s"]) == (2.0, 3.2)
    assert (out_dir / "localize_ja.json").is_file()
    assert (out_dir / "words_ja.json").is_file()
    assert (out_dir / "subtitles_ja.srt").is_file() and (out_dir / "subtitles_ja.ass").is_file()

    # 2. Online OpenAI-compatible mock translation via net_guard
    def mock_llm_open(req, timeout=60):
        assert req.full_url == "https://llm.example.com/v1/chat/completions"
        return _FakeHTTPResp(json.dumps({
            "choices": [{"message": {"content": json.dumps({"translations": ["La luz se dobla.", "Mírala brillar."]})}}]
        }).encode())

    words_src = tmp_path / "words.json"
    atomic_write_json(
        words_src,
        Words(timing_source="manual", words=tuple(estimate_words("Light bends. Watch glow.", "s", 0.0, 3.0))).model_dump(mode="json"),
    )
    res_es = loc_mod.localize(
        words_src,
        "es",
        tmp_path / "loc_es",
        use_llm=True,
        base_url="https://llm.example.com/v1",
        model="test-model",
        api_key="key-xyz",
        opener=mock_llm_open,
    )
    assert res_es["translation_mode"] == "openai_compat" and res_es["segments"][0]["translated_text"] == "La luz se dobla."

    # 3. Remix with video + dub WAV + BGM sidechain ducking via CLI
    v = make_video(moving(48, 320, 180))
    dub = _write_wav(tmp_path / "dub.wav", 0.25 * np.sin(2 * np.pi * 320 * np.arange(48000 * 2) / 48000))
    bgm = _write_wav(tmp_path / "bgm.wav", 0.15 * np.sin(2 * np.pi * 120 * np.arange(48000 * 3) / 48000))
    cli_out = tmp_path / "loc_cli"
    assert cli.main([
        "localize", str(srt_file), "--target-lang", "en", "--out", str(cli_out),
        "--video", str(v), "--dub", str(dub), "--bgm", str(bgm),
    ]) == 0
    cli_data = json.loads(capsys.readouterr().out)
    assert cli_data["remix"] is not None and (cli_out / "localized_en.mp4").is_file()
    assert probe(cli_out / "localized_en.mp4")["channels"] == 2


@needs_ffmpeg
def test_m25_lip_sync_gate_sync_vs_shifted_350ms_and_graceful_degradation(make_video, tmp_path):
    # Synthetic face detector pointing directly at our drawn face box (32, 22, 96, 116)
    def synth_face(gray):
        return [(32, 22, 96, 116)]

    # 1. Synchronized talking video -> PASS with small |lag_ms|
    v_sync = _make_lip_video(tmp_path / "sync.mp4", audio_shift_ms=0.0)
    r_sync = lip_sync_gate.run_gate(v_sync, face_detector=synth_face)
    assert r_sync["verdict"] == "PASS" and r_sync["status"] == "OK"
    assert abs(r_sync["lag_ms"]) <= 120.0 and r_sync["correlation"] >= 0.4

    # 2. Deliberately shifted by +350 ms -> FAIL with LIP_SYNC_LAG
    v_lag = _make_lip_video(tmp_path / "lag350.mp4", audio_shift_ms=350.0)
    r_lag = lip_sync_gate.run_gate(v_lag, face_detector=synth_face)
    assert r_lag["verdict"] == "FAIL" and "LIP_SYNC_LAG" in r_lag["codes"]
    assert 220.0 <= r_lag["lag_ms"] <= 480.0

    # 3. Speech active while mouth completely static -> FAIL with LIP_ACTIVITY_MISMATCH
    v_static = _make_lip_video(tmp_path / "static_mouth.mp4", static_mouth=True)
    r_static = lip_sync_gate.run_gate(v_static, face_detector=synth_face)
    assert r_static["verdict"] == "FAIL" and "LIP_ACTIVITY_MISMATCH" in r_static["codes"]

    # 4. Silent audio while mouth moves vigorously -> FAIL with LIP_ACTIVITY_MISMATCH
    v_silent_aud = _make_lip_video(tmp_path / "silent_aud.mp4", silent_audio=True)
    r_sil = lip_sync_gate.run_gate(v_silent_aud, face_detector=synth_face)
    assert r_sil["verdict"] == "FAIL" and "LIP_ACTIVITY_MISMATCH" in r_sil["codes"]

    # 5. Graceful degradation: no face detected -> SKIPPED_NO_FACE (never crashes)
    r_no_face = lip_sync_gate.run_gate(v_sync, face_detector=lambda g: [])
    assert r_no_face["status"] == "SKIPPED_NO_FACE" and r_no_face["verdict"] == "SKIP" and r_no_face["fails"] == []

    # 6. Graceful degradation: no detector (e.g. OpenCV 5.0) -> SKIPPED_NO_DETECTOR (never crashes)
    r_no_det = lip_sync_gate.run_gate(v_sync, face_detector=None, use_default_detector=False)
    assert r_no_det["status"] == "SKIPPED_NO_DETECTOR" and r_no_det["verdict"] == "SKIP" and r_no_det["fails"] == []

    # 7. Integration with viral_benchmark.evaluate_alignment(..., check_lip_sync=True)
    bench = viral_benchmark.evaluate_alignment(v_lag, face_detector=synth_face, check_lip_sync=True)
    assert "lip_sync" in bench and "LIP_SYNC_LAG" in bench["lip_sync"]["codes"]
    assert any("LIP_SYNC_LAG" in f for f in bench["fails"])
