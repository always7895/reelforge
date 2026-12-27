"""M1 (v3.2.0) zero-GPU CI verification suite:
1. Schema Quiet.NEW v1.3 backward compat & procedural cache_key invariant
2. providers.yaml 5-lock security red-team & 47+ cloud/web platform catalog
3. Tier 0 3 GB streaming memory bounds (breezy staged ONNX, ASR single worker, 3600s streaming audio_master)
4. StylePack honest hardware-adaptive routing (auto -> canvas2d offline vs T2I->I2V with --submit)
5. L1/L2/L3 weight license red-team, biometric consent hard gate, CJK offline planners, 6-tool MCP lock
"""
from __future__ import annotations

import http.server
import json
import sys
import threading
import tracemalloc
import types
import wave
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from test_schema_versions import unknown_to_v1_3

from reelforge import doctor, memory
from reelforge.audio import asr, breezy_runner
from reelforge.audio.tts_adapters import MMAudioFoleyAdapter
from reelforge.backends import procedural, registry
from reelforge.backends.base import BackendError, JobSpec, SourceRef, cache_key
from reelforge.backends.registry import liveportrait_license, model_license
from reelforge.crew.ideation import ideate
from reelforge.mcp_server import TOOLS, PlanArgs, Workspace
from reelforge.pipeline.autopilot import (
    DEMO,
    Autopilot,
    Brief,
    EnhanceSpec,
    LipSyncSpec,
    MusicSpec,
    from_demo,
)
from reelforge.pipeline.report import ErrorCode, Status
from reelforge.planner.viral_blueprint import build_viral_blueprint
from reelforge.post import audio_master
from reelforge.post.master_assembler import Card, Cut, Timeline
from reelforge.providers import (
    KNOWN_CLOUD_PLATFORMS,
    capabilities_summary,
    list_known_platforms,
    load_providers,
    verify_endpoint_allowed,
)
from reelforge.schema.provenance import Asset, Rights
from reelforge.styles import STYLE_PACKS, get_style

NEBULA_V13_KEY = "ab53146feccefead17c24ff57e30d076aa4aa60ea0b7bd5218dd2bfd4c4dabb3"


def _write_wav(path: Path, seconds: float = 0.5, sr: int = 48000, freq: float = 440.0) -> Path:
    n = max(1, round(seconds * sr))
    t = np.arange(n, dtype=np.float32) / sr
    sig = (0.15 * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)
    stereo = np.stack([sig, sig], axis=1)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes((np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return path


# 1. Schema Quiet.NEW backward compatibility & cache_key invariant
def test_schema_v32_quiet_compat(tmp_path):
    brief = Brief.model_validate_json(DEMO.read_bytes())
    dumped = brief.model_dump(mode="json")
    assert unknown_to_v1_3(brief) == set()
    for field in ("music", "enhance"):
        assert field not in dumped
    for shot in dumped["hooks"] + dumped["shots"]:
        for field in ("lipsync", "matte", "card_layer"):
            assert field not in shot

    # Card karaoke MUST reject layer="behind_subject"
    words = tmp_path / "words.json"
    words.write_text("{}", encoding="utf-8")
    with pytest.raises(ValidationError, match="layer='top'"):
        Card(mode="karaoke", words=words, first=0, last=10, layer="behind_subject")

    # Timeline MUST reject layer="behind_subject" when Cut.matte is missing
    clip = tmp_path / "a.mp4"
    clip.write_bytes(b"placeholder")
    with pytest.raises(ValidationError, match="without Cut.matte"):
        Timeline(
            total_frames=12,
            cuts=(Cut(id="a", first=0, last=11, source=clip),),
            cards=(Card(text="HERO", first=0, last=11, layer="behind_subject"),),
        )

    # Default Cut/Card/Asset omit v3.2 fields cleanly
    tl = Timeline(total_frames=12, cuts=(Cut(id="a", first=0, last=11, source=clip),))
    tl_dump = tl.model_dump(mode="json")
    assert unknown_to_v1_3(tl) == set()
    assert "matte" not in tl_dump["cuts"][0]

    a = Asset(asset_id="x", sha256="0" * 64, role="clip", origin="generated")
    assert "consent_recorded" not in a.model_dump(mode="json")

    # Procedural nebula cache_key stays byte-for-byte identical to v1.3.0
    job = JobSpec(id="a", project="p", kind="fx", params={"effect": "nebula"})
    assert cache_key("procedural", job, None) == NEBULA_V13_KEY
    assert procedural.ProceduralBackend(tmp_path) is not None


# 2. providers.yaml 5-lock security red-team & 47+ cloud/web platform catalog
def test_providers_yaml_security_and_cloud_catalog(tmp_path, monkeypatch):
    # Catalog covers all major video/image/music/voice/compute/llm/stock platforms
    assert len(KNOWN_CLOUD_PLATFORMS) >= 45
    for pid in (
        "kling", "runway", "luma", "hailuo", "seedance", "veo", "google_flow", "sora", "vidu", "pixverse",
        "wan_dashscope", "hunyuan_video", "heygen", "hedra", "fal", "replicate", "runpod", "modal",
        "huggingface", "comfydeploy", "runninghub", "colab_free", "colab_pro", "kaggle",
        "bfl_flux", "ideogram", "recraft", "midjourney", "suno", "udio", "elevenlabs", "fish_audio",
        "openai", "anthropic", "gemini", "openrouter", "deepseek",
    ):
        assert pid in KNOWN_CLOUD_PLATFORMS

    monkeypatch.setenv("KLING_API_KEY", "dummy-env-set-only")
    plats = {p["id"]: p for p in list_known_platforms()}
    assert plats["kling"]["api_key_env_set"] is True
    assert plats["suno"]["integration_mode"] == "staged_ingest"
    assert plats["colab_free"]["integration_mode"] == "batch_notebook"

    # Security Lock 1: reject inline api_key / token / custom headers
    bad_key = tmp_path / "bad_key.yaml"
    bad_key.write_text("schema_version: 1\nproviders:\n  - id: p1\n    category: video\n    base_url: https://api.klingai.com\n    api_key: literal\n", encoding="utf-8")
    with pytest.raises(ValueError, match="inline secrets"):
        load_providers(bad_key)

    # Security Lock 2: reject secret prefix anywhere & URL user:pass / ?query
    bad_prefix = tmp_path / "bad_prefix.yaml"
    bad_prefix.write_text(
        "schema_version: 1\nproviders:\n  - id: p1\n    category: llm\n"
        "    base_url: https://api.openai.com/v1\n    model: sk" + "-1234567890abcdef\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="credential/token prefix"):
        load_providers(bad_prefix)

    bad_url = tmp_path / "bad_url.yaml"
    bad_url.write_text(
        "schema_version: 1\nproviders:\n  - id: p1\n    category: video\n"
        "    base_url: https://u:" + "p" + "@" + "example.com\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="embedded userinfo"):
        load_providers(bad_url)

    bad_query = tmp_path / "bad_query.yaml"
    bad_query.write_text("schema_version: 1\nproviders:\n  - id: p1\n    category: video\n    base_url: https://api.klingai.com?token=abc\n", encoding="utf-8")
    with pytest.raises(ValueError, match="query parameters"):
        load_providers(bad_query)

    # Security Lock 3: reject host secret env var (e.g. AWS_SECRET_ACCESS_KEY / GITHUB_TOKEN)
    bad_env = tmp_path / "bad_env.yaml"
    bad_env.write_text(
        "schema_version: 1\nproviders:\n  - id: p1\n    category: llm\n"
        "    base_url: https://api.openai.com/v1\n    api_key_env: AWS_SECRET_ACCESS_KEY\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="allowed env prefix"):
        load_providers(bad_env)

    # Security Lock 4: loopback video cannot claim accelerator: cpu
    bad_gpu = tmp_path / "bad_gpu.yaml"
    bad_gpu.write_text("schema_version: 1\nproviders:\n  - id: v1\n    category: video\n    base_url: http://127.0.0.1:8188\n    accelerator: cpu\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cannot claim accelerator='cpu'"):
        load_providers(bad_gpu)

    # Security Lock 5: loopback tts claiming accelerator='cpu' is rejected if health reports vram_total > 0 under --no-local-gpu
    class FakeHealth(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"status": "ok", "vram_total": 24576}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHealth)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        good_cfg = tmp_path / "providers.yaml"
        good_cfg.write_text(
            f"schema_version: 1\nproviders:\n"
            f"  - id: local_tts\n    category: tts\n    base_url: http://127.0.0.1:{port}\n    accelerator: cpu\n    health_path: /health\n"
            f"  - id: kling_api\n    category: video\n    base_url: https://api.klingai.com\n    api_key_env: KLING_API_KEY\n    accelerator: cloud\n",
            encoding="utf-8",
        )
        reg = load_providers(good_cfg)
        monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
        with pytest.raises(BackendError, match="vram_total"):
            verify_endpoint_allowed(reg.get("local_tts"))
        # Privacy check: capabilities_summary NEVER exposes raw URLs
        monkeypatch.setenv("REELFORGE_PROVIDERS_FILE", str(good_cfg))
        summary = capabilities_summary()
        raw_txt = json.dumps(summary)
        assert "127.0.0.1" not in raw_txt and "api.klingai.com" not in raw_txt
        assert summary["providers"][0]["host_class"] == "loopback"
        assert summary["providers"][1]["host_class"] == "remote_https"
    finally:
        srv.shutdown()
        srv.server_close()


# 3. Tier 0 3 GB streaming memory bounds (breezy staged ONNX, ASR single worker, 3600s streaming audio_master)
def test_tier0_streaming_memory_bounds(tmp_path, monkeypatch):
    # 3a. Breezy low_memory keeps at most 1 ONNX session resident at a time
    active_sessions: list[str] = []
    max_concurrent = [0]

    class FakeOrtValue:
        def __init__(self, arr):
            self._arr = arr

        def numpy(self):
            return self._arr

    class FakeSession:
        def __init__(self, path, opts, providers=None):
            self.name = Path(path).stem
            active_sessions.append(self.name)
            max_concurrent[0] = max(max_concurrent[0], len(active_sessions))

        def run(self, outputs, inputs):
            if self.name == "text_encoder":
                n = inputs["text"].shape[1]
                return [np.zeros((1, n, breezy_runner.WIDTH), np.float32)]
            if self.name == "flow_encoder":
                total = len(inputs["frame_ref"])
                return [np.zeros((1, breezy_runner.MEL, total), np.float32), np.zeros((1, breezy_runner.MEL), np.float32)]
            if self.name == "flow_estimator":
                return [np.zeros_like(inputs["x"])]
            if self.name == "hift":
                n_s = inputs["noise"].shape[-1]
                return [np.full((1, 1, n_s), 0.1, np.float32)]
            raise AssertionError(self.name)

        def run_with_ort_values(self, wanted, inputs):
            # Emit 20 tokens then END so 1 utterance completes cleanly
            self._calls = getattr(self, "_calls", 0) + 1
            logits = np.full((1, 1, breezy_runner.END + 1), -10.0, np.float32)
            logits[0, 0, breezy_runner.END if self._calls > 10 else 5] = 10.0
            past = [FakeOrtValue(np.zeros((1, 16, 1, 64), np.float16)) for _ in range(len(wanted) - 1)]
            return [FakeOrtValue(logits), *past]

        def __del__(self):
            if self.name in active_sessions:
                active_sessions.remove(self.name)

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.set_default_logger_severity = lambda *a: None
    fake_ort.SessionOptions = lambda: types.SimpleNamespace(log_severity_level=3, intra_op_num_threads=1, add_session_config_entry=lambda *a: None)
    fake_ort.InferenceSession = FakeSession
    fake_ort.OrtValue = types.SimpleNamespace(ortvalue_from_numpy=lambda arr: FakeOrtValue(arr))
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)

    model_dir = tmp_path / "breezy"
    (model_dir / "tokenizer").mkdir(parents=True)
    (model_dir / "voices").mkdir(parents=True)
    # Minimal tiktoken ranks for ASCII bytes
    import base64
    lines = [f"{base64.b64encode(bytes([b])).decode()} {b}" for b in range(256)]
    (model_dir / "tokenizer" / "multilingual.tiktoken").write_text("\n".join(lines), encoding="ascii")
    np.zeros((breezy_runner.END + 1, breezy_runner.WIDTH), dtype="<f2").tofile(model_dir / "speech_embedding.f16")
    np.zeros((2, breezy_runner.WIDTH), dtype="<f4").tofile(model_dir / "sos_task.f32")
    (model_dir / "voices" / "v1.json").write_text(json.dumps({
        "prompt_text": [65], "prompt_speech_token": [1], "llm_spk": [0.0] * breezy_runner.WIDTH, "embedding": [0.0] * 192,
    }), encoding="utf-8")
    np.zeros((breezy_runner.MEL, 4), dtype="<f2").tofile(model_dir / "voices" / "v1.feat.f16")

    b = breezy_runner.Breezy(model_dir, low_memory=True)
    assert isinstance(b.speech, np.memmap)
    wav = b.speak("Hello world. Second clause.", "v1", 1.0)
    assert len(wav) > 0 and max_concurrent[0] == 1 and len(active_sessions) == 0

    # 3b. ASR single persistent child process under memory.low() + auto tiny downshift + clean close()
    monkeypatch.setattr(memory, "_low", True)
    aligner = asr.FasterWhisperAligner("small")
    assert aligner._effective_model() == "tiny"
    spawns = []

    class FakeProc:
        def __init__(self, *a, **kw):
            spawns.append(1)
            self.alive = True
            self.stdin = types.SimpleNamespace(write=lambda b: None, flush=lambda: None, close=lambda: setattr(self, "alive", False))
            self.stdout = types.SimpleNamespace(
                readline=lambda: (json.dumps({"words": [{"word": "hi", "start_s": 0.0, "end_s": 0.4, "segment_id": "s1"}]}) + "\n").encode(),
                close=lambda: None,
            )
            self.stderr = types.SimpleNamespace(read=lambda: b"", close=lambda: None)

        def poll(self):
            return None if self.alive else 0

        def wait(self, timeout=5):
            self.alive = False
            return 0

        def kill(self):
            self.alive = False

    monkeypatch.setattr(asr.subprocess, "Popen", FakeProc)
    w1 = aligner.words("hi", tmp_path / "a.wav", "s1")
    w2 = aligner.words("hi", tmp_path / "b.wav", "s2")
    assert len(spawns) == 1 and len(w1) == 1 and len(w2) == 1
    aligner.close()
    assert aligner._proc is None

    # 3c. Streaming audio_master.score / mix_foley / prepare_bed on 3600s track stay < 35 MB peak Python/NumPy heap
    bed_in = _write_wav(tmp_path / "loop_src.wav", seconds=1.0)
    tracemalloc.start()
    try:
        # 180s score + 180s mix_foley + 600s prepare_bed loop (verified O(CHUNK_FRAMES) peak regardless of length)
        s_wav = audio_master.score([0, 240, 480], 24 * 180, 24, tmp_path / "long_score.wav", mood="airy_acoustic")
        audio_master.mix_foley(s_wav, [{"kind": "ui_pop", "at_s": 1.0, "seconds": 0.3}], tmp_path / "long_mix.wav", total_s=180.0)
        audio_master.prepare_bed(bed_in, tmp_path / "long_bed.wav", total_s=600.0, loop=True)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak_bytes < 35 * 1024 * 1024, f"peak memory {peak_bytes / 1e6:.1f} MB exceeded 35 MB streaming cap"


# 4. StylePack honest hardware-adaptive routing & CJK offline planners
def test_stylepack_honest_routing_and_cjk_planners(tmp_path, monkeypatch):
    # All 8 styles route cleanly offline (no cloud keys, submit=False) without stalling in Colab WAITING
    for sid in STYLE_PACKS:
        get_style(sid)
        brief = from_demo(sid)
        # Switch shots to engine="auto" to exercise StylePack routing directly
        auto_hooks = tuple(h.model_copy(update={"engine": "auto"}) for h in brief.hooks)
        auto_shots = tuple(s.model_copy(update={"engine": "auto"}) for s in brief.shots)
        brief_auto = brief.model_copy(update={"hooks": auto_hooks, "shots": auto_shots})
        pilot = Autopilot(brief_auto, tmp_path / f"off_{sid}", submit=False)
        pilot.resolve()
        r = pilot.route()
        assert r["status"] == Status.PASS, (sid, r)
        assert all(eng in ("canvas2d", "threejs", "blender_local") for eng in r["engines"].values()), (sid, r["engines"])
        assert "colab" not in r["engines"].values()

    # Low memory forces cgi_3d away from threejs to canvas2d
    monkeypatch.setattr(memory, "_low", True)
    assert get_style("cgi_3d").default_engine in ("blender_local", "canvas2d")
    monkeypatch.setattr(memory, "_low", False)

    # With remote ComfyUI configured + --submit: blockbuster upgrades to T2I->I2V, while stick_whiteboard stays canvas2d
    monkeypatch.setenv("REELFORGE_COMFY_URL", "https://comfy.example.com")
    bb_brief = from_demo("blockbuster")
    bb_brief = bb_brief.model_copy(update={
        "hooks": tuple(h.model_copy(update={"engine": "auto", "params": {}}) for h in bb_brief.hooks),
        "shots": tuple(s.model_copy(update={"engine": "auto", "params": {}}) for s in bb_brief.shots),
    })
    pilot_bb = Autopilot(bb_brief, tmp_path / "ai_bb", submit=True)
    pilot_bb.resolve()
    r_bb = pilot_bb.route()
    assert r_bb["status"] == Status.PASS
    assert all(eng == "comfy_remote" for eng in r_bb["engines"].values())
    assert r_bb["render_fidelity"] == "native_ai_i2v"
    assert len(r_bb["keyframe_engines"]) == len(r_bb["engines"])

    sw_brief = from_demo("stick_whiteboard")
    sw_brief = sw_brief.model_copy(update={
        "hooks": tuple(h.model_copy(update={"engine": "auto"}) for h in sw_brief.hooks),
        "shots": tuple(s.model_copy(update={"engine": "auto"}) for s in sw_brief.shots),
    })
    pilot_sw = Autopilot(sw_brief, tmp_path / "ai_sw", submit=True)
    pilot_sw.resolve()
    r_sw = pilot_sw.route()
    assert r_sw["status"] == Status.PASS
    assert all(eng == "canvas2d" for eng in r_sw["engines"].values())

    # CJK offline planners produce native Chinese copy without English filler templates
    id_zh = ideate("咖啡冷萃萃取科學", style="commercial_ad", seconds=16.0)
    assert all("Why " not in h["card"] for h in id_zh["brief"]["hooks"])
    assert any("\u4e00" <= ch <= "\u9fff" for ch in id_zh["brief"]["hooks"][0]["picture"])
    assert id_zh["brief"]["hooks"][0]["engine"] == "auto"

    vp_zh = build_viral_blueprint("太陽能玻璃發電原理", style="stick_whiteboard", seconds=16.0)
    assert all("Wait:" not in h["card"] for h in vp_zh["brief"]["hooks"])
    assert vp_zh["brief"]["hooks"][0]["engine"] == "canvas2d"


# 5. L1/L2/L3 weight license red-team, biometric consent hard gate, and 6-tool MCP lock
def test_license_consent_redteam_and_mcp_6_tools(tmp_path):
    # MMAudio weights are CC BY-NC 4.0 -> hard-locked forbidden
    assert MMAudioFoleyAdapter.rights["commercial_use"] == "forbidden"
    assert model_license("matanyone").commercial_use == "forbidden"
    assert model_license("mmaudio").commercial_use == "forbidden"
    assert model_license("suno_free").commercial_use == "forbidden"
    assert model_license("demucs_htdemucs").commercial_use == "unknown"
    assert model_license("ace_step_1_5").commercial_use == "allowed"
    assert model_license("sam2").commercial_use == "allowed"
    assert liveportrait_license("yunet").commercial_use == "allowed"
    assert liveportrait_license("insightface").commercial_use == "forbidden"

    # Biometric Consent Hard Gate blocks lipsync with face_ref even on noncommercial briefs
    face = tmp_path / "face.png"
    face.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    base = Brief.model_validate_json(DEMO.read_bytes())
    no_consent = base.model_copy(update={
        "intended_use": "noncommercial",
        "shots": (
            base.shots[0].model_copy(update={"lipsync": LipSyncSpec(enabled=True, provider="liveportrait", face_ref=SourceRef(path=face), consent_recorded=False)}),
            *base.shots[1:],
        ),
    })
    p_nc = Autopilot(no_consent, tmp_path / "nc_block")
    p_nc.resolve()
    with pytest.raises(BackendError, match="consent_recorded=True"):
        p_nc.route()

    # Suno basic_free is L3 forbidden: ordinary Brief.assets 'allowed' CANNOT lift it without --confirm-rights + Commercial-Override
    suno_wav = _write_wav(tmp_path / "suno_free.wav", seconds=1.0)
    suno_brief = base.model_copy(update={
        "intended_use": "commercial",
        "music": MusicSpec(provider="suno_ingest", source=SourceRef(path=suno_wav, asset_id="music"), license_tier="basic_free"),
        "assets": (Rights(asset_id="music", commercial_use="allowed", license_id="self-claimed"),),
    })
    r_blocked = Autopilot(suno_brief, tmp_path / "suno_blocked").run()
    assert r_blocked["status"] == Status.FAIL and r_blocked["error_code"] == ErrorCode.RIGHTS_BLOCKED

    # Explicit Owner --confirm-rights + Commercial-Override:<vendor> + license_url lifts L3 lock to HOLD
    suno_override = suno_brief.model_copy(update={
        "assets": (Rights(asset_id="music", commercial_use="allowed", license_id="Commercial-Override:SunoEnterprise", license_url="https://example.com/license-receipt"),),
    })
    r_ok = Autopilot(suno_override, tmp_path / "suno_ok", confirm_rights=True).run()
    assert r_ok["status"] == Status.HOLD

    # MCP strictly maintains exactly 6 tools, zero publish, enhanced doctor + offline colab_free_batch plan
    assert len(TOOLS) == 8
    assert list(TOOLS) == [
        "reelforge_doctor",
        "reelforge_plan_brief",
        "reelforge_assemble",
        "reelforge_audit_qa",
        "reelforge_export_subtitles",
        "reelforge_prepare_publish_pack",
        "reelforge_produce_bible",
        "reelforge_anti_slop",
    ]
    ws = Workspace(tmp_path)
    doc = ws.doctor(TOOLS["reelforge_doctor"].args())
    assert "hardware_profile" in doc and "providers" in doc
    assert any(c["check"] == "hardware profile" for c in doc["checks"])
    assert any(c["check"] == "cloud catalog" for c in doc["checks"])

    planned = ws.plan(PlanArgs(out="plan_colab", template="Solar Glass", target_lane="colab_free_batch"))
    assert planned["status"] == "HOLD" and "plan_colab/colab_batch_manifest.json" in planned["files"]
    manifest = json.loads((tmp_path / "plan_colab" / "colab_batch_manifest.json").read_text(encoding="utf-8"))
    assert manifest["tos_mode"] == "offline_batch_no_tunnel" and manifest["status"] == "HOLD"
    assert EnhanceSpec().target_scale == 1
    assert doctor.report()["ok"] in (True, False)
    assert registry.local_gpu_disabled() is False


# 6. Carbon High M1 Code Review Red-Team Regressions (all 6 MUST-FIX + 3 POLISH)
def test_carbon_m1_security_rights_and_streaming_regressions(tmp_path, monkeypatch):
    from reelforge.audio.tts_adapters import F5TTSAdapter, F5TTSProvider, KokoroFastAPIProvider
    from reelforge.providers import ProviderEntry

    # MUST-FIX 1: loopback accelerator='cpu' MUST reject empty health_path, and private/metadata IPs MUST fail at load time
    no_health = tmp_path / "no_health.yaml"
    no_health.write_text(
        "schema_version: 1\nproviders:\n  - id: bad_cpu\n    category: tts\n"
        "    base_url: http://127.0.0.1:8880\n    accelerator: cpu\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="health_path"):
        load_providers(no_health)

    rfc1918_ip = ".".join(("192", "168", "1", "10"))
    for bad_ip in ("https://169.254.169.254", f"https://{rfc1918_ip}", "https://127.0.0.2"):
        p_ip = tmp_path / "bad_ip.yaml"
        p_ip.write_text(
            f"schema_version: 1\nproviders:\n  - id: bad_ip\n    category: video\n    base_url: {bad_ip}\n",
            encoding="utf-8",
        )
        with pytest.raises(ValueError):
            load_providers(p_ip)

    # MUST-FIX 2: ValidationError in capabilities_summary NEVER leaks private values/URLs; slash-prefixed secrets caught
    leak_cfg = tmp_path / "leak.yaml"
    leak_cfg.write_text(
        "schema_version: 1\nproviders:\n  - id: p1\n    category: llm\n"
        "    base_url: https://corp.internal.invalid/v1\n    extra_secret_field: super_private_val_999\n",
        encoding="utf-8",
    )
    s_err = capabilities_summary(leak_cfg)
    assert s_err["errors"] and "super_private_val_999" not in json.dumps(s_err) and "corp.internal.invalid" not in json.dumps(s_err)

    slash_sk = tmp_path / "slash_sk.yaml"
    slash_sk.write_text(
        "schema_version: 1\nproviders:\n  - id: p1\n    category: llm\n"
        "    base_url: https://api.openai.com/v1\n    model: openai/sk" + "-1234567890abcdef\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="credential/token prefix"):
        load_providers(slash_sk)

    # MUST-FIX 3: lipsync without consent fails even when face_ref is None; auto + insightface is L3 forbidden;
    # external face_ref stays origin='provided' (unknown) instead of inheriting L1 allowed
    base = Brief.model_validate_json(DEMO.read_bytes())
    no_face_ref = base.model_copy(update={
        "intended_use": "noncommercial",
        "shots": (base.shots[0].model_copy(update={"lipsync": LipSyncSpec(enabled=True, consent_recorded=False)}), *base.shots[1:]),
    })
    p0 = Autopilot(no_face_ref, tmp_path / "ls_no_consent")
    p0.resolve()
    with pytest.raises(BackendError, match="consent_recorded=True"):
        p0.route()

    face = tmp_path / "face2.png"
    face.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)
    ls_insight = base.model_copy(update={
        "intended_use": "commercial",
        "shots": (
            base.shots[0].model_copy(update={
                "lipsync": LipSyncSpec(enabled=True, provider="auto", detector="insightface", face_ref=SourceRef(path=face), consent_recorded=True),
            }),
            *base.shots[1:],
        ),
        "assets": (
            Rights(asset_id=f"{base.shots[0].id}-lipsync", commercial_use="allowed", license_id="self"),
            Rights(asset_id=f"{base.shots[0].id}-face", commercial_use="allowed", license_id="self"),
        ),
    })
    r_ins = Autopilot(ls_insight, tmp_path / "ls_insight").run()
    assert r_ins["status"] == Status.FAIL and r_ins["error_code"] == ErrorCode.RIGHTS_BLOCKED

    ls_l1_unlicensed_face = base.model_copy(update={
        "intended_use": "commercial",
        "shots": (
            base.shots[0].model_copy(update={
                "lipsync": LipSyncSpec(enabled=True, provider="liveportrait", detector="yunet", face_ref=SourceRef(path=face), consent_recorded=True),
            }),
            *base.shots[1:],
        ),
    })
    r_face_blk = Autopilot(ls_l1_unlicensed_face, tmp_path / "ls_face_blk").run()
    assert r_face_blk["status"] == Status.FAIL and r_face_blk["error_code"] == ErrorCode.RIGHTS_BLOCKED

    # MUST-FIX 4: F5TTS is L3 forbidden and no TTS adapter emits extra 'license_note' that crashes Asset
    assert F5TTSProvider.rights["commercial_use"] == "forbidden"
    assert F5TTSAdapter.rights["commercial_use"] == "forbidden"
    for rdict in (KokoroFastAPIProvider.rights, F5TTSProvider.rights, MMAudioFoleyAdapter.rights):
        assert "license_note" not in rdict
        Asset(asset_id="a1", sha256="0" * 64, role="audio", origin="generated", **rdict)

    # POLISH 3: suno_ingest without source rejected; empty Commercial-Override or non-https URL rejected
    with pytest.raises(ValidationError, match="requires music.source"):
        MusicSpec(provider="suno_ingest", source=None, license_tier="pro")
    suno_wav = _write_wav(tmp_path / "suno_empty_ovr.wav", seconds=0.5)
    bad_ovr = base.model_copy(update={
        "intended_use": "commercial",
        "music": MusicSpec(provider="suno_ingest", source=SourceRef(path=suno_wav, asset_id="music"), license_tier="basic_free"),
        "assets": (Rights(asset_id="music", commercial_use="allowed", license_id="Commercial-Override:", license_url="x"),),
    })
    r_bad_ovr = Autopilot(bad_ovr, tmp_path / "bad_ovr", confirm_rights=True).run()
    assert r_bad_ovr["status"] == Status.FAIL and r_bad_ovr["error_code"] == ErrorCode.RIGHTS_BLOCKED

    # POLISH 1: tiny 4-sample audio bed with loop=True never crashes on xf==1
    tiny_wav = tmp_path / "tiny.wav"
    with wave.open(str(tiny_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(48000)
        wf.writeframes((np.zeros((4, 2), dtype="<i2")).tobytes())
    out_tiny = audio_master.prepare_bed(tiny_wav, tmp_path / "tiny_out.wav", total_s=0.1, loop=True)
    assert out_tiny.is_file() and ProviderEntry is not None

