"""ReelForge v7.0.0 Module 1: ComfyUI 14B talking-portrait backend & unified lipsync_adapters tests."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from reelforge import cli
from reelforge.backends.base import BackendError
from reelforge.backends.comfy_remote import ComfyRemoteBackend
from reelforge.backends.talking_portrait import (
    InsufficientHostMemoryError,
    TalkingPortraitSpec,
    build_talking_portrait_workflow,
    conform_fps_with_audio_remux,
    plan_talking_portrait,
    resolve_manifest_roles,
    select_gpu_precision,
    submit_talking_portrait,
)
from reelforge.media import Encoder, probe
from reelforge.post.lipsync_adapters import pad_audio_to_4n_plus_1


def _write_wav(path: Path, duration_s: float = 1.2, sr: int = 48000, freq: float = 220.0) -> Path:
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    sig = 0.25 * np.sin(2.0 * np.pi * freq * t)
    stereo = np.stack([sig, sig], axis=-1)
    pcm = (np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


def _sample_manifest(include_l3: bool = False) -> dict:
    sha = "a" * 64
    roles = [
        ("infinitetalk_base_i2v_14b", "diffusion_models/i2v_14b_fp8.safetensors", "L1_COMMERCIAL_OK"),
        ("infinitetalk_single_patch", "diffusion_models/infinitetalk_single_fp8.safetensors", "L1_COMMERCIAL_OK"),
        ("infinitetalk_lightx2v_lora", "loras/infinitetalk_lightx2v.safetensors", "L1_COMMERCIAL_OK"),
        ("wan22_s2v_14b_dit", "diffusion_models/wan22_s2v_14b_fp8.safetensors", "L1_COMMERCIAL_OK"),
        ("wan22_t2v_lightx2v_lora", "loras/wan22_t2v_lightx2v_4step.safetensors", "L1_COMMERCIAL_OK"),
        ("wan_shared_umt5_fp8", "text_encoders/umt5_xxl_fp8.safetensors", "L1_COMMERCIAL_OK"),
        ("wan21_vae", "vae/wan_2.1_vae.safetensors", "L1_COMMERCIAL_OK"),
        ("wan_clip_vision_h", "clip_vision/clip_vision_h.safetensors", "L1_COMMERCIAL_OK"),
        ("wav2vec2_zh_base", "wav2vec2/wav2vec2-zh-base.safetensors", "L1_COMMERCIAL_OK"),
        ("wav2vec2_en_large", "audio_encoders/wav2vec2-en-large.safetensors", "L1_COMMERCIAL_OK"),
    ]
    if include_l3:
        roles.append(("lab_noncommercial_patch", "noncommercial_lab_only/demo.safetensors", "L3_NON_COMMERCIAL_ONLY"))
    return {
        "schema_version": "comfy-stack-manifest/v1",
        "generated_at_utc": "2026-12-29T00:00:00Z",
        "pinned_custom_nodes": {"ComfyUI-WanVideoWrapper": "0" * 40},
        "models": [
            {
                "role_id": rid,
                "tier": "tier1",
                "hf_repo": "example/repo",
                "hf_revision": "1" * 40,
                "hf_filename": f"split/{rel}",
                "drive_rel_path": rel,
                "size_bytes": 1024,
                "sha256": sha,
                "license_id": "Apache-2.0" if tier == "L1_COMMERCIAL_OK" else "CC-BY-NC-4.0",
                "license_tier": tier,
                "commercial_use": tier == "L1_COMMERCIAL_OK",
                "l2_terms_verified": False,
                "verified_at_utc": "2026-12-29T00:00:00Z",
            }
            for rid, rel, tier in roles
        ],
    }


def test_pad_audio_to_4n_plus_1_exact_and_16k_export(tmp_path):
    src = _write_wav(tmp_path / "voice.wav", duration_s=1.5, sr=48000)
    res = pad_audio_to_4n_plus_1(
        src, tmp_path / "out48.wav", tmp_path / "out16.wav",
        fps=25, head_pad_s=0.20, tail_pad_s=0.24, max_frames=161,
    )
    assert (res["num_frames"] - 1) % 4 == 0
    assert res["head_pad_s"] >= 0.20 - 1e-4
    assert res["tail_pad_s"] >= 0.24 - 1e-4
    assert not res["exceeds_max_frames"]
    with wave.open(res["wav_48k"], "rb") as w48:
        assert w48.getframerate() == 48000 and w48.getnchannels() == 2
    with wave.open(res["wav_16k_mono"], "rb") as w16:
        assert w16.getframerate() == 16000 and w16.getnchannels() == 1

    # Exceeding max_frames emits warning without crashing
    long_src = _write_wav(tmp_path / "long.wav", duration_s=7.0, sr=48000)
    res_long = pad_audio_to_4n_plus_1(long_src, tmp_path / "long48.wav", fps=25, max_frames=161)
    assert res_long["num_frames"] > 161 and res_long["exceeds_max_frames"] is True and res_long["warning"]


def test_select_gpu_precision_tiers_and_host_ram_guard():
    # A100 40GB: bf16, sageattn, 0 swap
    a100 = select_gpu_precision(8, 40.0, 32.0)
    assert a100.node_base_precision == "bf16" and a100.node_attention_mode == "sageattn" and a100.blocks_to_swap == 0
    assert "--use-sage-attention" in a100.comfy_cli_flags

    # L4 24GB: bf16, sageattn, 14 swap
    l4 = select_gpu_precision(8, 24.0, 32.0)
    assert l4.node_base_precision == "bf16" and l4.node_attention_mode == "sageattn" and l4.blocks_to_swap == 14

    # T4 16GB High-RAM (51 GB): fp16, sdpa, 26 swap
    t4 = select_gpu_precision(7, 16.0, 51.0)
    assert t4.node_base_precision == "fp16" and t4.node_attention_mode == "sdpa" and t4.blocks_to_swap == 26
    assert "--fp16-unet" in t4.comfy_cli_flags

    # T4 16GB standard 12.7 GB RAM -> blocked to prevent Host OOM
    with pytest.raises(InsufficientHostMemoryError):
        select_gpu_precision(7, 16.0, 12.7)


def test_workflow_role_id_decoupling_node_injection_and_exclusivity(tmp_path):
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(b"fake")
    audio = _write_wav(tmp_path / "voice.wav", duration_s=1.0)
    mf = _sample_manifest(include_l3=True)

    # Biometric consent is mandatory
    with pytest.raises(BackendError, match="consent_recorded=True"):
        TalkingPortraitSpec(
            job_id="tp01", model="infinitetalk", portrait_image=portrait, audio_wav=audio,
            prompt="natural speaker in soft studio light", consent_recorded=False,
        )

    # InfiniteTalk forbids WanVideoContextOptions
    with pytest.raises(ValueError, match="WanVideoContextOptions"):
        TalkingPortraitSpec(
            job_id="tp02", model="infinitetalk", portrait_image=portrait, audio_wav=audio,
            prompt="natural speaker", consent_recorded=True, context_options={"context_length": 49},
        )

    # InfiniteTalk on T4 High-RAM writes fp16 / sdpa / 26 directly into ComfyUI node JSON
    spec_it = TalkingPortraitSpec(
        job_id="tp_it", model="infinitetalk", portrait_image=portrait, audio_wav=audio,
        prompt="natural speaker", consent_recorded=True, cc_major=7, vram_gb=16.0, host_ram_gb=51.0,
    )
    wf_it = build_talking_portrait_workflow(spec_it, mf, num_frames_override=61)
    g = wf_it["graph"]
    assert g["model"]["class_type"] == "WanVideoModelLoader"
    assert g["model"]["inputs"]["base_precision"] == "fp16"
    assert g["model"]["inputs"]["attention_mode"] == "sdpa"
    assert g["model"]["inputs"]["model"] == "i2v_14b_fp8.safetensors"
    assert g["block_swap"]["class_type"] == "WanVideoBlockSwap"
    assert g["block_swap"]["inputs"]["blocks_to_swap"] == 26
    assert g["image_embeds"]["inputs"]["colormatch"] == "hm-mvgd-hm"
    assert all(node["class_type"] != "WanVideoContextOptions" for node in g.values())

    # Wan 2.2 S2V draft_4step vs master_20step mutual exclusivity
    with pytest.raises(ValueError, match="cfg > 1.5"):
        TalkingPortraitSpec(
            job_id="s2v_bad", model="wan22_s2v", preset="draft_4step",
            portrait_image=portrait, audio_wav=audio, prompt="speaker",
            consent_recorded=True, steps=4, cfg=6.0,
        )
    with pytest.raises(ValueError, match="master_20step"):
        TalkingPortraitSpec(
            job_id="s2v_bad2", model="wan22_s2v", preset="master_20step",
            portrait_image=portrait, audio_wav=audio, prompt="speaker",
            consent_recorded=True, lora_strength=0.8,
        )

    spec_draft = TalkingPortraitSpec(
        job_id="s2v_d", model="wan22_s2v", preset="draft_4step",
        portrait_image=portrait, audio_wav=audio, prompt="speaker",
        consent_recorded=True, cc_major=8, vram_gb=40.0, host_ram_gb=64.0,
    )
    wf_d = build_talking_portrait_workflow(spec_draft, mf, num_frames_override=49)
    assert "lora" in wf_d["graph"] and wf_d["graph"]["lora"]["inputs"]["strength"] == 0.8
    assert wf_d["graph"]["sampler"]["inputs"]["steps"] == 4 and wf_d["graph"]["sampler"]["inputs"]["cfg"] == 1.0
    assert wf_d["graph"]["model"]["inputs"]["base_precision"] == "bf16"
    assert wf_d["graph"]["model"]["inputs"]["attention_mode"] == "sageattn"
    assert wf_d["graph"]["block_swap"]["inputs"]["blocks_to_swap"] == 0

    spec_master = TalkingPortraitSpec(
        job_id="s2v_m", model="wan22_s2v", preset="master_20step",
        portrait_image=portrait, audio_wav=audio, prompt="speaker",
        consent_recorded=True, cc_major=8, vram_gb=40.0, host_ram_gb=64.0,
    )
    wf_m = build_talking_portrait_workflow(spec_master, mf, num_frames_override=49)
    assert "lora" not in wf_m["graph"] and "lora" not in wf_m["graph"]["model"]["inputs"]
    assert wf_m["graph"]["sampler"]["inputs"]["steps"] == 20 and wf_m["graph"]["sampler"]["inputs"]["cfg"] == 6.0

    # Commercial mode blocks L3 roles
    with pytest.raises(BackendError, match="L3_NON_COMMERCIAL_ONLY"):
        resolve_manifest_roles(mf, ["lab_noncommercial_patch"], commercial_only=True)


def test_conform_fps_with_audio_remux_and_cli_plan(tmp_path, capsys):
    # Render a tiny 25 fps video and conform to 24 fps with lossless 48 kHz WAV remux
    src_mp4 = tmp_path / "native25.mp4"
    with Encoder(src_mp4, 64, 64, 25) as enc:
        for i in range(25):
            enc.write(np.full((64, 64, 3), (i * 8) % 255, dtype=np.uint8))
    wav = _write_wav(tmp_path / "lossless48.wav", duration_s=1.0, sr=48000)
    out_mp4 = tmp_path / "conformed24.mp4"
    res = conform_fps_with_audio_remux(src_mp4, wav, out_mp4, target_fps=24, mode="fps")
    assert Path(res["out"]).is_file()
    info = probe(out_mp4)
    num, den = map(int, info["fps"].split("/"))
    assert abs(num / den - 24.0) < 0.1
    assert int(info["sample_rate"]) == 48000

    # CLI plan test (offline HOLD)
    mf_path = tmp_path / "MANIFEST.json"
    mf_path.write_text(json.dumps(_sample_manifest()), encoding="utf-8")
    portrait = tmp_path / "p.png"
    portrait.write_bytes(b"img")
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "job_id": "cli_tp",
        "model": "infinitetalk",
        "portrait_image": str(portrait),
        "audio_wav": str(wav),
        "prompt": "editorial portrait",
        "consent_recorded": True,
    }), encoding="utf-8")
    assert cli.main(["talking-portrait", "plan", str(spec_path), "--manifest", str(mf_path), "--out", str(tmp_path / "out")]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["status"] == "HOLD" and (cli_out["num_frames"] - 1) % 4 == 0
    assert Path(cli_out["workflow_path"]).is_file()
    # Direct planner parity AND LoadAudio binds the exact padded 4n+1 WAV (NOT unpadded original!)
    direct = plan_talking_portrait(TalkingPortraitSpec.model_validate_json(spec_path.read_bytes()), mf_path, tmp_path / "out2")
    assert direct["num_frames"] == cli_out["num_frames"]
    wf_saved = json.loads(Path(direct["workflow_path"]).read_text(encoding="utf-8"))
    assert wf_saved["audio"]["inputs"]["audio"] == Path(direct["audio_pad"]["wav_16k_mono"]).name
    assert wf_saved["audio"]["inputs"]["audio"] != wav.name


def test_submit_talking_portrait_uploads_and_posts_bytes(tmp_path, monkeypatch):
    mf_path = tmp_path / "MANIFEST.json"
    mf_path.write_text(json.dumps(_sample_manifest()), encoding="utf-8")
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    wav = _write_wav(tmp_path / "orig_voice.wav", duration_s=1.0, sr=48000)
    spec = TalkingPortraitSpec(
        job_id="sub_tp", model="infinitetalk", portrait_image=portrait, audio_wav=wav,
        prompt="studio speaker", consent_recorded=True,
    )

    # Empty URL raises BackendError cleanly
    monkeypatch.delenv("REELFORGE_COMFY_URL", raising=False)
    with pytest.raises(BackendError, match="no ComfyUI URL"):
        submit_talking_portrait(spec, mf_path, tmp_path / "out_empty")

    # Mock _call to assert bytes payload, both input uploads, and prompt submission
    calls: list[tuple[str, bytes | None, str]] = []

    def _fake_call(self, path: str, data: bytes | None = None, content_type: str = "application/json") -> bytes:
        assert data is None or isinstance(data, bytes), f"expected bytes, got {type(data)}"
        calls.append((path, data, content_type))
        if path == "/prompt":
            body = json.loads(data.decode("utf-8"))
            assert body["prompt"]["audio"]["inputs"]["audio"] == "sub_tp_16k_mono.wav"
            return json.dumps({"prompt_id": "pid-12345"}).encode("utf-8")
        return b"{}"

    monkeypatch.setattr(ComfyRemoteBackend, "_call", _fake_call)
    res = submit_talking_portrait(spec, mf_path, tmp_path / "out_ok", url="https://comfy.example.com")
    assert res["status"] == "submitted" and res["prompt_id"] == "pid-12345"
    assert res["uploaded_inputs"] == ["portrait.png", "sub_tp_16k_mono.wav"]
    assert [c[0] for c in calls] == ["/upload/image", "/upload/image", "/prompt"]

    # Server node_errors raises BackendError
    def _fake_err(self, path: str, data: bytes | None = None, content_type: str = "application/json") -> bytes:
        if path == "/prompt":
            return json.dumps({"node_errors": {"model": "missing weight"}}).encode("utf-8")
        return b"{}"

    monkeypatch.setattr(ComfyRemoteBackend, "_call", _fake_err)
    with pytest.raises(BackendError, match="rejected workflow"):
        submit_talking_portrait(spec, mf_path, tmp_path / "out_err", url="https://comfy.example.com")
