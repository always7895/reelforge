"""ReelForge v7.0.0 Modules 6 & 7: motion_bridge magenta-sentinel camera, 7-stage Director & comfy-stack tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from reelforge import cli
from reelforge.backends import comfy_stack
from reelforge.director import (
    STAGE_ORDER,
    DirectorProject,
    director_status,
    run_director,
    verify_receipt_chain,
)
from reelforge.post.motion_bridge import (
    MotionSpec,
    SubtitleCue,
    render_motion_spec,
    safe_zoom_pan_frame,
    safe_zoom_pan_trajectory,
    wrap_without_orphans,
)


def test_motion_bridge_magenta_sentinel_zero_leak_and_antialias_split():
    # Source frame has NO magenta pixels anywhere (strictly muted green/blue gradient)
    h, w = 240, 320
    yy, xx = np.mgrid[0:h, 0:w]
    src = np.stack([
        (40 + (xx * 100) // w).astype(np.uint8),
        (90 + (yy * 100) // h).astype(np.uint8),
        (30 + ((xx + yy) * 60) // (w + h)).astype(np.uint8),
    ], axis=-1)
    magenta = (255, 0, 255)

    # Wide pan + rotation trajectory solved with single smooth shot-wide K_env (r_k=4 px)
    traj = [
        {"dx": -0.18, "dy": -0.12, "z": 1.0, "theta_deg": -5.0},
        {"dx": 0.0, "dy": 0.0, "z": 1.05, "theta_deg": 0.0},
        {"dx": 0.20, "dy": 0.14, "z": 1.1, "theta_deg": 6.0},
    ]
    k_env, resolved = safe_zoom_pan_trajectory(w, h, traj, kernel_radius_px=4.0)
    assert k_env > 1.0

    for pt in resolved:
        out, meta = safe_zoom_pan_frame(
            src,
            dx=pt["dx"], dy=pt["dy"], zoom=pt["z_requested"], theta_deg=pt["theta_deg"],
            k_env=k_env, border_value=magenta, return_meta=True,
        )
        assert meta["border_mode"] == "BORDER_CONSTANT"
        # Assert ZERO magenta sentinel pixels leaked anywhere in output (including all 4 borders!)
        is_magenta = (out[..., 0] >= 250) & (out[..., 1] <= 5) & (out[..., 2] >= 250)
        assert int(is_magenta.sum()) == 0, f"magenta leak detected: {int(is_magenta.sum())} pixels"
        assert meta["interpolation"] == "INTER_LANCZOS4"

    # Downsampling (out_size much smaller than effective source crop -> sample_ratio > 1.05) triggers INTER_AREA
    down, meta_down = safe_zoom_pan_frame(
        src, dx=0.0, dy=0.0, zoom=1.0, out_size=(120, 90), border_value=magenta, return_meta=True,
    )
    assert down.shape[:2] == (90, 120)
    assert meta_down["interpolation"] == "INTER_AREA"

    # Impossible out-of-bounds offset raises ValueError
    with pytest.raises(ValueError, match="safe kernel-radius bounds"):
        safe_zoom_pan_trajectory(w, h, [{"dx": 0.495, "dy": 0.0, "z": 1.0}], kernel_radius_px=4.0)


def test_motion_bridge_orphan_wrap_and_render_spec(tmp_path):
    # Prevent dangling 1-char CJK orphan on second line (17 chars with max 16 -> 15 + 2 instead of 16 + 1)
    lines = wrap_without_orphans("這是一段用來測試防止單字孤立的字幕句", max_chars_per_line=16)
    assert len(lines) == 2 and len(lines[-1]) >= 2

    spec = MotionSpec(
        width=240, height=320, fps=12, duration_s=1.0,
        cues=(SubtitleCue(text="清晰的畫面與文字", emphasis_line="Frameless Sub", start_s=0.0, end_s=1.0),),
        suppress_during_ranges=((0.6, 1.0),),
    )
    out_mp4 = tmp_path / "motion.mp4"
    res = render_motion_spec(spec, out_mp4)
    assert Path(res["out"]).is_file()
    assert res["min_subtitle_wcag"] >= 7.0
    assert res["suppressed_frames"] >= 4
    assert res["renderer_used"] == "pillow" and res["renderer_fallback_reason"] == ""

    # Requesting playwright reports honest Pillow fallback rather than claiming playwright ran
    spec_pw = spec.model_copy(update={"renderer": "playwright"})
    res_pw = render_motion_spec(spec_pw, tmp_path / "motion_pw.mp4")
    assert res_pw["renderer_requested"] == "playwright" and res_pw["renderer_used"] == "pillow"
    assert res_pw["renderer"] == "pillow" and res_pw["renderer_fallback_reason"]


def test_director_7_stage_receipt_chain_and_hard_locks(tmp_path, capsys):
    # Hard locks cannot be bypassed
    with pytest.raises(ValueError, match="auto_publish_allowed"):
        DirectorProject(project_id="p1", topic="demo", auto_publish_allowed=True)
    with pytest.raises(ValueError, match="approve_spend"):
        DirectorProject(project_id="p1", topic="demo", approve_spend=True)

    proj = DirectorProject(project_id="omni_demo", topic="clean room editorial short")
    out_dir = tmp_path / "director_out"
    chain = run_director(proj, out_dir)
    assert chain["stage_count"] == len(STAGE_ORDER) == 7
    assert chain["status"] == "HOLD"
    assert chain["auto_publish_allowed"] is False and chain["approve_spend"] is False

    st = director_status(out_dir)
    assert st["current_stage"] == "HOLD_BUNDLE"
    ver = verify_receipt_chain(out_dir)
    assert ver["verdict"] == "PASS" and ver["stages_verified"] == 7

    # Tampering with a stage artifact breaks cryptographic verification
    art = out_dir / "stages" / "02_script_bible.json"
    art.write_text(json.dumps({"bible_ready": False}), encoding="utf-8")
    ver_bad = verify_receipt_chain(out_dir)
    assert ver_bad["verdict"] == "FAIL" and any("ARTIFACT_TAMPERED" in f for f in ver_bad["fails"])

    # CLI run & verify round-trip
    proj_file = tmp_path / "proj.json"
    proj_file.write_text(json.dumps({"project_id": "cli_p", "topic": "clean room test"}), encoding="utf-8")
    cli_dir = tmp_path / "cli_out"
    assert cli.main(["director", "run", str(proj_file), "--out", str(cli_dir)]) == 0
    capsys.readouterr()
    assert cli.main(["director", "verify", "--out", str(cli_dir)]) == 0
    assert json.loads(capsys.readouterr().out)["verdict"] == "PASS"


def test_comfy_stack_lfs_parser_license_audit_mount_yaml_and_storage(tmp_path, capsys):
    # 1. Dual oid / sha256 LFS parser with strict 64-hex assertion
    h1 = "a" * 64
    h2 = "b" * 64
    assert comfy_stack.parse_hf_lfs_sha256({"path": "x", "lfs": {"oid": h1}}) == h1
    assert comfy_stack.parse_hf_lfs_sha256({"path": "x", "lfs": {"sha256": f"sha256:{h2}"}}) == h2
    with pytest.raises(ValueError, match="64 hex"):
        comfy_stack.parse_hf_lfs_sha256({"path": "x", "lfs": {"oid": "short"}})

    # 2. Manifest containing L1, unverified L2, verified L2, and L3
    mf_data = {
        "schema_version": "comfy-stack-manifest/v1",
        "generated_at_utc": "2026-12-29T00:00:00Z",
        "pinned_custom_nodes": {"ComfyUI-WanVideoWrapper": "1" * 40},
        "models": [
            {
                "role_id": "wan_l1", "tier": "tier1", "hf_repo": "org/a", "hf_revision": "1" * 40,
                "hf_filename": "a.safetensors", "drive_rel_path": "diffusion_models/a.safetensors",
                "size_bytes": 10 * 1024**3, "sha256": h1, "license_id": "Apache-2.0",
                "license_tier": "L1_COMMERCIAL_OK", "commercial_use": True, "l2_terms_verified": False,
            },
            {
                "role_id": "ltx_l2_unverified", "tier": "tier2", "hf_repo": "org/b", "hf_revision": "1" * 40,
                "hf_filename": "b.safetensors", "drive_rel_path": "diffusion_models/b.safetensors",
                "size_bytes": 5 * 1024**3, "sha256": h2, "license_id": "Community-L2",
                "license_tier": "L2_CONDITIONAL", "commercial_use": False, "l2_terms_verified": False,
            },
            {
                "role_id": "lab_l3", "tier": "tier4", "hf_repo": "org/c", "hf_revision": "1" * 40,
                "hf_filename": "c.safetensors", "drive_rel_path": "noncommercial_lab_only/c.safetensors",
                "size_bytes": 2 * 1024**3, "sha256": h1, "license_id": "CC-BY-NC-4.0",
                "license_tier": "L3_NON_COMMERCIAL_ONLY", "commercial_use": False, "l2_terms_verified": False,
            },
        ],
    }
    mf_path = tmp_path / "MANIFEST.json"
    mf_path.write_text(json.dumps(mf_data), encoding="utf-8")

    # commercial_only blocks BOTH L3 and unverified L2
    aud = comfy_stack.audit_manifest(mf_path, commercial_only=True)
    assert aud["verdict"] == "FAIL"
    blocked_roles = {b["role_id"] for b in aud["blocked"]}
    assert blocked_roles == {"ltx_l2_unverified", "lab_l3"}

    # Even with allow_l2_conditional=True, unverified L2 stays blocked; once verified (and L3 absent), PASS!
    aud2 = comfy_stack.audit_manifest(mf_path, commercial_only=True, allow_l2_conditional=True)
    assert "ltx_l2_unverified" in {b["role_id"] for b in aud2["blocked"]}
    mf_verified = json.loads(json.dumps(mf_data))
    mf_verified["models"] = [m for m in mf_verified["models"] if m["role_id"] != "lab_l3"]
    mf_verified["models"][1]["l2_terms_verified"] = True
    assert comfy_stack.audit_manifest(mf_verified, commercial_only=True, allow_l2_conditional=True)["verdict"] == "PASS"

    # 3. mount-yaml places hot_ssd first, emits all 10+ keys, and physically excludes noncommercial_lab_only
    yml_text = comfy_stack.build_mount_yaml(
        mf_path, models_root="/mnt/drive/models", hot_ssd_dir="/tmp/hot_ssd", commercial_only=True,
    )
    parsed = yaml.safe_load(yml_text)
    assert list(parsed.keys()) == ["hot_ssd", "drive_models"]
    for key in ("diffusion_models", "unet", "text_encoders", "clip", "vae", "loras", "clip_vision", "audio_encoders", "wav2vec2", "model_patches", "controlnet"):
        assert key in parsed["drive_models"] and key in parsed["hot_ssd"]
    assert "noncommercial_lab_only" not in parsed["drive_models"]

    # 4. Non-destructive storage planner enforces >= 20 GB headroom buffer
    plan_ok = comfy_stack.plan_stack_storage(mf_path, free_gb=50.0, buffer_gb=20.0)
    assert plan_ok["verdict"] == "PASS" and plan_ok["deletions_allowed"] is False
    plan_low = comfy_stack.plan_stack_storage(mf_path, free_gb=25.0, buffer_gb=20.0)
    assert plan_low["verdict"] == "FAIL" and any("INSUFFICIENT_FREE_STORAGE" in f for f in plan_low["fails"])

    # 5. CLI audit returns exit code 1 when commercial_only blocks L3
    assert cli.main(["comfy-stack", "audit", "--manifest", str(mf_path), "--commercial-only"]) == 1
    assert json.loads(capsys.readouterr().out)["verdict"] == "FAIL"

    # 6. query_hf_paths_info validates repo_id and URL-encodes revision
    with pytest.raises(ValueError, match="invalid Hugging Face repo_id"):
        comfy_stack.query_hf_paths_info("bad/repo/../../etc", ["a.safetensors"])
