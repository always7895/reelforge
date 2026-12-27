"""ReelForge v6.3.0 Module (e): SAM 3 (L2 gated) + Real-ESRGAN (L1) Enhance & Matte Stage Bridge tests."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from reelforge import cli
from reelforge.backends.enhance_stage import EnhanceStageSpec, plan_enhance_stage, run_enhance_stage
from reelforge.backends.registry import model_license
from reelforge.media import probe
from reelforge.qa.enforced_rules import export_schema


def _make_clip(path: Path, frames: int = 10, w: int = 160, h: int = 240, fps: int = 12) -> Path:
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
    for i in range(frames):
        fr = np.full((h, w, 3), 24, dtype=np.uint8)
        cv2.circle(fr, (80 + i * 2, 120), 36, (220, 160, 80), -1)
        vw.write(fr)
    vw.release()
    return path


def test_sam3_l2_license_gate_and_l1_commercial_allow(tmp_path: Path):
    lic = model_license("sam3")
    assert lic.tier == "L2" and lic.commercial_use == "unknown" and lic.license_id == "Meta-SAM-License"
    schema = export_schema("licenses")
    assert "sam3" in schema["tiers"]["L2"]

    clip = _make_clip(tmp_path / "in.mp4")

    # Commercial SAM 3 without confirm_l2_rights is strictly blocked
    spec_blocked = EnhanceStageSpec(
        clip=clip,
        out_dir=tmp_path / "blocked",
        matte_backend="sam3",
        upscale_backend="realesrgan",
        intended_use="commercial",
        confirm_l2_rights=False,
    )
    plan_b = plan_enhance_stage(spec_blocked)
    assert plan_b["status"] == "RIGHTS_BLOCKED"
    assert any("L2_RIGHTS_CONFIRMATION_REQUIRED" in b for b in plan_b["blocks"])

    # L1 sam2_birefnet + realesrgan passes cleanly in commercial mode
    spec_l1 = EnhanceStageSpec(
        clip=clip,
        out_dir=tmp_path / "l1_ok",
        matte_backend="sam2_birefnet",
        upscale_backend="realesrgan",
        intended_use="commercial",
        execution_mode="dry_run_bundle",
    )
    res_l1 = run_enhance_stage(spec_l1)
    assert res_l1["status"] == "HOLD" and res_l1["execution"] == "PACKAGED_HOLD"
    assert (tmp_path / "l1_ok" / "enhance_manifest.json").is_file()


def test_enhance_stage_cpu_fallback_conserves_exact_frames_and_cli(tmp_path: Path, capsys):
    clip = _make_clip(tmp_path / "src.mp4", frames=10, w=160, h=240, fps=12)
    out_dir = tmp_path / "cpu_out"
    spec = EnhanceStageSpec(
        clip=clip,
        out_dir=out_dir,
        matte_backend="sam2_birefnet",
        upscale_backend="cpu_lanczos_unsharp",
        scale=2,
        execution_mode="local_cpu_fallback",
        intended_use="commercial",
    )
    res = run_enhance_stage(spec)
    assert res["execution"] == "LOCAL_CPU_FALLBACK_DONE"
    up_mp4 = Path(res["upscale"]["output"])
    matte_mp4 = Path(res["matte"]["matte_video"])
    assert up_mp4.is_file() and matte_mp4.is_file() and (out_dir / "src.matte.json").is_file()
    sidecar = json.loads((out_dir / "src.matte.json").read_text(encoding="utf-8"))
    assert sidecar["backend"] == "cpu_otsu_fallback" and sidecar["requested_backend"] == "sam2_birefnet"
    info = probe(up_mp4)
    assert (info["width"], info["height"], info["frames"]) == (320, 480, 10)
    assert probe(matte_mp4)["frames"] == 10

    # CLI blocks commercial sam3 without --confirm-l2-rights (exit 2)
    assert cli.main(["enhance-stage", str(clip), "--out", str(tmp_path / "cli_blk"), "--matte", "sam3", "--json"]) == 2
    blk = json.loads(capsys.readouterr().out)
    assert blk["status"] == "RIGHTS_BLOCKED"
