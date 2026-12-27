"""Tests for ReelForge v3.1.0 Wave 2B: multi-style ideation, viral_blueprint, multi-aspect publish, smart cover, CLI/SDK/MCP."""
from __future__ import annotations

import json

import cv2
import numpy as np
import privacy_scan as ps
import pytest
from conftest import ROOT, needs_ffmpeg

from reelforge import cli
from reelforge.api import Studio
from reelforge.backends.canvas2d import Canvas2DSpec
from reelforge.crew import ideation
from reelforge.mcp_server import TOOLS as MCP_TOOLS
from reelforge.mcp_server import Server as McpServer
from reelforge.planner import viral_blueprint
from reelforge.post.audio_master import ShotFoley
from reelforge.post.master_assembler import PRESETS as CAPTION_PRESETS
from reelforge.publish import PLATFORMS, Meta, publish_all
from reelforge.publish.platforms import YouTubeLongform
from reelforge.qa.enforced_rules import lint_brief


# ==================== Ideation: Transitions Bugfix, Styles & Aspects ====================
def test_ideation_preserves_cross_transitions_on_body_shots_not_hooks():
    pack = ideation.ideate("How optical fibers trap light", track="product_craft", fmt="short", seconds=24.0)
    brief = pack["brief"]
    # Hooks never have cross-shot handle transitions
    assert all(h.get("transition") is None for h in brief["hooks"])
    # Body shots preserve match_zoom and luma_wipe (previously silently dropped at line 252)
    kinds = [s["transition"]["kind"] for s in brief["shots"] if s.get("transition")]
    assert "match_zoom" in kinds and "luma_wipe" in kinds


@pytest.mark.parametrize("style_id", [
    "blockbuster", "commercial_ad", "motion_2d", "cgi_3d",
    "anime_cel", "stick_whiteboard", "fresh_pastel", "short_drama",
])
def test_ideation_with_styles_populates_brief_foley_safe_area_and_lints(tmp_path, style_id):
    pack = ideation.ideate("How solar glass generates power", style=style_id, aspect="16:9", seconds=24.0)
    b = pack["brief"]
    assert b["width"] == 1920 and b["height"] == 1080
    assert b["platforms"] == ["youtube_longform", "x_video", "bilibili"]
    assert b["safe_area"] == {"top": 0.1, "bottom": 0.14, "left": 0.08, "right": 0.08}
    assert b["style"] in ("blockbuster", style_id)
    assert len(b["foley"]) >= 5
    for cue in b["foley"]:
        ShotFoley.model_validate(cue)
    expected_engine = "canvas2d" if style_id in ("motion_2d", "stick_whiteboard") else "auto"
    for shot in (*b["hooks"], *b["shots"]):
        assert shot["engine"] == expected_engine
        Canvas2DSpec(**shot["params"])

    brief_path = tmp_path / f"{style_id}_brief.json"
    brief_path.write_text(json.dumps(b, ensure_ascii=False), encoding="utf-8")
    assert lint_brief(brief_path)["verdict"] == "PASS"


def test_ideation_cli_style_and_1_to_1_aspect(tmp_path, capsys):
    out = tmp_path / "ideate_sq"
    rc = ideation.main(["--topic", "Cold brew extraction", "--style", "commercial_ad", "--aspect", "1:1", "--out", str(out)])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["style"] == "commercial_ad" and summary["aspect"] == "1:1"
    brief = json.loads((out / "brief.json").read_text(encoding="utf-8"))
    assert (brief["width"], brief["height"]) == (1080, 1080)
    assert brief["platforms"] == ["x_video", "bilibili", "xiaohongshu_douyin"]


# ==================== Viral Blueprint: Foley Wiring, Styles & Aspects ====================
def test_viral_blueprint_wires_brief_foley_style_and_aspect(tmp_path, capsys):
    out = tmp_path / "vp"
    rc = viral_blueprint.main([
        "--topic", "Why glaciers glow blue", "--style", "anime_cel", "--aspect", "16:9", "--out", str(out),
    ])
    assert rc == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["style"] == "anime_cel" and summary["aspect"] == "16:9"
    brief = json.loads((out / "brief.json").read_text(encoding="utf-8"))
    assert (brief["width"], brief["height"]) == (1920, 1080)
    assert brief["style"] == "anime_cel"
    assert len(brief["foley"]) == len(brief["shots"]) + 2  # hook-a, hook-b, + all body shots
    assert all(c["at_s"] == 0.0 for c in brief["foley"])
    foley_shot_ids = [c["shot_id"] for c in brief["foley"]]
    assert "hook-a" in foley_shot_ids and "hook-b" in foley_shot_ids
    for cue in brief["foley"]:
        sf = ShotFoley.model_validate(cue)
        assert sf.kind == "anime_impact"
    assert (out / "foley_cues.json").is_file()

    # Default (no style) also wires valid ShotFoley cues into brief["foley"] with relative at_s=0.0 for A & B hooks
    plain = viral_blueprint.build_viral_blueprint("How rainbows form")
    assert len(plain["brief"]["foley"]) == len(plain["foley_cues"]) + 1
    assert all(c["at_s"] == 0.0 for c in plain["brief"]["foley"])
    for cue in plain["brief"]["foley"]:
        ShotFoley.model_validate(cue)


def test_foley_offsets_are_relative_and_cover_both_ab_hooks():
    # Ideation: motion_2d, 12s -> relative at_s == 0.0 for all shot-bound cues and both hook-a & hook-b covered
    id_pack = ideation.ideate("How gyroscopes stabilize", style="motion_2d", seconds=12.0)
    id_foley = id_pack["brief"]["foley"]
    assert id_foley and all(c["at_s"] == 0.0 for c in id_foley if c.get("shot_id"))
    id_sids = {c["shot_id"] for c in id_foley}
    assert {"hook-a", "hook-b", "shot-02"} <= id_sids

    # Viral blueprint: stick_whiteboard -> relative at_s == 0.0 and both hook-a & hook-b covered
    vp = viral_blueprint.build_viral_blueprint("Why bridges arch", style="stick_whiteboard")
    vp_foley = vp["brief"]["foley"]
    assert vp_foley and all(c["at_s"] == 0.0 for c in vp_foley if c.get("shot_id"))
    vp_sids = {c["shot_id"] for c in vp_foley}
    assert {"hook-a", "hook-b", "shot-02"} <= vp_sids


# ==================== Publish: Multi-Aspect & Smart Cover ====================
def test_meta_cover_mode_quiet_and_multi_aspect_prechecks():
    m_def = Meta(title="Test")
    assert m_def.cover_mode == "fixed"
    assert "cover_mode" not in m_def.model_dump()  # Quiet NEW omits default
    m_smart = Meta(title="Test", cover_mode="smart")
    assert m_smart.model_dump()["cover_mode"] == "smart"

    # YouTubeLongform allows 16:9 only
    base = {
        "width": 1920, "height": 1080, "fps": 24.0, "cfr": True, "frames": 240, "duration_s": 10.0,
        "bytes": 1_000_000, "container": "mp4", "codec": "h264", "pix_fmt": "yuv420p",
        "audio_codec": "aac", "sample_rate": 48000, "channels": 2, "sha256": "a" * 64,
    }
    assert not [r for r in YouTubeLongform().precheck(base, m_def) if not r.ok]
    assert "aspect ratio" in [r.check for r in YouTubeLongform().precheck({**base, "width": 1080, "height": 1080}, m_def) if not r.ok]
    assert PLATFORMS["x_video"].aspects == ("9:16", "16:9", "1:1")
    assert PLATFORMS["youtube_shorts"].aspects == ("9:16",)


@needs_ffmpeg
def test_publish_all_smart_cover_picks_sharp_frame_and_falls_back(make_video, tmp_path):
    # First 12 frames are flat blank gray; frames 12..29 have crisp high-contrast checkerboard
    blank = np.full((960, 540, 3), 120, dtype=np.uint8)
    sharp = np.full((960, 540, 3), 40, dtype=np.uint8)
    for y in range(60, 900, 40):
        for x in range(40, 500, 40):
            if ((x // 40) + (y // 40)) % 2 == 0:
                cv2.rectangle(sharp, (x, y), (x + 36, y + 36), (225, 225, 225), -1)
    film = make_video([blank] * 12 + [sharp] * 18, audio="sine=frequency=300")

    out_smart = tmp_path / "pkg_smart"
    meta_smart = Meta(title="Smart cover test", cover_s=0.0, cover_mode="smart")
    publish_all(film, meta_smart, out_smart, ["bilibili"], dry_run=True)
    manifest = json.loads((out_smart / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["cover"]["frame"] >= 12  # skipped blank opening frames

    # All-blank video gracefully falls back to cover_s without crashing
    blank_film = make_video([blank] * 24, audio="sine=frequency=300")
    out_fb = tmp_path / "pkg_fb"
    publish_all(blank_film, Meta(title="Fallback test", cover_s=0.25, cover_mode="smart"), out_fb, ["bilibili"], dry_run=True)
    manifest_fb = json.loads((out_fb / "manifest.json").read_text(encoding="utf-8"))
    assert manifest_fb["cover"]["frame"] == 6


# ==================== CLI, SDK & MCP ====================
def test_cli_styles_and_caption_presets(capsys):
    assert "styles" in cli.TOOLS
    assert cli.main(["styles", "--json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert len(data["styles"]) == 22 and len(data["aliases"]) == 14

    # Verify --caption-style help lists every expanded preset
    with pytest.raises(SystemExit) as exc:
        cli.main(["assemble", "--help"])
    assert exc.value.code == 0
    help_text = capsys.readouterr().out
    for preset_name in CAPTION_PRESETS:
        assert preset_name in help_text


def test_studio_sdk_styles_ideate_and_make_style(tmp_path):
    s = Studio(tmp_path, hw={"effective_local_tier": "cpu_only"})
    all_styles = s.styles()
    assert len(all_styles) == 22

    # Default style="explainer_edu" works cleanly and stays HOLD
    res_def = s.ideate("How lenses focus light")
    assert res_def["status"] == "HOLD" and res_def["track"] == "explainer_edu"

    # Explicit StylePack + aspect + out writes files and stays HOLD
    out_id = tmp_path / "ideate_out"
    res_st = s.ideate("How lenses focus light", style="stick_whiteboard", aspect="16:9", out=out_id)
    assert res_st["status"] == "HOLD" and res_st["style"] == "stick_whiteboard" and (out_id / "brief.json").is_file()


def test_mcp_six_tools_lock_and_plan_style(tmp_path):
    assert len(MCP_TOOLS) == 8
    root = tmp_path / "mcp_root"
    root.mkdir()
    srv = McpServer(root)
    res = srv.handle({
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "reelforge_plan_brief", "arguments": {"template": "Water Waves", "style": "blockbuster", "out": "plan_bb"}},
    })
    assert "error" not in res
    content = res["result"]["structuredContent"]
    assert content["status"] == "HOLD"
    brief = json.loads((root / "plan_bb/brief.json").read_text(encoding="utf-8"))
    assert brief["style"] == "blockbuster"
    assert brief["safe_area"] == {"top": 0.12, "bottom": 0.25, "left": 0.08, "right": 0.19}

    # Passing style with brief (instead of template) is rejected cleanly
    bad = srv.handle({
        "jsonrpc": "2.0", "id": 2, "method": "tools/call",
        "params": {"name": "reelforge_plan_brief", "arguments": {"brief": "plan_bb/brief.json", "style": "blockbuster", "out": "plan_bad"}},
    })
    assert bad["error"]["code"] == -32602


def test_wave2b_files_pass_privacy_scan():
    targets = [
        ROOT / "reelforge/crew/ideation.py",
        ROOT / "reelforge/planner/viral_blueprint.py",
        ROOT / "reelforge/publish/base.py",
        ROOT / "reelforge/publish/platforms.py",
        ROOT / "reelforge/publish/package.py",
        ROOT / "reelforge/cli.py",
        ROOT / "reelforge/api.py",
        ROOT / "reelforge/mcp_server.py",
        ROOT / "tests/test_publish.py",
        ROOT / "tests/test_v31_multistyle_planners.py",
    ]
    for path in targets:
        assert ps.scan_text(path.read_text(encoding="utf-8")) == [], f"privacy finding in {path.name}"
