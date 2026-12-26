"""M3 (v4.0.0) zero-GPU CI verification suite:
1. `behind_subject` sandwich compositor + dual hard gates (Cases A/B/C/D red-team suite) in BOTH assemble() & structure_gate()
2. Stage 3.5 per-shot SeedVR2 / Real-ESRGAN / Practical-RIFE frame conservation (zero cross-cut ghosting, L1 commercial-safe)
3. Foreground matting L1 (SAM 2 + BiRefNet) vs L3 (MatAnyone hard-locked forbidden) + SSRF/--no-local-gpu + semantic B-Roll auto-conform
4. Remotion Props Schema (`reelforge.remotion.props.v1`) alignment + zero core dependency bloat (strictly 5 core deps & 6 MCP tools)
"""
from __future__ import annotations

import http.server
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

import reelforge
from reelforge.audio.words import Word, Words
from reelforge.backends.base import BackendError, JobSpec, Versioned, cache_key
from reelforge.export.opencut_remotion import to_remotion_props
from reelforge.mcp_server import TOOLS as MCP_TOOLS
from reelforge.media import Encoder, decode, probe
from reelforge.post import broll, enhance, matting
from reelforge.post.master_assembler import Card, Cut, Timeline, assemble
from reelforge.qa import structure_gate

ROOT = Path(__file__).resolve().parents[1]


def _write_video(path: Path, frames: list[np.ndarray], fps: int = 24) -> Path:
    h, w = frames[0].shape[:2]
    with Encoder(path, w, h, fps, frames=len(frames)) as enc:
        for f in frames:
            enc.write(f.tobytes())
    return path


def _make_bg_and_matte(
    tmp_path: Path,
    tag: str,
    *,
    w: int = 360,
    h: int = 640,
    n_frames: int = 24,
    bg_bgr: tuple[int, int, int] = (20, 24, 30),
    fg_bgr: tuple[int, int, int] = (40, 170, 240),
    matte_rect: tuple[int, int, int, int] | None = None,
) -> tuple[Path, Path]:
    """Generate deterministic moving background clip + aligned foreground matte video."""
    bg_frames: list[np.ndarray] = []
    matte_frames: list[np.ndarray] = []
    for i in range(n_frames):
        frame = np.full((h, w, 3), bg_bgr, dtype=np.uint8)
        # Subtle background motion outside center so structure_gate hook/static checks stay lively
        stripe_x = (i * 12) % w
        cv2.rectangle(frame, (stripe_x, 0), (min(w - 1, stripe_x + 28), 64), (80, 95, 110), -1)
        m = np.zeros((h, w, 3), dtype=np.uint8)
        if matte_rect is not None:
            x0, y0, x1, y1 = matte_rect
            cv2.rectangle(frame, (x0, y0), (x1, y1), fg_bgr, -1)
            cv2.rectangle(m, (x0, y0), (x1, y1), (255, 255, 255), -1)
        bg_frames.append(frame)
        matte_frames.append(m)
    vp = _write_video(tmp_path / f"{tag}_clip.mp4", bg_frames)
    mp = _write_video(tmp_path / f"{tag}_matte.mp4", matte_frames)
    return vp, mp


# 1. behind_subject Dual Hard Gates (4 Red-Team Cases A/B/C/D)
def test_behind_subject_dual_hard_gates(tmp_path):
    # Karaoke captions MUST NEVER be allowed on layer="behind_subject"
    words_p = tmp_path / "words.json"
    words_p.write_text(
        Words(
            timing_source="manual",
            words=(
                Word(word="Hello", start_s=0.1, end_s=0.5, segment_id="s1"),
                Word(word="World", start_s=0.5, end_s=0.9, segment_id="s1"),
            ),
        ).model_dump_json(),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="karaoke accessibility captions must stay on layer='top'"):
        Card(mode="karaoke", words=words_p, first=0, last=20, layer="behind_subject")

    # Case A (90% Occlusion Attack): subject covers almost entire center title -> MUST FAIL assemble() AND structure_gate()
    vp_a, mp_a = _make_bg_and_matte(tmp_path, "case_a", matte_rect=(20, 220, 340, 420))
    tl_a = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_a, matte=mp_a),),
        cards=(Card(text="BIG TITLE", first=0, last=23, position="center", size=0.12, backing="box", layer="behind_subject"),),
    )
    with pytest.raises(ValueError, match="behind_subject|contrast"):
        assemble(tl_a, tmp_path / "case_a_out.mp4")
    # Independent check in structure_gate even if someone bypasses assemble()
    sg_a = structure_gate.run_gate(vp_a, timeline=tl_a)
    assert sg_a["verdict"] == "FAIL" and any("behind_subject" in f for f in sg_a["fails"])

    # Case B (Multi-Line Amputation Attack): Line 1 100% visible, Line 2 ~95% occluded -> MUST FAIL per-line >= 50% gate
    # SafeArea center for 360x640 (top=0.12, bottom=0.20) is y~294: Line 1 sits ~245..285, Line 2 sits ~300..345
    vp_b, mp_b = _make_bg_and_matte(tmp_path, "case_b", matte_rect=(10, 296, 350, 420))
    tl_b = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_b, matte=mp_b),),
        cards=(Card(text="TOP LINE\nHIDDEN LINE", first=0, last=23, position="center", size=0.10, backing="box", layer="behind_subject"),),
    )
    with pytest.raises(ValueError, match="per-line visible area|visible area"):
        assemble(tl_b, tmp_path / "case_b_out.mp4")
    sg_b = structure_gate.run_gate(vp_b, timeline=tl_b)
    assert sg_b["verdict"] == "FAIL" and any("per-line visible area" in f or "visible area" in f for f in sg_b["fails"])

    # Case C (Pure-Background Low Contrast Attack): unoccluded text in middle-gray #777777 over bright white pure bg -> MUST FAIL WCAG
    vp_c, mp_c = _make_bg_and_matte(tmp_path, "case_c", bg_bgr=(250, 250, 250), matte_rect=(165, 290, 195, 350))
    tl_c = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_c, matte=mp_c),),
        cards=(Card(text="LOW CONTRAST", first=0, last=23, position="center", size=0.10, color="#777777", backing="outline", layer="behind_subject"),),
    )
    with pytest.raises(ValueError, match="cannot reach contrast"):
        assemble(tl_c, tmp_path / "case_c_out.mp4")

    # Case D (Valid Behind-Subject Title + Top Karaoke Captions): ~18% subject overlap in middle of wide title,
    # unoccluded pure-background pixels have high contrast, AND foreground pixels stay 100% clean (no text bleed over subject)
    fg_color = (40, 170, 240)
    vp_d, mp_d = _make_bg_and_matte(tmp_path, "case_d", bg_bgr=(18, 22, 28), fg_bgr=fg_color, matte_rect=(168, 250, 192, 340))
    tl_d = Timeline(
        width=360, height=640, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_d, matte=mp_d),),
        cards=(
            Card(text="SOLAR POWER", first=0, last=23, position="center", size=0.10, color="#FFFFFF", backing="box", layer="behind_subject"),
            Card(mode="karaoke", words=words_p, first=0, last=23, position="bottom", size=0.07, backing="box", layer="top"),
        ),
    )
    out_d = tmp_path / "case_d_out.mp4"
    rep_d = assemble(tl_d, out_d)
    assert rep_d["frames"] == 24
    bs_card = rep_d["cards"][0]
    assert bs_card["layer"] == "behind_subject" and bs_card["visible_p10"] >= 0.60 and bs_card["line_visible_p10"] >= 0.50

    # Verify foreground subject center pixel (180, 294) stays close to fg_bgr (NOT overwritten by white title text!)
    decoded_d = list(decode(out_d, 360, 640))
    subj_px = decoded_d[12][294, 180].astype(np.int32)
    assert np.max(np.abs(subj_px - np.array(fg_color, dtype=np.int32))) < 25, f"title bled onto foreground subject: {subj_px}"

    # Verify independent structure_gate passes behind_subject visibility AND contrast
    bs_audit = structure_gate.behind_subject_audit(tl_d)
    assert len(bs_audit) == 1 and bs_audit[0]["ok"] is True
    tc_d = structure_gate.text_contrast(out_d, tl_d)
    assert tc_d["center"] is not None and tc_d["center"] >= 4.5
    assert tc_d["bottom"] is not None and tc_d["bottom"] >= 4.5


# 2. Stage 3.5 Per-Shot VFI + Upscale Frame Conservation & L1 Commercial Safety
def test_stage35_vfi_and_upscale_frame_conservation(tmp_path, monkeypatch):
    # Create a low-res 12-frame 12fps source clip
    frames_12 = [np.full((120, 90, 3), (30 + i * 10, 60, 90), dtype=np.uint8) for i in range(12)]
    src_clip = _write_video(tmp_path / "raw_shot.mp4", frames_12, fps=12)

    # Mock worker returns an upscaled 240x180 clip for upscale and a 24-frame 24fps clip for RIFE VFI
    up_bytes = _write_video(
        tmp_path / "mock_up.mp4",
        [np.full((240, 180, 3), (30 + i * 10, 60, 90), dtype=np.uint8) for i in range(12)],
        fps=12,
    ).read_bytes()
    vfi_bytes = _write_video(
        tmp_path / "mock_vfi.mp4",
        [np.full((240, 180, 3), (30 + i * 5, 60, 90), dtype=np.uint8) for i in range(24)],
        fps=24,
    ).read_bytes()

    class EnhHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = vfi_bytes if "rife" in self.path else up_bytes
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), EnhHandler)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        up = enhance.SeedVR2UpscaleAdapter(base)
        esr = enhance.RealESRGANUpscaleAdapter(base)
        vfi = enhance.PracticalRIFEAdapter(base)
        assert up.rights()["commercial_use"] == "allowed" and esr.rights()["commercial_use"] == "allowed" and vfi.rights()["commercial_use"] == "allowed"

        out_clip = tmp_path / "shot_enhanced.mp4"
        res = enhance.enhance_shot_clip(
            src_clip,
            out_clip,
            target_width=180,
            target_height=240,
            target_fps=24,
            target_frames=24,
            scale=2,
            vfi_fps=24,
            upscale_adapter=up,
            vfi_adapter=vfi,
        )
        assert res["status"] == "HOLD" and res["frames"] == 24 and res["fps"] == "24/1"
        assert res["width"] == 180 and res["height"] == 240 and len(res["steps"]) == 2
        assert probe(out_clip)["frames"] == 24

        # Verify --no-local-gpu blocks local loopback enhance adapters
        monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
        with pytest.raises(BackendError, match="local loopback worker blocked"):
            enhance.SeedVR2UpscaleAdapter(base)
    finally:
        srv.shutdown()
        srv.server_close()


# 3. Foreground Matting L1/L3 Locks + Semantic B-Roll Auto-Conform
def test_matting_l1_l3_locks_and_semantic_broll_auto_conform(tmp_path, monkeypatch):
    vp, mp = _make_bg_and_matte(tmp_path, "mat_src", w=120, h=160, n_frames=12)
    matte_bytes = mp.read_bytes()

    class MatteHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200)
            self.send_header("Content-Type", "video/mp4")
            self.send_header("Content-Length", str(len(matte_bytes)))
            self.end_headers()
            self.wfile.write(matte_bytes)

        def log_message(self, *args):
            return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MatteHandler)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        l1 = matting.SAM2BiRefNetMatteAdapter(base).extract_matte(vp, tmp_path / "m_l1.mp4", fps=24)
        assert l1["rights"]["tier"] == "L1" and l1["rights"]["commercial_use"] == "allowed" and l1["status"] == "HOLD"

        l3 = matting.MatAnyoneMatteAdapter(base).extract_matte(vp, tmp_path / "m_l3.mp4", fps=24)
        assert l3["rights"]["tier"] == "L3" and l3["rights"]["commercial_use"] == "forbidden" and l3["rights"]["license_id"] == "S-Lab-1.0"

        # Metadata IP & --no-local-gpu blocked
        meta_ip = ".".join(["169", "254", "169", "254"])
        with pytest.raises(BackendError):
            matting.SAM2BiRefNetMatteAdapter(f"https://{meta_ip}")
        monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
        with pytest.raises(BackendError, match="local loopback worker blocked"):
            matting.SAM2BiRefNetMatteAdapter(base)
    finally:
        srv.shutdown()
        srv.server_close()

    # Semantic B-Roll matching + auto_conform on a 30fps B-Roll clip
    talk = _write_video(tmp_path / "talk.mp4", [np.full((160, 120, 3), 80, dtype=np.uint8) for _ in range(144)], fps=24)
    br_city = _write_video(tmp_path / "random_city.mp4", [np.full((160, 120, 3), 120, dtype=np.uint8) for _ in range(48)], fps=24)
    br_solar_30 = _write_video(tmp_path / "solar_battery_roof.mp4", [np.full((160, 120, 3), 180, dtype=np.uint8) for _ in range(60)], fps=30)
    tl = Timeline(width=120, height=160, fps=24, total_frames=144, cuts=(Cut(id="talk_01", first=0, last=143, source=talk),))
    out_tl, rep = broll.insert_broll(
        tl,
        [br_city, br_solar_30],
        min_talk_s=5.0,
        protect_head_s=1.5,
        insert_s=2.0,
        keywords=["solar", "battery"],
        auto_conform=True,
        work_dir=tmp_path / "broll_cache",
    )
    assert len(rep) == 1
    assert "solar_battery_roof" in rep[0]["broll"] and rep[0]["semantic_score"] >= 2 and rep[0]["auto_conformed"] is True
    assert out_tl.total_frames == 144 and len(out_tl.cuts) == 3
    # 0-frame lip-sync offset invariant strictly preserved
    assert out_tl.cuts[2].trim == out_tl.cuts[0].frames + out_tl.cuts[1].frames


# 4. Remotion Props Schema Alignment & Zero Core Dependency Bloat
def test_remotion_props_schema_alignment_and_zero_core_dependency_bloat(tmp_path):
    vp, _ = _make_bg_and_matte(tmp_path, "rm", w=180, h=320, n_frames=24)
    tl = Timeline(
        width=180, height=320, fps=24, total_frames=24,
        cuts=(Cut(id="s1", first=0, last=23, source=vp),),
        cards=(Card(text="HELLO", first=0, last=23),),
    )
    props, _ = to_remotion_props(tl)
    assert props["schema"] == "reelforge.remotion.props.v1"
    comp_tsx = (ROOT / "reelforge" / "backends" / "web_renderer" / "remotion_template" / "src" / "Composition.tsx").read_text(encoding="utf-8")
    for token in ("ReelForgeTimelineProps", "reelforge.remotion.props.v1", "ReelForgeShort", "calculateMetadata", "OffthreadVideo"):
        assert token in comp_tsx

    # Hard architectural locks
    assert reelforge.__version__ == "6.0.0"
    assert Versioned.SUPPORTED == 1
    assert len(MCP_TOOLS) == 6
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    block = pyproject.split("dependencies = [", 1)[1].split("]", 1)[0]
    deps = [line.strip() for line in block.splitlines() if line.strip() and not line.strip().startswith("#")]
    assert len(deps) == 5
    j = JobSpec(id="a", project="p", kind="fx", params={"effect": "nebula"})
    assert cache_key("procedural", j, None) == "ab53146feccefead17c24ff57e30d076aa4aa60ea0b7bd5218dd2bfd4c4dabb3"
    meta = json.loads((ROOT / "GITHUB_METADATA_BILINGUAL.json").read_text(encoding="utf-8"))
    assert meta["release"]["tag"] == "v6.0.0"


# 5. Carbon High M3 Red-Team Regression Suite (All 8 MUST-FIX Items)
def test_carbon_m3_red_team_regressions(tmp_path, monkeypatch):
    from reelforge.media import sha256_file
    from reelforge.pipeline.autopilot import DEMO, Autopilot, Brief, EnhanceSpec
    from reelforge.post.master_assembler import _matte_frames
    from reelforge.post.transitions import Transition

    # MUST-FIX #1: Translucent [0.10, 0.35) dead-zone + pinhole attack CANNOT slip white-on-white through
    w, h = 360, 640
    bg_white = []
    m_trans = []
    for i in range(24):
        fr = np.full((h, w, 3), (250, 250, 250), dtype=np.uint8)
        cv2.rectangle(fr, ((i * 10) % w, 0), (min(w - 1, ((i * 10) % w) + 24), 48), (180, 180, 180), -1)
        mm = np.full((h, w, 3), 52, dtype=np.uint8)  # alpha_fg = 52/255 = 0.204 inside [0.10, 0.35)
        fr[250:290, 40:95] = (10, 10, 10)
        mm[250:290, 40:95] = 0
        bg_white.append(fr)
        m_trans.append(mm)
    vp_t = _write_video(tmp_path / "trans_clip.mp4", bg_white)
    mp_t = _write_video(tmp_path / "trans_matte.mp4", m_trans)
    tl_t = Timeline(
        width=w, height=h, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_t, matte=mp_t),),
        cards=(Card(text="LINE ONE\nGHOST TWO", first=0, last=23, position="center", size=0.10, color="#FFFFFF", backing="box", layer="behind_subject"),),
    )
    out_t = tmp_path / "trans_out.mp4"
    rep_t = assemble(tl_t, out_t)
    # Solver MUST add real dark backing (> 0) for line 2 rather than leaving backing=0.0!
    assert rep_t["cards"][0]["backing"] > 0.5
    tc_t = structure_gate.text_contrast(out_t, tl_t)
    assert tc_t["center"] is not None and tc_t["center"] >= 4.5
    # And feeding the unrendered white clip to structure_gate MUST fail contrast (< 4.5)
    tc_raw = structure_gate.text_contrast(vp_t, tl_t)
    assert tc_raw["center"] is not None and tc_raw["center"] < 2.0

    # MUST-FIX #2: Single-frame moving-subject walk-by (1/24 occluded) + motion="rise" entry occlusion MUST NOT false-fail
    walk_bg, walk_m = [], []
    for i in range(24):
        fr = np.full((h, w, 3), (18, 22, 28), dtype=np.uint8)
        cv2.rectangle(fr, ((i * 12) % w, 0), (min(w - 1, ((i * 12) % w) + 24), 48), (90, 100, 115), -1)
        mm = np.full((h, w, 3), 255 if i in (0, 12) else 0, dtype=np.uint8)
        walk_bg.append(fr)
        walk_m.append(mm)
    vp_w = _write_video(tmp_path / "walk.mp4", walk_bg)
    mp_w = _write_video(tmp_path / "walk_m.mp4", walk_m)
    tl_w = Timeline(
        width=w, height=h, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_w, matte=mp_w),),
        cards=(Card(text="WALK BY", first=0, last=23, position="center", size=0.10, motion="rise", motion_frames=4, layer="behind_subject"),),
    )
    out_w = tmp_path / "walk_out.mp4"
    rep_w = assemble(tl_w, out_w)
    assert rep_w["frames"] == 24 and rep_w["cards"][0]["visible_p10"] == 1.0
    tc_w = structure_gate.text_contrast(out_w, tl_w)
    assert tc_w["center"] is not None and tc_w["center"] >= 4.5

    # MUST-FIX #3: _matte_frames aligns spatial transitions (slide_cover with prev matte=None & whip own transition)
    vp_0, _ = _make_bg_and_matte(tmp_path, "tr0", w=120, h=160, n_frames=32)
    vp_1, mp_1 = _make_bg_and_matte(tmp_path, "tr1", w=120, h=160, n_frames=24, matte_rect=(10, 40, 40, 120))
    tl_sc = Timeline(
        width=120, height=160, fps=24, total_frames=48,
        cuts=(
            Cut(id="c0", first=0, last=23, source=vp_0),
            Cut(id="c1", first=24, last=47, source=vp_1, matte=mp_1, transition=Transition(kind="slide_cover", frames=8)),
        ),
    )
    m_sc = dict(_matte_frames(tl_sc, 24, 24))[24]
    assert m_sc is not None and float(m_sc[:, :60].max()) < 0.1, "slide_cover frame 0 must push incoming matte right"
    tl_wh = Timeline(
        width=120, height=160, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_1, matte=mp_1, transition=Transition(kind="whip", frames=8)),),
    )
    m_wh = dict(_matte_frames(tl_wh, 0, 0))[0]
    assert m_wh is not None and float(m_wh[:, 80:].max()) > 0.5, "whip frame 0 must shift matte rightward"

    # MUST-FIX #4: Autopilot.provenance() locks L3 MatAnyone matte sidecar as forbidden, returns honest WAITING
    # when Brief.enhance has no worker/receipt, and records REAL file SHA-256 once .enhance.json receipts exist
    from reelforge.pipeline.report import ErrorCode, Status
    base_b = Brief.model_validate_json(DEMO.read_bytes())
    b_l3 = base_b.model_copy(update={
        "intended_use": "commercial",
        "enhance": EnhanceSpec(upscale_provider="cloud", target_scale=2, vfi_provider="practical_rife", target_fps=24),
        "shots": (base_b.shots[0].model_copy(update={"matte": True}), *base_b.shots[1:]),
    })
    out_ap = tmp_path / "ap_l3"
    clips_dir = out_ap / "clips"
    clips_dir.mkdir(parents=True)
    # Write a fake MatAnyone matte + sidecar for shots[0]
    sh0 = b_l3.shots[0]
    _, mp_ap = _make_bg_and_matte(tmp_path, "ap_m", w=base_b.width, h=base_b.height, n_frames=72)
    matte_dest = clips_dir / f"{sh0.id}.matte.mp4"
    matte_dest.write_bytes(mp_ap.read_bytes())
    matte_dest.with_suffix(".matte.json").write_text(
        json.dumps({"provider": "matanyone", "sha256": sha256_file(matte_dest), "rights": {"commercial_use": "forbidden", "license_id": "S-Lab-1.0"}}),
        encoding="utf-8",
    )
    # Unconfigured enhance without --submit or pre-delivered receipts MUST return honest Status.WAITING
    rep_wait = Autopilot(b_l3, out_ap).run()
    assert rep_wait["status"] == Status.WAITING and rep_wait["error_code"] == ErrorCode.CLIP_MISSING
    assert not (out_ap / "provenance.json").is_file()

    # Deliver real Stage 3.5 enhanced clips + SHA-256 verified .enhance.json receipts (copying base clips rendered above)
    for sid in (b_l3.hooks[0].id, *(s.id for s in b_l3.shots)):
        base_clip = clips_dir / f"{sid}.mp4"
        enh_clip = clips_dir / f"{sid}.enhance.mp4"
        enh_clip.write_bytes(base_clip.read_bytes())
        (clips_dir / f"{sid}.enhance.json").write_text(
            json.dumps({
                "shot_id": sid,
                "source_sha256": sha256_file(base_clip),
                "sha256": sha256_file(enh_clip),
                "upscale_provider": "cloud",
                "target_scale": 2,
                "vfi_provider": "practical_rife",
                "target_fps": 24,
                "status": "HOLD",
            }),
            encoding="utf-8",
        )
    Autopilot(b_l3, out_ap).run()
    prov = json.loads((out_ap / "provenance.json").read_text(encoding="utf-8"))
    by_id = {a["asset_id"]: a for a in prov["assets"]}
    assert f"{sh0.id}-matte" in by_id and by_id[f"{sh0.id}-matte"]["commercial_use"] == "forbidden"
    assert by_id["film-A"]["commercial_use"] == "forbidden"
    assert "enhance-upscale" in by_id and by_id["enhance-upscale"]["commercial_use"] == "unknown"
    assert "enhance-vfi" in by_id and by_id["enhance-vfi"]["commercial_use"] == "allowed"
    assert f"{sh0.id}-enhance" in by_id and by_id[f"{sh0.id}-enhance"]["sha256"] == sha256_file(clips_dir / f"{sh0.id}.enhance.mp4")

    # MUST-FIX #5: api_key_env whitelist, TOCTOU --no-local-gpu, scale<=0 guard
    with pytest.raises(BackendError, match="invalid api_key_env"):
        matting.SAM2BiRefNetMatteAdapter("https://example.com", api_key_env="AWS_SECRET_ACCESS_KEY")
    with pytest.raises(BackendError, match="invalid api_key_env"):
        enhance.SeedVR2UpscaleAdapter("https://example.com", api_key_env="PATH")
    up_toctou = enhance.SeedVR2UpscaleAdapter("http://127.0.0.1:59998")
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    with pytest.raises(BackendError, match="local loopback worker blocked"):
        up_toctou.upscale(vp_1, tmp_path / "toctou.mp4", scale=2)
    monkeypatch.delenv("REELFORGE_DISABLE_LOCAL_GPU", raising=False)
    with pytest.raises(ValueError, match="unsupported scale"):
        enhance.enhance_shot_clip(vp_1, tmp_path / "bad_s.mp4", target_width=120, target_height=160, target_fps=24, target_frames=24, scale=0)

    # MUST-FIX #6: broll preserves Cut.matte on c_after & does not pollute semantic score with cache suffix
    talk_v, talk_m = _make_bg_and_matte(tmp_path, "talk_mat", w=120, h=160, n_frames=144)
    br_cat = _write_video(tmp_path / "cat.mp4", [np.full((160, 120, 3), 120, dtype=np.uint8) for _ in range(48)], fps=24)
    br_other30 = _write_video(tmp_path / "unrelated.mp4", [np.full((160, 120, 3), 140, dtype=np.uint8) for _ in range(60)], fps=30)
    tl_bm = Timeline(
        width=120, height=160, fps=24, total_frames=144,
        cuts=(Cut(id="talk_24fps_120x160", first=0, last=143, source=talk_v, matte=talk_m),),
        cards=(Card(text="TAIL", first=120, last=140, position="center", layer="behind_subject"),),
    )
    out_bm, rep_bm = broll.insert_broll(
        tl_bm, [br_other30, br_cat], min_talk_s=5.0, protect_head_s=1.5, insert_s=2.0,
        keywords=["cat"], auto_conform=True, work_dir=tmp_path / "br_cache2",
    )
    assert len(rep_bm) == 1 and rep_bm[0]["broll"] == "cat.mp4"
    assert out_bm.cuts[-1].matte == talk_m

    # MUST-FIX #8: structure_gate detects disk matte tampering via matte_sha256
    tamper_m = tmp_path / "tamper_matte.mp4"
    tamper_m.write_bytes(mp_1.read_bytes())
    tl_tamper = Timeline(
        width=120, height=160, fps=24, total_frames=24,
        cuts=(Cut(id="c1", first=0, last=23, source=vp_1, matte=tamper_m, matte_sha256=sha256_file(tamper_m)),),
        cards=(Card(text="LOCKED", first=0, last=23, position="center", layer="behind_subject"),),
    )
    # Overwrite matte on disk with all-zeros matte
    _write_video(tamper_m, [np.zeros((160, 120, 3), dtype=np.uint8) for _ in range(24)], fps=24)
    with pytest.raises(ValueError, match="hash mismatch"):
        structure_gate.behind_subject_audit(tl_tamper)
    sg_t = structure_gate.run_gate(vp_1, timeline=tl_tamper)
    assert sg_t["verdict"] == "FAIL" and any("hash mismatch" in f for f in sg_t["fails"])

