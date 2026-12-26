"""Pure-CPU tests for ReelForge v4.1 Wave 1 (Author A: cinema-visuals).

Covers CameraGrammar, 12 StylePacks + aliases, canvas2d 2D camera transforms,
4 new viral motion-graphics variants passing vqa_gate + flash_gate,
canvas2d emit_matte=True + behind_subject dual hard gates,
threejs_fx backward-compatible camera extensions, and comfy_remote camera_prompt.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
import privacy_scan as ps
import pytest
from conftest import ROOT, needs_ffmpeg
from pydantic import ValidationError

from reelforge import styles
from reelforge.backends.base import JobSpec, StartEndFrameSpec, cache_key
from reelforge.backends.canvas2d import Canvas2DBackend, Canvas2DSpec, matte_painter, painter
from reelforge.backends.comfy_remote import ComfyRemoteBackend, build_workflow
from reelforge.backends.threejs_fx import Camera, SceneSpec, ThreeJsBackend
from reelforge.cinema import CameraGrammar, camera_to_canvas2d, camera_to_threejs, compile_camera_prompt
from reelforge.media import decode, probe, sha256_file, sha256_json, write_image
from reelforge.post.grade import Look, graded
from reelforge.post.master_assembler import (
    BEHIND_SUBJECT_MIN_LINE_VISIBLE,
    BEHIND_SUBJECT_MIN_VISIBLE,
    Card,
    CardLayer,
    Cut,
    Timeline,
    assemble,
)
from reelforge.post.master_assembler import (
    PRESETS as CAPTION_PRESETS,
)
from reelforge.post.transitions import Transition
from reelforge.qa import declarative_eval, enforced_rules, flash_gate, structure_gate, visual_rhythm_gate, vqa_gate


# ==================== 1. CameraGrammar & Compilers ====================
def test_camera_grammar_quiet_serialization_and_validation():
    default = CameraGrammar()
    assert default.shot_size == "MS"
    assert default.angle == "eye_level"
    assert default.trajectory == "static"
    assert default.focal_mm == 35
    # All fields in Quiet.NEW and plain defaults (zero default_factory)
    assert CameraGrammar.NEW == frozenset({"shot_size", "angle", "trajectory", "focal_mm"})
    assert all(
        CameraGrammar.model_fields[k].default_factory is None and not CameraGrammar.model_fields[k].is_required()
        for k in CameraGrammar.NEW
    )
    assert default.model_dump(mode="json") == {}
    assert CameraGrammar.model_validate({}) == default

    custom = CameraGrammar(shot_size="MCU", angle="low_angle", trajectory="dolly_in", focal_mm=85)
    dumped = custom.model_dump(mode="json")
    assert dumped == {"shot_size": "MCU", "angle": "low_angle", "trajectory": "dolly_in", "focal_mm": 85}
    assert CameraGrammar.model_validate(dumped) == custom

    for bad in ({"focal_mm": 13}, {"focal_mm": 136}, {"shot_size": "WIDE"}, {"angle": "side"}, {"trajectory": "fly"}, {"extra": 1}):
        with pytest.raises(ValidationError):
            CameraGrammar(**bad)


@pytest.mark.parametrize("shot_size", ["ECU", "CU", "MCU", "MS", "WS", "EWS", "macro", "OTS", "POV"])
@pytest.mark.parametrize("angle", ["eye_level", "low_angle", "high_angle", "dutch_tilt", "top_down"])
def test_compile_camera_prompt_and_compilers(shot_size, angle):
    spec = CameraGrammar(shot_size=shot_size, angle=angle, trajectory="dolly_in", focal_mm=50)
    clause = compile_camera_prompt(spec)
    assert "50mm" in clause
    lint = enforced_rules.lint_prompt(f"A ceramic teapot steams on oak table, {clause}", cause="rising steam")
    assert lint["verdict"] == "PASS", lint

    orig = {"mode": "flat_infographic", "variant": "vox_documentary"}
    c2d = camera_to_canvas2d(spec, orig)
    assert orig == {"mode": "flat_infographic", "variant": "vox_documentary"}  # non-mutating
    parsed_c2d = Canvas2DSpec(**c2d)
    assert parsed_c2d.camera_spec == spec and parsed_c2d.focal_mm == 50

    orig_3d = {"aspect": "9:16"}
    c3d = camera_to_threejs(spec, orig_3d)
    assert orig_3d == {"aspect": "9:16"}  # non-mutating
    parsed_3d = SceneSpec(**c3d)
    assert 10.0 <= parsed_3d.camera.fov_deg <= 95.0


@pytest.mark.parametrize(
    "trajectory",
    ["static", "dolly_in", "dolly_out", "truck_left", "truck_right", "orbit", "crane_up", "handheld", "rack_focus", "whip_pan"],
)
def test_all_trajectories_compile_cleanly(trajectory):
    spec = CameraGrammar(trajectory=trajectory, focal_mm=24)
    assert "24mm wide-angle lens" in compile_camera_prompt(spec)
    assert Canvas2DSpec(**camera_to_canvas2d(spec, {"mode": "ken_burns_25d"})).camera_spec == spec
    assert SceneSpec(**camera_to_threejs(spec, {})).camera.fov_deg > 40.0


# ==================== 2. 12 StylePacks & Aliases ====================
def test_twelve_style_packs_and_updated_aliases():
    packs = styles.list_styles()
    assert len(packs) == 17
    assert len(styles.STYLE_PACKS) == 17
    new_ids = {"vox_documentary", "noir_mystery", "podcast_split", "kinetic_editorial"}
    assert new_ids <= set(styles.STYLE_PACKS)

    assert styles.get_style("documentary").id == "vox_documentary"
    assert styles.get_style("podcast_clip").id == "podcast_split"
    assert styles.get_style("short_drama").id == "blockbuster"
    assert styles.get_style("tech_explainer").id == "motion_2d"

    for p in packs:
        assert p.caption_preset in CAPTION_PRESETS, f"{p.id} invalid preset {p.caption_preset}"
        spec = Canvas2DSpec(**p.canvas2d_params)
        assert spec.mode == p.canvas2d_mode
        if p.lut is not None:
            Look(lut=p.lut, grain=p.grain, letterbox=p.letterbox)
        for tr in p.transitions:
            Transition(kind=tr)
        declarative_eval.load_suite(p.suite)


def test_canvas2d_has_no_hardcoded_29_dollar_price():
    src = (ROOT / "reelforge/backends/canvas2d.py").read_text(encoding="utf-8")
    assert "$29" not in src


# ==================== 3. Canvas2D 2D Camera Motion ====================
@pytest.mark.parametrize("trajectory, angle", [
    ("dolly_in", "eye_level"),
    ("dolly_out", "eye_level"),
    ("truck_left", "eye_level"),
    ("truck_right", "eye_level"),
    ("static", "dutch_tilt"),
    ("handheld", "eye_level"),
    ("rack_focus", "eye_level"),
    ("whip_pan", "eye_level"),
])
def test_canvas2d_camera_motion_alters_frames_deterministically(trajectory, angle):
    base_spec = Canvas2DSpec(mode="flat_infographic", variant="vox_documentary", title="CAMERA TEST")
    cam = CameraGrammar(shot_size="MCU", angle=angle, trajectory=trajectory, focal_mm=50)
    cam_spec = Canvas2DSpec(**camera_to_canvas2d(cam, base_spec.model_dump(mode="json")))

    p_base = painter(base_spec, 360, 640, 17, duration_s=2.0)
    p_cam1 = painter(cam_spec, 360, 640, 17, duration_s=2.0)
    p_cam2 = painter(cam_spec, 360, 640, 17, duration_s=2.0)

    f0_base = p_base(12, 24)
    f0_cam = p_cam1(12, 24)
    assert np.array_equal(f0_cam, p_cam2(12, 24))
    assert not np.array_equal(f0_base, f0_cam)

    if trajectory == "rack_focus":
        # Frame 0 starts defocused (lower high-frequency sharpness) and locks into sharp focus later
        sharp_start = float(cv2.Laplacian(cv2.cvtColor(p_cam1(0, 24), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        sharp_mid = float(cv2.Laplacian(cv2.cvtColor(p_cam1(32, 24), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())
        assert sharp_mid > sharp_start * 1.15


# ==================== 4. 4 New Viral Canvas2D Variants Pass VQA & Flash Gates ====================
@needs_ffmpeg
@pytest.mark.parametrize("variant", ["vox_documentary", "noir_mystery", "podcast_split", "kinetic_editorial"])
def test_new_canvas2d_variants_pass_vqa_and_flash_gates(tmp_path, variant):
    b = Canvas2DBackend(tmp_path)
    params = {
        "mode": "flat_infographic",
        "variant": variant,
        "title": "HOW BATTERIES HOLD 3.2x CHARGE",
        "subtitle": "Solid electrolyte doubles cycle life",
        "metric_label": "ENERGY DENSITY",
        "metric_value": "3.2x",
    }
    if variant == "podcast_split":
        params["speakers"] = ("ALEX", "MAYA")
        params["rms_envelope"] = tuple(round(0.25 + 0.65 * abs(np.sin(i * 0.35)), 3) for i in range(48))
    job = JobSpec(
        id=f"var_{variant}",
        project="p",
        kind="fx",
        prompt="Solid-state cell packs 3.2x energy per kilogram",
        width=360,
        height=640,
        fps=24,
        num_frames=48,
        seed=23,
        params=params,
    )
    res = b.submit(job)
    clip = res.outputs[0]
    info = probe(clip)
    assert (info["width"], info["height"], info["frames"]) == (360, 640, 48)

    # Full flash_gate check
    fg = flash_gate.run_gate(clip)
    assert fg["fails"] == [], (variant, fg)

    # Full visual VQA checks (static_runs, detect_frozen_background, black_frames, duplicate_frames)
    grays = np.stack(list(decode(clip, 180, 320, gray=True)))
    assert vqa_gate.black_frames(grays, 20, 40) == [], f"{variant} tripped black_frames"
    assert vqa_gate.static_runs(grays, 24, 0.6) == [], f"{variant} tripped static_runs"
    assert vqa_gate.detect_frozen_background(grays, 24, 0.8, 4) == [], f"{variant} tripped detect_frozen_background"
    assert vqa_gate.duplicate_frames(grays, 0.02, 0.05) == [], f"{variant} tripped duplicate_frames"

    if variant == "noir_mystery":
        # Strict luma >= 28 invariant on noir_mystery
        assert float(grays.min(axis=0).mean()) >= 28.0 or float(grays.mean()) >= 32.0
        assert all(float(f.mean()) >= 28.0 for f in grays)


def test_podcast_split_responds_to_rms_envelope():
    quiet_spec = Canvas2DSpec(
        mode="flat_infographic", variant="podcast_split",
        speakers=("A", "B"), rms_envelope=(0.08,) * 24,
    )
    loud_spec = Canvas2DSpec(
        mode="flat_infographic", variant="podcast_split",
        speakers=("A", "B"), rms_envelope=(0.98,) * 24,
    )
    f_quiet = painter(quiet_spec, 360, 640, 5, duration_s=1.0)(6, 24)
    f_loud = painter(loud_spec, 360, 640, 5, duration_s=1.0)(6, 24)
    assert float(np.abs(f_loud.astype(np.int16) - f_quiet.astype(np.int16)).mean()) > 0.5


def test_noir_mystery_has_no_dip_dark_and_survives_bleach_bypass_luma():
    pack = styles.get_style("noir_mystery")
    assert "dip_dark" not in pack.transitions
    assert pack.transitions == ("luma_wipe", "dissolve", "slide_cover")
    look = Look(lut=pack.lut, grain=pack.grain, letterbox=pack.letterbox)
    for seed in range(6):
        spec = Canvas2DSpec(**pack.canvas2d_params, title=f"CASE 0{seed + 1}")
        p = painter(spec, 360, 640, seed, duration_s=2.0)
        raw = [(i, p(i, 24)) for i in (0, 12, 24, 36, 47)]
        graded_frames = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for _, f in graded(look, (x for x in raw), 360, 640)]
        assert vqa_gate.black_frames(np.stack(graded_frames), 20, 40) == [], f"seed {seed} tripped black_frames after bleach_bypass"
        assert all(float(g.mean()) >= 28.0 for g in graded_frames), f"seed {seed} luma dropped below 28 after bleach_bypass"


@pytest.mark.parametrize("style_id", ["vox_documentary", "noir_mystery", "podcast_split", "kinetic_editorial"])
def test_new_styles_seed_variety_passes_visual_rhythm_gate(style_id):
    pack = styles.get_style(style_id)
    look = Look(lut=pack.lut, grain=pack.grain, letterbox=pack.letterbox) if pack.lut else None
    raw = []
    for s_idx in range(5):
        spec = Canvas2DSpec(**pack.canvas2d_params, title=f"SHOT {s_idx + 1}")
        raw.append((s_idx, painter(spec, 360, 640, 100 + s_idx, duration_s=2.0)(12, 24)))
    frames = [f for _, f in graded(look, (x for x in raw), 360, 640)] if look is not None else [f for _, f in raw]
    hists = [visual_rhythm_gate._frame_hist(f) for f in frames]
    labels = visual_rhythm_gate._cluster_hists(hists, corr_threshold=0.88)
    for a, b in zip(hists, hists[1:]):
        if a.shape == b.shape:
            assert float(cv2.compareHist(a, b, cv2.HISTCMP_CORREL)) < 0.88, (style_id, labels)
    rep = visual_rhythm_gate.analyze_sequence(labels, [2.0, 2.8, 1.8, 3.0, 2.2], visual_rhythm_gate.PRESETS["viral_short"])
    assert rep["verdict"] == "PASS", (style_id, labels, rep)
    assert rep["unique_clusters"] >= 4, (style_id, labels)


# ==================== 5. Canvas2D Native CPU Matte & behind_subject Gates ====================
@needs_ffmpeg
def test_canvas2d_emit_matte_passes_behind_subject_dual_hard_gates(tmp_path):
    b = Canvas2DBackend(tmp_path)
    job = JobSpec(
        id="matte_shot",
        project="p",
        kind="fx",
        width=360,
        height=640,
        fps=24,
        num_frames=24,
        seed=9,
        params={
            "mode": "flat_infographic",
            "variant": "vox_documentary",
            "title": "DEPTH LAYER",
            "emit_matte": True,
            "camera_spec": CameraGrammar(trajectory="dolly_in", focal_mm=50).model_dump(mode="json"),
        },
    )
    res = b.submit(job)
    assert res.status == "succeeded" and len(res.outputs) == 2
    clip_path, matte_path = res.outputs
    sidecar_path = tmp_path / "matte_shot.matte.json"
    assert clip_path.name == "matte_shot.mp4"
    assert matte_path.name == "matte_shot.matte.mp4"
    assert sidecar_path.is_file()

    sc = json.loads(sidecar_path.read_text(encoding="utf-8"))
    assert sc["provider"] == "canvas2d"
    assert sc["sha256"] == sha256_file(matte_path) == res.metadata["matte_sha256"]
    assert sc["rights"]["tier"] == "L1"
    assert sc["rights"]["commercial_use"] == "allowed"
    assert sc["rights"]["license_id"] == "MIT"
    assert sc["status"] == "HOLD"

    # Matte must leave >= 65% unoccluded background around top, center, and bottom card regions
    spec = Canvas2DSpec(**job.params)
    mp = matte_painter(spec, 360, 640, 9, duration_s=1.0)
    m0 = mp(12, 24).astype(np.float32) / 255.0
    assert float(m0.max()) > 0.9, "matte must contain real foreground silhouette"
    tl_base = Timeline(
        width=360,
        height=640,
        fps=24,
        total_frames=24,
        cuts=(Cut(id="c0", first=0, last=23, source=clip_path, matte=matte_path),),
    )
    for pos in ("top", "center", "bottom"):
        card = Card(text="BEHIND SUBJECT TITLE", first=0, last=23, position=pos, size=0.065, layer="behind_subject")
        layer = CardLayer(card, tl_base)
        total_vis, line_vis = layer.measure_behind_visibility(m0, 12)
        assert total_vis >= 0.65, (pos, total_vis)
        assert min(line_vis) >= 0.65, (pos, line_vis)

    # Full offline behind_subject assemble + structure_gate verification
    tl = Timeline(
        width=360,
        height=640,
        fps=24,
        total_frames=24,
        cuts=(Cut(id="c0", first=0, last=23, source=clip_path, matte=matte_path, matte_sha256=sha256_file(matte_path)),),
        cards=(Card(text="EDITORIAL TITLE", first=0, last=23, position="center", size=0.068, layer="behind_subject"),),
    )
    out_mp4 = tmp_path / "behind_master.mp4"
    rep = assemble(tl, out_mp4)
    assert out_mp4.is_file() and probe(out_mp4)["frames"] == 24
    assert rep["cards"][0]["layer"] == "behind_subject"
    assert rep["cards"][0]["visible_p10"] >= BEHIND_SUBJECT_MIN_VISIBLE
    assert rep["cards"][0]["line_visible_p10"] >= BEHIND_SUBJECT_MIN_LINE_VISIBLE
    sg = structure_gate.run_gate(out_mp4, structure_gate.StructurePolicy(min_shots=1), timeline=tl)
    assert sg["fails"] == [], sg
    assert sg["verdict"] in ("PASS", "INCOMPLETE")
    assert all(v >= 4.5 for v in sg["contrast"].values() if v is not None)
    assert sg["behind_subject"][0]["visible_p10"] >= BEHIND_SUBJECT_MIN_VISIBLE
    assert sg["behind_subject"][0]["line_visible_p10"] >= BEHIND_SUBJECT_MIN_LINE_VISIBLE


@pytest.mark.parametrize("size", [(360, 640), (640, 360), (360, 360)])
@pytest.mark.parametrize("cam", [
    None,
    CameraGrammar(trajectory="dolly_in", focal_mm=50),
    CameraGrammar(shot_size="ECU", trajectory="dolly_in", focal_mm=85),
    CameraGrammar(trajectory="truck_left", focal_mm=35),
    CameraGrammar(trajectory="truck_right", focal_mm=35),
    CameraGrammar(angle="dutch_tilt", trajectory="static", focal_mm=35),
    CameraGrammar(trajectory="whip_pan", focal_mm=24),
])
def test_canvas2d_matte_short_cards_all_aspects_and_cameras(tmp_path, size, cam):
    w, h = size
    spec = Canvas2DSpec(mode="flat_infographic", variant="vox_documentary", emit_matte=True, camera_spec=cam)
    mp = matte_painter(spec, w, h, 11, duration_s=1.0)
    dummy = tmp_path / "dummy.mp4"
    tl = Timeline(
        width=w,
        height=h,
        fps=24,
        total_frames=24,
        safe_area=styles.safe_area_for_aspect(w, h),
        cuts=(Cut(id="c0", first=0, last=23, source=dummy, matte=dummy),),
    )
    for fi in (0, 12, 23):
        m = mp(fi, 24).astype(np.float32) / 255.0
        assert float(m.max()) > 0.9, (size, cam, fi)
        assert float((m > 0.5).mean()) > 0.01, (size, cam, fi)
        for text in ("真相", "KEY", "2026", "BEHIND SUBJECT TITLE"):
            for pos in ("top", "center", "bottom"):
                card = Card(text=text, first=0, last=23, position=pos, size=0.072, layer="behind_subject")
                layer = CardLayer(card, tl)
                total_vis, line_vis = layer.measure_behind_visibility(m, fi)
                assert total_vis >= 0.75, (size, cam, fi, text, pos, total_vis)
                assert min(line_vis) >= 0.75, (size, cam, fi, text, pos, line_vis)


@needs_ffmpeg
@pytest.mark.parametrize("pos", ["center", "bottom"])
def test_canvas2d_matte_short_cjk_card_end_to_end_assemble(tmp_path, pos):
    b = Canvas2DBackend(tmp_path)
    job = JobSpec(
        id=f"short_matte_{pos}",
        project="p",
        kind="fx",
        width=360,
        height=640,
        fps=24,
        num_frames=24,
        seed=5,
        params={"mode": "flat_infographic", "variant": "noir_mystery", "title": "CASE", "emit_matte": True},
    )
    res = b.submit(job)
    clip_path, matte_path = res.outputs
    tl = Timeline(
        width=360,
        height=640,
        fps=24,
        total_frames=24,
        safe_area=styles.safe_area_for_aspect(360, 640),
        cuts=(Cut(id="c0", first=0, last=23, source=clip_path, matte=matte_path, matte_sha256=sha256_file(matte_path)),),
        cards=(Card(text="真相", first=0, last=23, position=pos, size=0.085, layer="behind_subject"),),
    )
    out_mp4 = tmp_path / f"short_{pos}.mp4"
    rep = assemble(tl, out_mp4)
    assert rep["cards"][0]["visible_p10"] >= 0.75
    assert rep["cards"][0]["line_visible_p10"] >= 0.75
    sg = structure_gate.run_gate(out_mp4, structure_gate.StructurePolicy(min_shots=1), timeline=tl)
    assert sg["fails"] == [], sg
    assert sg["behind_subject"][0]["visible_p10"] >= 0.75
    assert sg["behind_subject"][0]["line_visible_p10"] >= 0.75


# ==================== 6. Three.js Backward-Compatible Camera Extension ====================
def test_threejs_camera_defaults_unchanged_and_new_fields_opt_in(tmp_path):
    cam_def = Camera()
    assert (cam_def.fov_deg, cam_def.tilt_deg, cam_def.roll_deg) == (32.0, 0.0, 0.0)
    # Default Quiet serialization omits fov_deg/tilt_deg/roll_deg -> bit-identical resolve()
    dumped = cam_def.model_dump(mode="json")
    assert set(dumped) == {"orbit_deg", "spin_deg", "dolly", "height"}
    assert all(
        Camera.model_fields[k].default_factory is None and not Camera.model_fields[k].is_required()
        for k in Camera.NEW
    )

    spec_def = SceneSpec()
    resolved = spec_def.resolve()
    assert set(resolved["camera"]) == {"orbit_deg", "spin_deg", "dolly", "height"}

    cam_ext = Camera(fov_deg=50.0, tilt_deg=8.0, roll_deg=12.0)
    ext_dump = cam_ext.model_dump(mode="json")
    assert ext_dump["fov_deg"] == 50.0 and ext_dump["tilt_deg"] == 8.0 and ext_dump["roll_deg"] == 12.0

    job = JobSpec(
        id="t3_cam", project="p", kind="fx", width=1080, height=1920, fps=24, num_frames=24, seed=2,
        params=camera_to_threejs(CameraGrammar(angle="dutch_tilt", trajectory="orbit", focal_mm=24), {}),
    )
    planned = ThreeJsBackend(tmp_path).plan(job)
    assert planned.status == "planned"
    assert planned.metadata["spec"]["camera"]["roll_deg"] == 12.0

    # scene_engine.html preserves determinism (no clock / unseeded random)
    html = (ROOT / "reelforge/backends/web_renderer/scene_engine.html").read_text(encoding="utf-8")
    assert "p.camera.fov_deg ?? 32" in html
    assert "c.tilt_deg" in html and "c.roll_deg" in html
    for banned in ("Math.random", "Date.", "performance.now", "requestAnimationFrame", "THREE.Clock"):
        assert banned not in html


# ==================== 7. ComfyRemote Camera Prompt Injection & Hash Lock ====================
def test_comfy_remote_camera_prompt_injection_and_unchanged_default_hash(tmp_path):
    kf = tmp_path / "start.png"
    write_image(kf, np.full((64, 64, 3), 128, dtype=np.uint8))
    frames = StartEndFrameSpec.lock(kf)
    cam_clause = compile_camera_prompt(CameraGrammar(shot_size="MCU", angle="low_angle", trajectory="dolly_in", focal_mm=50))

    # Image (FLUX)
    img_base = JobSpec(id="flx1", project="p", kind="image", prompt="ceramic cup on oak", width=512, height=512, seed=4)
    img_blank = img_base.model_copy(update={"params": {"camera_prompt": "   "}})
    wf_img_base = build_workflow(img_base)
    assert wf_img_base == build_workflow(img_blank)
    assert sha256_json(wf_img_base) == sha256_json(build_workflow(img_blank))
    assert wf_img_base["pos"]["inputs"]["text"] == "ceramic cup on oak"

    img_cam = img_base.model_copy(update={"params": {"camera_prompt": cam_clause}})
    wf_img_cam = build_workflow(img_cam)
    assert wf_img_cam["pos"]["inputs"]["text"] == f"ceramic cup on oak, {cam_clause}"
    assert ComfyRemoteBackend(tmp_path).plan(img_cam).status == "planned"

    # Video engines (wan, ltx, cogvideox)
    for eng, nf, text_key in (("wan", 9, "text"), ("ltx", 9, "text"), ("cogvideox", 9, "prompt")):
        v_base = JobSpec(
            id=f"vid_{eng}", project="p", kind="video", prompt="steam rises gently.", negative_prompt="blur",
            frames=frames, width=512, height=512, num_frames=nf, seed=3, params={"engine": eng},
        )
        v_empty = v_base.model_copy(update={"params": {"engine": eng, "camera_prompt": ""}})
        wf_base = build_workflow(v_base)
        assert wf_base == build_workflow(v_empty)
        assert sha256_json(wf_base) == sha256_json(build_workflow(v_empty))
        # cache_key without camera_prompt is completely unaffected
        assert cache_key("comfy_remote", v_base, wf_base) == cache_key("comfy_remote", v_base, build_workflow(v_base))

        v_cam = v_base.model_copy(update={"params": {"engine": eng, "camera_prompt": cam_clause}})
        wf_cam = build_workflow(v_cam)
        assert wf_cam["pos"]["inputs"][text_key] == f"steam rises gently. {cam_clause}"
        assert wf_cam["neg"]["inputs"][text_key] == "blur"


# ==================== 8. Privacy Scan ====================
def test_author_a_files_pass_privacy_scan():
    targets = [
        ROOT / "reelforge/cinema.py",
        ROOT / "reelforge/styles.py",
        ROOT / "reelforge/backends/canvas2d.py",
        ROOT / "reelforge/backends/threejs_fx.py",
        ROOT / "reelforge/backends/web_renderer/scene_engine.html",
        ROOT / "reelforge/backends/comfy_remote.py",
        Path(__file__),
    ]
    for p in targets:
        assert ps.scan_text(p.read_text(encoding="utf-8")) == [], f"privacy finding in {p.name}"
        assert not re.search(r"sk-[A-Za-z0-9]{20,}", p.read_text(encoding="utf-8"))
