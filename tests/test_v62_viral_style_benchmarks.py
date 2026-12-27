"""ReelForge v6.2.0 Viral Style Benchmarks, Anti-Toy-Quality 6-Axis Gate & Cloud Recipe Bridge tests."""
from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

import reelforge
from reelforge import cli, skills
from reelforge.backends import cloud_recipes
from reelforge.benchmark import (
    EXCELLENCE_PASS_SCORE,
    STYLE_BENCHMARKS,
    evaluate_visual_excellence,
    get_style_benchmark,
    list_all_references,
    list_style_benchmarks,
)
from reelforge.qa.enforced_rules import _HYPE_RX, lint_docs_and_skills, lint_prompt

ROOT = Path(__file__).resolve().parents[1]


def _write_video(path: Path, frames: list[np.ndarray], fps: int = 12) -> Path:
    h, w = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    assert vw.isOpened(), f"failed to open VideoWriter for {path}"
    try:
        for fr in frames:
            vw.write(fr)
    finally:
        vw.release()
    return path


def _make_toy_grey_video(path: Path, n_frames: int = 96, fps: int = 12) -> Path:
    """Deliberately terrible flat grey, blurry, repetitive, black-opening toy video."""
    w, h = 270, 480
    frames: list[np.ndarray] = []
    for i in range(n_frames):
        if i < 6:
            # Black fade-in opening
            frames.append(np.full((h, w, 3), 4, dtype=np.uint8))
        else:
            # Flat washed-out grey rectangle, almost zero motion & zero micro-contrast
            fr = np.full((h, w, 3), 126, dtype=np.uint8)
            cv2.rectangle(fr, (80, 180), (190, 300), (142, 140, 138), -1)
            fr = cv2.GaussianBlur(fr, (15, 15), 0)
            frames.append(fr)
    return _write_video(path, frames, fps=fps)


def _make_repetitive_cluttered_video(path: Path, n_frames: int = 96, fps: int = 12) -> Path:
    """High-contrast single repetitive frame with cheap harsh opaque boxed subtitle bars."""
    w, h = 270, 480
    rng = np.random.default_rng(7)
    base = rng.integers(10, 245, size=(h, w, 3), dtype=np.uint8)
    # Stamp harsh opaque black boxes with dense white high-frequency stripes in lower third
    cv2.rectangle(base, (16, 320), (254, 420), (0, 0, 0), -1)
    for y in range(330, 412, 4):
        cv2.line(base, (26, y), (244, y), (255, 255, 255), 1)
    frames = [base.copy() for _ in range(n_frames)]
    return _write_video(path, frames, fps=fps)


def _render_craft_scene(scene_idx: int, local_t: float, w: int = 360, h: int = 640) -> np.ndarray:
    """Render one distinct high-dynamic-range, crisp micro-contrast synthetic cinema scene."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = xx / float(w)
    yn = yy / float(h)
    palettes = [
        ((14, 18, 30), (242, 168, 76), (38, 92, 224)),   # Dark luxury gold + cobalt
        ((18, 34, 18), (245, 224, 130), (210, 82, 42)),  # Warm sunlit botanical
        ((34, 14, 24), (110, 228, 248), (240, 118, 86)), # Cyan-amber studio rim
        ((16, 22, 44), (250, 205, 110), (74, 188, 162)), # Sunset architectural
        ((28, 22, 16), (250, 244, 232), (225, 112, 36)), # Hero warm copper
    ]
    dark_bgr, hi_bgr, acc_bgr = palettes[scene_idx % len(palettes)]

    # Sculpted directional studio light gradient + moving spotlight
    cx = 0.25 + 0.50 * (0.5 + 0.5 * math.sin(local_t * 2.8 + scene_idx))
    cy = 0.22 + 0.35 * (0.5 + 0.5 * math.cos(local_t * 2.1 + scene_idx * 1.3))
    dist = np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)
    spot = np.clip(1.0 - dist * 1.65, 0.0, 1.0) ** 1.6

    img = np.zeros((h, w, 3), dtype=np.float32)
    for c in range(3):
        img[:, :, c] = dark_bgr[c] * (1.0 - spot) + hi_bgr[c] * spot

    # Crisp architectural / macro texture micro-contrast lines & moving geometric hero in upper-mid frame
    phase = int(local_t * 48) + scene_idx * 19
    stripe = (((xx.astype(np.int32) + phase) % 14) < 3) & (yn < 0.58)
    img[stripe] = np.clip(img[stripe] * 0.55 + np.array(acc_bgr, dtype=np.float32) * 0.65, 0, 255)

    fr = np.clip(img, 0, 255).astype(np.uint8)
    shift_x = int(round(math.sin(local_t * 4.5 + scene_idx) * 34))
    shift_y = int(round(math.cos(local_t * 3.5 + scene_idx) * 20))
    if scene_idx % 2 == 0:
        cv2.circle(fr, (w // 2 + shift_x, int(h * 0.36) + shift_y), 74, acc_bgr, -1)
        cv2.circle(fr, (w // 2 + shift_x - 16, int(h * 0.36) + shift_y - 18), 22, (252, 248, 240), -1)
        cv2.circle(fr, (w // 2 + shift_x, int(h * 0.36) + shift_y), 74, (248, 244, 234), 3)
    else:
        pts = np.array([
            [w // 2 + shift_x, int(h * 0.20) + shift_y],
            [w // 2 + 78 + shift_x, int(h * 0.45) + shift_y],
            [w // 2 - 78 + shift_x, int(h * 0.45) + shift_y],
        ], dtype=np.int32)
        cv2.fillPoly(fr, [pts], acc_bgr)
        cv2.polylines(fr, [pts], True, (252, 248, 240), 3)

    # Fine textured rim highlights for sharp micro-contrast (kept out of lower third for clean breathing room)
    for k in range(18):
        px = int((w * 0.12) + ((k * 37 + phase * 3) % int(w * 0.76)))
        py = int((h * 0.10) + ((k * 29 + scene_idx * 41) % int(h * 0.46)))
        cv2.line(fr, (px, py), (px + 14, py + 7), (250, 248, 242), 2)
    return fr


def _make_high_craft_video(path: Path, fps: int = 12) -> Path:
    """10-second multi-scene high-dynamic-range video with varied pacing, crisp detail, and dark-dip transition."""
    # 5 varied scenes: 1.5s, 2.0s, 2.5s, 1.8s, 2.2s -> 10.0s total (120 frames @ 12 fps)
    seg_frames = [18, 24, 30, 22, 26]
    frames: list[np.ndarray] = []
    for s_idx, cnt in enumerate(seg_frames):
        for k in range(cnt):
            fr = _render_craft_scene(s_idx, k / float(fps))
            # Add a real dark-dip transition entering scene 4 so multiple transition modes are present
            if s_idx == 3 and k >= cnt - 2:
                fr = (fr.astype(np.float32) * 0.12).astype(np.uint8)
            elif s_idx == 4 and k == 0:
                fr = (fr.astype(np.float32) * 0.15).astype(np.uint8)
            frames.append(fr)
    return _write_video(path, frames, fps=fps)


# ==================== 1. Version & 7-Track 30-Reference Viral Benchmark Registry ====================
def test_version_and_7_track_30_reference_registry():
    assert reelforge.__version__ == "6.3.0"
    benches = list_style_benchmarks()
    expected_ids = {
        "luxury_editorial",
        "hyper_asmr_bev_food",
        "product_cinema_fooh",
        "anime_cinematic_cm",
        "hd2d_pixel_diorama",
        "kinetic_explainer",
        "silent_hook_twist",
    }
    assert {b.style_id for b in benches} == expected_ids
    assert set(STYLE_BENCHMARKS) == expected_ids

    all_refs = list_all_references()
    assert len(all_refs) >= 25
    assert len(all_refs) == 30
    for b in benches:
        assert len(b.references) >= 4
        assert b.thresholds.min_excellence_score == EXCELLENCE_PASS_SCORE == 85.0
        assert b.thresholds.min_dynamic_range_luma >= 130.0
        assert b.thresholds.min_micro_contrast >= 15.0
        assert 0.25 <= b.thresholds.max_repeat_shot_ratio <= 0.40
        for r in b.references:
            assert r.source_url.startswith("https://")
            blob = json.dumps(r.to_dict(), ensure_ascii=False)
            assert not _HYPE_RX.search(blob)

    # Alias resolution & error handling
    assert get_style_benchmark("luxury").style_id == "luxury_editorial"
    assert get_style_benchmark("shinkai").style_id == "anime_cinematic_cm"
    assert get_style_benchmark("octopath").style_id == "hd2d_pixel_diorama"
    assert get_style_benchmark("fooh").style_id == "product_cinema_fooh"
    with pytest.raises(ValueError, match="unknown benchmark style"):
        get_style_benchmark("nonexistent_style")


# ==================== 2. Anti-Toy-Quality 6-Axis Visual Excellence Gate ====================
def test_visual_excellence_rejects_toy_videos_and_passes_high_craft(tmp_path):
    toy_grey = _make_toy_grey_video(tmp_path / "toy_grey.mp4")
    rep_toy = evaluate_visual_excellence(toy_grey, "luxury_editorial")
    assert rep_toy.verdict == "FAIL_TOY_QUALITY"
    assert rep_toy.overall_score < 60.0
    assert "FLAT_TOY_DYNAMIC_RANGE" in rep_toy.hard_defects
    assert "LOW_MICRO_CONTRAST" in rep_toy.hard_defects
    assert "BLACK_OPENING_FRAME" in rep_toy.hard_defects
    assert len(rep_toy.fixes) >= 3
    assert rep_toy.forecast["status"] == "UNVERIFIED"

    toy_rep = _make_repetitive_cluttered_video(tmp_path / "toy_repeat.mp4")
    rep_dup = evaluate_visual_excellence(toy_rep, "luxury_editorial")
    assert rep_dup.verdict == "FAIL_TOY_QUALITY"
    assert "REPETITIVE_SHOT_PADDING" in rep_dup.hard_defects
    assert "CLUTTERED_OR_CHEAP_TYPOGRAPHY" in rep_dup.hard_defects

    craft_mp4 = _make_high_craft_video(tmp_path / "high_craft.mp4")
    rep_good = evaluate_visual_excellence(
        craft_mp4,
        "luxury_editorial",
        metadata={"text_free_ratio": 0.65, "wcag_contrast": 8.2},
    )
    assert rep_good.verdict == "PASS_EXCELLENCE", rep_good.to_dict()
    assert rep_good.overall_score >= 85.0
    assert rep_good.hard_defects == ()
    assert len(rep_good.axes) == 6
    assert rep_good.forecast["status"] == "UNVERIFIED"


def test_visual_excellence_image_directory_mode(tmp_path):
    good_dir = tmp_path / "good_imgs"
    good_dir.mkdir()
    for i in range(4):
        cv2.imwrite(str(good_dir / f"frame_{i:02d}.png"), _render_craft_scene(i, 0.3 * i))
    rep_good = evaluate_visual_excellence(good_dir, "anime_cinematic_cm")
    assert rep_good.input_kind == "image_set"
    assert rep_good.verdict == "PASS_EXCELLENCE", rep_good.to_dict()
    assert rep_good.overall_score >= 85.0

    bad_dir = tmp_path / "bad_imgs"
    bad_dir.mkdir()
    for i in range(4):
        cv2.imwrite(str(bad_dir / f"frame_{i:02d}.png"), np.full((320, 180, 3), 120, dtype=np.uint8))
    rep_bad = evaluate_visual_excellence(bad_dir, "anime_cinematic_cm")
    assert rep_bad.verdict == "FAIL_TOY_QUALITY"
    assert rep_bad.overall_score < 60.0


def test_visual_excellence_catches_soft_blur_denoiser_smear_and_colab_sharp_defaults(tmp_path):
    """Blurred / OIDN denoiser-smeared frames must fail with SOFT_BLUR_DETAIL instead of scoring 95+."""
    blurred_frames = [
        cv2.GaussianBlur(_render_craft_scene(i % 5, 0.25 * i), (9, 9), 2.4)
        for i in range(6)
    ]
    rep_soft = evaluate_visual_excellence(blurred_frames, "product_cinema_fooh")
    assert rep_soft.verdict == "FAIL_TOY_QUALITY"
    assert "SOFT_BLUR_DETAIL" in rep_soft.hard_defects
    micro_axis = next(ax for ax in rep_soft.axes if ax.axis == "micro_contrast_sharpness")
    assert micro_axis.score < 70.0
    assert any(fx["defect"] == "SOFT_BLUR_DETAIL" for fx in rep_soft.fixes)

    # Colab Blender Cycles recipe enforces sharp pixel filter_width=1.0, >=128 samples, and restrained sharpen option
    out_dir = tmp_path / "sharp_colab"
    cloud_recipes.generate_cloud_recipe("product_cinema_fooh", "colab", out_dir)
    src = (out_dir / "render_product_cinema_fooh_cycles.py").read_text(encoding="utf-8")
    assert '"filter_width": 1.0' in src
    assert 'sc.cycles.pixel_filter_type = "BLACKMAN_HARRIS"' in src
    assert "sc.cycles.samples = max(128, int(samples))" in src
    assert "_enable_detail_sharpen_compositor" in src and "--sharpen" in src


# ==================== 3. Flow + Colab Cloud Recipe Bridge ====================
@pytest.mark.parametrize("style_id", ["luxury_editorial", "anime_cinematic_cm", "hd2d_pixel_diorama", "hyper_asmr_bev_food"])
def test_cloud_recipe_colab_generates_ast_verified_cycles_and_notebook(style_id, tmp_path):
    out_dir = tmp_path / f"colab_{style_id}"
    manifest = cloud_recipes.generate_cloud_recipe(style_id, "colab", out_dir)
    assert manifest["status"] == "HOLD" and manifest["approve_spend"] is False
    assert (out_dir / "recipe_manifest.json").is_file()

    py_path = out_dir / f"render_{style_id}_cycles.py"
    nb_path = out_dir / f"{style_id}_colab_gpu_pipeline.ipynb"
    assert py_path.is_file() and nb_path.is_file()

    src = py_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "import bpy" in src and 'view_transform = "AgX"' in src
    assert any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body)
    if style_id == "anime_cinematic_cm":
        assert "ShaderNodeShaderToRGB" in src and "TyndallShaft" in src
    elif style_id == "hd2d_pixel_diorama":
        assert "CompositorNodeScale" in src and "DioramaGodRays" in src
    elif style_id == "hyper_asmr_bev_food":
        assert "CrystalIce_" in src and "CausticGlass" in src

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and len(nb["cells"]) >= 4
    joined_nb = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert f"reelforge benchmark-style --style {style_id}" in joined_nb
    assert "runtime.unassign()" in joined_nb


@pytest.mark.parametrize("style_id", ["luxury_editorial", "product_cinema_fooh"])
def test_cloud_recipe_flow_generates_clean_2k_keyframe_and_omni_veo_sheet(style_id, tmp_path):
    out_dir = tmp_path / f"flow_{style_id}"
    manifest = cloud_recipes.generate_cloud_recipe(style_id, "flow", out_dir, subject="minimalist iced black coffee glass")
    assert manifest["status"] == "HOLD" and manifest["approve_spend"] is False
    json_path = out_dir / f"{style_id}_flow_shot_sheet.json"
    md_path = out_dir / f"{style_id}_flow_shot_sheet.md"
    assert json_path.is_file() and md_path.is_file()

    sheet = json.loads(json_path.read_text(encoding="utf-8"))
    assert sheet["status"] == "HOLD" and sheet["approve_spend"] is False
    assert sheet["forecast"]["status"] == "UNVERIFIED"
    assert len(sheet["shots"]) == 6
    assert len(sheet["benchmark_references"]) >= 4
    for shot in sheet["shots"]:
        # Every generated 2K keyframe prompt must pass ReelForge's prompt hygiene linter cleanly
        lr = lint_prompt(shot["keyframe_2k"]["prompt"], cause=shot["omni_veo_motion"]["physical_cause"])
        assert lr["verdict"] == "PASS", lr


# ==================== 4. CLI Integration & 5th Bundled Skill Hygiene ====================
def test_cli_benchmark_style_and_cloud_recipe_and_5th_skill(tmp_path, capsys):
    assert cli.main(["benchmark-style", "--list", "--json"]) == 0
    lst = json.loads(capsys.readouterr().out)
    assert lst["total_styles"] == 7 and lst["total_references"] == 30

    assert cli.main(["benchmark-style", "--style", "luxury_editorial", "--json"]) == 0
    prof = json.loads(capsys.readouterr().out)
    assert prof["style_id"] == "luxury_editorial" and prof["reference_count"] == 4

    toy_mp4 = _make_toy_grey_video(tmp_path / "cli_toy.mp4")
    assert cli.main(["benchmark-style", "--style", "luxury_editorial", "--video", str(toy_mp4), "--json"]) == 2
    toy_out = json.loads(capsys.readouterr().out)
    assert toy_out["verdict"] == "FAIL_TOY_QUALITY"

    craft_mp4 = _make_high_craft_video(tmp_path / "cli_craft.mp4")
    assert cli.main(["benchmark-style", "--style", "luxury_editorial", "--video", str(craft_mp4), "--json"]) == 0
    craft_out = json.loads(capsys.readouterr().out)
    assert craft_out["verdict"] == "PASS_EXCELLENCE" and craft_out["overall_score"] >= 85.0

    assert cli.main(["cloud-recipe", "--style", "hd2d_pixel_diorama", "--target", "colab", "--out", str(tmp_path / "r_colab"), "--json"]) == 0
    c_out = json.loads(capsys.readouterr().out)
    assert c_out["status"] == "HOLD" and c_out["target"] == "colab"

    assert cli.main(["cloud-recipe", "--style", "silent_hook_twist", "--target", "flow", "--out", str(tmp_path / "r_flow"), "--json"]) == 0
    f_out = json.loads(capsys.readouterr().out)
    assert f_out["status"] == "HOLD" and f_out["target"] == "flow"

    # 5th skill installed cleanly and passes prose hygiene within <= 3,200 B budget
    dest = tmp_path / "skills_dest"
    assert cli.main(["skills", "install", "--dest", str(dest)]) == 0
    s_out = json.loads(capsys.readouterr().out)
    assert "viral-style-benchmark/SKILL.md" in s_out["installed"]
    assert len(list(skills.SKILLS.glob("*/SKILL.md"))) == 5

    hyg = lint_docs_and_skills(ROOT, max_skill_bytes=3200, max_skill_lines=40)
    assert hyg["verdict"] == "PASS", hyg
    assert hyg["total_skill_bytes"] <= 3200
