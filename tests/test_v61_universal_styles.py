"""ReelForge v6.1.0 Universal Style Mastery tests (22 StylePacks, mini3d, puppet2d, blender_skills, editorial VF typography & skill)."""
from __future__ import annotations

import ast
import json
import math
import wave
from pathlib import Path

import cv2
import numpy as np
import pytest

import reelforge
from reelforge import cli, skills, styles
from reelforge.backends import blender_skills, mini3d, puppet2d
from reelforge.media import probe
from reelforge.post.master_assembler import (
    DEFAULT_VF_LOCK_WEIGHT,
    PRESETS,
    Card,
    CardLayer,
    Cut,
    SafeArea,
    Timeline,
    _apply_vf_weight,
    _strip_trailing_punct,
    assemble,
)
from reelforge.qa.enforced_rules import lint_docs_and_skills

ROOT = Path(__file__).resolve().parents[1]


def _write_test_wav(path: Path, seconds: float = 1.0, sr: int = 16000) -> Path:
    n = int(seconds * sr)
    t = np.arange(n, dtype=np.float32) / float(sr)
    # Modulated tone so RMS envelope has distinct speech-like peaks and quiet pauses
    env = np.where((t % 0.35) < 0.22, 0.7, 0.02).astype(np.float32)
    pcm = np.clip(env * np.sin(2.0 * math.pi * 240.0 * t), -1.0, 1.0)
    samples = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(samples.tobytes())
    return path


# ==================== 1. Version, 22 StylePacks, 14 Aliases & Smart Router ====================
def test_version_22_styles_and_route_style():
    assert reelforge.__version__ == "7.1.0"
    packs = styles.list_styles()
    assert len(packs) == 22
    new_five = {"hi_bit_pixel", "live2d_vtuber", "product_cinema_3d", "spatial_scan_3d", "procedural_mocap"}
    assert new_five <= set(styles.STYLE_PACKS)
    assert len(styles.STYLE_ALIASES) == 14

    # Alias resolution
    assert styles.get_style("pixel").id == "hi_bit_pixel"
    assert styles.get_style("vtuber").id == "live2d_vtuber"
    assert styles.get_style("astra").id == "product_cinema_3d"
    assert styles.get_style("blender_city").id == "spatial_scan_3d"
    assert styles.get_style("mocap").id == "procedural_mocap"

    # EN & ZH intent routing
    assert styles.route_style("Retro 16-bit hi-bit pixel sprite loop").id == "hi_bit_pixel"
    assert styles.route_style("2.5D 虛擬主播立繪對口型").id == "live2d_vtuber"
    assert styles.route_style("Luxury 3D product cinema packshot").id == "product_cinema_3d"
    assert styles.route_style("Procedural skyscraper city flyover architecture").id == "spatial_scan_3d"
    assert styles.route_style("Procedural mocap with 52 ARKit blendshapes").id == "procedural_mocap"
    assert styles.route_style("completely unrelated mystery fallback", default="commercial_ad").id == "noir_mystery"
    assert styles.route_style("unclassified neutral topic", default="commercial_ad").id == "commercial_ad"


# ==================== 2. Pure-CPU Mini3D Engine & Hi-Bit Pixel Shader ====================
def test_mini3d_product_box_uv_primitives_city_and_hi_bit_pixel(tmp_path):
    # Create a distinct front UV texture (left red, right blue)
    tex_path = tmp_path / "front_tex.png"
    tex = np.zeros((64, 64, 3), dtype=np.uint8)
    tex[:, :32] = (30, 40, 220)
    tex[:, 32:] = (220, 120, 30)
    cv2.imwrite(str(tex_path), tex)

    # Product box with UV texture + seamless loop
    sc_prod = mini3d.Mini3DScene(
        mode="product_box",
        width=270,
        height=480,
        trajectory="orbit",
        front_texture=tex_path,
        seamless_loop=True,
    )
    f0 = mini3d.render_frame(sc_prod, 0, 12)
    f6 = mini3d.render_frame(sc_prod, 6, 12)
    f12 = mini3d.render_frame(sc_prod, 12, 12)
    assert f0.shape == (480, 270, 3) and f0.dtype == np.uint8
    assert float(np.mean(np.abs(f0.astype(np.float32) - f6.astype(np.float32)))) > 4.0
    assert float(np.mean(np.abs(f0.astype(np.float32) - f12.astype(np.float32)))) < 1.0

    # Primitives + hi-bit pixel shader
    sc_pix = mini3d.Mini3DScene(
        mode="primitives",
        width=270,
        height=480,
        trajectory="hero_reveal",
        hi_bit_pixel=True,
        pixel_scale=6,
        palette_levels=5,
    )
    pngs = mini3d.render_png_sequence(sc_pix, tmp_path / "pix_seq", frames=4)
    assert len(pngs) == 4 and all(p.is_file() for p in pngs)
    pix_frame = cv2.imread(str(pngs[0]))
    assert pix_frame is not None and pix_frame.shape == (480, 270, 3)
    # Ordered quantization collapses continuous gradients into discrete stepped color blocks
    assert len(np.unique(pix_frame.reshape(-1, 3), axis=0)) <= 5**3

    # City grid flyover rendered to MP4 and verified with probe()
    sc_city = mini3d.Mini3DScene(mode="city_grid", width=320, height=180, trajectory="flyover")
    out_mp4 = tmp_path / "city_flyover.mp4"
    meta = mini3d.render_video(sc_city, out_mp4, frames=12, fps=12)
    assert out_mp4.is_file() and meta["engine"] == "mini3d_cpu" and len(meta["sha256"]) == 64
    info = probe(out_mp4)
    assert (info["width"], info["height"], info["frames"]) == (320, 180, 12)


# ==================== 3. Pure-CPU Puppet2D, 52 ARKit Blendshapes & 8-Dir Sprite Sheet ====================
def test_puppet2d_rig_blendshapes_lipsync_and_spritesheet(tmp_path):
    assert len(puppet2d.ARKIT_52_BLENDSHAPES) == 52
    assert len(set(puppet2d.ARKIT_52_BLENDSHAPES)) == 52

    w_happy = puppet2d.expression_weights("happy")
    w_surp = puppet2d.expression_weights("surprised", overrides={"jawOpen": 0.9})
    assert len(w_happy) == 52 and w_happy["mouthSmileLeft"] > 0.5
    assert w_surp["jawOpen"] == pytest.approx(0.9)
    w_mid = puppet2d.blend_expressions(w_happy, w_surp, 0.5)
    assert len(w_mid) == 52 and w_mid["jawOpen"] == pytest.approx(0.45, abs=0.01)

    with pytest.raises(ValueError, match="unknown expression preset"):
        puppet2d.expression_weights("invalid_mood")
    with pytest.raises(ValueError, match="unknown ARKit blendshape"):
        puppet2d.expression_weights("neutral", overrides={"notARealShape": 0.5})

    wav = _write_test_wav(tmp_path / "voice.wav", seconds=0.6, sr=16000)
    env = puppet2d.audio_rms_envelope(wav, fps=12, frames=8)
    assert env.shape == (8,) and float(env.max()) > 0.8 and float(env.min()) < 0.2

    rig = puppet2d.make_demo_character_rig(width=270, height=480)
    out_mp4 = tmp_path / "vtuber_clip.mp4"
    meta = puppet2d.render_puppet_video(rig, out_mp4, frames=12, fps=12, audio_wav=wav, expression="happy", gesture="wave")
    assert out_mp4.is_file() and meta["engine"] == "puppet2d_cpu"
    info = probe(out_mp4)
    assert (info["width"], info["height"], info["frames"]) == (270, 480, 12)

    # 8-direction pixel sprite sheet
    sheet = puppet2d.make_demo_8dir_spritesheet(cell_size=24, cols=4)
    assert (sheet.cell_w, sheet.cell_h) == (24, 24)
    tiles = {d: sheet.frame(d, 1, scale=4) for d in puppet2d.DIRECTIONS_8}
    assert all(t.shape == (96, 96, 4) for t in tiles.values())
    # North (back of head) differs from South (eyes visible)
    assert not np.array_equal(tiles["N"], tiles["S"])


# ==================== 4. Headless Blender Pure-Code AST-Verified Compiler ====================
@pytest.mark.parametrize("pipeline", ["product_cinema", "cinematic_city", "spatial_room", "character_turnaround"])
def test_blender_skills_all_four_pipelines_compile_and_ast_verify(pipeline, tmp_path):
    out_py = tmp_path / f"{pipeline}.py"
    res = blender_skills.compile_blender_script(
        pipeline,
        {"width": 720, "height": 1280, "fps": 24, "frames": 48, "output": f"{pipeline}.mp4"},
        out_path=out_py,
    )
    assert out_py.is_file() and res["ast_valid"] is True and res["pipeline"] == pipeline
    src = out_py.read_text(encoding="utf-8")
    tree = ast.parse(src)
    assert "import bpy" in src and any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body)
    if pipeline == "character_turnaround":
        assert "mouthSmileLeft" in src and "shape_key_add" in src


def test_blender_skills_rejects_unknown_pipeline():
    with pytest.raises(ValueError, match="unknown Blender pipeline"):
        blender_skills.compile_blender_script("nonexistent")  # type: ignore[arg-type]


# ==================== 5. Master Assembler Editorial Preset, VF Weight Lock & Punctuation Strip ====================
def test_editorial_clean_preset_vf_weight_strip_punct_and_v13_compat(tmp_path):
    assert "editorial_clean" in PRESETS
    assert PRESETS["editorial_clean"]["backing"] == "clean_shadow"

    # Trailing punctuation stripper preserves ？ and ！ while stripping 。/，/、
    assert _strip_trailing_punct("深色玻璃瓶身。\n無添加香精，") == "深色玻璃瓶身\n無添加香精"
    assert _strip_trailing_punct("真的這麼純粹？") == "真的這麼純粹？"
    assert _strip_trailing_punct("立即探索！") == "立即探索！"

    # Fake Variable Font stub verifies auto-lock from thin default (100) to SemiBold (620) and explicit override
    class _FakeThinVF:
        def __init__(self, default_w: int = 100):
            self.default_w = default_w
            self.applied: list[int] | None = None

        def get_variation_axes(self):
            return [{"name": b"Weight", "minimum": 100, "default": self.default_w, "maximum": 900}]

        def set_variation_by_axes(self, coords):
            self.applied = list(coords)

    thin = _FakeThinVF(default_w=100)
    _apply_vf_weight(thin, None)
    assert thin.applied == [DEFAULT_VF_LOCK_WEIGHT]

    regular = _FakeThinVF(default_w=400)
    _apply_vf_weight(regular, None)
    assert regular.applied is None
    _apply_vf_weight(regular, 700)
    assert regular.applied == [700]

    # Backward compatibility with v1.3 schema: defaults stay quiet and are listed in Card.NEW
    assert {"font_weight", "strip_trailing_punct"} <= Card.NEW
    plain_card = Card(text="Hello", first=0, last=11)
    dumped = plain_card.model_dump()
    assert "font_weight" not in dumped and "strip_trailing_punct" not in dumped

    # End-to-end assembly with editorial_clean + strip_trailing_punct + font_weight
    src_mp4 = tmp_path / "bg.mp4"
    mini3d.render_video(
        mini3d.Mini3DScene(
            mode="product_box",
            width=540,
            height=960,
            bg_top_rgb=(36, 38, 46),
            bg_bottom_rgb=(18, 20, 26),
            floor_rgb=(24, 26, 34),
        ),
        src_mp4,
        frames=12,
        fps=12,
    )
    ed_card = Card(
        preset="editorial_clean",
        text="Clean Editorial Line。",
        first=0,
        last=11,
        font_weight=620,
        strip_trailing_punct=True,
    )
    tl = Timeline(
        width=540,
        height=960,
        fps=12,
        total_frames=12,
        safe_area=SafeArea(top=0.10, bottom=0.16, left=0.08, right=0.08),
        cuts=[Cut(id="c1", source=src_mp4, first=0, last=11)],
        cards=[ed_card],
    )
    layer = CardLayer(ed_card, tl)
    assert layer.shown == "Clean Editorial Line"

    master_mp4 = tmp_path / "editorial_master.mp4"
    rep = assemble(tl, master_mp4)
    assert master_mp4.is_file() and rep["frames"] == 12 and len(rep["cards"]) == 1 and rep["cards"][0]["contrast"] >= 5.2


# ==================== 6. Bundled 4th Skill & Prose Hygiene ====================
def test_universal_style_mastery_skill_install_and_hygiene(tmp_path, capsys):
    dest = tmp_path / "skills_out"
    assert cli.main(["skills", "install", "--dest", str(dest)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert "universal-style-mastery/SKILL.md" in payload["installed"]
    assert (dest / "universal-style-mastery/SKILL.md").is_file()
    assert len(list(skills.SKILLS.glob("*/SKILL.md"))) == 7

    hyg = lint_docs_and_skills(ROOT, max_skill_bytes=3200, max_skill_lines=40)
    assert hyg["verdict"] == "PASS", hyg
