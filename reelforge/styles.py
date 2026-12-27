"""Declarative visual & audio StylePack registry (22 styles + aliases + smart router) and aspect-aware safe areas.

  reelforge styles [--json] [--style NAME]

Every style carries an explicit honesty tier (`native_cpu`, `asset_driven_cpu`, `animatic_preview`) so CPU-only runs
stay transparent about what is natively rendered vs. asset-driven vs. storyboard preview.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, replace
from typing import Any, Literal

from reelforge import memory
from reelforge.backends.registry import ready
from reelforge.backends.threejs_fx import SafeArea

HonestyTier = Literal["native_cpu", "asset_driven_cpu", "animatic_preview"]
LetterboxMode = Literal["none", "2.39:1", "1.85:1"]
CameraMode = Literal["moving", "locked", "2d_plate"]
Cadence = Literal[1, 2, 3]
AIUpgradePolicy = Literal["never", "auto_i2v", "hybrid_3d"]


@dataclass(frozen=True)
class StylePack:
    id: str
    title: str
    title_zh: str
    honesty_tier: HonestyTier
    lut: str | None
    grain: float
    letterbox: LetterboxMode
    caption_preset: str
    audio_mood: str
    default_sfx: str
    default_engine: str
    canvas2d_mode: str
    canvas2d_params: dict[str, Any]
    camera: CameraMode
    cadence: Cadence
    prompt_style_prefix: str
    transitions: tuple[str, ...]
    suite: str
    gpu_upgrade_note: str
    ai_upgrade: AIUpgradePolicy = "auto_i2v"
    preview_fallback: str = "canvas2d"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["transitions"] = list(self.transitions)
        return d


STYLE_PACKS: dict[str, StylePack] = {
    "blockbuster": StylePack(
        id="blockbuster",
        title="Blockbuster Cinema",
        title_zh="商業大片",
        honesty_tier="animatic_preview",
        lut="teal_orange",
        grain=1.2,
        letterbox="2.39:1",
        caption_preset="cinema_minimal",
        audio_mood="epic_brass_pad",
        default_sfx="cinematic_riser",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "storyboard_animatic", "focal_mm": 35, "camera_move": "dolly_in"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Anamorphic 35mm cinema frame, practical rim lighting, shallow depth of field, motivated camera dolly",
        transitions=("dip_dark", "luma_wipe", "match_zoom"),
        suite="short_drama",
        gpu_upgrade_note="CPU renders a 2.39:1 storyboard animatic preview; connect cloud ComfyUI (Wan 2.2 / Flux) or Fal/Flow for full cinema footage.",
    ),
    "commercial_ad": StylePack(
        id="commercial_ad",
        title="Commercial Ad",
        title_zh="商業廣告",
        honesty_tier="asset_driven_cpu",
        lut="commercial_clean",
        grain=0.3,
        letterbox="none",
        caption_preset="ad_packshot",
        audio_mood="upbeat_pulse",
        default_sfx="camera_shutter",
        default_engine="canvas2d",
        canvas2d_mode="ken_burns_25d",
        canvas2d_params={"mode": "ken_burns_25d", "motion": "specular_sweep"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Clean studio product photography, soft diffused key light, crisp specular highlight on packaging, neutral backdrop",
        transitions=("slide_cover", "match_zoom", "dissolve"),
        suite="commercial_brand",
        gpu_upgrade_note="Provide real product stills via start/refs for crisp 2.5D specular sweep on CPU, or use Blender/cloud I2V for full 3D spins.",
    ),
    "motion_2d": StylePack(
        id="motion_2d",
        title="2D Motion Graphics",
        title_zh="2D 動畫 / MG",
        honesty_tier="native_cpu",
        lut=None,
        grain=0.0,
        letterbox="none",
        caption_preset="bold_pop",
        audio_mood="upbeat_pulse",
        default_sfx="ui_pop",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "default"},
        camera="2d_plate",
        cadence=1,
        prompt_style_prefix="Crisp flat vector motion graphics, clean geometric shapes, high-contrast typography, smooth eased motion",
        transitions=("slide", "slide_cover", "whip"),
        suite="tech_explainer",
        gpu_upgrade_note="Native deterministic CPU rendering via canvas2d or manim; no GPU required.",
        ai_upgrade="never",
    ),
    "cgi_3d": StylePack(
        id="cgi_3d",
        title="3D CGI",
        title_zh="3D CGI",
        honesty_tier="native_cpu",
        lut="cool_tech",
        grain=0.4,
        letterbox="none",
        caption_preset="cinema_minimal",
        audio_mood="neutral",
        default_sfx="air_swell",
        default_engine="threejs",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "gauge"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Physically based 3D studio render, crisp clearcoat reflections, softbox lighting, smooth orbital camera",
        transitions=("zoom", "match_zoom", "dissolve"),
        suite="tech_explainer",
        gpu_upgrade_note="Uses Three.js (SwiftShader CPU) or Blender natively when installed; falls back to canvas2d flat_infographic otherwise.",
        ai_upgrade="hybrid_3d",
    ),
    "anime_cel": StylePack(
        id="anime_cel",
        title="Anime Cel / Manga Motion",
        title_zh="二次元 / 動態漫",
        honesty_tier="asset_driven_cpu",
        lut="cel_vivid",
        grain=0.2,
        letterbox="none",
        caption_preset="anime_outline",
        audio_mood="upbeat_pulse",
        default_sfx="anime_impact",
        default_engine="canvas2d",
        canvas2d_mode="manga_motion",
        canvas2d_params={"mode": "manga_motion", "cadence": 2, "speedlines": "radial"},
        camera="2d_plate",
        cadence=2,
        prompt_style_prefix="Clean Japanese cel animation frame, crisp ink lineart, two-tone cel shading, vivid sky palette",
        transitions=("whip", "slide", "glitch_cut"),
        suite="general_creative",
        gpu_upgrade_note="Supply character cel art via start/refs for on-twos manga motion on CPU, or use ComfyUI anime_cel_ref_api.json for AI cel video.",
    ),
    "stick_whiteboard": StylePack(
        id="stick_whiteboard",
        title="Stick Figure Whiteboard",
        title_zh="火柴人白板/黑板",
        honesty_tier="native_cpu",
        lut=None,
        grain=0.0,
        letterbox="none",
        caption_preset="pastel_ink",
        audio_mood="playful_pluck",
        default_sfx="chalk_write",
        default_engine="canvas2d",
        canvas2d_mode="stick_figure",
        canvas2d_params={"mode": "stick_figure", "canvas": "whiteboard_paper", "pose": "point_board", "boil_hz": 8.0},
        camera="2d_plate",
        cadence=1,
        prompt_style_prefix="Hand-drawn stick figure explainer on clean whiteboard paper, crisp marker strokes, simple diagram arrows",
        transitions=("slide", "dissolve"),
        suite="tech_explainer",
        gpu_upgrade_note="Native deterministic CPU stick-figure and whiteboard animation; no GPU required.",
        ai_upgrade="never",
    ),
    "fresh_pastel": StylePack(
        id="fresh_pastel",
        title="Fresh Pastel Minimal",
        title_zh="小清新極簡",
        honesty_tier="asset_driven_cpu",
        lut="pastel_airy",
        grain=0.5,
        letterbox="none",
        caption_preset="pastel_ink",
        audio_mood="airy_acoustic",
        default_sfx="organic_rustle",
        default_engine="canvas2d",
        canvas2d_mode="ken_burns_25d",
        canvas2d_params={"mode": "ken_burns_25d", "motion": "push_in"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Soft morning daylight, airy pastel palette, minimalist botanical composition, gentle natural shadows",
        transitions=("dissolve", "luma_wipe"),
        suite="general_creative",
        gpu_upgrade_note="Provide minimalist photos via start/refs for smooth Ken Burns motion on CPU, or use cloud I2V for natural breeze motion.",
    ),
    "storybook_25d": StylePack(
        id="storybook_25d",
        title="2.5D Parallax Storybook",
        title_zh="2.5D 視差繪本",
        honesty_tier="asset_driven_cpu",
        lut="warm_film",
        grain=0.4,
        letterbox="none",
        caption_preset="cinema_minimal",
        audio_mood="airy_acoustic",
        default_sfx="organic_rustle",
        default_engine="canvas2d",
        canvas2d_mode="ken_burns_25d",
        canvas2d_params={"mode": "ken_burns_25d", "motion": "parallax_depth"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Warm illustrated storybook plate, layered foreground and distant horizon, painterly gouache texture, golden light",
        transitions=("dissolve", "luma_wipe"),
        suite="general_creative",
        gpu_upgrade_note="Provide illustrated plates via start/refs for 2.5D depth parallax on CPU, or connect cloud I2V for animated storybook scenes.",
    ),
    "vox_documentary": StylePack(
        id="vox_documentary",
        title="Vox Documentary",
        title_zh="Vox 紀實解說",
        honesty_tier="native_cpu",
        lut="warm_film",
        grain=0.4,
        letterbox="none",
        caption_preset="cinema_minimal",
        audio_mood="airy_acoustic",
        default_sfx="ui_pop",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "vox_documentary"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Editorial documentary collage, warm archival paper grid, animated highlighter sweep, clean data evidence cards",
        transitions=("luma_wipe", "slide_cover", "dissolve"),
        suite="documentary",
        gpu_upgrade_note="Native deterministic CPU editorial documentary motion graphics via canvas2d; optionally mix archival stills via start/refs.",
        ai_upgrade="never",
    ),
    "noir_mystery": StylePack(
        id="noir_mystery",
        title="Noir Mystery",
        title_zh="黑金懸疑",
        honesty_tier="native_cpu",
        lut="bleach_bypass",
        grain=0.9,
        letterbox="none",
        caption_preset="cinema_minimal",
        audio_mood="epic_brass_pad",
        default_sfx="cinematic_riser",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "noir_mystery"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="High-contrast neo-noir investigative frame, directional warm spotlight vignette, evidence pinboard with crimson string",
        transitions=("luma_wipe", "dissolve", "slide_cover"),
        suite="short_drama",
        gpu_upgrade_note="Native CPU neo-noir evidence board and spotlight graphics via canvas2d; connect cloud ComfyUI for live-action noir plates.",
    ),
    "podcast_split": StylePack(
        id="podcast_split",
        title="Podcast Split-Screen",
        title_zh="雙人播客分屏",
        honesty_tier="native_cpu",
        lut="commercial_clean",
        grain=0.2,
        letterbox="none",
        caption_preset="bold_pop",
        audio_mood="neutral",
        default_sfx="ui_pop",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "podcast_split"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Dual-host podcast studio split frame, acoustic panel backdrop, reactive audio waveform bars, crisp speaker badges",
        transitions=("slide", "slide_cover", "dissolve"),
        suite="general_creative",
        gpu_upgrade_note="Native deterministic CPU dual-speaker split frame with audio-reactive waveforms; supply host clips via source/refs for real footage.",
        ai_upgrade="never",
    ),
    "kinetic_editorial": StylePack(
        id="kinetic_editorial",
        title="Kinetic Editorial",
        title_zh="極致動感排版",
        honesty_tier="native_cpu",
        lut="cool_tech",
        grain=0.1,
        letterbox="none",
        caption_preset="bold_pop",
        audio_mood="upbeat_pulse",
        default_sfx="ui_pop",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "kinetic_editorial"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Bold Swiss editorial kinetic framing, high-contrast typography layout, animated number ticker and comparison bar chart",
        transitions=("whip", "slide_cover", "match_zoom"),
        suite="tech_explainer",
        gpu_upgrade_note="Native deterministic CPU kinetic editorial graphics and comparison charts via canvas2d; no GPU required.",
        ai_upgrade="never",
    ),
    "claymation_stopmo": StylePack(
        id="claymation_stopmo",
        title="Claymation Stop-Motion",
        title_zh="黏土定格動畫",
        honesty_tier="asset_driven_cpu",
        lut="warm_film",
        grain=0.6,
        letterbox="none",
        caption_preset="pastel_ink",
        audio_mood="playful_pluck",
        default_sfx="organic_rustle",
        default_engine="canvas2d",
        canvas2d_mode="ken_burns_25d",
        canvas2d_params={"mode": "ken_burns_25d", "motion": "parallax_depth"},
        camera="2d_plate",
        cadence=3,
        prompt_style_prefix="Tactile hand-sculpted polymer clay miniature, warm studio practical key light, shallow macro tilt-shift depth, subtle thumbprint texture",
        transitions=("dissolve", "slide_cover"),
        suite="general_creative",
        gpu_upgrade_note="CPU renders on-threes stop-motion parallax from supplied clay stills via start/refs, or connect cloud I2V for sculpted stop-motion.",
    ),
    "faceless_split": StylePack(
        id="faceless_split",
        title="Faceless Split-Screen",
        title_zh="分屏留存剪輯",
        honesty_tier="native_cpu",
        lut="cool_tech",
        grain=0.2,
        letterbox="none",
        caption_preset="bold_pop",
        audio_mood="upbeat_pulse",
        default_sfx="ui_pop",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "kinetic_editorial"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Clean high-contrast vertical split-screen editorial layout, primary commentary frame paired with rhythmic kinetic lower loop",
        transitions=("whip", "slide_cover", "match_zoom"),
        suite="general_creative",
        gpu_upgrade_note="Native deterministic CPU split-screen layout via canvas2d + master_assembler split_stream; no GPU required.",
        ai_upgrade="never",
    ),
    "saas_demo": StylePack(
        id="saas_demo",
        title="SaaS Screen Demo",
        title_zh="產品演示錄屏",
        honesty_tier="native_cpu",
        lut="commercial_clean",
        grain=0.0,
        letterbox="none",
        caption_preset="bold_pop",
        audio_mood="upbeat_pulse",
        default_sfx="ui_pop",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "title_split"},
        camera="2d_plate",
        cadence=1,
        prompt_style_prefix="Crisp software interface showcase, smooth cursor zoom callout, clean rounded device bezel frame, clear step badges",
        transitions=("slide_cover", "match_zoom", "dissolve"),
        suite="tech_explainer",
        gpu_upgrade_note="Native deterministic CPU UI demo frames via canvas2d or screen_composer; no GPU required.",
        ai_upgrade="never",
    ),
    "kinetic_lyric": StylePack(
        id="kinetic_lyric",
        title="Kinetic Lyric",
        title_zh="節拍動態歌詞",
        honesty_tier="native_cpu",
        lut="cel_vivid",
        grain=0.3,
        letterbox="none",
        caption_preset="bold_pop",
        audio_mood="upbeat_pulse",
        default_sfx="anime_impact",
        default_engine="canvas2d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "kinetic_editorial"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Beat-locked kinetic typography stage, high-contrast rhythmic headline framing, dynamic visual pulses synchronized to drum hits",
        transitions=("whip", "glitch_cut", "match_zoom"),
        suite="general_creative",
        gpu_upgrade_note="Native deterministic CPU beat-synced kinetic typography via canvas2d + beatsync; no GPU required.",
        ai_upgrade="never",
    ),
    "donghua_3d": StylePack(
        id="donghua_3d",
        title="Donghua 3D / Webtoon Parallax",
        title_zh="國漫 3D / 條漫視差",
        honesty_tier="asset_driven_cpu",
        lut="cel_vivid",
        grain=0.3,
        letterbox="none",
        caption_preset="anime_outline",
        audio_mood="epic_brass_pad",
        default_sfx="anime_impact",
        default_engine="canvas2d",
        canvas2d_mode="manga_motion",
        canvas2d_params={"mode": "manga_motion", "cadence": 2, "speedlines": "radial"},
        camera="moving",
        cadence=2,
        prompt_style_prefix="Stylized 3D cel-shaded donghua lighting, crisp rim outline, multi-plane parallax depth, dramatic low-angle action framing",
        transitions=("whip", "match_zoom", "luma_wipe"),
        suite="short_drama",
        gpu_upgrade_note="Supply cel/webtoon plates via start/refs for on-twos parallax on CPU, or connect cloud ComfyUI (Wan 2.2 / VACE) for 3D donghua motion.",
    ),
    "hi_bit_pixel": StylePack(
        id="hi_bit_pixel",
        title="Hi-Bit Pixel 3D",
        title_zh="高清像素 3D",
        honesty_tier="native_cpu",
        lut=None,
        grain=0.0,
        letterbox="none",
        caption_preset="bold_pop",
        audio_mood="playful_pluck",
        default_sfx="ui_pop",
        default_engine="mini3d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "default"},
        camera="moving",
        cadence=2,
        prompt_style_prefix="Crisp hi-bit 3D pixel art render, 4x4 ordered Bayer dithering, quantized retro palette, nearest-neighbor sharp edges, 12fps rhythm",
        transitions=("slide", "glitch_cut", "whip"),
        suite="general_creative",
        gpu_upgrade_note="Native deterministic CPU 3D-to-pixel rendering via mini3d + puppet2d 8-direction sprite sheets; no GPU required.",
        ai_upgrade="never",
    ),
    "live2d_vtuber": StylePack(
        id="live2d_vtuber",
        title="Live2D / 2.5D VTuber",
        title_zh="2.5D Live2D 虛擬角色",
        honesty_tier="native_cpu",
        lut="cel_vivid",
        grain=0.1,
        letterbox="none",
        caption_preset="anime_outline",
        audio_mood="upbeat_pulse",
        default_sfx="ui_pop",
        default_engine="puppet2d",
        canvas2d_mode="manga_motion",
        canvas2d_params={"mode": "manga_motion", "cadence": 1},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Layered 2.5D Live2D anime character portrait, smooth breathing and blinking, secondary hair sway, audio-driven mouth sync",
        transitions=("slide_cover", "dissolve", "whip"),
        suite="general_creative",
        gpu_upgrade_note="Native deterministic CPU layered puppet animation with RMS lip-sync via puppet2d; supply custom RGBA layers or connect cloud I2V.",
    ),
    "product_cinema_3d": StylePack(
        id="product_cinema_3d",
        title="Product Cinema 3D",
        title_zh="電影級 3D 產品大片",
        honesty_tier="native_cpu",
        lut="commercial_clean",
        grain=0.15,
        letterbox="none",
        caption_preset="editorial_clean",
        audio_mood="upbeat_pulse",
        default_sfx="camera_shutter",
        default_engine="mini3d",
        canvas2d_mode="ken_burns_25d",
        canvas2d_params={"mode": "ken_burns_25d", "motion": "specular_sweep"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Luxury 3D product commercial studio, 3-point softbox lighting, continuous orbital macro camera, seamless loop, clean editorial typography",
        transitions=("match_zoom", "dip_dark", "dissolve"),
        suite="commercial_brand",
        gpu_upgrade_note="Native pure-CPU 3D hero rendering via mini3d with seamless loop, or compile headless Blender scripts via blender_skills.",
        ai_upgrade="hybrid_3d",
    ),
    "spatial_scan_3d": StylePack(
        id="spatial_scan_3d",
        title="Spatial Scan & City 3D",
        title_zh="真實尺度空間與城市 3D",
        honesty_tier="native_cpu",
        lut="cool_tech",
        grain=0.25,
        letterbox="none",
        caption_preset="cinema_minimal",
        audio_mood="epic_brass_pad",
        default_sfx="air_swell",
        default_engine="mini3d",
        canvas2d_mode="flat_infographic",
        canvas2d_params={"mode": "flat_infographic", "variant": "default"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Metric-scale 3D architectural interior and procedural skyscraper skyline flyover, atmospheric sunlight haze, smooth aerial dolly",
        transitions=("luma_wipe", "match_zoom", "dissolve"),
        suite="tech_explainer",
        gpu_upgrade_note="Native pure-CPU city grid flyover via mini3d, or compile metric-scale room/city bpy scripts via blender_skills.",
        ai_upgrade="hybrid_3d",
    ),
    "procedural_mocap": StylePack(
        id="procedural_mocap",
        title="Procedural Mocap & 52 Expressions",
        title_zh="程序化動作與 52 表情",
        honesty_tier="native_cpu",
        lut="commercial_clean",
        grain=0.1,
        letterbox="none",
        caption_preset="bold_pop",
        audio_mood="upbeat_pulse",
        default_sfx="ui_pop",
        default_engine="puppet2d",
        canvas2d_mode="stick_figure",
        canvas2d_params={"mode": "stick_figure", "canvas": "whiteboard_paper"},
        camera="moving",
        cadence=1,
        prompt_style_prefix="Keyframe-free procedural character motion rig with 52 ARKit facial blendshapes, natural gesture waves, studio inspection lighting",
        transitions=("slide_cover", "match_zoom", "dissolve"),
        suite="tech_explainer",
        gpu_upgrade_note="Native CPU procedural gestures & 52-blendshape expression engine via puppet2d, plus headless Blender turnaround rig via blender_skills.",
        ai_upgrade="hybrid_3d",
    ),
}

STYLE_ALIASES: dict[str, str] = {
    "short_drama": "blockbuster",
    "documentary": "vox_documentary",
    "tech_explainer": "motion_2d",
    "podcast_clip": "podcast_split",
    "pixel": "hi_bit_pixel",
    "hi_bit": "hi_bit_pixel",
    "vtuber": "live2d_vtuber",
    "live2d": "live2d_vtuber",
    "product_3d": "product_cinema_3d",
    "astra": "product_cinema_3d",
    "blender_city": "spatial_scan_3d",
    "spatial_3d": "spatial_scan_3d",
    "mocap": "procedural_mocap",
    "bob": "product_cinema_3d",
}

_STYLE_ROUTE_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("hi_bit_pixel", ("pixel", "hi-bit", "hi_bit", "8-bit", "16-bit", "sprite", "bayer", "dither", "像素", "精靈圖", "點陣")),
    ("live2d_vtuber", ("live2d", "vtuber", "2.5d character", "lip sync", "avatar", "虛擬主播", "虛擬角色", "立繪")),
    ("product_cinema_3d", ("product 3d", "product cinema", "3d product", "packshot", "astra", "luxury ad", "silent editorial", "產品大片", "3d產品", "3d盒", "精品廣告")),
    ("spatial_scan_3d", ("skyscraper", "city flyover", "spatial", "metric room", "architecture", "blender city", "城市飛越", "摩天城", "空間重建", "建築")),
    ("procedural_mocap", ("mocap", "blendshape", "52 expression", "arkit", "procedural motion", "turnaround", "動作捕捉", "程序化動作", "52表情")),
    ("donghua_3d", ("donghua", "webtoon", "國漫", "條漫")),
    ("anime_cel", ("anime", "manga", "cel", "二次元", "動漫", "漫畫")),
    ("claymation_stopmo", ("clay", "stop-motion", "stopmo", "黏土", "定格")),
    ("stick_whiteboard", ("stick figure", "whiteboard", "火柴人", "白板")),
    ("vox_documentary", ("vox", "documentary", "explainer", "紀實", "紀錄片", "科普")),
    ("noir_mystery", ("noir", "mystery", "detective", "懸疑", "黑金", "推理")),
    ("podcast_split", ("podcast", "interview", "播客", "訪談")),
    ("kinetic_lyric", ("lyric", "music video", "歌詞", "節拍文字")),
    ("kinetic_editorial", ("kinetic", "swiss", "排版", "字體動畫")),
    ("saas_demo", ("saas", "screen demo", "ui demo", "產品演示", "錄屏")),
    ("faceless_split", ("faceless", "split-screen", "分屏")),
    ("cgi_3d", ("cgi", "threejs", "3d render", "webgl")),
    ("blockbuster", ("blockbuster", "cinema", "drama", "電影", "短劇", "大片")),
    ("storybook_25d", ("storybook", "parallax", "繪本", "視差")),
    ("fresh_pastel", ("pastel", "minimal", "小清新", "極簡")),
    ("motion_2d", ("motion graphics", "mg", "2d動畫", "資訊圖")),
    ("commercial_ad", ("commercial", "ad", "brand", "廣告", "帶貨")),
)


def route_style(intent: str, *, default: str = "commercial_ad") -> StylePack:
    """Route a natural-language creative intent (EN/ZH) to the best matching canonical StylePack."""
    text = (intent or "").strip().lower()
    if not text:
        return get_style(default)
    direct = text.replace("-", "_").replace(" ", "_")
    if direct in STYLE_PACKS or direct in STYLE_ALIASES:
        return get_style(direct)
    for style_id, keywords in _STYLE_ROUTE_KEYWORDS:
        if any(kw in text for kw in keywords):
            return get_style(style_id)
    return get_style(default)

_PREFERRED_CAPTION_PRESETS: dict[str, str] = {
    "vox_documentary": "vox_highlight",
    "noir_mystery": "noir_type",
    "podcast_split": "podcast_dual",
    "kinetic_editorial": "kinetic_bold",
}


def _resolve_caption_preset(pack: StylePack) -> str:
    """Use upgraded v4.1 caption preset when available in master_assembler.PRESETS, else safe fallback."""
    preferred = _PREFERRED_CAPTION_PRESETS.get(pack.id)
    if preferred:
        try:
            from reelforge.post.master_assembler import PRESETS as CAPTION_PRESETS
            if preferred in CAPTION_PRESETS:
                return preferred
        except ImportError:
            pass
    return pack.caption_preset


def _resolve_pack(pack: StylePack) -> StylePack:
    """Resolve runtime engine availability for cgi_3d and upgraded caption presets."""
    caption_preset = _resolve_caption_preset(pack)
    if caption_preset != pack.caption_preset:
        pack = replace(pack, caption_preset=caption_preset)
    if pack.id != "cgi_3d":
        return pack
    if not memory.low() and ready("threejs") is True:
        return replace(pack, default_engine="threejs", honesty_tier="native_cpu")
    if ready("blender_local") is True:
        return replace(pack, default_engine="blender_local", honesty_tier="native_cpu")
    return replace(pack, default_engine="canvas2d", honesty_tier="animatic_preview")


def get_style(name: str) -> StylePack:
    """Resolve a core style id or track alias to its StylePack."""
    key = name.strip().lower().replace("-", "_")
    canonical = STYLE_ALIASES.get(key, key)
    if canonical not in STYLE_PACKS:
        choices = ", ".join([*STYLE_PACKS, *STYLE_ALIASES])
        raise ValueError(f"unknown style {name!r}; choose {choices}")
    return _resolve_pack(STYLE_PACKS[canonical])


def list_styles() -> list[StylePack]:
    """Return all 22 canonical StylePacks with runtime-resolved availability."""
    return [_resolve_pack(p) for p in STYLE_PACKS.values()]


def safe_area_for_aspect(width: int, height: int) -> SafeArea:
    """Platform-safe margins: asymmetric right/bottom clearance for vertical 9:16, symmetric for 16:9 and 1:1."""
    if height > width:
        return SafeArea(top=0.12, bottom=0.25, left=0.08, right=0.19)
    return SafeArea(top=0.10, bottom=0.14, left=0.08, right=0.08)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge styles", description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true", dest="as_json", help="print styles as JSON")
    ap.add_argument("--style", help="inspect a single style id or alias")
    ap.add_argument("--matrix", action="store_true", help="inspect the 100-style composable matrix")
    ap.add_argument("--category", default="", help="with --matrix: filter by category")
    ap.add_argument("--tier", default="", help="with --matrix: filter by honesty tier")
    ap.add_argument("--compose", default="", help="resolve a '+' composed style matrix expression")
    a = ap.parse_args(argv)
    try:
        if a.matrix or a.compose:
            from reelforge import styles_matrix
            sm_argv: list[str] = []
            if a.compose:
                sm_argv += ["--compose", a.compose]
            if a.category:
                sm_argv += ["--category", a.category]
            if a.tier:
                sm_argv += ["--tier", a.tier]
            if a.as_json:
                sm_argv.append("--json")
            return styles_matrix.main(sm_argv)
        if a.style:
            pack = get_style(a.style)
            if a.as_json:
                print(json.dumps(pack.to_dict(), ensure_ascii=False, indent=1))
            else:
                print(f"{pack.id} ({pack.title_zh}) [{pack.honesty_tier}] engine={pack.default_engine} mode={pack.canvas2d_mode}")
                print(f"  look: lut={pack.lut} grain={pack.grain} letterbox={pack.letterbox} caption={pack.caption_preset}")
                print(f"  audio: mood={pack.audio_mood} sfx={pack.default_sfx} camera={pack.camera} cadence={pack.cadence}")
                print(f"  upgrade: {pack.gpu_upgrade_note}")
            return 0
        packs = list_styles()
        if a.as_json:
            print(json.dumps({"styles": [p.to_dict() for p in packs], "aliases": dict(STYLE_ALIASES)}, ensure_ascii=False, indent=1))
        else:
            for p in packs:
                print(f"{p.id:<18} {p.title_zh:<14} tier={p.honesty_tier:<16} engine={p.default_engine:<10} mode={p.canvas2d_mode:<16} lut={p.lut or 'none'}")
            print("aliases: " + ", ".join(f"{k}->{v}" for k, v in STYLE_ALIASES.items()))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
