"""Shared planner primitives consolidated across ideation, viral_blueprint, script2video, novel2series, and api.

Eliminates duplicated aspect/voice/camera/canvas2d/rhythm/hook/foley/voiceover builders and provides
unified v5.0/v6.0 feature wiring (speed_ramp, split_stream, behind_subject, BrandOverlay,
voice_instruction, Hormozi max_words_per_cue, and 0-3s pattern-interrupt micro-cuts).
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any, Literal

from reelforge.audio.sfx_synth import KIND_MATERIAL
from reelforge.audio.tts import PROVIDERS
from reelforge.backends.threejs_fx import rgb
from reelforge.cinema import (
    CameraAngle,
    CameraGrammar,
    CameraTrajectory,
    ShotSize,
    camera_to_canvas2d,
)
from reelforge.media import luminance
from reelforge.planner.taste import (
    VALID_SHOT_SIZES,
    VALID_TRAJECTORIES,
    TasteProfile,
    strip_banned_phrases,
)
from reelforge.post.master_assembler import PRESETS as CAPTION_PRESETS
from reelforge.styles import StylePack, safe_area_for_aspect

AspectName = Literal["9:16", "16:9", "1:1"]
HookArchetype = Literal["contrarian", "loss_aversion", "result_first", "data_shock", "open_loop"]

HOOK_ARCHETYPES: tuple[HookArchetype, ...] = (
    "contrarian",
    "loss_aversion",
    "result_first",
    "data_shock",
    "open_loop",
)
ASPECT_SIZES: dict[AspectName, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}
ASPECT_PLATFORMS: dict[AspectName, tuple[str, ...]] = {
    "9:16": ("all",),
    "16:9": ("youtube_longform", "x_video", "bilibili"),
    "1:1": ("x_video", "bilibili", "xiaohongshu_douyin"),
}
VOICE_PROVIDER_ALIASES: dict[str, str] = {
    "breezy": "breezyvoice",
    "kokoro-fastapi": "kokoro_fastapi",
    "f5": "f5_tts",
    "cosyvoice": "cosyvoice3",
    "qwen3": "qwen3_tts",
}
STICK_POSES: tuple[str, ...] = ("point_board", "talk", "think", "wave", "walk", "jump")
MG_VARIANTS: tuple[str, ...] = ("title_split", "default", "gauge", "checklist", "packshot")
ANIMATIC_MOVES: tuple[str, ...] = ("dolly_in", "pan_right", "tilt_up", "crane")
KB_MOTIONS: tuple[str, ...] = ("push_in", "pan_lr", "pull_out", "parallax_depth", "specular_sweep")
CAMERA_BY_IDX: tuple[tuple[ShotSize, CameraAngle, CameraTrajectory, int], ...] = (
    ("CU", "eye_level", "dolly_in", 50),
    ("MS", "eye_level", "truck_right", 35),
    ("ECU", "low_angle", "dolly_in", 85),
    ("MCU", "eye_level", "rack_focus", 50),
    ("WS", "high_angle", "orbit", 28),
    ("MCU", "eye_level", "dolly_out", 35),
)
DUAL_SPEAKER_LIGHT: tuple[str, ...] = ("#7DF9FF", "#FFD166", "#FF9F43", "#A8FF78")
DUAL_SPEAKER_DARK: tuple[str, ...] = ("#0F5C4D", "#A61C3C", "#2B4C7E", "#6B3E26")
_HORMOZI_STYLES: frozenset[str] = frozenset({"kinetic_lyric", "faceless_split"})
_SPEED_RAMP_STYLES: frozenset[str] = frozenset({"kinetic_lyric", "donghua_3d", "blockbuster", "kinetic_editorial"})
_CJK_RX = re.compile(r"[\u4e00-\u9fff]")


def is_cjk(text: str) -> bool:
    return bool(_CJK_RX.search(text))


def slugify(text: str, prefix: str = "studio", max_len: int = 24) -> str:
    raw = "".join(c.lower() if (c.isascii() and c.isalnum()) else "-" for c in text).strip("-")
    raw = re.sub(r"-{2,}", "-", raw)[:max_len].strip("-")
    if not raw or not raw[0].isalnum():
        raw = f"{prefix}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:6]}"
    return raw


def polarity_compatible(base_color: str, candidate: str) -> bool:
    return (float(luminance(rgb(base_color))) <= 0.18) == (float(luminance(rgb(candidate))) <= 0.18)


def resolve_voice_provider(raw: str) -> str:
    key = raw.strip().lower()
    if not key:
        return ""
    resolved = VOICE_PROVIDER_ALIASES.get(key, key)
    allowed = ("auto", "prerecorded", *PROVIDERS)
    if resolved not in allowed:
        raise ValueError(f"unknown voice_provider {raw!r}; choose {', '.join(allowed)}")
    return resolved


def parse_voice_arg(voice: str, taste: TasteProfile | None) -> tuple[str, TasteProfile | None]:
    """Split a high-level voice arg into (voice_provider, updated TasteProfile with voice_id)."""
    v = voice.strip()
    if not v:
        return "", taste
    known_provs = {"auto", "prerecorded", *VOICE_PROVIDER_ALIASES, *PROVIDERS}
    if v.lower() in known_provs:
        return resolve_voice_provider(v), taste
    return "auto", (taste or TasteProfile()).model_copy(update={"voice_id": v})


def build_viral_hooks(topic: str, *, taste: TasteProfile | None = None, zh_tie_prefix: str = "再看細節") -> dict[HookArchetype, tuple[str, str]]:
    """Build concrete, zero-cliche A/B hooks across all 5 psychological archetypes in CJK or English."""
    cjk = is_cjk(topic)
    short = topic.strip()[:14] if cjk else " ".join(topic.strip().split()[:5])
    if cjk:
        raw: dict[HookArchetype, tuple[str, str]] = {
            "contrarian": (f"多數看法都反了：{short}", f"先拆解對{short}的常見誤解"),
            "loss_aversion": (f"少看這一步，{short}效果直接打折", f"略過這細節，{short}立刻失真"),
            "result_first": (f"先看成品：{short}的實測變化", f"結果在前：{short}如何成型"),
            "data_shock": (f"一組實測落差看懂{short}", f"關鍵對照數據揭開{short}"),
            "open_loop": (f"為何{short}不照直覺運轉？", f"盯緊這處：{short}的轉折點"),
        }
    else:
        raw = {
            "contrarian": (f"The usual instinct on {short} is backward", f"Why common habits miss {short}"),
            "loss_aversion": (f"Skip this step and {short} breaks down", f"One missed detail costs {short}"),
            "result_first": (f"Result first: {short} in clear motion", f"Start at the final payoff of {short}"),
            "data_shock": (f"One measured gap explains {short}", f"Compare the numbers behind {short}"),
            "open_loop": (f"Why {short} moves against intuition", f"Watch this single joint inside {short}"),
        }
    if taste is None or not taste.banned_phrases:
        return raw
    cleaned: dict[HookArchetype, tuple[str, str]] = {}
    for arch, (a, b) in raw.items():
        ca = strip_banned_phrases(a, taste) or a
        cb = strip_banned_phrases(b, taste) or b
        if ca == cb:
            cb = f"{zh_tie_prefix}：{short}" if cjk else f"Look closer: {short}"
        cleaned[arch] = (ca, cb)
    return cleaned


def camera_for_beat(
    idx: int,
    *,
    is_rehook: bool,
    taste: TasteProfile | None,
    progression: tuple[tuple[ShotSize, CameraAngle, CameraTrajectory, int], ...] = CAMERA_BY_IDX,
) -> CameraGrammar:
    if is_rehook:
        return CameraGrammar(shot_size="ECU", angle="low_angle", trajectory="dolly_in", focal_mm=85)
    size, angle, traj, focal = progression[idx % len(progression)]
    if taste is not None and idx % 2 == 0:
        if taste.preferred_shot_size in VALID_SHOT_SIZES:
            size = taste.preferred_shot_size  # type: ignore[assignment]
        if taste.preferred_trajectory in VALID_TRAJECTORIES:
            traj = taste.preferred_trajectory  # type: ignore[assignment]
    return CameraGrammar(shot_size=size, angle=angle, trajectory=traj, focal_mm=focal)


def canvas2d_params_for_beat(
    pack: StylePack,
    idx: int,
    card_text: str,
    cam: CameraGrammar,
    *,
    visual_text: str = "",
    speakers: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Build valid Canvas2DSpec params varied cleanly per beat so shots stay visually distinct."""
    params = dict(pack.canvas2d_params)
    mode = pack.canvas2d_mode
    if mode == "stick_figure":
        params["pose"] = STICK_POSES[idx % len(STICK_POSES)]
    elif mode == "flat_infographic":
        var = params.get("variant", "default")
        if var == "storyboard_animatic":
            params["camera_move"] = ANIMATIC_MOVES[idx % len(ANIMATIC_MOVES)]
            params["title"] = card_text[:60]
        elif var in ("vox_documentary", "noir_mystery", "podcast_split", "kinetic_editorial"):
            params["title"] = card_text[:60]
            if visual_text:
                params["highlight_text"] = visual_text[:100]
            if var == "podcast_split" and speakers:
                params["speakers"] = list(speakers[:2])
        else:
            params["variant"] = MG_VARIANTS[idx % len(MG_VARIANTS)]
            params["title"] = card_text[:60]
    elif mode == "ken_burns_25d" and idx > 0:
        if params.get("motion") not in ("specular_sweep", "parallax_depth"):
            params["motion"] = KB_MOTIONS[idx % len(KB_MOTIONS)]
    elif mode == "manga_motion":
        params["speech_text"] = card_text[:40]
        params["speedlines"] = "radial" if idx % 2 == 0 else "diagonal"
    return camera_to_canvas2d(cam, params)


def ensure_rhythm_cv(frames: list[int], fps: int, *, min_cv: float = 0.19) -> list[int]:
    """Deterministically widen alternating non-hook beats (never shrinking below voice floors) so CV >= min_cv."""
    n = len(frames)
    if n < 3:
        return frames
    out = list(frames)

    def _cv(vals: list[int]) -> float:
        mean = sum(vals) / len(vals)
        if mean <= 0:
            return 0.0
        return ((sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5) / mean

    if _cv(out) >= 0.18:
        return out
    peak_indices = [i for i in range(1, n) if i % 2 == 0] or [n - 1]
    max_f = max(fps, round(58.0 * fps))
    step = max(max(1, fps // 2), round((sum(out) / n) * 0.14))
    for _ in range(16):
        if _cv(out) >= min_cv:
            break
        for pi in peak_indices:
            out[pi] = min(max_f, out[pi] + step)
    return out


def beat_voice_instruction(idx: int, total: int, *, is_rehook: bool, cjk: bool) -> str:
    """Per-beat acting/delivery direction wired into Segment.voice_instruction."""
    if idx == 0:
        return "語氣果斷緊湊，首句直接拋出懸念" if cjk else "crisp, energetic opening hook with brisk delivery"
    if is_rehook:
        return "語氣略降後突然上揚，強調關鍵轉折" if cjk else "slight suspense dip into sharp emphasis on the twist"
    if idx == total - 1:
        return "沉穩收斂，尾音堅定清晰" if cjk else "grounded, resonant closing cadence with clear payoff"
    return "清晰自然解說節奏，重音落在關鍵詞" if cjk else "clear documentary pacing with crisp emphasis on key terms"


def apply_v6_shot_fx(
    shot: dict[str, Any],
    *,
    idx: int,
    is_rehook: bool,
    pack: StylePack | None,
    enable_speed_ramp: bool = False,
    behind_subject: bool = False,
    card_pos: str = "top",
) -> dict[str, Any]:
    """Wire v5.0/v6.0 shot-level features (speed_ramp, behind_subject+matte) cleanly into a BriefShot dict."""
    want_ramp = enable_speed_ramp or (pack is not None and pack.id in _SPEED_RAMP_STYLES and is_rehook)
    if want_ramp and idx > 0 and float(shot.get("seconds", 0.0)) >= 1.2:
        curve = "punch_slow_mo" if is_rehook else "hero_ramp"
        shot["speed_ramp"] = {"curve": curve, "strength": 0.42, "shutter_blend": True}
    if behind_subject and idx == 0 and card_pos != "bottom":
        # Safe behind_subject wiring: canvas2d stick_figure emits native CPU matte automatically
        if shot.get("engine") in ("canvas2d", "auto") and isinstance(shot.get("params"), dict) and shot["params"].get("mode") == "stick_figure":
            shot["card_layer"] = "behind_subject"
            shot["matte"] = True
            shot["params"] = {**shot["params"], "emit_matte": True}
    return shot


def apply_style_and_v6_brief(
    brief_dict: dict[str, Any],
    pack: StylePack | None,
    *,
    width: int,
    height: int,
    default_lut: str = "cool_tech",
    default_grain: float = 0.6,
    aspect: AspectName = "9:16",
    split_source: Path | str | None = None,
    split_ratio: float = 0.35,
    brand_text: str = "",
) -> dict[str, Any]:
    """Populate style/safe_area/look plus optional v5.0/v6.0 split_stream and BrandOverlay on a Brief dict."""
    if pack is not None:
        brief_dict["style"] = pack.id
        brief_dict["suite"] = pack.suite
        brief_dict["safe_area"] = safe_area_for_aspect(width, height).model_dump()
        look_d: dict[str, Any] = {}
        if pack.lut is not None:
            look_d["lut"] = pack.lut
        if pack.grain > 0.0:
            look_d["grain"] = pack.grain
        if pack.letterbox != "none":
            look_d["letterbox"] = pack.letterbox
        if look_d:
            brief_dict["look"] = look_d
    else:
        brief_dict["look"] = {"lut": default_lut, "grain": default_grain}
        if aspect != "9:16":
            brief_dict["safe_area"] = safe_area_for_aspect(width, height).model_dump()
    if split_source is not None:
        brief_dict["split_stream"] = {
            "source": str(split_source),
            "ratio": max(0.2, min(0.5, float(split_ratio))),
            "position": "bottom",
            "divider_px": 4,
        }
    if brand_text.strip():
        brief_dict["brand"] = {
            "watermark_text": brand_text.strip()[:48],
            "watermark_position": "top_right",
            "watermark_opacity": 0.45,
        }
    return brief_dict


def build_hook_foley_base() -> list[dict[str, Any]]:
    return [
        {"kind": "hook_grab", "material": KIND_MATERIAL["hook_grab"], "at_s": 0.0, "seconds": 0.25, "shot_id": sid, "align": "start"}
        for sid in ("hook-a", "hook-b")
    ]


def build_captions_dict(
    pack: StylePack | None,
    *,
    taste: TasteProfile | None = None,
    extra_keywords: tuple[str, ...] | list[str] = (),
    distinct_speakers: tuple[str, ...] = (),
    max_words_per_cue: int | None = None,
) -> dict[str, Any]:
    """Build polarity-safe Captions dict with TasteProfile overrides, speaker colors, and optional Hormozi burst cues."""
    cap_preset = pack.caption_preset if (pack and pack.caption_preset in CAPTION_PRESETS) else "bold_pop"
    base_color = CAPTION_PRESETS[cap_preset].get("color", "#FFFFFF")
    cap_dict: dict[str, Any] = {"preset": cap_preset}
    merged_kws: list[str] = list(dict.fromkeys(k for k in extra_keywords if k))
    if taste is not None:
        for kw in taste.keywords:
            if kw and kw not in merged_kws:
                merged_kws.append(kw)
        if taste.keyword_color and polarity_compatible(base_color, taste.keyword_color):
            cap_dict["keyword_color"] = taste.keyword_color
        if taste.speaker_colors:
            compat_sc = {k: v for k, v in taste.speaker_colors.items() if polarity_compatible(base_color, v)}
            if compat_sc:
                cap_dict["speaker_colors"] = compat_sc
    if merged_kws:
        cap_dict["keywords"] = merged_kws
    if "speaker_colors" not in cap_dict and len(distinct_speakers) >= 2:
        palette = DUAL_SPEAKER_DARK if float(luminance(rgb(base_color))) <= 0.18 else DUAL_SPEAKER_LIGHT
        cap_dict["speaker_colors"] = {spk: palette[i % len(palette)] for i, spk in enumerate(distinct_speakers)}
    eff_max_words = max_words_per_cue if max_words_per_cue is not None else (3 if (pack and pack.id in _HORMOZI_STYLES) else None)
    if eff_max_words is not None:
        cap_dict["max_words_per_cue"] = eff_max_words
    return cap_dict
