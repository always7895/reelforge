"""Zero-to-viral short-video blueprint generator (narrative archetypes, pacing curves, A/B hooks, Foley cue sheets).

  reelforge viral-plan --topic "How Ocean Waves Bend" --archetype problem_twist_proof --seconds 24 --out DIR
  reelforge viral-plan --topic "Cold Brew Science" --style commercial_ad --aspect 1:1 --out DIR

Generates a validated ReelForge `brief.json`, `hook_axes.json`, and material-tagged `foley_cues.json` that pass:
  - `reelforge lint-rules` (concrete physical causes, zero filler/hype)
  - `reelforge rhythm` (<=2 consecutive same-subject cuts, <=45% single-subject cap, CV >= 0.15)
  - `reelforge audio-realism` (material-tiered physical Foley loudness ceilings)

All view/retention projections remain strictly `UNVERIFIED`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Literal

from reelforge.audio.sfx_synth import KIND_MATERIAL
from reelforge.audio.words import speech_seconds
from reelforge.media import atomic_write_json
from reelforge.planner._common import (
    ASPECT_PLATFORMS as _ASPECT_PLATFORMS,
)
from reelforge.planner._common import (
    HOOK_ARCHETYPES,
    AspectName,
    HookArchetype,
    apply_style_and_v6_brief,
    apply_v6_shot_fx,
    beat_voice_instruction,
    build_captions_dict,
    build_viral_hooks,
    canvas2d_params_for_beat,
    slugify,
)
from reelforge.planner._common import (
    camera_for_beat as _camera_for_beat,
)
from reelforge.planner._common import (
    ensure_rhythm_cv as _ensure_rhythm_cv,
)
from reelforge.planner._common import (
    is_cjk as _is_cjk,
)
from reelforge.planner._common import (
    resolve_voice_provider as _resolve_voice_provider,
)
from reelforge.planner.taste import TasteProfile, load_taste, strip_banned_phrases
from reelforge.qa.audio_realism_gate import CEILINGS, resolve_material
from reelforge.qa.structure_gate import FORECAST
from reelforge.qa.visual_rhythm_gate import PRESETS, analyze_sequence
from reelforge.styles import get_style

Archetype = Literal["problem_twist_proof", "myth_bust", "before_after_science", "cinematic_sensory"]

_MATERIAL_TO_SFX: dict[str, str] = {
    "ambience": "air_swell",
    "soft_organic": "organic_rustle",
    "liquid": "soft_whoosh",
    "crisp_contact": "ui_pop",
    "impact": "warm_sub_pulse",
}
_ARCHETYPE_DEFAULT_HOOK: dict[Archetype, HookArchetype] = {
    "problem_twist_proof": "loss_aversion",
    "myth_bust": "contrarian",
    "before_after_science": "result_first",
    "cinematic_sensory": "open_loop",
}
_REHOOK_ROLES: frozenset[str] = frozenset({
    "twist_reveal",
    "evidence_flip",
    "reaction_3d",
    "kinetic_pour",
})

# Relative duration weights (sum to 1.0, guaranteed CV >= 0.18) and visual beat roles per archetype
ARCHETYPES: dict[Archetype, list[dict[str, Any]]] = {
    "problem_twist_proof": [
        {"role": "hook_interrupt", "subject": "hook_macro", "weight": 0.11, "effect": "caustics", "material": "crisp_contact", "card_pos": "center"},
        {"role": "pain_tension", "subject": "problem_context", "weight": 0.15, "effect": "ribbons", "material": "ambience", "card_pos": "top"},
        {"role": "twist_reveal", "subject": "mechanism_closeup", "weight": 0.22, "effect": "network", "material": "liquid", "card_pos": "center"},
        {"role": "rapid_proof_1", "subject": "proof_texture", "weight": 0.13, "effect": "nebula", "material": "soft_organic", "card_pos": "bottom"},
        {"role": "rapid_proof_2", "subject": "proof_action", "weight": 0.19, "effect": "caustics", "material": "crisp_contact", "card_pos": "bottom"},
        {"role": "payoff_loop", "subject": "product_hero", "weight": 0.20, "effect": "ribbons", "material": "ambience", "card_pos": "center"},
    ],
    "myth_bust": [
        {"role": "contrarian_hook", "subject": "myth_visual", "weight": 0.12, "effect": "network", "material": "crisp_contact", "card_pos": "center"},
        {"role": "false_belief", "subject": "common_mistake", "weight": 0.18, "effect": "ribbons", "material": "soft_organic", "card_pos": "top"},
        {"role": "evidence_flip", "subject": "mechanism_macro", "weight": 0.25, "effect": "caustics", "material": "liquid", "card_pos": "center"},
        {"role": "side_by_side", "subject": "comparison_split", "weight": 0.21, "effect": "nebula", "material": "crisp_contact", "card_pos": "bottom"},
        {"role": "takeaway_loop", "subject": "hero_resolution", "weight": 0.24, "effect": "network", "material": "ambience", "card_pos": "center"},
    ],
    "before_after_science": [
        {"role": "contrast_hook", "subject": "before_state", "weight": 0.12, "effect": "nebula", "material": "ambience", "card_pos": "center"},
        {"role": "micro_trigger", "subject": "active_ingredient", "weight": 0.17, "effect": "caustics", "material": "soft_organic", "card_pos": "top"},
        {"role": "reaction_3d", "subject": "mechanism_3d", "weight": 0.24, "effect": "network", "material": "liquid", "card_pos": "center"},
        {"role": "sensory_craft", "subject": "craft_detail", "weight": 0.18, "effect": "ribbons", "material": "crisp_contact", "card_pos": "bottom"},
        {"role": "after_payoff", "subject": "final_hero", "weight": 0.29, "effect": "caustics", "material": "ambience", "card_pos": "center"},
    ],
    "cinematic_sensory": [
        {"role": "asmr_hook", "subject": "origin_wide", "weight": 0.11, "effect": "caustics", "material": "ambience", "card_pos": "top"},
        {"role": "texture_macro", "subject": "raw_botanical", "weight": 0.16, "effect": "ribbons", "material": "soft_organic", "card_pos": "bottom"},
        {"role": "kinetic_pour", "subject": "liquid_motion", "weight": 0.22, "effect": "nebula", "material": "liquid", "card_pos": "center"},
        {"role": "precision_science", "subject": "crystal_3d", "weight": 0.17, "effect": "network", "material": "crisp_contact", "card_pos": "top"},
        {"role": "ritual_serve", "subject": "daily_moment", "weight": 0.14, "effect": "ribbons", "material": "liquid", "card_pos": "bottom"},
        {"role": "pack_hero", "subject": "hero_packshot", "weight": 0.20, "effect": "caustics", "material": "ambience", "card_pos": "center"},
    ],
}

# Per-role differentiated visual / physical cause / card copy: (zh_pic, zh_cause, zh_card, en_pic, en_cause, en_card)
_ROLE_COPY: dict[str, tuple[str, str, str, str, str, str]] = {
    "hook_interrupt": (
        "{s}首幀微距定格，高對比側光直擊異常現象邊緣",
        "快速推近鎖定接觸點，前景光影立即打破視覺靜止",
        "破題視覺定格",
        "Macro opening frame of {s} sculpted by crisp sidelight on frame one",
        "Immediate push-in locks onto the physical focal point and breaks stillness",
        "Interrupt Frame",
    ),
    "pain_tension": (
        "{s}常見失效現場中景，對照日常操作中容易忽略的瓶頸",
        "鏡頭橫移掃過阻塞處，陰影與阻力方向清楚標出痛點",
        "痛點瓶頸顯影",
        "Medium field view showing where standard setups around {s} stall out",
        "Lateral camera glide exposes friction and misalignment across the contact zone",
        "Hidden Bottleneck",
    ),
    "twist_reveal": (
        "關鍵轉折極近距剖面，揭開{s}內部真正的連動機關",
        "景深猛然聚焦核心接面，結構位移逆轉原本走向",
        "關鍵轉折：機制翻轉",
        "Tight cutaway reveal exposing the hidden physical pivot inside {s}",
        "Sharp rack focus locks onto the inner joint as motion reverses direction",
        "Wait: The Mechanism Flips",
    ),
    "rapid_proof_1": (
        "{s}表層紋理與受力痕跡微距特寫，呈現可驗證的實測證據",
        "柔和斜光滑過細部結構，微幅形變直觀印證原理",
        "實測紋理證據",
        "Macro texture proof capturing measurable surface response on {s}",
        "Raking light travels along the contour as fine physical change settles in",
        "First Proof",
    ),
    "rapid_proof_2": (
        "手部實作測試{s}的近景連拍，操作回饋俐落明確",
        "直接施加真實物理負荷，機構同步回彈完成驗證",
        "上手負荷驗證",
        "Hands-on action test driving {s} through a real physical load cycle",
        "Direct manual pressure triggers crisp mechanical recovery in real time",
        "Live Action Proof",
    ),
    "payoff_loop": (
        "{s}完整主體中景定格，構圖與光影自然回扣首幀焦點",
        "平穩拉遠展開全貌並微幅回正，無縫銜接循環起點",
        "核心成果回扣",
        "Clean hero frame resolving {s} back to the opening visual silhouette",
        "Balanced dolly-out settles framing smoothly into a clean loop anchor",
        "Full Payoff",
    ),
    "contrarian_hook": (
        "{s}反直覺實景特寫，第一眼即呈現與常識相反的物理現象",
        "鏡頭緊貼邊界推近，光線折射立即展現反差動態",
        "反直覺開場",
        "Counterintuitive close-up of {s} defying standard expectation at frame one",
        "Tight forward push tracks physical motion moving opposite to common intuition",
        "Contrarian Open",
    ),
    "false_belief": (
        "舊有錯誤做法實景中景，清楚呈現{s}常見誤區如何發生",
        "平移鏡頭標示偏移軌跡，物理失衡過程完整現形",
        "常見誤區對照",
        "Clear demonstration of the common misconception around {s} under neutral light",
        "Lateral tracking follows the misguided motion path as efficiency drops",
        "The False Habit",
    ),
    "evidence_flip": (
        "微距剖面翻轉鏡頭，實證揭開{s}真正起作用的關鍵節點",
        "焦點由表層切入內部核心，受力傳導路徑一次看清",
        "關鍵轉折：實證翻轉",
        "Macro evidence flip uncovering the actual physical force behind {s}",
        "Focal pull plunges past surface clutter to trace real energy transfer",
        "Turn: Real Evidence",
    ),
    "side_by_side": (
        "左右分屏對照實拍，將{s}的舊法與正解並列檢驗",
        "雙側動作同步推進，位移幅度與穩定度高下立判",
        "左右實景對照",
        "Split-frame comparison placing flawed and corrected {s} behavior side by side",
        "Synchronized movement reveals immediate divergence in stability and alignment",
        "Side-by-Side Test",
    ),
    "takeaway_loop": (
        "{s}定格總結中景，乾淨光線聚焦唯一該記住的物理原則",
        "緩慢後拉收斂視線，將核心要點自然銜接回開場",
        "重點回扣定格",
        "Resolved hero frame distilling {s} down to one clear takeaway rule",
        "Calm pullback settles geometry back into the opening framing cue",
        "Takeaway Rule",
    ),
    "contrast_hook": (
        "{s}轉變前原始狀態近景，靜謐暗調為前後反差蓄力",
        "極緩推近突顯表面粗糙層次，預告下一秒的劇烈變化",
        "前後反差開場",
        "Opening before-state close-up of {s} setting up a clear visual baseline",
        "Controlled push-in highlights untouched surface texture before activation",
        "Before State",
    ),
    "micro_trigger": (
        "關鍵觸發因子接觸{s}的極近距特寫，微觀邊界開始起反應",
        "滴落與接觸瞬間引發局部擴散，光影紋理隨之重組",
        "微觀觸發細節",
        "Macro detail capturing the active trigger contacting {s} at the boundary",
        "Initial contact sparks localized physical dispersion across the surface",
        "Micro Trigger",
    ),
    "reaction_3d": (
        "{s}立體結構轉化中景，清楚呈現由內而外的狀態重塑",
        "環繞鏡頭沿反應界面推進，紋理與光澤同步演化",
        "關鍵轉折：結構轉化",
        "Three-dimensional structural view tracing {s} through its core transformation",
        "Orbital camera arc follows evolving geometry and light reflection in motion",
        "Turn: Core Reaction",
    ),
    "sensory_craft": (
        "工藝細節近景掃描，呈現{s}成形後的細膩邊緣與質地",
        "斜射柔光沿輪廓游移，突顯細緻手感與物理密度",
        "工藝質感特寫",
        "Sensory craft close-up highlighting refined edges and finish on {s}",
        "Soft directional light sweeps over the form to accent material density",
        "Craft Finish",
    ),
    "after_payoff": (
        "{s}完整蛻變後主視覺定格，前後差異於明亮光影中徹底展開",
        "穩健拉遠展現全景成果，收束清晰對比張力",
        "最終成果定格",
        "Bright after-state showcase presenting the transformed result of {s}",
        "Measured dolly-out reveals the full contrast against the opening baseline",
        "After Payoff",
    ),
    "asmr_hook": (
        "{s}原生地景寬景開場，晨霧與自然光建立沉浸感官場域",
        "緩慢水平滑軌帶入微風搖曳，開啟細膩聲音與畫面節奏",
        "沉浸環境開場",
        "Atmospheric wide establishing shot situating {s} in natural morning light",
        "Slow horizontal glide follows gentle ambient drift and crisp rim shadows",
        "Sensory Open",
    ),
    "texture_macro": (
        "{s}天然原料極近距特寫，纖維與露珠紋理纖毫畢現",
        "微距鏡頭貼近表面滑行，光線穿透邊緣帶出自然層次",
        "原料質感微距",
        "Extreme macro frame of raw botanical textures tied to {s}",
        "Low grazing light moves across fibers as subtle organic vibration breathes",
        "Raw Texture",
    ),
    "kinetic_pour": (
        "{s}流體傾注中近景，清透液面與折射波紋瞬間點燃動感",
        "重力牽引液柱落入器皿，漣漪與氣泡隨節拍向外擴散",
        "關鍵轉折：流體動感",
        "Kinetic pour frame of {s} catching sharp liquid caustics in mid-motion",
        "Gravity pulls a clean arc into the vessel, sending luminous ripples outward",
        "Turn: Kinetic Pour",
    ),
    "precision_science": (
        "{s}結晶與微觀幾何精準構圖，冷暖對比光凸顯純粹結構",
        "焦點逐層穿透透明介質，折射光斑隨角度微調",
        "精準結構呈現",
        "Precision geometric view of {s} under controlled studio key lighting",
        "Shallow focal sweep travels through translucent planes and crisp facets",
        "Precision Structure",
    ),
    "ritual_serve": (
        "日常手感取用{s}的溫暖中景，自然窗光映照從容節奏",
        "雙手平穩端舉並輕放桌面，水霧與光斑緩慢流動",
        "日常使用時刻",
        "Warm everyday ritual frame showing hands serving {s} beside window light",
        "Unhurried hand motion places the vessel down as soft light settles",
        "Daily Ritual",
    ),
    "pack_hero": (
        "{s}主體視覺居中收尾，乾淨留白與溫潤邊光定格質感印象",
        "鏡頭輕緩推停於黃金比例，平穩收斂整段感官弧線",
        "主體視覺收尾",
        "Composed hero packshot framing {s} with clean balance and warm edge light",
        "Gentle final push-in settles cleanly on the signature silhouette",
        "Signature Close",
    ),
}


def _build_viral_hooks(topic: str, *, taste: TasteProfile | None = None) -> dict[HookArchetype, tuple[str, str]]:
    return build_viral_hooks(topic, taste=taste, zh_tie_prefix="再看一次")


def build_viral_blueprint(
    topic: str,
    *,
    archetype: Archetype = "problem_twist_proof",
    seconds: float = 24.0,
    fps: int = 24,
    width: int | None = None,
    height: int | None = None,
    lut: str = "cool_tech",
    hook_a_card: str = "",
    hook_b_card: str = "",
    style: str = "",
    aspect: AspectName = "9:16",
    hook_archetype: HookArchetype | None = None,
    voice_provider: str = "",
    taste: TasteProfile | None = None,
    split_source: Path | str | None = None,
    brand_text: str = "",
    enable_speed_ramp: bool = False,
    behind_subject: bool = False,
    max_words_per_cue: int | None = None,
) -> dict[str, Any]:
    """Create a complete validated Brief + A/B hook axes + material-capped Foley cue sheet."""
    if not topic.strip():
        raise ValueError("topic cannot be empty")
    if not (10.0 <= seconds <= 60.0):
        raise ValueError("seconds must be between 10 and 60")
    if archetype not in ARCHETYPES:
        raise ValueError(f"unknown archetype {archetype!r}; choose {', '.join(ARCHETYPES)}")

    eff_aspect: AspectName = aspect
    if eff_aspect == "9:16" and taste is not None and taste.default_aspect != "9:16":
        eff_aspect = taste.default_aspect
    if eff_aspect not in _ASPECT_PLATFORMS:
        raise ValueError(f"unknown aspect {eff_aspect!r}; choose {', '.join(_ASPECT_PLATFORMS)}")

    eff_style = style.strip() or (taste.default_style if (taste and taste.default_style) else "")
    style_pack = get_style(eff_style) if eff_style else None
    default_sizes: dict[AspectName, tuple[int, int]] = {"9:16": (720, 1280), "16:9": (1920, 1080), "1:1": (1080, 1080)}
    w = width if width is not None else default_sizes[eff_aspect][0]
    h = height if height is not None else default_sizes[eff_aspect][1]

    beats = ARCHETYPES[archetype]
    total_frames = round(seconds * fps)
    raw_frames = [max(fps, round(b["weight"] * total_frames)) for b in beats]
    diff = total_frames - sum(raw_frames)
    raw_frames[-1] = max(fps, raw_frames[-1] + diff)
    durs = [round(f / fps, 4) for f in raw_frames]

    cjk = _is_cjk(topic)
    short_topic = topic.strip()[:16] if cjk else " ".join(topic.strip().split()[:6])
    chosen_hook: HookArchetype = hook_archetype or _ARCHETYPE_DEFAULT_HOOK[archetype]
    if chosen_hook not in HOOK_ARCHETYPES:
        raise ValueError(f"unknown hook_archetype {chosen_hook!r}; choose {', '.join(HOOK_ARCHETYPES)}")
    hooks_by_arch = _build_viral_hooks(topic, taste=taste)
    def_a, def_b = hooks_by_arch[chosen_hook]

    card_a = strip_banned_phrases(hook_a_card.strip(), taste) if hook_a_card.strip() else def_a
    card_b = strip_banned_phrases(hook_b_card.strip(), taste) if hook_b_card.strip() else def_b
    card_a = card_a or def_a
    card_b = card_b or def_b
    if card_a == card_b:
        card_b = f"再看一次：{short_topic}" if cjk else f"Look closer: {short_topic}"

    from reelforge.pipeline.autopilot import Brief, BriefShot
    has_camera_field = "camera_spec" in BriefShot.model_fields
    eff_voice = _resolve_voice_provider(voice_provider)

    # Precompute voiceover texts and ensure durations accommodate spoken timing when voice_provider is active
    beat_cards: list[str] = []
    beat_vos: list[str] = []
    for idx, b in enumerate(beats):
        tpl = _ROLE_COPY.get(b["role"])
        is_rehook = seconds >= 12.0 and b["role"] in _REHOOK_ROLES
        if idx == 0:
            c_txt = card_a
        elif tpl is not None:
            c_txt = tpl[2] if cjk else tpl[5]
        else:
            c_txt = b["role"].replace("_", " ").title()
        if not is_rehook and c_txt.startswith("關鍵轉折："):
            c_txt = c_txt.removeprefix("關鍵轉折：")
        if taste is not None:
            c_txt = strip_banned_phrases(c_txt, taste) or c_txt
        beat_cards.append(c_txt)
        vo_txt = c_txt if idx == 0 else (
            f"{c_txt}，觀察{short_topic}的物理變化。" if cjk else f"{c_txt}: watch how {short_topic} responds."
        )
        if taste is not None:
            vo_txt = strip_banned_phrases(vo_txt, taste) or vo_txt
        beat_vos.append(vo_txt)
        if eff_voice:
            need_s = speech_seconds(vo_txt) + 0.70
            if durs[idx] < need_s:
                nf = max(fps, round(need_s * fps))
                raw_frames[idx] = nf
                durs[idx] = round(nf / fps, 4)

    if eff_voice:
        raw_frames = _ensure_rhythm_cv(raw_frames, fps)
        durs = [round(f / fps, 4) for f in raw_frames]

    def make_shot(idx: int, beat: dict[str, Any], dur: float, card_text: str) -> dict[str, Any]:
        is_rehook = seconds >= 12.0 and beat["role"] in _REHOOK_ROLES
        cam = _camera_for_beat(idx, is_rehook=is_rehook, taste=taste)
        tpl = _ROLE_COPY.get(beat["role"])
        if tpl is not None:
            pic = (tpl[0] if cjk else tpl[3]).format(s=short_topic)
            cause = (tpl[1] if cjk else tpl[4]).format(s=short_topic)
        else:
            role_txt = beat["role"].replace("_", " ")
            pic = (
                f"{short_topic}在{beat['subject']}的實景分鏡，聚焦物理結構細節"
                if cjk
                else f"{role_txt.title()} frame of {short_topic} ({beat['subject']})"
            )
            cause = (
                f"鏡頭依{beat['subject']}物理動線推進並呈現自然變化"
                if cjk
                else f"Physical motion driven by {role_txt} progression across {beat['subject']}"
            )
        if taste is not None:
            pic = strip_banned_phrases(pic, taste) or pic
            cause = strip_banned_phrases(cause, taste) or cause

        card_pos = "top" if eff_voice else beat["card_pos"]
        if style_pack is not None:
            tr_kind = style_pack.transitions[(idx - 1) % len(style_pack.transitions)] if (idx in (1, 2, 3) and style_pack.transitions) else None
            params = canvas2d_params_for_beat(style_pack, idx, card_text, cam, visual_text=pic)
            shot_engine = "canvas2d" if style_pack.ai_upgrade == "never" else "auto"
            shot: dict[str, Any] = {
                "picture": pic,
                "cause": cause,
                "seconds": dur,
                "engine": shot_engine,
                "camera": style_pack.camera,
                "cadence": style_pack.cadence,
                "card": card_text,
                "card_position": card_pos,
                "params": params,
                **({"transition": {"kind": tr_kind, "frames": 6}} if tr_kind else {}),
            }
        else:
            shot = {
                "picture": pic,
                "cause": cause,
                "seconds": dur,
                "engine": "procedural",
                "card": card_text,
                "card_position": card_pos,
                "params": {"effect": beat["effect"], "subject_tag": beat["subject"]},
                **({"transition": {"kind": "whip", "frames": 6}} if idx in (1, 3) else {}),
            }
        if has_camera_field:
            shot["camera_spec"] = cam.model_dump(mode="json")
        return apply_v6_shot_fx(
            shot, idx=idx, is_rehook=is_rehook, pack=style_pack,
            enable_speed_ramp=enable_speed_ramp, behind_subject=behind_subject, card_pos=card_pos,
        )

    hook_beat = beats[0]
    hooks = [
        make_shot(0, hook_beat, durs[0], card_a),
        make_shot(0, hook_beat, durs[0], card_b),
    ]
    body_shots = [
        make_shot(i, b, d, beat_cards[i])
        for i, (b, d) in enumerate(zip(beats[1:], durs[1:]), 1)
    ]

    # Build physically realistic Foley cue sheet capped below material ceilings + ShotFoley list for Brief.foley
    # P0-D2 fix: EVERY cinematic_riser / riser_hit cue strictly uses align="end_at_cut"; opening gets hook_grab on plain & riser styles
    foley_cues = []
    brief_foley = []
    at_f = 0
    is_riser_style = style_pack is not None and style_pack.default_sfx in ("cinematic_riser", "riser_hit")
    for idx, (b, nf) in enumerate(zip(beats, raw_frames), 1):
        is_rehook_beat = idx >= 2 and b["role"] in _REHOOK_ROLES
        if style_pack is not None:
            if is_riser_style:
                sfx_kind = "hook_grab" if idx == 1 else style_pack.default_sfx
            else:
                sfx_kind = style_pack.default_sfx
            mat = KIND_MATERIAL.get(sfx_kind, resolve_material(b["material"]))
        else:
            if idx == 1:
                sfx_kind = "hook_grab"
                mat = KIND_MATERIAL["hook_grab"]
            elif is_rehook_beat:
                sfx_kind = "riser_hit"
                mat = KIND_MATERIAL["riser_hit"]
            else:
                mat = resolve_material(b["material"])
                sfx_kind = _MATERIAL_TO_SFX.get(mat, "air_swell")

        align = "end_at_cut" if sfx_kind in ("cinematic_riser", "riser_hit") else "start"
        cue_sec = 0.25 if sfx_kind == "hook_grab" else (0.55 if align == "end_at_cut" else 0.45)
        ceil = CEILINGS[mat]
        rec_db = round(ceil["max_rms_dbfs"] - 2.0, 1)
        shot_ids = ("hook-a", "hook-b") if idx == 1 else (f"shot-{idx:02d}",)
        foley_cues.append({
            "id": f"cue_{idx:02d}_{b['role']}",
            "start_frame": at_f,
            "end_frame": at_f + nf - 1,
            "kind": sfx_kind,
            "material": mat,
            "align": align,
            "recommended_gain_dbfs": rec_db,
            "max_rms_dbfs": ceil["max_rms_dbfs"],
            "max_over_bgm_db": ceil["max_over_bgm_db"],
            "highpass_hz": 80 if mat != "impact" else 30,
        })
        for shot_id in shot_ids:
            brief_foley.append({
                "kind": sfx_kind,
                "material": mat,
                "at_s": 0.0,
                "seconds": cue_sec,
                "gain_dbfs": rec_db,
                "shot_id": shot_id,
                "align": align,
            })
        at_f += nf

    slug = slugify(topic, prefix="viral", max_len=24)
    brief_dict: dict[str, Any] = {
        "schema_version": 1,
        "id": slug,
        "width": w,
        "height": h,
        "fps": fps,
        "platforms": list(_ASPECT_PLATFORMS[eff_aspect]),
        "meta": {
            "title": topic.strip()[:90],
            "description": f"{topic.strip()} ({archetype} blueprint; metrics UNVERIFIED until live audience test).",
            "tags": [archetype.replace("_", ""), "shorts" if eff_aspect == "9:16" else eff_aspect.replace(":", "x")],
            "made_with_ai": True,
        },
        "hooks": hooks,
        "shots": body_shots,
        "foley": brief_foley,
        "assets": [],
    }
    apply_style_and_v6_brief(
        brief_dict, style_pack, width=w, height=h, default_lut=lut, aspect=eff_aspect,
        split_source=split_source, brand_text=brand_text,
    )

    if eff_voice:
        vo_segments: list[dict[str, Any]] = []
        voice_id = taste.voice_id if (taste and taste.voice_id and eff_voice != "prerecorded") else ""
        for idx, vo_txt in enumerate(beat_vos):
            is_rh = seconds >= 12.0 and beats[idx]["role"] in _REHOOK_ROLES
            instr = beat_voice_instruction(idx, len(beat_vos), is_rehook=is_rh, cjk=cjk)
            targets = (("hook-a", card_a), ("hook-b", card_b)) if idx == 0 else ((f"shot-{idx + 1:02d}", vo_txt),)
            for sid, txt in targets:
                seg_id = f"vo-{sid}" if idx == 0 else f"vo-{idx + 1:02d}"
                seg: dict[str, Any] = {"id": seg_id, "text": txt, "shot_id": sid, "provider": eff_voice, "voice_instruction": instr}
                if voice_id:
                    seg["voice"] = voice_id
                if idx >= 1:
                    seg["pre_lap_s"] = 0.2
                vo_segments.append(seg)
        brief_dict["voiceover"] = {
            "segments": vo_segments,
            "captions": build_captions_dict(style_pack, taste=taste, max_words_per_cue=max_words_per_cue),
        }

    Brief.model_validate(brief_dict)

    rhythm_check = analyze_sequence([b["subject"] for b in beats], durs, PRESETS["viral_short"])
    hook_axes = {"card": [card_a, card_b]}
    return {
        "archetype": archetype,
        "hook_archetype": chosen_hook,
        "hook_archetypes": {k: list(v) for k, v in hooks_by_arch.items()},
        "style": style_pack.id if style_pack else "",
        "aspect": eff_aspect,
        "brief": brief_dict,
        "hook_axes": hook_axes,
        "foley_cues": foley_cues,
        "rhythm_audit": rhythm_check,
        "loop_target": {"match_first_last_subject": True, "audio_crossfade_ms": 40},
        "forecast": FORECAST,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge viral-plan", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", required=True, help="video subject or product angle")
    ap.add_argument("--archetype", choices=tuple(ARCHETYPES), default="problem_twist_proof")
    ap.add_argument("--hook-archetype", choices=HOOK_ARCHETYPES, default=None, help="viral hook psychological archetype")
    ap.add_argument("--style", default="", help="optional StylePack id or alias")
    ap.add_argument("--aspect", choices=tuple(_ASPECT_PLATFORMS), default="9:16")
    ap.add_argument("--voice", dest="voice_provider", default="", help="optional voice provider (e.g. silent, breezyvoice)")
    ap.add_argument("--taste", type=Path, default=None, help="optional TasteProfile YAML/JSON path")
    ap.add_argument("--seconds", type=float, default=24.0)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--lut", default="cool_tech")
    ap.add_argument("--hook-a", default="", help="control opening card text")
    ap.add_argument("--hook-b", default="", help="variant opening card text (1-axis A/B change)")
    ap.add_argument("--out", type=Path, required=True, help="output folder for brief.json, hook_axes.json, foley_cues.json")
    a = ap.parse_args(argv)
    try:
        taste_obj = load_taste(a.taste) if a.taste else None
        plan = build_viral_blueprint(
            a.topic,
            archetype=a.archetype,
            seconds=a.seconds,
            fps=a.fps,
            lut=a.lut,
            hook_a_card=a.hook_a,
            hook_b_card=a.hook_b,
            style=a.style,
            aspect=a.aspect,
            hook_archetype=a.hook_archetype,
            voice_provider=a.voice_provider,
            taste=taste_obj,
        )
        a.out.mkdir(parents=True, exist_ok=True)
        atomic_write_json(a.out / "brief.json", plan["brief"])
        atomic_write_json(a.out / "hook_axes.json", plan["hook_axes"])
        atomic_write_json(a.out / "foley_cues.json", plan["foley_cues"])
        atomic_write_json(a.out / "blueprint_report.json", {k: v for k, v in plan.items() if k != "brief"})
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({
        "out": str(a.out),
        "archetype": plan["archetype"],
        "style": plan["style"],
        "aspect": plan["aspect"],
        "shots": len(plan["brief"]["shots"]) + 1,
        "rhythm_verdict": plan["rhythm_audit"]["verdict"],
        "rhythm_cv": plan["rhythm_audit"]["rhythm_cv"],
        "dominant_share": plan["rhythm_audit"]["dominant_share"],
        "forecast": FORECAST,
    }, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
