"""Four-role multi-agent creative ideation pipeline (Director, Hook Strategist, Screenwriter, Shot Producer).

  reelforge ideate --topic "How Optical Fibers Trap Light" --track explainer_edu --format short --out DIR
  reelforge ideate --topic "How Bridges Survive Wind" --track long_doc --format long --seconds 120 --out DIR
  reelforge ideate --topic "Minimalist Desk Setup" --style stick_whiteboard --aspect 16:9 --out DIR

Runs offline via deterministic track templates and optionally enhances dialogue/visual beats via LocalLLMRouter
when `--use-llm` is passed. Outputs a validated `brief.json` (strictly 2 A/B hooks), a 3+ axis `hook_axes.json`
compatible with `structure_gate.hook_matrix()`, and a shot-by-shot multi-engine prompt pack (`storyboard_pack.json`).
All performance projections stay strictly `UNVERIFIED`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal

from reelforge.audio.sfx_synth import KIND_MATERIAL
from reelforge.audio.words import speech_seconds
from reelforge.media import atomic_write_json
from reelforge.pipeline.autopilot import Brief, BriefShot
from reelforge.planner._common import (
    ASPECT_PLATFORMS,
    ASPECT_SIZES,
    HOOK_ARCHETYPES,
    AspectName,
    HookArchetype,
    apply_style_and_v6_brief,
    apply_v6_shot_fx,
    beat_voice_instruction,
    build_captions_dict,
    build_hook_foley_base,
    build_viral_hooks,
    slugify,
)
from reelforge.planner._common import (
    camera_for_beat as _camera_for_beat,
)
from reelforge.planner._common import (
    canvas2d_params_for_beat as _canvas2d_params_for_beat,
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
from reelforge.qa.declarative_eval import load_suite
from reelforge.qa.enforced_rules import lint_brief, lint_prompt
from reelforge.qa.structure_gate import FORECAST, hook_matrix
from reelforge.qa.visual_rhythm_gate import PRESETS, check_brief
from reelforge.styles import StylePack, get_style

FormatName = Literal["short", "long"]
TrackName = Literal[
    "short_drama",
    "product_craft",
    "model_lifestyle",
    "explainer_edu",
    "unboxing_review",
    "long_doc",
]

_TRACK_DEFAULT_HOOK: dict[TrackName, HookArchetype] = {
    "short_drama": "open_loop",
    "product_craft": "result_first",
    "model_lifestyle": "result_first",
    "explainer_edu": "contrarian",
    "unboxing_review": "loss_aversion",
    "long_doc": "data_shock",
}

# Differentiated beat copy templates: (zh_pic, zh_cause, zh_card, en_pic, en_cause, en_card)
_BEAT_COPY: dict[str, tuple[str, str, str, str, str, str]] = {
    "cold_open_conflict": (
        "{s}開場近景特寫，人物眼神與光影邊緣形成緊繃對峙",
        "鏡頭快速前推壓縮景深，門縫反光隨呼吸微幅晃動",
        "衝突瞬間切入",
        "Tight close-up framing the opening confrontation around {s} under rim light",
        "Fast push-in narrows depth of field as practical doorway light shifts across faces",
        "First Friction",
    ),
    "inciting_reveal": (
        "桌面證物微距俯拍，{s}的關鍵細節在冷色窗光下浮現",
        "手指翻開物件邊角，陰影橫掃畫面揭露隱藏痕跡",
        "證物線索曝光",
        "Macro prop reveal of {s} resting on a dark table under cool window backlight",
        "A hand turns the object edge, sweeping shadows to expose the crucial clue",
        "The Evidence",
    ),
    "confrontation_shift": (
        "過肩中景切換視角，兩人在{s}爭議現場短兵相接",
        "焦點由前景肩線迅速拉至對手神情，光影重心翻轉",
        "局面瞬間反轉",
        "Over-the-shoulder two-shot framing the power shift around {s}",
        "Rack focus snaps from foreground shoulder to rival reaction as posture tightens",
        "Power Shift",
    ),
    "turning_point": (
        "手部動作極近景特寫，決定{s}走向的關鍵操作正在發生",
        "物件卡榫落位伴隨手持微震，焦點緊鎖動態接觸面",
        "關鍵決斷落地",
        "Extreme close-up on hands executing the decisive move behind {s}",
        "Mechanical latch clicks home with subtle handheld recoil along the contact point",
        "Point of No Return",
    ),
    "cliffhanger_beat": (
        "寬景回拉定格空間全貌，{s}留下一道尚未解開的懸念",
        "攝影機緩慢後退拉開距離，遠景背光輪廓逐漸收束",
        "結局懸念留白",
        "Wide pullback revealing the aftermath of {s} in cool architectural framing",
        "Slow dolly-out widens the room while backlit silhouettes hold the final tension",
        "Unfinished Thread",
    ),
    "tactile_hook": (
        "{s}原始材質極近距微距，紋理顆粒在側逆光下清晰浮凸",
        "斜射光斑沿表面緩慢掃過，顯露細微凹凸與觸感層次",
        "材質原貌直擊",
        "Macro texture frame of raw {s} surfaces sculpted by crisp raking sidelight",
        "Directional light sweeps across grain and micro-bevels to expose tactile finish",
        "Raw Surface",
    ),
    "tool_contact": (
        "工坊雙手中景側拍，精密工具正切入{s}結構邊緣",
        "刀鋒與手腕穩定推進，帶出均勻碎屑與連續切削軌跡",
        "手作接觸瞬間",
        "Workshop side-angle view of steady hands guiding precision tools across {s}",
        "Tool edge advances smoothly, lifting fine shavings along a clean physical path",
        "Tool Meets Form",
    ),
    "structural_detail": (
        "{s}內部機械構造剖面特寫，齒合與支撐幾何一目了然",
        "微距鏡頭沿軸線平推，部件依物理力學精準咬合位移",
        "結構核心揭密",
        "Close structural cutaway of {s} showing interlocking joints and tolerances",
        "Tracking lens glides along the axis as components engage under calibrated force",
        "Inside the Joint",
    ),
    "surface_finish": (
        "{s}拋光收邊近景，柔和柔光箱反光帶劃過曲面弧度",
        "緩慢環繞運鏡帶動高光折射，呈現乾淨均勻的成品質感",
        "表面精修光澤",
        "Polished curvature of {s} catching a controlled softbox specular ribbon",
        "Gentle orbital arc moves specular reflection evenly across the finished bevel",
        "Surface Polish",
    ),
    "hero_showcase": (
        "{s}成品主視覺全貌，乾淨台座與自然邊緣輪廓光收束畫面",
        "低角度緩慢推近並收斂景深，突出完整比例與工藝重心",
        "成品完整定格",
        "Hero table-top showcase of finished {s} with clean rim separation and poise",
        "Low-angle slow dolly settles into balanced proportions and crisp edge light",
        "Finished Craft",
    ),
    "motion_entrance": (
        "自然晨光街道中景，主體伴隨{s}跨步進入畫面動線",
        "跟拍鏡頭與步伐同步滑行，衣料擺動帶出真實生活節奏",
        "動感日常切入",
        "Daylight street medium shot as the host strides into frame with {s}",
        "Tracking camera glides in step while natural breeze lifts fabric edges",
        "In Motion",
    ),
    "detail_glance": (
        "{s}近距離質感特寫，布料織紋與柔和陰影在日光下交錯",
        "手指輕拂邊緣帶起微小形變，焦點沿紋理自然游移",
        "近距細節捕捉",
        "Close tactile glance at {s} catching warm morning window texture",
        "Fingertips brush the contour as focus shifts gently across woven detail",
        "Tactile Glance",
    ),
    "environment_shift": (
        "窗邊場景中景轉場，{s}與室外自然光影融合出空間層次",
        "橫移鏡頭掠過玻璃折射，前景綠植緩慢移出畫框",
        "空間光影轉換",
        "Sunlit window scene placing {s} inside an airy everyday environment",
        "Lateral truck glides past soft glass reflections and foreground foliage",
        "Light Shift",
    ),
    "routine_action": (
        "手部實際使用{s}的連貫近景，動作俐落且符合日常習慣",
        "自然重力與手腕翻轉帶出流暢使用流程，無多餘擺拍",
        "真實使用節奏",
        "Hands-on daily routine frame demonstrating {s} in unhurried real use",
        "Natural wrist turn and gravity guide the object cleanly through its motion",
        "Daily Rhythm",
    ),
    "golden_outro": (
        "逆光全景剪影收尾，{s}融入暖色黃昏氛圍與開闊地平線",
        "鏡頭緩慢上揚拉遠，光暈沿輪廓柔和擴散收束全片",
        "暖光氛圍收束",
        "Wide golden-hour silhouette framing {s} against an open warm horizon",
        "Gentle crane pullback widens the scene as warm rim light lingers",
        "Golden Close",
    ),
    "paradox_hook": (
        "{s}反直覺物理現象實景特寫，畫面首幀即呈現關鍵落差",
        "高速動態推進迫近現象核心，能量與軌跡立刻打破預期",
        "反直覺現象直擊",
        "Immediate demonstration frame of {s} exposing a counterintuitive physical effect",
        "Tight opening dolly locks onto the live phenomenon as motion defies intuition",
        "The Paradox",
    ),
    "intuition_gap": (
        "常見誤解與真實狀況對照畫面，拆解人們看錯{s}的盲點",
        "雙區橫移拉開對照標尺，錯誤路徑與真實路徑清晰分岔",
        "常見直覺盲點",
        "Side-by-side comparison exposing why standard intuition misreads {s}",
        "Lateral camera sweep separates the flawed assumption from the real trajectory",
        "The Blind Spot",
    ),
    "core_mechanism": (
        "{s}核心機制動態剖面圖解，逐層標示受力與傳導方向",
        "景深聚焦關鍵節點，流線與結構箭頭依物理因果連動",
        "底層機制拆解",
        "Cross-section mechanism diagram breaking down how {s} actually transfers energy",
        "Focused push-in traces directional flow lines moving through each structural stage",
        "Core Mechanism",
    ),
    "real_world_case": (
        "{s}真實場域應用實拍，將抽象原理放回日常環境驗證",
        "穩定跟拍實景裝置運作，環境光影同步映照實測效果",
        "真實場景驗證",
        "Field-environment view showing {s} operating under real physical load",
        "Steady tracking shot follows real-world movement reacting to the environment",
        "Field Proof",
    ),
    "mental_model_recap": (
        "{s}全景總結模型定格，三項核心變數一次收攏成清晰架構",
        "鏡頭緩慢拉遠回扣首幀構圖，讓觀眾帶走可複用的判斷框架",
        "模型回扣收束",
        "Clean summary frame tying {s} back to the opening visual cue",
        "Measured dolly-out reconnects the full mental model into one memorable loop",
        "Mental Model",
    ),
    "seal_break_hook": (
        "{s}外盒封條極近距特寫，開箱第一刀的銳利張力充滿畫面",
        "刀尖劃開封膜瞬間釋放張力，盒蓋在重力下微幅滑落",
        "破封首幀直擊",
        "Macro close-up on the factory seal of {s} breaking open on frame one",
        "Clean blade slice releases tension as the lid glides downward under gravity",
        "Break the Seal",
    ),
    "contents_spread": (
        "桌面俯拍全景展示{s}完整配件陣列，細節排列井然有序",
        "垂直俯角緩慢平移掃過主機、線材與關鍵附件",
        "完整配置一覽",
        "Crisp overhead layflat displaying {s} and every included accessory in order",
        "Top-down lateral glide scans cleanly across hardware, cables, and build parts",
        "Inside the Box",
    ),
    "hands_on_test": (
        "實際上手操作{s}近景測試，鍵程、阻尼與真實反應全紀錄",
        "連續按壓與轉動觸發即時物理回饋，畫面鎖定真實手感",
        "實測負荷考驗",
        "Hands-on stress test pushing {s} through real tactile movement and load",
        "Direct finger pressure and rapid articulation reveal authentic mechanical response",
        "Real Stress Test",
    ),
    "tradeoff_closeup": (
        "冷靜近景檢視{s}接縫與取捨細節，不迴避真實使用限制",
        "微距斜角光打亮邊角公差與散熱位置，誠實呈現優缺點",
        "關鍵取捨檢驗",
        "Honest close inspection of {s} seams, clearances, and practical tradeoffs",
        "Angled key light highlights edge tolerances and thermal layout without glossing over",
        "Real Tradeoffs",
    ),
    "verdict_frame": (
        "{s}融入實際工作桌面的中景全貌，定位與適用族群一目了然",
        "緩慢後拉展現日常配置比例，定格清晰選購結論",
        "實測定位總結",
        "Wide desk-setup frame placing {s} in its actual everyday role",
        "Calm dolly-out frames the complete workspace for a grounded final verdict",
        "Final Verdict",
    ),
    "prologue_question": (
        "{s}開闊建立全景，宏觀尺度與環境線索立刻拋出核心疑問",
        "緩慢高角推進越過地景層次，引導視線直指調查主體",
        "開篇核心疑問",
        "Establishing wide frame introducing the scale and central question of {s}",
        "Slow elevated push glides across environmental cues toward the core subject",
        "Opening Question",
    ),
    "historical_context": (
        "{s}檔案底稿與時間軸拼貼中景，還原關鍵轉折的歷史起點",
        "平行移動掃過年代標記與舊圖紙邊緣，脈絡逐段展開",
        "歷史脈絡溯源",
        "Archival plate and timeline layout tracing the historical roots of {s}",
        "Measured lateral pan moves across dated blueprints and documented milestones",
        "Historical Roots",
    ),
    "field_investigation": (
        "實地現勘跟拍中景，近距離觀察{s}在真實環境中的運作條件",
        "穩健手持推進穿越現場結構，自然風光與材質變化同步入鏡",
        "現場實證調查",
        "On-location tracking frame inspecting {s} under authentic field conditions",
        "Grounded camera movement follows physical site structures and ambient motion",
        "Field Evidence",
    ),
    "technical_breakdown": (
        "{s}工程剖面與數據結構特寫，把複雜系統拆解為可視零件",
        "鏡頭由外層拉近至核心截面，力線與流向清楚標示因果",
        "技術結構剖析",
        "Technical cross-section view breaking {s} into clear physical subsystems",
        "Precision zoom moves from outer shell into inner load paths and mechanics",
        "Technical Core",
    ),
    "human_impact": (
        "環境與人物尺度中景，呈現{s}對日常現場帶來的真實改變",
        "自然光影在主體與空間之間流動，放慢節奏凸顯現實重量",
        "現實影響尺標",
        "Human-scale environmental detail illustrating the real-world footprint of {s}",
        "Unrushed lateral drift links everyday human activity directly to the structure",
        "Human Scale",
    ),
    "epilogue_reflection": (
        "地平線回拉遠景定格，將{s}放回更長遠的時間與空間脈絡",
        "緩慢拉遠並微幅上揚，以沉穩視覺節奏為全片留下餘韻",
        "遠景餘韻收束",
        "Horizon pullback frame situating {s} inside a broader long-term perspective",
        "Steady rising crane pullback closes the documentary arc with visual calm",
        "Long Horizon",
    ),
}

TRACK_SPECS: dict[TrackName, dict[str, Any]] = {
    "short_drama": {
        "lut": "warm_film",
        "suite": "short_drama",
        "characters": [
            {"id": "lead", "name": "Alex", "look": "charcoal wool coat, short dark hair, warm practical rim light"},
            {"id": "rival", "name": "Sam", "look": "olive utility jacket, silver watch, cool window backlight"},
        ],
        "beats": [
            ("cold_open_conflict", "close_reaction", 0.14, "caustics", "center", "cut", ("lead",)),
            ("inciting_reveal", "prop_evidence", 0.18, "ribbons", "top", "whip", ("lead", "rival")),
            ("confrontation_shift", "over_shoulder", 0.24, "network", "bottom", "dip_dark", ("rival",)),
            ("turning_point", "hands_action", 0.20, "nebula", "center", "glitch_cut", ("lead",)),
            ("cliffhanger_beat", "wide_resolution", 0.24, "caustics", "bottom", "zoom", ("lead", "rival")),
        ],
    },
    "product_craft": {
        "lut": "warm_film",
        "suite": "commercial_brand",
        "characters": [],
        "beats": [
            ("tactile_hook", "raw_material_macro", 0.13, "caustics", "center", "cut", ()),
            ("tool_contact", "workshop_hands", 0.17, "ribbons", "top", "whip", ()),
            ("structural_detail", "mechanism_close", 0.24, "network", "bottom", "match_zoom", ()),
            ("surface_finish", "light_sweep", 0.20, "nebula", "center", "luma_wipe", ()),
            ("hero_showcase", "finished_object", 0.26, "caustics", "bottom", "dip_dark", ()),
        ],
    },
    "model_lifestyle": {
        "lut": "warm_film",
        "suite": "general_creative",
        "characters": [
            {"id": "host", "name": "Maya", "look": "linen overshirt, natural daylight, relaxed posture"},
        ],
        "beats": [
            ("motion_entrance", "street_stride", 0.14, "ribbons", "top", "cut", ("host",)),
            ("detail_glance", "fabric_texture", 0.18, "caustics", "bottom", "slide_cover", ("host",)),
            ("environment_shift", "cafe_window", 0.23, "nebula", "center", "luma_wipe", ("host",)),
            ("routine_action", "hands_prop", 0.21, "network", "bottom", "whip", ("host",)),
            ("golden_outro", "wide_silhouette", 0.24, "ribbons", "top", "dip_dark", ("host",)),
        ],
    },
    "explainer_edu": {
        "lut": "cool_tech",
        "suite": "tech_explainer",
        "characters": [],
        "beats": [
            ("paradox_hook", "phenomenon_demo", 0.13, "network", "center", "cut", ()),
            ("intuition_gap", "common_model", 0.18, "ribbons", "top", "whip", ()),
            ("core_mechanism", "diagram_flow", 0.25, "caustics", "center", "match_zoom", ()),
            ("real_world_case", "field_example", 0.20, "nebula", "bottom", "slide_cover", ()),
            ("mental_model_recap", "summary_loop", 0.24, "network", "center", "zoom", ()),
        ],
    },
    "unboxing_review": {
        "lut": "cool_tech",
        "suite": "general_creative",
        "characters": [],
        "beats": [
            ("seal_break_hook", "package_closeup", 0.13, "caustics", "top", "cut", ()),
            ("contents_spread", "overhead_layflat", 0.19, "ribbons", "bottom", "slide_cover", ()),
            ("hands_on_test", "stress_action", 0.25, "network", "center", "whip", ()),
            ("tradeoff_closeup", "flaw_inspection", 0.19, "nebula", "top", "glitch_cut", ()),
            ("verdict_frame", "desk_setup", 0.24, "caustics", "bottom", "dip_dark", ()),
        ],
    },
    "long_doc": {
        "lut": "warm_film",
        "suite": "documentary",
        "characters": [],
        "beats": [
            ("prologue_question", "establishing_wide", 0.12, "nebula", "top", "cut", ()),
            ("historical_context", "archival_plate", 0.18, "ribbons", "bottom", "dip_dark", ()),
            ("field_investigation", "site_tracking", 0.22, "caustics", "bottom", "luma_wipe", ()),
            ("technical_breakdown", "cross_section", 0.20, "network", "top", "match_zoom", ()),
            ("human_impact", "environment_detail", 0.15, "ribbons", "bottom", "slide_cover", ()),
            ("epilogue_reflection", "horizon_pullback", 0.13, "nebula", "center", "dip_dark", ()),
        ],
    },
}


def _director_plan(
    topic: str,
    track: TrackName,
    fmt: FormatName,
    seconds: float,
    fps: int,
    *,
    style_pack: StylePack | None = None,
    aspect: AspectName | None = None,
) -> dict[str, Any]:
    spec = TRACK_SPECS[track]
    resolved_aspect: AspectName = aspect if aspect is not None else ("16:9" if fmt == "long" else "9:16")
    width, height = ASPECT_SIZES[resolved_aspect]
    if style_pack is not None or aspect is not None:
        platforms = ASPECT_PLATFORMS[resolved_aspect]
    else:
        platforms = ("youtube_longform",) if fmt == "long" else ("all",)
    beats = spec["beats"]
    total_frames = max(len(beats) * fps, round(seconds * fps))
    expanded: list[dict[str, Any]] = []
    for role, subj, weight, effect, pos, trans, chars in beats:
        target_s = max(1.5, seconds * weight)
        parts = max(1, int((target_s + 44.9) // 45.0))
        for p in range(parts):
            tag = subj if parts == 1 else f"{subj}_p{p + 1}"
            expanded.append({
                "role": role if parts == 1 else f"{role}_{p + 1}",
                "base_role": role,
                "subject": tag,
                "seconds": round(target_s / parts, 3),
                "effect": effect,
                "card_position": pos,
                "transition": trans if p == 0 else "dip_dark",
                "characters": chars,
                "chapter_title": role.replace("_", " ").title() if p == 0 else "",
            })
    frames = [max(fps, round(b["seconds"] * fps)) for b in expanded]
    diff = total_frames - sum(frames)
    if frames[-1] + diff >= fps and (frames[-1] + diff) / fps <= 58.0:
        frames[-1] += diff
    for b, nf in zip(expanded, frames):
        b["seconds"] = round(nf / fps, 4)
        b["frames"] = nf
    total_s = sum(b["seconds"] for b in expanded)
    rehook_idx = (len(expanded) // 2) if (total_s >= 12.0 and len(expanded) >= 3) else None
    chapters = []
    if fmt == "long":
        cur_s = 0.0
        for b in expanded:
            if b["chapter_title"]:
                chapters.append({"title": b["chapter_title"], "start_s": round(cur_s, 3)})
            cur_s += b["seconds"]
    return {
        "role": "Director",
        "topic": topic.strip(),
        "track": track,
        "format": fmt,
        "aspect": resolved_aspect,
        "width": width,
        "height": height,
        "fps": fps,
        "total_seconds": round(total_s, 4),
        "rehook_index": rehook_idx,
        "lut": style_pack.lut if style_pack is not None else spec["lut"],
        "suite": style_pack.suite if style_pack is not None else spec["suite"],
        "platforms": platforms,
        "characters": spec["characters"],
        "beats": expanded,
        "chapters": chapters,
    }


def _hook_strategist(
    topic: str,
    track: TrackName,
    suite_name: str,
    *,
    hook_archetype: HookArchetype | None = None,
    taste: TasteProfile | None = None,
) -> dict[str, Any]:
    cjk = _is_cjk(topic)
    short = topic.strip()[:16] if cjk else " ".join(topic.strip().split()[:6])
    chosen: HookArchetype = hook_archetype or _TRACK_DEFAULT_HOOK.get(track, "contrarian")
    if chosen not in HOOK_ARCHETYPES:
        raise ValueError(f"unknown hook_archetype {chosen!r}; choose {', '.join(HOOK_ARCHETYPES)}")
    by_arch = build_viral_hooks(topic, taste=taste)
    ab_a, ab_b = by_arch[chosen]
    alt_arch = HOOK_ARCHETYPES[(HOOK_ARCHETYPES.index(chosen) + 1) % len(HOOK_ARCHETYPES)]
    third_hook = by_arch[alt_arch][0]

    if cjk:
        axes = {
            "opening_text": [ab_a, ab_b, third_hook],
            "visual_angle": [
                f"{short}微距結構特寫",
                f"{short}剖面動態視角",
            ],
            "motion_trigger": [
                "首幀即刻推進物理動態",
                "焦點快速切換前景材質紋理",
            ],
        }
    else:
        axes = {
            "opening_text": [ab_a, ab_b, third_hook],
            "visual_angle": [
                f"Macro detail of {short}",
                f"Side cross-section of {short}",
            ],
            "motion_trigger": [
                "Immediate directional motion on frame 1",
                "Rapid focal pull across foreground texture",
            ],
        }
    matrix = hook_matrix(axes, load_suite(suite_name))
    return {
        "role": "Hook Strategist",
        "archetype": chosen,
        "archetypes": {k: list(v) for k, v in by_arch.items()},
        "axes": axes,
        "matrix_count": len(matrix),
        "matrix_preview": matrix[:4],
        "ab_cards": (ab_a, ab_b),
    }


def _screenwriter(
    topic: str,
    director: dict[str, Any],
    hooks: dict[str, Any],
    *,
    use_llm: bool = False,
    taste: TasteProfile | None = None,
) -> dict[str, Any]:
    cjk = _is_cjk(topic)
    short = topic.strip()[:16] if cjk else " ".join(topic.strip().split()[:6])
    suite = load_suite(director["suite"])
    rehook_idx = director.get("rehook_index")
    llm_route = ""
    drafted_beats: list[tuple[str, str]] | None = None
    if use_llm:
        try:
            from reelforge.backends.local_llm_router import LocalLLMRouter
            shots, llm_route = LocalLLMRouter().draft_shots(
                f"Track: {director['track']}. Topic: {short}. Concrete physical visuals and motion causes only.",
                len(director["beats"]),
            )
            drafted_beats = [(s.picture, s.cause) for s in shots]
        except Exception:
            drafted_beats = None

    lines = []
    for idx, b in enumerate(director["beats"]):
        base_role = b.get("base_role", b["role"])
        tpl = _BEAT_COPY.get(base_role)
        is_rehook = rehook_idx is not None and idx == rehook_idx
        if drafted_beats and idx < len(drafted_beats):
            pic, cause = drafted_beats[idx]
            card = hooks["ab_cards"][0] if idx == 0 else (tpl[2] if (tpl and cjk) else (tpl[5] if tpl else b["role"].replace("_", " ").title()))
        elif tpl is not None:
            if cjk:
                pic = tpl[0].format(s=short)
                cause = tpl[1].format(s=short)
                card = hooks["ab_cards"][0] if idx == 0 else tpl[2]
            else:
                pic = tpl[3].format(s=short)
                cause = tpl[4].format(s=short)
                card = hooks["ab_cards"][0] if idx == 0 else tpl[5]
        elif cjk:
            subj = b["subject"].replace("_", " ")
            pic = f"{short}在{subj}視角下的實景構圖，聚焦結構與光線變化"
            cause = f"鏡頭依{subj}動線推進，呈現連續物理受力與位移"
            card = hooks["ab_cards"][0] if idx == 0 else f"關鍵焦點：{short[:8]}"
        else:
            role_txt = b["role"].replace("_", " ")
            pic = f"{role_txt.title()} view of {short} highlighting {b['subject'].replace('_', ' ')}"
            cause = f"Steady camera drift and natural physical motion across {b['subject'].replace('_', ' ')}"
            card = hooks["ab_cards"][0] if idx == 0 else role_txt.title()

        if is_rehook:
            if cjk:
                card = f"關鍵轉折：{card}"[:28]
            else:
                card = f"Turn: {card}"[:42]

        if taste is not None:
            pic = strip_banned_phrases(pic, taste) or pic
            cause = strip_banned_phrases(cause, taste) or cause
            card = strip_banned_phrases(card, taste) or card

        if lint_prompt(pic, cause=cause)["fails"] or suite.errors(pic):
            subj = b["subject"].replace("_", " ")
            if cjk:
                pic = f"{short}於{subj}分鏡的清晰實景構圖，聚焦物理材質細節"
                cause = f"畫面沿{subj}呈現連續自然位移與光影變化"
            else:
                pic = f"Clean documentary frame of {short} focusing on {subj}"
                cause = f"Continuous physical movement across {subj}"

        vo = card if idx == 0 else (
            f"{card}，看清{short}的關鍵物理變化。" if cjk else f"{card}: observe how {short} shifts here."
        )
        if taste is not None:
            vo = strip_banned_phrases(vo, taste) or vo

        lines.append({
            "index": idx,
            "picture": pic,
            "cause": cause,
            "card": card,
            "voiceover": vo,
            "is_rehook": is_rehook,
        })
    return {"role": "Screenwriter", "llm_route": llm_route or "offline_rules", "lines": lines}


def _shot_producer(
    director: dict[str, Any],
    hooks: dict[str, Any],
    script: dict[str, Any],
    *,
    style_pack: StylePack | None = None,
    voice_provider: str = "",
    taste: TasteProfile | None = None,
    split_source: Path | str | None = None,
    brand_text: str = "",
    enable_speed_ramp: bool = False,
    behind_subject: bool = False,
    max_words_per_cue: int | None = None,
) -> dict[str, Any]:
    beats = director["beats"]
    lines = script["lines"]
    chars = director["characters"]
    rehook_idx = director.get("rehook_index")
    has_camera_field = "camera_spec" in BriefShot.model_fields
    eff_voice = _resolve_voice_provider(voice_provider)

    # Ensure shot durations can accommodate voiceover + J-Cut buffer cleanly and keep CV >= 0.18 when voice is enabled
    if eff_voice:
        for b, ln in zip(beats, lines):
            need_s = speech_seconds(ln["voiceover"]) + 0.70
            if b["seconds"] < need_s:
                nf = max(director["fps"], round(need_s * director["fps"]))
                b["frames"] = nf
                b["seconds"] = round(nf / director["fps"], 4)
        adj_frames = _ensure_rhythm_cv([b["frames"] for b in beats], director["fps"])
        for b, nf in zip(beats, adj_frames):
            b["frames"] = nf
            b["seconds"] = round(nf / director["fps"], 4)
        if director["chapters"]:
            cur_s = 0.0
            new_chapters = []
            for b in beats:
                if b["chapter_title"]:
                    new_chapters.append({"title": b["chapter_title"], "start_s": round(cur_s, 3)})
                cur_s += b["seconds"]
            director["chapters"] = new_chapters

    def make_brief_shot(idx: int, beat: dict[str, Any], line: dict[str, Any], card_text: str) -> dict[str, Any]:
        is_rehook = rehook_idx is not None and idx == rehook_idx
        cam = _camera_for_beat(idx, is_rehook=is_rehook, taste=taste)
        trans = style_pack.transitions[(idx - 1) % len(style_pack.transitions)] if (style_pack and idx > 0 and style_pack.transitions) else beat["transition"]
        use_trans = trans != "cut" and idx > 0
        card_pos = "top" if eff_voice else ("center" if is_rehook else beat["card_position"])
        if style_pack is not None:
            shot_engine = "canvas2d" if style_pack.ai_upgrade == "never" else "auto"
            shot: dict[str, Any] = {
                "picture": line["picture"],
                "cause": line["cause"],
                "seconds": beat["seconds"],
                "engine": shot_engine,
                "camera": style_pack.camera,
                "cadence": style_pack.cadence,
                "card": card_text,
                "card_position": card_pos,
                "params": _canvas2d_params_for_beat(style_pack, idx, card_text, cam, visual_text=line["picture"]),
            }
        else:
            shot = {
                "picture": line["picture"],
                "cause": line["cause"],
                "seconds": beat["seconds"],
                "engine": "procedural",
                "card": card_text,
                "card_position": card_pos,
                "params": {"effect": beat["effect"], "subject_tag": beat["subject"]},
            }
        if has_camera_field:
            shot["camera_spec"] = cam.model_dump(mode="json")
        if beat["characters"]:
            shot["characters"] = list(beat["characters"])
        if use_trans:
            shot["transition"] = {"kind": trans, "frames": min(6, max(2, beat["frames"] // 4))}
        return apply_v6_shot_fx(
            shot, idx=idx, is_rehook=is_rehook, pack=style_pack,
            enable_speed_ramp=enable_speed_ramp, behind_subject=behind_subject, card_pos=card_pos,
        )

    hook_a = make_brief_shot(0, beats[0], lines[0], hooks["ab_cards"][0])
    hook_b = make_brief_shot(0, beats[0], lines[0], hooks["ab_cards"][1])
    body = [make_brief_shot(i, b, ln, ln["card"]) for i, (b, ln) in enumerate(zip(beats[1:], lines[1:]), 1)]

    foley_list: list[dict[str, Any]] = build_hook_foley_base()
    if style_pack is not None:
        sfx_kind = style_pack.default_sfx
        is_riser_style = sfx_kind in ("cinematic_riser", "riser_hit")
        mat = KIND_MATERIAL.get(sfx_kind, "ambience")
        for idx in range(1, len(beats)):
            shot_id = f"shot-{idx + 1:02d}"
            is_rehook = rehook_idx is not None and idx == rehook_idx
            if is_riser_style:
                foley_list.append({
                    "kind": sfx_kind,
                    "material": mat,
                    "at_s": 0.0,
                    "seconds": 0.55,
                    "shot_id": shot_id,
                    "align": "end_at_cut",
                })
            elif is_rehook:
                foley_list.append({
                    "kind": "riser_hit",
                    "material": KIND_MATERIAL["riser_hit"],
                    "at_s": 0.0,
                    "seconds": 0.55,
                    "shot_id": shot_id,
                    "align": "end_at_cut",
                })
            else:
                foley_list.append({
                    "kind": sfx_kind,
                    "material": mat,
                    "at_s": 0.0,
                    "seconds": 0.45,
                    "shot_id": shot_id,
                    "align": "start",
                })
    else:
        cut_targets = {1}
        if rehook_idx is not None:
            cut_targets.add(rehook_idx)
        for idx in sorted(cut_targets):
            if 1 <= idx < len(beats):
                foley_list.append({
                    "kind": "riser_hit",
                    "material": KIND_MATERIAL["riser_hit"],
                    "at_s": 0.0,
                    "seconds": 0.55,
                    "shot_id": f"shot-{idx + 1:02d}",
                    "align": "end_at_cut",
                })

    slug = slugify(director["topic"], prefix="studio", max_len=24)
    seed_key = f"{director['topic']}:{director['track']}:{director['format']}:{style_pack.id if style_pack else ''}:{director['aspect']}"
    h8 = hashlib.sha256(seed_key.encode()).hexdigest()[:6]
    brief_dict: dict[str, Any] = {
        "schema_version": 1,
        "id": f"{slug}-{h8}",
        "width": director["width"],
        "height": director["height"],
        "fps": director["fps"],
        "suite": director["suite"],
        "platforms": list(director["platforms"]),
        "meta": {
            "title": director["topic"][:90],
            "description": f"{director['topic']} ({director['track']} {director['format']} plan; projections UNVERIFIED).",
            "tags": [director["track"].replace("_", ""), director["format"]],
            "made_with_ai": False,
        },
        "hooks": [hook_a, hook_b],
        "shots": body,
        "foley": foley_list,
        "assets": [],
    }
    apply_style_and_v6_brief(
        brief_dict, style_pack, width=director["width"], height=director["height"],
        default_lut=director["lut"], aspect=director["aspect"],
        split_source=split_source, brand_text=brand_text,
    )
    if chars:
        brief_dict["characters"] = chars
    if director["chapters"]:
        brief_dict["chapters"] = director["chapters"]

    if eff_voice:
        cjk_vo = _is_cjk(director["topic"])
        vo_segments: list[dict[str, Any]] = []
        voice_id = taste.voice_id if (taste and taste.voice_id and eff_voice != "prerecorded") else ""
        for idx, ln in enumerate(lines):
            instr = beat_voice_instruction(idx, len(lines), is_rehook=(rehook_idx == idx), cjk=cjk_vo)
            targets = (("hook-a", hooks["ab_cards"][0]), ("hook-b", hooks["ab_cards"][1])) if idx == 0 else ((f"shot-{idx + 1:02d}", ln["voiceover"]),)
            for sid, text in targets:
                seg_id = f"vo-{sid}" if idx == 0 else f"vo-{idx + 1:02d}"
                seg: dict[str, Any] = {"id": seg_id, "text": text, "shot_id": sid, "provider": eff_voice, "voice_instruction": instr}
                if voice_id:
                    seg["voice"] = voice_id
                if idx >= 1:
                    seg["pre_lap_s"] = 0.2
                vo_segments.append(seg)
        brief_dict["voiceover"] = {
            "segments": vo_segments,
            "captions": build_captions_dict(style_pack, taste=taste, max_words_per_cue=max_words_per_cue),
        }

    validated = Brief.model_validate(brief_dict)
    prefix = f"{style_pack.prompt_style_prefix}. " if style_pack else ""
    prompt_packs = []
    for idx, s in enumerate((validated.hooks[0], *validated.shots)):
        base = f"{prefix}{s.picture}. Motion: {s.cause}."
        subj_tag = beats[idx]["subject"] if idx < len(beats) else s.id
        prompt_packs.append({
            "shot_id": s.id,
            "seconds": s.seconds,
            "subject_tag": subj_tag,
            "engines": {
                "wan": f"{base} Consistent natural lighting, physically motivated movement.",
                "ltx": f"{base} Smooth continuous camera tracking, crisp motion.",
                "flux_keyframe": f"Opening still frame: {prefix}{s.picture}. Balanced composition, clear subject separation.",
                "procedural": s.params if s.engine == "procedural" else {"effect": beats[idx]["effect"] if idx < len(beats) else "nebula"},
                "canvas2d": s.params if s.engine == "canvas2d" else (style_pack.canvas2d_params if style_pack else {"mode": "flat_infographic"}),
                "threejs": {"scene_hint": subj_tag, "fps": validated.fps},
            },
        })
    return {"role": "Shot Producer", "brief": validated.model_dump(mode="json"), "prompt_packs": prompt_packs}


def ideate(
    topic: str,
    *,
    track: TrackName = "explainer_edu",
    fmt: FormatName = "short",
    seconds: float | None = None,
    fps: int = 24,
    use_llm: bool = False,
    style: str = "",
    aspect: AspectName | None = None,
    hook_archetype: HookArchetype | None = None,
    voice_provider: str = "",
    taste: TasteProfile | None = None,
    split_source: Path | str | None = None,
    brand_text: str = "",
    enable_speed_ramp: bool = False,
    behind_subject: bool = False,
    max_words_per_cue: int | None = None,
) -> dict[str, Any]:
    """Run the 4-role creative ideation pipeline and return brief, hook_axes, and storyboard_pack."""
    if not topic.strip():
        raise ValueError("topic cannot be empty")
    if track not in TRACK_SPECS:
        raise ValueError(f"unknown track {track!r}; choose {', '.join(TRACK_SPECS)}")
    if fmt not in ("short", "long"):
        raise ValueError("format must be 'short' or 'long'")
    eff_style = style.strip() or (taste.default_style if (taste and taste.default_style) else "")
    eff_aspect: AspectName | None = aspect
    if eff_aspect is None and taste is not None and taste.default_aspect != "9:16" and fmt == "short":
        eff_aspect = taste.default_aspect
    if eff_aspect is not None and eff_aspect not in ASPECT_SIZES:
        raise ValueError(f"unknown aspect {eff_aspect!r}; choose {', '.join(ASPECT_SIZES)}")
    style_pack = get_style(eff_style) if eff_style else None
    dur = seconds if seconds is not None else (120.0 if fmt == "long" else 24.0)
    if dur < 8.0 or dur > 3600.0:
        raise ValueError("seconds must be between 8 and 3600")

    director = _director_plan(topic, track, fmt, dur, fps, style_pack=style_pack, aspect=eff_aspect)
    hooks = _hook_strategist(topic, track, director["suite"], hook_archetype=hook_archetype, taste=taste)
    script = _screenwriter(topic, director, hooks, use_llm=use_llm, taste=taste)
    producer = _shot_producer(
        director, hooks, script, style_pack=style_pack, voice_provider=voice_provider, taste=taste,
        split_source=split_source, brand_text=brand_text, enable_speed_ramp=enable_speed_ramp,
        behind_subject=behind_subject, max_words_per_cue=max_words_per_cue,
    )
    return {
        "topic": topic.strip(),
        "track": track,
        "format": fmt,
        "style": style_pack.id if style_pack else "",
        "aspect": director["aspect"],
        "roles": ["Director", "Hook Strategist", "Screenwriter", "Shot Producer"],
        "director": {k: v for k, v in director.items() if k != "beats"},
        "hook_strategy": {k: v for k, v in hooks.items() if k != "axes"},
        "screenwriter": {"llm_route": script["llm_route"], "shot_count": len(script["lines"])},
        "brief": producer["brief"],
        "hook_axes": hooks["axes"],
        "prompt_packs": producer["prompt_packs"],
        "forecast": dict(FORECAST),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge ideate", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topic", required=True, help="video subject or story premise")
    ap.add_argument("--track", choices=tuple(TRACK_SPECS), default="explainer_edu")
    ap.add_argument("--format", dest="fmt", choices=("short", "long"), default="short")
    ap.add_argument("--style", default="", help="optional StylePack id or alias (e.g. blockbuster, stick_whiteboard, anime_cel)")
    ap.add_argument("--aspect", choices=tuple(ASPECT_SIZES), default=None, help="override aspect ratio (9:16, 16:9, 1:1)")
    ap.add_argument("--hook-archetype", choices=HOOK_ARCHETYPES, default=None, help="viral hook psychological archetype")
    ap.add_argument("--voice", dest="voice_provider", default="", help="optional voice provider (e.g. silent, breezyvoice)")
    ap.add_argument("--taste", type=Path, default=None, help="optional TasteProfile YAML/JSON path")
    ap.add_argument("--seconds", type=float, default=None, help="target runtime in seconds (default: 24 for short, 120 for long)")
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--use-llm", action="store_true", help="optionally draft shot descriptions via LocalLLMRouter")
    ap.add_argument("--out", type=Path, required=True, help="output folder for brief.json, hook_axes.json, storyboard_pack.json")
    a = ap.parse_args(argv)
    try:
        taste_obj = load_taste(a.taste) if a.taste else None
        pack = ideate(
            a.topic,
            track=a.track,
            fmt=a.fmt,
            seconds=a.seconds,
            fps=a.fps,
            use_llm=a.use_llm,
            style=a.style,
            aspect=a.aspect,
            hook_archetype=a.hook_archetype,
            voice_provider=a.voice_provider,
            taste=taste_obj,
        )
        a.out.mkdir(parents=True, exist_ok=True)
        brief_path = a.out / "brief.json"
        atomic_write_json(brief_path, pack["brief"])
        atomic_write_json(a.out / "hook_axes.json", pack["hook_axes"])
        atomic_write_json(a.out / "storyboard_pack.json", {k: v for k, v in pack.items() if k != "brief"})
        lint_res = lint_brief(brief_path)
        preset = "documentary" if a.fmt == "long" or a.track == "long_doc" else "viral_short"
        rhythm_res = check_brief(brief_path, preset=preset, policy=PRESETS[preset].model_copy(update={"max_total_s": max(PRESETS[preset].max_total_s, (a.seconds or 120.0) + 5.0)}))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps({
        "out": str(a.out),
        "track": pack["track"],
        "format": pack["format"],
        "style": pack["style"],
        "aspect": pack["aspect"],
        "hooks": len(pack["brief"]["hooks"]),
        "shots": len(pack["brief"]["shots"]),
        "hook_axes": list(pack["hook_axes"]),
        "lint_verdict": lint_res["verdict"],
        "rhythm_verdict": rhythm_res["verdict"],
        "forecast": FORECAST,
    }, ensure_ascii=False, indent=1))
    return 0 if lint_res["verdict"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
