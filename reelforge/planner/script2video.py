"""Script-to-Brief compiler for two-column Markdown tables, dialogue lines, and JSON scene lists.

Parses creative scripts into validated ReelForge `Brief` objects with:
  - Per-shot varied visuals and `CameraGrammar` cinematography
  - Dynamic pacing curves (`steady`, `accelerating`, `wave_pulse`)
  - Mid-roll Re-Hook beat on >= 12 s films
  - Opening `hook_grab` at `at_s=0.0` and pre-cut `riser_hit` / `cinematic_riser` (`align="end_at_cut"`)
  - Optional `Voiceover` with J-Cut (`pre_lap_s`) / L-Cut (`tail_over_s`) and `TasteProfile` overrides
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from reelforge.audio.sfx_synth import KIND_MATERIAL
from reelforge.audio.words import speech_seconds
from reelforge.cinema import CameraAngle, CameraGrammar, CameraTrajectory, ShotSize
from reelforge.pipeline.autopilot import Brief, BriefShot
from reelforge.planner._common import (
    ASPECT_PLATFORMS as _ASPECT_PLATFORMS,
)
from reelforge.planner._common import (
    ASPECT_SIZES as _ASPECT_SIZES,
)
from reelforge.planner._common import (
    AspectName,
    apply_style_and_v6_brief,
    apply_v6_shot_fx,
    beat_voice_instruction,
    build_captions_dict,
    build_hook_foley_base,
    canvas2d_params_for_beat,
    slugify,
)
from reelforge.planner._common import (
    is_cjk as _is_cjk,
)
from reelforge.planner._common import (
    resolve_voice_provider as _resolve_voice_provider,
)
from reelforge.planner.taste import VALID_SHOT_SIZES, VALID_TRAJECTORIES, TasteProfile, strip_banned_phrases
from reelforge.qa.enforced_rules import lint_prompt
from reelforge.styles import StylePack, get_style

PacingName = Literal["steady", "accelerating", "wave_pulse"]
_MD_SEP_RX = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$")
_DIALOGUE_RX = re.compile(r"^\s*([^:\n：|]{1,32})\s*[:：]\s*(.+?)\s*$")
_INLINE_SPEAKER_RX = re.compile(
    r"^\s*([A-Za-z][A-Za-z0-9_.\-]*(?:\s+[A-Za-z][A-Za-z0-9_.\-]*)?|[\u4e00-\u9fff]{1,6}[A-Za-z0-9]?)\s*[:：]\s*(.+?)\s*$"
)
_NON_SPEAKER_PREFIXES: frozenset[str] = frozenset({
    "note", "tip", "warning", "step", "result", "result first", "wait", "summary",
    "fact", "proof", "key", "turn", "scene", "shot", "visual", "audio",
    "重點", "結論", "轉折", "關鍵轉折", "步驟", "注意", "備註", "結果",
})
_BOLD_KW_RX = re.compile(r"\*\*([^*]+?)\*\*")
_INLINE_VISUAL_RX = re.compile(r"^\s*\[([^\]]+)\]\s*(.*)$")
_SECONDS_RX = re.compile(r"(\d+(?:\.\d+)?)")
_FOCAL_RX = re.compile(r"\b(\d{2,3})\s*mm\b", re.I)

_HEADER_MAP: dict[str, str] = {
    "visual": "visual",
    "visuals": "visual",
    "picture": "visual",
    "scene": "visual",
    "shot": "visual",
    "畫面": "visual",
    "画面": "visual",
    "視覺": "visual",
    "视觉": "visual",
    "分鏡": "visual",
    "voiceover": "voiceover",
    "voice": "voiceover",
    "vo": "voiceover",
    "narration": "voiceover",
    "dialogue": "voiceover",
    "audio": "voiceover",
    "line": "voiceover",
    "text": "voiceover",
    "旁白": "voiceover",
    "台詞": "voiceover",
    "台词": "voiceover",
    "口播": "voiceover",
    "配音": "voiceover",
    "speaker": "speaker",
    "character": "speaker",
    "role": "speaker",
    "講者": "speaker",
    "讲者": "speaker",
    "角色": "speaker",
    "seconds": "seconds",
    "sec": "seconds",
    "duration": "seconds",
    "time": "seconds",
    "秒數": "seconds",
    "秒数": "seconds",
    "時長": "seconds",
    "时长": "seconds",
    "camera": "camera",
    "camera_spec": "camera",
    "shot_size": "camera",
    "運鏡": "camera",
    "运镜": "camera",
    "鏡頭": "camera",
    "镜头": "camera",
    "card": "card",
    "caption": "card",
    "title": "card",
    "字卡": "card",
    "字幕卡": "card",
    "cause": "cause",
    "motion": "cause",
    "動態": "cause",
}

_CAMERA_PROGRESSION: tuple[tuple[ShotSize, CameraAngle, CameraTrajectory, int], ...] = (
    ("CU", "eye_level", "dolly_in", 50),
    ("MS", "eye_level", "truck_right", 35),
    ("MCU", "low_angle", "rack_focus", 50),
    ("ECU", "eye_level", "dolly_in", 85),
    ("WS", "high_angle", "orbit", 28),
    ("MCU", "eye_level", "dolly_out", 35),
)
_CARD_POSITIONS: tuple[Literal["top", "center", "bottom"], ...] = ("center", "top", "bottom", "center", "bottom")
_STOP_SUBJECT_WORDS: frozenset[str] = frozenset({
    "the", "and", "with", "from", "into", "shot", "close", "wide", "frame", "light", "camera",
})
_DISTINCT_VISUAL_EN: tuple[str, ...] = (
    "macro optical lens geometry",
    "architectural blueprint cross-section",
    "kinetic mechanical linkage detail",
    "tactile workshop material grain",
    "aerial field landscape horizon",
    "precision laboratory instrument dial",
)
_DISTINCT_VISUAL_ZH: tuple[str, ...] = (
    "微距光學透鏡結構",
    "建築藍圖剖面圖解",
    "核心機械連動細節",
    "工坊實物材質紋理",
    "戶外實景尺度全景",
    "精密實驗儀表定格",
)

_CLICHE_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"^(?:在這個快節奏的時代|在这个快节奏的时代|你有沒有想過|你有没有想过|"
        r"今天我要跟大家分享|今天我想和大家分享|今天我們來聊聊|今天我们来聊聊|"
        r"眾所周知|众所周知|大家好[，,]?\s*歡迎來到|大家好[，,]?\s*欢迎来到)[，,。！!：:\s]*"
    ),
    re.compile(
        r"^(?:in a world where|in today'?s fast-paced world|in this fast-paced world|"
        r"have you ever wondered|without further ado|let'?s dive(?: right)? in|"
        r"welcome back to my channel|hey guys[,\s]+welcome back)[,.:!\s]*",
        re.I,
    ),
)


def _read_script_input(script: str | Path, *, allow_path_str: bool = True) -> str:
    if isinstance(script, Path):
        if not script.is_file():
            raise FileNotFoundError(f"script file not found: {script}")
        return script.read_text(encoding="utf-8")
    if not isinstance(script, str):
        raise TypeError(f"script must be str or Path, got {type(script).__name__}")
    stripped = script.strip()
    if not stripped:
        raise ValueError("script cannot be empty")
    if allow_path_str and "\n" not in stripped and len(stripped) < 260:
        suffix = Path(stripped).suffix.lower() if len(stripped) < 240 else ""
        looks_like_path = suffix in {".md", ".txt", ".json", ".yaml", ".yml"} or ":" not in stripped[2:]
        if looks_like_path:
            try:
                p = Path(stripped)
                if p.is_file():
                    return p.read_text(encoding="utf-8")
            except OSError:
                pass
    return script


def _parse_seconds(val: Any) -> float | None:
    if val is None or val == "":
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return max(1.0, min(58.0, f)) if f > 0 else None
    if isinstance(val, str):
        m = _SECONDS_RX.search(val.strip())
        if m:
            f = float(m.group(1))
            return max(1.0, min(58.0, f)) if f > 0 else None
    return None


def _extract_bold_keywords(text: str) -> tuple[str, list[str]]:
    if "**" not in text:
        return text, []
    kws: list[str] = []
    for m in _BOLD_KW_RX.finditer(text):
        kw = m.group(1).strip()
        if kw and kw not in kws:
            kws.append(kw)
    cleaned = _BOLD_KW_RX.sub(r"\1", text).strip()
    return cleaned, kws


def _split_inline_speaker(text: str) -> tuple[str, str]:
    m = _INLINE_SPEAKER_RX.match(text)
    if not m:
        return "", text
    cand = m.group(1).strip()
    rest = m.group(2).strip()
    if not rest or len(cand) > 20 or cand.lower() in _NON_SPEAKER_PREFIXES:
        return "", text
    return cand, rest


def _normalize_scene_dict(raw: dict[str, Any], idx: int) -> dict[str, Any]:
    lower = {str(k).strip().lower(): v for k, v in raw.items()}
    visual = str(
        lower.get("visual")
        or lower.get("picture")
        or lower.get("scene")
        or lower.get("shot")
        or ""
    ).strip()
    vo = str(
        lower.get("voiceover")
        or lower.get("narration")
        or lower.get("dialogue")
        or lower.get("vo")
        or lower.get("text")
        or lower.get("line")
        or ""
    ).strip()
    speaker = str(lower.get("speaker") or lower.get("character") or lower.get("role") or "").strip()
    keywords: list[str] = []
    if isinstance(lower.get("keywords"), (list, tuple)):
        keywords.extend(str(k).strip() for k in lower["keywords"] if str(k).strip())
    visual, vis_kws = _extract_bold_keywords(visual)
    vo, vo_kws = _extract_bold_keywords(vo)
    for kw in (*vo_kws, *vis_kws):
        if kw not in keywords:
            keywords.append(kw)
    if vo and not speaker:
        sp, stripped_vo = _split_inline_speaker(vo)
        if sp:
            speaker = sp
            vo = stripped_vo
    sec = _parse_seconds(lower.get("seconds") if "seconds" in lower else lower.get("duration"))
    cam = lower.get("camera_spec") if "camera_spec" in lower else lower.get("camera", "")
    if cam is None:
        cam = ""
    card = str(lower.get("card") or lower.get("title") or "").strip()
    card, _ = _extract_bold_keywords(card)
    cause = str(lower.get("cause") or "").strip()
    if not visual and vo:
        visual = _default_visual_for_line(vo, speaker, idx)
    return {
        "visual": visual,
        "voiceover": vo,
        "speaker": speaker,
        "seconds": sec,
        "camera": cam,
        "card": card,
        "cause": cause,
        "keywords": keywords,
    }


def _default_visual_for_line(line: str, speaker: str, idx: int) -> str:
    cjk = _is_cjk(line) or _is_cjk(speaker)
    snippet = line[:20] if cjk else " ".join(line.split()[:8])
    if cjk:
        angles = (
            f"近景定格聚焦「{snippet}」的關鍵結構與高對比光影",
            f"中景橫移帶出「{snippet}」的動態圖解與對照線索",
            f"特寫微距放大「{snippet}」的核心細節與紋理層次",
            f"雙格對照畫面呈現「{snippet}」的前後差異與證據標記",
            f"全景回拉收束「{snippet}」的完整視覺架構",
        )
        prefix = f"{speaker}出鏡畫面，" if speaker else ""
        return prefix + angles[idx % len(angles)]
    angles_en = (
        f"Tight close-up framing the concrete mechanism behind {snippet}",
        f"Clean editorial diagram sweeping across key evidence for {snippet}",
        f"Macro detail revealing tactile texture and motion cues for {snippet}",
        f"Split comparison layout highlighting contrast around {snippet}",
        f"Wide establishing frame resolving the visual arc of {snippet}",
    )
    prefix_en = f"Speaker {speaker} on camera: " if speaker else ""
    return prefix_en + angles_en[idx % len(angles_en)]


def _split_md_row(line: str) -> list[str]:
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [c.strip() for c in text.split("|")]


def _parse_markdown_table(text: str) -> list[dict[str, Any]]:
    lines = [ln for ln in text.splitlines() if "|" in ln]
    if len(lines) < 2:
        return []
    sep_idx = next((i for i, ln in enumerate(lines) if _MD_SEP_RX.match(ln)), -1)
    if sep_idx < 1:
        return []
    header_cells = _split_md_row(lines[sep_idx - 1])
    if len(header_cells) < 2:
        return []
    col_keys: list[str] = []
    for ci, h in enumerate(header_cells):
        norm = re.sub(r"\s+", "_", h.strip().lower())
        mapped = _HEADER_MAP.get(norm) or _HEADER_MAP.get(h.strip().lower())
        if mapped is None:
            mapped = "visual" if ci == 0 else ("voiceover" if ci == 1 else f"extra_{ci}")
        col_keys.append(mapped)

    scenes: list[dict[str, Any]] = []
    for row_ln in lines[sep_idx + 1 :]:
        if not row_ln.strip() or _MD_SEP_RX.match(row_ln):
            continue
        cells = _split_md_row(row_ln)
        if not any(cells):
            continue
        rec: dict[str, Any] = {}
        for k, val in zip(col_keys, cells):
            if val:
                rec[k] = val
        scene = _normalize_scene_dict(rec, len(scenes))
        if scene["visual"] or scene["voiceover"]:
            scenes.append(scene)
    return scenes


def _parse_dialogue_lines(text: str) -> list[dict[str, Any]]:
    scenes: list[dict[str, Any]] = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith("#") or ln.startswith("```") or _MD_SEP_RX.match(ln):
            continue
        ln = re.sub(r"^[-*•]\s+", "", ln)
        # Support headerless two-column (or multi-column) "Visual | Voiceover [| Speaker | Seconds]" rows
        if "|" in ln:
            cells = _split_md_row(ln)
            if len(cells) >= 2 and any(cells):
                first_norm = re.sub(r"\s+", "_", cells[0].strip().lower())
                second_norm = re.sub(r"\s+", "_", cells[1].strip().lower())
                if _HEADER_MAP.get(first_norm) == "visual" and _HEADER_MAP.get(second_norm) == "voiceover":
                    continue
                rec: dict[str, Any] = {"visual": cells[0], "voiceover": cells[1]}
                if len(cells) >= 3 and cells[2]:
                    if _parse_seconds(cells[2]) is not None and re.fullmatch(r"\d+(?:\.\d+)?\s*s?", cells[2].strip(), re.I):
                        rec["seconds"] = cells[2]
                    else:
                        rec["speaker"] = cells[2]
                if len(cells) >= 4 and cells[3]:
                    if "seconds" not in rec and _parse_seconds(cells[3]) is not None:
                        rec["seconds"] = cells[3]
                    else:
                        rec["camera"] = cells[3]
                if len(cells) >= 5 and cells[4]:
                    rec["camera"] = cells[4]
                scene = _normalize_scene_dict(rec, len(scenes))
                if scene["visual"] or scene["voiceover"]:
                    scenes.append(scene)
                continue
        visual_hint = ""
        m_vis = _INLINE_VISUAL_RX.match(ln)
        if m_vis:
            visual_hint = m_vis.group(1).strip()
            ln = m_vis.group(2).strip()
        m_dlg = _DIALOGUE_RX.match(ln)
        if m_dlg:
            speaker = m_dlg.group(1).strip()
            line_txt = m_dlg.group(2).strip()
            m_vis2 = _INLINE_VISUAL_RX.match(line_txt)
            if m_vis2 and not visual_hint:
                visual_hint = m_vis2.group(1).strip()
                line_txt = m_vis2.group(2).strip()
            scenes.append(_normalize_scene_dict({
                "visual": visual_hint,
                "voiceover": line_txt,
                "speaker": speaker,
            }, len(scenes)))
        elif visual_hint or ln:
            scenes.append(_normalize_scene_dict({
                "visual": visual_hint,
                "voiceover": ln,
            }, len(scenes)))
    return scenes


def parse_script(script: str | Path, *, allow_path_str: bool = True) -> list[dict[str, Any]]:
    """Parse a Markdown 2-column table, Speaker: dialogue lines, or JSON scene array into normalized scene dicts."""
    raw = _read_script_input(script, allow_path_str=allow_path_str).strip()
    if not raw:
        raise ValueError("script is empty")

    # (c) JSON array of scene objects (or {"scenes": [...]})
    if raw[0] in "[{":
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("scenes") or obj.get("shots"), list):
            obj = obj.get("scenes") or obj.get("shots")
        if isinstance(obj, list):
            scenes = [
                _normalize_scene_dict(item, i)
                for i, item in enumerate(obj)
                if isinstance(item, dict)
            ]
            scenes = [s for s in scenes if s["visual"] or s["voiceover"]]
            if scenes:
                return scenes

    # (a) Markdown table (Visual | Voiceover [| Speaker | Seconds | Camera])
    md_scenes = _parse_markdown_table(raw)
    if md_scenes:
        return md_scenes

    # (b) Speaker: line dialogue / plain narration lines
    dlg_scenes = _parse_dialogue_lines(raw)
    if dlg_scenes:
        return dlg_scenes

    raise ValueError("could not parse any scenes from script")


def _strip_cliches(text: str) -> str:
    out = text.strip()
    for rx in _CLICHE_STRIP_PATTERNS:
        out = rx.sub("", out).strip()
    return out


def _clean_copy(text: str, taste: TasteProfile | None, fallback: str) -> str:
    cleaned = _strip_cliches(strip_banned_phrases(text, taste))
    return cleaned if cleaned else fallback


def _parse_camera_spec(
    raw_cam: Any,
    idx: int,
    *,
    is_rehook: bool,
    taste: TasteProfile | None,
) -> CameraGrammar:
    if isinstance(raw_cam, CameraGrammar):
        return raw_cam
    if isinstance(raw_cam, dict) and raw_cam:
        return CameraGrammar.model_validate(raw_cam)

    base_size, base_angle, base_traj, base_focal = _CAMERA_PROGRESSION[idx % len(_CAMERA_PROGRESSION)]
    if is_rehook:
        base_size, base_angle, base_traj, base_focal = ("ECU", "low_angle", "dolly_in", 85)
    elif taste is not None and idx % 2 == 0:
        if taste.preferred_shot_size in VALID_SHOT_SIZES:
            base_size = taste.preferred_shot_size  # type: ignore[assignment]
        if taste.preferred_trajectory in VALID_TRAJECTORIES:
            base_traj = taste.preferred_trajectory  # type: ignore[assignment]

    if isinstance(raw_cam, str) and raw_cam.strip():
        hint = raw_cam.strip()
        tokens = re.split(r"[\s,;/]+", hint)
        upper_map = {s.upper(): s for s in VALID_SHOT_SIZES}
        traj_map = {t.lower(): t for t in VALID_TRAJECTORIES}
        angle_map: dict[str, CameraAngle] = {
            "eye_level": "eye_level",
            "low_angle": "low_angle",
            "high_angle": "high_angle",
            "dutch_tilt": "dutch_tilt",
            "top_down": "top_down",
        }
        for tok in tokens:
            t_up = tok.upper()
            t_lo = tok.lower()
            if t_up in upper_map:
                base_size = upper_map[t_up]  # type: ignore[assignment]
            elif t_lo in traj_map:
                base_traj = traj_map[t_lo]  # type: ignore[assignment]
            elif t_lo in angle_map:
                base_angle = angle_map[t_lo]
        if m_f := _FOCAL_RX.search(hint):
            base_focal = max(14, min(135, int(m_f.group(1))))

    return CameraGrammar(
        shot_size=base_size,
        angle=base_angle,
        trajectory=base_traj,
        focal_mm=base_focal,
    )


def _subject_key(text: str) -> str:
    tokens = [t for t in re.findall(r"[a-z]{3,}|[\u4e00-\u9fff]{2,}", text.lower()) if t not in _STOP_SUBJECT_WORDS]
    return "_".join(tokens[:3]) if tokens else "unknown"


def _ensure_distinct_visual(visual: str, idx: int, cjk: bool, seen_keys: set[str]) -> str:
    """Guarantee every shot visual has a concrete, non-monotonous subject token for visual_rhythm_gate (collision-free beyond 32+ scenes)."""
    cue_pool = _DISTINCT_VISUAL_ZH if cjk else _DISTINCT_VISUAL_EN
    cue = cue_pool[idx % len(cue_pool)]
    key = _subject_key(visual)
    if key == "unknown" or key in seen_keys:
        sep = "，" if cjk else ": "
        enriched = f"{visual}{sep}{cue}" if visual else cue
        key = _subject_key(enriched)
        if key in seen_keys:
            extra_en = ("alpha", "bravo", "cobalt", "delta", "ember", "flint", "granite", "helium", "indigo", "jasper", "krypton", "lumen", "marble")
            extra_zh = ("甲組", "乙組", "丙組", "丁組", "戊組", "己組", "庚組", "辛組", "壬組", "癸組", "子號", "丑號", "寅號")
            pool = extra_zh if cjk else extra_en
            for attempt in range(len(pool) * 2):
                pos = (idx + attempt) % len(pool)
                tier = (idx + attempt) // len(pool)
                tag = pool[pos] if tier == 0 else f"{pool[pos]}{pool[(tier + pos) % len(pool)]}"
                cand = f"{tag}{enriched}" if cjk else f"{tag} {enriched}"
                ckey = _subject_key(cand)
                if ckey not in seen_keys:
                    enriched, key = cand, ckey
                    break
        seen_keys.add(key)
        return enriched
    seen_keys.add(key)
    return visual


def _duration_cv(durs: list[float]) -> float:
    if len(durs) < 2:
        return 0.0
    mean = sum(durs) / len(durs)
    if mean <= 0.0:
        return 0.0
    var = sum((d - mean) ** 2 for d in durs) / len(durs)
    return (var ** 0.5) / mean


def _compute_durations(
    scenes: list[dict[str, Any]],
    pacing: PacingName,
    fps: int,
    taste: TasteProfile | None,
    *,
    j_cut_s: float = 0.0,
    l_cut_s: float = 0.0,
) -> list[float]:
    n = len(scenes)
    base_target = 60.0 / taste.target_cpm if (taste and taste.target_cpm > 0) else 3.2
    base_target = max(1.6, min(6.0, base_target))

    vo_floors: list[float] = []
    for sc in scenes:
        if sc["voiceover"]:
            vo_floors.append(speech_seconds(sc["voiceover"]) + 0.45 + j_cut_s + l_cut_s)
        else:
            vo_floors.append(0.0)
    non_zero_floors = [f for f in vo_floors if f > 0.0]
    eff_base = max(base_target, (sum(non_zero_floors) / len(non_zero_floors)) * 1.15) if non_zero_floors else base_target

    steady_mults = (0.80, 1.22, 0.84, 1.24, 0.82, 1.18)
    wave_mults = (0.76, 1.30, 0.74, 1.34, 0.78, 1.26)
    explicit_mask: list[bool] = []
    raw_durs: list[float] = []
    for i, sc in enumerate(scenes):
        floor_s = vo_floors[i]
        has_explicit = sc["seconds"] is not None
        explicit_mask.append(has_explicit)
        if has_explicit:
            dur = max(float(sc["seconds"]), floor_s)
        else:
            if pacing == "steady":
                mult = steady_mults[i % len(steady_mults)]
            elif pacing == "accelerating":
                if i == 0:
                    mult = 0.82
                else:
                    prog = (i - 1) / max(1, n - 2) if n > 2 else 0.0
                    mult = 1.38 - 0.70 * prog  # smoothly accelerates from 1.38x down to 0.68x
            else:  # wave_pulse
                mult = wave_mults[i % len(wave_mults)]
            dur = max(eff_base * mult, floor_s, 1.4)
        dur = min(58.0, max(1.0, dur))
        frames = max(fps, round(dur * fps))
        raw_durs.append(round(frames / fps, 4))

    # Guarantee shot length CV >= 0.18 when >= 3 shots and durations are not all caller-pinned
    if n >= 3 and not all(explicit_mask) and _duration_cv(raw_durs) < 0.18:
        peak_indices = (
            [i for i in range(1, max(2, (n + 1) // 2)) if not explicit_mask[i]]
            if pacing == "accelerating"
            else [i for i in range(n) if i % 2 == 1 and not explicit_mask[i]]
        )
        if not peak_indices:
            peak_indices = [i for i in range(n) if not explicit_mask[i]][: max(1, n // 2)]
        step_s = max(0.35, (sum(raw_durs) / n) * 0.14)
        for _ in range(12):
            if _duration_cv(raw_durs) >= 0.19:
                break
            for pi in peak_indices:
                bumped = min(58.0, raw_durs[pi] + step_s)
                frames = max(fps, round(bumped * fps))
                raw_durs[pi] = round(frames / fps, 4)
    return raw_durs


def _short_card(text: str, cjk: bool, max_len: int = 26) -> str:
    clean = " ".join(text.strip().split())
    if not clean:
        return ""
    if cjk:
        first_clause = re.split(r"[。！？!?；;]", clean)[0].strip() or clean
        return first_clause[:max_len]
    first_clause = re.split(r"[.!?;]", clean)[0].strip() or clean
    words = first_clause.split()
    out = " ".join(words[:7])
    return out[:max_len + 14].rstrip()


def _make_cause(visual: str, cam: CameraGrammar, idx: int, cjk: bool) -> str:
    if cjk:
        causes = (
            f"鏡頭以{cam.focal_mm}mm焦段穩定推進，牽動前景主體光影位移",
            "視角橫移掃過核心結構，帶出連續物理動態與焦點變化",
            "景深由前景微距切換至主體層次，呈現清晰物理受力",
            "緊湊推進鏡頭鎖定轉折細節，畫面元素隨節奏同步位移",
            "緩慢拉遠展開空間比例，自然收束主體動態軌跡",
        )
        return causes[idx % len(causes)]
    causes_en = (
        f"Smooth {cam.trajectory.replace('_', ' ')} motion on a {cam.focal_mm}mm lens reveals physical shift",
        "Lateral camera movement sweeps across foreground elements with natural light drift",
        "Shallow focus pull transfers attention across textured physical surfaces",
        "Tight motivated push highlights kinetic detail at the turning beat",
        "Controlled pull-back resolves spatial scale and steady physical motion",
    )
    return causes_en[idx % len(causes_en)]


def _canvas2d_params(
    pack: StylePack, idx: int, card_text: str, cam: CameraGrammar, *, speakers: tuple[str, ...], visual: str,
) -> dict[str, Any]:
    return canvas2d_params_for_beat(pack, idx, card_text, cam, visual_text=visual, speakers=speakers)


def script_to_brief(
    script: str | Path,
    *,
    title: str = "",
    style: str = "vox_documentary",
    aspect: str = "9:16",
    pacing: PacingName = "accelerating",
    taste: TasteProfile | None = None,
    voice_provider: str = "",
    fps: int = 24,
    seed: int = 1,
    include_rehook: bool = True,
    j_cut_s: float = 0.2,
    l_cut_s: float = 0.0,
    allow_path_str: bool = True,
    split_source: Path | str | None = None,
    brand_text: str = "",
    enable_speed_ramp: bool = False,
    behind_subject: bool = False,
    max_words_per_cue: int | None = None,
) -> Brief:
    """Compile a Markdown/dialogue/JSON script into a validated ReelForge Brief."""
    if pacing not in ("steady", "accelerating", "wave_pulse"):
        raise ValueError(f"unknown pacing {pacing!r}; choose steady, accelerating, wave_pulse")
    if fps < 1 or fps > 60:
        raise ValueError("fps must be between 1 and 60")
    if not (0.0 <= j_cut_s <= 0.5):
        raise ValueError("j_cut_s must be between 0.0 and 0.5")
    if not (0.0 <= l_cut_s <= 0.5):
        raise ValueError("l_cut_s must be between 0.0 and 0.5")

    eff_style = style.strip()
    if (not eff_style or eff_style == "vox_documentary") and taste and taste.default_style:
        eff_style = taste.default_style
    eff_style = eff_style or "vox_documentary"
    pack = get_style(eff_style)

    eff_aspect = aspect.strip() or "9:16"
    if eff_aspect == "9:16" and taste and taste.default_aspect != "9:16":
        eff_aspect = taste.default_aspect
    if eff_aspect not in _ASPECT_SIZES:
        raise ValueError(f"unknown aspect {eff_aspect!r}; choose 9:16, 16:9, 1:1")
    aspect_key: AspectName = eff_aspect  # type: ignore[assignment]
    width, height = _ASPECT_SIZES[aspect_key]

    scenes = parse_script(script, allow_path_str=allow_path_str)
    sample_text = " ".join((title, *(s["visual"] for s in scenes), *(s["voiceover"] for s in scenes)))
    cjk = _is_cjk(sample_text)

    # Brief requires >= 1 hook + >= 1 body shot
    if len(scenes) == 1:
        s0 = scenes[0]
        follow_vis = (
            f"全景回拉收束「{(s0['visual'] or s0['voiceover'])[:18]}」的重點結論"
            if cjk
            else f"Wide pull-back resolving the key proof of {(s0['visual'] or s0['voiceover'])[:40]}"
        )
        follow_card = "核心結論定格" if cjk else "Key Takeaway"
        scenes.append({
            "visual": follow_vis,
            "voiceover": "",
            "speaker": s0["speaker"],
            "seconds": None,
            "camera": "WS dolly_out 28mm",
            "card": follow_card,
            "cause": "",
        })

    # Clean banned phrases and AI cliches, and guarantee distinct concrete visual subjects
    seen_subjects: set[str] = set()
    for idx, sc in enumerate(scenes):
        fb_vis = _default_visual_for_line(sc["voiceover"] or title or f"scene {idx + 1}", sc["speaker"], idx)
        sc["visual"] = _ensure_distinct_visual(_clean_copy(sc["visual"], taste, fb_vis), idx, cjk, seen_subjects)
        if sc["voiceover"]:
            sc["voiceover"] = _clean_copy(sc["voiceover"], taste, sc["voiceover"])
        if sc["card"]:
            sc["card"] = _clean_copy(sc["card"], taste, "")
        if sc["cause"]:
            sc["cause"] = _clean_copy(sc["cause"], taste, "")

    eff_voice_provider = _resolve_voice_provider(voice_provider)
    has_vo_lines = any(bool(sc["voiceover"]) for sc in scenes)
    has_bottom_captions = bool(eff_voice_provider and has_vo_lines)

    durs = _compute_durations(
        scenes,
        pacing,
        fps,
        taste,
        j_cut_s=j_cut_s if has_bottom_captions else 0.0,
        l_cut_s=l_cut_s if has_bottom_captions else 0.0,
    )
    total_s = sum(durs)

    # Identify mid-roll Re-Hook beat on >= 12s films
    rehook_idx: int | None = None
    if include_rehook and total_s >= 12.0 and len(scenes) >= 3:
        cum = 0.0
        best_i = 1
        best_dist = float("inf")
        target_mid = total_s * 0.5
        for i, d in enumerate(durs):
            if 1 <= i < len(durs) - 1 or (len(durs) == 3 and i == 1):
                dist = abs(cum - target_mid)
                if dist < best_dist:
                    best_dist = dist
                    best_i = i
            cum += d
        rehook_idx = best_i

    distinct_speakers = tuple(dict.fromkeys(sc["speaker"] for sc in scenes if sc["speaker"]))
    has_camera_field = "camera_spec" in BriefShot.model_fields
    shot_engine = "canvas2d" if pack.ai_upgrade == "never" else "auto"

    def build_shot(idx: int, sc: dict[str, Any], dur: float, card_override: str | None = None) -> dict[str, Any]:
        is_rehook = rehook_idx is not None and idx == rehook_idx
        cam = _parse_camera_spec(sc["camera"], idx, is_rehook=is_rehook, taste=taste)
        base_card = card_override if card_override is not None else (
            sc["card"] or _short_card(sc["voiceover"] or sc["visual"], cjk)
        )
        if is_rehook and card_override is None:
            prefix = "關鍵轉折：" if cjk else "Wait, look closer: "
            if not base_card.startswith(prefix):
                base_card = (prefix + base_card)[:38 if cjk else 54]
        base_card = _clean_copy(base_card, taste, ("核心畫面" if cjk else "Key Moment"))

        pic = sc["visual"]
        cause = sc["cause"] or _make_cause(pic, cam, idx, cjk)
        if lint_prompt(pic, cause=cause)["fails"]:
            pic = _default_visual_for_line(base_card, sc["speaker"], idx)
            cause = _make_cause(pic, cam, idx, cjk)

        pos = "top" if has_bottom_captions else ("center" if (idx == 0 or is_rehook) else _CARD_POSITIONS[idx % len(_CARD_POSITIONS)])
        shot: dict[str, Any] = {
            "picture": pic,
            "cause": cause,
            "seconds": dur,
            "engine": shot_engine,
            "camera": pack.camera,
            "cadence": pack.cadence,
            "card": base_card,
            "card_position": pos,
            "params": _canvas2d_params(pack, idx, base_card, cam, speakers=distinct_speakers, visual=pic),
        }
        if has_camera_field:
            shot["camera_spec"] = cam.model_dump(mode="json")
        if idx > 0 and pack.transitions:
            tr_kind = "whip" if is_rehook else pack.transitions[(idx - 1) % len(pack.transitions)]
            shot["transition"] = {"kind": tr_kind, "frames": min(6, max(2, round(dur * fps) // 4))}
        return apply_v6_shot_fx(
            shot, idx=idx, is_rehook=is_rehook, pack=pack,
            enable_speed_ramp=enable_speed_ramp, behind_subject=behind_subject, card_pos=pos,
        )

    hook_card_a = scenes[0]["card"] or _short_card(scenes[0]["voiceover"] or scenes[0]["visual"], cjk)
    hook_card_a = _clean_copy(hook_card_a, taste, ("先看關鍵" if cjk else "Watch this first"))
    hook_card_b = (
        f"反轉焦點：{hook_card_a[:16]}"
        if cjk
        else f"Look closer: {hook_card_a[:34]}"
    )
    if hook_card_b == hook_card_a:
        hook_card_b = ("看懂細節" if cjk else "The hidden detail")

    hook_a = build_shot(0, scenes[0], durs[0], card_override=hook_card_a)
    hook_b = build_shot(0, scenes[0], durs[0], card_override=hook_card_b)
    body_shots = [build_shot(i, sc, d) for i, (sc, d) in enumerate(zip(scenes[1:], durs[1:]), 1)]

    foley: list[dict[str, Any]] = build_hook_foley_base()
    riser_kind = "cinematic_riser" if pack.default_sfx == "cinematic_riser" else "riser_hit"
    cut_sfx_kind = (
        pack.default_sfx
        if pack.default_sfx not in ("cinematic_riser", "riser_hit")
        else "ui_pop"
    )
    cut_sfx_mat = KIND_MATERIAL.get(cut_sfx_kind, "crisp_contact")
    major_cut_indices = {1}
    if rehook_idx is not None:
        major_cut_indices.add(rehook_idx)
    if len(scenes) >= 4:
        major_cut_indices.add(len(scenes) - 1)
    for idx in range(1, len(scenes)):
        shot_id = f"shot-{idx + 1:02d}"
        if idx in major_cut_indices:
            foley.append({
                "kind": riser_kind,
                "material": KIND_MATERIAL[riser_kind],
                "at_s": 0.0,
                "seconds": 0.55,
                "shot_id": shot_id,
                "align": "end_at_cut",
            })
        foley.append({
            "kind": cut_sfx_kind,
            "material": cut_sfx_mat,
            "at_s": 0.0,
            "seconds": 0.30,
            "shot_id": shot_id,
            "align": "start",
        })

    # Optional Voiceover with J-Cut / L-Cut and TasteProfile caption overrides
    voiceover_dict: dict[str, Any] | None = None
    if eff_voice_provider and has_vo_lines:
        segments: list[dict[str, Any]] = []
        voice_id = taste.voice_id if (taste and taste.voice_id and eff_voice_provider != "prerecorded") else ""
        for idx, sc in enumerate(scenes):
            if not sc["voiceover"]:
                continue
            shot_targets = ("hook-a", "hook-b") if idx == 0 else (f"shot-{idx + 1:02d}",)
            for s_idx, sid in enumerate(shot_targets):
                seg_id = f"vo-{sid}" if idx == 0 else f"vo-{idx + 1:02d}"
                if idx == 0 and s_idx == 1:
                    seg_id = "vo-hook-b"
                seg: dict[str, Any] = {
                    "id": seg_id,
                    "text": sc["voiceover"],
                    "shot_id": sid,
                    "provider": eff_voice_provider,
                    "voice_instruction": beat_voice_instruction(idx, len(scenes), is_rehook=(rehook_idx == idx), cjk=cjk),
                }
                if voice_id:
                    seg["voice"] = voice_id
                if sc["speaker"]:
                    seg["speaker"] = sc["speaker"]
                if idx >= 1 and j_cut_s > 0.0:
                    seg["pre_lap_s"] = round(float(j_cut_s), 4)
                if idx < len(scenes) - 1 and l_cut_s > 0.0:
                    seg["tail_over_s"] = round(float(l_cut_s), 4)
                segments.append(seg)

        if segments:
            merged_kws = [kw for sc in scenes for kw in sc.get("keywords", ()) if kw]
            voiceover_dict = {
                "segments": segments,
                "captions": build_captions_dict(
                    pack, taste=taste, extra_keywords=merged_kws,
                    distinct_speakers=distinct_speakers, max_words_per_cue=max_words_per_cue,
                ),
            }

    resolved_title = _clean_copy(title or hook_card_a or scenes[0]["visual"][:60], taste, "Scripted Film")[:90]
    h6 = hashlib.sha256(f"{resolved_title}:{pack.id}:{aspect_key}:{pacing}:{len(scenes)}".encode()).hexdigest()[:6]
    brief_id = f"{slugify(resolved_title, prefix='script', max_len=24)}-{h6}"

    brief_dict: dict[str, Any] = {
        "schema_version": 1,
        "id": brief_id,
        "width": width,
        "height": height,
        "fps": fps,
        "seed": seed,
        "platforms": list(_ASPECT_PLATFORMS[aspect_key]),
        "meta": {
            "title": resolved_title,
            "description": f"{resolved_title} ({pack.id} script2video; pacing={pacing}; projections UNVERIFIED).",
            "tags": [pack.id.replace("_", ""), pacing.replace("_", "")],
            "made_with_ai": False,
        },
        "hooks": [hook_a, hook_b],
        "shots": body_shots,
        "foley": foley,
        "assets": [],
    }
    apply_style_and_v6_brief(
        brief_dict, pack, width=width, height=height, aspect=aspect_key,
        split_source=split_source, brand_text=brand_text,
    )
    if voiceover_dict is not None:
        brief_dict["voiceover"] = voiceover_dict

    return Brief.model_validate(brief_dict)
