"""Novel2Video multi-episode series compiler (v5.0/v6.0).

Parses a long-form Markdown/novel manuscript into:
  - A verified `SeriesBible` (`series_bible.json`) with locked cross-episode `Character` assets
    (case-insensitive deduplication, consistent voice/look, optional reference_image SHA-256).
  - Per-episode validated `Brief` files (`ep_01/brief.json .. ep_N/brief.json`) with prologue
    retention, automatic >12s sentence splitting (prevents AUDIO_LENGTH overflow), OTS camera
    alternation, per-beat voice_instruction, cliffhanger endings, A/B hooks, and HOLD safety.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any

from reelforge.audio.words import speech_seconds
from reelforge.media import atomic_write_json
from reelforge.pipeline.autopilot import Brief
from reelforge.planner._common import is_cjk, slugify
from reelforge.planner.script2video import _INLINE_SPEAKER_RX, _NON_SPEAKER_PREFIXES, script_to_brief
from reelforge.schema.drama_bible import Character, EpisodeSpec, SeriesBible, ShotSpec

_CHAPTER_RX = re.compile(
    r"(?m)^(?:"
    r"#{1,3}[ \t]+(?:(?:Chapter|Episode|Part)[ \t]*\d+|第[ \t]*[0-9一二三四五六七八九十百]+[ \t]*[章回集節])(?:[ \t]*[:：.-][ \t]*|[ \t]+)?([^\n]*)"
    r"|#{1,3}[ \t]+([^\n]+)"
    r"|(?:(?:Chapter|Episode|Part)[ \t]*\d+|第[ \t]*[0-9一二三四五六七八九十百]+[ \t]*[章回集節])(?:[ \t]*[:：.-][ \t]*|[ \t]+)?([^\n]*)"
    r")$"
)
_SENTENCE_SPLIT_RX = re.compile(r"(?<=[。！？!?\.])\s+")
_CLIFFHANGER_EN = "Next episode reveals what happened behind the closed door."
_CLIFFHANGER_ZH = "下一集揭曉門後真正的關鍵轉折。"
_MAX_BEAT_SPEECH_S = 11.5  # keep every shot well under 12s / 58s BriefShot ceiling


def _split_chapters(manuscript: str, max_episodes: int = 6) -> list[tuple[str, str]]:
    """Split manuscript into (episode_title, episode_body) tuples deterministically, preserving any prologue."""
    text = manuscript.strip()
    if not text:
        raise ValueError("novel manuscript cannot be empty")
    matches = list(_CHAPTER_RX.finditer(text))
    chapters: list[tuple[str, str]] = []
    if matches:
        prologue = text[: matches[0].start()].strip()
        if prologue:
            chapters.append(("序章" if is_cjk(prologue) else "Prologue", prologue))
        for i, m in enumerate(matches):
            raw_title = next((g.strip() for g in m.groups() if g and g.strip()), "")
            title = raw_title or m.group(0).lstrip("#").strip() or f"Episode {i + 1}"
            body_start = m.end()
            body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
            body = text[body_start:body_end].strip()
            if body:
                chapters.append((title, body))
    if not chapters:
        paras = [p.strip() for p in re.split(r"\n\s*\n+", text) if p.strip()]
        chunk = max(1, (len(paras) + max_episodes - 1) // max_episodes)
        for idx in range(0, len(paras), chunk):
            ep_n = len(chapters) + 1
            chapters.append((f"Episode {ep_n:02d}", "\n\n".join(paras[idx : idx + chunk])))
    return chapters[: max(1, max_episodes)]


def _split_long_lines(body: str) -> str:
    """Split long dialogue/narration paragraphs exceeding ~11.5s speech into separate beats so AUDIO_LENGTH never overflows."""
    out_lines: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            out_lines.append("")
            continue
        spk_prefix = ""
        text_part = line
        if m := _INLINE_SPEAKER_RX.match(line):
            cand = m.group(1).strip()
            if cand.lower() not in _NON_SPEAKER_PREFIXES and cand not in _NON_SPEAKER_PREFIXES:
                spk_prefix = f"{cand}: "
                text_part = m.group(2).strip()
        if speech_seconds(text_part) <= _MAX_BEAT_SPEECH_S:
            out_lines.append(line)
            continue
        # Split on sentence boundaries, then word/char chunk if a single sentence is huge
        parts = [p.strip() for p in _SENTENCE_SPLIT_RX.split(text_part) if p.strip()]
        if len(parts) <= 1:
            words = text_part.split()
            if len(words) > 12:
                parts = [" ".join(words[i : i + 18]) for i in range(0, len(words), 18)]
            else:
                parts = [text_part[i : i + 36] for i in range(0, len(text_part), 36)]
        buf = ""
        for p in parts:
            cand_buf = f"{buf} {p}".strip() if buf else p
            if buf and speech_seconds(cand_buf) > _MAX_BEAT_SPEECH_S:
                out_lines.append(f"{spk_prefix}{buf}")
                buf = p
            else:
                buf = cand_buf
        if buf:
            out_lines.append(f"{spk_prefix}{buf}")
    return "\n".join(out_lines)


def _extract_characters(chapters: list[tuple[str, str]], *, cjk: bool) -> tuple[Character, ...]:
    """Extract recurring speakers across chapters with case-insensitive deduplication into locked Character entries."""
    counts: dict[str, int] = {}
    canonical_name: dict[str, str] = {}
    for _, body in chapters:
        for line in body.splitlines():
            if m := _INLINE_SPEAKER_RX.match(line):
                name = m.group(1).strip()
                norm = name.lower()
                if not norm or norm in _NON_SPEAKER_PREFIXES or name in _NON_SPEAKER_PREFIXES:
                    continue
                counts[norm] = counts.get(norm, 0) + 1
                # Prefer Title-case / mixed-case display spelling over ALL-CAPS when both appear
                prev = canonical_name.get(norm)
                if prev is None or (prev.isupper() and not name.isupper()):
                    canonical_name[norm] = name
    voices = ("zh_narrator_warm", "zh_lead_crisp", "zh_support_deep") if cjk else ("af_heart", "am_adam", "bf_emma")
    looks = (
        ("warm matte jacket, consistent natural studio key light, expressive eyes",
         "structured dark coat, crisp rim light, composed posture",
         "minimalist linen shirt, soft window light, steady gaze")
        if not cjk
        else ("暖色霧面外套、穩定自然主光、眼神專注", "深色俐落大衣、清晰輪廓邊光、沉穩神態", "簡約淺色襯衫、柔和窗光、自然神情")
    )
    ordered = [canonical_name[k] for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))][:4]
    out: list[Character] = []
    seen_ids: set[str] = set()
    for idx, name in enumerate(ordered):
        cid = slugify(name, prefix=f"c{idx + 1}")
        if cid in seen_ids:
            cid = f"{cid}-{idx + 1}"
        seen_ids.add(cid)
        out.append(Character(id=cid, name=name, look=looks[idx % len(looks)], voice=voices[idx % len(voices)]))
    return tuple(out)


def compile_novel_to_series(
    manuscript: str | Path,
    out_dir: Path,
    *,
    title: str = "",
    style: str = "anime_cel",
    aspect: str = "9:16",
    max_episodes: int = 5,
    fps: int = 24,
    seed: int = 1,
    voice_provider: str = "",
) -> dict[str, Any]:
    """Compile a long-form manuscript into a verified SeriesBible + ep_01..ep_N/brief.json (all HOLD)."""
    raw = Path(manuscript).read_text(encoding="utf-8") if isinstance(manuscript, Path) else str(manuscript)
    chapters = _split_chapters(raw, max_episodes=max_episodes)
    cjk = is_cjk(raw)
    series_title = title.strip() or (chapters[0][0] if chapters else "Untitled Series")
    characters = _extract_characters(chapters, cjk=cjk)
    char_ids = tuple(c.id for c in characters)
    scene_anchor = (
        "統一全季電影光影、穩定色調與跨集角色一致性"
        if cjk
        else "Consistent series cinema lighting, unified color palette, locked cross-episode character appearance"
    )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    episodes: list[EpisodeSpec] = []
    ep_files: list[str] = []

    for idx, (ep_title, ep_body) in enumerate(chapters, 1):
        cliff = _CLIFFHANGER_ZH if cjk else _CLIFFHANGER_EN
        norm_body = _split_long_lines(ep_body)
        ep_script = norm_body if idx == len(chapters) else f"{norm_body}\n\nNarrator: {cliff}"
        brief: Brief = script_to_brief(
            ep_script,
            title=f"{series_title} EP{idx:02d}: {ep_title}",
            style=style,
            aspect=aspect,
            fps=fps,
            seed=seed + idx * 100,
            voice_provider=voice_provider,
            allow_path_str=False,
        )
        name_to_id = {c.name.lower(): c.id for c in characters}
        ep_vo = brief.voiceover
        shot_speakers: dict[str, list[str]] = {}
        shot_has_unmapped_speaker: set[str] = set()
        if ep_vo is not None:
            new_segs = []
            for seg in ep_vo.segments:
                raw_spk = seg.speaker.strip()
                cid_match = name_to_id.get(raw_spk.lower(), "")
                if cid_match:
                    if seg.shot_id:
                        shot_speakers.setdefault(seg.shot_id, [])
                        if cid_match not in shot_speakers[seg.shot_id]:
                            shot_speakers[seg.shot_id].append(cid_match)
                    new_segs.append(seg.model_copy(update={"speaker": cid_match}))
                else:
                    if raw_spk and seg.shot_id:
                        shot_has_unmapped_speaker.add(seg.shot_id)
                    new_segs.append(seg)
            new_caps = ep_vo.captions
            if new_caps is not None and new_caps.speaker_colors:
                mapped_sc = {name_to_id.get(k.strip().lower(), k): v for k, v in new_caps.speaker_colors.items()}
                new_caps = new_caps.model_copy(update={"speaker_colors": mapped_sc})
            ep_vo = ep_vo.model_copy(update={"segments": tuple(new_segs), "captions": new_caps})

        def _chars_for(
            sid: str | None,
            spk_map: dict[str, list[str]] = shot_speakers,
            unmapped: set[str] = shot_has_unmapped_speaker,
        ) -> tuple[str, ...]:
            if sid and sid in spk_map:
                return tuple(spk_map[sid])
            if sid and sid in unmapped:
                return ()  # Never put wrong character on screen when an explicit unmapped speaker (e.g. Narrator) is speaking
            return char_ids[:1] if char_ids else ()

        updated_hooks = tuple(h.model_copy(update={"characters": _chars_for(h.id)}) for h in brief.hooks)
        updated_shots = tuple(
            s.model_copy(update={"characters": _chars_for(s.id), "continuity_from_prev": (i > 0 and s.start is None)})
            for i, s in enumerate(brief.shots)
        )
        ep_id = f"ep-{idx:02d}"
        ep_brief = brief.model_copy(update={
            "id": ep_id,
            "scene": scene_anchor,
            "characters": characters,
            "hooks": updated_hooks,
            "shots": updated_shots,
            "voiceover": ep_vo,
        })
        ep_dir = out_root / f"ep_{idx:02d}"
        ep_dir.mkdir(parents=True, exist_ok=True)
        brief_path = ep_dir / "brief.json"
        atomic_write_json(brief_path, ep_brief.model_dump(mode="json"))
        ep_files.append(str(brief_path))

        at = 0
        ep_shots: list[ShotSpec] = []
        for s in (ep_brief.hooks[0], *ep_brief.shots):
            n = max(1, round(s.seconds * fps))
            ep_shots.append(ShotSpec(
                id=s.id or f"shot-{len(ep_shots) + 1:02d}",
                first=at, last=at + n - 1,
                backend="canvas2d" if s.engine == "auto" else s.engine,
                scene="series_main", picture=s.picture, cause=s.cause, characters=s.characters, card=s.card,
            ))
            at += n
        episodes.append(EpisodeSpec(
            id=ep_id, title=f"{series_title} EP{idx:02d}: {ep_title}",
            description=ep_brief.meta.description, total_frames=at, shots=tuple(ep_shots),
        ))

    bible = SeriesBible(title=series_title, fps=fps, characters=characters, scenes={"series_main": scene_anchor}, episodes=tuple(episodes))
    bible_path = out_root / "series_bible.json"
    atomic_write_json(bible_path, bible.model_dump(mode="json"))
    return {
        "status": "HOLD",
        "title": series_title,
        "episodes": len(episodes),
        "characters": [c.id for c in characters],
        "series_bible": str(bible_path),
        "briefs": ep_files,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge novel2series", description="Compile a long-form Markdown/novel manuscript into a multi-episode SeriesBible + HOLD briefs.")
    ap.add_argument("manuscript", type=Path, help="Path to Markdown/text novel manuscript")
    ap.add_argument("--out", type=Path, required=True, help="Output directory for series_bible.json and ep_01..ep_N/brief.json")
    ap.add_argument("--title", default="", help="Series title")
    ap.add_argument("--style", default="anime_cel", help="StylePack id")
    ap.add_argument("--aspect", default="9:16", choices=("9:16", "16:9", "1:1"))
    ap.add_argument("--max-episodes", type=int, default=5)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--voice-provider", default="")
    a = ap.parse_args(argv)
    try:
        res = compile_novel_to_series(
            a.manuscript, a.out, title=a.title, style=a.style, aspect=a.aspect,
            max_episodes=a.max_episodes, fps=a.fps, seed=a.seed, voice_provider=a.voice_provider,
        )
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"HOLD: compiled {res['episodes']} episodes ({len(res['characters'])} characters) -> {res['series_bible']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
