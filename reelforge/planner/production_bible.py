"""5-Piece Production Bible Generator (`reelforge produce-bible`) with custom `--viral-corpus` benchmarking.

  reelforge produce-bible --topic "Precision Espresso Extraction" --style luxury_editorial --seconds 24 --out out/bible [--viral-corpus corpus.json] [--silent-luxury] [--json]

Generates a reproducible, HOLD-locked 5-piece production package + autopilot-ready `brief.json`:
  1. `01_SCREENPLAY.md`            - 3-act / 5-beat narrative arc, visual tone, zero AI cliches
  2. `02_SCRIPT.md`                - beat-locked voice/silent editorial pacing, <=7-word cards, audio dBFS targets
  3. `03_STORYBOARD.json` + `.md`  - frame-accurate shot table, camera grammar, physical cause, anti-repeat clusters
  4. `04_BLENDER_STAGE.json`       - BlenderStageSpec with BLACKMAN_HARRIS filter_width=1.0 & Khronos PBR Neutral
  5. `05_VIRAL_BENCHMARK_AUDIT.json` - benchmark alignment against built-in 7-track 30-ref registry or `--viral-corpus` (forecast: UNVERIFIED)
  + `brief.json`                   - executable Brief passing `lint_brief()` and `autopilot --draft` offline on CPU
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from reelforge.backends.base import Strict
from reelforge.backends.blender_stage import BlenderRenderPolicy, BlenderStageSpec
from reelforge.benchmark.style_benchmarks import get_style_benchmark
from reelforge.styles import get_style
from reelforge.styles_matrix import STYLE_MATRIX_100, resolve_style_matrix

_ASPECT_DIMS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}


class ViralCorpusEntry(Strict):
    """One numeric benchmark reference inside a user-supplied local `--viral-corpus`."""

    ref_id: str = Field(min_length=1)
    track: str = Field(min_length=1)
    asl_s: float = Field(gt=0.0, le=30.0)
    hook_motion_s: float = Field(ge=0.0, le=3.0)
    text_free_ratio: float = Field(ge=0.0, le=1.0)
    distinct_transitions: int = Field(ge=0, le=12)
    notes: str = ""


def load_viral_corpus(path: Path) -> list[ViralCorpusEntry]:
    """Load custom numeric viral corpus entries from a JSON file or directory of JSON files."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"viral corpus path not found: {p}")
    raw_items: list[dict[str, Any]] = []
    if p.is_file():
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, list):
            raw_items.extend(data)
        elif isinstance(data, dict) and isinstance(data.get("entries"), list):
            raw_items.extend(data["entries"])
        else:
            raise ValueError("viral corpus JSON must be a list of entries or {'entries': [...]}")
    elif p.is_dir():
        for jf in sorted(p.glob("*.json")):
            data = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(data, list):
                raw_items.extend(data)
            elif isinstance(data, dict) and isinstance(data.get("entries"), list):
                raw_items.extend(data["entries"])
            elif isinstance(data, dict):
                raw_items.append(data)
    if not raw_items:
        raise ValueError(f"viral corpus contains zero entries: {p}")
    return [ViralCorpusEntry.model_validate(item) for item in raw_items]


def _safe_ascii_id(topic: str, fallback: str = "reelforge_bible") -> str:
    slug = re.sub(r"[^a-zA-Z0-9_]+", "_", topic.strip().lower()).strip("_")[:36]
    if not slug or not slug[0].isalpha():
        digest = hashlib.sha256(topic.encode("utf-8")).hexdigest()[:8]
        return f"{fallback}_{digest}"
    return slug


def _resolve_style_bundle(style: str) -> tuple[str, str, str]:
    """Return (resolved_style_id, canonical_style_pack_id, benchmark_track_id)."""
    key = style.strip().lower().replace("-", "_")
    if "+" in key or key in STYLE_MATRIX_100:
        ms = resolve_style_matrix(key)
        return ms.id, ms.base_pack_id, ms.benchmark_style_id
    try:
        b = get_style_benchmark(key)
        pack_map = {
            "luxury_editorial": "commercial_ad",
            "hyper_asmr_bev_food": "commercial_ad",
            "product_cinema_fooh": "product_cinema_3d",
            "anime_cinematic_cm": "anime_cel",
            "hd2d_pixel_diorama": "hi_bit_pixel",
            "kinetic_explainer": "vox_documentary",
            "silent_hook_twist": "blockbuster",
        }
        return b.style_id, pack_map.get(b.style_id, "commercial_ad"), b.style_id
    except ValueError:
        pack = get_style(key)
        bench_map = {
            "commercial_ad": "luxury_editorial",
            "product_cinema_3d": "product_cinema_fooh",
            "anime_cel": "anime_cinematic_cm",
            "hi_bit_pixel": "hd2d_pixel_diorama",
            "vox_documentary": "kinetic_explainer",
            "motion_2d": "kinetic_explainer",
            "blockbuster": "silent_hook_twist",
        }
        return pack.id, pack.id, bench_map.get(pack.id, "luxury_editorial")


def produce_bible(
    *,
    topic: str,
    style: str = "luxury_editorial",
    seconds: float = 24.0,
    aspect: Literal["9:16", "16:9", "1:1"] = "9:16",
    out_dir: Path,
    taste: Path | None = None,
    viral_corpus: Path | None = None,
    silent_luxury: bool = False,
) -> dict[str, Any]:
    """Generate a complete 5-piece Production Bible + autopilot-ready brief.json (strictly HOLD)."""
    if not topic or not topic.strip():
        raise ValueError("topic must be non-empty")
    if aspect not in _ASPECT_DIMS:
        raise ValueError(f"unsupported aspect {aspect!r}; choose 9:16, 16:9, or 1:1")

    total_s = max(12.0, min(60.0, float(seconds)))
    fps = 24
    w, h = _ASPECT_DIMS[aspect]
    resolved_id, pack_id, bench_id = _resolve_style_bundle(style)
    bench = get_style_benchmark(bench_id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean_topic = topic.strip()
    project_id = _safe_ascii_id(clean_topic)

    # Target structural metrics: default from 7-track benchmark or overridden by custom --viral-corpus
    corpus_entries: list[ViralCorpusEntry] = []
    target_asl = round(sum(bench.thresholds.asl_range_s) * 0.5, 2)
    target_hook_s = bench.thresholds.first_motion_s
    target_text_free = max(0.55 if silent_luxury else bench.thresholds.min_text_free_ratio, 0.45)
    target_transitions = bench.thresholds.min_distinct_transitions

    if viral_corpus is not None:
        corpus_entries = load_viral_corpus(viral_corpus)
        target_asl = round(sum(e.asl_s for e in corpus_entries) / len(corpus_entries), 2)
        target_hook_s = round(min(e.hook_motion_s for e in corpus_entries), 3)
        target_text_free = round(sum(e.text_free_ratio for e in corpus_entries) / len(corpus_entries), 3)
        target_transitions = max(1, int(round(sum(e.distinct_transitions for e in corpus_entries) / len(corpus_entries))))

    # Build a crisp 6-beat anti-repetition visual storyboard (each beat owns a distinct subject cluster)
    beat_defs = [
        (
            "S01", "Act 1: Sensory Hook", "macro_impact", "direct physical fluid or light motion at t=0.05s", "cut", "canvas2d",
            f"Macro liquid splash with crisp specular droplets and directional key light for {clean_topic}",
            "gravity and surface tension drive immediate opening splash", True,
        ),
        (
            "S02", "Act 1: Contrast Escalation", "environment_wide", "relatable real-world context contrast in natural daylight", "whip", "canvas2d",
            f"Sunlit architectural desk environment with natural shadows framing {clean_topic}",
            "camera glides smoothly across tabletop depth", False,
        ),
        (
            "S03", "Act 2: Tactile Craft Proof", "pov_tactile", "close-up physical interaction proving real texture and detail", "luma_wipe", "canvas2d",
            f"Tactile glass vessel close-up showing crisp surface geometry and refraction for {clean_topic}",
            "hand motion triggers crisp physical contact", True,
        ),
        (
            "S04", "Act 2: Reaction & Breathing", "human_lifestyle", "unhurried natural reaction shot with generous negative space", "cut", "canvas2d",
            f"Calm sunlit lifestyle portrait with generous breathing headroom inspired by {clean_topic}",
            "natural gentle camera drift and light flare", False,
        ),
        (
            "S05", "Act 3: Hero 3D Reveal", "blender_hero_3d", "dark studio 3D reveal anchored by Khronos PBR Neutral lighting", "dip_dark", "blender_stage",
            f"Obsidian studio pedestal with sculpted rim lighting revealing {clean_topic}",
            "precision orbital camera push on hero silhouette", False,
        ),
        (
            "S06", "Act 3: Resolve & Loop", "brand_resolve", "clean brand signature hold looping seamlessly to frame 0", "match_zoom", "canvas2d",
            f"Minimalist silhouette centerpiece in clean breathing vignette closing {clean_topic}",
            "subtle orbital settle aligned with opening frame", True,
        ),
    ]

    # Distribute durations non-uniformly so rhythm CV >= 0.25 (zero METRONOME_PACING) while keeping S05 3D <= 30%
    weights = [0.10, 0.15, 0.24, 0.13, 0.14, 0.24]
    raw_durs = [round(total_s * wt, 2) for wt in weights]
    raw_durs[-1] = round(total_s - sum(raw_durs[:-1]), 2)
    enter_map = {
        "cut": "cut",
        "whip": "whip_zoom",
        "luma_wipe": "spotlight_focus",
        "dip_dark": "dip",
        "match_zoom": "punch",
    }

    shots_sb: list[dict[str, Any]] = []
    cursor_f = 0
    for idx, (sid, act, cluster, intent, trans, route, picture, cause, has_card) in enumerate(beat_defs):
        dur_s = max(1.5, raw_durs[idx])
        n_f = int(round(dur_s * fps))
        card_text = ""
        if has_card:
            if idx == 0:
                card_text = clean_topic[:18]
            elif idx == 2:
                card_text = "Craft in every detail"
            elif idx == 5:
                card_text = clean_topic[:18]
        shots_sb.append({
            "shot_id": sid,
            "act": act,
            "subject_cluster": cluster,
            "start_frame": cursor_f,
            "end_frame": cursor_f + n_f - 1,
            "duration_s": round(n_f / float(fps), 3),
            "frames": n_f,
            "transition_in": trans,
            "route": route,
            "intent": intent,
            "picture": picture,
            "cause": cause,
            "card": card_text,
            "camera": "moving",
        })
        cursor_f += n_f

    blender_spec = BlenderStageSpec(
        stage_id=f"{project_id}_hero3d",
        pipeline="product_cinema",
        mode="dry_run_bundle",
        width=w,
        height=h,
        fps=fps,
        frames=shots_sb[4]["frames"],
        render_policy=BlenderRenderPolicy(
            engine="CYCLES",
            samples=128,
            pixel_filter_type="BLACKMAN_HARRIS",
            filter_width=1.0,
            view_transform="Khronos PBR Neutral",
        ),
    )

    # 1. 01_SCREENPLAY.md
    screenplay_md = "\n".join([
        f"# 01 Screenplay: {clean_topic} (HOLD)",
        "",
        f"- **Project ID**: `{project_id}`",
        f"- **Style**: `{resolved_id}` (base StylePack: `{pack_id}`, benchmark track: `{bench_id}`)",
        f"- **Format**: `{aspect}` (`{w}x{h}` @ `{fps}fps`, target `{total_s:.1f}s`)",
        f"- **Mode**: `{'Silent Editorial Luxury (0 TTS)' if silent_luxury else 'Minimal Kinetic Visual Storytelling'}`",
        "",
        "## Narrative Arc (Zero AI Cliches)",
        "- **Act 1 (Hook & Contrast)**: Open at `t=0.05s` on physical motion with zero logo preamble; establish crisp real-world contrast.",
        "- **Act 2 (Tactile Proof & Breathing)**: Prove real material craft up close, then hold a text-free breathing beat for trust.",
        "- **Act 3 (3D Hero Reveal & Loop)**: Dip briefly into obsidian dark lighting, reveal the crisp hero subject, and loop cleanly to frame 0.",
        "",
    ])

    # 2. 02_SCRIPT.md
    script_lines = [
        f"# 02 Script & Audio Sheet: {clean_topic} (HOLD)",
        "",
        f"- **Audio Mastering Target**: `{bench.audio_profile['lufs_target']} LUFS` / `<= {bench.audio_profile['true_peak_max_dbtp']} dBTP`",
        f"- **Opening Hit**: Sub-bass transient at `t={bench.audio_profile['sub_bass_hook_s']}s`",
        f"- **Foley Focus**: {bench.audio_profile['foley_focus']}",
        f"- **Text-Free Breathing Target**: `>= {target_text_free * 100:.0f}%`",
        "",
        "| Shot | Time (s) | Card (<=7 words) | Audio / Foley Cue |",
        "|---|---:|---|---|",
    ]
    for s in shots_sb:
        cue = "Sub-bass + crisp physical impact" if s["shot_id"] == "S01" else ("Restrained real-material foley" if s["shot_id"] == "S03" else "Beat-locked subtle BGM bed")
        script_lines.append(f"| `{s['shot_id']}` | {s['duration_s']} | {s['card'] or '(text-free breathing)'} | {cue} |")
    script_md = "\n".join(script_lines) + "\n"

    # 3. 03_STORYBOARD.json & 03_STORYBOARD.md
    sb_json = {
        "schema": "reelforge.production_bible.storyboard.v1",
        "status": "HOLD",
        "project_id": project_id,
        "topic": clean_topic,
        "style": resolved_id,
        "aspect": aspect,
        "width": w,
        "height": h,
        "fps": fps,
        "total_frames": cursor_f,
        "blender_3d_ratio": round(shots_sb[4]["frames"] / float(max(1, cursor_f)), 3),
        "shots": shots_sb,
    }
    sb_md_lines = [
        f"# 03 Storyboard: {clean_topic} (HOLD)",
        "",
        f"- **Total Frames**: `{cursor_f}` ({cursor_f / fps:.2f}s @ {fps}fps) | **Blender 3D Share**: `{sb_json['blender_3d_ratio']*100:.1f}% (<= 30%)`",
        "",
        "| Shot | Act | Frames | Dur(s) | Route | Trans In | Subject Cluster | Picture | Physical Cause |",
        "|---|---|---:|---:|---|---|---|---|---|",
    ]
    for s in shots_sb:
        sb_md_lines.append(
            f"| `{s['shot_id']}` | {s['act']} | {s['frames']} | {s['duration_s']} | `{s['route']}` | `{s['transition_in']}` | "
            f"`{s['subject_cluster']}` | {s['picture']} | {s['cause']} |"
        )
    sb_md = "\n".join(sb_md_lines) + "\n"

    # 4. 04_BLENDER_STAGE.json
    blender_obj = {
        "schema": "reelforge.production_bible.blender_stage.v1",
        "status": "HOLD",
        "approve_spend": False,
        "shot_id": "S05",
        "blender_3d_ratio_max": 0.30,
        "stage_spec": blender_spec.model_dump(mode="json"),
    }

    # 5. 05_VIRAL_BENCHMARK_AUDIT.json
    audit_obj = {
        "schema": "reelforge.production_bible.viral_audit.v1",
        "status": "HOLD",
        "benchmark_style_id": bench_id,
        "corpus_source": str(viral_corpus) if viral_corpus else "builtin_7_track_30_refs",
        "custom_corpus_count": len(corpus_entries),
        "reference_ids": [e.ref_id for e in corpus_entries] if corpus_entries else [r.ref_id for r in bench.references],
        "targets": {
            "target_asl_s": target_asl,
            "target_first_motion_s": target_hook_s,
            "target_min_text_free_ratio": target_text_free,
            "target_min_distinct_transitions": target_transitions,
            "min_excellence_score": bench.thresholds.min_excellence_score,
        },
        "planned_metrics": {
            "planned_median_asl_s": round(sorted(s["duration_s"] for s in shots_sb)[len(shots_sb) // 2], 2),
            "planned_text_free_ratio": round(sum(s["frames"] for s in shots_sb if not s["card"]) / float(max(1, cursor_f)), 3),
            "planned_blender_3d_ratio": sb_json["blender_3d_ratio"],
            "unique_subject_clusters": len({s["subject_cluster"] for s in shots_sb}),
        },
        "forecast": {
            "status": "UNVERIFIED",
            "note": "Production Bible targets structural excellence >= 85; actual views and conversion require live A/B testing.",
        },
    }

    # Executable Brief (passes lint_brief + autopilot --draft offline on CPU)
    hook_a = shots_sb[0]
    brief_obj: dict[str, Any] = {
        "id": project_id,
        "intended_use": "noncommercial",
        "width": w,
        "height": h,
        "fps": fps,
        "style": pack_id,
        "hooks": [
            {
                "id": "hook_a",
                "kind": "fx",
                "engine": "canvas2d",
                "seconds": hook_a["duration_s"],
                "picture": hook_a["picture"],
                "cause": hook_a["cause"],
                "card": hook_a["card"],
                "card_style": "clean_shadow" if silent_luxury else "edge_band",
                "enter": enter_map.get(hook_a["transition_in"], "cut"),
                "camera": "moving",
                "params": {"mode": "flat_infographic"},
            }
        ],
        "shots": [
            {
                "id": s["shot_id"].lower(),
                "kind": "fx",
                "engine": "canvas2d",
                "seconds": s["duration_s"],
                "picture": s["picture"],
                "cause": s["cause"],
                "card": s["card"],
                "card_style": "clean_shadow" if silent_luxury else "edge_band",
                "enter": enter_map.get(s["transition_in"], "cut"),
                "camera": "moving",
                "params": {"mode": "flat_infographic"},
            }
            for idx, s in enumerate(shots_sb[1:])
        ],
        "meta": {
            "title": clean_topic,
            "description": f"{clean_topic} visual showcase (HOLD).",
            "tags": ["reelforge", resolved_id],
            "cover_s": 0.5,
            "made_with_ai": False,
        },
        "suite": "general_creative",
        "budget_credits": 0,
        "platforms": ["youtube_shorts", "tiktok"],
    }
    if taste is not None and Path(taste).is_file():
        brief_obj["taste_profile"] = str(taste)

    files_written: dict[str, str] = {}
    payloads: list[tuple[str, bytes]] = [
        ("01_SCREENPLAY.md", screenplay_md.encode("utf-8")),
        ("02_SCRIPT.md", script_md.encode("utf-8")),
        ("03_STORYBOARD.json", (json.dumps(sb_json, ensure_ascii=False, indent=2) + "\n").encode("utf-8")),
        ("03_STORYBOARD.md", sb_md.encode("utf-8")),
        ("04_BLENDER_STAGE.json", (json.dumps(blender_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")),
        ("05_VIRAL_BENCHMARK_AUDIT.json", (json.dumps(audit_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")),
        ("brief.json", (json.dumps(brief_obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")),
    ]
    for fname, raw in payloads:
        fp = out / fname
        fp.write_bytes(raw)
        files_written[fname] = hashlib.sha256(raw).hexdigest()

    return {
        "schema": "reelforge.production_bible.manifest.v1",
        "status": "HOLD",
        "project_id": project_id,
        "topic": clean_topic,
        "style": resolved_id,
        "base_pack_id": pack_id,
        "benchmark_style_id": bench_id,
        "out_dir": str(out),
        "files": files_written,
        "forecast": audit_obj["forecast"],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge produce-bible", description="Generate a complete 5-piece Production Bible + autopilot-ready brief.json (HOLD).")
    ap.add_argument("--topic", required=True, help="film subject or product concept")
    ap.add_argument("--style", default="luxury_editorial", help="100-style matrix id, benchmark id, or StylePack id")
    ap.add_argument("--seconds", type=float, default=24.0, help="target runtime in seconds")
    ap.add_argument("--aspect", choices=("9:16", "16:9", "1:1"), default="9:16")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--taste", type=Path, default=None, help="optional TasteProfile YAML/JSON")
    ap.add_argument("--viral-corpus", type=Path, default=None, help="optional local JSON/dir of ViralCorpusEntry references")
    ap.add_argument("--silent-luxury", action="store_true", help="enforce silent editorial luxury cadence")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    try:
        res = produce_bible(
            topic=args.topic,
            style=args.style,
            seconds=args.seconds,
            aspect=args.aspect,
            out_dir=args.out,
            taste=args.taste,
            viral_corpus=args.viral_corpus,
            silent_luxury=args.silent_luxury,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
