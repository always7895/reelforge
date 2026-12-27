"""ReelForge v6.3.0 Module (f): 5-Piece Production Bible Generator, --viral-corpus & autopilot --bible-dir tests."""
from __future__ import annotations

import json
from pathlib import Path

from reelforge import cli
from reelforge.planner.production_bible import produce_bible
from reelforge.qa.enforced_rules import lint_brief, lint_docs_and_skills

ROOT = Path(__file__).resolve().parents[1]


def test_produce_bible_5piece_custom_corpus_lint_and_autopilot_draft(tmp_path: Path, capsys):
    corpus_path = tmp_path / "corpus.json"
    corpus_path.write_text(
        json.dumps([
            {"ref_id": "custom_01", "track": "luxury_editorial", "asl_s": 2.4, "hook_motion_s": 0.15, "text_free_ratio": 0.64, "distinct_transitions": 4},
            {"ref_id": "custom_02", "track": "luxury_editorial", "asl_s": 2.8, "hook_motion_s": 0.20, "text_free_ratio": 0.60, "distinct_transitions": 3},
        ]),
        encoding="utf-8",
    )

    bible_dir = tmp_path / "bible_out"
    manifest = produce_bible(
        topic="Precision Espresso Extraction",
        style="papercraft_popup+editorial_warm",
        seconds=18.0,
        aspect="9:16",
        out_dir=bible_dir,
        viral_corpus=corpus_path,
        silent_luxury=True,
    )
    assert manifest["status"] == "HOLD"
    assert manifest["forecast"]["status"] == "UNVERIFIED"
    expected_files = (
        "01_SCREENPLAY.md",
        "02_SCRIPT.md",
        "03_STORYBOARD.json",
        "03_STORYBOARD.md",
        "04_BLENDER_STAGE.json",
        "05_VIRAL_BENCHMARK_AUDIT.json",
        "brief.json",
    )
    for fname in expected_files:
        fp = bible_dir / fname
        assert fp.is_file() and fp.stat().st_size > 20

    # Custom viral corpus overrides target ASL & text_free_ratio cleanly
    audit = json.loads((bible_dir / "05_VIRAL_BENCHMARK_AUDIT.json").read_text(encoding="utf-8"))
    assert audit["custom_corpus_count"] == 2
    assert audit["targets"]["target_asl_s"] == 2.6
    assert audit["targets"]["target_first_motion_s"] == 0.15
    assert audit["targets"]["target_min_text_free_ratio"] == 0.62
    assert audit["forecast"]["status"] == "UNVERIFIED"

    # Blender stage uses anti-blur defaults & <= 30% share
    bstage = json.loads((bible_dir / "04_BLENDER_STAGE.json").read_text(encoding="utf-8"))
    assert bstage["stage_spec"]["render_policy"]["pixel_filter_type"] == "BLACKMAN_HARRIS"
    assert bstage["stage_spec"]["render_policy"]["filter_width"] == 1.0
    assert bstage["stage_spec"]["render_policy"]["view_transform"] == "Khronos PBR Neutral"

    # Generated brief passes lint_brief(), rhythm gate (zero METRONOME_PACING, varied enter), and autopilot --draft
    lb = lint_brief(bible_dir / "brief.json")
    assert lb["verdict"] == "PASS", lb
    assert cli.main(["rhythm", "--brief", str(bible_dir / "brief.json")]) == 0
    rhy = json.loads(capsys.readouterr().out)
    assert rhy["verdict"] == "PASS" and not any("METRONOME_PACING" in w for w in rhy.get("warnings", [])), rhy
    assert rhy["rhythm_cv"] >= 0.18
    brief_loaded = json.loads((bible_dir / "brief.json").read_text(encoding="utf-8"))
    assert len({s["enter"] for s in brief_loaded["shots"]}) >= 3

    film_out = tmp_path / "autopilot_draft"
    rc = cli.main(["autopilot", "--bible-dir", str(bible_dir), "--out", str(film_out), "--draft"])
    assert rc == 0
    assert (film_out / "draft_A.mp4").is_file()
    capsys.readouterr()

    # CLI produce-bible smoke & 5-skill byte budget check (<= 3,150 B <= 3,200 B)
    cli_bible = tmp_path / "cli_bible"
    assert cli.main(["produce-bible", "--topic", "Sunlit Pour Ritual", "--style", "luxury_editorial", "--out", str(cli_bible), "--json"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["status"] == "HOLD" and "brief.json" in cli_out["files"]

    hyg = lint_docs_and_skills(ROOT, max_skill_bytes=3200, max_skill_lines=40)
    assert hyg["verdict"] == "PASS", hyg
    assert hyg["total_skill_bytes"] <= 3150
