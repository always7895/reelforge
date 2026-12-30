"""ReelForge v6.3.0 Module (a): 100-Style Composable Visual Grammar Matrix tests."""
from __future__ import annotations

import json
import re
from collections import Counter

import pytest

import reelforge
from reelforge import cli, styles, styles_matrix
from reelforge.benchmark import STYLE_BENCHMARKS
from reelforge.qa.enforced_rules import lint_prompt

_SAFE_ID_RX = re.compile(r"^[a-z0-9_]+$")


def test_100_styles_registry_categories_tiers_and_mappings():
    assert reelforge.__version__ == "7.1.0"
    all_specs = styles_matrix.list_style_matrix()
    assert len(all_specs) == 100
    assert len(styles_matrix.STYLE_MATRIX_CATEGORIES) == 10

    cat_counts = Counter(s.category for s in all_specs)
    assert len(cat_counts) == 10
    assert all(cnt == 10 for cnt in cat_counts.values())

    ids = [s.id for s in all_specs]
    assert len(set(ids)) == 100
    for spec in all_specs:
        assert _SAFE_ID_RX.match(spec.id), spec.id
        assert spec.base_pack_id in styles.STYLE_PACKS, spec
        assert spec.benchmark_style_id in STYLE_BENCHMARKS, spec
        assert spec.honesty_tier in {"native_cpu", "asset_driven_cpu", "animatic_preview", "cloud_recommended"}
        assert lint_prompt(f"{spec.title} {spec.surface_material}")["verdict"] == "PASS"

    # Dedicated categories covering papercraft, 3DGS, UI Shotcraft, and Manim
    assert len(styles_matrix.list_style_matrix(category="03_papercraft_tactile")) == 10
    assert len(styles_matrix.list_style_matrix(category="04_spatial_3dgs_cgi")) == 10
    assert len(styles_matrix.list_style_matrix(category="05_product_ui_shotcraft")) == 10
    assert len(styles_matrix.list_style_matrix(category="08_data_science_math")) == 10


def test_compose_styles_immutability_and_cli(capsys):
    orig = styles_matrix.resolve_style_matrix("papercraft_popup")
    composed = styles_matrix.resolve_style_matrix("papercraft_popup+editorial_warm")
    assert composed.id == "papercraft_popup+editorial_warm"
    assert composed.motion_archetype == "editorial"
    assert composed.palette_tokens["accent"] == "#D6B46C"
    # Registry entry remains immutable
    assert styles_matrix.STYLE_MATRIX_100["papercraft_popup"] == orig
    assert orig.motion_archetype == "bouncy"

    with pytest.raises(ValueError, match="unknown composition modifier"):
        styles_matrix.resolve_style_matrix("papercraft_popup+nonexistent_mod")

    assert cli.main(["styles", "--matrix", "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["total_styles"] == 100

    assert cli.main(["styles-matrix", "--compose", "spatial_3dgs_flythrough+silent_luxury", "--json"]) == 0
    comp_out = json.loads(capsys.readouterr().out)
    assert comp_out["id"] == "spatial_3dgs_flythrough+silent_luxury"
    assert comp_out["typography_profile"]["text_free_target"] == 0.60
