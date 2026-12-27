"""Viral same-track multi-style benchmarks and anti-toy-quality visual excellence gates."""
from __future__ import annotations

from reelforge.benchmark.style_benchmarks import (
    STYLE_BENCHMARK_ALIASES,
    STYLE_BENCHMARKS,
    StyleBenchmark,
    StyleThresholds,
    ViralReference,
    benchmark_summary,
    get_style_benchmark,
    list_all_references,
    list_style_benchmarks,
)
from reelforge.benchmark.visual_excellence import (
    EXCELLENCE_PASS_SCORE,
    AxisResult,
    ExcellenceReport,
    evaluate_visual_excellence,
)

__all__ = [
    "AxisResult",
    "EXCELLENCE_PASS_SCORE",
    "ExcellenceReport",
    "STYLE_BENCHMARKS",
    "STYLE_BENCHMARK_ALIASES",
    "StyleBenchmark",
    "StyleThresholds",
    "ViralReference",
    "benchmark_summary",
    "evaluate_visual_excellence",
    "get_style_benchmark",
    "list_all_references",
    "list_style_benchmarks",
]
