"""ReelForge v6.3.0 Module (d): 5-Dimension Pure-CPU Anti-AI-Slop Hard Gate & benchmark-style integration tests."""
from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np

from reelforge import cli
from reelforge.benchmark import evaluate_visual_excellence
from reelforge.qa.anti_slop import audit_anti_slop


def _make_purple_neon_slop_frames(n: int = 4) -> list[np.ndarray]:
    h, w = 480, 270
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames: list[np.ndarray] = []
    for _ in range(n):
        # Smooth purple-to-electric-blue AI slop gradient with stacked pill boxes
        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[:, :, 0] = np.clip(115 + (yy / h) * 35, 110, 155).astype(np.uint8)
        hsv[:, :, 1] = 220
        hsv[:, :, 2] = 210
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        for k in range(7):
            y0 = 40 + k * 54
            cv2.rectangle(bgr, (24, y0), (246, y0 + 34), (250, 250, 250), 2)
        frames.append(bgr)
    return frames


def _make_clean_cinema_frames(n: int = 4) -> list[np.ndarray]:
    h, w = 480, 270
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames: list[np.ndarray] = []
    for i in range(n):
        xn = xx / float(w)
        yn = yy / float(h)
        cx = 0.25 + 0.16 * i
        cy = 0.30 + 0.08 * i
        spot = np.clip(1.0 - np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2) * 1.5, 0.0, 1.0) ** 1.5
        img = np.zeros((h, w, 3), dtype=np.float32)
        # Warm amber & dark charcoal studio palette (zero purple neon slop)
        img[:, :, 0] = 16 * (1.0 - spot) + 76 * spot
        img[:, :, 1] = 20 * (1.0 - spot) + 178 * spot
        img[:, :, 2] = 28 * (1.0 - spot) + 242 * spot
        fr = np.clip(img, 0, 255).astype(np.uint8)
        shift = int(round(math.sin(i * 1.1) * 36))
        cv2.circle(fr, (w // 2 + shift, int(h * 0.36)), 64, (42, 118, 224), -1)
        cv2.circle(fr, (w // 2 + shift, int(h * 0.36)), 64, (248, 244, 236), 3)
        for k in range(16):
            px = 28 + ((k * 31 + i * 19) % 200)
            py = 36 + ((k * 23 + i * 17) % 190)
            cv2.line(fr, (px, py), (px + 12, py + 6), (250, 246, 238), 2)
        frames.append(fr)
    return frames


def test_anti_slop_catches_neon_gradient_cliche_emoji_and_passes_clean_craft(tmp_path: Path, capsys):
    slop_frames = _make_purple_neon_slop_frames()
    slop_texts = [
        "In today's fast-paced world, unlock the secret! 🚀🔥✨💡",
        "本產品嚴選頂級 revolutionary solution seamless experience",
    ]
    rep_bad = audit_anti_slop(images=slop_frames, texts=slop_texts)
    assert rep_bad.verdict == "FAIL_AI_SLOP"
    assert "AI_SLOP_PURPLE_NEON_GRADIENT" in rep_bad.hard_defects
    assert "AI_SLOP_COPY_CLICHE_OR_EMOJI" in rep_bad.hard_defects
    assert "AI_SLOP_CARD_CLUTTER" in rep_bad.hard_defects
    assert rep_bad.forecast["status"] == "UNVERIFIED"

    clean_frames = _make_clean_cinema_frames()
    rep_good = audit_anti_slop(images=clean_frames, texts=["Three PM black coffee ritual", "Clean sunlit table"])
    assert rep_good.verdict == "PASS", rep_good.to_dict()
    assert rep_good.score >= 85.0 and rep_good.hard_defects == ()

    # Cross-project history monotony check
    hist_dir = tmp_path / "hist"
    hist_dir.mkdir()
    (hist_dir / "prev.json").write_text(json.dumps(rep_good.to_dict()), encoding="utf-8")
    rep_mono = audit_anti_slop(images=clean_frames, history_dir=hist_dir)
    assert "TEMPLATE_MONOTONY_WARN" in rep_mono.warnings

    # Integrated benchmark-style --with-anti-slop blocks high-craft visuals paired with AI-slop copy
    rep_bench_slop = evaluate_visual_excellence(
        clean_frames,
        "luxury_editorial",
        with_anti_slop=True,
        texts=slop_texts,
    )
    assert rep_bench_slop.verdict == "FAIL_TOY_QUALITY"
    assert "AI_SLOP_COPY_CLICHE_OR_EMOJI" in rep_bench_slop.hard_defects

    # Regression: score-only FAIL_AI_SLOP (e.g. 10 ALL-CAPS shouting lines with hard_defects==()) must ALSO block PASS_EXCELLENCE
    caps_lines = [f"BUY THIS AMAZING PRODUCT LINE {i:02d} NOW" for i in range(10)]
    rep_caps_slop = audit_anti_slop(images=clean_frames, texts=caps_lines)
    assert rep_caps_slop.verdict == "FAIL_AI_SLOP" and rep_caps_slop.hard_defects == ()
    rep_bench_caps = evaluate_visual_excellence(
        clean_frames,
        "luxury_editorial",
        with_anti_slop=True,
        texts=caps_lines,
    )
    assert rep_bench_caps.verdict == "FAIL_TOY_QUALITY"
    assert "AI_SLOP_SCORE_BELOW_80" in rep_bench_caps.hard_defects

    # CLI check
    assert cli.main(["anti-slop", "--text", "In today's fast-paced world 🚀🔥✨", "--json"]) == 2
    cli_bad = json.loads(capsys.readouterr().out)
    assert cli_bad["verdict"] == "FAIL_AI_SLOP"
