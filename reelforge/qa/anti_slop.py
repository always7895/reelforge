"""Systematic Anti-AI-Slop aesthetic gate (100% pure CPU OpenCV/NumPy/Regex, zero LLM calls).

  reelforge anti-slop --video FILM.mp4 [--timeline T.json] [--style ID] [--history-dir DIR] [--strict] [--json]

Clean-Room algorithmic checks across 5 anti-slop dimensions:
  1. slop_gradient_blob          - catches cheap purple/magenta/cyan neon smooth blobs & glow haze
  2. mechanical_symmetry_slideshow - catches rigid mirror symmetry & PPT-like stagnant cuts
  3. copy_slop_audit             - catches AI cliche openers, catalog-spec drone, emoji spam, ALL-CAPS hype
  4. clutter_badge_overload      - catches excessive pill-badge/card rectangles crowding negative space
  5. cross_project_diversity     - optional history fingerprint check preventing cross-film template monotony
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from reelforge.qa.enforced_rules import find_ai_cliches

_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
_EMOJI_RX = re.compile(r"[\U0001F300-\U0001FAFF\u2600-\u27BF]")
_CATALOG_DRONE_TERMS = (
    "本產品",
    "嚴選頂級",
    "每顆含",
    "成分標示",
    "全網最低",
    "點擊下方連結購買",
    "revolutionary solution",
    "cutting-edge technology",
    "seamless experience",
    "elevate your workflow",
    "next-generation platform",
)
_ALL_CAPS_LINE_RX = re.compile(r"^[A-Z0-9\s!?.,:/-]{16,}$")


@dataclass(frozen=True)
class AntiSlopReport:
    """Structured result of the 5-dimension anti-AI-slop audit."""

    verdict: Literal["PASS", "WARN", "FAIL_AI_SLOP"]
    score: float
    checks: dict[str, dict[str, Any]]
    hard_defects: tuple[str, ...]
    warnings: tuple[str, ...]
    fixes: tuple[dict[str, str], ...]
    forecast: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "score": round(self.score, 2),
            "checks": dict(self.checks),
            "hard_defects": list(self.hard_defects),
            "warnings": list(self.warnings),
            "fixes": [dict(f) for f in self.fixes],
            "forecast": dict(self.forecast),
        }


def _resize_work(frame_bgr: np.ndarray, target_w: int = 320) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w <= 0 or h <= 0:
        raise ValueError("empty frame")
    if w == target_w:
        return frame_bgr
    nh = max(16, int(round(h * (target_w / float(w)))))
    return cv2.resize(frame_bgr, (target_w, nh), interpolation=cv2.INTER_AREA if target_w < w else cv2.INTER_LINEAR)


def _load_frames(video: Path | None, images: Path | Sequence[np.ndarray] | None, max_samples: int = 24) -> list[np.ndarray]:
    frames: list[np.ndarray] = []
    if video is not None:
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise ValueError(f"cannot open video: {video}")
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            stride = max(1, total // max_samples) if total > max_samples * 2 else 1
            idx = 0
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                if idx % stride == 0:
                    frames.append(_resize_work(fr))
                idx += 1
        finally:
            cap.release()
        if len(frames) > max_samples:
            picks = np.linspace(0, len(frames) - 1, max_samples, dtype=int)
            frames = [frames[i] for i in picks]
        return frames

    if images is not None:
        if isinstance(images, Path):
            if images.is_dir():
                for p in sorted(images.iterdir()):
                    if p.is_file() and p.suffix.lower() in _IMAGE_EXTS:
                        im = cv2.imread(str(p), cv2.IMREAD_COLOR)
                        if im is not None:
                            frames.append(_resize_work(im))
            else:
                im = cv2.imread(str(images), cv2.IMREAD_COLOR)
                if im is not None:
                    frames.append(_resize_work(im))
        else:
            for item in images:
                arr = cv2.cvtColor(item, cv2.COLOR_GRAY2BGR) if item.ndim == 2 else item
                frames.append(_resize_work(arr))
    return frames


def _check_gradient_blob(frames: list[np.ndarray]) -> tuple[dict[str, Any], float, list[str], list[dict[str, str]]]:
    if not frames:
        return {"skipped": True}, 100.0, [], []
    neon_ratios: list[float] = []
    smooth_ratios: list[float] = []
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        # OpenCV Hue is [0..179]; purple/magenta/electric-violet/neon-cyan sits in [98..168]
        neon_mask = (h >= 98) & (h <= 168) & (s >= 140) & (v >= 80)
        neon_ratios.append(float(np.mean(neon_mask)))
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F, ksize=3))
        smooth_ratios.append(float(np.mean(lap < 4.5)))

    med_neon = float(np.median(neon_ratios))
    med_smooth = float(np.median(smooth_ratios))
    defects: list[str] = []
    fixes: list[dict[str, str]] = []
    # Cheap AI purple-blue neon gradient blob: large neon-violet area combined with smooth featureless gradient
    slop_score = 100.0
    if med_neon > 0.34 and med_smooth > 0.68:
        slop_score = max(15.0, 100.0 - (med_neon - 0.25) * 140.0)
        defects.append("AI_SLOP_PURPLE_NEON_GRADIENT")
        fixes.append({
            "check": "slop_gradient_blob",
            "defect": "AI_SLOP_PURPLE_NEON_GRADIENT",
            "action": "Replace generic purple/cyan smooth neon glow gradients with physically grounded studio lighting, natural textures, and disciplined 2-tone palette contrast.",
        })
    return (
        {"median_neon_purple_ratio": round(med_neon, 3), "median_smooth_area_ratio": round(med_smooth, 3)},
        slop_score,
        defects,
        fixes,
    )


def _check_symmetry_slideshow(frames: list[np.ndarray], style_id: str) -> tuple[dict[str, Any], float, list[str], list[dict[str, str]]]:
    if not frames:
        return {"skipped": True}, 100.0, [], []
    allow_sym = "symmetrical" in style_id.lower()
    sym_corrs: list[float] = []
    for f in frames:
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32)
        flip = np.fliplr(g)
        g_std = float(np.std(g))
        if g_std < 2.0:
            sym_corrs.append(1.0)
        else:
            corr = float(np.mean((g - np.mean(g)) * (flip - np.mean(flip))) / (g_std * g_std))
            sym_corrs.append(corr)

    stagnant = 0.0
    if len(frames) >= 3:
        mads = [float(np.mean(np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32)))) for i in range(1, len(frames))]
        stagnant = float(np.mean([m < 0.6 for m in mads]))

    med_sym = float(np.median(sym_corrs))
    defects: list[str] = []
    fixes: list[dict[str, str]] = []
    score = 100.0
    if (not allow_sym and med_sym > 0.94 and stagnant > 0.40) or stagnant > 0.78:
        score = max(25.0, 90.0 - stagnant * 70.0)
        defects.append("AI_SLOP_SLIDESHOW_STIFFNESS")
        fixes.append({
            "check": "mechanical_symmetry_slideshow",
            "defect": "AI_SLOP_SLIDESHOW_STIFFNESS",
            "action": "Break rigid mirror-symmetric slide stillness with asymmetric rule-of-thirds staging and continuous spring camera motion.",
        })
    return (
        {"median_mirror_symmetry": round(med_sym, 3), "stagnant_transition_ratio": round(stagnant, 3), "symmetry_allowed": allow_sym},
        score,
        defects,
        fixes,
    )


def _check_copy_slop(texts: Sequence[str]) -> tuple[dict[str, Any], float, list[str], list[str], list[dict[str, str]]]:
    joined = "\n".join(t.strip() for t in texts if t and t.strip())
    if not joined:
        return {"texts_checked": 0}, 100.0, [], [], []

    cliches = find_ai_cliches(joined)
    emojis = _EMOJI_RX.findall(joined)
    low = joined.lower()
    catalog_hits = [term for term in _CATALOG_DRONE_TERMS if term.lower() in low]
    all_caps_lines = [ln.strip() for ln in joined.splitlines() if _ALL_CAPS_LINE_RX.match(ln.strip())]

    pen = len(cliches) * 18.0 + max(0, len(emojis) - 1) * 12.0 + len(catalog_hits) * 15.0 + len(all_caps_lines) * 10.0
    score = max(10.0, 100.0 - pen)
    defects: list[str] = []
    warnings: list[str] = []
    fixes: list[dict[str, str]] = []

    if len(cliches) >= 1 or len(emojis) >= 3 or len(catalog_hits) >= 2:
        defects.append("AI_SLOP_COPY_CLICHE_OR_EMOJI")
        fixes.append({
            "check": "copy_slop_audit",
            "defect": "AI_SLOP_COPY_CLICHE_OR_EMOJI",
            "action": "Remove generic AI opener cliches, catalog-drone filler, and emoji bullet clutter; replace with concise concrete sensory phrasing.",
        })
    elif emojis or all_caps_lines or catalog_hits:
        warnings.append("COPY_SLOP_MINOR_WARN")

    return (
        {
            "texts_checked": len(texts),
            "cliche_hits": cliches,
            "emoji_count": len(emojis),
            "catalog_drone_hits": catalog_hits,
            "all_caps_lines": len(all_caps_lines),
        },
        score,
        defects,
        warnings,
        fixes,
    )


def _check_card_clutter(frames: list[np.ndarray]) -> tuple[dict[str, Any], float, list[str], list[dict[str, str]]]:
    if not frames:
        return {"skipped": True}, 100.0, [], []
    rect_counts: list[int] = []
    for f in frames:
        gray = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 90, 210)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = 0
        h, w = gray.shape[:2]
        frame_area = float(h * w)
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < frame_area * 0.008 or area > frame_area * 0.35:
                continue
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.04 * peri, True)
            if 4 <= len(approx) <= 8:
                _, _, bw, bh = cv2.boundingRect(approx)
                aspect = bw / float(max(1, bh))
                if aspect >= 2.2:  # Pill-badge or wide boxed banner shape
                    boxes += 1
        rect_counts.append(boxes)

    med_boxes = float(np.median(rect_counts))
    defects: list[str] = []
    fixes: list[dict[str, str]] = []
    score = 100.0
    if med_boxes >= 6.0:
        score = max(25.0, 100.0 - (med_boxes - 4.0) * 14.0)
        defects.append("AI_SLOP_CARD_CLUTTER")
        fixes.append({
            "check": "clutter_badge_overload",
            "defect": "AI_SLOP_CARD_CLUTTER",
            "action": "Remove redundant pill badges and stacked rectangular card boxes; preserve clean negative space around one focal visual.",
        })
    return {"median_pill_or_banner_boxes": round(med_boxes, 2)}, score, defects, fixes


def _fingerprint_frames(frames: list[np.ndarray]) -> list[float]:
    if not frames:
        return []
    acc = np.zeros(32, dtype=np.float32)
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [8, 4], [0, 180, 0, 256]).flatten().astype(np.float32)
        nrm = float(np.linalg.norm(hist))
        if nrm > 1e-6:
            acc += hist / nrm
    nrm_acc = float(np.linalg.norm(acc))
    if nrm_acc > 1e-6:
        acc /= nrm_acc
    return [round(float(x), 5) for x in acc]


def _check_history_diversity(frames: list[np.ndarray], history_dir: Path | None) -> tuple[dict[str, Any], list[str]]:
    fp = _fingerprint_frames(frames)
    if not fp or history_dir is None or not Path(history_dir).is_dir():
        return {"compared": 0, "max_similarity": 0.0, "fingerprint_len": len(fp), "fingerprint": fp}, []
    vec = np.array(fp, dtype=np.float32)
    max_sim = 0.0
    compared = 0
    for p in sorted(Path(history_dir).glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            other = obj.get("palette_fingerprint") or obj.get("checks", {}).get("cross_project_diversity", {}).get("fingerprint")
            if isinstance(other, list) and len(other) == len(fp):
                ovec = np.array(other, dtype=np.float32)
                denom = float(np.linalg.norm(vec) * np.linalg.norm(ovec))
                if denom > 1e-6:
                    max_sim = max(max_sim, float(np.dot(vec, ovec) / denom))
                    compared += 1
        except (OSError, ValueError, TypeError):
            continue
    warnings = ["TEMPLATE_MONOTONY_WARN"] if max_sim > 0.92 else []
    return {"compared": compared, "max_similarity": round(max_sim, 4), "fingerprint": fp}, warnings


def audit_anti_slop(
    *,
    video: Path | None = None,
    images: Path | Sequence[np.ndarray] | None = None,
    texts: Sequence[str] = (),
    style_id: str = "",
    history_dir: Path | None = None,
    strict: bool = False,
) -> AntiSlopReport:
    """Run all 5 pure-CPU anti-AI-slop checks on visual frames and/or copy."""
    frames = _load_frames(video, images)
    c1, s1, d1, f1 = _check_gradient_blob(frames)
    c2, s2, d2, f2 = _check_symmetry_slideshow(frames, style_id)
    c3, s3, d3, w3, f3 = _check_copy_slop(texts)
    c4, s4, d4, f4 = _check_card_clutter(frames)
    c5, w5 = _check_history_diversity(frames, history_dir)

    weights = (0.30, 0.25, 0.25, 0.20)
    score = s1 * weights[0] + s2 * weights[1] + s3 * weights[2] + s4 * weights[3]
    hard_defects = tuple(d1 + d2 + d3 + d4)
    warnings = tuple(w3 + w5)
    fixes = tuple(f1 + f2 + f3 + f4)

    if hard_defects or score < 80.0 or (strict and warnings):
        verdict: Literal["PASS", "WARN", "FAIL_AI_SLOP"] = "FAIL_AI_SLOP"
    elif warnings:
        verdict = "WARN"
    else:
        verdict = "PASS"

    return AntiSlopReport(
        verdict=verdict,
        score=score,
        checks={
            "slop_gradient_blob": c1,
            "mechanical_symmetry_slideshow": c2,
            "copy_slop_audit": c3,
            "clutter_badge_overload": c4,
            "cross_project_diversity": c5,
        },
        hard_defects=hard_defects,
        warnings=warnings,
        fixes=fixes,
        forecast={
            "status": "UNVERIFIED",
            "note": "Anti-slop checks measure visual and copy craft originality; real reach requires live A/B testing.",
        },
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge anti-slop", description="5-dimension pure-CPU anti-AI-slop aesthetic gate.")
    ap.add_argument("--video", type=Path, default=None, help="video file to audit")
    ap.add_argument("--images", type=Path, default=None, help="image file or directory to audit")
    ap.add_argument("--timeline", type=Path, default=None, help="optional timeline.json to extract card texts")
    ap.add_argument("--text", action="append", default=[], help="copy text to audit (repeatable)")
    ap.add_argument("--style", default="", help="optional style id (e.g. wes_symmetrical_pastel)")
    ap.add_argument("--history-dir", type=Path, default=None, help="optional directory of previous reports for monotony check")
    ap.add_argument("--strict", action="store_true", help="treat warnings as FAIL_AI_SLOP")
    ap.add_argument("--json", action="store_true", dest="as_json", help="emit JSON output")
    args = ap.parse_args(argv)
    try:
        texts = list(args.text)
        if args.timeline and args.timeline.is_file():
            tl = json.loads(args.timeline.read_text(encoding="utf-8"))
            for c in tl.get("cards", []):
                if isinstance(c, dict) and c.get("text"):
                    texts.append(str(c["text"]))
        rep = audit_anti_slop(
            video=args.video,
            images=args.images,
            texts=texts,
            style_id=args.style,
            history_dir=args.history_dir,
            strict=args.strict,
        )
        print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        return 0 if rep.verdict != "FAIL_AI_SLOP" else 2
    except (ValueError, OSError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
