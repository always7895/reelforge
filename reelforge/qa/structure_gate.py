"""Measurable structure of a short film: hook motion, dead frames, cut rhythm, audio-visual sync, text contrast, and an A/B hook matrix.

  python -m reelforge.qa.structure_gate VIDEO [--timeline TIMELINE.json] [--suite PRESET] [--json]
  python -m reelforge.qa.structure_gate --matrix AXES.json [--suite PRESET]

UNVERIFIED: this gate measures structure. It does not predict views, watch time or reach, and no threshold here was fitted to
platform data. Every result carries that note. Only a live test with real viewers can show an effect.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field

from reelforge.backends.base import Strict
from reelforge.media import contrast, decode, is_media, luminance, probe, run, sha256_file, tool
from reelforge.post.master_assembler import (
    BEHIND_SUBJECT_MIN_LINE_VISIBLE,
    BEHIND_SUBJECT_MIN_VISIBLE,
    BEHIND_SUBJECT_VISIBLE_ALPHA,
    MIN_CONTRAST,
    CardLayer,
    Timeline,
    _matte_frames,
    captions,
)

from .declarative_eval import Suite, load_suite
from .stream_bus import (
    CHUNK_SIZE,
    OVERLAP,
    StaticRunTracker,
    build_card_masks,
    card_mask_for_frames,
    iter_chunks,
    sparse_active_motion,
)
from .vqa_gate import SMALL, active_crop_bounds, locked_spans, split_by_camera

RATE = 16000
FORECAST = {"status": "UNVERIFIED", "views": None, "retention": None,
            "note": "Structure only. Views and retention are unknown until measured on a live audience."}


class StructurePolicy(Strict):
    """Editorial starting points, not findings from platform data. Set min_shots to 1 for a one-take film."""
    hook_s: float = Field(default=2.0, gt=0)
    motion_mad: float = Field(default=0.8, gt=0)            # mean gray change that counts as a moving frame
    min_hook_density: float = Field(default=0.6, ge=0, le=1)  # share of hook frames that move
    max_first_motion_s: float = Field(default=0.25, ge=0)
    max_static_s: float = Field(default=1.0, gt=0)
    static_mad: float = 0.6
    min_shots: int = Field(default=3, ge=1)
    min_rhythm_cv: float = Field(default=0.15, ge=0)        # spread of shot lengths; 0 is a metronome
    sync_tolerance_frames: int = Field(default=2, ge=0)
    min_sync: float = Field(default=0.5, ge=0, le=1)
    min_sync_lift: float = Field(default=0.15, ge=0, le=1)  # above what random timing would score


# ---------- picture ----------
def motion(gray: np.ndarray) -> np.ndarray:
    """Mean gray change of each frame to the one before. Frame 0 is 0."""
    d = [0.0] + [float(np.abs(b.astype(np.int16) - a).mean()) for a, b in zip(gray, gray[1:])]
    return np.array(d)


def _similarity_half(a: np.ndarray, b: np.ndarray) -> float:
    m = min(b.shape) // 8
    inner = b[m:-m, m:-m]
    if a.std() < 1 or inner.std() < 1:  # a flat picture has no layout to compare
        return float(abs(a.mean() - b.mean()) < 3)
    # Fast zero-shift NCC check: if already >= 0.85, max over all shifts is guaranteed >= 0.85 (never a cut < 0.6)
    a_c = a[m:-m, m:-m].astype(np.float32)
    b_c = inner.astype(np.float32)
    a_c -= a_c.mean()
    b_c -= b_c.mean()
    denom = float(np.sqrt((a_c * a_c).sum() * (b_c * b_c).sum()))
    if denom > 1e-6:
        ncc0 = float((a_c * b_c).sum() / denom)
        if ncc0 >= 0.85:
            return ncc0
    return float(cv2.matchTemplate(a, inner, cv2.TM_CCOEFF_NORMED).max())


def similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Best correlation of the centre of b anywhere near its place in a, so camera and subject motion still count as the same picture."""
    a, b = (cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for x in (a, b))
    return _similarity_half(a, b)


def detect_cuts(gray: np.ndarray) -> list[int]:
    """First frame of every shot after the first: a frame unlike the one before, in a neighbourhood where frames resemble each other.
    Dissolves are not detected; pass a timeline when you have one."""
    half = [cv2.resize(x, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) for x in gray]
    sim = np.array([1.0] + [_similarity_half(a, b) for a, b in zip(half, half[1:])])
    out = []
    for i in range(1, len(gray)):
        around = np.r_[sim[max(1, i - 3):i], sim[i + 1:i + 4]]
        if sim[i] < 0.6 and sim[i] < (np.median(around) if len(around) else 1) - 0.25:
            out.append(i)
    return out


def hook(d: np.ndarray, cuts: list[int], fps: float, p: StructurePolicy, *, cadence: int | Sequence[int] = 1) -> dict:
    n = min(len(d), round(p.hook_s * fps))
    moving = np.flatnonzero(d[1:n] > p.motion_mad) + 1
    if isinstance(cadence, int) and cadence <= 1:
        density = len(moving) / max(1, n - 1)
    else:
        steps = 0
        moved = 0
        pos = 1
        while pos < n:
            k = cadence if isinstance(cadence, int) else (cadence[pos] if pos < len(cadence) else 1)
            k = max(1, int(k))
            if k > 1 and pos + k > n and steps > 0:
                break
            steps += 1
            if float(d[pos:min(n, pos + k)].max()) > p.motion_mad:
                moved += 1
            pos += k
        density = moved / max(1, steps)
    return {"frames": n, "density": round(density, 3), "first_motion_s": round((moving[0] - 1) / fps, 3) if len(moving) else None,
            "mean_motion": round(float(d[1:n].mean()), 2) if n > 1 else 0.0, "cuts": sum(c < n for c in cuts)}


def rhythm(cuts: list[int], total: int, fps: float) -> dict:
    lengths = np.diff([0, *cuts, total])
    return {"shots": len(lengths), "lengths_s": [round(x / fps, 2) for x in lengths.tolist()],
            "cv": round(float(lengths.std() / lengths.mean()), 3), "curve": [round(fps / x, 2) for x in lengths.tolist()]}  # curve: cuts per second, shot by shot


# ---------- sound ----------
def onsets(video, fps: float, total: int) -> list[int]:
    """Frames where the sound jumps: spectral flux peaks well above their surroundings."""
    raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(video), "-map", "0:a:0", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]).stdout
    x = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    size, hop = 512, 128
    x = np.pad(x, (size, size))  # so a sound on frame 0 is also a rise
    n_win = (len(x) - size - 1) // hop + 1 if len(x) > size else 0
    if n_win < 2:
        return []
    win = np.hanning(size).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, size)[::hop][:n_win]
    # Process STFT in bounded blocks so long-form audio never triggers multi-hundred-MB spikes
    flux_parts: list[np.ndarray] = [np.zeros(1, np.float32)]
    power_parts: list[np.ndarray] = []
    prev_log: np.ndarray | None = None
    block_n = 4096
    for start in range(0, n_win, block_n):
        spec = np.abs(np.fft.rfft(frames[start:start + block_n] * win, axis=1)).astype(np.float32)
        power_parts.append((spec * spec).sum(axis=1) + 1e-6)
        log_spec = np.log1p(100.0 * spec)
        if prev_log is None:
            if len(log_spec) > 1:
                flux_parts.append(np.maximum(np.diff(log_spec, axis=0), 0.0).mean(axis=1))
        else:
            flux_parts.append(np.maximum(np.diff(log_spec, axis=0, prepend=prev_log), 0.0).mean(axis=1))
        prev_log = log_spec[-1:]
    flux = np.concatenate(flux_parts)
    power = np.concatenate(power_parts)
    flux_max = float(flux.max())
    floor = max(0.05, 0.25 * flux_max)
    cands = np.flatnonzero(flux >= floor)
    if not len(cands):
        return []
    order = cands[np.argsort(-flux[cands], kind="stable")]
    out: list[int] = []
    reach = round(0.4 * RATE / hop)
    for i in order.tolist():
        around = flux[max(0, i - reach):i + reach + 1]
        med = float(np.median(around))
        if flux[i] < max(0.05, med + 4.0 * float(np.median(np.abs(around - med)))):
            continue
        if power[min(i + 3, len(power) - 1)] < 1.5 * power[max(i - 3, 0)]:  # a sound that stops also splashes over the spectrum
            continue
        f = int(np.floor(max(0, i * hop - size / 2) / RATE * fps))
        if f < total and all(abs(f - o) > 0.08 * fps for o in out):
            out.append(f)
    return sorted(out)


def sync(cuts: list[int], sounds: list[int], total: int, tol: int) -> dict:
    """Share of cuts with a sound onset within tol frames, next to the share a random cut would reach. Dense sound alone earns no lift."""
    covered = np.zeros(total, bool)
    for o in sounds:
        covered[max(0, o - tol):o + tol + 1] = True
    hits = [c for c in cuts if covered[c]]
    score, chance = len(hits) / len(cuts) if cuts else 0.0, float(covered.mean())
    return {"cuts": len(cuts), "onsets": len(sounds), "score": round(score, 3), "chance": round(chance, 3), "lift": round(score - chance, 3),
            "missed": [c for c in cuts if c not in hits]}


def _verify_matte_sources(tl: Timeline) -> list[str]:
    """Verify every Cut.matte referenced by behind_subject cards: existence, valid media, SHA-256 lock, FPS & frames."""
    errs: list[str] = []
    facts: dict[Path, dict] = {}
    for k, c in enumerate(tl.cuts):
        if c.matte is None:
            continue
        if not c.matte.is_file() or not is_media(c.matte):
            errs.append(f"behind_subject matte {c.id}: missing or invalid media {c.matte.name}")
            continue
        if c.matte_sha256 and sha256_file(c.matte) != c.matte_sha256:
            errs.append(f"behind_subject matte {c.id}: hash mismatch {c.matte.name}")
            continue
        if c.matte not in facts:
            facts[c.matte] = probe(c.matte)
        minfo = facts[c.matte]
        if minfo["fps"] != f"{tl.fps}/1":
            errs.append(f"behind_subject matte {c.id}: matte runs at {minfo['fps']}, timeline at {tl.fps}")
        need = c.frames + tl.handle(k)
        if c.trim + need > int(minfo["frames"]):
            errs.append(f"behind_subject matte {c.id}: needs {c.trim + need} frames, file has {minfo['frames']}")
    return errs


def behind_subject_audit(tl: Timeline, font: str | None = None) -> list[dict]:
    """Audit all layer='behind_subject' cards for p10 total (>=60%) and per-line (>=50%) unoccluded glyph visibility."""
    if matte_errs := _verify_matte_sources(tl):
        raise ValueError("; ".join(matte_errs))
    results: list[dict] = []
    for card, words in (x for c in tl.cards if c.layer == "behind_subject" for x in captions(c, tl.fps)):
        layer = CardLayer(card, tl, font, words)
        tot_vis: list[float] = []
        line_vis: list[list[float]] = []
        for i, mf in _matte_frames(tl, card.settled, card.last):
            if mf is None:
                tot_vis.append(0.0)
                line_vis.append([0.0] * max(1, len(layer.lines)))
                continue
            tv, lvs = layer.measure_behind_visibility(mf, i)
            tot_vis.append(tv)
            line_vis.append(lvs)
        total_p10 = float(np.percentile(tot_vis, 10)) if tot_vis else 0.0
        per_line_series = list(zip(*line_vis)) if line_vis else []
        min_line_p10 = min((float(np.percentile(s, 10)) for s in per_line_series), default=total_p10)
        results.append({
            "text": layer.shown,
            "position": card.position,
            "visible_p10": round(total_p10, 3),
            "line_visible_p10": round(min_line_p10, 3),
            "ok": total_p10 >= BEHIND_SUBJECT_MIN_VISIBLE and min_line_p10 >= BEHIND_SUBJECT_MIN_LINE_VISIBLE,
        })
    return results


# ---------- text ----------
def _text_contrast_and_behind(
    video,
    tl: Timeline,
    font: str | None = None,
    *,
    collect_behind: bool = False,
    verify_mattes: bool = True,
) -> tuple[dict[str, float | None], list[dict]]:
    """Single-pass video + matte measurement returning (contrast_dict, behind_subject_audit_list)."""
    out: dict[str, float | None] = {"top": None, "center": None, "bottom": None}
    if verify_mattes and any(c.layer == "behind_subject" for c in tl.cards):
        if matte_errs := _verify_matte_sources(tl):
            raise ValueError("; ".join(matte_errs))

    def note(key: str, low: float) -> None:
        low = round(low, 2) if np.isfinite(low) else 0.0
        out[key] = low if out.get(key) is None else min(out[key], low)

    entries = [x for c in tl.cards for x in captions(c, tl.fps)]
    if not entries:
        return out, []
    min_settled = min(c.settled for c, _ in entries)
    max_last = max(c.last for c, _ in entries)
    has_behind = any(c.layer == "behind_subject" for c, _ in entries)

    starts: dict[int, list[int]] = {}
    for idx, (card, _) in enumerate(entries):
        starts.setdefault(card.settled, []).append(idx)

    # Active card state maintained across ONE single linear FFmpeg decode pass (video + matte merged)
    active: dict[int, dict] = {}
    lows_all: list[dict[str, float]] = [{"text": np.inf, "highlight": np.inf, "pop": np.inf, "keyword": np.inf} for _ in entries]
    measured_behind: list[bool] = [c.layer != "behind_subject" for c, _ in entries]
    behind_tot: dict[int, list[float]] = {idx: [] for idx, (c, _) in enumerate(entries) if collect_behind and c.layer == "behind_subject"}
    behind_lines: dict[int, list[list[float]]] = {idx: [] for idx in behind_tot}
    behind_meta: dict[int, tuple[str, str]] = {}
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)
    matte_iter = _matte_frames(tl, min_settled, max_last) if has_behind else None

    for i, f in enumerate(decode(video, tl.width, tl.height, start=min_settled, count=max_last - min_settled + 1), min_settled):
        mf = None
        vis_all = None
        if matte_iter is not None:
            _, mf = next(matte_iter)
            vis_all = (mf < BEHIND_SUBJECT_VISIBLE_ALPHA) if mf is not None else np.zeros((tl.height, tl.width), bool)
        for idx in starts.get(i, ()):
            card, words = entries[idx]
            layer = CardLayer(card, tl, font, words)
            if idx in behind_tot:
                behind_meta[idx] = (layer.shown, card.position)
            has_custom_groups = any(g != "text" for g in layer.word_groups)
            group_masks_full: dict[str, np.ndarray] | None = None
            if has_custom_groups:
                group_masks_full = {}
                for k_idx, grp in enumerate(layer.word_groups):
                    if grp not in group_masks_full:
                        group_masks_full[grp] = np.zeros(layer.text.shape, bool)
                    group_masks_full[grp][layer.spots[k_idx]] = True
            active[idx] = {
                "card": card,
                "layer": layer,
                "is_behind": card.layer == "behind_subject",
                "group_masks_full": group_masks_full,
            }
        done: list[int] = []
        for idx, st in active.items():
            card = st["card"]
            layer = st["layer"]
            is_behind = st["is_behind"]
            group_masks_full = st["group_masks_full"]
            lows = lows_all[idx]
            if idx in behind_tot:
                if mf is None:
                    behind_tot[idx].append(0.0)
                    behind_lines[idx].append([0.0] * max(1, len(layer.lines)))
                else:
                    tv, lvs = layer.measure_behind_visibility(mf, i)
                    behind_tot[idx].append(tv)
                    behind_lines[idx].append(lvs)
            rim = layer.rim
            m = layer.mask_at(i)
            lit = np.zeros(m.text.shape, bool)
            if m.lit is not None:
                lit[layer.spots[m.lit]] = True
            for (x0, y0, x1, y1), window in zip(layer.lines, layer.windows):
                x0, y0, x1, y1 = max(x0 - rim, 0), max(y0 - rim, 0), x1 + rim, y1 + rim
                lum = luminance(f[y0:y1, x0:x1, ::-1])
                core, back_all = m.text[y0:y1, x0:x1] > 0.98, m.zone[y0:y1, x0:x1]
                back = back_all
                if is_behind and vis_all is not None:
                    vis = vis_all[y0:y1, x0:x1]
                    core = core & vis
                    back = back_all & vis
                here = lit[y0:y1, x0:x1]
                if is_behind and not core.any():
                    continue
                use_pill = layer.pill_sweep and m.lit is not None
                if group_masks_full is not None:
                    plain_inks: dict[str, float] = {}
                    covered = np.zeros(core.shape, bool)
                    for grp, full_mask in group_masks_full.items():
                        on_g = core & ~here & full_mask[y0:y1, x0:x1]
                        if on_g.any():
                            plain_inks[grp] = float(np.median(lum[on_g]))
                            covered |= on_g
                    rem = core & ~here & ~covered
                    if rem.any():
                        plain_inks["text"] = float(np.median(lum[rem])) if "text" not in plain_inks else min(plain_inks["text"], float(np.median(lum[rem])))
                else:
                    plain_inks = {"text": float(np.median(lum[core & ~here]))} if (core & ~here).any() else {}
                hi_ink = float(np.median(lum[core & here])) if (core & here).any() else None

                if use_pill:
                    pill_line = layer.pill_in(m.lit, (slice(y0, y1), slice(x0, x1)))
                    pill_solid = pill_line > 0.99
                    pill_inner = cv2.erode(pill_solid.astype(np.uint8), k3) > 0
                    back_pill = back & (pill_inner if (back & pill_inner).any() else (pill_line > 0.95))
                    if not back_pill.any():
                        back_pill = back & (pill_line > 0.5)
                    pill_outer = cv2.dilate((pill_line > 0.01).astype(np.uint8), k5) > 0
                    back_plain = back & ~pill_outer
                    for x in range(0, max(1, x1 - x0 - window // 2), max(1, window // 2)):
                        if plain_inks:
                            part_p = lum[:, x:x + window][back_plain[:, x:x + window]]
                            if part_p.size:
                                ground_p = np.percentile(part_p, 95 if layer.under == 0 else 5)
                                for grp, ink_val in plain_inks.items():
                                    val = float(contrast(ink_val, ground_p))
                                    if grp == "keyword":
                                        lows["keyword"] = min(lows["keyword"], val)
                                    lows["text"] = min(lows["text"], val)
                        if hi_ink is not None and here[:, x:x + window].any():
                            part_hi = lum[:, x:x + window][back_pill[:, x:x + window]]
                            if not part_hi.size and back_pill.any():
                                part_hi = lum[back_pill]
                            if part_hi.size:
                                ground_hi = np.percentile(part_hi, 95 if layer.pill_under == 0 else 5)
                                lows["highlight"] = min(lows["highlight"], float(contrast(hi_ink, ground_hi)))
                    continue

                inks: dict[str, float] = dict(plain_inks)
                if hi_ink is not None:
                    inks["highlight"] = hi_ink
                if not inks:
                    inks = {"text": 0.5}
                line_measured = False
                for x in range(0, max(1, x1 - x0 - window // 2), max(1, window // 2)):
                    if is_behind and not core[:, x:x + window].any():
                        continue
                    part = lum[:, x:x + window][back[:, x:x + window]]
                    if is_behind and not part.size:
                        part = lum[:, x:x + window][back_all[:, x:x + window]]
                    if part.size:
                        line_measured = True
                        measured_behind[idx] = True
                        ground = np.percentile(part, 95 if layer.under == 0 else 5)
                        for k, ink in inks.items():
                            win_ink = (
                                float(np.median(lum[:, x:x + window][core[:, x:x + window]]))
                                if (is_behind and k == "text" and core[:, x:x + window].any())
                                else ink
                            )
                            value = float(contrast(win_ink, ground))
                            if k == "highlight":
                                lows["highlight"] = min(lows["highlight"], value)
                            elif k == "keyword":
                                lows["keyword"] = min(lows["keyword"], value)
                                lows["text"] = min(lows["text"], value)
                            else:
                                lows["text"] = min(lows["text"], value)
                            lows["pop"] = min(lows["pop"], value) if m.popped else lows["pop"]
                if is_behind and not line_measured:
                    lows["text"] = 0.0
                    measured_behind[idx] = True
            if i >= card.last:
                done.append(idx)
        for idx in done:
            del active[idx]

    for idx, (card, words) in enumerate(entries):
        lows = lows_all[idx]
        if not measured_behind[idx]:
            lows["text"] = 0.0
        note(card.position, min(lows.values()))
        if words:
            for k, low in lows.items():
                if np.isfinite(low):  # a caption can be shorter than a frame of either colour
                    note(f"karaoke_{k}", low)

    behind_res: list[dict] = []
    for idx in sorted(behind_tot):
        tot_vis = behind_tot[idx]
        line_vis = behind_lines[idx]
        total_p10 = float(np.percentile(tot_vis, 10)) if tot_vis else 0.0
        per_line_series = list(zip(*line_vis)) if line_vis else []
        min_line_p10 = min((float(np.percentile(s, 10)) for s in per_line_series), default=total_p10)
        shown, pos = behind_meta.get(idx, (entries[idx][0].text, entries[idx][0].position))
        behind_res.append({
            "text": shown,
            "position": pos,
            "visible_p10": round(total_p10, 3),
            "line_visible_p10": round(min_line_p10, 3),
            "ok": total_p10 >= BEHIND_SUBJECT_MIN_VISIBLE and min_line_p10 >= BEHIND_SUBJECT_MIN_LINE_VISIBLE,
        })
    return out, behind_res


def text_contrast(video, tl: Timeline, font: str | None = None) -> dict[str, float | None]:
    """Lowest contrast per layer (top, center, bottom), measured on the finished film. None: layer not used."""
    return _text_contrast_and_behind(video, tl, font, collect_behind=False)[0]


# ---------- gate ----------
def run_gate(video, policy: StructurePolicy | None = None, timeline: Timeline | None = None, font: str | None = None, *, _bus: dict | None = None) -> dict:
    """PASS, FAIL or INCOMPLETE. INCOMPLETE: nothing failed, but the listed checks could not be measured."""
    p, info = policy or StructurePolicy(), (_bus["info"] if _bus and "info" in _bus else probe(video))
    num, den = map(int, info["fps"].split("/"))
    fps, total = num / den, info["frames"]
    if timeline and (timeline.total_frames, timeline.width, timeline.height, timeline.fps) != (total, info["width"], info["height"], fps):
        raise ValueError("the timeline does not describe this video")
    hook_n = min(total, round(p.hook_s * fps))
    if _bus is not None and "struct_hook_diffs" in _bus and "struct_static_runs" in _bus:
        hook_diffs = list(_bus["struct_hook_diffs"])
        raw_static = _bus["struct_static_runs"]
        cuts = [c.first for c in timeline.cuts[1:]] if timeline else list(_bus["detected_cuts"])
    else:
        size = SMALL if info["width"] <= info["height"] else SMALL[::-1]
        aw, ah = size
        crop_y = active_crop_bounds(aw, ah, timeline)
        hook_diffs = [0.0]
        prev_hook: np.ndarray | None = None
        card_boxes = build_card_masks(timeline, aw, ah, crop_y=crop_y, font=font) if timeline is not None else None
        static_tr = StaticRunTracker(round(p.max_static_s * fps), p.static_mad, card_boxes=card_boxes)
        detected_cuts: set[int] = set()
        need_cuts = timeline is None
        for start_idx, block, tail_len, is_last in iter_chunks(decode(video, *size, gray=True), chunk_size=CHUNK_SIZE, overlap=OVERLAP):
            if need_cuts:
                for c in detect_cuts(block):
                    if c >= min(4, tail_len) and (c < len(block) - 4 or is_last):
                        detected_cuts.add(start_idx + c)
            fresh = block[tail_len:]
            if crop_y is not None:
                cy0, cy1 = crop_y
                fresh = fresh[:, cy0:cy1]
            base = start_idx + tail_len
            for j, frame in enumerate(fresh):
                idx = base + j
                if idx < hook_n:
                    if prev_hook is not None:
                        cm = card_mask_for_frames(card_boxes, frame.shape, idx, idx - 1) if card_boxes is not None else None
                        _, eff = sparse_active_motion(frame, prev_hook, mad_thresh=p.motion_mad, card_mask=cm)
                        hook_diffs.append(eff)
                    prev_hook = frame
                static_tr.push(frame)
        cuts = [c.first for c in timeline.cuts[1:]] if timeline else sorted(detected_cuts)
        raw_static = static_tr.finish()
    if timeline and any(getattr(c, "cadence", 1) > 1 for c in timeline.cuts if c.first < hook_n):
        cadence_seq = [1] * hook_n
        for c in timeline.cuts:
            if c.first >= hook_n:
                break
            k = getattr(c, "cadence", 1)
            for idx in range(c.first, min(c.last + 1, hook_n)):
                cadence_seq[idx] = k
        h = hook(np.asarray(hook_diffs, dtype=np.float64), cuts, fps, p, cadence=cadence_seq)
    else:
        h = hook(np.asarray(hook_diffs, dtype=np.float64), cuts, fps, p)
    static, held = split_by_camera(raw_static, locked_spans(timeline), round(p.max_static_s * fps))
    r = {"video": Path(video).name, "frames": total, "fps": fps, "cut_source": "timeline" if timeline else "detected", "hook": h,
         "static": static, "rhythm": rhythm(cuts, total, fps)}
    fails, unmeasured = [], []
    warnings = [f"static longer than {p.max_static_s:g} s in a locked shot: {held}"] if held else []
    if h["density"] < p.min_hook_density:
        fails.append(f"hook: {h['density']:.0%} of the first {p.hook_s:g} s moves, minimum {p.min_hook_density:.0%}")
    if h["first_motion_s"] is None or h["first_motion_s"] > p.max_first_motion_s:
        fails.append(f"hook: first motion at {h['first_motion_s']} s, maximum {p.max_first_motion_s:g} s")
    if r["static"]:
        fails.append(f"static longer than {p.max_static_s:g} s: {r['static']}")
    if r["rhythm"]["shots"] < p.min_shots:
        fails.append(f"rhythm: {r['rhythm']['shots']} shots, minimum {p.min_shots}")
    elif len(cuts) >= 2 and r["rhythm"]["cv"] < p.min_rhythm_cv:
        fails.append(f"rhythm: shot length variation {r['rhythm']['cv']}, minimum {p.min_rhythm_cv}")
    if info["channels"] and cuts:
        r["sync"] = s = sync(cuts, onsets(video, fps, total), total, p.sync_tolerance_frames)
        s["sync_evidence"] = timeline.sync_evidence if timeline else "measured"
        if s["sync_evidence"] == "by_construction":
            warnings.append("sync by construction: the sound was synthesized from these cuts, so a good score says nothing about the edit")
        if s["score"] < p.min_sync or s["lift"] < p.min_sync_lift:
            fails.append(f"sync: {s['score']:.0%} of cuts land on a sound, {s['chance']:.0%} expected by chance")
    else:
        unmeasured.append("sync: no audio" if not info["channels"] else "sync: no cuts")
    if timeline and timeline.cards:
        has_behind = any(c.layer == "behind_subject" for c in timeline.cards)
        matte_errs = _verify_matte_sources(timeline) if has_behind else []
        if matte_errs:
            fails += matte_errs
        else:
            r["contrast"], bs = _text_contrast_and_behind(video, timeline, font, collect_behind=has_behind, verify_mattes=False)
            fails += [f"contrast: {k.replace('_', ' ')} layer {v}, minimum {MIN_CONTRAST}" for k, v in r["contrast"].items() if v is not None and v < MIN_CONTRAST]
            if has_behind:
                r["behind_subject"] = bs
                for item in bs:
                    if item["visible_p10"] < BEHIND_SUBJECT_MIN_VISIBLE:
                        fails.append(f"behind_subject: {item['text']!r} visible area p10={item['visible_p10']:.1%}, minimum {BEHIND_SUBJECT_MIN_VISIBLE:.0%}")
                    if item["line_visible_p10"] < BEHIND_SUBJECT_MIN_LINE_VISIBLE:
                        fails.append(f"behind_subject: {item['text']!r} per-line visible area p10={item['line_visible_p10']:.1%}, minimum {BEHIND_SUBJECT_MIN_LINE_VISIBLE:.0%}")
    else:
        unmeasured.append("contrast: needs a timeline with cards")
    return r | {"fails": fails, "warnings": warnings, "unmeasured": unmeasured, "verdict": "FAIL" if fails else "INCOMPLETE" if unmeasured else "PASS", "forecast": dict(FORECAST)}


# ---------- A/B hooks ----------
def hook_matrix(axes: dict[str, list[str]], suite: Suite | None = None, *, full: bool = False, limit: int = 64) -> list[dict]:
    """Hook variants to produce and test. The first value of each axis is the control. By default each variant changes one axis, so a
    difference can be traced to it; full=True gives every combination. Text that breaks a rule is marked, not dropped."""
    if not axes or any(not v or len(set(v)) != len(v) for v in axes.values()):
        raise ValueError("each axis needs at least one value and no duplicates")
    suite, names = suite or load_suite(), list(axes)
    control = {k: v[0] for k, v in axes.items()}
    combos = [dict(zip(names, c)) for c in itertools.product(*axes.values())] if full else \
        [control, *({**control, k: x} for k in names for x in axes[k][1:])]
    if len(combos) > limit:
        raise ValueError(f"{len(combos)} variants, limit {limit}")
    return [{"id": f"H{i:02d}", "axes": c, "changed": [k for k in names if c[k] != control[k]],
             "copy_errors": suite.errors(" ".join(c.values())), "forecast": dict(FORECAST)} for i, c in enumerate(combos)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("video", nargs="?", type=Path)
    ap.add_argument("--timeline", type=Path)
    ap.add_argument("--policy", type=Path, help="JSON with StructurePolicy fields")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--matrix", type=Path, help='JSON such as {"visual": ["a", "b"], "text": ["c", "d"]}')
    ap.add_argument("--full", action="store_true", help="every combination instead of one change at a time")
    ap.add_argument("--suite", default="general_creative", help="preset name or YAML path: copy rules for --matrix, static limit for a video")
    a = ap.parse_args(argv)
    if (a.video is None) == (a.matrix is None):
        ap.error("give a video or --matrix")
    try:
        return _report(a)
    except (ValueError, OSError, RuntimeError, TypeError, AttributeError) as e:  # the last two: JSON of another shape
        print(f"error: {' '.join(str(e).split())}", file=sys.stderr)
        return 1


def _report(a: argparse.Namespace) -> int:
    suite = load_suite(a.suite)
    if a.matrix:
        rows = hook_matrix(json.loads(a.matrix.read_text(encoding="utf-8")), suite, full=a.full)
        print(json.dumps(rows, ensure_ascii=False, indent=1))
        return 1 if any(r["copy_errors"] for r in rows) else 0
    policy = {"max_static_s": suite.limits.max_static_s or 1.0} | (json.loads(a.policy.read_bytes()) if a.policy else {})
    r = run_gate(a.video, StructurePolicy(**policy),
                 Timeline.model_validate_json(a.timeline.read_bytes()) if a.timeline else None)
    print(json.dumps(r, ensure_ascii=False, indent=1) if a.json else
          "\n".join([f"{r['verdict']} {r['video']}", *r["fails"], *(f"warning: {x}" for x in r["warnings"]), *(f"not measured: {x}" for x in r["unmeasured"]),
                     f"forecast: {FORECAST['status']}. {FORECAST['note']}"]))
    return 1 if r["fails"] else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
