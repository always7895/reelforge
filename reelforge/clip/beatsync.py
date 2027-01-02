'Find the beats of a piece of music and move cuts onto them. NumPy only.'
from __future__ import annotations

import argparse
import json
import sys
from bisect import bisect_left
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from pydantic import Field

from reelforge.backends.base import Versioned
from reelforge.media import atomic_write_json, run, tool
from reelforge.pipeline.timing import ShotTime, resolve_timing

RATE, SIZE, HOP = (22050, 1024, 256)
FPS = RATE / HOP
SLOW, FAST = (60.0, 200.0)
BANDS, BAND_WEIGHT = (np.array([1, 5, 10, 20, 40, 80, 160, 320]), np.array([2, 2, 1, 1, 1, 1, 1, 1]) / 10)
class Beats(Versioned):
    source: str = ''
    duration_s: float = Field(gt=0)
    bpm: float = Field(gt=0)
    confidence: float = Field(ge=0, le=1)
    beats: tuple[float, ...] = Field(min_length=1)
    downbeats: tuple[float, ...] = ()
    drops: tuple[float, ...] = ()
def onset_curve(x: np.ndarray) -> np.ndarray:
    _ = ((x := np.pad(x, (SIZE // 2, SIZE // 2 + HOP))), (windows := np.lib.stride_tricks.sliding_window_view(x, SIZE)[::HOP]))
    shape, flux, last = (np.hanning(SIZE).astype(np.float32), [np.zeros(1)], None)
    for i in range(0, len(windows), 2048):
        _ = ((spec := np.log1p(100 * np.abs(np.fft.rfft(windows[i:i + 2048] * shape)).astype(np.float32))), (rise := np.maximum(np.diff(spec, axis=0, prepend=spec[:1] if last is
          None else last), 0)), flux.append(np.add.reduceat(rise, BANDS, axis=1) / np.diff([*BANDS, rise.shape[1]]) @ BAND_WEIGHT), (last := spec[-1:]))
    return ((curve := np.concatenate(flux)[1:]), (near := round(FPS / 2)), (around := np.convolve(np.pad(curve, near, 'edge'), np.ones(2 * near + 1) / (2 * near + 1), 'valid')),
      np.maximum(curve - around, 0))[-1]
def _period(curve: np.ndarray) -> tuple[float, float]:
    _ = ((n := len(curve)), (size := (2 ** int(np.ceil(np.log2(2 * n))))), (ac := np.fft.irfft(np.abs(np.fft.rfft(curve - curve.mean(), size)) ** 2)[:n]))
    lo, hi = (int(60 * FPS / FAST), min(int(60 * FPS / SLOW) + 1, n - 2))
    if hi <= lo or ac[0] <= 0:
        raise ValueError('the music is too short to find a beat')
    _ = ((ac := (ac / ac[0] * n / np.maximum(n - np.arange(n), n / 4))), (lags := np.arange(lo, hi + 1)), (prior := np.exp(-0.5 * (np.log2(60 * FPS / lags / 120) / 0.9) ** 2)), (
      k := lags[np.argmax(ac[lags] * prior)]))
    a, b, c = ac[k - 1:k + 2]
    return ((shift := (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0)), (k + float(np.clip(shift, -0.5, 0.5)), float(np.clip(b, 0, 1))))[-1]
def _track(curve: np.ndarray, period: float, tight: float=100) -> list[int]:
    _ = ((curve := (curve / (curve.std() + 1e-09))), (steps := np.arange(round(period / 2), round(period * 2) + 1)), (cost := (-tight * np.log(steps / period) ** 2)))
    total, back = (curve.copy(), np.full(len(curve), -1))
    for i in range(steps[0], len(curve)):
        _ = ((m := min(len(steps), i - steps[0] + 1)), (before := (total[i - steps[:m]] + cost[:m])), (j := int(before.argmax())))
        if before[j] > 0:
            total[i], back[i] = (curve[i] + before[j], i - steps[j])
    _ = ((i := (len(curve) - round(period) + int(total[-round(period):].argmax()) if len(curve) > period else int(total.argmax()))), (out := []))
    while i >= 0:
        _ = (out.append(int(i)), (i := back[i]))
    out.reverse()
    while out and curve[out[0]] < 0.2:
        out.pop(0)
    while out and curve[out[-1]] < 0.2:
        out.pop()
    return out
def _sharpen(x: np.ndarray, t: float) -> float:
    hop, half = (32, round(0.04 * RATE))
    _ = ((a := max(0, round(t * RATE) - half)), (part := x[max(0, a - 4 * hop):a + 2 * half]), (n := (len(part) // hop)))
    if n < 8:
        return t
    return ((power := np.convolve((part[:n * hop].reshape(n, hop) ** 2).mean(axis=1), np.ones(3) / 3, 'same')), (rise := np.diff(np.log(power + 0.001 * power.max() + 1e-12))), (
      max(0, a - 4 * hop) + (int(rise.argmax()) + 1) * hop) / RATE if rise.max() > 0.3 else t)[-1]
def find_beats(music) -> Beats:
    _ = ((raw := run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', str(music), '-map', '0:a:0', '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-']).stdout), (
      x := np.frombuffer(raw, '<f4')))
    if len(x) < 2 * RATE:
        raise ValueError('the music is shorter than 2 s')
    if np.abs(x).max() < 0.0001:
        raise ValueError('the music is silent')
    curve = onset_curve(x)
    if curve.max() < 0.001:
        raise ValueError('no beat found: nothing in this sound begins or gets louder')
    period, confidence = _period(curve)
    _ = ((times := [_sharpen(x, i / FPS) for i in _track(curve, period)]), (beats := [round(t, 4) for t, before in zip(times, [-1.0, *times]) if t - before > 0.25 * period / FPS]))
    if len(beats) < 2:
        raise ValueError('no steady beat found')
    _ = ((n := np.arange(len(beats))), (line := np.polyfit(n, beats, 1)), (steady := (np.abs(np.polyval(line, n) - beats).max() < 0.1 * period / FPS)), (strengths := np.array([
      float(curve[min(len(curve) - 1, max(0, round(t * FPS)))]) for t in beats], dtype=np.float32)), (phase := max(range(min(4, len(beats))), key=lambda p: float(strengths[p::4]
      .mean()))), (downbeats := tuple(beats[phase::4])), (win_n := max(1, round(0.5 * RATE))), (beat_rms := np.array([float(np.sqrt(np.mean(x[min(len(x) - 1, max(0, round(t *
      RATE))):min(len(x), round(t * RATE) + win_n)] ** 2) + 1e-12)) for t in beats], dtype=np.float32)), (drops := []))
    for idx in range(2, len(beats)):
        prev_med = float(np.median(beat_rms[max(0, idx - 4):idx]))
        if beat_rms[idx] > prev_med * 1.45 and strengths[idx] >= float(np.percentile(strengths, 75)):
            _ = drops.append(beats[idx]) if not drops or beats[idx] - drops[-1] >= 2.0 else None
    return Beats(source=Path(music).name, duration_s=round(len(x) / RATE, 3), bpm=round(60 / float(line[0] if steady else np.median(np.diff(beats))), 2), confidence=round(
      confidence, 3), beats=tuple(beats), downbeats=downbeats, drops=tuple(drops))
def snap_cuts_to_beats(shots: Sequence[ShotTime], beats: Sequence[float], max_shift_s: float=0.25, *, fps: float=24, min_frames: Sequence[int] | None=None, max_frames: Sequence[
  int] | None=None) -> tuple[ShotTime, ...]:
    if not shots or max_shift_s < 0 or fps <= 0:
        raise ValueError('needs shots, max_shift_s of at least 0 and a frame rate')
    if shots[0].first != 0 or any((b.first != a.last + 1 for a, b in zip(shots, shots[1:]))):
        raise ValueError('the shots have gaps or overlap')
    _ = ((mins := ([max(1, m) for m in min_frames] if min_frames is not None else [1] * len(shots))), (maxs := (list(max_frames) if max_frames is not None else [shots[-1].last +
      1] * len(shots))), (frames := sorted({round(b * fps) for b in beats})), (end := (shots[-1].last + 1)), (starts := [0]))
    for i, s in enumerate(shots[1:], 1):
        _ = ((after := (shots[i + 1].first if i + 1 < len(shots) else end)), (lo := max(starts[-1] + mins[i - 1], after - maxs[i])), (hi := min(starts[-1] + maxs[i - 1], after -
          mins[i])))
        if lo > hi:
            starts.append(s.first)
            continue
        _ = ((k := bisect_left(frames, s.first)), (reach := (max_shift_s * fps + 1e-06)), (free := [f for f in frames[max(0, k - round(reach) - 1):k + round(reach) + 2] if lo <=
          f <= hi and abs(f - s.first) <= reach]), starts.append(min(free, key=lambda f: abs(f - s.first), default=s.first)))
    return tuple((ShotTime(id=s.id, first=a, last=b - 1) for s, a, b in zip(shots, starts, [*starts[1:], end])))
def snap_brief(data: dict, beats: Sequence[float], max_shift_s: float=0.25) -> tuple[dict, list[dict]]:
    from reelforge.pipeline.autopilot import Brief
    _ = ((brief := Brief.model_validate(data)), (variants := 'AB'[:len(brief.hooks)]), (old := resolve_timing(brief, variants)))
    specs = [brief.hooks[0], *brief.shots]
    _ = ((min_f := [max([1, *(x.transition.frames for x in (s, *([brief.hooks[1]] if i == 0 and len(brief.hooks) > 1 else ())) if x.transition)]) for i, s in enumerate(specs)]), (
      max_f := ([int(60.0 * brief.fps)] * len(specs))), (new := snap_cuts_to_beats(old['A'].shots, beats, max_shift_s, fps=brief.fps, min_frames=min_f, max_frames=max_f)))
    hook, *body = (s.frames / brief.fps for s in new)
    _ = ((out := {**data, 'hooks': [{**h, 'seconds': hook} for h in data['hooks']], 'shots': [{**s, 'seconds': x} for s, x in zip(data['shots'], body)]}), (
      again := resolve_timing(Brief.model_validate(out), variants)))
    if again['A'].shots != new or any(again[v].total_frames != old[v].total_frames for v in variants):
        raise RuntimeError('the new brief does not give the planned frames')
    return ((on := {round(b * brief.fps) for b in beats}), (out, [{'shot': b.id, 'from_frame': a.first, 'to_frame': b.first, 'on_beat': b.first in on} for a, b in zip(old['A']
      .shots[1:], new[1:])]))[-1]
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge beatsync', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('music', type=Path)
      , ap.add_argument('--out', type=Path, default=Path('beats.json')), ap.add_argument('--brief', type=Path, help='brief of autopilot whose cuts should fall on beats'),
      ap.add_argument('--brief-out', type=Path, help='where the changed brief goes'), ap.add_argument('--max-shift', type=float, default=0.25, metavar='SECONDS'), (
      a := ap.parse_args(argv)), ap.error('--brief and --brief-out belong together') if bool(a.brief) != bool(a.brief_out) else None)
    try:
        _ = ((found := find_beats(a.music)), (r := {'bpm': found.bpm, 'beats': len(found.beats), 'confidence': found.confidence}))
        if a.brief:
            brief, r['cuts'] = snap_brief(json.loads(a.brief.read_text(encoding='utf-8')), found.beats, a.max_shift)
            atomic_write_json(a.brief_out, brief)
        _ = (a.out.parent.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out, found.model_dump(mode='json')))
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
if __name__ == '__main__':
    sys.exit(main())
