from __future__ import annotations

import importlib as _importlib
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, model_validator

from reelforge.audio.words import speech_seconds
from reelforge.backends.base import Strict, Versioned


class Status(StrEnum):
    PASS = 'PASS'
    HOLD = 'HOLD'
    WAITING = 'WAITING'
    FAIL = 'FAIL'
class ErrorCode(StrEnum):
    NONE = ''
    TIMING_INVALID = 'TIMING_INVALID'
    ENGINE_UNAVAILABLE = 'ENGINE_UNAVAILABLE'
    STOCK_UNAVAILABLE = 'STOCK_UNAVAILABLE'
    SOURCE_UNAVAILABLE = 'SOURCE_UNAVAILABLE'
    STORYBOARD_INVALID = 'STORYBOARD_INVALID'
    BUDGET_EXCEEDED = 'BUDGET_EXCEEDED'
    SCHEDULE_INVALID = 'SCHEDULE_INVALID'
    CLIP_MISSING = 'CLIP_MISSING'
    CLIP_INVALID = 'CLIP_INVALID'
    LOOK_INVALID = 'LOOK_INVALID'
    AUDIO_LENGTH = 'AUDIO_LENGTH'
    AUDIO_INVALID = 'AUDIO_INVALID'
    QUALITY_GATE = 'QUALITY_GATE'
    RULES = 'RULES'
    APPROVAL_STALE = 'APPROVAL_STALE'
    RIGHTS_BLOCKED = 'RIGHTS_BLOCKED'
    PUBLISH_BLOCKED = 'PUBLISH_BLOCKED'
    PUBLISH_FAILED = 'PUBLISH_FAILED'
    PUBLISH_UNKNOWN = 'PUBLISH_UNKNOWN'
    PUBLISH_PROCESSING = 'PUBLISH_PROCESSING'
    LLM_NOT_CONFIGURED = 'LLM_NOT_CONFIGURED'
    LLM_REQUEST_FAILED = 'LLM_REQUEST_FAILED'
    LLM_BAD_JSON = 'LLM_BAD_JSON'
    LLM_BAD_PLAN = 'LLM_BAD_PLAN'
class Stage(BaseModel):
    model_config = ConfigDict(extra='allow', frozen=True)
    stage: int
    name: str
    status: Status
    error_code: ErrorCode = ErrorCode.NONE
    detail: str = ''
    took_s: float = 0
class Report(Versioned):
    brief: str
    brief_sha256: str = ''
    status: Status
    error_code: ErrorCode = ErrorCode.NONE
    variants: str
    took_s: float
    stages: tuple[Stage, ...]
    forecast: dict[str, Any]
if TYPE_CHECKING:
    from .autopilot import Brief
class ShotTime(Strict):
    id: str
    first: int
    last: int
    @property
    def frames(self) -> int:
        return self.last - self.first + 1
class VoiceTime(Strict):
    id: str
    start_s: float
    end_s: float
    @model_validator(mode='after')
    def _check_span(self):
        if self.start_s < 0 or self.end_s <= self.start_s:
            raise ValueError(f'voice {self.id}: invalid non-positive span [{self.start_s}, {self.end_s}]')
        return self
class Timing(Strict):
    fps: int
    shots: tuple[ShotTime, ...]
    voice: tuple[VoiceTime, ...] = ()
    @property
    def total_frames(self) -> int:
        return self.shots[-1].last + 1
    @property
    def starts(self) -> list[int]:
        return [s.first for s in self.shots]
def resolve_timing(brief: Brief, variants: str='A') -> dict[str, Timing]:
    out = {}
    for v in variants:
        at, shots = (0, [])
        for s in (brief.hooks['AB'.index(v)], *brief.shots):
            _ = ((n := max(1, round(s.seconds * brief.fps))), shots.append(ShotTime(id=s.id, first=at, last=at + n - 1)))
            at += n
        out[v] = Timing(fps=brief.fps, shots=tuple(shots), voice=_voice(brief, v, shots))
    return out
def _voice(brief: Brief, variant: str, shots: list[ShotTime]) -> tuple[VoiceTime, ...]:
    _ = ((entries := []), (spans := {s.id: (s.first / brief.fps, (s.last + 1) / brief.fps) for s in shots}), (end := ((shots[-1].last + 1) / brief.fps)), (by_shot := {}))
    for s in brief.voiceover.segments if brief.voiceover else ():
        _ = ((pre := float(getattr(s, 'pre_lap_s', 0.0) or 0.0)), (tail := float(getattr(s, 'tail_over_s', 0.0) or 0.0)))
        if s.shot_id is None:
            a, b = (s.start_s, s.end_s)
            if b > end + 1e-06:
                raise ValueError(f'narration {s.id} ends at {b:g} s, film {variant} at {end:g} s')
            entries.append((s.id, a, b, pre, tail))
        else:
            _ = by_shot.setdefault(s.shot_id, []).append(s) if s.shot_id in spans else None
    gap = max(0.12, 2.0 / brief.fps)
    for shot_id, group in by_shot.items():
        shot_a, shot_b = spans[shot_id]
        if shot_b > end + 1e-06:
            raise ValueError(f'narration {group[-1].id} ends at {shot_b:g} s, film {variant} at {end:g} s')
        if len(group) == 1:
            _ = ((seg := group[0]), entries.append((seg.id, shot_a, shot_b, float(getattr(seg, 'pre_lap_s', 0.0) or 0.0), float(getattr(seg, 'tail_over_s', 0.0) or 0.0))))
            continue
        _ = ((k := len(group)), (shot_dur := (shot_b - shot_a)), (avail := (shot_dur - gap * (k - 1))))
        if avail <= 0:
            raise ValueError(f'shot {shot_id} ({shot_dur:.2f} s) is too short for {k}' + f' narration segments with {gap:.2f} s gaps in film {variant}')
        _ = ((weights := [max(0.001, speech_seconds(seg.text, seg.speed)) for seg in group]), (total_w := sum(weights)), (cur := shot_a))
        for i, (seg, w) in enumerate(zip(group, weights)):
            _ = ((seg_end := (shot_b if i == k - 1 else cur + avail * (w / total_w))), entries.append((seg.id, cur, seg_end, float(getattr(seg, 'pre_lap_s', 0.0) or 0.0), float(
              getattr(seg, 'tail_over_s', 0.0) or 0.0))), (cur := (seg_end + gap)))
    entries.sort(key=lambda x: (x[1], x[2]))
    for a, b in zip(entries, entries[1:]):
        if b[1] < a[2] - 1e-06:
            raise ValueError(f'narration {a[0]} and {b[0]} overlap in film {variant}')
    if not any((pre > 0.0 or tail > 0.0 for _, _, _, pre, tail in entries)):
        return tuple((VoiceTime(id=sid, start_s=a, end_s=b) for sid, a, b, _, _ in entries))
    _ = ((starts := [max(0.0, a - pre) for _, a, _, pre, _ in entries]), (ends := [min(end, b + tail) for _, _, b, _, tail in entries]), (min_durs := [min(0.1, (b - a) * 0.5) for
      _, a, b, _, _ in entries]), (n := len(entries)), (max_start := ([0.0] * n)), max_start.__setitem__(n - 1, ends[n - 1] - min_durs[n - 1]))
    for j in range(n - 2, -1, -1):
        _ = ((max_end_j := min(ends[j], max_start[j + 1])), max_start.__setitem__(j, max_end_j - min_durs[j]))
    for i in range(1, n):
        _ = ((prev_tail := entries[i - 1][4]), (cur_pre := entries[i][3]))
        if ends[i - 1] > starts[i]:
            _ = ((lo := (starts[i - 1] + min_durs[i - 1])), (hi := min(ends[i] - min_durs[i], max_start[i])), (target := (starts[i] if cur_pre > 0.0 and prev_tail == 0.0 else
              ends[i - 1] if prev_tail > 0.0 and cur_pre == 0.0 else (ends[i - 1] + starts[i]) * 0.5)), (cut := min(hi, max(lo, target))), ends.__setitem__(i - 1, cut),
              starts.__setitem__(i, cut))
    out = [VoiceTime(id=sid, start_s=max(0.0, min(a, end)), end_s=max(0.0, min(b, end))) for (sid, _, _, _, _), a, b in zip(entries, starts, ends)]
    for a, b in zip(out, out[1:]):
        if b.start_s < a.end_s - 1e-06:
            raise ValueError(f'narration {a.id} and {b.id} overlap in film {variant}')
    return tuple(out)
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
