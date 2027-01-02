from __future__ import annotations

import glob
import math
import os
import re
import subprocess
import time
import uuid
from collections import deque
from collections.abc import Sequence
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from typing import ClassVar, Literal, NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pydantic import Field, model_validator

from reelforge import hardware, memory
from reelforge.audio.words import Word, Words, glue, match_keywords
from reelforge.backends.base import SHA256, Quiet, Versioned
from reelforge.backends.threejs_fx import HEX, SafeArea, rgb
from reelforge.media import DRAFT, EncodeError, Encoder, contrast, decode, is_media, luminance, probe, sha256_file, software

from .grade import Look, graded
from .transitions import Transition, cross, cross_matte, own, own_matte

_ORIG_DECODE, _LOOKAHEAD_BUDGET_BYTES, MIN_CONTRAST, TARGET_CONTRAST, BEHIND_SUBJECT_MIN_VISIBLE, BEHIND_SUBJECT_MIN_LINE_VISIBLE, BEHIND_SUBJECT_VISIBLE_ALPHA, \
  BEHIND_SUBJECT_PURE_BG_ALPHA, FONTS, CJK, POP, SPRING_POP, EMPHASIS_POP, THIN = (decode, 400 * 1024 * 1024, 4.5, 5.2, 0.6, 0.5, 0.35, 0.1, (
  '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc', 'C:/Windows/Fonts/msjhbd.ttc', 'C:/Windows/Fonts/msjh.ttc',
  'C:/Windows/Fonts/msyh.ttc', '/System/Library/Fonts/PingFang.ttc', '/System/Library/Fonts/Hiragino Sans GB.ttc', '/System/Library/Fonts/STHeiti Medium.ttc'), re.compile(
  '[\\u1100-\\u11ff\\u2e80-\\u9fff\\ua960-\\ua97f\\uac00-\\ud7ff\\uf900-\\ufaff\\uff00-' '\\uffef\\U00020000-\\U0003ffff]'), (1.08, 1.16, 1.16, 1.08), (1.06, 1.22, 1.18, 1.09,
  1.03, 1.01), (1.1, 1.26, 1.21, 1.12, 1.05, 1.02), 2)
Backing, WordMotion = (Literal['box', 'edge_band', 'clean_shadow', 'outline'], Literal['none', 'pop', 'spring_pop', 'pill_sweep'])
PRESETS = {'bold_pop': {'backing': 'outline', 'word_motion': 'pop', 'size': 0.085}, 'cinema_minimal': {'color': '#F5F5F0', 'highlight_color': '#E6C97A', 'backing': 'edge_band',
  'size': 0.055}, 'pastel_ink': {'color': '#2B302C', 'highlight_color': '#A61C3C', 'backing': 'clean_shadow', 'size': 0.068}, 'handwritten_note': {'color': '#F5F7F2',
  'highlight_color': '#FFE066', 'backing': 'clean_shadow', 'size': 0.07}, 'anime_outline': {'color': '#FFFFFF', 'highlight_color': '#FFE03D', 'backing': 'outline', 'word_motion':
  'pop', 'size': 0.082}, 'ad_packshot': {'color': '#1F2421', 'highlight_color': '#0F5C4D', 'backing': 'box', 'size': 0.072}, 'vox_highlight': {'color': '#FFFFFF',
  'highlight_color': '#FFE03D', 'keyword_color': '#7DF9FF', 'backing': 'box', 'word_motion': 'pill_sweep', 'size': 0.072}, 'podcast_dual': {'color': '#F5F7FA', 'highlight_color':
  '#FFD166', 'backing': 'edge_band', 'word_motion': 'spring_pop', 'size': 0.074}, 'noir_type': {'color': '#F4F1EA', 'highlight_color': '#E8B949', 'backing': 'clean_shadow',
  'word_motion': 'none', 'size': 0.064}, 'kinetic_bold': {'color': '#FFFFFF', 'highlight_color': '#FFE03D', 'keyword_color': '#FF9F43', 'backing': 'outline', 'word_motion':
  'spring_pop', 'size': 0.086}, 'editorial_clean': {'color': '#FAFAFA', 'highlight_color': '#F2C96B', 'backing': 'clean_shadow', 'word_motion': 'none', 'size': 0.048}}
_HEX_RE = re.compile(HEX)
def preset(cls, d):
    if not isinstance(d, dict):
        return d
    out = dict(d)
    if (name := out.pop('preset', None)) is not None:
        if name not in PRESETS:
            raise ValueError(f"unknown preset {name!r}, choose {', '.join(PRESETS)}")
        out = PRESETS[name] | out
    if 'speaker_colors' in out:
        sc = out['speaker_colors']
        if sc is None or (isinstance(sc, dict) and len(sc) == 0):
            out['speaker_colors'] = None
        elif isinstance(sc, dict):
            cleaned = {}
            for spk, col in sc.items():
                if not isinstance(spk, str) or not spk.strip():
                    raise ValueError('speaker_colors keys must be non-empty speaker ids')
                if not isinstance(col, str) or not _HEX_RE.match(col):
                    raise ValueError(f'speaker_colors[{spk!r}] {col!r} is not a #RRGGBB hex color')
                cleaned[spk.strip()] = col
            out['speaker_colors'] = cleaned or None
    if 'keyword_color' in out:
        kc = out['keyword_color']
        if kc is None or (isinstance(kc, str) and (not kc.strip())):
            out['keyword_color'] = None
        elif isinstance(kc, str) and (not _HEX_RE.match(kc)):
            raise ValueError(f'keyword_color {kc!r} is not a #RRGGBB hex color')
    if 'keywords' in out and isinstance(out['keywords'], (list, tuple, set)):
        out['keywords'] = tuple(dict.fromkeys(k.strip() for k in out['keywords'] if isinstance(k, str) and k.strip()))
    is_karaoke = cls.__name__ == 'Captions' or out.get('mode') == 'karaoke'
    if not is_karaoke:
        return out
    _ = ((has_color := ('color' in out and isinstance(out['color'], str) and bool(_HEX_RE.match(out['color'])))), (has_hi := ('highlight_color' in out and isinstance(out[
      'highlight_color'], str) and bool(_HEX_RE.match(out['highlight_color'])))), (eff_color := (out['color'] if has_color else '#FFFFFF')), (l_color := float(luminance(rgb(
      eff_color)))), (dark_ink := (l_color <= 0.18)))
    if has_color and (not has_hi) and dark_ink:
        out['highlight_color'] = '#A61C3C'
    _ = ((checks := []), checks.append(('highlight_color', out['highlight_color'])) if has_hi else None, checks.append(('keyword_color', kc)) if (kc := out.get('keyword_color'))
      is not None and isinstance(kc, str) and _HEX_RE.match(kc) else None, checks.extend(((f'speaker_colors[{spk!r}]', col) for spk, col in sc.items())) if isinstance((
      sc := out.get('speaker_colors')), dict) else None)
    for label, col in checks:
        l_col = float(luminance(rgb(col)))
        if dark_ink != (l_col <= 0.18):
            raise ValueError(f'color {eff_color} (L={l_color:.3f}) and {label} {col} (L=' + f'{l_col:.3f}' +
              ') cross the 0.18 luminance polarity boundary and cannot share one backing')
    return out
class SpeedRampSpec(Quiet):
    curve: Literal['ease_in_out', 'punch_slow_mo', 'hero_ramp'] = 'ease_in_out'
    strength: float = Field(default=0.45, ge=0.0, le=0.85)
    shutter_blend: bool = True
def _speed_ramp_u(u: float, spec: SpeedRampSpec) -> float:
    _ = ((u := max(0.0, min(1.0, u))), (s := spec.strength))
    if spec.curve == 'ease_in_out':
        return max(0.0, min(1.0, u - s / (2.0 * math.pi) * math.sin(2.0 * math.pi * u)))
    return max(0.0, min(1.0, u + s / (2.0 * math.pi) * math.sin(2.0 * math.pi * u))) if spec.curve == 'punch_slow_mo' else max(0.0, min(1.0, (1.0 - s) * u + s * u * u))
class Cut(Quiet):
    id: str
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    source: Path
    trim: int = Field(default=0, ge=0)
    sha256: str | None = Field(default=None, pattern=SHA256)
    enter: Literal['cut', 'punch', 'dip', 'impact_shake', 'whip_zoom', 'spotlight_focus'] = 'cut'
    transition: Transition | None = None
    camera: Literal['locked', 'moving', '2d_plate'] = 'moving'
    cadence: Literal[1, 2, 3] = 1
    matte: Path | None = None
    matte_sha256: str | None = Field(default=None, pattern=SHA256)
    speed_ramp: SpeedRampSpec | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({'transition', 'cadence', 'matte', 'matte_sha256', 'speed_ramp'})
    @model_validator(mode='after')
    def _start(self):
        if self.transition and self.enter != 'cut':
            raise ValueError(f'cut {self.id}: give enter or transition, not both')
        if self.transition and self.transition.frames > self.frames:
            raise ValueError(f'cut {self.id}: the transition is longer than the shot')
        return self
    @property
    def frames(self) -> int:
        return self.last - self.first + 1
class Card(Quiet):
    text: str = ''
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    position: Literal['top', 'center', 'bottom'] = 'bottom'
    size: float = Field(default=0.06, ge=0.03, le=0.2)
    color: str = Field(default='#FFFFFF', pattern=HEX)
    backing: Backing = 'box'
    motion: Literal['none', 'rise', 'slam', 'stagger'] = 'none'
    motion_frames: int = Field(default=8, ge=2, le=48)
    mode: Literal['text', 'karaoke'] = 'text'
    words: Path | None = None
    highlight_color: str = Field(default='#FFC83D', pattern=HEX)
    word_motion: WordMotion = 'none'
    second_line: str = ''
    layer: Literal['top', 'behind_subject'] = 'top'
    speaker_colors: dict[str, str] | None = None
    keywords: tuple[str, ...] = ()
    keyword_color: str | None = Field(default=None, pattern=HEX)
    max_words_per_cue: int | None = Field(default=None, ge=1, le=12)
    font_weight: int | None = Field(default=None, ge=100, le=900)
    strip_trailing_punct: bool = False
    NEW: ClassVar[frozenset[str]] = frozenset({'mode', 'words', 'highlight_color', 'word_motion', 'second_line', 'layer', 'speaker_colors', 'keywords', 'keyword_color',
      'max_words_per_cue', 'font_weight', 'strip_trailing_punct'})
    _preset = model_validator(mode='before')(preset)
    @model_validator(mode='after')
    def _mode(self):
        if self.mode == 'karaoke':
            if not self.words or self.text or self.motion != 'none':
                raise ValueError('a karaoke card needs words, and neither text nor motion')
            if self.layer != 'top':
                raise ValueError("karaoke accessibility captions must stay on layer='top' and cannot use behind_subject")
        elif not self.text or self.words:
            raise ValueError('a card needs text; words is for mode karaoke')
        elif self.word_motion != 'none' or self.second_line or self.speaker_colors is not None or self.keywords or (self.keyword_color is not None) or (self.max_words_per_cue is
          not None):
            raise ValueError('word_motion, second_line, speaker_colors, keywords, keyword_color and max_words_per_cue are for mode karaoke')
        return self
    @property
    def settled(self) -> int:
        return self.first + (self.motion_frames if self.motion in ('rise', 'slam', 'stagger') else 0)
class Chapter(Quiet):
    title: str = Field(min_length=1)
    start_s: float = Field(ge=0)
    end_s: float | None = Field(default=None, gt=0)
    @model_validator(mode='after')
    def _bounds(self):
        if self.end_s is not None and self.end_s <= self.start_s:
            raise ValueError(f'chapter {self.title!r}: end_s ({self.end_s}) must exceed start_s ({self.start_s})')
        return self
class BrandOverlay(Quiet):
    watermark_text: str = ''
    watermark_position: Literal['top_left', 'top_right', 'bottom_left', 'bottom_right'] = 'top_right'
    end_card_title: str = ''
    end_card_cta: str = ''
    end_card_frames: int = Field(default=0, ge=0, le=300)
class SplitStreamSpec(Quiet):
    source: Path
    sha256: str | None = Field(default=None, pattern=SHA256)
    ratio: float = Field(default=0.38, ge=0.2, le=0.5)
    position: Literal['bottom', 'top'] = 'bottom'
    divider_px: int = Field(default=4, ge=0, le=12)
class Timeline(Quiet, Versioned):
    width: int = Field(default=1080, ge=16, multiple_of=2)
    height: int = Field(default=1920, ge=16, multiple_of=2)
    fps: int = Field(default=24, ge=1, le=60)
    total_frames: int = Field(ge=1)
    cuts: tuple[Cut, ...] = Field(min_length=1)
    cards: tuple[Card, ...] = ()
    safe_area: SafeArea = SafeArea()
    audio: Path | None = None
    audio_loop: bool = False
    sync_evidence: Literal['measured', 'by_construction'] = 'measured'
    look: Look | None = None
    chapters: tuple[Chapter, ...] = ()
    brand: BrandOverlay | None = None
    split_stream: SplitStreamSpec | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({'look', 'chapters', 'brand', 'split_stream'})
    @model_validator(mode='after')
    def _conserve(self):
        at = 0
        for c in self.cuts:
            if c.first != at or c.last < c.first:
                raise ValueError(f'cut {c.id} covers {c.first}..{c.last}, expected to start at {at}')
            at = c.last + 1
        if (t := self.cuts[0].transition) and t.handle:
            raise ValueError(f'cut {self.cuts[0].id} opens the film, so there is nothing to {t.kind} from')
        if at != self.total_frames:
            raise ValueError(f'cuts cover {at} frames, timeline declares {self.total_frames}')
        for i, a in enumerate(self.cards):
            if not a.first <= a.last < self.total_frames:
                raise ValueError(f'card {a.text!r} is outside the film')
            if a.settled > a.last:
                raise ValueError(f'card {a.text!r} ends before its motion does')
            if any(b.position == a.position and a.first <= b.last and (b.first <= a.last) for b in self.cards[i + 1:]):
                raise ValueError(f'card {a.text!r} overlaps another card at {a.position}')
            if a.layer == 'behind_subject':
                missing = [c.id for c in self.cuts if c.first <= a.last and a.first <= c.last and (c.matte is None)]
                if missing:
                    raise ValueError(f"card {a.text!r} uses layer='behind_subject' without Cut.matte on cuts {missing}")
        _ = ((total_s := (self.total_frames / self.fps)), (prev_start := (-1.0)), (prev_end := (-1.0)))
        for ch in self.chapters:
            if ch.start_s <= prev_start:
                raise ValueError(f'chapter {ch.title!r} start_s {ch.start_s} must strictly increase')
            if ch.start_s >= total_s:
                raise ValueError(f'chapter {ch.title!r} start_s {ch.start_s} is outside the film ({total_s:.3f} s)')
            if ch.end_s is not None and ch.end_s > total_s + 1e-06:
                raise ValueError(f'chapter {ch.title!r} end_s {ch.end_s} exceeds film duration ({total_s:.3f} s)')
            if prev_end >= 0 and ch.start_s < prev_end - 1e-06:
                raise ValueError(f'chapter {ch.title!r} overlaps previous chapter')
            _ = ((prev_start := ch.start_s), (prev_end := (ch.end_s if ch.end_s is not None else -1.0)))
        if self.brand and self.brand.end_card_frames > self.total_frames:
            raise ValueError(f'brand end_card_frames ({self.brand.end_card_frames}' + f') exceeds total_frames ({self.total_frames})')
        if self.split_stream is not None:
            _ = ((sub_h := max(16, round(self.height * self.split_stream.ratio) // 2 * 2)), (main_h := (self.height - sub_h)))
            if self.height < 32 or main_h < 16:
                raise ValueError('split_stream requires height >= 32 and main_h >= 16 (got height=' + f'{self.height}, main_h={main_h})')
        return self
    def handle(self, k: int) -> int:
        return ((t := (self.cuts[k + 1].transition if k + 1 < len(self.cuts) else None)), t.handle if t else 0)[-1]
    def source_errors(self) -> list[str]:
        out, used, facts = ([], {}, {})
        for k, c in enumerate(self.cuts):
            need, why = (c.frames + self.handle(k), f', {self.handle(k)} of them for the ' + f'{self.cuts[k + 1].transition.kind} into {self.cuts[k + 1].id}' if self.handle(k)
              else '')
            if not c.source.is_file():
                out.append(f'{c.id}: missing {c.source.name}')
                continue
            if not is_media(c.source):
                out.append(f'{c.id}: invalid media {c.source.name}')
                continue
            _ = out.append(f'{c.id}: hash mismatch {c.source.name}') if c.sha256 and sha256_file(c.source) != c.sha256 else None
            if c.source not in facts:
                facts[c.source] = probe(c.source)
            _ = ((info := facts[c.source]), out.append(f"{c.id}: source runs at {info['fps']}, timeline at {self.fps}") if info['fps'] != f'{self.fps}/1' else None, out.append(
              f"{c.id}: needs source frames {c.trim}..{c.trim + need - 1}{why}, file has {info['frames']}") if c.trim + need > info['frames'] else None, (span := range(c.trim,
              c.trim + need)))
            out += [f'{c.id}: replays frames of {i}' for i, s in used.get(c.source, []) if s.start < span.stop and span.start < s.stop]
            used.setdefault(c.source, []).append((c.id, span))
            if c.matte is not None:
                if not c.matte.is_file():
                    out.append(f'{c.id}: missing matte {c.matte.name}')
                elif not is_media(c.matte):
                    out.append(f'{c.id}: invalid matte {c.matte.name}')
                else:
                    _ = out.append(f'{c.id}: matte hash mismatch {c.matte.name}') if c.matte_sha256 and sha256_file(c.matte) != c.matte_sha256 else None
                    if c.matte not in facts:
                        facts[c.matte] = probe(c.matte)
                    _ = (
                        (minfo := facts[c.matte]),
                        out.append(f"{c.id}: matte runs at {minfo['fps']}, timeline at {self.fps}") if minfo["fps"] != f"{self.fps}/1" else None,
                        out.append(f"{c.id}: matte needs source frames {c.trim}..{c.trim + need - 1}, file has {minfo['frames']}")
                        if c.trim + need > minfo["frames"]
                        else None,
                    )
        out += self.look.errors() if self.look else []
        if self.split_stream is not None:
            ss = self.split_stream
            if not ss.source.is_file():
                out.append(f'split_stream: missing {ss.source.name}')
            elif not is_media(ss.source):
                out.append(f'split_stream: {ss.source.name} is not a video file')
            else:
                _ = out.append(f'split_stream: {ss.source.name} hash mismatch') if ss.sha256 and sha256_file(ss.source) != ss.sha256 else None
                try:
                    if ss.source not in facts:
                        facts[ss.source] = probe(ss.source)
                except (ValueError, RuntimeError):
                    out.append(f'split_stream: {ss.source.name} has no video stream')
        _ = out.append(f'missing audio {self.audio.name}') if self.audio and (not self.audio.is_file()) else None
        out += [f'missing words {f.name}' for f in dict.fromkeys(c.words for c in self.cards if c.words) if not f.is_file()]
        return out
def find_font() -> str:
    for f in (os.environ.get('REELFORGE_FONT'), *FONTS):
        if f and Path(f).is_file():
            return f
    raise FileNotFoundError('no CJK font found; set REELFORGE_FONT')
DEFAULT_VF_MIN_WEIGHT, DEFAULT_VF_LOCK_WEIGHT, _TRAILING_EDITORIAL_PUNCT = (300, 620, re.compile('[。，、]+$'))
def _strip_trailing_punct(text: str) -> str:
    return ((lines := [_TRAILING_EDITORIAL_PUNCT.sub('', ln.rstrip()) for ln in text.split('\n')]), (cleaned := '\n'.join(lines)), cleaned if cleaned.strip() else text)[-1]
def _apply_vf_weight(font: ImageFont.FreeTypeFont, weight: int | None) -> ImageFont.FreeTypeFont:
    try:
        axes = font.get_variation_axes()
    except (OSError, AttributeError, ValueError):
        return font
    if not axes:
        return font
    def _ax_name(ax: dict) -> str:
        return ((raw := ax.get('name', '')), raw.decode('utf-8', 'ignore').lower() if isinstance(raw, bytes) else str(raw).lower())[-1]
    wght_idx = next((i for i, ax in enumerate(axes) if _ax_name(ax) in ('weight', 'wght')), None)
    if wght_idx is None:
        return font
    _ = ((ax_w := axes[wght_idx]), (default_w := int(ax_w.get('default', 400))))
    if weight is None and default_w >= DEFAULT_VF_MIN_WEIGHT:
        return font
    _ = ((lo := int(ax_w.get('minimum', 100))), (hi := int(ax_w.get('maximum', 900))), (target := max(lo, min(hi, int(weight if weight is not None else DEFAULT_VF_LOCK_WEIGHT)))),
      (coords := [int(ax.get('default', 0)) for ax in axes]), coords.__setitem__(wght_idx, target))
    try:
        font.set_variation_by_axes(coords)
    except (OSError, AttributeError, ValueError):
        pass
    return font
@lru_cache(maxsize=96)
def _truetype_cached(font_file: str, size: int, weight: int | None=None) -> ImageFont.FreeTypeFont:
    return _apply_vf_weight(ImageFont.truetype(font_file, size), weight)
def load_font(text: str, size: int, path: str | None=None, weight: int | None=None) -> ImageFont.FreeTypeFont:
    try:
        return _truetype_cached(path or find_font(), size, weight)
    except FileNotFoundError:
        if CJK.search(text):
            raise
        return ImageFont.load_default(size)
def wrap(text: str, font: ImageFont.FreeTypeFont, width: float) -> list[str]:
    lines = []
    for para in text.split('\n'):
        line = ''
        for token in re.findall('[\\x21-\\x7e]+|.', para):
            if line and font.getlength(line + token) > width:
                _ = (lines.append(line.rstrip()), (line := ''))
            if line or token != ' ':
                line += token
        lines.append(line.rstrip())
    return [x for x in lines if x]
def wrap_words(words: list[str], font: ImageFont.FreeTypeFont, width: float) -> list[list[int]]:
    lines = [[]]
    for i in range(len(words)):
        _ = (lines.append([]) if lines[-1] and font.getlength(''.join(words[lines[-1][0]:i + 1]).rstrip()) > width else None, lines[-1].append(i))
    return lines
def captions(card: Card, fps: int) -> list[tuple[Card, tuple[Word, ...]]]:
    if card.mode == 'text':
        return [(card, ())]
    _ = ((words_obj := Words.model_validate_json(card.words.read_bytes())), (cues := (words_obj.cues(max_words=card.max_words_per_cue) if card.max_words_per_cue is not None else
      words_obj.cues())), (out := []))
    for cue in cues:
        if card.first <= (cue.start_s + cue.end_s) / 2 * fps < card.last + 1:
            _ = ((first := max(card.first, round(cue.start_s * fps), out[-1][0].last + 1 if out else 0)), (last := min(card.last, max(first, round(cue.end_s * fps) - 1))),
              out.append((card.model_copy(update={'first': first, 'last': last}), cue.words)) if first <= last else None)
    if not out:
        raise ValueError(f'{card.words.name} has no caption between frames {card.first} and {card.last}')
    return out
class Mask(NamedTuple):
    text: np.ndarray
    zone: np.ndarray
    backing: np.ndarray
    lit: int | None
    popped: bool
class CardLayer:
    def __init__(self, card: Card, tl: Timeline, font_path: str | None=None, words: tuple[Word, ...]=()):
        if (card.mode == 'karaoke') != bool(words):
            raise ValueError('a karaoke card is drawn caption by caption, see captions()')
        self.words, self.fps = (words, tl.fps)
        _ = (setattr(self, '_pop_curve', POP if card.word_motion == 'pop' else SPRING_POP if card.word_motion == 'spring_pop' else ()), setattr(self, '_emph_curve',
          EMPHASIS_POP if card.word_motion == 'spring_pop' else SPRING_POP), setattr(self, '_has_emphasis', bool(words) and any(w.emphasis for w in words)), setattr(self,
          'pill_sweep', bool(words) and card.word_motion == 'pill_sweep'), setattr(self, 'pop', bool(words) and (not self.pill_sweep) and (bool(self._pop_curve) or
          self._has_emphasis)), setattr(self, '_slotted', self.pop or self.pill_sweep), (card_text := (_strip_trailing_punct(card.text) if not words and
          card.strip_trailing_punct else card.text)), (tokens := (glue(w.word for w in words) if words else [])))
        if words and card.strip_trailing_punct and tokens:
            cleaned_last = _strip_trailing_punct(tokens[-1])
            if cleaned_last.strip():
                tokens[-1] = cleaned_last
        shown = ''.join(tokens).strip() if words else card_text
        w, h, sa = (tl.width, tl.height, tl.safe_area)
        x0, x1 = (round(sa.left * w), round((1 - sa.right) * w))
        (y0, y1), cur_frac = ((round(sa.top * h), round((1 - sa.bottom) * h)), card.size)
        _ = ((size := round(cur_frac * min(w, h))), (font := load_font(shown + card.second_line, size, font_path, weight=card.font_weight)), (missing := bytes(font.getmask(
          '\U0010fffe'))))
        if (bad := [c for c in shown + card.second_line if not c.isspace() and bytes(font.getmask(c)) == missing]):
            raise ValueError(f'font has no glyph for {bad}')
        def _measure(frac: float):
            _ = ((sz := round(frac * min(w, h))), (fnt := load_font(shown + card.second_line, sz, font_path, weight=card.font_weight)), (p_pad := round(sz * 0.4)), (
              rim_est := max(1, min(sz // 7, max(1, p_pad // 2)))), (near_est := max(1, sz // 20)), setattr(self, '_pill_pad_x', max(6, near_est + rim_est + 3, round(sz * 0.22))
              if self.pill_sweep else 0), setattr(self, '_pill_pad_y', max(5, near_est + rim_est + 2, round(sz * 0.16)) if self.pill_sweep else 0), (l_h := (max(round(sz * 1.6),
              sz + 2 * self._pill_pad_y + 4) if self.pill_sweep else round(sz * 1.6))), (scales := ({1.0, *self._pop_curve, *(self._emph_curve if self._has_emphasis else ())} if
              self.pop else {1.0})), setattr(self, '_fonts', {s: load_font(shown, round(sz * s), font_path, weight=card.font_weight) for s in scales} if self.pop else {1.0: fnt}))
            if words:
                rws, wd = self._slots(tokens, x1 - x0 - 2 * p_pad) if self._slotted else (wrap_words(tokens, fnt, x1 - x0 - 2 * p_pad), 0)
                lns = [''.join(tokens[i] for i in row).strip() for row in rws]
            else:
                rws, lns, wd = ([], wrap(card_text, fnt, x1 - x0 - 2 * p_pad), 0)
            return ((sm := round(sz * 0.62)), (und := (load_font(card.second_line, sm, font_path, weight=card.font_weight) if card.second_line else None)), (secs := (wrap(
              card.second_line, und, x1 - x0 - 2 * p_pad) if und else [])), (wd := (max([wd or max(fnt.getlength(x) for x in lns), *(und.getlength(x) for x in secs)]) + 2 *
              p_pad)), (tl_h := (l_h * len(lns) + round(sm * 1.6) * len(secs) + 2 * (p_pad // 2))), (sz, fnt, p_pad, l_h, rws, lns, sm, und, secs, wd, tl_h))[-1]
        size, font, pad, lh, rows, lines, small, under, seconds, wide, tall = _measure(cur_frac)
        while wide > x1 - x0 and cur_frac > 0.045 + 1e-09:
            cur_frac = max(0.045, min(cur_frac - 0.005, cur_frac * (x1 - x0) / max(wide, 1.0)))
            size, font, pad, lh, rows, lines, small, under, seconds, wide, tall = _measure(cur_frac)
        if wide > x1 - x0 or tall > y1 - y0:
            raise ValueError(f'card {shown!r} does not fit the safe area')
        top = y0 if card.position == 'top' else (y0 + y1 - tall) // 2 if card.position == 'center' else y1 - tall
        self.card, self.shown, self.color = (card, shown, np.array(rgb(card.color), np.float64))
        _ = (setattr(self, '_hi_rgb', np.array(rgb(card.highlight_color), np.float64)), setattr(self, '_hi_bgr', self._hi_rgb[::-1]), (kw_flags := (match_keywords(words,
          card.keywords) if words else ())))
        self._word_hex: list[str] = []
        self.word_groups: list[str] = []
        for k, wd_obj in enumerate(words):
            if kw_flags[k]:
                _ = (self._word_hex.append(card.keyword_color or card.highlight_color), self.word_groups.append('keyword'))
            elif card.speaker_colors and wd_obj.speaker in card.speaker_colors:
                _ = (self._word_hex.append(card.speaker_colors[wd_obj.speaker]), self.word_groups.append(f'speaker:{wd_obj.speaker}'))
            else:
                _ = (self._word_hex.append(card.color), self.word_groups.append('text'))
        self._custom_word_bgr: list[tuple[int, np.ndarray]] = [(k, np.array(rgb(hx), np.float64)[::-1]) for k, hx in enumerate(self._word_hex) if hx != card.color]
        _ = ((seen_hex := [card.color]), seen_hex.append(card.highlight_color) if words and (not self.pill_sweep) and (card.highlight_color not in seen_hex) else None)
        for hx in self._word_hex:
            _ = seen_hex.append(hx) if hx not in seen_hex else None
        _ = (setattr(self, 'colors', [np.array(rgb(hx), np.float64) for hx in seen_hex]), setattr(self, 'pill_fill_rgb', self._hi_rgb), setattr(self, 'pill_fill_bgr',
          self._hi_bgr))
        if self.pill_sweep:
            _ = ((l_pill := float(luminance(self.pill_fill_rgb))), (dark_ink := np.array([17.0, 17.0, 17.0], np.float64)), (light_ink := np.array([255.0, 255.0, 255.0],
              np.float64)), (c_dark := float(contrast(float(luminance(dark_ink)), l_pill))), (c_light := float(contrast(float(luminance(light_ink)), l_pill))), setattr(self,
              'pill_ink', dark_ink if c_dark >= c_light else light_ink), setattr(self, 'pill_under', 0.0 if float(luminance(self.pill_ink)) > 0.18 else 255.0), setattr(self,
              '_pill_contrast', max(c_dark, c_light)))
        else:
            _ = (setattr(self, 'pill_ink', self._hi_rgb), setattr(self, 'pill_under', 0.0), setattr(self, '_pill_contrast', np.inf))
        self.spots: list[tuple[slice, slice]] = [(slice(0), slice(0))] * len(words)
        _ = (setattr(self, 'under', 0.0 if luminance(self.color) > 0.18 else 255.0), setattr(self, 'box', (x0, y0, x1, y1)), setattr(self, '_image', Image.new('L', (w, h))), (
          d := ImageDraw.Draw(self._image)), (back := np.zeros((h, w), np.float32)))
        self.lines: list[tuple[int, int, int, int]] = []
        self.windows: list[int] = []
        self._at: list[tuple[int, int]] = [(0, 0)] * len(words)
        self._pills: list[tuple[tuple[int, int, int, int], np.ndarray]] = []
        cx = (x0 + x1) / 2
        def line_box(l, t, r, b, window):
            _ = (self.lines.append((max(l, 0), max(t, 0), min(r, w), min(b, h))), self.windows.append(window))
            back[max(t - pad // 2, 0):b + pad // 2, max(l - pad // 2, 0):r + pad // 2] = 1
        for i, line in enumerate(lines):
            cy = top + pad // 2 + (i + 0.5) * lh
            if self._slotted:
                line_box(*self._place(rows[i], x0 + x1, int(top) + pad // 2 + i * lh + lh // 2, lh), size)
                if self.pill_sweep:
                    _ = [d.text(self._at[k], self._tokens[k], font=font, fill=255, anchor='mm') for k in rows[i]]
                continue
            _ = (d.text((cx, cy), line, font=font, fill=255, anchor='mm'), line_box(*(round(v) for v in d.textbbox((cx, cy), line, font=font, anchor='mm')), size))
            if words:
                _ = ((edges := ([round(cx - font.getlength(line) / 2 + font.getlength(''.join(tokens[rows[i][0]:k]).lstrip())) for k in rows[i]] + [w])), edges.__setitem__(0, 0))
                for k, a, z in zip(rows[i], edges, edges[1:]):
                    self.spots[k] = (slice(max(round(cy - lh / 2), 0), round(cy + lh / 2)), slice(a, z))
        for i, line in enumerate(seconds):
            _ = ((cy := (top + pad // 2 + len(lines) * lh + (i + 0.5) * round(small * 1.6))), d.text((cx, cy), line, font=under, fill=255, anchor='mm'), line_box(*(round(v) for
              v in d.textbbox((cx, cy), line, font=under, anchor='mm')), small))
        if self.pill_sweep:
            radius = max(3, min(self._pill_pad_x, self._pill_pad_y, round(size * 0.22)))
            for k in range(len(words)):
                (ax, ay), (bl, bt, br, bb) = (self._at[k], self._extent(self._tokens[k], 1.0))
                (px0, py0), (px1, py1) = ((max(0, ax + bl - self._pill_pad_x), max(0, ay + bt - self._pill_pad_y)), (min(w, ax + br + self._pill_pad_x), min(h, ay + bb +
                self._pill_pad_y)))
                _ = ((pim := Image.new('L', (max(1, px1 - px0), max(1, py1 - py0)), 0)), ImageDraw.Draw(pim).rounded_rectangle((0, 0, pim.width - 1, pim.height - 1),
                radius=radius, fill=255), self._pills.append(((px0, py0, px1, py1), np.asarray(pim, np.float32) / 255.0)))
        _ = (setattr(self, 'rim', max(1, min(size // 7, max(1, pad // 2)))), setattr(self, 'near', max(1, size // 20)), setattr(self, 'stroke', max(2, round(size * 0.12))),
          setattr(self, 'thin', self.stroke - 1 - self.near < THIN), setattr(self, '_reach', max(self.near, self.rim, self.stroke) + 1), (whole := (slice(0, h), slice(0, w))),
          setattr(self, '_base', np.asarray(self._image, np.uint8)), (letters := self._letters(whole, None, 1.0)), setattr(self, 'text', letters.astype(np.float32) / 255))
        if card.backing == 'box':
            _ = ((sigma := (size * 0.22)), setattr(self, 'backing', _roi_op(back, max(4, math.ceil(sigma * 4.5) + 2), lambda b: np.maximum(b, np.clip(cv2.GaussianBlur(b, (0, 0),
              sigma) * 1.6, 0, 1)))))
        elif card.backing == 'edge_band':
            self.backing = self._band(card.position, min(b[1] for b in self.lines) - pad, max(b[3] for b in self.lines) + pad, size * 3.2, w, h)
        elif card.backing == 'clean_shadow':
            most = letters.copy()
            for k in range(len(words) if self.pop else 0):
                _ = [self._paste(most, whole, k, s) for s in set(self._curve_for(k))]
            _ = ((sigma := (size * 0.3)), (r_pad := max(2 * self.rim + 2, math.ceil(sigma * 4.5) + 2 * self.rim + 4)), setattr(self, 'backing', _roi_op(most, r_pad, lambda m:
              np.maximum(_grown(m, self.rim + 2), np.clip(cv2.GaussianBlur(_grown(m, 2 * self.rim), (0, 0), sigma) * 1.15, 0, 1)))))
        else:
            self.backing = _roi_op(letters, self.stroke + 2, lambda m: _outline(m, self.stroke))
        _ = (setattr(self, 'zone', self._zone(letters)), setattr(self, 'shift', round(size * 0.6) if card.motion in ('rise', 'stagger') else 0), (slam_pad := (round(size * 0.35)
          if card.motion == 'slam' else 0)))
        ys, xs = np.nonzero((self.backing > 0.004) | (self.text > 0))
        _ = ((area := [max(0, int(ys.min()) - slam_pad), min(h, int(ys.max()) + 1 + self.shift + slam_pad), max(0, int(xs.min()) - slam_pad), min(w, int(xs.max()) + 1 + slam_pad)]
          ), setattr(self, '_tiles', [self._tile(k) for k in range(len(words))] if self.pop else []))
        for y, x in self._tiles:
            area = [min(area[0], y.start), max(area[1], y.stop), min(area[2], x.start), max(area[3], x.stop)]
        for (px0, py0, px1, py1), _ in self._pills:
            area = [min(area[0], py0), max(area[1], py1), min(area[2], px0), max(area[3], px1)]
        _ = (setattr(self, 'crop', (slice(*area[:2]), slice(*area[2:]))), setattr(self, 'alpha', 0.0))
        self._still: tuple[np.ndarray, np.ndarray] | None = None
        self._still_bg: tuple[np.ndarray, np.ndarray] | None = None
        self._still_fg: tuple[np.ndarray, np.ndarray] | None = None
        self._lit: int | None = None
        self._lit_fg: int | None = None
        self._popped: tuple[int, float] | None = None
        self._kept: tuple[np.ndarray, ...] = ()
        self._mixed: dict = {}
    def _curve_for(self, k: int) -> tuple[float, ...]:
        return self._emph_curve if self.pop and 0 <= k < len(self.words) and self.words[k].emphasis else self._pop_curve
    def _scales_for(self, k: int) -> tuple[float, ...]:
        return (1.0, *dict.fromkeys(self._curve_for(k))) if self.pop else (1.0,)
    def _extent(self, word: str, scale: float) -> tuple[int, int, int, int]:
        l, t, r, b = self._fonts[scale].getbbox(word, anchor='mm')
        return (math.floor(l) - 1, math.floor(t) - 1, math.ceil(r) + 1, math.ceil(b) + 1)
    def _slots(self, tokens: list[str], width: int) -> tuple[list[list[int]], int]:
        self._tokens = [t.strip() for t in tokens]
        self._sprites: dict[tuple[int, float], tuple[np.ndarray, int, int]] = {}
        _ = ((font := self._fonts[1.0]), setattr(self, '_room', []))
        for k, (t, token) in enumerate(zip(self._tokens, tokens)):
            boxes, half = ([self._extent(t, s) for s in self._scales_for(k)], math.ceil(font.getlength(t) / 2))
            _ = ((l_ext := (max(half, *(-b[0] for b in boxes)) + self._pill_pad_x)), (r_ext := (max(half, *(b[2] for b in boxes)) + self._pill_pad_x)), (gap := (round(
              font.getlength(' ')) if token[-1].isspace() else 2 if self.pill_sweep else 0)), self._room.append((l_ext, r_ext, gap)))
        rows, at, widest = ([[]], 0, 0)
        for i, (l, r, gap) in enumerate(self._room):
            if rows[-1] and at + l + r > width:
                _ = (rows.append([]), (at := 0))
            _ = (rows[-1].append(i), (widest := max(widest, at + l + r)))
            at += l + r + gap
        return (rows, widest)
    def _place(self, row: list[int], twice_center: int, cy: int, lh: int) -> tuple[int, int, int, int]:
        x = left = (twice_center - sum((l + r + gap for l, r, gap in (self._room[k] for k in row))) + self._room[row[-1]][2]) // 2
        for k in row:
            l, r, gap = self._room[k]
            _ = (self._at.__setitem__(k, (x + l, cy)), self.spots.__setitem__(k, (slice(max(cy - lh // 2, 0), cy + lh - lh // 2), slice(max(x, 0), x + l + r))))
            x += l + r + gap
        return ((boxes := [self._extent(self._tokens[k], s) for k in row for s in self._scales_for(k)]), (left, cy + min(b[1] for b in boxes) - self._pill_pad_y, x - gap, cy +
          max(b[3] for b in boxes) + self._pill_pad_y))[-1]
    def pill_in(self, lit: int | None, area: tuple[slice, slice]) -> np.ndarray:
        _ = ((h_a := max(0, area[0].stop - area[0].start)), (w_a := max(0, area[1].stop - area[1].start)), (out := np.zeros((h_a, w_a), np.float32)))
        if not self.pill_sweep or lit is None or lit >= len(self._pills):
            return out
        (px0, py0, px1, py1), tile = self._pills[lit]
        oy0, ox0 = (area[0].start, area[1].start)
        (a0, a1), (b0, b1) = ((max(py0, oy0), min(py1, area[0].stop)), (max(px0, ox0), min(px1, area[1].stop)))
        if a0 < a1 and b0 < b1:
            out[a0 - oy0:a1 - oy0, b0 - ox0:b1 - ox0] = tile[a0 - py0:a1 - py0, b0 - px0:b1 - px0]
        return out
    def _sprite(self, k: int, scale: float) -> tuple[np.ndarray, int, int]:
        if (k, scale) not in self._sprites:
            l, t, r, b = self._extent(self._tokens[k], scale)
            _ = ((im := Image.new('L', (r - l, b - t))), ImageDraw.Draw(im).text((-l, -t), self._tokens[k], font=self._fonts[scale], fill=255, anchor='mm'),
              self._sprites.__setitem__((k, scale), (np.asarray(im), l, t)))
        return self._sprites[k, scale]
    def _paste(self, out: np.ndarray, area: tuple[slice, slice], k: int, scale: float) -> None:
        ink, dx, dy = self._sprite(k, scale)
        y, x = (self._at[k][1] + dy - area[0].start, self._at[k][0] + dx - area[1].start)
        a, b, c, d = (max(y, 0), min(y + ink.shape[0], out.shape[0]), max(x, 0), min(x + ink.shape[1], out.shape[1]))
        _ = np.maximum(out[a:b, c:d], ink[a - y:b - y, c - x:d - x], out=out[a:b, c:d]) if a < b and c < d else None
    def _letters(self, area: tuple[slice, slice], lit: int | None, scale: float) -> np.ndarray:
        return ((out := self._base[area].copy()), [self._paste(out, area, k, scale if k == lit else 1.0) for k in range(len(self.words) if self.pop else 0)], out)[-1]
    def _tile(self, k: int) -> tuple[slice, slice]:
        boxes, (x, y), (h, w), m = ([self._extent(self._tokens[k], s) for s in self._scales_for(k)], self._at[k], self.text.shape, self._reach)
        return (slice(max(y + min(b[1] for b in boxes) - m, 0), min(y + max(b[3] for b in boxes) + m, h)), slice(max(x + min(b[0] for b in boxes) - m, 0), min(x + max(b[2]
          for b in boxes) + m, w)))
    def _zone(self, letters: np.ndarray) -> np.ndarray:
        def _compute(sub: np.ndarray) -> np.ndarray:
            z = cv2.dilate((sub > 0).astype(np.uint8), np.ones((2 * self.near + 1,) * 2, np.uint8)) == 0
            if self.card.backing == 'clean_shadow':
                z &= _grown(sub, self.rim) > 0
            elif self.card.backing == 'outline':
                z &= _grown(sub, self.stroke + self.rim if self.thin else self.stroke - 1) > 0
            return z
        return ((outside := (False if self.card.backing in ('clean_shadow', 'outline') else True)), (pad := (max(self.near, self.rim, self.stroke + self.rim) + 2)), _roi_op(
          letters, pad, _compute, fill=outside, dtype=bool))[-1]
    def mask_at(self, index: int | None) -> Mask:
        _ = ((lit := (self.spoken(index) if self.words and index is not None else None)), (scale := 1.0))
        if self.pop and lit is not None:
            curve = self._curve_for(lit)
            if curve:
                _ = ((begin := math.ceil(self.words[lit].start_s * self.fps - 0.5)), (step := max(0, (index - begin) * 24 // self.fps)), (scale := (curve[step] if step < len(
                curve) else 1.0)))
        now = (lit, scale) if scale != 1.0 else None
        if now != self._popped:
            if self._popped:
                area = self._tiles[self._popped[0]]
                if self.card.backing == 'outline':
                    self.text[area], self.zone[area], self.backing[area] = self._kept
                else:
                    self.text[area], self.zone[area] = self._kept
            if now:
                area, (h, w), m = (self._tiles[lit], self.text.shape, self._reach)
                _ = (setattr(self, '_kept', tuple(x[area].copy() for x in ((self.text, self.zone, self.backing) if self.card.backing == 'outline' else (self.text, self.zone)))),
                (around := (slice(max(area[0].start - m, 0), min(area[0].stop + m, h)), slice(max(area[1].start - m, 0), min(area[1].stop + m, w)))), (inside := tuple((slice(
                a.start - b.start, a.stop - b.start) for a, b in zip(area, around)))), (letters := self._letters(around, lit, scale)))
                self.text[area], self.zone[area] = (letters[inside].astype(np.float32) / 255, self._zone(letters)[inside])
                if self.card.backing == 'outline':
                    self.backing[area] = _outline(letters, self.stroke)[inside]
            self._popped = now
        return Mask(self.text, self.zone, self.backing, lit, now is not None)
    def spoken(self, index: int) -> int | None:
        return ((at := ((index + 0.5) / self.fps)), next((i for i, w in enumerate(self.words) if w.start_s <= at < w.end_s), None))[-1]
    @staticmethod
    def _band(position: str, top: float, bottom: float, ramp: float, w: int, h: int) -> np.ndarray:
        return ((y := np.arange(h, dtype=np.float32)), (above := (np.clip((y - (top - ramp)) / ramp, 0, 1) if position != 'top' else np.ones(h, np.float32))), (below := (np.clip((
          bottom + ramp - y) / ramp, 0, 1) if position != 'bottom' else np.ones(h, np.float32))), (t := np.minimum(above, below)), np.broadcast_to((t * t * (3 - 2 * t)).astype(
          np.float32)[:, None], (h, w)))[-1]
    def measure_behind_visibility(self, alpha_fg: np.ndarray, index: int | None=None) -> tuple[float, list[float]]:
        _ = ((m := self.mask_at(index)), (vis_mask := (alpha_fg < BEHIND_SUBJECT_VISIBLE_ALPHA)), (core_all := (m.text > 0.5)), (total_px := int(core_all.sum())), (
          total_ratio := (float((core_all & vis_mask).sum() / total_px) if total_px > 0 else 0.0)), (line_ratios := []))
        for x0, y0, x1, y1 in self.lines:
            _ = ((lc := core_all[y0:y1, x0:x1]), (lpx := int(lc.sum())), line_ratios.append(float((lc & vis_mask[y0:y1, x0:x1]).sum() / lpx)) if lpx > 0 else None)
        return ((line_ratios := ([total_ratio] if not line_ratios else line_ratios)), (total_ratio, line_ratios))[-1]
    def worst(self, frame_bgr: np.ndarray, alpha: float, index: int | None=None, alpha_fg: np.ndarray | None=None) -> float | None:
        (texts, m), (low, seen), q, vis_all = (([luminance(c) for c in self.colors], self.mask_at(index)), (np.inf, False), 0.98 if self.under == 0 else 0.02, alpha_fg <
          BEHIND_SUBJECT_VISIBLE_ALPHA if alpha_fg is not None else None)
        for (x0, y0, x1, y1), window in zip(self.lines, self.windows):
            x0, y0, x1, y1 = (max(x0 - self.rim, 0), max(y0 - self.rim, 0), x1 + self.rim, y1 + self.rim)
            _ = ((frame_rgb := frame_bgr[y0:y1, x0:x1, ::-1].astype(np.float32)), (solid := (alpha * m.backing[y0:y1, x0:x1, None] if self.card.backing == 'outline' else alpha)),
              (bg_card_rgb := (frame_rgb * (1.0 - solid) + self.under * solid)), (zone := m.zone[y0:y1, x0:x1]))
            if alpha_fg is not None:
                _ = ((fg := np.clip(alpha_fg[y0:y1, x0:x1], 0.0, 1.0)[..., None]), (eff_bg := np.rint(fg * frame_rgb + (1.0 - fg) * bg_card_rgb).astype(np.uint8)), (
                lum := luminance(eff_bg)), (vis := vis_all[y0:y1, x0:x1]), (core_vis := ((m.text[y0:y1, x0:x1] > 0.98) & vis)), (zone_vis := (zone & vis)), (ink_lums := [
                luminance(np.rint(fg * frame_rgb + (1.0 - fg) * c.astype(np.float32)).astype(np.uint8)) for c in self.colors]))
                for x in range(0, max(1, x1 - x0 - window // 2), max(1, window // 2)):
                    cw = core_vis[:, x:x + window]
                    if not cw.any():
                        continue
                    _ = ((zw := zone_vis[:, x:x + window]), (part := lum[:, x:x + window][zw]))
                    part = lum[:, x:x + window][zone[:, x:x + window]] if not part.size else part
                    if not part.size:
                        return 0.0
                    _ = (
                        (seen := True),
                        (idx_f := (q * (part.size - 1))),
                        (lo_i := int(idx_f)),
                        (hi_i := min(lo_i + 1, part.size - 1)),
                        (p := np.partition(part, (lo_i, hi_i))),
                        (ground := (float(p[lo_i]) + (float(p[hi_i]) - float(p[lo_i])) * (idx_f - lo_i))),
                    )
                    for il in ink_lums:
                        _ = ((ink_med := float(np.median(il[:, x:x + window][cw]))), (low := min(low, float(contrast(ink_med, ground)))))
                continue
            _ = ((bg := np.rint(bg_card_rgb).astype(np.uint8)), (lum := luminance(bg)))
            for x in range(0, max(1, x1 - x0 - window // 2), max(1, window // 2)):
                _ = ((part := lum[:, x:x + window][zone[:, x:x + window]]), (n := part.size))
                if n:
                    _ = (
                        (seen := True),
                        (idx_f := (q * (n - 1))),
                        (lo := int(idx_f)),
                        (hi := min(lo + 1, n - 1)),
                        (p := np.partition(part, (lo, hi))),
                        (ground := (float(p[lo]) + (float(p[hi]) - float(p[lo])) * (idx_f - lo))),
                        (low := min(low, *(float(contrast(t, ground)) for t in texts))),
                    )
        if not seen:
            return None if alpha_fg is not None else 0.0
        return ((low := (min(low, self._pill_contrast) if self.pill_sweep else low)), low)[-1]
    def solve(self, frames) -> float:
        again, step = (frames if callable(frames) else lambda: frames, 20 if self.card.backing == 'outline' else 0)
        for i, f in enumerate(again(), self.card.first):
            c = self.worst(f, step * 0.05, i)
            if c is not None and c < TARGET_CONTRAST:
                step, _ = _raise_step(self, f, step, i, None, self.card, self.words)
        self.alpha, self._still, self._still_bg, self._still_fg = (step * 0.05, None, None, None)
        return (self._mixed.clear(), min((self.worst(f, self.alpha, i) for i, f in enumerate(again(), self.card.first))))[-1]
    def draw_behind(self, frame: np.ndarray, alpha_fg: np.ndarray, index: int | None=None, *, orig_fg: np.ndarray | None=None) -> None:
        lit = self.mask_at(index).lit
        if lit != self._lit:
            self._lit, self._still = (lit, None)
        if index is None or index >= self.card.settled:
            _ = (setattr(self, '_still', self._still or self._mix(1.0, self.crop, lit)), (now := self._still))
        else:
            _ = ((u := ((index - self.card.first + 1) / (self.card.motion_frames + 1))), (now := self._mix(1 - (1 - u) ** 3, self.crop, lit, progress=u)))
        _ = ((fg_src := (orig_fg if orig_fg is not None else frame)[self.crop]), (bg_card := _over(frame[self.crop], now)), (fg := np.clip(alpha_fg[self.crop], 0.0, 1.0)[...,
          None]), frame.__setitem__(self.crop, np.rint(fg * fg_src.astype(np.float32) + (1.0 - fg) * bg_card.astype(np.float32)).astype(np.uint8)))
    def draw(self, frame: np.ndarray, index: int | None=None) -> None:
        if self.pop:
            return self._draw_pop(frame, index)
        lit = self.mask_at(index).lit
        if lit != self._lit:
            self._lit, self._still = (lit, None)
        if index is None or index >= self.card.settled:
            _ = (setattr(self, '_still', self._still or self._mix(1.0, self.crop, lit)), (now := self._still))
        else:
            _ = ((u := ((index - self.card.first + 1) / (self.card.motion_frames + 1))), (now := self._mix(1 - (1 - u) ** 3, self.crop, lit, progress=u)))
        frame[self.crop] = _over(frame[self.crop], now)
    def _draw_pop(self, frame: np.ndarray, index: int | None) -> None:
        if self._still is None:
            _ = (self.mask_at(None), setattr(self, '_still', self._mix(1.0, self.crop, None)))
        m = self.mask_at(index)
        if m.lit != self._lit:
            _ = (setattr(self, '_lit', m.lit), self._mixed.clear())
        if m.lit is not None:
            tile, key = (self._tiles[m.lit], self._popped)
            if key not in self._mixed:
                self._mixed[key] = self._mix(1.0, tile, m.lit)
            word = _over(frame[tile], self._mixed[key])
        frame[self.crop] = _over(frame[self.crop], self._still)
        if m.lit is not None:
            frame[tile] = word
    def _entry_state(self, ease: float, area: tuple[slice, slice], *, progress: float | None=None) -> tuple[np.ndarray, float]:
        _ = ((t := self.text[area]), (back_ease := ease))
        if ease < 1:
            u = ease if progress is None else progress
            if self.card.motion == 'slam':
                _ = ((scale := (1.0 + 0.35 * (1.0 - u) ** 2 - 0.04 * math.sin(math.pi * u) * (1.0 - u))), (back_ease := min(1.0, u * 2.0)))
                th, tw = t.shape[:2]
                _ = ((mat := cv2.getRotationMatrix2D((tw / 2.0, th / 2.0), 0.0, scale)), (t := (cv2.warpAffine(t, mat, (tw, th), flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) * back_ease)))
            elif self.card.motion == 'stagger':
                out_t, (oy0, ox0) = (np.zeros_like(t), (area[0].start, area[1].start))
                if len(self.lines) > 1:
                    n_parts = len(self.lines)
                    for li, (lx0, ly0, lx1, ly1) in enumerate(self.lines):
                        _ = ((t0 := (li / n_parts * 0.5)), (lu := min(1.0, max(0.0, (u - t0) / 0.5))))
                        if lu <= 0.0:
                            continue
                        le, (sy0, sy1), (sx0, sx1) = (1.0 - (1.0 - lu) ** 3, (max(0, ly0 - oy0), min(t.shape[0], ly1 - oy0)), (max(0, lx0 - ox0), min(t.shape[1], lx1 - ox0)))
                        if sy0 < sy1 and sx0 < sx1:
                            _ = (
                                (down := round(self.shift * (1.0 - le))),
                                (dst0 := min(t.shape[0], sy0 + down)),
                                (dst1 := min(t.shape[0], sy1 + down)),
                                (take := (dst1 - dst0)),
                                np.maximum(out_t[dst0:dst1, sx0:sx1], t[sy0 : sy0 + take, sx0:sx1] * le, out=out_t[dst0:dst1, sx0:sx1]) if take > 0 else None,
                            )
                else:
                    lx0, ly0, lx1, ly1 = self.lines[0]
                    (sx0, sx1), (sy0, sy1), n_chunks = ((max(0, lx0 - ox0), min(t.shape[1], lx1 - ox0)), (max(0, ly0 - oy0), min(t.shape[0], ly1 - oy0)), 3)
                    span_w = max(1, sx1 - sx0)
                    for ci in range(n_chunks):
                        _ = ((t0 := (ci / n_chunks * 0.45)), (lu := min(1.0, max(0.0, (u - t0) / 0.55))))
                        if lu <= 0.0:
                            continue
                        _ = ((le := (1.0 - (1.0 - lu) ** 3)), (cx0 := (sx0 + ci * span_w // n_chunks)), (cx1 := (sx0 + (ci + 1) * span_w // n_chunks)))
                        if cx0 < cx1 and sy0 < sy1:
                            _ = (
                                (down := round(self.shift * (1.0 - le))),
                                (dst0 := min(t.shape[0], sy0 + down)),
                                (dst1 := min(t.shape[0], sy1 + down)),
                                (take := (dst1 - dst0)),
                                np.maximum(out_t[dst0:dst1, cx0:cx1], t[sy0 : sy0 + take, cx0:cx1] * le, out=out_t[dst0:dst1, cx0:cx1]) if take > 0 else None,
                            )
                t = out_t
            else:
                _ = ((down := round(self.shift * (1 - ease))), (t := (np.pad(t, ((down, 0), (0, 0)))[:len(t)] * ease)))
        return (t, back_ease)
    def _ink_map(self, area: tuple[slice, slice], shape_hw: tuple[int, int], lit: int | None) -> np.ndarray:
        ink = self.color[::-1]
        if self._custom_word_bgr or lit is not None:
            ink = np.broadcast_to(ink, (*shape_hw, 3)).copy()
            for k, bgr in self._custom_word_bgr:
                y, x = (slice(max(s.start - o.start, 0), max(s.stop - o.start, 0)) for s, o in zip(self.spots[k], area))
                if y.start < y.stop and x.start < x.stop:
                    ink[y, x] = bgr
            if lit is not None:
                y, x = (slice(max(s.start - o.start, 0), max(s.stop - o.start, 0)) for s, o in zip(self.spots[lit], area))
                if y.start < y.stop and x.start < x.stop:
                    ink[y, x] = self.pill_ink[::-1] if self.pill_sweep else self._hi_bgr
        return ink
    def draw_backing(self, frame: np.ndarray, index: int | None=None, *, protect: np.ndarray | None=None) -> None:
        _ = (self.mask_at(index), (settled := (index is None or index >= self.card.settled)))
        if settled and protect is None and (not (self.pop and self.card.backing == 'outline')):
            if self._still_bg is None:
                _ = ((a := (self.backing[self.crop] * self.alpha)[..., None]), setattr(self, '_still_bg', (np.repeat(1.0 - a, 3, axis=2).astype(np.float32), np.repeat(self.under *
                a, 3, axis=2).astype(np.float32))))
            return (frame.__setitem__(self.crop, _over(frame[self.crop], self._still_bg)), None)[-1]
        if settled:
            back_ease = 1.0
        else:
            _ = ((u := ((index - self.card.first + 1) / (self.card.motion_frames + 1))), (back_ease := (min(1.0, u * 2.0) if self.card.motion == 'slam' else 1.0 - (1.0 - u) ** 3)))
        a_2d = self.backing[self.crop] * self.alpha * back_ease
        _ = ((a_2d := (a_2d * (1.0 - protect) if protect is not None else a_2d)), (a := a_2d[..., None]), (keep := np.repeat(1.0 - a, 3, axis=2).astype(np.float32)), (
          add := np.repeat(self.under * a, 3, axis=2).astype(np.float32)), frame.__setitem__(self.crop, _over(frame[self.crop], (keep, add))))
    def draw_foreground(self, frame: np.ndarray, index: int | None=None) -> None:
        _ = ((m := self.mask_at(index)), (lit := m.lit), (settled := (index is None or index >= self.card.settled)))
        if settled and (not self.pop):
            if lit != self._lit_fg:
                self._lit_fg, self._still_fg = (lit, None)
            if self._still_fg is None:
                _ = ((t := self.text[self.crop]), (ink := self._ink_map(self.crop, t.shape[:2], lit)), (t3 := t[..., None]))
                if self.pill_sweep and lit is not None:
                    _ = (
                        (p := self.pill_in(lit, self.crop)[..., None]),
                        setattr(
                            self,
                            "_still_fg",
                            (np.repeat((1.0 - p) * (1.0 - t3), 3, axis=2).astype(np.float32), (self.pill_fill_bgr * p * (1.0 - t3) + ink * t3).astype(np.float32)),
                        ),
                    )
                else:
                    self._still_fg = (np.repeat(1.0 - t3, 3, axis=2).astype(np.float32), (ink * t3).astype(np.float32))
            return (frame.__setitem__(self.crop, _over(frame[self.crop], self._still_fg)), None)[-1]
        if settled:
            t, back_ease = (self.text[self.crop], 1.0)
        else:
            u = (index - self.card.first + 1) / (self.card.motion_frames + 1)
            t, back_ease = self._entry_state(1.0 - (1.0 - u) ** 3, self.crop, progress=u)
        _ = ((ink := self._ink_map(self.crop, t.shape[:2], lit)), (t3 := t[..., None]))
        if self.pill_sweep and lit is not None:
            _ = ((p := (self.pill_in(lit, self.crop) * back_ease)[..., None]), (keep := np.repeat((1.0 - p) * (1.0 - t3), 3, axis=2).astype(np.float32)), (add := (
              self.pill_fill_bgr * p * (1.0 - t3) + ink * t3).astype(np.float32)))
        else:
            _ = ((keep := np.repeat(1.0 - t3, 3, axis=2).astype(np.float32)), (add := (ink * t3).astype(np.float32)))
        frame[self.crop] = _over(frame[self.crop], (keep, add))
    def _mix(self, ease: float, area: tuple[slice, slice], lit: int | None, *, progress: float | None=None) -> tuple[np.ndarray, np.ndarray]:
        t, back_ease = self._entry_state(ease, area, progress=progress)
        _ = ((a := (self.backing[area] * self.alpha * back_ease)[..., None]), (ink := self._ink_map(area, t.shape[:2], lit)), (t := t[..., None]))
        if self.pill_sweep and lit is not None:
            return ((p := (self.pill_in(lit, area) * back_ease)[..., None]), (keep := np.repeat((1 - a) * (1 - p) * (1 - t), 3, axis=2).astype(np.float32)), (add := ((self.under *
              a * (1 - p) + self.pill_fill_bgr * p) * (1 - t) + ink * t).astype(np.float32)), (keep, add))[-1]
        return ((keep := np.repeat((1 - a) * (1 - t), 3, axis=2).astype(np.float32)), (keep, (self.under * a * (1 - t) + ink * t).astype(np.float32)))[-1]
def _over(picture: np.ndarray, mix: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    return np.rint(cv2.add(cv2.multiply(picture.astype(np.float32), mix[0]), mix[1])).astype(np.uint8)
def _roi_op(arr: np.ndarray, pad: int, fn, *, fill=0.0, dtype=np.float32) -> np.ndarray:
    (h, w), row_any = (arr.shape[:2], np.any(arr, axis=1))
    if not row_any.any():
        return np.full((h, w), fill, dtype=dtype)
    _ = ((ys := np.flatnonzero(row_any)), (xs := np.flatnonzero(np.any(arr[ys[0]:ys[-1] + 1], axis=0))))
    (y0, y1), (x0, x1) = ((max(0, int(ys[0]) - pad), min(h, int(ys[-1]) + 1 + pad)), (max(0, int(xs[0]) - pad), min(w, int(xs[-1]) + 1 + pad)))
    if y0 == 0 and y1 == h and (x0 == 0) and (x1 == w):
        return fn(arr)
    out = np.full((h, w), fill, dtype=dtype)
    out[y0:y1, x0:x1] = fn(arr[y0:y1, x0:x1])
    return out
def _grown(letters: np.ndarray, r: int) -> np.ndarray:
    return cv2.dilate((letters > 0).astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2))
def _outline(letters: np.ndarray, r: int) -> np.ndarray:
    return np.maximum(_grown(letters, r - 1), cv2.dilate(letters, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)).astype(np.float32) / 255)
def _enter_matrix(kind: str, n: int, w: int, h: int) -> np.ndarray | None:
    if kind == 'punch':
        return ((left := (max(0.0, 1 - n / 7) ** 2)), cv2.getRotationMatrix2D((w / 2, h / 2), 0, 1 + 0.1 * left) if left else None)[-1]
    if kind == 'impact_shake':
        decay = max(0.0, 1 - n / 7) ** 1.8
        if not decay:
            return None
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), math.sin(n * 2.1) * 1.2 * decay, 1.0 + 0.04 * decay)
        mat[0, 2] += math.sin(n * 2.4) * (w * 0.018) * decay
        mat[1, 2] += math.cos(n * 3.1) * (h * 0.014) * decay
        return mat
    if kind == 'whip_zoom':
        left = max(0.0, 1 - n / 7) ** 2
        if not left:
            return None
        mat = cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, 1.0 + 0.24 * left)
        mat[0, 2] += w * 0.06 * left
        return mat
    if kind == 'spotlight_focus':
        return ((left := (max(0.0, 1 - n / 9) ** 2)), cv2.getRotationMatrix2D((w / 2, h / 2), 0.0, 1.0 + 0.06 * left) if left else None)[-1]
    return None
def _enter(frame: np.ndarray, kind: str, n: int) -> np.ndarray:
    if kind == 'cut':
        return frame
    if kind == 'dip':
        return ((left := (max(0.0, 1 - n / 7) ** 2)), np.rint(frame * (1 - 0.55 * left)).astype(np.uint8) if left else frame)[-1]
    h, w = frame.shape[:2]
    mat = _enter_matrix(kind, n, w, h)
    if mat is None:
        return frame
    warped = cv2.warpAffine(frame, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if kind == 'whip_zoom' and n < 4:
        return ((left := (max(0.0, 1 - n / 7) ** 2)), (k := (5 if n < 2 else 3)), (kernel := (np.ones((1, k), np.float32) / float(k))), (blurred := cv2.filter2D(warped, -1,
          kernel, borderType=cv2.BORDER_REFLECT)), (mix := float(min(0.65, 0.75 * left))), np.rint(warped.astype(np.float32) * (1.0 - mix) + blurred.astype(np.float32) * mix)
          .astype(np.uint8))[-1]
    if kind == 'spotlight_focus':
        return ((left := (max(0.0, 1 - n / 9) ** 2)), (yy := np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]), (xx := np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]), (
          edge := np.clip((xx * xx + yy * yy - 0.25) / 1.25, 0.0, 1.0)), (sigma := max(0.6, 2.5 * left)), (soft := cv2.GaussianBlur(warped, (0, 0), sigma)), (blend := (edge * min(
          0.75, 0.85 * left))[..., None]), (gain := (1.0 - 0.03 * edge * left)[..., None]), (focused := (warped.astype(np.float32) * (1.0 - blend) + soft.astype(np.float32) *
          blend)), np.rint(np.clip(focused * gain, 0.0, 255.0)).astype(np.uint8))[-1]
    return warped
def _cover_crop_resize(img: np.ndarray, dst_w: int, dst_h: int) -> np.ndarray:
    sh, sw = img.shape[:2]
    if sw == dst_w and sh == dst_h:
        return img
    _ = ((scale := max(dst_w / max(sw, 1), dst_h / max(sh, 1))), (cw := min(sw, max(1, int(round(dst_w / scale))))), (ch := min(sh, max(1, int(round(dst_h / scale))))))
    x0, y0 = ((sw - cw) // 2, (sh - ch) // 2)
    return ((cropped := img[y0:y0 + ch, x0:x0 + cw]), cropped if cw == dst_w and ch == dst_h else cv2.resize(cropped, (dst_w, dst_h), interpolation=cv2.INTER_AREA if scale <
      1.0 else cv2.INTER_LINEAR))[-1]
def _iter_speed_ramp(source: Path, width: int, height: int, c: Cut, a: int, b: int, *, gray: bool=False):
    sr = c.speed_ramp
    assert sr is not None
    _ = ((denom := max(1, c.frames - 1)), (src_lo := int(math.floor(_speed_ramp_u((a - c.first) / denom, sr) * denom))), (src_hi := min(c.frames - 1, int(math.floor(_speed_ramp_u(
      (b - c.first) / denom, sr) * denom)) + 1)), (need_src := (src_hi - src_lo + 1)), (stream := decode(source, width, height, start=c.trim + src_lo, count=need_src, gray=gray,
      fit='cover')), (buf := {}), (cursor := (src_lo - 1)))
    try:
        for idx in range(a, b + 1):
            _ = ((src_pos := (_speed_ramp_u((idx - c.first) / denom, sr) * denom)), (i0 := int(math.floor(src_pos))), (i1 := min(c.frames - 1, i0 + 1)))
            while cursor < i1:
                nxt = next(stream, None)
                if nxt is None:
                    raise RuntimeError(f'{c.id}: decoded {cursor - src_lo + 1} frames, expected {need_src}')
                cursor += 1
                buf[cursor] = nxt
            for old_k in [k for k in buf if k < i0]:
                del buf[old_k]
            frac = src_pos - i0
            if sr.shutter_blend and i0 != i1 and (frac > 0.0001):
                yield (idx, cv2.addWeighted(buf[i0], 1.0 - frac, buf[i1], frac, 0.0))
            else:
                yield (idx, buf[min(c.frames - 1, round(src_pos))])
    finally:
        stream.close()
def _joined(tl: Timeline, first: int, last: int):
    for k, c in enumerate(tl.cuts):
        a, b = (max(c.first, first), min(c.last, last))
        if a > b:
            continue
        n, t, old = (0, c.transition, None)
        if t and t.handle and (a - c.first < t.frames):
            p, skip = (tl.cuts[k - 1], a - c.first)
            old = decode(p.source, tl.width, tl.height, start=p.trim + p.frames + skip, count=min(b - a + 1, t.frames - skip), fit='cover')
        src_iter = _iter_speed_ramp(c.source, tl.width, tl.height, c, a, b, gray=False) if c.speed_ramp is not None and c.frames >= 4 else ((a + j, f) for j, f in enumerate(
          decode(c.source, tl.width, tl.height, start=c.trim + a - c.first, count=b - a + 1, fit='cover')))
        try:
            for idx, f in src_iter:
                at = idx - c.first
                if t and at < t.frames:
                    if old and (before := next(old, None)) is None:
                        raise RuntimeError(f'{tl.cuts[k - 1].id}: no frames left for the {t.kind} into {c.id}')
                    yield (idx, cross(before, f, t, at) if old else own(f, t, at))
                else:
                    yield (idx, _enter(f, c.enter, at))
                n += 1
        finally:
            _ = (src_iter.close() if hasattr(src_iter, 'close') else None, old.close() if old else None)
        if n != b - a + 1:
            raise RuntimeError(f'{c.id}: decoded {n} frames, expected {b - a + 1}')
def _matte_frames(tl: Timeline, first: int=0, last: int | None=None):
    _ = ((end := (tl.total_frames - 1 if last is None else last)), (split_ss := tl.split_stream), (sub_h := (max(16, round(tl.height * split_ss.ratio) // 2 * 2) if split_ss is not
      None else 0)), (main_h := (tl.height - sub_h if split_ss is not None else tl.height)))
    for k, c in enumerate(tl.cuts):
        a, b = (max(c.first, first), min(c.last, end))
        if a > b:
            continue
        count = b - a + 1
        if c.matte is None:
            for idx in range(a, b + 1):
                yield (idx, None)
            continue
        n, t, old, vid_trans = (0, c.transition, None, None)
        trans_left = max(0, t.frames - (a - c.first) if t else 0)
        if t and t.handle and (trans_left > 0):
            p, skip = (tl.cuts[k - 1], a - c.first)
            if p.matte is not None:
                old = decode(p.matte, tl.width, tl.height, start=p.trim + p.frames + skip, count=min(count, trans_left), gray=True, fit='cover')
            if t.kind == 'luma_wipe':
                _ = ((v_end := min(b, a + min(count, trans_left) - 1)), (vid_trans := ((vf for _, vf in _iter_speed_ramp(c.source, tl.width, tl.height, c, a, v_end, gray=False))
                if c.speed_ramp is not None and c.frames >= 4 else decode(c.source, tl.width, tl.height, start=c.trim + skip, count=min(count, trans_left), fit='cover'))))
        matte_src_iter = _iter_speed_ramp(c.matte, tl.width, tl.height, c, a, b, gray=True) if c.speed_ramp is not None and c.frames >= 4 else ((a + j, g) for j, g in enumerate(
          decode(c.matte, tl.width, tl.height, start=c.trim + a - c.first, count=count, gray=True, fit='cover')))
        try:
            for idx, g in matte_src_iter:
                at = idx - c.first
                if t and at < t.frames:
                    if t.handle:
                        if old is not None:
                            before = next(old, None)
                            if before is None:
                                raise RuntimeError(f'{tl.cuts[k - 1].id}: no matte frames left for the {t.kind} into {c.id}')
                        else:
                            before = np.zeros_like(g)
                        _ = ((vf := (next(vid_trans, None) if vid_trans is not None else None)), (m := cross_matte(before, g, t, at, video_frame=vf)))
                    else:
                        m = own_matte(g, t, at)
                elif (emat := _enter_matrix(c.enter, at, g.shape[1], g.shape[0])) is not None:
                    m = cv2.warpAffine(g, emat, (g.shape[1], g.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
                else:
                    m = g
                alpha_f = m.astype(np.float32) / 255.0
                if split_ss is not None:
                    _ = ((m_res := _cover_crop_resize(alpha_f, tl.width, main_h)), (full_m := np.zeros((tl.height, tl.width), dtype=np.float32)))
                    if split_ss.position == 'bottom':
                        full_m[:main_h] = m_res
                    else:
                        full_m[sub_h:] = m_res
                    alpha_f = full_m
                yield (idx, alpha_f)
                n += 1
        finally:
            _ = (matte_src_iter.close() if hasattr(matte_src_iter, 'close') else None, old.close() if old else None, vid_trans.close() if vid_trans else None)
        if n != count:
            raise RuntimeError(f'{c.id}: matte decoded {n} frames, expected {count}')
def _stream_split_frames(source: Path, width: int, height: int, first: int, end: int, sub_total: int):
    cur = first
    while cur <= end:
        _ = ((s_start := (cur % sub_total)), (take := min(end - cur + 1, sub_total - s_start)), (got := 0))
        for sf in decode(source, width, height, start=s_start, count=take, fit='cover'):
            yield (cur + got, sf)
            got += 1
        if got != take:
            raise RuntimeError(f'split_stream {source.name}: decoded {got} frames from {s_start}, expected {take}')
        cur += take
def _frames(tl: Timeline, first: int=0, last: int | None=None, font: str | None=None):
    _ = ((end := (tl.total_frames - 1 if last is None else last)), (cut_starts := ({c.first for c in tl.cuts} if tl.look and tl.look.match_cuts else None)), (stream := graded(
      tl.look, _joined(tl, first, end), tl.width, tl.height, cut_starts=cut_starts)))
    if tl.split_stream is not None:
        _ = ((ss := tl.split_stream), (sub_h := max(16, round(tl.height * ss.ratio) // 2 * 2)), (main_h := (tl.height - sub_h)), (div := ss.divider_px), (sub_total := max(1, int(
          probe(ss.source)['frames']))))
        def _with_split(base_stream):
            sub_iter = _stream_split_frames(ss.source, tl.width, sub_h, first, end, sub_total)
            try:
                for i, f in base_stream:
                    si, sub_f = next(sub_iter)
                    if si != i:
                        raise RuntimeError(f'split_stream index {si} drifted from frame {i}')
                    _ = ((main_r := _cover_crop_resize(f, tl.width, main_h)), (canvas := np.empty_like(f)))
                    if ss.position == 'bottom':
                        canvas[:main_h], canvas[main_h:] = (main_r, sub_f)
                        if div > 0:
                            y_d0 = max(0, main_h - div // 2)
                            canvas[y_d0:min(tl.height, y_d0 + div)] = 28
                    else:
                        canvas[:sub_h], canvas[sub_h:] = (sub_f, main_r)
                        if div > 0:
                            y_d0 = max(0, sub_h - div // 2)
                            canvas[y_d0:min(tl.height, y_d0 + div)] = 28
                    yield (i, canvas)
            finally:
                sub_iter.close()
        stream = _with_split(stream)
    if not tl.brand:
        return stream
    brand_painter = _BrandPainter(tl, font)
    def _with_brand():
        for i, f in stream:
            _ = ((out := f.copy()), brand_painter.draw(out, i))
            yield (i, out)
    return _with_brand()
class _BrandPainter:
    def __init__(self, tl: Timeline, font_path: str | None=None):
        _ = (setattr(self, 'brand', tl.brand), (has_end := bool(self.brand and self.brand.end_card_frames > 0 and (self.brand.end_card_title.strip() or
          self.brand.end_card_cta.strip()))), setattr(self, 'end_start', tl.total_frames - self.brand.end_card_frames if has_end else tl.total_frames + 1))
        self._wm: tuple[tuple[slice, slice], np.ndarray, np.ndarray] | None = None
        self._ec: tuple[np.ndarray, np.ndarray] | None = None
        if not self.brand:
            return
        w, h, sa = (tl.width, tl.height, tl.safe_area)
        (x0, x1), (y0, y1) = ((round(sa.left * w), round((1 - sa.right) * w)), (round(sa.top * h), round((1 - sa.bottom) * h)))
        safe_w, safe_h = (max(1, x1 - x0), max(1, y1 - y0))
        if self.brand.watermark_text.strip():
            _ = ((wm_text := self.brand.watermark_text.strip()), (wm_sz := max(12, round(0.032 * min(w, h)))), (wm_font := load_font(wm_text, wm_sz, font_path)))
            while wm_sz > 10 and wm_font.getlength(wm_text) + 12 > safe_w:
                _ = ((wm_sz := max(10, wm_sz - 2)), (wm_font := load_font(wm_text, wm_sz, font_path)))
            (l, t, r, b), pad = (wm_font.getbbox(wm_text), max(4, wm_sz // 4))
            bw, bh = (min(safe_w, int(math.ceil(r - l)) + 2 * pad), min(safe_h, int(math.ceil(b - t)) + 2 * pad))
            _ = ((mask_img := Image.new('L', (bw, bh), 0)), ImageDraw.Draw(mask_img).text((pad - l, pad - t), wm_text, font=wm_font, fill=255), (txt := (np.asarray(mask_img,
              np.float32) / 255.0)), (glow := (np.clip(cv2.GaussianBlur(txt, (0, 0), max(1.0, wm_sz * 0.12)) * 1.4, 0, 1) * 0.45)), (a_t := (txt * 0.72)[..., None]), (a_g := (
              glow * (1.0 - txt * 0.72))[..., None]), (keep := np.repeat(1.0 - a_t - a_g, 3, axis=2).astype(np.float32)), (add := np.repeat(255.0 * a_t, 3, axis=2).astype(
              np.float32)), (pos := self.brand.watermark_position), (px := (x0 if 'left' in pos else max(x0, x1 - bw))), (py := (y0 if 'top' in pos else max(y0, y1 - bh))),
              setattr(self, '_wm', ((slice(py, py + bh), slice(px, px + bw)), keep, add)))
        if self.end_start < tl.total_frames:
            _ = ((title := self.brand.end_card_title.strip()), (cta := self.brand.end_card_cta.strip()), (t_sz := max(14, round(0.065 * min(w, h)))), (c_sz := max(12, round(
              0.045 * min(w, h)))), (t_font := (load_font(title, t_sz, font_path) if title else None)), (c_font := (load_font(cta, c_sz, font_path) if cta else None)), (
              t_lines := (wrap(title, t_font, safe_w - 16) if t_font else [])), (c_lines := (wrap(cta, c_font, safe_w - 16) if c_font else [])), (t_lh := round(t_sz * 1.45)), (
              c_lh := round(c_sz * 1.45)), (gap := (round(c_sz * 0.6) if t_lines and c_lines else 0)), (total_h := (len(t_lines) * t_lh + gap + len(c_lines) * c_lh)), (
              has_center_card := any(c.position == 'center' and c.last >= self.end_start for c in tl.cards)))
            if has_center_card:
                _ = ((has_top_card := any((c.position == 'top' and c.last >= self.end_start for c in tl.cards))), (cy0 := (y0 + max(0, (safe_h // 3 - total_h) // 2) if not
                has_top_card else max(y0, y1 - total_h))))
            else:
                cy0 = max(y0, y0 + (safe_h - total_h) // 2)
            _ = ((cx := ((x0 + x1) / 2)), (t_img := Image.new('L', (w, h), 0)), (c_img := Image.new('L', (w, h), 0)))
            (dt, dc), cur_y = ((ImageDraw.Draw(t_img), ImageDraw.Draw(c_img)), cy0)
            for ln in t_lines:
                _ = dt.text((cx, cur_y + t_lh / 2), ln, font=t_font, fill=255, anchor='mm') if cur_y + t_lh <= y1 else None
                cur_y += t_lh
            cur_y += gap
            for ln in c_lines:
                _ = dc.text((cx, cur_y + c_lh / 2), ln, font=c_font, fill=255, anchor='mm') if cur_y + c_lh <= y1 else None
                cur_y += c_lh
            _ = ((tm := (np.asarray(t_img, np.float32) / 255.0)[..., None]), (cm := (np.asarray(c_img, np.float32) / 255.0)[..., None]), (bg_alpha := 0.72), (text_cov := np.clip(
              tm + cm, 0.0, 1.0)), (keep := np.repeat((1.0 - bg_alpha) * (1.0 - text_cov), 3, axis=2).astype(np.float32)), (cta_bgr := np.array([61.0, 200.0, 255.0],
              dtype=np.float32)), (add := (255.0 * tm + cta_bgr * cm).astype(np.float32)), setattr(self, '_ec', (keep, add)))
    def draw(self, frame: np.ndarray, index: int) -> None:
        if self._wm is not None:
            crop, keep, add = self._wm
            frame[crop] = _over(frame[crop], (keep, add))
        if self._ec is not None and index >= self.end_start:
            frame[:] = _over(frame, self._ec)
def narrated(tl: Timeline, out, voice: Path | None=None, words: Path | None=None, style: dict | None=None) -> tuple[Timeline, dict]:
    from .audio_master import duck, master
    change, report = (tl.model_dump(), {})
    if voice:
        _ = ((sound := Path(out).with_suffix('.master.wav')), (mix := sound.with_suffix('.mix.wav')))
        try:
            report = {'sound': duck(tl.audio, voice, mix, tl.total_frames / tl.fps, loop=tl.audio_loop) | master(mix, sound, max_peak=-2.0)}
        finally:
            mix.unlink(missing_ok=True)
        change |= {'audio': sound, 'audio_loop': False}
    if words:
        change['cards'] = [*change['cards'], {'mode': 'karaoke', 'words': words, 'first': 0, 'last': tl.total_frames - 1, **({'backing': 'edge_band'} if style is None else style)}]
    return (Timeline.model_validate(change), report)
def _raise_step(layer: CardLayer, frame_bgr: np.ndarray, step: int, index: int, alpha_fg: np.ndarray | None, part: Card, words: tuple[Word, ...]) -> tuple[int, float | None]:
    def _fail() -> None:
        also = f' and highlight {part.highlight_color}' if words else ''
        raise ValueError(f'card {layer.shown!r} cannot reach contrast {TARGET_CONTRAST} with color {part.color}{also}' + (
          '; unoccluded visible glyph area too small or low contrast' if part.layer == 'behind_subject' else '') + (
          '; the outline is too thin to stand alone, use a larger size or another backing' if part.backing == 'outline' and layer.thin else ''))
    _ = (_fail() if step >= 20 else None, (s1 := (step + 1)), (c1 := layer.worst(frame_bgr, s1 * 0.05, index, alpha_fg=alpha_fg)))
    if c1 is None or c1 >= TARGET_CONTRAST:
        return (s1, c1)
    _ = (_fail() if s1 >= 20 else None, (c20 := layer.worst(frame_bgr, 1.0, index, alpha_fg=alpha_fg)), _fail() if c20 is not None and c20 < TARGET_CONTRAST else None)
    lo, hi, best_s, best_c = (s1 + 1, 19, 20, c20)
    while lo <= hi:
        _ = ((mid := ((lo + hi) // 2)), (cm := layer.worst(frame_bgr, mid * 0.05, index, alpha_fg=alpha_fg)))
        if cm is None or cm >= TARGET_CONTRAST:
            best_s, best_c, hi = (mid, cm, mid - 1)
        else:
            lo = mid + 1
    return (best_s, best_c)
def _verify_behind_entry(idx: int, text: str, vis_list: list[float], line_vis_list: list[list[float]], low: float) -> dict[str, float]:
    if not vis_list:
        raise ValueError(f'card {text!r} behind_subject has no settled frames to verify visibility')
    total_p10 = float(np.percentile(vis_list, 10))
    if total_p10 < BEHIND_SUBJECT_MIN_VISIBLE:
        raise ValueError(f'card {text!r} behind_subject visible area p10={total_p10:.1%}' + f' is below minimum {BEHIND_SUBJECT_MIN_VISIBLE:.0%}')
    _ = ((per_line_series := (list(zip(*line_vis_list)) if line_vis_list else [])), (min_line_p10 := min((float(np.percentile(s, 10)) for s in per_line_series), default=total_p10)
      ))
    if min_line_p10 < BEHIND_SUBJECT_MIN_LINE_VISIBLE:
        raise ValueError(f'card {text!r} behind_subject per-line visible area p10=' + f'{min_line_p10:.1%} is below minimum ' + f'{BEHIND_SUBJECT_MIN_LINE_VISIBLE:.0%}')
    if not math.isfinite(low):
        raise ValueError(f'card {text!r} behind_subject had no measurable visible glyph contrast across settled frames')
    return {'visible_p10': round(total_p10, 3), 'line_visible_p10': round(min_line_p10, 3)}
def _solve_frame_active(i: int, f: np.ndarray, mf: np.ndarray | None, active_layers: dict[int, CardLayer], entries: list[tuple[int, Card, tuple[Word, ...]]], steps: list[int],
  lows: list[float], behind_vis: dict[int, list[float]], behind_line_vis: dict[int, list[list[float]]]) -> list[int]:
    done = []
    for idx, layer in active_layers.items():
        (_, part, words), step = (entries[idx], steps[idx])
        is_behind = part.layer == 'behind_subject'
        if is_behind:
            if mf is None:
                raise ValueError(f"card {layer.shown!r} uses layer='behind_subject' on frame {i} without matte")
            if i < part.settled:
                _ = done.append(idx) if i >= part.last else None
                continue
            tot_v, line_vs = layer.measure_behind_visibility(mf, i)
            _ = (behind_vis[idx].append(tot_v), behind_line_vis[idx].append(line_vs), (c := layer.worst(f, step * 0.05, i, alpha_fg=mf)))
            if c is None:
                _ = done.append(idx) if i >= part.last else None
                continue
        else:
            c = layer.worst(f, step * 0.05, i)
        bumped = False
        if c is not None and c < TARGET_CONTRAST:
            (step, c), bumped = (_raise_step(layer, f, step, i, mf if is_behind else None, part, words), True)
        steps[idx] = step
        if c is not None:
            lows[idx] = c if bumped else min(lows[idx], c)
        _ = done.append(idx) if i >= part.last else None
    return done
def _finalize_group(
    card: Card,
    parts: list[tuple[Card, tuple[Word, ...]]],
    idxs: list[int],
    entries: list[tuple[int, Card, tuple[Word, ...]]],
    steps: list[int],
    lows: list[float],
    texts: list[str],
    behind_vis: dict[int, list[float]],
    behind_line_vis: dict[int, list[list[float]]],
) -> tuple[float, dict]:
    _ = ((behind_m := {idx: _verify_behind_entry(idx, texts[idx], behind_vis[idx], behind_line_vis[idx], lows[idx]) for idx in idxs if idx in behind_vis}), (max_step := max(
      steps[idx] for idx in idxs)), (alpha := (max_step * 0.05)), (at_max := [lows[idx] for idx in idxs if steps[idx] == max_step]), (low := (min(at_max) if at_max else min(
      lows[idx] for idx in idxs))), (row := {'text': ' / '.join(texts[idx] for idx in idxs), 'contrast': round(low, 2), 'backing': round(alpha, 2), 'style': card.backing}))
    if card.mode == 'karaoke':
        row |= {'mode': 'karaoke', 'captions': len(parts)}
    if card.layer == 'behind_subject' and idxs[0] in behind_m:
        row |= {'layer': 'behind_subject', **behind_m[idxs[0]]}
    return (alpha, row)
def _solve_cards_streaming(tl: Timeline, font: str | None) -> tuple[list, list[dict]]:
    _ = ((groups := [(card, captions(card, tl.fps)) for card in tl.cards]), (entries := [(gi, part, words) for gi, (_, parts) in enumerate(groups) for part, words in parts]))
    if not entries:
        return ([], [])
    _ = ((has_behind := any((part.layer == 'behind_subject' for _, part, _ in entries))), (steps := [20 if part.backing == 'outline' else 0 for _, part, _ in entries]), (lows := (
      [math.inf] * len(entries))), (texts := ([''] * len(entries))), (behind_vis := {idx: [] for idx, (_, part, _) in enumerate(entries) if part.layer == 'behind_subject'}), (
      behind_line_vis := {idx: [] for idx in behind_vis}), (active_layers := {}), (min_first := (0 if tl.look and tl.look.match_cuts else min((part.first for _, part, _ in
      entries)))), (max_last := max((part.last for _, part, _ in entries))), (starts := {}), [starts.setdefault(part.first, []).append(idx) for idx, (_, part, _) in enumerate(
      entries)], (frame_stream := (_frames(tl, min_first, max_last, font) if tl.brand else _frames(tl, min_first, max_last))), (matte_iter := (_matte_frames(tl, min_first,
      max_last) if has_behind else None)))
    for i, f in frame_stream:
        mf = None
        if matte_iter is not None:
            mi, mf = next(matte_iter)
            if mi != i:
                raise RuntimeError(f'matte frame index {mi} drifted from video frame {i}')
        for idx in starts.get(i, ()):
            _, part, words = entries[idx]
            _ = (active_layers.__setitem__(idx, CardLayer(part, tl, font, words)), texts.__setitem__(idx, active_layers[idx].shown))
        for idx in _solve_frame_active(i, f, mf, active_layers, entries, steps, lows, behind_vis, behind_line_vis):
            del active_layers[idx]
    todo, report, cursor = ([], [], 0)
    for card, parts in groups:
        idxs = list(range(cursor, cursor + len(parts)))
        cursor += len(parts)
        alpha, row = _finalize_group(card, parts, idxs, entries, steps, lows, texts, behind_vis, behind_line_vis)
        todo += [(entries[idx][1], entries[idx][2], alpha) for idx in idxs]
        report.append(row)
    return (todo, report)
def _ring_plan(tl: Timeline, groups: list[tuple[Card, list[tuple[Card, tuple[Word, ...]]]]], has_behind: bool) -> tuple[list[int], int]:
    _ = ((n := tl.total_frames), (group_spans := [(min((p.first for p, _ in parts)), max((p.last for p, _ in parts))) for _, parts in groups if parts]), (flush_at := list(range(n)
      )))
    for gf, gl in group_spans:
        for j in range(gf, gl + 1):
            if gl > flush_at[j]:
                flush_at[j] = gl
    for j in range(1, n):
        if flush_at[j] < flush_at[j - 1]:
            flush_at[j] = flush_at[j - 1]
    return ((peak_frames := max((flush_at[j] - j + 1 for j in range(n)), default=0)), (bytes_per_frame := (tl.width * tl.height * (7 if has_behind else 3))), (flush_at,
      peak_frames * bytes_per_frame))[-1]
def _cleanup_stale_parts(out: Path) -> None:
    for old in out.parent.glob(f'{glob.escape(out.stem)}.*.part{out.suffix}*'):
        with suppress(OSError):
            _ = old.unlink() if time.time() - old.stat().st_mtime > 86400 else None
def _composite_frame(f: np.ndarray, mf: np.ndarray | None, i: int, active_ks: list[int], todo: list, layers: dict[int, CardLayer], tl: Timeline, font: str | None) -> np.ndarray:
    if not active_ks:
        return f
    f = f.copy()
    for k in active_ks:
        if k not in layers:
            card, words, alpha = todo[k]
            _ = (layers.__setitem__(k, CardLayer(card, tl, font, words)), setattr(layers[k], 'alpha', alpha))
    _ = ((behind_ks := [k for k in active_ks if todo[k][0].layer == 'behind_subject']), (top_ks := [k for k in active_ks if todo[k][0].layer != 'behind_subject']))
    if behind_ks:
        if mf is None:
            raise RuntimeError(f'missing matte on frame {i} for behind_subject card')
        _ = ((ry0 := min((layers[k].crop[0].start for k in behind_ks))), (ry1 := max(layers[k].crop[0].stop for k in behind_ks)), (rx0 := min(layers[k].crop[1].start for k in
          behind_ks)), (rx1 := max(layers[k].crop[1].stop for k in behind_ks)), (roi := (slice(ry0, ry1), slice(rx0, rx1))), (base_roi := f[roi].copy()), _draw_stack(f, [
          layers[k] for k in behind_ks], i), (fg := np.clip(mf[roi], 0.0, 1.0)[..., None]), f.__setitem__(roi, np.rint(fg * base_roi.astype(np.float32) + (1.0 - fg) * f[roi]
          .astype(np.float32)).astype(np.uint8)))
    return (_draw_stack(f, [layers[k] for k in top_ks], i, extra_protect=[layers[k] for k in behind_ks]) if top_ks else None, f)[-1]
def _assemble_single_pass(tl: Timeline, out: Path, font: str | None, groups: list[tuple[Card, list[tuple[Card, tuple[Word, ...]]]]], flush_at: list[int], encoder: str, draft:
  bool) -> tuple[list, list[dict], object, str | None]:
    entries = [(gi, part, words) for gi, (_, parts) in enumerate(groups) for part, words in parts]
    has_behind, n_entries, steps = (any((part.layer == 'behind_subject' for _, part, _ in entries)), len(entries), [20 if part.backing == 'outline' else 0 for _, part, _ in
      entries])
    lows, texts, behind_vis = ([math.inf] * n_entries, [''] * n_entries, {idx: [] for idx, (_, part, _) in enumerate(entries) if part.layer == 'behind_subject'})
    behind_line_vis, group_idxs, group_lasts, cursor = ({idx: [] for idx in behind_vis}, [], {}, 0)
    for gi, (_, parts) in enumerate(groups):
        idxs = list(range(cursor, cursor + len(parts)))
        cursor += len(parts)
        group_idxs.append(idxs)
        g_last = max(entries[idx][1].last for idx in idxs)
        group_lasts.setdefault(g_last, []).append(gi)
    starts = {}
    for idx, (_, part, _) in enumerate(entries):
        starts.setdefault(part.first, []).append(idx)
    todo = [(part, words, 0.0) for _, part, words in entries]
    report, solve_layers, draw_layers = ([None] * len(groups), {}, {})
    ring = deque()
    mark = ('-metadata', f'comment={DRAFT}') if draft else ()
    _cleanup_stale_parts(out)
    part_path = out.with_name(f'{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix}')
    codec = None
    why = None
    enc = None
    def _ensure_encoder() -> Encoder:
        nonlocal codec, why, enc
        if enc is None:
            codec, why = hardware.choose(encoder, tl.width, tl.height)
            enc = Encoder(part_path, tl.width, tl.height, tl.fps, audio=tl.audio, frames=tl.total_frames, loop_audio=tl.audio_loop, codec=codec._replace(options=(*codec.options, *
              mark)))
            enc.__enter__()
        return enc
    def _flush_ready(up_to: int) -> None:
        while ring and flush_at[ring[0][0]] <= up_to:
            fi, rf, rmf = ring.popleft()
            active_ks = [k for k, (card, _, _) in enumerate(todo) if card.first <= fi <= card.last]
            for k in [k for k in draw_layers if k not in active_ks]:
                del draw_layers[k]
            out_f = _composite_frame(rf, rmf, fi, active_ks, todo, draw_layers, tl, font)
            _ensure_encoder().write(out_f.tobytes())
    frame_stream, matte_iter, exc_info = (_frames(tl, 0, None, font) if tl.brand else _frames(tl), _matte_frames(tl, 0, tl.total_frames - 1) if has_behind else None, (None, None,
      None))
    try:
        for i, f in frame_stream:
            mf = None
            if matte_iter is not None:
                mi, mf = next(matte_iter)
                if mi != i:
                    raise RuntimeError(f'matte frame index {mi} drifted from video frame {i}')
            for idx in starts.get(i, ()):
                _, part, words = entries[idx]
                solve_layers[idx] = CardLayer(part, tl, font, words)
                texts[idx] = solve_layers[idx].shown
            for idx in _solve_frame_active(i, f, mf, solve_layers, entries, steps, lows, behind_vis, behind_line_vis):
                draw_layers[idx] = solve_layers.pop(idx)
            for gi in group_lasts.get(i, ()):
                card, parts = groups[gi]
                idxs = group_idxs[gi]
                alpha, row = _finalize_group(card, parts, idxs, entries, steps, lows, texts, behind_vis, behind_line_vis)
                for idx in idxs:
                    todo[idx] = (entries[idx][1], entries[idx][2], alpha)
                    if idx in draw_layers:
                        lr = draw_layers[idx]
                        lr.alpha = alpha
                        lr._still = lr._still_bg = lr._still_fg = None
                        lr._lit = lr._lit_fg = None
                        lr._mixed.clear()
                report[gi] = row
            ring.append((i, f, mf))
            _flush_ready(i)
        _flush_ready(tl.total_frames)
    except BaseException as e:
        exc_info = (type(e), e, e.__traceback__)
        raise
    finally:
        if hasattr(frame_stream, 'close'):
            frame_stream.close()
        if matte_iter is not None and hasattr(matte_iter, 'close'):
            matte_iter.close()
        if enc is not None:
            enc.__exit__(*exc_info)
        if exc_info[0] is not None:
            part_path.unlink(missing_ok=True)
    try:
        try:
            got = probe(part_path)['frames']
        except (RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as e:
            raise EncodeError(f'the encoded film cannot be read: {e}') from e
        if got != tl.total_frames:
            raise EncodeError(f'master has {got} frames, expected {tl.total_frames}')
        os.replace(part_path, out)
    finally:
        part_path.unlink(missing_ok=True)
    return (todo, [r for r in report if r is not None], codec, why)
def assemble(tl: Timeline, out, font: str | None=None, *, encoder: str=hardware.SOFTWARE, draft: bool=False) -> dict:
    if (errors := tl.source_errors()):
        raise ValueError('; '.join(errors))
    _ = ((out_path := Path(out)), (mark := (('-metadata', f'comment={DRAFT}') if draft else ())))
    if tl.cards and decode is _ORIG_DECODE and (_write is _ORIG_WRITE) and (_frames is _ORIG_FRAMES) and (not memory.low()):
        _ = ((groups := [(card, captions(card, tl.fps)) for card in tl.cards]), (has_behind := any(card.layer == 'behind_subject' for card in tl.cards)))
        flush_at, ring_bytes = _ring_plan(tl, groups, has_behind)
        if ring_bytes <= _LOOKAHEAD_BUDGET_BYTES:
            try:
                _, report, codec, why = _assemble_single_pass(tl, out_path, font, groups, flush_at, encoder, draft)
                return {'frames': tl.total_frames, 'cards': report, 'sha256': sha256_file(out_path), 'encoder_used': codec.name, 'fallback_reason': why}
            except EncodeError as e:
                if encoder == hardware.SOFTWARE:
                    raise
                codec_hw, _ = hardware.choose(encoder, tl.width, tl.height)
                if codec_hw.name == hardware.SOFTWARE:
                    raise
                hardware.forget(codec_hw.name)
                (why, codec), (todo, report) = ((f'{codec_hw.name}: {e}', software()), _solve_cards_streaming(tl, font))
                return (_write(tl, out_path, font, todo, codec._replace(options=(*codec.options, *mark))), {'frames': tl.total_frames, 'cards': report, 'sha256': sha256_file(
                out_path), 'encoder_used': codec.name, 'fallback_reason': why})[-1]
    (todo, report), (codec, why) = (_solve_cards_streaming(tl, font), hardware.choose(encoder, tl.width, tl.height))
    try:
        _write(tl, out_path, font, todo, codec._replace(options=(*codec.options, *mark)))
    except EncodeError as e:
        if codec.name == hardware.SOFTWARE:
            raise
        hardware.forget(codec.name)
        why, codec = (f'{codec.name}: {e}', software())
        _write(tl, out_path, font, todo, codec._replace(options=(*codec.options, *mark)))
    return {'frames': tl.total_frames, 'cards': report, 'sha256': sha256_file(out_path), 'encoder_used': codec.name, 'fallback_reason': why}
def _draw_stack(frame: np.ndarray, active_layers: list[CardLayer], index: int, *, extra_protect: Sequence[CardLayer]=()) -> None:
    if len(active_layers) == 1 and (not extra_protect):
        return (active_layers[0].draw(frame, index), None)[-1]
    (h, w), all_peer = (frame.shape[:2], (*active_layers, *extra_protect))
    for lr in sorted(active_layers, key=lambda x: 0 if x.card.backing == 'edge_band' else 1):
        protect = None
        if lr.card.backing == 'edge_band':
            opp = [other for other in all_peer if other is not lr and other.under != lr.under]
            if opp:
                (oy0, oy1), (ox0, ox1) = ((lr.crop[0].start, lr.crop[0].stop), (lr.crop[1].start, lr.crop[1].stop))
                mask = np.zeros((oy1 - oy0, ox1 - ox0), np.float32)
                for other in opp:
                    pad_r = other.rim + 2
                    for lx0, ly0, lx1, ly1 in other.lines:
                        (a0, a1), (b0, b1) = (
                            (max(0, ly0 - pad_r - oy0), min(mask.shape[0], ly1 + pad_r - oy0)),
                            (max(0, lx0 - pad_r - ox0), min(mask.shape[1], lx1 + pad_r - ox0)),
                        )
                        if a0 < a1 and b0 < b1:
                            mask[a0:a1, b0:b1] = 1.0
                if mask.any():
                    protect = np.clip(cv2.GaussianBlur(mask, (0, 0), max(2.0, min(w, h) * 0.01)), 0.0, 1.0)
        lr.draw_backing(frame, index, protect=protect)
    _ = [lr.draw_foreground(frame, index) for lr in active_layers]
def _write(tl: Timeline, out, font: str | None, todo: list, codec) -> None:
    _ = ((layers := {}), (out := Path(out)), _cleanup_stale_parts(out), (part := out.with_name(f'{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix}')), (has_behind := any((
      card.layer == 'behind_subject' for card, _, _ in todo))))
    try:
        with Encoder(part, tl.width, tl.height, tl.fps, audio=tl.audio, frames=tl.total_frames, loop_audio=tl.audio_loop, codec=codec) as enc:
            _ = ((frame_stream := (_frames(tl, 0, None, font) if tl.brand else _frames(tl))), (matte_iter := (_matte_frames(tl, 0, tl.total_frames - 1) if has_behind else None)))
            for i, f in frame_stream:
                mf = None
                if matte_iter is not None:
                    mi, mf = next(matte_iter)
                    if mi != i:
                        raise RuntimeError(f'matte frame index {mi} drifted from video frame {i}')
                active = [k for k, (card, _, _) in enumerate(todo) if card.first <= i <= card.last]
                for k in [k for k in layers if k not in active]:
                    del layers[k]
                enc.write(_composite_frame(f, mf, i, active, todo, layers, tl, font).tobytes())
        try:
            got = probe(part)['frames']
        except (RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as e:
            raise EncodeError(f'the encoded film cannot be read: {e}') from e
        if got != tl.total_frames:
            raise EncodeError(f'master has {got} frames, expected {tl.total_frames}')
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
_ORIG_FRAMES, _ORIG_WRITE = (_frames, _write)
