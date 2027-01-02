'Two pictures in one, made before the edit: picture in picture, or a split screen. The result is an ordinary clip for a timeline or a brief.'
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont
from pydantic import Field

from reelforge import hardware, memory
from reelforge.audio.words import Cue, Words, glue, match_keywords
from reelforge.backends.base import Strict
from reelforge.backends.threejs_fx import SafeArea, rgb
from reelforge.cache import atomic_cache_write
from reelforge.clip import beatsync, clipper, reframe
from reelforge.clip.faces import detector as face_detector
from reelforge.media import (
    AudioDurationMismatchError,
    Encoder,
    atomic_write_json,
    atomic_write_text,
    audio_seconds,
    conform,
    contrast,
    decode,
    is_media,
    luminance,
    probe,
    read_image,
    sha256_file,
    write_image,
)
from reelforge.pipeline.timing import ShotTime
from reelforge.post.master_assembler import Card, CardLayer, Chapter, Cut, Timeline, assemble
from reelforge.qa.structure_gate import FORECAST, similarity
from reelforge.qa.vqa_gate import SMALL, Thresholds, black_frames

PICTURES, CORNERS, PUSH = (('.png', '.jpg', '.jpeg', '.webp', '.bmp'), ('top-left', 'top-right', 'bottom-left', 'bottom-right'), 0.08)
def _still(path: Path, width: int, height: int, frames: int) -> Iterator[np.ndarray]:
    _ = ((im := read_image(path)), (k := max(width / im.shape[1], height / im.shape[0])))
    for i in range(frames):
        _ = ((z := (k * (1 + PUSH * i / max(1, frames - 1)))), (move := np.float32([[z, 0, (width - z * im.shape[1]) / 2], [0, z, (height - z * im.shape[0]) / 2]])))
        yield cv2.warpAffine(im, move, (width, height), flags=cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
def _layer(path: Path, width: int, height: int, fps: int, frames: int, folder: Path) -> Iterator[np.ndarray]:
    if path.suffix.lower() in PICTURES:
        return _still(path, width, height, frames)
    return ((fit := (folder / f'{width}x{height}-{len(list(folder.iterdir()))}.mp4')), conform(path, fit, width, height, fps, frames, hold=False), decode(fit, width, height))[-1]
def _even(x: float) -> int:
    return max(16, round(x / 2) * 2)
def compose(layout: str, first: Path, second: Path, out: Path, *, seconds: float=3.0, width: int=1080, height: int=1920, fps: int=24, corner: str='top-right', scale: float=0.36,
  ratio: float=0.5) -> dict:
    if layout not in ('pip', 'split') or corner not in CORNERS or (not 0.15 <= scale <= 0.6) or (not 0.2 <= ratio <= 0.8) or (seconds <= 0):
        raise ValueError('layout is pip or split; scale lies between 0.15 and 0.6, ratio between 0.2 and 0.8, and seconds above 0')
    for p in (first, second):
        if not p.is_file():
            raise FileNotFoundError(f'missing {p.name}')
        if p.resolve() == out.resolve():
            raise ValueError('the clip would overwrite one of its inputs')
    frames = max(1, round(seconds * fps))
    if layout == 'pip':
        w, h, gap = (_even(width * scale), _even(height * scale), round(min(width, height) * 0.06))
        sizes, x, y = ([(width, height), (w, h)], gap if corner.endswith('left') else width - gap - w, gap if corner.startswith('top') else height - gap - h)
    else:
        _ = ((h := _even(height * ratio)), (sizes := [(width, h), (width, height - h)]))
    with tempfile.TemporaryDirectory() as t:
        layers = [_layer(p, *size, fps, frames, Path(t)) for p, size in zip((first, second), sizes)]
        with Encoder(out, width, height, fps) as enc:
            for a, b in zip(*layers, strict=True):
                if layout == 'split':
                    page = np.concatenate([a, b])
                else:
                    page, edge = (a.copy(), max(1, min(width, height) // 270))
                    page[y - edge:y + b.shape[0] + edge, x - edge:x + b.shape[1] + edge], page[y:y + b.shape[0], x:x + b.shape[1]] = (245, b)
                enc.write(page.tobytes())
    return ((stills := [p.name for p in (first, second) if p.suffix.lower() in PICTURES]), (r := {'clip': out.name, 'sha256': sha256_file(out), 'layout': layout, 'frames': frames,
      'inputs': {p.name: sha256_file(p) for p in (first, second)}, 'stills': stills, 'motion_evidence': 'synthetic' if stills else ''}), atomic_write_json(_note(out), r), r)[-1]
def _note(clip: Path) -> Path:
    return clip.with_name(clip.name + '.compose.json')
def evidence(clip: Path) -> str:
    if not _note(clip).is_file():
        return ''
    return ((r := json.loads(_note(clip).read_text(encoding='utf-8'))), str(r.get('motion_evidence', '')) if r.get('sha256') == sha256_file(clip) else '')[-1]
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge compose', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('layout', choices=(
      'pip', 'split')), ap.add_argument('first', type=Path, help='MAIN or TOP'), ap.add_argument('second', type=Path, help='INSET or BOTTOM'), ap.add_argument('--out', type=Path,
      required=True), ap.add_argument('--seconds', type=float, default=3.0), ap.add_argument('--size', default='1080x1920', help='WIDTHxHEIGHT'), ap.add_argument('--fps',
      type=int, default=24), ap.add_argument('--corner', choices=CORNERS, default='top-right'), ap.add_argument('--scale', type=float, default=0.36, help='pip: size of the inset')
      , ap.add_argument('--ratio', type=float, default=0.5, help='split: height of the upper part'), (a := ap.parse_args(argv)))
    try:
        width, height = map(int, a.size.lower().split('x'))
        r = compose(a.layout, a.first, a.second, a.out, seconds=a.seconds, width=width, height=height, fps=a.fps, corner=a.corner, scale=a.scale, ratio=a.ratio)
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
if __name__ == '__main__':
    sys.exit(main())
SAMPLES, WEIGHTS, FACE, BLUR, ALIKE = (240, {'sharpness': 0.45, 'exposure': 0.3, 'contrast': 0.25}, 0.5, 0.35, 0.9)
def measure(gray: np.ndarray) -> dict[str, float]:
    return ((lost := float(((gray < 6) | (gray > 249)).mean())), {'laplacian': float(cv2.Laplacian(gray, cv2.CV_64F).var()), 'exposure': max(0.0, 1 - abs(float(gray.mean()) - 118)
      / 118) * (1 - lost), 'contrast': min(1.0, float(gray.std()) / 64)})[-1]
def pick(video, info: dict, count: int=5, faces: bool=False) -> tuple[list[dict], dict]:
    if count < 1:
        raise ValueError('count has to be at least 1')
    find = face_detector() if faces else None
    if faces and (not find):
        raise ValueError('no face detector available (bundled YuNet ONNX and OpenCV Haar both unavailable); leave --faces out')
    (num, den), scale = (map(int, info['fps'].split('/')), min(1.0, 640 / max(info['width'], info['height'])))
    (w, h), (every, t), (rows, left) = ((round(info['width'] * scale), round(info['height'] * scale)), (max(1, info['frames'] // SAMPLES), Thresholds()), ([], {'black': 0,
      'blank': 0, 'blurred': 0}))
    for k, gray in enumerate(decode(video, w, h, gray=True, every=every)):
        i = k * every
        if black_frames(gray[None], t.black_mean, t.black_p99):
            left['black'] += 1
        elif gray.std() < 6:
            left['blank'] += 1
        else:
            _ = ((face := (max((b[2] * b[3] for b in find(gray)), default=0) / gray.size if find else 0.0)), rows.append({'frame': i, 'at_s': round(i * den / num, 3), **measure(
              gray), 'face': face, 'gray': cv2.resize(gray, (w // 4, h // 4), interpolation=cv2.INTER_AREA)}))
    if not rows:
        raise ValueError('every frame is black or blank')
    _ = ((middle := float(np.median([r['laplacian'] for r in rows]))), (sharp := [r for r in rows if r['laplacian'] >= BLUR * middle]), left.__setitem__('blurred', len(rows) -
      len(sharp)), (best := max(r['laplacian'] for r in sharp)))
    for r in sharp:
        _ = (r.__setitem__('sharpness', float(np.sqrt(r['laplacian'] / best))), r.__setitem__('score', sum((v * r[k] for k, v in WEIGHTS.items())) + FACE * min(1.0, r['face']
          / 0.05)))
    sharp.sort(key=lambda r: (-r['score'], r['frame']))
    apart, chosen = (info['frames'] / (3 * count), [])
    for near, alike in ((apart, ALIKE), (0, ALIKE), (apart / 2, 0.98)):
        for r in sharp:
            if len(chosen) < count and r not in chosen and all(abs(r['frame'] - c['frame']) > near and similarity(c['gray'], r['gray']) < alike and (np.abs(r['gray'].astype(
              np.int16) - c['gray']).mean() > 2) for c in chosen):
                chosen.append(r)
    return (sorted(chosen, key=lambda r: -r['score']), left)
def titled(frame: np.ndarray, title: str, video: Path) -> np.ndarray:
    h, w = frame.shape[:2]
    return ((tl := Timeline(width=w, height=h, total_frames=1, cuts=[Cut(id='cover', first=0, last=0, source=video)])), (layer := CardLayer(Card(text=title, first=0, last=0,
      position='bottom', size=0.09, backing='clean_shadow'), tl)), layer.solve([frame]), (out := frame.copy()), layer.draw(out), out)[-1]
def covers(video, out, *, count: int=5, title: str='', faces: bool=False) -> dict:
    video, out = (Path(video), Path(out))
    info = probe(video)
    chosen, left = pick(video, info, count, faces)
    _ = (out.mkdir(parents=True, exist_ok=True), (rows := []))
    for n, r in enumerate(chosen, 1):
        _ = ((frame := next(iter(decode(video, info['width'], info['height'], start=r['frame'], count=1)))), (files := {'file': f'cover_{n}.png'}), write_image(out / files['file']
          , frame))
        if title:
            _ = (files.__setitem__('titled', f'cover_{n}_title.png'), write_image(out / files['titled'], titled(frame, title, video)))
        rows.append({'rank': n, **files, 'frame': r['frame'], 'at_s': r['at_s'], 'score': round(r['score'], 4), **{k: round(r[k], 4) for k in ('laplacian', *WEIGHTS, *(['face'] if
          faces else []))}})
    return ((notes := ([] if len(rows) == count else [f'only {len(rows)} frames are sharp and different enough'])), (report := {'video': video.name, 'covers': rows, 'left_out':
      left, 'notes': notes, 'choice': 'a person picks; put at_s into cover_s of meta.json', 'forecast': FORECAST}), atomic_write_json(out / 'covers_report.json', report), report)[
      -1]
def _cover_picker_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge covers', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('video', type=Path),
      ap.add_argument('--out', type=Path, required=True), ap.add_argument('--count', type=int, default=5), ap.add_argument('--title', default='',
      help='also write every cover with this title on it'), ap.add_argument('--faces', action='store_true', help='prefer frames that show a face'), (a := ap.parse_args(argv)))
    try:
        r = covers(a.video, a.out, count=a.count, title=a.title, faces=a.faces)
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
ALIGN = {'bottom': 2, 'center': 5, 'top': 8}
def srt(words: Words, *, max_words: int | None=None) -> str:
    def clock(s: float) -> str:
        return ((ms := round(s * 1000)), f'{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}')[-1]
    return '\n'.join((f"{i}\n{clock(c.start_s)} --> {clock(c.end_s)}\n{c.text.replace('-->', '->')}\n" for i, c in enumerate(words.cues(max_words=max_words), 1)))
def ass(words: Words, width: int=1080, height: int=1920, *, color: str='#FFFFFF', highlight_color: str='#FFC83D', size: float=0.06, position: str='bottom', font:
  str='Noto Sans CJK TC', safe_area: SafeArea | dict | None=None, speaker_colors: Mapping[str, str] | None=None, keywords: Sequence[str]=(), keyword_color: str | None=None,
  max_words: int | None=None) -> str:
    def paint(c: str) -> str:
        return f'&H00{c[5:7]}{c[3:5]}{c[1:3]}'.upper()
    def tag_paint(c: str) -> str:
        return f'&H{c[5:7]}{c[3:5]}{c[1:3]}&'.upper()
    def clock(cs: int) -> str:
        return f'{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}'
    def safe(text: str) -> str:
        return ((cleaned := re.sub('[\\r\\n\\x00-\\x1f]+', ' ', text)), cleaned.replace('\\', '\\\u2060').replace('{', '\\{').replace('}', '\\}'))[-1]
    _ = ((eff_speaker_colors := ({k: v for k, v in speaker_colors.items() if k and v} if speaker_colors else {})), (eff_kw_color := (keyword_color or highlight_color)))
    def event(c: Cue) -> str:
        begin, out = (round(c.start_s * 100), '')
        _ = ((at := begin), (kw_flags := match_keywords(c.words, keywords)), (cur_2c := color), (speakers := {re.sub('[\\r\\n,\\x00-\\x1f]+', ' ', w.speaker).strip() for w in
          c.words if w.speaker}), speakers.discard(''), (actor := (next(iter(speakers)) if len(speakers) == 1 else '')))
        for idx, (w, text) in enumerate(zip(c.words, glue(w.word for w in c.words))):
            a, b = (round(w.start_s * 100), round(w.end_s * 100))
            _ = ((want_2c := (eff_kw_color if kw_flags[idx] else eff_speaker_colors[w.speaker] if eff_speaker_colors and w.speaker in eff_speaker_colors else color)), (
              color_tag := (f'\\2c{tag_paint(want_2c)}' if want_2c != cur_2c else '')), (cur_2c := want_2c))
            out += (f'{{\\k{a - at}}}' if a > at else '') + f'{{{color_tag}\\k{b - a}}}{safe(text)}'
            at = b
        return f'Dialogue: 0,{clock(begin)},' + f'{clock(max(round(c.end_s * 100), begin + 1))},Karaoke,{actor}' + f',0,0,0,,{out.rstrip()}'
    if safe_area is None:
        margin_l = margin_r = round(width * 0.1)
        margin_v = round(height * (0.12 if position == 'top' else 0.2))
    else:
        _ = ((sa := (safe_area if isinstance(safe_area, SafeArea) else SafeArea.model_validate(safe_area))), (margin_l := round(width * sa.left)), (margin_r := round(width *
          sa.right)), (margin_v := round(height * (sa.top if position == 'top' else sa.bottom if position == 'bottom' else 0.0))))
    return ((dark_ink := (float(luminance(rgb(color))) <= 0.18)), (outline_colour := ('&H00FFFFFF' if dark_ink else '&H00000000')), (back_colour := ('&H80FFFFFF' if dark_ink else
      '&H80000000')), (px := round(size * min(width, height))), '\n'.join(['[Script Info]', 'ScriptType: v4.00+', f'PlayResX: {width}', f'PlayResY: {height}', 'WrapStyle: 0',
      'ScaledBorderAndShadow: yes', '', '[V4+ Styles]', 'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, Bac'
      'kColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderS' 'tyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
      f'Style: Karaoke,{font},{px},{paint(highlight_color)},' + f'{paint(color)},{outline_colour},{back_colour}' +
      f',-1,0,0,0,100,100,0,0,1,{max(1, px // 14)},0,{ALIGN[position]},' + f'{margin_l},{margin_r},{margin_v},1', '', '[Events]',
      'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text', *map(event, words.cues(max_words=max_words))]) + '\n')[-1]
def write(words: Words, folder: Path, name: str, width: int=1080, height: int=1920, **style) -> list[str]:
    return (folder.mkdir(parents=True, exist_ok=True), (max_words := (style.pop('max_words_per_cue', None) or style.pop('max_words', None))), [(folder / f'{name}.{ext}')
      .write_text(text, encoding='utf-8', newline='\n') for ext, text in (('srt', srt(words, max_words=max_words)), ('ass', ass(words, width, height, max_words=max_words, **style)
      ))], [f'{name}.srt', f'{name}.ass'])[-1]
def _subtitles_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge subtitles', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('words',
      type=Path), ap.add_argument('--out', type=Path, help='folder; default: next to words.json'), ap.add_argument('--size', default='1080x1920',
      help='picture size of the film, for the ASS file'), (a := ap.parse_args(argv)))
    try:
        width, height = map(int, a.size.lower().split('x'))
        files = write(Words.model_validate_json(a.words.read_bytes()), a.out or a.words.parent, a.words.stem, width, height)
    except (ValueError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print('\n'.join(files)), 0)[-1]
def snap_cuts_to_beats(cuts: Sequence[Cut], beats: Sequence[float], *, fps: int=24, max_shift_s: float=0.25, min_cut_s: float=0.5, source_frames: dict[str, int] |
  None=None) -> tuple[Cut, ...]:
    if not cuts:
        raise ValueError('cuts cannot be empty')
    if min_cut_s <= 0 or fps <= 0:
        raise ValueError('min_cut_s and fps must be positive')
    _ = ((shots := [ShotTime(id=c.id, first=c.first, last=c.last) for c in cuts]), (min_base := max(1, round(min_cut_s * fps))), (min_f := []), (max_f := []), (total := (cuts[-1]
      .last + 1)))
    for k, c in enumerate(cuts):
        _ = ((t_need := (c.transition.frames if c.transition else 1)), min_f.append(max(min_base, t_need)), (handle := (cuts[k + 1].transition.handle if k + 1 < len(cuts) and
          cuts[k + 1].transition else 0)))
        if source_frames and c.id in source_frames:
            avail = source_frames[c.id] - c.trim - handle
            if avail < min_f[-1]:
                raise ValueError(f'{c.id}: source has only {avail} usable frames after trim/handle, need {min_f[-1]}')
            max_f.append(avail)
        else:
            max_f.append(total)
    return ((snapped := beatsync.snap_cuts_to_beats(shots, beats, max_shift_s=max_shift_s, fps=fps, min_frames=min_f, max_frames=max_f)), tuple((c.model_copy(update={'first':
      s.first, 'last': s.last}) for c, s in zip(cuts, snapped))))[-1]
def _edge_dead_counts(video, trim: int, count: int, width: int, height: int, mad: float, max_trim: int) -> tuple[int, int]:
    if count <= 2 or max_trim <= 0:
        return (0, 0)
    _ = ((size := (SMALL if width <= height else SMALL[::-1])), (frames := list(decode(video, *size, gray=True, start=trim, count=count))))
    if len(frames) <= 2:
        return (0, 0)
    lead = 0
    while lead < max_trim and lead + 1 < len(frames) - 1:
        if float(np.abs(frames[lead + 1].astype(np.int16) - frames[lead]).mean()) <= mad:
            lead += 1
        else:
            break
    trail = 0
    while trail < max_trim and len(frames) - 1 - trail > lead + 1:
        idx = len(frames) - 1 - trail
        if float(np.abs(frames[idx].astype(np.int16) - frames[idx - 1]).mean()) <= mad:
            trail += 1
        else:
            break
    return (lead, trail)
def trim_dead_edges(tl: Timeline, *, static_mad: float=0.6, max_trim_s: float=1.0, voice_spans: Sequence[tuple[float, float]]=()) -> tuple[Timeline, list[dict]]:
    _ = ((max_trim := max(0, round(max_trim_s * tl.fps))), (voice_frames := [(int(a * tl.fps), int(b * tl.fps)) for a, b in voice_spans]), (new_cuts := []), (cut_map := []), (
      report := []), (at := 0))
    for k, c in enumerate(tl.cuts):
        handle = tl.handle(k)
        if c.camera == 'locked':
            _ = ((nc := c.model_copy(update={'first': at, 'last': at + c.frames - 1})), new_cuts.append(nc), cut_map.append((c.first, c.last, c.first, c.last, at, at + c.frames -
              1)), report.append({'id': c.id, 'skipped': 'camera=locked', 'trimmed_head': 0, 'trimmed_tail': 0}))
            at += c.frames
            continue
        if not c.source.is_file():
            raise FileNotFoundError(f'{c.id}: missing source {c.source}')
        info = probe(c.source)
        lead, trail = _edge_dead_counts(c.source, c.trim, c.frames, info['width'], info['height'], static_mad, max_trim)
        lead = 0 if any((a <= c.first < b or a < c.first + lead <= b for a, b in voice_frames)) else lead
        _ = ((trail := (0 if any((a <= c.last < b or a <= c.last - trail < b for a, b in voice_frames)) else trail)), (min_keep := max(1, c.transition.frames if c.transition else
          1)))
        if c.frames - lead - trail < min_keep:
            _ = ((allow := max(0, c.frames - min_keep)), (lead := min(lead, allow)), (trail := min(trail, allow - lead)))
        keep = c.frames - lead - trail
        if c.trim + lead + keep + handle > info['frames']:
            _ = ((lead := 0), (keep := (c.frames - trail)))
        _ = ((nc := c.model_copy(update={'first': at, 'last': at + keep - 1, 'trim': c.trim + lead})), new_cuts.append(nc), cut_map.append((c.first, c.last, c.first + lead,
          c.first + lead + keep - 1, at, at + keep - 1)), report.append({'id': c.id, 'skipped': '', 'trimmed_head': lead, 'trimmed_tail': trail}))
        at += keep
    if at != tl.total_frames and tl.audio is not None and (not tl.audio_loop):
        _ = ((aud_s := (audio_seconds(tl.audio) if tl.audio.is_file() else tl.total_frames / tl.fps)), (new_s := (at / tl.fps)))
        if abs(aud_s - new_s) > Encoder.AUDIO_TOLERANCE_S:
            raise AudioDurationMismatchError(f'trim_dead_edges shortened timeline to {new_s:.2f}' + f' s but fixed audio lasts {aud_s:.2f}' +
              ' s (re-render audio, pass voice_spans, or set audio_loop=True)')
    def _map_frame(old_f: int) -> int:
        for o0, o1, ks, ke, n0, n1 in cut_map:
            if o0 <= old_f <= o1:
                return n0 if old_f <= ks else n1 if old_f >= ke else n0 + (old_f - ks)
        return max(0, min(at - 1, old_f))
    def _map_time(old_s: float) -> float:
        f_pos = old_s * tl.fps
        for o0, o1, ks, ke, n0, n1 in cut_map:
            if o0 <= f_pos <= o1 + 1:
                return n0 / tl.fps if f_pos <= ks else (n1 + 1) / tl.fps if f_pos >= ke + 1 else (n0 + (f_pos - ks)) / tl.fps
        return max(0.0, min(at / tl.fps, old_s))
    _ = ((cards := []), (prev_last_by_pos := {}))
    for card in tl.cards:
        _ = ((nf := _map_frame(card.first)), (nl := _map_frame(card.last)))
        nf = max(nf, prev_last_by_pos[card.position] + 1) if card.position in prev_last_by_pos else nf
        if nf >= at or nl < nf:
            continue
        motion_span = card.settled - card.first
        if nf + motion_span <= nl:
            _ = (cards.append(card.model_copy(update={'first': nf, 'last': nl})), prev_last_by_pos.__setitem__(card.position, nl))
    _ = ((new_total_s := (at / tl.fps)), (chapters_out := []), (prev_start_s := (-1.0)), (prev_end_s := (-1.0)))
    for ch in tl.chapters:
        ns = round(_map_time(ch.start_s), 6)
        ns = max(ns, prev_end_s) if prev_end_s >= 0 else ns
        ns = round(prev_start_s + 0.0001, 6) if ns <= prev_start_s else ns
        if ns >= new_total_s - 1e-06:
            continue
        ne = round(min(new_total_s, _map_time(ch.end_s)), 6) if ch.end_s is not None else None
        if ne is not None and ne <= ns:
            continue
        _ = (chapters_out.append(ch.model_copy(update={'start_s': ns, 'end_s': ne})), (prev_start_s := ns), (prev_end_s := (ne if ne is not None else -1.0)))
    brand = tl.brand
    return ((brand := (brand.model_copy(update={'end_card_frames': at}) if brand is not None and brand.end_card_frames > at else brand)), (out_tl := tl.model_copy(update={'cuts':
      tuple(new_cuts), 'cards': tuple(cards), 'chapters': tuple(chapters_out), 'brand': brand, 'total_frames': at})), (Timeline.model_validate(out_tl.model_dump(mode='json')),
      report))[-1]
def _motion_peak_window(video, start: int, count: int, width: int, height: int) -> int:
    if count <= 2:
        return start
    _ = ((size := (SMALL if width <= height else SMALL[::-1])), (prev := None))
    best_i, best_e = (0, -1.0)
    for i, gray in enumerate(decode(video, *size, gray=True, start=start, count=count)):
        if prev is not None:
            e = float(np.abs(gray.astype(np.int16) - prev).mean())
            if e > best_e:
                best_e, best_i = (e, i)
        prev = gray
    return start + best_i
def align_peaks_to_beats(tl: Timeline, beats: beatsync.Beats | Sequence[float], *, voice_spans: Sequence[tuple[float, float]]=(), max_shift_s: float=0.5) -> tuple[Timeline, list[
  dict]]:
    anchors = sorted(set(beats.drops or beats.downbeats or beats.beats)) if isinstance(beats, beatsync.Beats) else sorted(set(float(b) for b in beats))
    if not anchors:
        return (tl, [])
    _ = ((anchor_frames := [round(b * tl.fps) for b in anchors]), (voice_frames := [(int(a * tl.fps), int(b * tl.fps)) for a, b in voice_spans]), (max_shift_f := max(0, round(
      max_shift_s * tl.fps))), (occupied := {}))
    for k, c in enumerate(tl.cuts):
        _ = ((key := str(c.source.resolve())), occupied.setdefault(key, []).append((k, c.trim, c.trim + c.frames + tl.handle(k))))
    _ = ((info_cache := {}), (new_cuts := []), (report := []))
    for k, c in enumerate(tl.cuts):
        handle = tl.handle(k)
        if c.camera == 'locked' or any((a < c.last + 1 and c.first < b for a, b in voice_frames)):
            _ = (new_cuts.append(c), report.append({'id': c.id, 'shifted': 0, 'skipped': 'locked_or_voice'}))
            continue
        if not c.source.is_file():
            _ = (new_cuts.append(c), report.append({'id': c.id, 'shifted': 0, 'skipped': 'missing_source'}))
            continue
        in_cut = [af for af in anchor_frames if c.first <= af <= c.last]
        if not in_cut or max_shift_f == 0:
            _ = (new_cuts.append(c), report.append({'id': c.id, 'shifted': 0, 'skipped': 'no_anchor'}))
            continue
        key = str(c.source.resolve())
        if key not in info_cache:
            info_cache[key] = probe(c.source)
        _ = ((info := info_cache[key]), (src_frames := int(info['frames'])), (win_start := max(0, c.trim - max_shift_f)), (win_end := min(src_frames, c.trim + c.frames +
          max_shift_f)), (peak_f := _motion_peak_window(c.source, win_start, max(1, win_end - win_start), info['width'], info['height'])), (best_af := min(in_cut, key=lambda af:
          abs(peak_f - (af - c.first) - c.trim))), (target_offset := (best_af - c.first)), (want_trim := (peak_f - target_offset)), (delta := max(-max_shift_f, min(max_shift_f,
          want_trim - c.trim))), (cand_trim := (c.trim + delta)), (max_trim := (src_frames - c.frames - handle)), (cand_trim := max(0, min(max_trim, cand_trim))), (cand_end := (
          cand_trim + c.frames + handle)), (clash := any((ok != k and cand_trim < oe and (os_ < cand_end) for ok, os_, oe in occupied.get(key, ())))))
        if clash or cand_trim == c.trim:
            _ = (new_cuts.append(c), report.append({'id': c.id, 'shifted': 0, 'skipped': 'same_source_overlap' if clash else ''}))
            continue
        _ = (occupied.__setitem__(key, [(ok, cand_trim if ok == k else os_, cand_end if ok == k else oe) for ok, os_, oe in occupied[key]]), new_cuts.append(c.model_copy(update={
          'trim': cand_trim})), report.append({'id': c.id, 'shifted': cand_trim - c.trim, 'anchor_frame': best_af, 'peak_frame': peak_f}))
    return ((out_tl := tl.model_copy(update={'cuts': tuple(new_cuts)})), (Timeline.model_validate(out_tl.model_dump(mode='json')), report))[-1]
VIDEO_EXT, _ASCII_TOK, _CJK_RUN, _CAMEL_BOUND = (frozenset({'.mp4', '.mov', '.mkv', '.webm'}), re.compile('[a-z0-9]{2,}'), re.compile(
  '[\\u4e00-\\u9fff\\u3040-\\u30ff\\uac00-\\ud7af]+'), re.compile('([a-z0-9])([A-Z])'))
def _semantic_tokens(text: str, *, allow_single_cjk: bool=False) -> set[str]:
    _ = ((expanded := _CAMEL_BOUND.sub('\\1 \\2', text)), (low := expanded.lower()), (toks := set(_ASCII_TOK.findall(low))))
    for run in _CJK_RUN.findall(low):
        if len(run) >= 2:
            _ = (toks.add(run), [toks.add(run[i:i + 2]) for i in range(len(run) - 1)], toks.update(run) if allow_single_cjk else None)
        else:
            _ = toks.add(run) if allow_single_cjk else None
    return toks
def _semantic_score(orig_clip_path: Path, query_tokens: set[str], single_cjk_keywords: set[str] | None=None) -> int:
    if not query_tokens and (not single_cjk_keywords):
        return 0
    _ = ((stem := orig_clip_path.stem.replace('_', ' ').replace('-', ' ')), (clip_toks := _semantic_tokens(stem, allow_single_cjk=bool(single_cjk_keywords))), (score := len(
      clip_toks & query_tokens)))
    if single_cjk_keywords:
        score += len(set(stem) & single_cjk_keywords)
    return score
def insert_broll(tl: Timeline, broll_clips: Sequence[Path], *, min_talk_s: float=5.0, protect_head_s: float=1.5, insert_s: float=2.5, keywords: Sequence[str] | None=None,
  transcript_text: str='', auto_conform: bool=False, work_dir: Path | None=None) -> tuple[Timeline, list[dict]]:
    if min_talk_s <= 0 or protect_head_s < 0 or insert_s <= 0:
        raise ValueError('min_talk_s and insert_s must be positive, protect_head_s non-negative')
    _ = ((seen_resolved := set()), (want_fps := f'{tl.fps}/1'), (pool := []), (orig_paths := {}), (broll_frames := {}), (conformed_flags := {}), (cache_dir := (Path(work_dir) if
      work_dir is not None else Path(tempfile.gettempdir()) / 'reelforge_broll_conform')))
    for raw_p in broll_clips:
        p = Path(raw_p)
        if not p.is_file() or not is_media(p):
            continue
        rp = p.resolve()
        if rp in seen_resolved:
            continue
        seen_resolved.add(rp)
        try:
            info = probe(p)
        except Exception:
            continue
        if int(info.get('width', 0)) <= 0 or int(info.get('height', 0)) <= 0 or int(info.get('frames', 0)) < 2:
            continue
        _ = ((use_p := p), (was_conformed := False))
        if info.get('fps') != want_fps:
            if not auto_conform:
                continue
            src_num, src_den = map(int, str(info['fps']).split('/'))
            _ = ((src_fps := max(1e-06, src_num / max(1, src_den))), (est_frames := max(2, int(round(int(info['frames']) * tl.fps / src_fps)))), cache_dir.mkdir(parents=True,
              exist_ok=True), (key := sha256_file(p)[:12]), (conformed_p := (cache_dir / f'{p.stem}.{key}.{tl.width}x{tl.height}_{tl.fps}fps.mp4')), atomic_cache_write(
              conformed_p, lambda tmp, src=p, n=est_frames: conform(src, tmp, tl.width, tl.height, tl.fps, n, in_s=0.0, hold=True)) if not conformed_p.is_file() else None, (
              info := probe(conformed_p)), (use_p := conformed_p), (was_conformed := True))
        _ = (pool.append(use_p), orig_paths.__setitem__(use_p, p), broll_frames.__setitem__(use_p, int(info['frames'])), conformed_flags.__setitem__(use_p, was_conformed))
    if not pool:
        return (tl, [])
    _ = ((single_cjk_kw := {k.strip() for k in keywords or () if len(k.strip()) == 1 and _CJK_RUN.fullmatch(k.strip())}), (base_query := _semantic_tokens(' '.join(keywords or ())
      + ' ' + transcript_text)), (behind_spans := [(card.first, card.last) for card in tl.cards if card.layer == 'behind_subject']), (min_talk_f := max(3, round(min_talk_s *
      tl.fps))), (head_f := max(1, round(protect_head_s * tl.fps))), (want_f := max(2, round(insert_s * tl.fps))), (new_cuts := []), (report := []), (available := list(pool)))
    for k, c in enumerate(tl.cuts):
        handle_next = tl.handle(k)
        if c.frames < min_talk_f or not available:
            new_cuts.append(c)
            continue
        _ = ((cut_query := (base_query | _semantic_tokens(c.id.replace('_', ' ').replace('-', ' ')))), (best_idx := 0))
        if cut_query or single_cjk_kw:
            best_score = -1
            for idx_c, cand in enumerate(available):
                sc = _semantic_score(orig_paths[cand], cut_query, single_cjk_kw)
                if sc > best_score:
                    _ = ((best_score := sc), (best_idx := idx_c))
        _ = ((clip_path := available[best_idx]), (avail_broll := broll_frames[clip_path]), (lead_f := max(head_f - c.first, max(1, round(1.0 * tl.fps)), c.transition.frames if
          c.transition else 1)), (tail_min := max(1, round(1.0 * tl.fps))), (max_broll := min(want_f, avail_broll, c.frames - lead_f - tail_min)))
        if max_broll < max(2, round(0.5 * tl.fps)):
            new_cuts.append(c)
            continue
        _ = ((spare := (c.frames - lead_f - tail_min - max_broll)), (before_f := (lead_f + spare // 2)), (br_first := (c.first + before_f)), (br_last := (br_first + max_broll - 1)
          ))
        if any((a <= br_last and br_first <= b for a, b in behind_spans)):
            new_cuts.append(c)
            continue
        _ = (available.pop(best_idx), (c_before := c.model_copy(update={'id': f'{c.id}_a', 'first': c.first, 'last': c.first + before_f - 1, 'trim': c.trim})), (c_broll := Cut(
          id=f'{c.id}_broll', first=c_before.last + 1, last=c_before.last + max_broll, source=clip_path, trim=0, enter='cut', camera='moving')), (c_after := c.model_copy(update={
          'id': f'{c.id}_b', 'first': c_broll.last + 1, 'last': c.last, 'trim': c.trim + before_f + max_broll, 'enter': 'cut', 'transition': None})))
        assert c_before.frames + c_broll.frames + c_after.frames == c.frames
        assert c_after.last == c.last
        if handle_next > 0 and c_after.trim + c_after.frames + handle_next != c.trim + c.frames + handle_next:
            raise AssertionError('source end alignment drifted')
        _ = (new_cuts.extend((c_before, c_broll, c_after)), (orig_p := orig_paths[clip_path]), report.append({'cut_id': c.id, 'broll': orig_p.name, 'source_path': str(orig_p),
          'source_sha256': sha256_file(orig_p), 'first': c_broll.first, 'last': c_broll.last, 'frames': max_broll, 'resumed_trim': c_after.trim, 'semantic_score': _semantic_score(
          orig_p, cut_query, single_cjk_kw), 'auto_conformed': conformed_flags.get(clip_path, False)}))
    return ((out_tl := Timeline.model_validate(tl.model_dump(mode='python') | {'cuts': tuple(new_cuts)})), (out_tl, report))[-1]
def _broll_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge broll', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('timeline', type=Path)
      , ap.add_argument('--broll-dir', type=Path, required=True, help='folder containing B-Roll video clips'), ap.add_argument('--out', type=Path, required=True,
      help='output timeline.json path'), ap.add_argument('--min-talk', type=float, default=5.0, metavar='SECONDS'), ap.add_argument('--protect-head', type=float, default=1.5,
      metavar='SECONDS'), ap.add_argument('--insert-s', type=float, default=2.5, metavar='SECONDS'), ap.add_argument('--keywords', default='',
      help='comma-separated semantic keywords for B-Roll matching'), ap.add_argument('--transcript', type=Path, default=None,
      help='optional transcript/text file for semantic B-Roll scoring'), ap.add_argument('--auto-conform', action='store_true',
      help='automatically conform B-Roll clips whose FPS differs from the timeline'), (a := ap.parse_args(argv)))
    try:
        _ = ((tl := Timeline.model_validate_json(a.timeline.read_bytes())), (clips := sorted(p for p in a.broll_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT)),
          (kw := ([x.strip() for x in a.keywords.split(',') if x.strip()] if a.keywords else None)), (tr_txt := (a.transcript.read_text(encoding='utf-8') if a.transcript and
          a.transcript.is_file() else '')))
        out_tl, rep = insert_broll(tl, clips, min_talk_s=a.min_talk, protect_head_s=a.protect_head, insert_s=a.insert_s, keywords=kw, transcript_text=tr_txt,
          auto_conform=a.auto_conform, work_dir=a.out.parent / 'broll_conformed' if a.auto_conform else None)
        _ = (a.out.parent.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out, out_tl.model_dump(mode='json')))
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps({'inserted': len(rep), 'out': str(a.out), 'items': rep}, ensure_ascii=False, indent=1)), 0)[-1]
DEFAULT_PLATFORM, LONGFORM_PRESETS = ('youtube_longform', {'1080p': (1920, 1080), '4k': (3840, 2160)})
def format_timestamp(seconds: float, *, use_hours: bool=False) -> str:
    total = max(0, int(round(seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}' if use_hours or h > 0 else f'{m:02d}:{s:02d}'
def format_chapters(chapters: Sequence[Chapter], *, total_s: float=0.0) -> str:
    if not chapters:
        return ''
    return ((use_hours := (total_s >= 3600 or any((ch.start_s >= 3600 for ch in chapters)))), (lines := [f'{format_timestamp(ch.start_s, use_hours=use_hours)} {ch.title}' for
      ch in chapters]), '\n'.join(lines) + '\n')[-1]
def chapters_from_timeline(tl: Timeline) -> tuple[Chapter, ...]:
    return tl.chapters if tl.chapters else tuple(Chapter(title=c.id, start_s=round(c.first / tl.fps, 3)) for c in tl.cuts)
def write_chapters(tl: Timeline, out: Path) -> str:
    return ((chs := chapters_from_timeline(tl)), (text := format_chapters(chs, total_s=tl.total_frames / tl.fps)), (out := Path(out)), out.parent.mkdir(parents=True,
      exist_ok=True), atomic_write_text(out, text), text)[-1]
def assemble_longform(tl: Timeline, out: Path, *, chapters_out: Path | None=None, font: str | None=None, encoder: str=hardware.SOFTWARE, draft: bool=False) -> dict:
    ratio = tl.width / tl.height
    if abs(ratio - 16 / 9) >= 0.02:
        raise ValueError(f'longform expects 16:9 dimensions (e.g. 1920x1080 or 3840x2160), got {tl.width}x{tl.height}')
    return ((out := Path(out)), out.parent.mkdir(parents=True, exist_ok=True), (made := assemble(tl, out, font=font, encoder=encoder, draft=draft)), (ch_path := (Path(
      chapters_out) if chapters_out else out.with_name('chapters.txt'))), (ch_text := write_chapters(tl, ch_path)), made | {'aspect_ratio': '16:9', 'chapters_file': str(ch_path),
      'chapters_count': len(chapters_from_timeline(tl)), 'chapters_preview': ch_text.splitlines()[:10], 'default_platform': DEFAULT_PLATFORM})[-1]
def repurpose_to_shorts(video: Path, out_dir: Path, *, count: int=3, seconds: float=30.0, width: int=1080, height: int=1920, words: Words | None=None, copy_clip:
  bool=False) -> dict:
    video, out_dir = (Path(video), Path(out_dir))
    _ = ((clips_dir := (out_dir / 'clips')), (shorts_dir := (out_dir / 'shorts')), shorts_dir.mkdir(parents=True, exist_ok=True), (clipped := clipper.clip(video, clips_dir,
      count=count, seconds=seconds, words=words, copy=copy_clip)), (shorts := []))
    for row in clipped['clips']:
        _ = ((clip_path := (clips_dir / row['out_path'])), (short_name := f"short_{row['rank']:02d}.mp4"), (short_path := (shorts_dir / short_name)), (ref := reframe.reframe(
          clip_path, short_path, width=width, height=height)), shorts.append({'rank': row['rank'], 'source_clip': str(clip_path.relative_to(out_dir).as_posix()), 'short_video':
          str(short_path.relative_to(out_dir).as_posix()), 'start_s': row['start_s'], 'end_s': row['end_s'], 'score': row['score'], 'reason': row['reason'], 'reframe': {k: v for
          k, v in ref.items() if k != 'path'}}))
    return ((report := {'source': video.name, 'order': ['clip', 'reframe'], 'target_size': f'{width}x{height}', 'shorts': shorts, 'forecast': dict(FORECAST)}), atomic_write_json(
      out_dir / 'longform_shorts_report.json', report), report)[-1]
def _longform_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge longform', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), (sub := ap.add_subparsers(
      dest='subcmd', required=True)), (p_asm := sub.add_parser('assemble', help='assemble a 16:9 multi-chapter master and write chapters.txt')), p_asm.add_argument('timeline',
      type=Path), p_asm.add_argument('--out', type=Path, required=True), p_asm.add_argument('--chapters-out', type=Path,
      help='output path for YouTube chapters.txt (default: sibling chapters.txt)'), p_asm.add_argument('--encoder', choices=(hardware.SOFTWARE, 'auto'), default=hardware.SOFTWARE)
      , p_asm.add_argument('--draft', action='store_true'), memory.add_option(p_asm), (p_ch := sub.add_parser('chapters', help='export YouTube chapters.txt from a timeline.json'))
      , p_ch.add_argument('timeline', type=Path), p_ch.add_argument('--out', type=Path, required=True), (p_rep := sub.add_parser('repurpose',
      help='clip first, then 9:16 reframe each short clip (zero full-video intermediate)')), p_rep.add_argument('video', type=Path), p_rep.add_argument('--out', type=Path,
      required=True), p_rep.add_argument('--count', type=int, default=3), p_rep.add_argument('--seconds', type=float, default=30.0), p_rep.add_argument('--size',
      default='1080x1920', help='9:16 target size'), p_rep.add_argument('--words', type=Path, help='optional words.json for clip boundary snapping'), p_rep.add_argument('--copy',
      action='store_true', help='stream-copy clips before reframing'), memory.add_option(p_rep), (a := ap.parse_args(argv)))
    try:
        _ = memory.use(a.memory_profile) if hasattr(a, 'memory_profile') else None
        if a.subcmd == 'assemble':
            _ = ((tl := Timeline.model_validate_json(a.timeline.read_bytes())), (r := assemble_longform(tl, a.out, chapters_out=a.chapters_out, encoder=a.encoder, draft=a.draft)))
        elif a.subcmd == 'chapters':
            _ = ((tl := Timeline.model_validate_json(a.timeline.read_bytes())), (text := write_chapters(tl, a.out)), (r := {'chapters_file': str(a.out), 'chapters_count': len(
              text.splitlines())}))
        else:
            (w, h), words = (map(int, a.size.lower().split('x')), Words.model_validate_json(a.words.read_bytes()) if a.words else None)
            r = repurpose_to_shorts(a.video, a.out, count=a.count, seconds=a.seconds, width=w, height=h, words=words, copy_clip=a.copy)
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
DEFAULT_KERNEL_RADIUS_PX, _DEFAULT_FONTS = (4.0, ('/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
  'C:/Windows/Fonts/msjhbd.ttc', 'C:/Windows/Fonts/arialbd.ttf'))
def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    s = h.lstrip('#')
    if len(s) != 6:
        raise ValueError(f'expected #RRGGBB hex color, got {h!r}')
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
def _load_font(size_px: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in _DEFAULT_FONTS:
        if Path(p).is_file():
            try:
                return ImageFont.truetype(p, size=max(10, int(size_px)))
            except OSError:
                continue
    return ImageFont.load_default()
def safe_zoom_pan_trajectory(width: int, height: int, trajectory: Sequence[Mapping[str, float]], *, kernel_radius_px: float=DEFAULT_KERNEL_RADIUS_PX) -> tuple[float, list[dict[
  str, float]]]:
    if width <= 2 * kernel_radius_px or height <= 2 * kernel_radius_px:
        raise ValueError(f'frame {width}x{height} too small for kernel_radius_px={kernel_radius_px}')
    if not trajectory:
        raise ValueError('trajectory cannot be empty')
    _ = ((rk := float(kernel_radius_px)), (aspect_max := max(width / float(height), height / float(width))), (k_env := 1.0), (parsed := []))
    for idx, pt in enumerate(trajectory):
        _ = ((dx := float(pt.get('dx', 0.0))), (dy := float(pt.get('dy', 0.0))), (z := float(pt.get('z', pt.get('zoom', 1.0)))), (theta_deg := float(pt.get('theta_deg', 0.0))))
        if z <= 0.0 or not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(z) and math.isfinite(theta_deg)):
            raise ValueError(f'trajectory[{idx}] has non-finite or non-positive parameters: {pt}')
        _ = ((margin_x := (0.5 - rk / float(width))), (margin_y := (0.5 - rk / float(height))))
        if abs(dx) >= margin_x - 1e-09 or abs(dy) >= margin_y - 1e-09:
            raise ValueError(f'trajectory[{idx}] offset (dx={dx}, dy={dy}' + f') exceeds safe kernel-radius bounds (|dx| < {margin_x:.4f}' + f', |dy| < {margin_y:.4f})')
        _ = ((sx := (1.0 / (1.0 - 2.0 * abs(dx) - 2.0 * rk / float(width)))), (sy := (1.0 / (1.0 - 2.0 * abs(dy) - 2.0 * rk / float(height)))), (s_min := max(sx, sy)))
        if abs(theta_deg) > 1e-09:
            rad = math.radians(theta_deg)
            s_min *= abs(math.cos(rad)) + abs(math.sin(rad)) * aspect_max
        _ = ((k_env := max(k_env, s_min / z)), parsed.append({'dx': dx, 'dy': dy, 'z': z, 'theta_deg': theta_deg, 's_min': s_min}))
    return ((resolved := [{'dx': p['dx'], 'dy': p['dy'], 'z_requested': p['z'], 'z_eff': p['z'] * k_env, 'theta_deg': p['theta_deg'], 's_min': p['s_min']} for p in parsed]), (
      float(k_env), resolved))[-1]
def safe_zoom_pan_frame(frame_bgr: np.ndarray, *, dx: float=0.0, dy: float=0.0, zoom: float=1.0, theta_deg: float=0.0, out_size: tuple[int, int] | None=None, k_env: float |
  None=None, kernel_radius_px: float=DEFAULT_KERNEL_RADIUS_PX, border_value: tuple[int, int, int]=(0, 0, 0), return_meta: bool=False) -> np.ndarray | tuple[np.ndarray, dict[str,
  Any]]:
    h_in, w_in = frame_bgr.shape[:2]
    w_out, h_out = out_size if out_size is not None else (w_in, h_in)
    if k_env is None:
        eff_k, _ = safe_zoom_pan_trajectory(w_in, h_in, [{'dx': dx, 'dy': dy, 'z': zoom, 'theta_deg': theta_deg}], kernel_radius_px=kernel_radius_px)
    else:
        _ = ((eff_k := float(k_env)), safe_zoom_pan_trajectory(w_in, h_in, [{'dx': dx, 'dy': dy, 'z': zoom, 'theta_deg': theta_deg}], kernel_radius_px=kernel_radius_px))
    _ = ((z_eff := (float(zoom) * eff_k)), (sample_ratio := max(w_in / z_eff / float(w_out), h_in / z_eff / float(h_out))), (cx_src := ((w_in - 1) * 0.5 + dx * w_in)), (
      cy_src := ((h_in - 1) * 0.5 + dy * h_in)), (rad := math.radians(theta_deg)))
    cos_t, sin_t = (math.cos(rad), math.sin(rad))
    if sample_ratio > 1.05:
        _ = ((scale_mid := z_eff), (m_mid := np.array([[scale_mid * cos_t, -scale_mid * sin_t, (w_in - 1) * 0.5 - scale_mid * (cos_t * cx_src - sin_t * cy_src)], [scale_mid *
          sin_t, scale_mid * cos_t, (h_in - 1) * 0.5 - scale_mid * (sin_t * cx_src + cos_t * cy_src)]], dtype=np.float64)), (aligned := cv2.warpAffine(frame_bgr, m_mid, (w_in,
          h_in), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)), (out := cv2.resize(aligned, (w_out, h_out), interpolation=cv2.INTER_AREA)),
          (interp_used := 'INTER_AREA'))
    else:
        _ = ((scale_x := (z_eff * (w_out / float(w_in)))), (scale_y := (z_eff * (h_out / float(h_in)))))
        cx_dst, cy_dst = ((w_out - 1) * 0.5, (h_out - 1) * 0.5)
        _ = ((m_fwd := np.array([[scale_x * cos_t, -scale_x * sin_t, cx_dst - scale_x * (cos_t * cx_src - sin_t * cy_src)], [scale_y * sin_t, scale_y * cos_t, cy_dst - scale_y * (
          sin_t * cx_src + cos_t * cy_src)]], dtype=np.float64)), (out := cv2.warpAffine(frame_bgr, m_fwd, (w_out, h_out), flags=cv2.INTER_LANCZOS4,
          borderMode=cv2.BORDER_CONSTANT, borderValue=border_value)), (interp_used := 'INTER_LANCZOS4'))
    if return_meta:
        return (out, {'k_env': round(eff_k, 6), 'z_eff': round(z_eff, 6), 'sample_ratio': round(sample_ratio, 4), 'interpolation': interp_used, 'border_mode': 'BORDER_CONSTANT'})
    return out
def wrap_without_orphans(text: str, max_chars_per_line: int=16) -> list[str]:
    clean = text.strip()
    if not clean or len(clean) <= max_chars_per_line:
        return [clean] if clean else []
    if ' ' in clean and all(ord(c) < 128 for c in clean):
        _ = ((words := clean.split()), (lines := []), (cur := ''))
        for w in words:
            cand = f'{cur} {w}'.strip()
            if len(cand) <= max_chars_per_line or not cur:
                cur = cand
            else:
                _ = (lines.append(cur), (cur := w))
        return (lines.append(cur) if cur else None, lines)[-1]
    lines = [clean[i:i + max_chars_per_line] for i in range(0, len(clean), max_chars_per_line)]
    if len(lines) >= 2 and len(lines[-1]) == 1 and (len(lines[-2]) > 2):
        _ = (lines.__setitem__(-1, lines[-2][-1] + lines[-1]), lines.__setitem__(-2, lines[-2][:-1]))
    return lines
class EmphasisStyle(Strict):
    primary_color: str = '#FFFFFF'
    accent_color: str = '#E6C97A'
    shadow_color: str = '#0A0C10'
    shadow_blur_px: int = Field(default=6, ge=1, le=20)
    shadow_opacity: float = Field(default=0.88, ge=0.4, le=1.0)
    accent_hairline: bool = True
    max_chars_per_line: int = Field(default=16, ge=6, le=40)
    y_anchor: float = Field(default=0.78, ge=0.1, le=0.9)
class SubtitleCue(Strict):
    text: str = Field(min_length=1)
    emphasis_line: str = ''
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
class MotionSpec(Strict):
    width: int = Field(default=720, ge=64, le=3840)
    height: int = Field(default=1280, ge=64, le=3840)
    fps: int = Field(default=24, ge=12, le=60)
    duration_s: float = Field(default=3.0, gt=0.0, le=120.0)
    renderer: Literal['pillow', 'playwright'] = 'pillow'
    background_rgb: tuple[int, int, int] = (24, 28, 36)
    source_image: Path | None = None
    camera_start: dict[str, float] = {'dx': 0.0, 'dy': 0.0, 'z': 1.0, 'theta_deg': 0.0}
    camera_end: dict[str, float] = {'dx': 0.0, 'dy': 0.0, 'z': 1.08, 'theta_deg': 0.0}
    emphasis_style: EmphasisStyle = EmphasisStyle()
    cues: tuple[SubtitleCue, ...] = ()
    suppress_during_ranges: tuple[tuple[float, float], ...] = ()
def _overlay_frameless_subtitle(frame_bgr: np.ndarray, text: str, emphasis_line: str, style: EmphasisStyle) -> tuple[np.ndarray, float]:
    (h, w), base_rgba = (frame_bgr.shape[:2], Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)).convert('RGBA'))
    _ = ((shadow_layer := Image.new('RGBA', (w, h), (0, 0, 0, 0))), (text_layer := Image.new('RGBA', (w, h), (0, 0, 0, 0))), (sd := ImageDraw.Draw(shadow_layer)), (
      td := ImageDraw.Draw(text_layer)), (short_side := min(w, h)), (font_main := _load_font(int(round(short_side * 0.052)))), (font_accent := _load_font(int(round(short_side *
      0.036)))), (main_lines := wrap_without_orphans(text, style.max_chars_per_line)), (prim_rgb := _hex_to_rgb(style.primary_color)), (acc_rgb := _hex_to_rgb(style.accent_color))
      , (sh_rgb := _hex_to_rgb(style.shadow_color)), (sh_alpha := int(round(255 * style.shadow_opacity))), (y := int(round(h * style.y_anchor))))
    for line in main_lines:
        bbox = td.textbbox((0, 0), line, font=font_main)
        tw, th = (bbox[2] - bbox[0], bbox[3] - bbox[1])
        _ = ((x := ((w - tw) // 2)), [sd.text((x + ox, y + oy), line, font=font_main, fill=(*sh_rgb, sh_alpha)) for ox, oy in ((-2, 2), (2, 2), (0, 3), (0, 0))], td.text((x, y),
          line, font=font_main, fill=(*prim_rgb, 255)))
        y += th + max(6, int(round(short_side * 0.012)))
    if emphasis_line.strip():
        if style.accent_hairline:
            _ = ((bar_w := int(round(w * 0.22))), (x0 := ((w - bar_w) // 2)), td.rectangle((x0, y, x0 + bar_w, y + 2), fill=(*acc_rgb, 230)))
            y += 10
        bbox = td.textbbox((0, 0), emphasis_line.strip(), font=font_accent)
        tw, th = (bbox[2] - bbox[0], bbox[3] - bbox[1])
        _ = ((x := ((w - tw) // 2)), sd.text((x, y + 2), emphasis_line.strip(), font=font_accent, fill=(*sh_rgb, sh_alpha)), td.text((x, y), emphasis_line.strip(),
          font=font_accent, fill=(*acc_rgb, 255)))
    return ((blurred_shadow := shadow_layer.filter(ImageFilter.GaussianBlur(radius=style.shadow_blur_px))), (comp := Image.alpha_composite(Image.alpha_composite(base_rgba,
      blurred_shadow), text_layer).convert('RGB')), (out_bgr := cv2.cvtColor(np.asarray(comp), cv2.COLOR_RGB2BGR)), (wcag := float(contrast(luminance(np.array(prim_rgb,
      dtype=np.float32)), luminance(np.array(sh_rgb, dtype=np.float32))))), (out_bgr, round(wcag, 2)))[-1]
def render_motion_spec(spec: MotionSpec, out_mp4: Path | str) -> dict[str, Any]:
    _ = ((total_frames := max(1, int(round(spec.duration_s * spec.fps)))), (traj := []))
    for i in range(total_frames):
        _ = ((u := (i / float(max(1, total_frames - 1)))), (pt := {k: float(spec.camera_start.get(k, 0.0 if k != 'z' else 1.0)) * (1.0 - u) + float(spec.camera_end.get(k, 0.0 if
          k != 'z' else 1.0)) * u for k in ('dx', 'dy', 'z', 'theta_deg')}), traj.append(pt))
    if spec.source_image is not None and spec.source_image.is_file():
        src_bgr = cv2.imread(str(spec.source_image), cv2.IMREAD_COLOR)
        if src_bgr is None:
            raise ValueError(f'failed to read source_image {spec.source_image}')
    else:
        bg_b, bg_g, bg_r = (spec.background_rgb[2], spec.background_rgb[1], spec.background_rgb[0])
        src_bgr = np.full((spec.height, spec.width, 3), (bg_b, bg_g, bg_r), dtype=np.uint8)
    (k_env, resolved_traj), out_path = (safe_zoom_pan_trajectory(src_bgr.shape[1], src_bgr.shape[0], traj), Path(out_mp4))
    _ = (out_path.parent.mkdir(parents=True, exist_ok=True), (min_wcag := None), (suppressed_frames := 0))
    with Encoder(out_path, spec.width, spec.height, spec.fps) as enc:
        for i, pt in enumerate(resolved_traj):
            _ = ((t_s := (i / float(spec.fps))), (frame := safe_zoom_pan_frame(src_bgr, dx=pt['dx'], dy=pt['dy'], zoom=pt['z_requested'], theta_deg=pt['theta_deg'], out_size=(
              spec.width, spec.height), k_env=k_env)))
            assert isinstance(frame, np.ndarray)
            _ = ((in_suppressed := any((a <= t_s <= b for a, b in spec.suppress_during_ranges))), (active_cue := next((c for c in spec.cues if c.start_s <= t_s < c.end_s), None)))
            if active_cue is not None:
                if in_suppressed:
                    suppressed_frames += 1
                else:
                    frame, wcag = _overlay_frameless_subtitle(frame, active_cue.text, active_cue.emphasis_line, spec.emphasis_style)
                    min_wcag = wcag if min_wcag is None else min(min_wcag, wcag)
            enc.write(frame)
    return ((fallback_reason := ('playwright HTML bridge not enabled in offline CPU pass; rendered deterministically v' 'ia Pillow' if spec.renderer == 'playwright' else '')), {
      'out': str(out_path), 'sha256': sha256_file(out_path), 'renderer': 'pillow', 'renderer_requested': spec.renderer, 'renderer_used': 'pillow', 'renderer_fallback_reason':
      fallback_reason, 'frames': total_frames, 'fps': spec.fps, 'k_env': round(k_env, 6), 'min_subtitle_wcag': min_wcag, 'suppressed_frames': suppressed_frames})[-1]
def _motion_bridge_main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge motion-bridge', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), (sub := ap.add_subparsers(
      dest='cmd', required=True)), (p := sub.add_parser('render')), p.add_argument('spec', type=Path), p.add_argument('--out', type=Path, required=True), (a := ap.parse_args(argv)
      ))
    try:
        _ = ((spec := MotionSpec.model_validate_json(a.spec.read_bytes())), (r := render_motion_spec(spec, a.out)))
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
