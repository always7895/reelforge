'Hand a timeline over to an editing program: cuts, in points, separate sound tracks and an .srt file. One way, and not everything.'
from __future__ import annotations

import argparse
import importlib as _importlib
import json
import os
import re
import shutil
import sys
import wave
from abc import ABC, abstractmethod
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote
from xml.etree import ElementTree as ET

from pydantic import AfterValidator

from reelforge import plugins
from reelforge.audio.words import Words
from reelforge.backends.base import Strict
from reelforge.media import AudioDurationMismatchError, Encoder, atomic_write_json, atomic_write_text, audio_seconds, probe, run, tool
from reelforge.post.master_assembler import PRESETS, Timeline
from reelforge.post.subtitles import srt

UNSAFE = re.compile('[^\t\n\r -\ud7ff\ue000-�𐀀-\U0010ffff]')
Name = Annotated[str, AfterValidator(lambda s: UNSAFE.sub('', s))]
class Media(Strict):
    name: Name
    url: str
    frames: int
    width: int = 0
    height: int = 0
    channels: int = 0
class Shot(Strict):
    id: Name
    first: int
    frames: int
    trim: int
    media: Media
class Stem(Strict):
    role: Literal['voiceover', 'bed', 'foley']
    media: Media
class Edit(Strict):
    name: Name
    fps: int
    width: int
    height: int
    total_frames: int
    shots: tuple[Shot, ...]
    stems: tuple[Stem, ...] = ()
    subtitles: str = ''
class Exporter(ABC):
    name: str
    @abstractmethod
    def write(self, edit: Edit, folder: Path) -> str:
        pass
    def lost(self, edit: Edit) -> list[dict[str, str]]:
        return []
    def cropped(self, edit: Edit) -> list[str]:
        return [s.id for s in edit.shots if s.media.width * edit.height != s.media.height * edit.width]
def _range(first: int, frames: int, fps: int) -> dict:
    def at(value: int) -> dict:
        return {'OTIO_SCHEMA': 'RationalTime.1', 'rate': float(fps), 'value': float(value)}
    return {'OTIO_SCHEMA': 'TimeRange.1', 'start_time': at(first), 'duration': at(frames)}
def _item(schema: str, name: str, **fields) -> dict:
    return {'OTIO_SCHEMA': schema, 'metadata': {}, 'name': name, 'source_range': None, 'effects': [], 'markers': [], 'enabled': True, **fields}
def _clip(name: str, media: Media, first: int, frames: int, fps: int) -> dict:
    return _item('Clip.1', name, source_range=_range(first, frames, fps), media_reference={'OTIO_SCHEMA': 'ExternalReference.1', 'metadata': {}, 'name': media.name,
      'available_range': _range(0, media.frames, fps), 'available_image_bounds': None, 'target_url': media.url})
def timeline(edit: Edit) -> dict:
    tracks = [_item('Track.1', 'picture', kind='Video', children=[_clip(s.id, s.media, s.trim, s.frames, edit.fps) for s in edit.shots])]
    tracks += [_item('Track.1', s.role, kind='Audio', children=[_clip(s.role, s.media, 0, edit.total_frames, edit.fps)]) for s in edit.stems]
    return {'OTIO_SCHEMA': 'Timeline.1', 'metadata': {}, 'name': edit.name, 'global_start_time': None, 'tracks': _item('Stack.1', 'tracks', children=tracks)}
class OtioExporter(Exporter):
    name = 'otio'
    def write(self, edit: Edit, folder: Path) -> str:
        return (atomic_write_json(folder / (file := f'{edit.name}.otio'), timeline(edit)), file)[-1]
    def lost(self, edit: Edit) -> list[dict[str, str]]:
        return ((out := [{'feature': 'picture size', 'detail': f'create the sequence as {edit.width}x{edit.height}'}]), out + ([{'feature': 'fill and crop', 'detail':
          f"set these clips to fill the frame: {', '.join(bad)}"}] if (bad := self.cropped(edit)) else []))[-1]
ROLES, RATES = ({'voiceover': 'dialogue', 'bed': 'music', 'foley': 'effects'}, (24, 25, 30, 50, 60))
def document(edit: Edit) -> str:
    def time(frames: int) -> str:
        return ((t := Fraction(frames, edit.fps)), f'{t.numerator}/{t.denominator}s' if t.denominator > 1 else f'{t.numerator}s')[-1]
    def add(parent: ET.Element, tag: str, **fields) -> ET.Element:
        return ET.SubElement(parent, tag, {k: str(v) for k, v in fields.items()})
    _ = ((root := ET.Element('fcpxml', version='1.10')), (resources := add(root, 'resources')), (formats := {}), (assets := {}))
    def new() -> str:
        return f'r{len(formats) + len(assets) + 1}'
    def form(width: int, height: int) -> str:
        if (width, height) not in formats:
            formats[width, height] = add(resources, 'format', id=new(), frameDuration=time(1), width=width, height=height, colorSpace='1-1-1 (Rec. 709)').get('id')
        return formats[width, height]
    def asset(m: Media) -> str:
        if m.url not in assets:
            _ = ((kind := ({'hasVideo': 1, 'format': form(m.width, m.height), 'videoSources': 1} if m.width else {'hasAudio': 1, 'audioSources': 1, 'audioChannels': m.channels,
              'audioRate': 48000})), (a := add(resources, 'asset', id=new(), name=m.name, start='0s', duration=time(m.frames), **kind)), add(a, 'media-rep', kind='original-media',
              src=m.url), assets.__setitem__(m.url, a.get('id')))
        return assets[m.url]
    _ = ((film := form(edit.width, edit.height)), (event := add(add(root, 'library'), 'event', name='ReelForge')), (sequence := add(add(event, 'project', name=edit.name),
      'sequence', format=film, duration=time(edit.total_frames), tcStart='0s', tcFormat='NDF', audioLayout='stereo', audioRate='48k')), (spine := add(sequence, 'spine')))
    for i, s in enumerate(edit.shots):
        _ = ((clip := add(spine, 'asset-clip', ref=asset(s.media), name=s.id, offset=time(s.first), start=time(s.trim), duration=time(s.frames), format=form(s.media.width,
          s.media.height), tcFormat='NDF', srcEnable='video')), add(clip, 'adjust-conform', type='fill'), [add(clip, 'asset-clip', ref=asset(stem.media), name=stem.role, lane=-
          lane, offset=time(s.trim), start='0s', duration=time(edit.total_frames), srcEnable='audio', audioRole=ROLES[stem.role]) for lane, stem in enumerate(edit.stems if i ==
          0 else (), 1)])
    return (ET.indent(root), '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + f"{ET.tostring(root, encoding='unicode')}\n")[-1]
class FcpxmlExporter(Exporter):
    name = 'fcpxml'
    def write(self, edit: Edit, folder: Path) -> str:
        return (atomic_write_text(folder / (file := f'{edit.name}.fcpxml'), document(edit)), file)[-1]
    def lost(self, edit: Edit) -> list[dict[str, str]]:
        return [] if edit.fps in RATES else [{'feature': 'frame rate', 'detail': f"Final Cut Pro has no {edit.fps} fps; it takes {', '.join(map(str, RATES))}"}]
class OpencutExporter(Exporter):
    name = 'opencut'
    def write(self, edit: Edit, folder: Path) -> str:
        return ((fps := edit.fps), (tracks := [{'id': 'track_video_1', 'name': 'Video', 'type': 'video', 'elements': [{'id': f'el_{s.id}', 'type': 'video', 'name': s.id,
          'mediaSource': s.media.url, 'startTime': round(s.first / fps, 6), 'duration': round(s.frames / fps, 6), 'trimStart': round(s.trim / fps, 6)} for s in edit.shots]}]), (
          total_s := round(edit.total_frames / fps, 6)), [tracks.append({'id': f'audio_{st.role}', 'name': st.role, 'type': 'audio', 'elements': [{'id': f'el_{st.role}', 'type':
          'audio', 'name': st.role, 'mediaSource': st.media.url, 'startTime': 0.0, 'duration': total_s}]}) for st in edit.stems], tracks.append({'id': 'track_subtitles', 'name':
          'Subtitles', 'type': 'subtitles', 'source': edit.subtitles}) if edit.subtitles else None, (filename := f'{edit.name}.opencut.json'), atomic_write_json(folder / filename,
          {'schema': 'opencut.project.v1', 'generator': 'reelforge', 'name': edit.name, 'canvas': {'width': edit.width, 'height': edit.height, 'fps': fps}, 'duration': total_s,
          'tracks': tracks}), filename)[-1]
class RemotionExporter(Exporter):
    name = 'remotion'
    def write(self, edit: Edit, folder: Path) -> str:
        return ((filename := f'{edit.name}.remotion.json'), atomic_write_json(folder / filename, {'schema': 'reelforge.remotion.props.v1', 'compositionId': edit.name, 'width':
          edit.width, 'height': edit.height, 'fps': edit.fps, 'durationInFrames': edit.total_frames, 'sequences': [{'id': s.id, 'from': s.first, 'durationInFrames': s.frames,
          'src': s.media.url, 'startFrom': s.trim} for s in edit.shots], 'stems': {st.role: st.media.url for st in edit.stems}, 'subtitles': edit.subtitles or None}), filename)[-
          1]
def to_opencut(
    tl: Timeline, *, voice: Path | None = None, bed: Path | None = None, foley: Path | None = None, project_name: str = "ReelForge Export"
) -> tuple[dict[str, Any], list[str]]:
    _ = ((fps := tl.fps), (lost := []), lost.append('timeline.look (LUT and grain are not imported by OpenCut JSON; apply in NLE grade track)') if tl.look else None, (
      video_elements := []))
    for c in tl.cuts:
        _ = (lost.append(f'cut {c.id}: transition {c.transition.kind} ({c.transition.frames}f) exported as hard cut') if c.transition else None, lost.append(
          f'cut {c.id}: speed_ramp {c.speed_ramp.curve} exported at 1x speed') if getattr(c, 'speed_ramp', None) is not None else None, lost.append(
          f'cut {c.id}: foreground matte {c.matte.name} is flattened in OpenCut JSON') if c.matte is not None else None, video_elements.append({'id': f'el_{c.id}', 'type':
          'video', 'name': c.id, 'mediaSource': Path(c.source).as_posix(), 'startTime': round(c.first / fps, 6), 'duration': round((c.last - c.first + 1) / fps, 6), 'trimStart':
          round(c.trim / fps, 6), 'camera': c.camera}))
    _ = (lost.append(f'timeline.split_stream ({tl.split_stream.position}, ' + f'{tl.split_stream.ratio:.0%}) is not represented in OpenCut JSON') if getattr(tl, 'split_stream',
      None) is not None else None, lost.append('timeline.brand (watermark/end card) is not represented in OpenCut JSON') if getattr(tl, 'brand', None) is not None else None,
      lost.append(f'timeline.chapters ({len(tl.chapters)} markers) are not represented in OpenCut JSON') if getattr(tl, 'chapters', ()) else None, (text_elements := []))
    for i, card in enumerate(tl.cards, 1):
        _ = (lost.append(f'card_{i}: behind_subject matte compositing is flattened to top text track in OpenCut JSON') if card.layer == 'behind_subject' else None,
          text_elements.append({'id': f'card_{i}', 'type': 'text', 'content': card.text or '(karaoke_words)', 'startTime': round(card.first / fps, 6), 'duration': round((
          card.last - card.first + 1) / fps, 6), 'position': card.position, 'color': card.color, 'backing': card.backing, 'mode': card.mode}))
    _ = ((tracks := [{'id': 'track_video_1', 'name': 'Video', 'type': 'video', 'elements': video_elements}]), tracks.append({'id': 'track_text_1', 'name': 'Captions', 'type':
      'text', 'elements': text_elements}) if text_elements else None, (total_s := round(tl.total_frames / fps, 6)))
    for stem_id, stem_name, stem_path in (('audio_voice', 'Voice', voice), ('audio_bed', 'Music Bed', bed), ('audio_foley', 'Foley', foley)):
        if stem_path is not None:
            tracks.append({'id': stem_id, 'name': stem_name, 'type': 'audio', 'elements': [{'id': f'el_{stem_id}', 'type': 'audio', 'name': stem_name, 'mediaSource': Path(
              stem_path).as_posix(), 'startTime': 0.0, 'duration': total_s}]})
    return ((project := {'schema': 'opencut.project.v1', 'generator': 'reelforge', 'name': project_name, 'canvas': {'width': tl.width, 'height': tl.height, 'fps': fps},
      'duration': total_s, 'tracks': tracks}), (project, lost))[-1]
def to_remotion_props(tl: Timeline, *, voice: Path | None=None, bed: Path | None=None, foley: Path | None=None, composition_id: str='ReelForgeShort') -> tuple[dict[str, Any],
  list[str]]:
    _ = ((lost := []), (sequences := [{'id': c.id, 'from': c.first, 'durationInFrames': c.last - c.first + 1, 'src': Path(c.source).as_posix(), 'startFrom': c.trim, 'transition':
      c.transition.model_dump(mode='json') if c.transition else None, 'camera': c.camera} for c in tl.cuts]), (overlays := [{'from': card.first, 'durationInFrames': card.last -
      card.first + 1, 'text': card.text, 'position': card.position, 'size': card.size, 'color': card.color, 'backing': card.backing, 'wordMotion': card.word_motion, 'mode':
      card.mode, 'layer': card.layer} for card in tl.cards]), (props := {'schema': 'reelforge.remotion.props.v1', 'compositionId': composition_id, 'width': tl.width, 'height':
      tl.height, 'fps': tl.fps, 'durationInFrames': tl.total_frames, 'look': tl.look.model_dump(mode='json') if tl.look else None, 'sequences': sequences, 'overlays': overlays,
      'stems': {'voice': Path(voice).as_posix() if voice else None, 'bed': Path(bed).as_posix() if bed else None, 'foley': Path(foley).as_posix() if foley else None}}),
      lost.append('look.grain requires a Remotion noise overlay component to match FFmpeg film grain') if tl.look and tl.look.grain > 0 else None, lost.append(
      'look.lut is passed as metadata; apply LUT shader/filter in Remotion') if tl.look and tl.look.lut else None, lost.append(
      'cut transitions are exported as metadata and render as hard cuts in default ReelForgeShort') if any(c.transition for c in tl.cuts) else None, lost.append(
      'behind_subject matte sandwich compositing is flattened to top overlay in default Ree' 'lForgeShort') if any(card.layer == 'behind_subject' for card in tl.cards) else
      None, lost.append('karaoke word-level pop/highlight timings require separate words.json rendering in Remotion') if any(card.mode == 'karaoke' for card in tl.cards) else
      None, lost.append('cut speed_ramp time-warping is exported at 1x speed in default ReelForgeShort') if any(getattr(c, 'speed_ramp', None) is not None for c in tl.cuts) else
      None, lost.append('timeline.split_stream secondary video track is not composited in default ReelForgeShort') if getattr(tl, 'split_stream', None) is not None else None,
      lost.append('timeline.brand watermark/end card is not rendered in default ReelForgeShort') if getattr(tl, 'brand', None) is not None else None)
    return (lost.append(f'timeline.chapters ({len(tl.chapters)} markers) are not represented in Remotion inputProps') if getattr(tl, 'chapters', ()) else None, (props, lost))[-1]
def to_remotion_props_v2(*, width: int, height: int, fps: int, duration_frames: int, camera_keyframes: list[dict[str, float]], shot_recipes: list[dict[str, Any]] | None=None,
  spring_curves: dict[str, dict[str, Any]] | None=None, composition_id: str='ReelForgeShotcraft') -> dict[str, Any]:
    return {'schema': 'reelforge.remotion.props.v2', 'compositionId': composition_id, 'width': int(width), 'height': int(height), 'fps': int(fps), 'durationInFrames': int(
      duration_frames), 'cameraKeyframes': list(camera_keyframes), 'springCurves': dict(spring_curves or {}), 'shotRecipes': list(shot_recipes or [])}
def write_web_exports(tl: Timeline, out_dir: Path, *, voice: Path | None=None, bed: Path | None=None, foley: Path | None=None) -> dict[str, Any]:
    _ = ((out_dir := Path(out_dir)), out_dir.mkdir(parents=True, exist_ok=True))
    (oc, oc_lost), (rm, rm_lost) = (to_opencut(tl, voice=voice, bed=bed, foley=foley), to_remotion_props(tl, voice=voice, bed=bed, foley=foley))
    return (atomic_write_json(out_dir / 'opencut_project.json', oc), atomic_write_json(out_dir / 'remotion_props.json', rm), {'files': ['opencut_project.json',
      'remotion_props.json'], 'lost': {'opencut': oc_lost, 'remotion': rm_lost}})[-1]
EXPORTERS: dict[str, type[Exporter]] = {'otio': OtioExporter, 'fcpxml': FcpxmlExporter, 'opencut': OpencutExporter, 'remotion': RemotionExporter}
STEMS, REPORT, NOTE = (('voiceover', 'bed', 'foley'), 'export_report.json', 'A one-way hand-over of cuts, sound tracks and subtitles, not a lossless copy. The fi'
  'lm that ReelForge assembles looks different; see lost.')
def lost(tl: Timeline, stems: Sequence[Stem]) -> list[dict[str, str]]:
    out = []
    for c in tl.cards:
        where = f'frames {c.first} to {c.last}'
        if c.mode == 'karaoke':
            _ = ((look := {'backing': c.backing, 'word_motion': c.word_motion}), (style := next((name for name, p in PRESETS.items() if look.items() <= p.items()), c.backing)),
              out.append({'feature': f'captions {style}', 'detail': f'{where}' + ': word highlight, word motion, backing and measured contrast. The .srt has plain tex'
              't and times'}), out.append({'feature': 'second caption line', 'detail': f'{where}: {c.second_line}'}) if c.second_line else None)
        else:
            _ = (out.append({'feature': 'text card', 'detail': f'{where}: {c.text}'}), out.append({'feature': 'behind_subject matte compositing', 'detail':
              f'{where}: sandwich foreground alpha matte cannot be exported'}) if c.layer == 'behind_subject' else None)
    for c in tl.cuts:
        _ = (out.append({'feature': f'transition {kind}', 'detail': f'into {c.id}: exported as a hard cut'}) if (kind := (c.transition.kind if c.transition else c.enter if
          c.enter != 'cut' else '')) else None, out.append({'feature': f'speed_ramp {c.speed_ramp.curve}', 'detail': f'on {c.id}: analytical speed ramp exported at 1x speed'}) if
          getattr(c, 'speed_ramp', None) is not None else None, out.append({'feature': 'foreground matte', 'detail': f'on {c.id}: {c.matte.name} is not linked in NLE timeline'})
          if c.matte is not None else None)
    return (out.append({'feature': 'split_stream', 'detail': f'{tl.split_stream.position} ({tl.split_stream.ratio:.0%}) secondary stream is not exported'}) if getattr(tl,
      'split_stream', None) is not None else None, out.append({'feature': 'brand overlay', 'detail': 'watermark and end card are not exported'}) if getattr(tl, 'brand', None) is
      not None else None, out.append({'feature': 'chapters', 'detail': f'{len(tl.chapters)} chapter markers are not exported'}) if getattr(tl, 'chapters', ()) else None,
      out.append({'feature': 'colour table', 'detail': tl.look.lut.name if isinstance(tl.look.lut, Path) else tl.look.lut}) if tl.look and tl.look.lut else None, out.append({
      'feature': 'grain', 'detail': f'{tl.look.grain:g}'}) if tl.look and tl.look.grain else None, out.append({'feature': 'sound mix', 'detail':
      'ducking of the bed, limiter and loudness master. The tracks have the levels of their files'}) if stems else None, out)[-1]
def found(timeline: Path) -> dict:
    m, brief = (re.fullmatch('film_([AB])\\.timeline\\.json', timeline.name), timeline.with_name('brief.json'))
    if not m or not brief.is_file():
        return ((foley := timeline.with_name('foley.wav')), {'stems': {'foley': foley}} if foley.is_file() else {})[-1]
    from reelforge.pipeline.autopilot import Brief
    from reelforge.pipeline.timing import resolve_timing
    b, v = (Brief.model_validate_json(brief.read_bytes()), m[1])
    if b.audio:
        bed_path = b.audio.path
    elif getattr(b, 'music', None) is not None and timeline.with_name(f'bed_{v}.wav').is_file():
        bed_path = timeline.with_name(f'bed_{v}.wav')
    elif not timeline.with_name(f'score_{v}.wav').is_file() and timeline.with_name(f'bed_{v}.wav').is_file():
        bed_path = timeline.with_name(f'bed_{v}.wav')
    else:
        bed_path = timeline.with_name(f'score_{v}.wav')
    out = {'stems': {'bed': bed_path}, 'loop': bool(b.audio and b.audio_loop or getattr(b, 'music', None) is not None)}
    if resolve_timing(b, v)[v].voice:
        _ = (out['stems'].__setitem__('voiceover', timeline.with_name(f'voiceover_{v}.wav')), out.__setitem__('words', timeline.with_name(f'words_{v}.json')))
    for foley_name in (f'foley_{v}.wav', 'foley.wav'):
        foley = timeline.with_name(foley_name)
        if foley.is_file():
            out['stems']['foley'] = foley
            break
    return out
def _track(role: str, source: Path, seconds: float, loop: bool, folder: Path) -> tuple[Path, int]:
    if not source.is_file():
        raise FileNotFoundError(f'missing {role} {source.name}')
    if not loop and (got := audio_seconds(source)) > seconds + Encoder.AUDIO_TOLERANCE_S:
        raise AudioDurationMismatchError(f'{role} {source.name} lasts {got:.2f} s, the film {seconds:.2f} s; it would be cut off')
    folder.mkdir(exist_ok=True)
    out, part = (folder / f'{role}.wav', folder / f'{role}.part.wav')
    try:
        run([tool('ffmpeg'), '-v', 'error', '-y', '-nostdin', *(['-stream_loop', '-1'] if loop else []), '-i', str(source), '-map', '0:a:0', '-af',
          'aresample=48000,aformat=channel_layouts=mono|stereo,apad,atrim=end_sample=' + f'{round(seconds * 48000)}', '-c:a', 'pcm_s16le', '-map_metadata', '-1', str(part)])
        with wave.open(str(part), 'rb') as f:
            channels = f.getnchannels()
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return (out, channels)
def _collect(sources: list[Path], folder: Path) -> dict[Path, Path]:
    here, (out, taken) = (folder.resolve(), ({}, set()))
    for s in sorted(dict.fromkeys(sources), key=lambda s: s.resolve().parent != here):
        _ = ((name := next((n for n in (s.name, *(f'{s.stem}-{i}{s.suffix}' for i in range(2, 10 ** 6))) if n.casefold() not in taken))), taken.add(name.casefold()),
          out.__setitem__(s, folder / name))
        if s.resolve() != out[s].resolve():
            _ = (folder.mkdir(exist_ok=True), shutil.copyfile(s, out[s]))
    return out
def export(tl: Timeline, out, *, name: str='film', to: Sequence[str]=('otio', 'fcpxml'), stems: dict[str, Path] | None=None, words: Path | None=None, loop: bool | None=None,
  absolute: bool=False) -> dict:
    out, stems, loop = (Path(out), stems or {}, tl.audio_loop if loop is None else loop)
    if not isinstance(name, str) or not name.strip() or '/' in name or ('\\' in name) or ('..' in name) or ('\x00' in name) or (Path(name).name != name):
        raise ValueError(f'unsafe export name {name!r}: must be a plain filename without path separators')
    if (bad := [t for t in to if t not in EXPORTERS]):
        raise ValueError(f"unknown export format {', '.join(bad)}; choose {', '.join(EXPORTERS)}")
    if not to or set(stems) - set(STEMS):
        raise ValueError(f"give at least one format, and tracks named {', '.join(STEMS)}")
    if (errors := tl.source_errors()):
        raise ValueError('; '.join(errors))
    if tl.audio and (not stems):
        raise ValueError(f'the timeline has only {tl.audio.name}' + ', and an editing program needs separate tracks: name what you have with --voice, --bed and --foley')
    _ = ((words := (words or next((c.words for c in tl.cards if c.words), None))), (text := (srt(Words.model_validate_json(words.read_bytes())) if words else '')), out.mkdir(
      parents=True, exist_ok=True))
    def url(p: Path) -> str:
        return p.resolve().as_uri() if absolute else quote(p.relative_to(out).as_posix())
    _ = ((files := ({c.source: c.source for c in tl.cuts} if absolute else _collect([c.source for c in tl.cuts], out / 'media'))), (media := {s: Media(name=p.name, url=url(p), **{
      k: v for k, v in probe(p).items() if k in ('frames', 'width', 'height')}) for s, p in files.items()}), (shots := tuple(Shot(id=c.id, first=c.first, frames=c.frames,
      trim=c.trim, media=media[c.source]) for c in tl.cuts)), (tracks := []))
    for role in STEMS:
        if role in stems:
            p, channels = _track(role, stems[role], tl.total_frames / tl.fps, loop and role == 'bed', out / 'audio')
            tracks.append(Stem(role=role, media=Media(name=p.name, url=url(p), frames=tl.total_frames, channels=channels)))
    _ = (atomic_write_text(out / f'{name}.srt', text) if text else None, (edit := Edit(name=name, fps=tl.fps, width=tl.width, height=tl.height, total_frames=tl.total_frames,
      shots=shots, stems=tuple(tracks), subtitles=f'{name}.srt' if text else '')))
    gone, made = ([{'formats': 'all', **x} for x in lost(tl, tracks)], {})
    for t in to:
        _ = ((exporter := EXPORTERS[t]()), made.__setitem__(t, exporter.write(edit, out)))
        if not (p := (out / made[t]).resolve()).exists() or not p.is_relative_to(out.resolve()):
            raise RuntimeError(f'the exporter {t} did not write into the folder')
        gone += [{'formats': t, **x} for x in exporter.lost(edit)]
    return ((r := {'name': name, 'files': made, 'paths': 'absolute' if absolute else 'relative', 'fps': tl.fps, 'frames': tl.total_frames, 'cuts': [{'id': s.id, 'film': [s.first,
      s.first + s.frames - 1], 'source': [s.trim, s.trim + s.frames - 1], 'media': s.media.name} for s in shots], 'tracks': {s.role: f'audio/{s.media.name}' for s in tracks},
      'subtitles': edit.subtitles, 'lost': gone, 'lossless': False, 'note': NOTE, 'opened_in': {'Premiere Pro': 'not recorded', 'DaVinci Resolve': 'not recorded', 'Final Cut Pro':
      'not recorded'}}), atomic_write_json(out / REPORT, r), r)[-1]
def main(argv=None) -> int:
    _ = (plugins.load(), (ap := argparse.ArgumentParser(prog='reelforge export', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument(
      'timeline', type=Path), ap.add_argument('--out', type=Path, required=True, help='folder for the exports, their media and export_report.json'), ap.add_argument('--to',
      default='otio,fcpxml', help=f"comma list of {', '.join(EXPORTERS)}"), ap.add_argument('--voice', type=Path, help='narration track'), ap.add_argument('--bed', type=Path,
      help='music track; repeated when the timeline has audio_loop'), ap.add_argument('--foley', type=Path, help='track of sound effects'), ap.add_argument('--words', type=Path,
      help='words.json for the .srt; default: the one of the captions in the timeline'), ap.add_argument('--absolute-paths', action='store_true',
      help='copy no clip and write full paths of this computer, user name included'), (a := ap.parse_args(argv)))
    try:
        _ = ((auto := found(a.timeline)), auto.__setitem__('stems', auto.get('stems', {}) | {k: p for k, p in zip(STEMS, (a.voice, a.bed, a.foley)) if p}), auto.pop('loop', None)
          if a.bed else None)
        if a.words:
            auto['words'] = a.words
        r = export(Timeline.model_validate_json(a.timeline.read_bytes()), a.out, name=re.sub('(\\.timeline)?\\.json$', '', a.timeline.name), absolute=a.absolute_paths, to=list(
          dict.fromkeys(x.strip() for x in a.to.split(',') if x.strip())), **auto)
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
