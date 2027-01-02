from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
import wave
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from reelforge import memory, processes, requirement

BT709, EXACT = ('setparams=color_primaries=bt709:color_trc=bt709', 'accurate_rnd+full_chroma_int')
class AudioDurationMismatchError(ValueError):
    pass
class EncodeError(RuntimeError):
    pass
DRAFT = 'reelforge draft, not for publishing'
class Codec(NamedTuple):
    name: str
    options: tuple[str, ...]
    device: tuple[str, ...] = ()
    upload: str = 'format=yuv420p'
def find_tool(name: str) -> str | None:
    path = os.environ.get(f'REELFORGE_{name.upper()}') or shutil.which(name)
    if not path and name == 'ffmpeg':
        try:
            import imageio_ffmpeg
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            return None
    return path
def tool(name: str) -> str:
    if (path := find_tool(name)):
        return path
    hint = f", or pip install {requirement('ffmpeg')}" if name == 'ffmpeg' else ''
    raise FileNotFoundError(f'{name} not found; install it or set REELFORGE_{name.upper()}{hint}')
def _seconds(name: str, default: float) -> float:
    try:
        x = float(os.environ.get(name) or default)
    except ValueError:
        x = 0
    if not 0 < x <= 7 * 86400:
        raise ValueError(f'{name} has to be a number of seconds above 0, at most a week')
    return x
def total_s() -> float:
    return _seconds('REELFORGE_TIMEOUT_S', 900)
def stall_s() -> float:
    return _seconds('REELFORGE_STALL_S', 120)
def _remove(path) -> None:
    for _ in range(50):
        with suppress(PermissionError):
            return Path(path).unlink(missing_ok=True)
        time.sleep(0.1)
def run(cmd: list[str], timeout: float | None=None, *, check: bool=True, out=None) -> subprocess.CompletedProcess:
    _ = ((seconds := (total_s() if timeout is None else timeout)), (p := subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)))
    try:
        said, log = p.communicate(timeout=seconds)
    except BaseException as e:
        kill_tree(p)
        with suppress(subprocess.TimeoutExpired):
            p.communicate(timeout=10)
        _ = _remove(out) if out else None
        if isinstance(e, subprocess.TimeoutExpired):
            raise RuntimeError(f'{Path(cmd[0]).name}: no result after {seconds:g} s') from e
        raise
    if check and p.returncode:
        raise RuntimeError(f'{Path(cmd[0]).name} failed: {_line(log)}')
    return subprocess.CompletedProcess(cmd, p.returncode, said, log)
def _line(log: bytes) -> str:
    return ' '.join(log.decode('utf-8', 'replace')[-600:].split())
def kill_tree(p: subprocess.Popen) -> None:
    children = []
    if p.poll() is None:
        with suppress(OSError, ValueError, subprocess.SubprocessError):
            children = processes.below(p.pid)
    with suppress(OSError):
        p.kill()
    for pid in children:
        with suppress(OSError):
            os.kill(pid, signal.SIGTERM if os.name == 'nt' else signal.SIGKILL)
class _Limit:
    def __init__(self, p: subprocess.Popen, total: float | None=None):
        self.hit: float | None = None
        self._p, self._over = (p, threading.Event())
        self._total, self._step = (self._from_now(total), self._from_now(None))
        threading.Thread(target=self._watch, daemon=True).start()
    @staticmethod
    def _from_now(seconds: float | None) -> tuple[float, float]:
        return (math.inf, 0) if seconds is None else (time.monotonic() + seconds, seconds)
    def _watch(self) -> None:
        while not self._over.wait(0.2):
            at, seconds = min(self._total, self._step)
            if time.monotonic() >= at:
                return (setattr(self, 'hit', seconds), kill_tree(self._p))[-1]
    @contextmanager
    def within(self, seconds: float):
        self._step = self._from_now(seconds)
        try:
            yield
        finally:
            self._step = self._from_now(None)
    def cause(self) -> subprocess.TimeoutExpired | None:
        return None if self.hit is None else subprocess.TimeoutExpired('ffmpeg', self.hit)
    def cancel(self) -> None:
        self._over.set()
def sha256_file(path) -> str:
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()
def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(f'{path.name}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        with open(tmp, 'w', encoding='utf-8', newline='\n') as f:
            _ = (f.write(text), f.flush(), os.fsync(f.fileno()))
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    if os.name != 'nt':
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        except OSError:
            pass
        finally:
            os.close(fd)
def atomic_write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1))
def read_image(path) -> np.ndarray:
    _ = ((data := np.fromfile(str(path), np.uint8)), (im := (cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None)))
    if im is None:
        raise ValueError(f'cannot decode image {path}')
    return im
def write_image(path, bgr: np.ndarray) -> None:
    ok, buf = cv2.imencode(Path(path).suffix, bgr)
    if not ok:
        raise ValueError(f'cannot encode image {path}')
    buf.tofile(str(path))
def is_media(path) -> bool:
    with open(path, 'rb') as f:
        b = f.read(12)
    return b[4:8] in (b'ftyp', b'moov', b'mdat', b'free', b'skip', b'wide') or b[:4] in (b'\x1aE\xdf\xa3', b'RIFF', b'RF64', b'fLaC', b'OggS') or b[:3] == b'ID3' or (b[:1] ==
      b'\xff' and b[1:2] >= b'\xe0')
@lru_cache(maxsize=256)
def _probe_cached(resolved: str, size: int, mtime_ns: int, ffprobe_path: str, timeout: float | None) -> tuple[tuple[str, object], ...]:
    if not ffprobe_path:
        d = _probe_with_ffmpeg(resolved, timeout)
    else:
        _ = ((out := run([ffprobe_path, '-v', 'error', '-count_frames', '-show_entries', 'stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_rea'
          'd_frames,channels,sample_rate', '-of', 'json', resolved], timeout).stdout), (streams := json.loads(out)['streams']), (v := next((s for s in streams if s['codec_type']
          == 'video'), None)))
        if not v:
            raise ValueError(f'no video stream in {resolved}')
        _ = ((a := next((s for s in streams if s['codec_type'] == 'audio'), None)), (d := {'width': v['width'], 'height': v['height'], 'fps': v['avg_frame_rate'], 'cfr': v[
          'avg_frame_rate'] == v['r_frame_rate'], 'frames': int(v['nb_read_frames']), 'channels': a['channels'] if a else 0, 'codec': v['codec_name'], 'pix_fmt': v.get('pix_fmt',
          ''), 'audio_codec': a['codec_name'] if a else '', 'sample_rate': int(a['sample_rate']) if a else 0}))
    return tuple(d.items())
_ORIG_RUN, _ORIG_FIND_TOOL = (run, find_tool)
def probe(video, timeout: float | None=None) -> dict:
    _ = ((ffprobe := find_tool('ffprobe')), (p := Path(video)))
    if run is _ORIG_RUN and find_tool is _ORIG_FIND_TOOL and p.is_file():
        return ((st := p.stat()), dict(_probe_cached(str(p.resolve()), st.st_size, st.st_mtime_ns, ffprobe or '', timeout)))[-1]
    if not ffprobe:
        return _probe_with_ffmpeg(video, timeout)
    _ = ((out := run([ffprobe, '-v', 'error', '-count_frames', '-show_entries', 'stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_rea'
      'd_frames,channels,sample_rate', '-of', 'json', str(video)], timeout).stdout), (streams := json.loads(out)['streams']), (v := next((s for s in streams if s['codec_type'] ==
      'video'), None)))
    if not v:
        raise ValueError(f'no video stream in {video}')
    return ((a := next((s for s in streams if s['codec_type'] == 'audio'), None)), {'width': v['width'], 'height': v['height'], 'fps': v['avg_frame_rate'], 'cfr': v[
      'avg_frame_rate'] == v['r_frame_rate'], 'frames': int(v['nb_read_frames']), 'channels': a['channels'] if a else 0, 'codec': v['codec_name'], 'pix_fmt': v.get('pix_fmt', ''),
      'audio_codec': a['codec_name'] if a else '', 'sample_rate': int(a['sample_rate']) if a else 0})[-1]
def _probe_with_ffmpeg(video, timeout: float | None) -> dict:
    _ = ((log := run([tool('ffmpeg'), '-hide_banner', '-nostdin', '-i', str(video), '-map', '0:v:0?', '-map', '0:a:0?', '-fps_mode:v', 'passthrough', '-f', 'null', '-'], timeout)
      .stderr.decode('utf-8', 'replace')), (head := log.split('Output #0')[0]))
    def stream(kind: str) -> list[str]:
        return ((m := re.search(f'^\\s*Stream #\\d+:\\d+.*?: {kind}: (.+)$', head, re.M)), [x.strip() for x in re.sub('\\([^()]*\\)|\\[[^\\[\\]]*\\]', '', m[1]).split(',')] if
          m else [])[-1]
    def rate(unit: str) -> str:
        return ((value := next((x.split()[0] for x in v if re.fullmatch(f'[\\d.]+k? {unit}', x)), '0')), (f := ({'23.98': Fraction(24000, 1001), '29.97': Fraction(30000, 1001),
          '59.94': Fraction(60000, 1001)}.get(value) or Fraction(value.removesuffix('k')) * (1000 if value.endswith('k') else 1))), f'{f.numerator}/{f.denominator}')[-1]
    v, a = (stream('Video'), stream('Audio'))
    _ = ((size := next((m for x in v if (m := re.match('(\\d+)x(\\d+)\\b', x))), None)), (count := re.findall('frame=\\s*(\\d+)', log)))
    if not v or not size or (not count):
        raise ValueError(f'no video stream in {video}')
    return ((layout := (a[2] if len(a) > 2 else '')), (channels := ({'mono': 1, 'stereo': 2, 'quad': 4}.get(layout) or (int(m[1]) if (m := re.match('(\\d+) channels', layout))
      else sum(map(int, re.findall('\\d+', layout)))))), {'width': int(size[1]), 'height': int(size[2]), 'fps': rate('fps'), 'cfr': rate('fps') == rate('tbr'), 'frames': int(
      count[-1]), 'channels': channels, 'codec': v[0].split()[0], 'pix_fmt': v[1], 'audio_codec': a[0].split()[0] if a else '', 'sample_rate': int(a[1].split()[0]) if a else 0})[-
      1]
def audio_seconds(path) -> float:
    p = Path(path)
    if run is _ORIG_RUN and p.suffix.lower() == '.wav' and p.is_file():
        try:
            with wave.open(str(p), 'rb') as w:
                rate = w.getframerate()
                if rate > 0:
                    return w.getnframes() / rate
        except (wave.Error, EOFError, OSError):
            pass
    return ((raw := run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', str(path), '-map', '0:a:0', '-ac', '1', '-ar', '8000', '-f', 's16le', '-']).stdout), len(raw)
      / 2 / 8000)[-1]
def missing_colors(video) -> dict[str, str]:
    _ = ((p := run([tool('ffmpeg'), '-hide_banner', '-nostdin', '-i', str(video)], 60, check=False)), (log := p.stderr.decode('utf-8', 'replace')), (m := re.search(
      '^\\s*Stream #\\d+:\\d+.*?: Video: .*?\\b(?:yuv|nv|p0)\\w+(?:\\(([^)]*)\\))?, (\\d+)x(\\d+)', log, re.M)))
    if not m or (max(int(m[2]), int(m[3])) < 1280 and min(int(m[2]), int(m[3])) < 720):
        return {}
    return ((named := next((x for x in (m[1] or '').split(', ') if '/' in x or x in ('bt709', 'bt470bg', 'smpte170m', 'smpte240m')), 'unknown')), (facts := (named.split('/') * 3)[
      :3]), {k: 'bt709' for k, x in zip(('colorspace', 'color_primaries', 'color_trc'), facts) if x == 'unknown'} if facts[0] == 'unknown' else {})[-1]
def lean() -> list[str]:
    return ['-threads', '2', '-rc-lookahead', '10'] if memory.low() else []
def software() -> Codec:
    return Codec('libx264', ('-crf', '16', '-preset', 'medium', *lean()))
def is_draft(video) -> bool:
    return ((p := run([tool('ffmpeg'), '-hide_banner', '-nostdin', '-i', str(video)], 60, check=False)), DRAFT.encode() in p.stderr)[-1]
def conform(source, out, width: int, height: int, fps: int, frames: int, in_s: float=0, hold: bool=True, *, keep_audio: bool=False) -> dict[str, str]:
    _ = ((assumed := missing_colors(source)), (src_info := probe(source)))
    num, den = map(int, src_info['fps'].split('/'))
    _ = ((change := (f'framerate=fps={fps}' if den and num / den < fps else f'fps={fps}')), (label := (f"setparams={':'.join((f'{k}={v}' for k, v in assumed.items()))}," if
      assumed else '')), (look := (f'{label}trim=start={in_s:.6f},setpts=PTS-STARTPTS,{change},' + f"{('tpad=stop=1:stop_mode=clone,' if hold else '')}scale={width}:" +
      f'{height}:force_original_aspect_ratio=increase:flags=lanczos+' + f'{EXACT},crop={width}:{height},setsar=1,format=yuv420p')), (has_audio := bool(keep_audio and src_info.get(
      'channels', 0) > 0)))
    if has_audio:
        _ = ((dur_s := (frames / fps)), (audio_args := ['-map', '0:a:0', '-af', f'atrim=start={in_s:.6f},asetpts=PTS-STARTPTS,apad,atrim=end={dur_s:.6f}', '-c:a', 'aac', '-b:a',
          '192k']))
    else:
        audio_args = ['-an']
    run([tool('ffmpeg'), '-v', 'error', '-y', '-nostdin', '-i', str(source), '-map', '0:v:0', '-vf', look, '-frames:v', str(frames), *audio_args, '-map_metadata', '-1', '-c:v',
      'libx264', '-crf', '12', '-preset', 'fast', *lean(), *(x for k, v in assumed.items() for x in (f'-{k}', v)), '-r', str(fps), str(out)], out=out)
    if (got := probe(out)['frames']) != frames:
        Path(out).unlink()
        raise ValueError(f'{Path(source).name} gives {got} frames at {fps} fps from {in_s:g}' + f' s on, the shot needs {frames}')
    return assumed
@lru_cache(maxsize=64)
def _times(video: str, size: int, changed: int) -> list[float] | None:
    if Path(video).suffix.lower() not in ('.mp4', '.mov', '.m4v', '.mkv'):
        return None
    _ = ((log := run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', video, '-map', '0:v:0', '-c', 'copy', '-copyinkf', '-copyts', '-f', 'framecrc', '-']).stdout.decode()), (
      base := re.search('^#tb 0: (\\d+)/(\\d+)', log, re.M)), (rows := [[x.strip() for x in r.split(',')] for r in log.splitlines() if not r.startswith('#')]))
    if not base or not re.search('^#codec_id 0: (h264|hevc|prores)$', log, re.M) or (not rows) or any(not re.fullmatch('-?\\d+', r[2]) for r in rows):
        return None
    pts, flags = ([int(r[2]) for r in rows], [int(r[6][2:], 16) if len(r) > 6 and r[6].startswith('F=') else 1 for r in rows])
    soonest = np.minimum.accumulate(pts[::-1])[::-1]
    if len(set(pts)) != len(pts) or not flags[0] & 1 or any((f & 1 and s < t for f, s, t in zip(flags, soonest, pts))):
        return None
    return [t * int(base[1]) / int(base[2]) for t in sorted((t for t, f in zip(pts, flags) if not f & 4))]
def _seek(video, start: int) -> list[str]:
    if not start or not Path(video).is_file():
        return []
    return ((s := os.stat(video)), (at := _times(str(video), s.st_size, s.st_mtime_ns)), [] if not at or start >= len(at) or (middle := ((at[start - 1] + at[start]) / 2)) <=
      0 else ['-seek_timestamp', '1', '-ss', f'{middle:.6f}'])[-1]
def decode(video, width: int, height: int, *, gray: bool=False, start: int=0, count: int | None=None, fit: str='stretch', timeout: float | None=None, every: int=1, cfr_fps: int |
  Fraction | None=None) -> Iterator[np.ndarray]:
    _ = ((step := stall_s()), (seek := ([] if cfr_fps is not None else _seek(video, start))))
    if seek:
        start = 0
    _ = ((vf := ([f'fps={cfr_fps}'] if cfr_fps is not None else [])), vf.append(f'trim=start_frame={start}' + (f':end_frame={start + count}' if count is not None else '')),
      vf.append(f'select=not(mod(n\\,{every}))') if every > 1 else None, vf.append(f'scale={width}:{height}:flags=area+{EXACT}' if fit == 'stretch' else f'scale={width}:{height}'
      + f':force_original_aspect_ratio=increase:flags=lanczos+{EXACT},crop=' + f'{width}:{height}'), (few := (['-threads', '2'] if memory.low() else [])), (fps_mode := ('cfr' if
      cfr_fps is not None else 'passthrough')), (p := subprocess.Popen([tool('ffmpeg'), '-v', 'error', '-nostdin', *few, *seek, '-i', str(video), '-map', '0:v:0', '-vf', ','.join(
      vf), '-fps_mode', fps_mode, '-f', 'rawvideo', '-pix_fmt', 'gray' if gray else 'bgr24', '-'], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)), (
      shape := ((height, width) if gray else (height, width, 3))), (size := int(np.prod(shape))))
    (done, limit), wait = ((False, _Limit(p, timeout)), total_s() if start else step)
    try:
        while True:
            with limit.within(wait):
                buf = p.stdout.read(size)
            wait = step
            if not buf:
                break
            if len(buf) != size and (not limit.hit):
                raise RuntimeError(f'truncated frame while decoding {video}')
            if len(buf) != size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(shape)
        done = True
    finally:
        _ = (p.stdout.close(), kill_tree(p) if not done else None)
        with limit.within(step):
            code = p.wait()
        limit.cancel()
    if code and limit.hit:
        raise RuntimeError(f'ffmpeg gave no more frames of {video} for {limit.hit:g} s') from limit.cause()
    if code:
        raise RuntimeError(f'ffmpeg could not decode {video} (exit {code})')
class Encoder:
    AUDIO_TOLERANCE_S = 0.1
    def __init__(self, out, width: int, height: int, fps: int | Fraction, *, images: bool=False, audio=None, frames: int | None=None, loop_audio: bool=False, codec: Codec |
      None=None, timeout: float | None=None):
        self.out, self._step, self._finish = (Path(out), stall_s(), total_s())
        if audio:
            if frames is None:
                raise ValueError('audio needs the number of frames')
            if not loop_audio and abs((sound := audio_seconds(audio)) - frames / fps) > self.AUDIO_TOLERANCE_S:
                raise AudioDurationMismatchError(f'the sound lasts {sound:.2f} s, the picture ' + f'{float(frames / fps):.2f}' +
                ' s; fix the length, or set audio_loop for background music')
        _ = ((src := (['-f', 'image2pipe', '-framerate', str(fps)] if images else ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{width}x{height}', '-framerate', str(fps)])), (
          codec := (codec or software())))
        cmd = [tool('ffmpeg'), '-v', 'error', '-y', *codec.device, *src, '-i', '-']
        if audio:
            cmd += [*(['-stream_loop', '-1'] if loop_audio else []), '-i', str(audio), '-map', '0:v:0', '-map', '1:a:0', '-af', 'apad', '-c:a', 'aac', '-b:a', '192k', '-t',
              f'{float(frames / fps):.6f}']
        cmd += ['-c:v', codec.name, *codec.options, '-vf', f'scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+{EXACT},{BT709},{codec.upload}', '-colorspace', 'bt709',
          '-color_primaries', 'bt709', '-color_trc', 'bt709', '-movflags', '+faststart', str(out)]
        _ = (setattr(self, '_log', open(self.out.with_name(self.out.name + '.log'), 'w+b')), setattr(self, '_p', subprocess.Popen(cmd, stdin=subprocess.PIPE,
          stdout=subprocess.DEVNULL, stderr=self._log)), setattr(self, '_limit', _Limit(self._p, timeout)))
    def write(self, data) -> None:
        try:
            if self._p.poll() is None:
                with self._limit.within(self._step):
                    self._p.stdin.write(data)
                return
        except OSError:
            pass
        code = self._p.wait()
        raise self._error(code)
    def _error(self, code: int) -> EncodeError:
        self._log.seek(0)
        said, late = (_line(self._log.read()), self._limit.hit and f'it did not go on for {self._limit.hit:g} s')
        return (
            (e := EncodeError("ffmpeg encode failed: " + f"{(f'{said} ({late})' if said and late else said or late or f'it ended early with code {code}')}")),
            setattr(e, "__cause__", None if said else self._limit.cause()),
            e,
        )[-1]
    def __enter__(self):
        return self
    def __exit__(self, exc, *_):
        _ = kill_tree(self._p) if exc else None
        with self._limit.within(self._finish):
            with suppress(OSError):
                self._p.stdin.close()
            code = self._p.wait()
        _ = (self._limit.cancel(), (err := self._error(code)), self._log.close(), _remove(self._log.name), _remove(self.out) if exc or code else None)
        if code and (not exc):
            raise err
def _linear(c) -> np.ndarray:
    return ((c := (np.asarray(c, np.float64) / 255)), np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4))[-1]
_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])
_TABLE = _linear(np.arange(256))[:, None] * _WEIGHTS
def luminance(rgb) -> np.ndarray:
    return ((rgb := np.asarray(rgb)), _TABLE[rgb[..., 0], 0] + _TABLE[rgb[..., 1], 1] + _TABLE[rgb[..., 2], 2] if rgb.dtype == np.uint8 else _linear(rgb) @ _WEIGHTS)[-1]
def contrast(l1, l2):
    return (np.maximum(l1, l2) + 0.05) / (np.minimum(l1, l2) + 0.05)
