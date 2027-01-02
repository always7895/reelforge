from __future__ import annotations

import gc
import inspect
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar, Literal, TypeVar

import numpy as np
from pydantic import Field

from reelforge import __version__, memory
from reelforge.backends.base import SAFE_ID, Quiet
from reelforge.env import env_get
from reelforge.media import Codec, Encoder, atomic_write_json, decode, probe, run, sha256_file, sha256_json, software, tool
from reelforge.net_guard import is_local, safe_opener

SOFTWARE = 'libx264'
FRAMES, TOLERANCE, MAX_AGE_S = (12, 8, 7 * 86400)
TEST_S, GRACE_S = (20, 5)
BARS = np.array([(235, 235, 235), (16, 200, 200), (200, 200, 16), (16, 200, 16), (200, 16, 200), (16, 16, 200), (200, 16, 16), (16, 16, 16)], np.uint8)
def vaapi_device() -> str:
    return os.environ.get('REELFORGE_VAAPI_DEVICE') or '/dev/dri/renderD128'
def codecs(width: int, height: int) -> dict[str, Codec]:
    out = {'h264_nvenc': Codec('h264_nvenc', ('-preset', 'p5', '-rc', 'vbr', '-cq', '18', '-b:v', '0')), 'h264_qsv': Codec('h264_qsv', ('-preset', 'slow', '-global_quality', '18')
      , upload='format=nv12'), 'h264_amf': Codec('h264_amf', ('-quality', 'quality', '-rc', 'cqp', '-qp_i', '18', '-qp_p', '18'), upload='format=nv12')}
    out = {'h264_videotoolbox': Codec('h264_videotoolbox', ('-b:v', str(round(width * height * 6))))} if sys.platform == 'darwin' else out
    if sys.platform == 'linux':
        _ = ((device := ('-init_hw_device', f'vaapi=va:{vaapi_device()}', '-filter_hw_device', 'va')), out.__setitem__('h264_vaapi', Codec('h264_vaapi', ('-rc_mode', 'CQP', '-qp',
          '18'), device, 'format=nv12,hwupload')))
    return out
def listed(width: int, height: int) -> dict[str, Codec]:
    return ((have := run([tool('ffmpeg'), '-hide_banner', '-encoders'], timeout=30).stdout.decode('utf-8', 'replace')), {k: c for k, c in codecs(width, height).items() if
      re.search(f'\\b{k}\\b', have) and (k != 'h264_vaapi' or os.path.exists(vaapi_device()))})[-1]
def driver() -> str:
    if sys.platform == 'win32':
        import winreg
        found, root = (set(), 'SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}')
        for i in range(32):
            try:
                with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, f'{root}\\{i:04d}') as k:
                    found.add(f"{winreg.QueryValueEx(k, 'DriverDesc')[0]} {winreg.QueryValueEx(k, 'DriverVersion')[0]}")
            except OSError:
                continue
        return '; '.join(sorted(found))
    return ((nvidia := Path('/proc/driver/nvidia/version')), '; '.join([platform.platform(), *([nvidia.read_text(encoding='utf-8').splitlines()[0]] if nvidia.is_file() else []),
      vaapi_device()]))[-1]
def key(name: str, width: int, height: int) -> str:
    return ((ffmpeg := tool('ffmpeg')), (version := run([ffmpeg, '-version'], timeout=30).stdout.decode('utf-8', 'replace').splitlines()[0]), json.dumps([ffmpeg, version, name,
      width, height, driver()], ensure_ascii=False))[-1]
def _store() -> Path:
    from reelforge.publish.receipts import state_dir
    return state_dir() / 'hardware.json'
def _passed() -> dict[str, float]:
    try:
        return {k: float(t) for k, t in json.loads(_store().read_text(encoding='utf-8')).items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}
def _keep(rows: dict[str, float]) -> None:
    try:
        _ = (_store().parent.mkdir(parents=True, exist_ok=True), atomic_write_json(_store(), rows))
    except OSError:
        pass
def forget(name: str) -> None:
    _keep({k: t for k, t in _passed().items() if _encoder(k) not in (name, None)})
def _encoder(k: str) -> str | None:
    try:
        return json.loads(k)[2]
    except (ValueError, TypeError, LookupError):
        return None
def bars(i: int, width: int, height: int) -> np.ndarray:
    return np.broadcast_to(BARS[(np.arange(width) * len(BARS) // width + i) % len(BARS)], (height, width, 3))
def _why(e: Exception) -> str:
    return ' '.join(str(e).split())[-300:] or type(e).__name__
def test(codec: Codec, width: int, height: int) -> str:
    return ((said := []), (end := (time.monotonic() + TEST_S)), (t := threading.Thread(target=lambda: said.append(_test(codec, width, height, lambda: max(0.1, end -
      time.monotonic()))), name='encoder test', daemon=True)), t.start(), t.join(TEST_S + GRACE_S), said[0] if said else f'gave no result within {TEST_S} s')[-1]
def _test(codec: Codec, width: int, height: int, left: Callable[[], float]) -> str:
    try:
        with tempfile.TemporaryDirectory(prefix='reelforge-probe-', ignore_cleanup_errors=True) as d:
            film = Path(d) / 'bars.mp4'
            with Encoder(film, width, height, 24, codec=codec, timeout=left()) as enc:
                _ = [enc.write(bars(i, width, height).tobytes()) for i in range(FRAMES)]
            got = probe(film, left())
            if (got['width'], got['height'], got['frames'], got['codec'], got['pix_fmt']) != (width, height, FRAMES, 'h264', 'yuv420p'):
                return f"gives {got['frames']} frames of {got['width']}x{got['height']} " + f"{got['codec']} {got['pix_fmt']}"
            log = run([tool('ffmpeg'), '-hide_banner', '-nostdin', '-i', str(film)], timeout=left(), check=False)
            if not re.search(b'Video: h264.*?yuv420p\\(tv, bt709[,)]', log.stderr):
                return 'does not label the film as BT.709'
            return ((at := [(2 * b + 1) * width // (2 * len(BARS)) for b in range(len(BARS))]), (off := max((int(np.abs(np.median(f[height // 2 - 2:height // 2 + 2, [x + d for
              x in at for d in (-1, 0, 1)]].reshape(4, len(at), 3, 3), axis=(0, 2)) - bars(i, width, height)[0, at]).max()) for i, f in enumerate(decode(film, width, height,
              timeout=left()))))), f'changes colours by {off} of 255' if off > TOLERANCE else '')[-1]
    except Exception as e:
        return f'gave no result within {TEST_S} s' if isinstance(e.__cause__, subprocess.TimeoutExpired) else _why(e)
test.__test__ = False
def check(codec: Codec, width: int, height: int) -> str:
    try:
        k = key(codec.name, width, height)
    except Exception as e:
        return f'FFmpeg or the driver could not be identified: {_why(e)}'
    rows, now = (_passed(), time.time())
    if 0 <= now - rows.get(k, 0) < MAX_AGE_S:
        return ''
    return (_keep({**{x: t for x, t in rows.items() if 0 <= now - t < MAX_AGE_S}, k: now}) if not (bad := test(codec, width, height)) else None, bad)[-1]
def choose(encoder: str, width: int, height: int) -> tuple[Codec, str]:
    if encoder == SOFTWARE:
        return (software(), '')
    if encoder != 'auto':
        raise ValueError(f'unknown encoder {encoder}; choose {SOFTWARE} or auto')
    try:
        found = listed(width, height)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as e:
        return (software(), f'the encoders of this FFmpeg could not be listed: {_why(e)}')
    tried = []
    for name, codec in found.items():
        if not (bad := check(codec, width, height)):
            return (codec, '')
        tried.append(f'{name}: {bad}')
    return (software(), '; '.join(tried) or 'this FFmpeg has no hardware encoder that fits this system')
T, R, GB = (TypeVar('T'), TypeVar('R'), 1024 ** 3)
@lru_cache(maxsize=4)
def ffmpeg_version() -> str:
    try:
        return run([tool('ffmpeg'), '-version'], timeout=30).stdout.decode('utf-8', 'replace').splitlines()[0]
    except (OSError, RuntimeError, IndexError):
        return ''
def cache_digest(*, sources: Sequence[Path | str]=(), filters: Any=None, font: Path | str | None=None, lut: Path | str | None=None, extra: Any=None) -> str:
    return ((src_hashes := [sha256_file(p) if Path(p).is_file() else '' for p in dict.fromkeys((Path(s) for s in sources))]), (font_hash := (sha256_file(font) if font and Path(
      font).is_file() else '')), (lut_val := (sha256_file(lut) if isinstance(lut, Path) and lut.is_file() else sha256_file(lut) if isinstance(lut, str) and Path(lut).is_file()
      else str(lut or ''))), (payload := {'reelforge': __version__, 'ffmpeg': ffmpeg_version(), 'memory_low': memory.low(), 'sources': src_hashes, 'filters': filters,
      'font_sha256': font_hash, 'lut': lut_val, 'extra': extra}), sha256_json(payload))[-1]
def atomic_cache_write(dest: Path, producer: Callable[[Path], None]) -> Path:
    _ = ((dest := Path(dest)), dest.parent.mkdir(parents=True, exist_ok=True), (part := dest.with_name(f'{dest.stem}.{uuid.uuid4().hex[:8]}.part{dest.suffix}')))
    try:
        producer(part)
        if not part.is_file():
            raise RuntimeError(f'cache producer did not write {part.name}')
        return (os.replace(part, dest), dest)[-1]
    finally:
        part.unlink(missing_ok=True)
def parallel_preprocess(items: Iterable[T], fn: Callable[[T], R], *, max_workers: int=4) -> list[R]:
    seq = list(items)
    if not seq:
        return []
    workers = 1 if memory.low() else max(1, int(max_workers))
    if workers == 1 or len(seq) == 1:
        return [fn(x) for x in seq]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, seq))
def enforce_max_gb(root: Path, max_gb: float, *, apply: bool=True) -> list[Path]:
    if max_gb < 0:
        raise ValueError('max_gb cannot be negative')
    from reelforge import clean
    _ = ((items := clean.find(Path(root), categories=('cache',), days=0)), (limit_bytes := int(max_gb * GB)), (total := sum(x.size for x in items)))
    if total <= limit_bytes:
        return []
    _ = ((ordered := sorted(items, key=lambda x: x.path.stat().st_mtime)), (evicted := []))
    for item in ordered:
        if total <= limit_bytes:
            break
        _ = (item.path.unlink(missing_ok=True) if apply else None, evicted.append(item.path))
        total -= item.size
    return evicted
DEFAULT_COMFY_URL, _OPENER, _NO_WINDOW = ('http://127.0.0.1:8188', safe_opener(ignore_proxy=True), getattr(subprocess, 'CREATE_NO_WINDOW', 0))
def _auto_enabled() -> bool:
    return (env_get('AUTO_FREE_COMFY', '1') or '1').strip().lower() not in ('0', 'false', 'no', 'off')
def _local_gpu_locked() -> bool:
    from reelforge.backends.registry import local_gpu_disabled
    return local_gpu_disabled()
def _visible_gpu_id() -> str | None:
    raw = os.environ.get('CUDA_VISIBLE_DEVICES')
    if raw is None:
        return '0'
    return ((tokens := [t.strip() for t in raw.split(',') if t.strip()]), None if not tokens or tokens[0].lower() in ('-1', 'none', 'nodevfiles') else tokens[0])[-1]
def free_vram_mib(timeout_s: float=5.0) -> int | None:
    if _local_gpu_locked():
        return None
    gpu_id = _visible_gpu_id()
    if gpu_id is None:
        return None
    try:
        return ((r := subprocess.run(['nvidia-smi', '-i', gpu_id, '--query-gpu=memory.free', '--format=csv,noheader,nounits'], stdin=subprocess.DEVNULL, capture_output=True,
          text=True, check=True, timeout=timeout_s, creationflags=_NO_WINDOW)), int(r.stdout.strip().splitlines()[0].strip()))[-1]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
def comfy_queue_busy(url: str | None=None, *, timeout_s: float=3.0) -> bool | None:
    if _local_gpu_locked():
        return None
    target = (url or env_get('COMFY_LOCAL_URL') or DEFAULT_COMFY_URL).rstrip('/')
    if not is_local(target):
        return None
    try:
        with _OPENER.open(urllib.request.Request(target + '/queue'), timeout=timeout_s) as r:
            q = json.loads(r.read())
        return bool(q.get('queue_running') or q.get('queue_pending'))
    except (OSError, ValueError, KeyError, urllib.error.URLError):
        return None
def free_comfy_vram(url: str | None=None, *, force: bool=False, timeout_s: float=10.0) -> bool:
    if _local_gpu_locked():
        return False
    target = (url or env_get('COMFY_LOCAL_URL') or DEFAULT_COMFY_URL).rstrip('/')
    if not is_local(target):
        return False
    if not force:
        busy = comfy_queue_busy(target, timeout_s=min(3.0, timeout_s))
        if busy is None or busy:
            return False
    _ = ((payload := json.dumps({'unload_models': True, 'free_memory': True}).encode('utf-8')), (req := urllib.request.Request(target + '/free', data=payload, headers={
      'Content-Type': 'application/json'}, method='POST')))
    try:
        with _OPENER.open(req, timeout=timeout_s) as r:
            return r.status == 200
    except (OSError, urllib.error.URLError):
        return False
def release_local_gpu(comfy_url: str | None=None, *, min_free_mib: int=0, wait_s: float=30.0, force_comfy: bool=False) -> dict[str, Any]:
    if _local_gpu_locked():
        return {'comfy_freed': False, 'free_mib': None, 'ok': True}
    _ = ((before := (free_vram_mib() if min_free_mib > 0 else None)), (comfy_freed := (free_comfy_vram(comfy_url, force=force_comfy) if _auto_enabled() else False)), gc.collect(),
      (torch_mod := sys.modules.get('torch')), (cuda_mod := (getattr(torch_mod, 'cuda', None) if torch_mod is not None else None)))
    if cuda_mod is not None and getattr(cuda_mod, 'is_initialized', lambda: False)():
        try:
            cuda_mod.empty_cache()
        except Exception:
            pass
    if not comfy_freed and min_free_mib <= 0:
        return {'comfy_freed': False, 'free_mib': before, 'ok': True}
    free = free_vram_mib()
    if comfy_freed and free is not None:
        _ = ((base := (before if before is not None else free)), (settle_end := (time.monotonic() + min(3.0, max(0.3, wait_s)))), (prev := free), (stable := 0))
        while time.monotonic() < settle_end:
            if before is not None and free - base >= 512:
                break
            _ = (time.sleep(0.15), (cur := free_vram_mib()))
            if cur is None:
                break
            if cur - prev <= 64 and cur >= prev:
                stable += 1
                if stable >= 2:
                    free = cur
                    break
            else:
                stable = 0
            prev = free = cur
    if min_free_mib > 0 and free is not None and (free < min_free_mib):
        deadline = time.monotonic() + max(0.0, wait_s)
        while free is not None and free < min_free_mib and (time.monotonic() < deadline):
            _ = (time.sleep(0.5), (free := free_vram_mib()))
    return ((ok := (min_free_mib <= 0 or free is None or free >= min_free_mib)), {'comfy_freed': comfy_freed, 'free_mib': free, 'ok': ok})[-1]
GROUPS = ('reelforge.backends', 'reelforge.tts', 'reelforge.publishers', 'reelforge.sources', 'reelforge.exporters')
@dataclass(frozen=True)
class Plugin:
    group: str
    name: str
    package: str
    status: Literal['ok', 'conflict', 'error']
    detail: str = ''
_lock = threading.RLock()
_found: list[Plugin] | None = None
def load() -> list[Plugin]:
    global _found
    with _lock:
        if _found is None:
            _found = []
            for group in GROUPS:
                _found += _register(group)
        return _found
def _table(group: str) -> tuple[dict, set[str], type]:
    if group == 'reelforge.backends':
        from reelforge.backends.base import RenderBackend
        from reelforge.backends.registry import BACKENDS, SOURCE
        return (BACKENDS, {'auto', SOURCE}, RenderBackend)
    if group == 'reelforge.tts':
        from reelforge.audio.tts import PROVIDERS, TTSProvider
        return (PROVIDERS, {'auto', 'prerecorded'}, TTSProvider)
    if group == 'reelforge.sources':
        from reelforge.sources.base import SOURCES, MediaSource
        return (SOURCES, {'source', 'pexels', 'pixabay'}, MediaSource)
    if group == 'reelforge.exporters':
        from reelforge.export.base import Exporter
        from reelforge.export.bundle import EXPORTERS
        return (EXPORTERS, set(), Exporter)
    from reelforge.publish.base import SocialPublisher
    from reelforge.publish.platforms import PLATFORMS
    return (PLATFORMS, {'all'}, SocialPublisher)
def _register(group: str) -> list[Plugin]:
    points = sorted(metadata.entry_points(group=group), key=lambda e: (e.name, e.value))
    if not points:
        return []
    table, reserved, base = _table(group)
    taken, count, out = ({*table, *reserved}, Counter(e.name for e in points), [])
    for e in points:
        package = f'{e.dist.name} {e.dist.version}' if e.dist else 'unknown package'
        if e.name in taken:
            out.append(Plugin(group, e.name, package, 'conflict', 'the name belongs to ReelForge; the plugin is not used'))
        elif count[e.name] > 1:
            out.append(Plugin(group, e.name, package, 'conflict', 'several packages use this name; none of them is used'))
        else:
            try:
                _ = ((value := e.load()), (detail := _problem(e.name, value, group, base)))
            except (Exception, SystemExit) as x:
                detail = f'does not load: {type(x).__name__}'
            if not detail:
                table[e.name] = value
            out.append(Plugin(group, e.name, package, 'error' if detail else 'ok', detail))
    return out
def _problem(name: str, value, group: str, base: type) -> str:
    if not re.fullmatch(SAFE_ID, name):
        return 'the name may hold only letters, digits, - and _'
    cls = value
    if group == 'reelforge.backends':
        from reelforge.backends.registry import Backend
        if not isinstance(value, Backend):
            return 'is not a reelforge.backends.registry.Backend'
        cls = value.cls
    if not isinstance(cls, type) or not issubclass(cls, base):
        return f'has no {base.__name__} class'
    if inspect.isabstract(cls):
        return f"does not implement {', '.join(sorted(cls.__abstractmethods__))}"
    return '' if getattr(cls, 'name', None) == name else f"the class calls itself {getattr(cls, 'name', None)!r}"
ShotSize, CameraAngle, CameraTrajectory = (Literal['ECU', 'CU', 'MCU', 'MS', 'WS', 'EWS', 'macro', 'OTS', 'POV'], Literal['eye_level', 'low_angle', 'high_angle', 'dutch_tilt',
  'top_down'], Literal['static', 'dolly_in', 'dolly_out', 'truck_left', 'truck_right', 'orbit', 'crane_up', 'handheld', 'rack_focus', 'whip_pan'])
_SHOT_SIZE_PHRASES: dict[ShotSize, str] = {'ECU': 'extreme close-up', 'CU': 'close-up', 'MCU': 'medium close-up', 'MS': 'medium shot', 'WS': 'wide shot', 'EWS':
  'extreme wide shot', 'macro': 'macro detail shot', 'OTS': 'over-the-shoulder shot', 'POV': 'first-person POV shot'}
_ANGLE_PHRASES: dict[CameraAngle, str] = {'eye_level': 'eye-level angle', 'low_angle': 'low-angle upward view', 'high_angle': 'high-angle downward view', 'dutch_tilt':
  'dutch-tilt canted frame', 'top_down': 'top-down overhead view'}
_TRAJECTORY_PHRASES: dict[CameraTrajectory, str] = {'static': 'locked tripod frame', 'dolly_in': 'smooth slow dolly-in push', 'dolly_out': 'smooth slow dolly-out pull back',
  'truck_left': 'smooth lateral truck left', 'truck_right': 'smooth lateral truck right', 'orbit': 'slow orbital camera arc', 'crane_up': 'rising crane-up sweep', 'handheld':
  'organic handheld camera sway', 'rack_focus': 'shallow-depth rack-focus pull', 'whip_pan': 'kinetic whip-pan sweep'}
_KEN_BURNS_MOTION_MAP: dict[CameraTrajectory, str] = {'static': 'push_in', 'dolly_in': 'push_in', 'dolly_out': 'pull_out', 'truck_left': 'pan_lr', 'truck_right': 'pan_lr',
  'orbit': 'parallax_depth', 'crane_up': 'parallax_depth', 'handheld': 'push_in', 'rack_focus': 'push_in', 'whip_pan': 'pan_lr'}
_STORYBOARD_MOVE_MAP: dict[CameraTrajectory, str] = {'static': 'dolly_in', 'dolly_in': 'dolly_in', 'dolly_out': 'dolly_out', 'truck_left': 'pan_left', 'truck_right': 'pan_right',
  'orbit': 'pan_right', 'crane_up': 'crane', 'handheld': 'tilt_up', 'rack_focus': 'dolly_in', 'whip_pan': 'pan_right'}
class CameraGrammar(Quiet):
    shot_size: ShotSize = 'MS'
    angle: CameraAngle = 'eye_level'
    trajectory: CameraTrajectory = 'static'
    focal_mm: int = Field(default=35, ge=14, le=135)
    NEW: ClassVar[frozenset[str]] = frozenset({'shot_size', 'angle', 'trajectory', 'focal_mm'})
def compile_camera_prompt(spec: CameraGrammar) -> str:
    return ((size_txt := _SHOT_SIZE_PHRASES[spec.shot_size]), (angle_txt := _ANGLE_PHRASES[spec.angle]), (traj_txt := _TRAJECTORY_PHRASES[spec.trajectory]), (lens_txt := (
      f'{spec.focal_mm}mm wide-angle lens' if spec.focal_mm <= 24 else f'{spec.focal_mm}mm telephoto lens' if spec.focal_mm >= 85 else f'{spec.focal_mm}mm lens')),
      f'{size_txt}, {angle_txt}, {traj_txt}, {lens_txt}')[-1]
def camera_to_canvas2d(spec: CameraGrammar, params: dict[str, Any] | None=None) -> dict[str, Any]:
    _ = ((out := dict(params or {})), out.__setitem__('camera_spec', spec.model_dump(mode='json')), out.__setitem__('focal_mm', spec.focal_mm), (mode := out.get('mode',
      'flat_infographic')))
    if mode == 'ken_burns_25d' and 'motion' not in out:
        out['motion'] = _KEN_BURNS_MOTION_MAP[spec.trajectory]
    if mode == 'flat_infographic' and out.get('variant') == 'storyboard_animatic':
        out['camera_move'] = _STORYBOARD_MOVE_MAP[spec.trajectory]
    return out
def _focal_to_fov_deg(focal_mm: int, shot_size: ShotSize) -> float:
    base_fov = 2.0 * math.degrees(math.atan(24.0 / (2.0 * max(14, focal_mm))))
    if shot_size in ('ECU', 'macro'):
        base_fov *= 0.82
    elif shot_size in ('WS', 'EWS'):
        base_fov *= 1.15
    return round(max(10.0, min(95.0, base_fov)), 2)
def camera_to_threejs(spec: CameraGrammar, params: dict[str, Any] | None=None) -> dict[str, Any]:
    _ = ((out := dict(params or {})), (existing_cam := dict(out.get('camera') or {})), (angle_map := {'eye_level': (0.9, 0.0, 0.0), 'low_angle': (0.15, 10.0, 0.0), 'high_angle': (
      2.4, -12.0, 0.0), 'dutch_tilt': (0.9, 0.0, 12.0), 'top_down': (3.6, -25.0, 0.0)}))
    (height, tilt_deg, roll_deg), traj_map = (angle_map[spec.angle], {'static': (0.0, 12.0, 0.0, 0.0, 0.0), 'dolly_in': (8.0, 24.0, 0.28, 0.0, 0.0), 'dolly_out': (8.0, 24.0, -
      0.25, 0.0, 0.0), 'truck_left': (-42.0, 20.0, 0.05, 0.0, 0.0), 'truck_right': (42.0, 20.0, 0.05, 0.0, 0.0), 'orbit': (90.0, 40.0, 0.1, 0.0, 0.0), 'crane_up': (18.0, 24.0,
      0.15, 0.9, 0.0), 'handheld': (16.0, 18.0, 0.08, 0.0, 3.0), 'rack_focus': (10.0, 20.0, 0.18, 0.0, 0.0), 'whip_pan': (110.0, 60.0, 0.05, 0.0, 0.0)})
    orbit_deg, spin_deg, dolly, dh, dr = traj_map[spec.trajectory]
    return ((dolly := (min(0.45, dolly + 0.12) if spec.shot_size in ('ECU', 'macro') else max(-0.45, dolly - 0.08) if spec.shot_size in ('WS', 'EWS') else dolly)), (cam := {
      'orbit_deg': max(-360.0, min(360.0, orbit_deg)), 'spin_deg': max(-1080.0, min(1080.0, spin_deg)), 'dolly': round(max(-0.5, min(0.5, dolly)), 3), 'height': round(max(0.0,
      min(4.0, height + dh)), 3), 'fov_deg': _focal_to_fov_deg(spec.focal_mm, spec.shot_size), 'tilt_deg': round(max(-60.0, min(60.0, tilt_deg)), 2), 'roll_deg': round(max(-45.0,
      min(45.0, roll_deg + dr)), 2), **existing_cam}), out.__setitem__('camera', cam), out)[-1]
