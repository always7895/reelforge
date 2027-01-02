'A voice without any setting: BreezyVoice, on the processor, in a Python environment of its own.'
from __future__ import annotations

import argparse
import atexit
import base64
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import unicodedata
import urllib.request
import wave
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np
from pydantic import Field, model_validator

from reelforge import __version__, plugins
from reelforge.audio.asr import FasterWhisperAligner, ScriptTimingEstimator
from reelforge.audio.words import Word, speech_seconds, tokenize
from reelforge.backends._http_media import atomic_write_verified_media, post_media_json, validate_service_url
from reelforge.backends.base import SAFE_ID, BackendError, Quiet, SourceRef, Strict
from reelforge.backends.registry import model_license
from reelforge.backends.threejs_fx import HEX
from reelforge.media import AudioDurationMismatchError, atomic_write_json, run, sha256_file, sha256_json, tool
from reelforge.net_guard import safe_opener
from reelforge.post.master_assembler import Backing, preset
from reelforge.qa.audio_realism_gate import check_foley

RATE, FIELDS, RUNNER, BREEZY_RUNNER, DEFAULT_VOICE = (48000, re.compile('\\{(text|out_wav|voice|speed)\\}'), Path(__file__).with_name('kokoro_runner.py'), Path(__file__)
  .with_name('breezy_runner.py'), 'female_tw')
def setting(env: str, key: str) -> str | list[str] | None:
    if (value := os.environ.get(env)):
        return value
    from reelforge.publish.receipts import state_dir
    f = state_dir() / 'voice.json'
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text(encoding='utf-8')).get(key)
    except (ValueError, AttributeError) as e:
        raise BackendError('voice.json is not a JSON object') from e
class TTSProvider(ABC):
    name: str
    rights: dict[str, str] = {}
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        return []
    def key(self) -> object:
        return None
    @abstractmethod
    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        pass
    def speak(self, text: str, out, voice: str='', speed: float=1.0) -> Path:
        if (errors := self.errors(voice, speed)):
            raise BackendError(f"{self.name}: {'; '.join(errors)}")
        _ = ((out := Path(out).resolve()), out.parent.mkdir(parents=True, exist_ok=True), (raw := out.with_suffix('.raw.wav')), raw.unlink(missing_ok=True))
        try:
            made = self._make(text, raw, voice, speed) or raw
            if not made.is_file() or not made.stat().st_size:
                raise BackendError(f'{self.name}: ended without an error, but wrote no sound file')
            run([tool('ffmpeg'), '-v', 'error', '-y', '-nostdin', '-i', str(made), '-map', '0:a:0', '-ac', '1', '-ar', str(RATE), '-c:a', 'pcm_s16le', str(out)])
        finally:
            raw.unlink(missing_ok=True)
        return out
def _program(cmd: list[str], name: str, stdin: bytes | None=None, timeout: float=900) -> None:
    try:
        p = subprocess.run(cmd, input=stdin if stdin is not None else b'', capture_output=True, timeout=timeout)
    except (OSError, ValueError) as e:
        raise BackendError(f'{name}: cannot start the program: {type(e).__name__}') from e
    except subprocess.TimeoutExpired as e:
        raise BackendError(f'{name}: no result after {timeout:g} s') from e
    if p.returncode:
        raise BackendError(f"{name}: ended with code {p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[-400:]}")
class ExternalCLITTSProvider(TTSProvider):
    name = 'external'
    def __init__(self, command: list[str] | str | None=None):
        command = command if command is not None else setting('REELFORGE_TTS_COMMAND', 'tts_command')
        if isinstance(command, str):
            try:
                command = json.loads(command)
            except ValueError:
                command = [command]
        self.command = command if isinstance(command, list) and all(isinstance(x, str) for x in command) else []
    def key(self) -> object:
        return self.command
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        if not self.command:
            return ['no command: set REELFORGE_TTS_COMMAND to a JSON list such as ["my-tts", "--text={text}", "{out_wav}"]']
        _ = ((used := set(FIELDS.findall(' '.join(self.command[1:])))), (out := [f'the command has no {{{x}}}' for x in ('text', 'out_wav') if x not in used]), out.append(
          'the command needs a voice, and the segment names none') if 'voice' in used and (not voice) else None)
        out += [f'the segment sets {x}, and the command has no {{{x}}}' for x, given in (('voice', voice), ('speed', speed != 1)) if given and x not in used]
        program = shutil.which(self.command[0])
        if not program:
            out.append(f'program not found: {Path(self.command[0]).name}')
        else:
            _ = out.append('a .bat or .cmd file cannot take text safely; name the program it starts') if Path(program).suffix.lower() in ('.bat', '.cmd') else None
        return out
    def _make(self, text: str, out: Path, voice: str, speed: float) -> None:
        values = {'text': text, 'out_wav': str(out), 'voice': voice, 'speed': f'{speed:g}'}
        if text.startswith('-') and '{text}' in self.command:
            raise BackendError('external: the text starts with "-", which the program would take for an option; write "--text={text}" in the command')
        _ = ((args := [FIELDS.sub(lambda m: values[m[1]], x) for x in self.command[1:]]), _program([shutil.which(self.command[0]), *args], self.name))
class KokoroSubprocessTTSProvider(TTSProvider):
    name = 'kokoro'
    rights = {'license_id': 'Apache-2.0', 'license_url': 'https://huggingface.co/hexgrad/Kokoro-82M', 'commercial_use': 'allowed'}
    def __init__(self, python: str | None=None):
        self.python = python or setting('REELFORGE_KOKORO_PYTHON', 'kokoro_python')
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        out = []
        if not self.python:
            out.append('needs its own Python environment. Create one, run "pip install kokoro" in it, and set REELFORGE_KOKORO_PYTHON to its python program')
        else:
            _ = out.append('REELFORGE_KOKORO_PYTHON (or kokoro_python in voice.json) names a file that does not exist') if not Path(str(self.python)).is_file() else None
        return (out.append('needs a voice such as af_heart (English) or zf_xiaobei (Mandarin)') if not re.fullmatch('[a-z]{2}_[a-z0-9]+', voice) else None, out)[-1]
    def _make(self, text: str, out: Path, voice: str, speed: float) -> None:
        _program([str(self.python), '-I', str(RUNNER)], self.name, json.dumps({'text': text, 'voice': voice, 'speed': speed, 'out': str(out)}).encode())
class Engine:
    def __init__(self, cmd: list[str], name: str, *, env: dict[str, str] | None=None):
        self.name, self.log, self.lines = (name, tempfile.TemporaryFile(), queue.Queue())
        try:
            self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env)
        except OSError as e:
            self.log.close()
            raise BackendError(f'{name}: cannot start the program: {type(e).__name__}') from e
        threading.Thread(target=self._read, daemon=True).start()
    def _read(self) -> None:
        _ = ([self.lines.put(line) for line in self.process.stdout], self.lines.put(b''))
    def answer(self, timeout: float=900) -> dict:
        try:
            line = self.lines.get(timeout=timeout)
        except queue.Empty:
            self.close()
            raise BackendError(f'{self.name}: no result after {timeout:g} s') from None
        try:
            return json.loads(line)
        except ValueError:
            _ = ((code := self.close()), self.log.seek(0))
            raise BackendError(f'{self.name}: ended with code {code}: ' + f"{self.log.read().decode('utf-8', 'replace').strip()[-400:]}") from None
    def ask(self, job: dict) -> dict:
        try:
            _ = (self.process.stdin.write(json.dumps(job).encode() + b'\n'), self.process.stdin.flush())
        except OSError:
            pass
        r = self.answer()
        if 'error' in r:
            raise BackendError(f"{self.name}: {r['error']}")
        return r
    def close(self) -> int:
        try:
            self.process.stdin.close()
        except OSError:
            pass
        try:
            return self.process.wait(5)
        except subprocess.TimeoutExpired:
            return (self.process.kill(), self.process.wait())[-1]
_engine: Engine | None = None
_engine_lock = threading.RLock()
def close_engine() -> None:
    global _engine
    with _engine_lock:
        _ = _engine.close() if _engine else None
        _engine = None
atexit.register(close_engine)
class BreezyVoiceTTSProvider(TTSProvider):
    name = 'breezyvoice'
    rights = {'license_id': 'Apache-2.0', 'license_url': 'https://huggingface.co/gnehs/BreezyVoice-ONNX', 'commercial_use': 'allowed'}
    def key(self) -> object:
        from . import voice_setup
        return [voice_setup.version(), sha256_file(BREEZY_RUNNER), sha256_file(voice_setup.OWN_VOICE), DEFAULT_VOICE]
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        from . import voice_setup
        return ((out := ([] if voice_setup.installed() else ['the voice is not installed; run reelforge voice install'])), out + ([
          f"no voice {voice}; choose {' or '.join(voice_setup.VOICES)}"] if voice and voice not in voice_setup.VOICES else []))[-1]
    def _make(self, text: str, out: Path, voice: str, speed: float) -> None:
        global _engine
        from . import voice_setup
        if (other := foreign(text)):
            raise BackendError(f'{self.name}: speaks Mandarin and English, and the text has ' + f'{other!r}; use another provider for this language')
        with _engine_lock:
            if _engine is None or _engine.process.poll() is not None:
                from reelforge import memory
                child_env = {**os.environ, 'REELFORGE_MEMORY_PROFILE': 'low'} if memory.low() else None
                _engine = Engine([str(voice_setup.python()), '-I', str(BREEZY_RUNNER), str(voice_setup.root() / 'model')], self.name, env=child_env)
                _engine.answer()
            _engine.ask({'text': text, 'voice': voice or DEFAULT_VOICE, 'speed': speed, 'out': str(out)})
def foreign(text: str) -> str:
    return next((c for c in text if c.isalpha() and (not c.isascii()) and (not unicodedata.name(c, '').startswith(('CJK', 'FULLWIDTH LATIN')))), '')
class PrerecordedAudioProvider(TTSProvider):
    name = 'prerecorded'
    def __init__(self, source: SourceRef | str | Path):
        self.source = SourceRef.model_validate(source)
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        return self.source.errors()
    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path:
        return self.source.path
class SilentStubTTSProvider(TTSProvider):
    name = 'silent'
    rights = {'commercial_use': 'allowed'}
    def _make(self, text: str, out: Path, voice: str, speed: float) -> None:
        with wave.open(str(out), 'wb') as f:
            _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE), f.writeframes(bytes(2 * round(speech_seconds(text, speed) * RATE))))
PROVIDERS: dict[str, type[TTSProvider]] = {c.name: c for c in (ExternalCLITTSProvider, KokoroSubprocessTTSProvider, BreezyVoiceTTSProvider, SilentStubTTSProvider)}
REVISION = 'ad76c6f99b9fe151545c37305082aa8aa1e40dea'
SOURCE = f'https://huggingface.co/gnehs/BreezyVoice-ONNX/resolve/{REVISION}/'
FILES = {'text_encoder.onnx': (62117414, 'bd80ef2a03df578642652030218193eb77a5fc020675a29e25cb499cb85dab69'), 'llm_step.onnx': (147773898,
  'e961ff966e8c1e9ef59e283fac9ed0814d18cca99a475564e30a106d1e9e9fc7'), 'flow_encoder.onnx': (56417148, '3dfe7b51272e257a6c2bd88c9c6320f0163e8713197d9a636e10bbe7bc2acb53'),
  'flow_estimator.onnx': (165054327, 'b877b8e69376b6fc1b1522c839bb1482d184a14c0db54a586d6fdd7d6fa6bc4b'), 'hift.onnx': (81911717,
  '590b16b02c91ac4b1d598af136fb2c542ce313acbca2d2fb92524f118107ce42'), 'speech_embedding.f16': (8388608, '144a0e103f9bed3c516777bd9e440342b31f20e74c22a054a6cea4038e72a348'),
  'sos_task.f32': (8192, '22026cb2eea2c4ae1124f525f1155f297fdb5b077190b3c1cec408c232071780'), 'tokenizer/multilingual.tiktoken': (816730,
  'b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126'), 'voices/female_zh.json': (27628, '1b0b12ab0f12cb294dc9fae2506a5d8b10edd820aa08ce319f7592de36cf1045'),
  'voices/female_zh.feat.f16': (57280, '2e451225a82ea49eb909e1edd078c8db1d0dc1b8327c442ee7aee923ee7663cc'), 'voices/male_zh.json': (27768,
  'd5711e147b5a7b42818afb60cfdc25f0cbbfbb42c1512db9b62d99393fec90c3'), 'voices/male_zh.feat.f16': (63520, '404d644493fd5a19046b6c74568befb395bf7591191cd599c2dc51a44871d813')}
VOICES, OWN_VOICE, LICENCES, REQUIREMENTS = ({'female_tw': 'woman, Taiwan accent by measurement', 'female_zh': 'woman, accent below our limit', 'male_zh':
  'man, accent below our limit'}, Path(__file__).with_name('voices') / 'female_tw.npz', (('BreezyVoice by MediaTek Research, ONNX files by gnehs', 'Apache-2.0',
  'https://huggingface.co/gnehs/BreezyVoice-ONNX'), ('onnxruntime', 'MIT', 'https://pypi.org/project/onnxruntime'), ('numpy', 'BSD-3-Clause', 'https://pypi.org/project/numpy'), (
  'protobuf', 'BSD-3-Clause', 'https://pypi.org/project/protobuf'), ('flatbuffers', 'Apache-2.0', 'https://pypi.org/project/flatbuffers'), ('packaging',
  'Apache-2.0 or BSD-2-Clause', 'https://pypi.org/project/packaging')), Path(__file__).with_name('voice_requirements.txt'))
def root() -> Path:
    from reelforge.publish.receipts import state_dir
    return state_dir().resolve() / 'voice'
def python() -> Path:
    return root() / 'venv' / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
def version() -> str:
    return sha256_json({'files': FILES, 'packages': sha256_file(REQUIREMENTS)})
def installed() -> bool:
    try:
        return json.loads((root() / 'installed.json').read_text(encoding='utf-8'))['version'] == version() and python().is_file()
    except (OSError, ValueError, KeyError, TypeError):
        return False
def fetch(name: str) -> None:
    (size, digest), out = (FILES[name], root() / 'model' / name)
    if out.is_file() and out.stat().st_size == size and (sha256_file(out) == digest):
        return
    _ = (out.parent.mkdir(parents=True, exist_ok=True), (part := out.with_name(out.name + '.part')), (have := (part.stat().st_size if part.is_file() else 0)))
    have = 0 if have > size else have
    if have < size:
        headers = {'User-Agent': f'reelforge/{__version__}'} | ({'Range': f'bytes={have}-'} if have else {})
        try:
            with urllib.request.urlopen(urllib.request.Request(SOURCE + name, headers=headers), timeout=60) as r, open(part, 'ab' if r.status == 206 else 'wb') as f:
                while (block := r.read(1 << 20)):
                    f.write(block)
                    if f.tell() > size:
                        break
        except OSError as e:
            raise BackendError(f'{name}: the download broke off ({type(e).__name__}' + '); run reelforge voice install again to go on') from e
        if part.stat().st_size < size:
            raise BackendError(f'{name}: the download broke off; run reelforge voice install again to go on')
    if sha256_file(part) != digest:
        part.unlink()
        raise BackendError(f'{name}' + ': SHA-256 does not match the pinned one; the file was deleted and nothing was installed')
    part.replace(out)
def environment() -> None:
    def go(*cmd: str) -> None:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True)
        if p.returncode:
            raise BackendError('the Python environment of the voice was not made: ' + f"{(p.stderr or p.stdout).decode('utf-8', 'replace').strip()[-400:]}")
    _ = (go(sys.executable, '-m', 'venv', '--clear', str(root() / 'venv')) if not python().is_file() else None, go(str(python()), '-I', '-m', 'pip', 'install',
      '--disable-pip-version-check', '--require-hashes', '--only-binary', ':all:', '-r', str(REQUIREMENTS)))
def install() -> None:
    from . import tts
    _ = ((root() / 'installed.json').unlink(missing_ok=True), root().mkdir(parents=True, exist_ok=True), tts.close_engine(), environment())
    for i, name in enumerate(FILES, 1):
        _ = (print(f'{i}/{len(FILES)} {name}', file=sys.stderr, flush=True), fetch(name))
    atomic_write_json(root() / 'installed.json', {'version': version(), 'source': SOURCE, 'license_id': 'Apache-2.0'})
    try:
        tts.BreezyVoiceTTSProvider().speak('安裝完成。', root() / 'test.wav')
    except BaseException:
        (root() / 'installed.json').unlink(missing_ok=True)
        raise
    finally:
        (root() / 'test.wav').unlink(missing_ok=True)
def remove() -> None:
    from .tts import close_engine
    _ = (close_engine(), shutil.rmtree(root()) if root().exists() else None)
def plan() -> str:
    return ((rows := [f'  {what}: {licence}, {url}' for what, licence, url in LICENCES]), '\n'.join(['This downloads ' + f'{sum((s for s, _ in FILES.values())) / 1000000.0:.0f}' +
      ' MB from huggingface.co and about 50 MB of packages from pypi.org to ' + f'{root()}:', *rows]))[-1]
def main(argv=None) -> int:
    from . import tts
    _ = ((ap := argparse.ArgumentParser(prog='reelforge voice', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), (sub := ap.add_subparsers(dest='cmd',
      required=True)), sub.add_parser('install').add_argument('--yes', action='store_true', help='agree to the download without being asked'), sub.add_parser('list'),
      sub.add_parser('remove'), (p := sub.add_parser('say')), p.add_argument('text'), p.add_argument('--out', type=Path, required=True), p.add_argument('--voice', default='',
      choices=('', *VOICES)), p.add_argument('--speed', type=float, default=1.0), (a := ap.parse_args(argv)))
    try:
        if a.cmd == 'install':
            if installed():
                return (print('already installed'), 0)[-1]
            print(plan())
            if not a.yes and (not sys.stdin.isatty() or input('Download? [y/N] ').strip().lower() not in ('y', 'yes')):
                return (print('nothing was downloaded; agree with --yes', file=sys.stderr), 1)[-1]
            _ = (install(), print(f'installed; {tts.DEFAULT_VOICE} speaks whenever a brief names no voice'))
        elif a.cmd == 'remove':
            _ = (remove(), print('removed'))
        elif a.cmd == 'list':
            print(json.dumps({'installed': installed(), 'default': tts.DEFAULT_VOICE, 'voices': VOICES}, ensure_ascii=False, indent=1))
        else:
            if not 0.5 <= a.speed <= 2:
                raise ValueError('--speed lies between 0.5 and 2')
            print(tts.BreezyVoiceTTSProvider().speak(a.text, a.out, a.voice, a.speed).name)
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    finally:
        tts.close_engine()
    return 0
MAX_AUDIO_BYTES, _open = (128 * 1024 * 1024, safe_opener().open)
def _safe_url(base_url: str, path: str, *, allow_local_gpu: bool=False) -> str:
    url, _ = validate_service_url(base_url, path, label='audio service', allow_local_gpu=allow_local_gpu)
    return url
def _post_audio(url: str, payload: dict[str, Any], *, token_env: str='', timeout: float=120.0) -> bytes:
    return post_media_json(url, payload, label='audio service', accept='audio/wav, application/octet-stream', token_env=token_env, timeout=timeout, max_bytes=MAX_AUDIO_BYTES,
      opener=_open)
def _write_audio_receipt(name: str, rights: dict[str, str], raw: bytes, out: Path) -> dict[str, Any]:
    dest, _ = atomic_write_verified_media(raw, Path(out), label=name, max_bytes=MAX_AUDIO_BYTES, default_suffix='.wav')
    return {'provider': name, 'path': str(dest), 'sha256': sha256_file(dest), 'rights': dict(rights)}
class _HTTPTTSClient:
    name: str = ''
    env_url: str = ''
    env_key: str = ''
    endpoint_path: str = '/v1/tts'
    rights: dict[str, str] = {'commercial_use': 'unknown'}
    def __init__(self, base_url: str | None=None, *, allow_local_gpu: bool=False):
        _ = (setattr(self, 'base_url', (base_url or os.environ.get(self.env_url, '')).strip()), setattr(self, 'allow_local_gpu', bool(allow_local_gpu)))
    def _call_audio(self, payload: dict[str, Any], out: Path) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError(f'set {self.env_url} for {self.name}')
        return ((url := _safe_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)), _write_audio_receipt(self.name, self.rights, _post_audio(url, payload,
          token_env=self.env_key), out))[-1]
class KokoroFastAPIProvider(_HTTPTTSClient):
    name, env_url, env_key, endpoint_path = ('kokoro_fastapi', 'REELFORGE_KOKORO_API_URL', 'REELFORGE_KOKORO_API_KEY', '/v1/audio/speech')
    rights = {'commercial_use': 'unknown', 'caveat': 'check Kokoro model & voice pack licence'}
    def __init__(self, base_url: str | None=None, *, default_voice: str='af_heart', allow_local_gpu: bool=False):
        _ = (super().__init__(base_url, allow_local_gpu=allow_local_gpu), setattr(self, 'default_voice', default_voice))
    def speak(self, text: str, out: Path, voice: str='', speed: float=1.0) -> dict[str, Any]:
        return self._call_audio({'model': 'kokoro', 'input': text, 'voice': voice or self.default_voice, 'speed': float(speed), 'response_format': 'wav'}, out)
class ChatterboxTTSProvider(_HTTPTTSClient):
    name, env_url, env_key, endpoint_path = ('chatterbox', 'REELFORGE_CHATTERBOX_URL', 'REELFORGE_CHATTERBOX_KEY', '/v1/tts')
    rights = {'commercial_use': 'unknown', 'caveat': 'Chatterbox code is MIT; verify voice reference consent'}
    def speak(self, text: str, out: Path, voice: str='', speed: float=1.0, *, exaggeration: float=0.5, ref_audio: Path | None=None, consent_recorded: bool=False,
      voice_instruction: str='') -> dict[str, Any]:
        if ref_audio is not None and (not consent_recorded):
            raise BackendError('voice cloning requires explicit consent_recorded=True')
        payload = {'text': text, 'voice': voice, 'speed': float(speed), 'exaggeration': float(exaggeration)}
        if voice_instruction.strip():
            payload['voice_instruction'] = voice_instruction.strip()
        if ref_audio is not None:
            payload['ref_audio_b64'] = base64.b64encode(Path(ref_audio).read_bytes()).decode('ascii')
        return self._call_audio(payload, out)
class F5TTSProvider(_HTTPTTSClient):
    name, env_url, env_key, endpoint_path = ('f5_tts', 'REELFORGE_F5TTS_URL', 'REELFORGE_F5TTS_KEY', '/v1/synthesize')
    rights = {'commercial_use': 'forbidden', 'license_id': 'CC-BY-NC-4.0-weights', 'caveat': 'Default F5-TTS pretrained weights are CC BY-NC 4.0 (non-commercial) and require spea'
      'ker consent'}
    def speak(self, text: str, out: Path, *, ref_audio: Path, ref_text: str, consent_recorded: bool=False, speed: float=1.0) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError('set REELFORGE_F5TTS_URL for f5_tts')
        if not consent_recorded:
            raise BackendError('F5-TTS voice cloning requires explicit consent_recorded=True before sending reference audio')
        if not ref_text.strip():
            raise BackendError('F5-TTS requires ref_text matching ref_audio')
        return self._call_audio({'gen_text': text, 'ref_text': ref_text, 'ref_audio_b64': base64.b64encode(Path(ref_audio).read_bytes()).decode('ascii'), 'speed': float(speed)},
          out)
class _ClientBackedTTSAdapter(TTSProvider):
    client: _HTTPTTSClient
    def _url_errors(self) -> list[str]:
        if not self.client.base_url:
            return [f'set {self.client.env_url} for {self.client.name}']
        try:
            _safe_url(self.client.base_url, self.client.endpoint_path, allow_local_gpu=self.client.allow_local_gpu)
        except BackendError as e:
            return [str(e)]
        return []
class KokoroFastAPITTSAdapter(_ClientBackedTTSAdapter):
    name = KokoroFastAPIProvider.name
    rights = dict(KokoroFastAPIProvider.rights)
    def __init__(self, base_url: str | None=None, *, default_voice: str='af_heart', allow_local_gpu: bool=False):
        self.client = KokoroFastAPIProvider(base_url, default_voice=default_voice, allow_local_gpu=allow_local_gpu)
    def key(self) -> object:
        return {'base_url': self.client.base_url, 'default_voice': self.client.default_voice}
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        return self._url_errors()
    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        return (self.client.speak(text, out, voice=voice, speed=speed), out)[-1]
class ChatterboxTTSAdapter(_ClientBackedTTSAdapter):
    name = ChatterboxTTSProvider.name
    rights = dict(ChatterboxTTSProvider.rights)
    def __init__(self, base_url: str | None=None, *, exaggeration: float=0.5, ref_audio: Path | str | None=None, consent_recorded: bool=False, allow_local_gpu: bool=False):
        _ = (setattr(self, 'client', ChatterboxTTSProvider(base_url, allow_local_gpu=allow_local_gpu)), setattr(self, 'exaggeration', float(exaggeration)), setattr(self,
          'ref_audio', Path(ref_audio) if ref_audio is not None else None), setattr(self, 'consent_recorded', bool(consent_recorded)), setattr(self, '_active_instruction', ''))
    def key(self) -> object:
        return {'base_url': self.client.base_url, 'exaggeration': self.exaggeration, 'ref_audio': sha256_file(self.ref_audio) if self.ref_audio and self.ref_audio.is_file() else
          ''}
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        out = self._url_errors()
        if self.ref_audio is not None:
            _ = (out.append('voice cloning requires explicit consent_recorded=True') if not self.consent_recorded else None, out.append(f'missing ref_audio {self.ref_audio.name}')
              if not self.ref_audio.is_file() else None)
        return out
    def speak_instruct(self, text: str, out: Path, voice: str, speed: float, voice_instruction: str) -> Path:
        self._active_instruction = voice_instruction
        try:
            return self.speak(text, out, voice, speed)
        finally:
            self._active_instruction = ''
    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        return (self.client.speak(text, out, voice=voice, speed=speed, exaggeration=self.exaggeration, ref_audio=self.ref_audio, consent_recorded=self.consent_recorded,
          voice_instruction=self._active_instruction), out)[-1]
class F5TTSAdapter(_ClientBackedTTSAdapter):
    name = F5TTSProvider.name
    rights = dict(F5TTSProvider.rights)
    def __init__(self, base_url: str | None=None, *, ref_audio: Path | str | None=None, ref_text: str | None=None, consent_recorded: bool=False, allow_local_gpu: bool=False):
        _ = (setattr(self, 'client', F5TTSProvider(base_url, allow_local_gpu=allow_local_gpu)), (ref_env := os.environ.get('REELFORGE_F5TTS_REF_AUDIO', '').strip()), setattr(self,
          'ref_audio', Path(ref_audio) if ref_audio is not None else Path(ref_env) if ref_env else None), setattr(self, 'ref_text', (ref_text if ref_text is not None else
          os.environ.get('REELFORGE_F5TTS_REF_TEXT', '')).strip()), setattr(self, 'consent_recorded', bool(consent_recorded)))
    def key(self) -> object:
        return {'base_url': self.client.base_url, 'ref_audio': sha256_file(self.ref_audio) if self.ref_audio and self.ref_audio.is_file() else '', 'ref_text': self.ref_text}
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        _ = ((out := self._url_errors()), out.append('F5-TTS voice cloning requires explicit consent_recorded=True before sending referenc' 'e audio') if not
          self.consent_recorded else None)
        if self.ref_audio is None:
            out.append('F5-TTS requires ref_audio')
        else:
            _ = out.append(f'missing ref_audio {self.ref_audio.name}') if not self.ref_audio.is_file() else None
        return (out.append('F5-TTS requires ref_text matching ref_audio') if not self.ref_text else None, out)[-1]
    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        if self.ref_audio is None:
            raise BackendError('F5-TTS requires ref_audio')
        return (self.client.speak(text, out, ref_audio=self.ref_audio, ref_text=self.ref_text, consent_recorded=self.consent_recorded, speed=speed), out)[-1]
class _InstructTTSAdapter(TTSProvider):
    name: str = ''
    env_url: str = ''
    env_key: str = ''
    endpoint_path: str = '/v1/tts'
    display_name: str = ''
    clone_caveat: str = ''
    rights: dict[str, str] = {}
    def __init__(self, base_url: str | None=None, *, mode: Literal['voice_design', 'clone']='voice_design', voice_instruction:
      str='clear warm studio narrator, steady documentary pacing', ref_audio: Path | str | None=None, consent_recorded: bool=False, allow_local_gpu: bool=False):
        _ = (setattr(self, 'base_url', (base_url or os.environ.get(self.env_url, '')).strip()), setattr(self, 'mode', mode), setattr(self, 'voice_instruction',
          voice_instruction.strip()), setattr(self, 'ref_audio', Path(ref_audio) if ref_audio is not None else None), setattr(self, 'consent_recorded', bool(consent_recorded)),
          setattr(self, 'allow_local_gpu', bool(allow_local_gpu)), setattr(self, 'rights', dict(type(self).rights)))
        if self.mode == 'clone' and self.clone_caveat:
            self.rights['caveat'] = self.clone_caveat
        self._override_instruction = ''
    def key(self) -> object:
        return {'base_url': self.base_url, 'mode': self.mode, 'voice_instruction': self.voice_instruction, 'ref_audio': sha256_file(self.ref_audio) if self.ref_audio and
          self.ref_audio.is_file() else ''}
    def errors(self, voice: str='', speed: float=1.0) -> list[str]:
        _ = ((out := []), out.append(f"{self.display_name} invalid mode {self.mode!r}; choose 'voice_design' or 'clone'") if self.mode not in ('voice_design', 'clone') else None)
        if not self.base_url:
            out.append(f'set {self.env_url} for {self.name}')
        else:
            try:
                _safe_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)
            except BackendError as e:
                out.append(str(e))
        if self.mode == 'clone' or self.ref_audio is not None:
            _ = (out.append(f'{self.display_name} voice cloning / ref_audio requires explicit consent_recorded=True') if not self.consent_recorded else None, out.append(
              f"{self.display_name} mode='clone' requires an existing ref_audio file") if self.ref_audio is None or not self.ref_audio.is_file() else None)
        return out
    def speak_instruct(self, text: str, out: Path, voice: str, speed: float, voice_instruction: str) -> Path:
        self._override_instruction = voice_instruction.strip()
        try:
            return self.speak(text, out, voice, speed)
        finally:
            self._override_instruction = ''
    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        _ = ((url := _safe_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)), (payload := {'text': text, 'mode': self.mode, 'voice': voice,
          'voice_instruction': self._override_instruction or self.voice_instruction, 'speed': float(speed)}))
        if self.mode == 'clone' and self.ref_audio is not None:
            payload['ref_audio_b64'] = base64.b64encode(self.ref_audio.read_bytes()).decode('ascii')
        raw = _post_audio(url, payload, token_env=self.env_key)
        dest, _ = atomic_write_verified_media(raw, Path(out), label=self.name, max_bytes=MAX_AUDIO_BYTES, default_suffix='.wav')
        return dest
class Qwen3TTSAdapter(_InstructTTSAdapter):
    name, display_name = ('qwen3_tts', 'Qwen3-TTS')
    env_url, env_key, endpoint_path = ('REELFORGE_QWEN3_TTS_URL', 'REELFORGE_QWEN3_TTS_KEY', '/v1/qwen3_tts')
    clone_caveat = 'Qwen3-TTS Apache-2.0 clone; likeness_and_voice_consent_recorded'
    rights = {'commercial_use': model_license('qwen3_tts').commercial_use, 'license_id': model_license('qwen3_tts').license_id, 'caveat':
      'Qwen3-TTS Apache-2.0; voice_design is L1 commercial-safe, clone requires consent_rec' 'orded=True'}
class CosyVoice3TTSAdapter(_InstructTTSAdapter):
    name, display_name = ('cosyvoice3', 'CosyVoice-3')
    env_url, env_key, endpoint_path = ('REELFORGE_COSYVOICE3_URL', 'REELFORGE_COSYVOICE3_KEY', '/v1/cosyvoice3')
    clone_caveat = 'CosyVoice 3 Apache-2.0 zero-shot clone; likeness_and_voice_consent_recorded'
    rights = {'commercial_use': 'allowed', 'license_id': 'Apache-2.0', 'caveat': 'CosyVoice 3 Apache-2.0; voice_design is L1 commercial-safe, clone requires consent_recorded=True'}
class _HTTPFoleyAdapter:
    name: str = ''
    env_url: str = ''
    env_key: str = ''
    endpoint_path: str = '/v1/foley'
    default_negative: str = 'speech, music, clipping distortion'
    rights: dict[str, str] = {'commercial_use': 'unknown'}
    def __init__(self, base_url: str | None=None, *, allow_local_gpu: bool=False):
        _ = (setattr(self, 'base_url', (base_url or os.environ.get(self.env_url, '')).strip()), setattr(self, 'allow_local_gpu', bool(allow_local_gpu)))
    def synthesize_foley(self, video: Path, prompt: str, material: str, out: Path, *, negative_prompt: str | None=None, bgm_rms_dbfs: float | None=None) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError(f'set {self.env_url} for {self.name}')
        _ = ((url := _safe_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)), (raw := _post_audio(url, {'video_name': Path(video).name, 'video_sha256':
          sha256_file(video), 'prompt': prompt, 'negative_prompt': self.default_negative if negative_prompt is None else negative_prompt, 'material': material},
          token_env=self.env_key)))
        dest, _ = atomic_write_verified_media(raw, Path(out), label=self.name, max_bytes=MAX_AUDIO_BYTES, default_suffix='.wav')
        return ((realism := check_foley(material, stem=dest, source_name=prompt, bgm_rms_dbfs=bgm_rms_dbfs)), {'provider': self.name, 'path': str(dest), 'sha256': sha256_file(
          dest), 'rights': dict(self.rights), 'realism_gate': realism})[-1]
class MMAudioFoleyAdapter(_HTTPFoleyAdapter):
    name, env_url, env_key, endpoint_path = ('mmaudio', 'REELFORGE_MMAUDIO_URL', 'REELFORGE_MMAUDIO_KEY', '/v1/foley')
    default_negative = 'plastic wrapper, loud crunch, music, speech'
    rights = {'commercial_use': 'forbidden', 'license_id': 'CC-BY-NC-4.0-weights', 'caveat':
      'MMAudio code is MIT, but official pretrained weights are CC BY-NC 4.0 (non-commercial)'}
class TalkerT2AVAdapter(_HTTPFoleyAdapter):
    name, env_url, env_key, endpoint_path = ('talker_t2av', 'REELFORGE_TALKER_T2AV_URL', 'REELFORGE_TALKER_T2AV_KEY', '/v1/t2av/foley')
    rights = {'commercial_use': model_license('talker_t2av').commercial_use, 'license_id': model_license('talker_t2av').license_id, 'caveat':
      'Talker-T2AV Apache-2.0 commercial-safe video-aligned Foley/SFX'}
class HunyuanVideoFoleyAdapter(_HTTPFoleyAdapter):
    name, env_url, env_key, endpoint_path = ('hunyuan_foley', 'REELFORGE_HUNYUAN_FOLEY_URL', 'REELFORGE_HUNYUAN_FOLEY_KEY', '/v1/hunyuan/foley')
    rights = {'commercial_use': model_license('hunyuan_foley').commercial_use, 'license_id': model_license('hunyuan_foley').license_id, 'caveat': model_license('hunyuan_foley')
      .note}
PROVIDERS.update({KokoroFastAPITTSAdapter.name: KokoroFastAPITTSAdapter, ChatterboxTTSAdapter.name: ChatterboxTTSAdapter, F5TTSAdapter.name: F5TTSAdapter, Qwen3TTSAdapter.name:
  Qwen3TTSAdapter, CosyVoice3TTSAdapter.name: CosyVoice3TTSAdapter})
voice_setup = sys.modules[__name__]
class Segment(Quiet):
    id: str = Field(pattern=SAFE_ID)
    text: str = Field(pattern='\\S')
    shot_id: str | None = None
    start_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end_s: float | None = Field(default=None, allow_inf_nan=False)
    voice: str = Field(default='', pattern='^([^\\s-].*)?$')
    speed: float = Field(default=1.0, ge=0.5, le=2)
    provider: str = 'auto'
    audio_path: SourceRef | None = None
    second_line: str = ''
    speaker: str = ''
    pre_lap_s: float = Field(default=0.0, ge=0.0, le=0.5, allow_inf_nan=False)
    tail_over_s: float = Field(default=0.0, ge=0.0, le=0.5, allow_inf_nan=False)
    voice_instruction: str = ''
    NEW: ClassVar[frozenset[str]] = frozenset({'second_line', 'speaker', 'pre_lap_s', 'tail_over_s', 'voice_instruction'})
    @model_validator(mode='after')
    def _check(self):
        plugins.load()
        if self.provider not in (names := ('auto', 'prerecorded', *PROVIDERS)):
            raise ValueError(f"unknown voice provider {self.provider}; choose {', '.join(names)}")
        span = (self.start_s, self.end_s)
        if (self.shot_id is None) == (span == (None, None)) or (None in span and span != (None, None)):
            raise ValueError(f'segment {self.id} needs either shot_id, or start_s and end_s')
        if self.start_s is not None and self.end_s <= self.start_s:
            raise ValueError(f'segment {self.id} ends before it starts')
        if self.audio_path and (self.provider not in ('auto', 'prerecorded') or self.voice or self.speed != 1 or self.audio_path.in_s):
            raise ValueError(f'segment {self.id} has a recording, so provider, voice, speed and in_s do not apply')
        if self.provider == 'prerecorded' and (not self.audio_path):
            raise ValueError(f'segment {self.id} needs audio_path')
        for line in self.text.splitlines():
            _ = tokenize(line) if line.strip() else None
        return self
    @property
    def asset_id(self) -> str:
        return self.audio_path and self.audio_path.asset_id or f'voice-{self.id}'
class Ducking(Strict):
    bed_db: float = Field(default=-6, ge=-40, le=6)
    threshold_db: float = Field(default=-38, ge=-60, le=0)
    ratio: float = Field(default=4, ge=1, le=20)
    attack_ms: float = Field(default=20, ge=5, le=2000)
    release_ms: float = Field(default=350, ge=20, le=9000)
class Captions(Quiet):
    position: Literal['top', 'center', 'bottom'] = 'bottom'
    size: float = Field(default=0.06, ge=0.03, le=0.2)
    color: str = Field(default='#FFFFFF', pattern=HEX)
    highlight_color: str = Field(default='#FFC83D', pattern=HEX)
    backing: Backing = 'edge_band'
    word_motion: Literal['none', 'pop', 'spring_pop', 'pill_sweep'] = 'none'
    speaker_colors: dict[str, str] | None = None
    keywords: tuple[str, ...] = ()
    keyword_color: str | None = Field(default=None, pattern=HEX)
    max_words_per_cue: int | None = Field(default=None, ge=1, le=12)
    NEW: ClassVar[frozenset[str]] = frozenset({'word_motion', 'speaker_colors', 'keywords', 'keyword_color', 'max_words_per_cue'})
    _preset = model_validator(mode='before')(preset)
class Voiceover(Quiet):
    segments: tuple[Segment, ...] = Field(min_length=1)
    align: Literal['auto', 'faster_whisper', 'estimated'] = 'auto'
    asr_model: str = 'small'
    ducking: Ducking = Ducking()
    captions: Captions | None = Captions()
    @model_validator(mode='after')
    def _ids(self):
        ids = [s.id for s in self.segments]
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate segment id')
        return self
def provider(s: Segment) -> TTSProvider:
    if s.audio_path:
        return PrerecordedAudioProvider(s.audio_path)
    if s.provider != 'auto':
        return PROVIDERS[s.provider]()
    if (own := ExternalCLITTSProvider()).command:
        return own
    if (kokoro := KokoroSubprocessTTSProvider()).python:
        return kokoro
    if voice_setup.installed():
        return BreezyVoiceTTSProvider()
    raise BackendError('no voice: run reelforge voice install, give the segment an audio_path, or set REELFORGE_TTS_COMMAND or REELFORGE_KOKORO_PYTHON (see reelforge doctor)')
class PackedSegment(NamedTuple):
    audio_start_s: float
    audio_end_s: float
    card_end_s: float
def resolve_segment_voice(segment: Segment, characters: Mapping[str, Any] | Iterable[Any] | None=None) -> str:
    if segment.voice:
        return segment.voice
    if not segment.speaker or not characters:
        return ''
    if isinstance(characters, Mapping):
        return ((ch := characters.get(segment.speaker)), '' if ch is None else str((ch.get('voice', '') if isinstance(ch, Mapping) else getattr(ch, 'voice', '')) or ''))[-1]
    for ch in characters:
        cid = ch.get('id') if isinstance(ch, Mapping) else getattr(ch, 'id', None)
        if cid == segment.speaker:
            return str((ch.get('voice', '') if isinstance(ch, Mapping) else getattr(ch, 'voice', '')) or '')
    return ''
def pack_shot_segments(shot_segments: Sequence[Segment | str], wav_durations: Mapping[str, float] | Sequence[float], shot_start_s: float, shot_end_s: float, fps: int) -> list[
  PackedSegment]:
    if fps <= 0:
        raise ValueError('fps must be positive')
    if shot_end_s <= shot_start_s:
        raise ValueError('shot_end_s must be greater than shot_start_s')
    if not shot_segments:
        return []
    _ = ((ids := [s.id if hasattr(s, 'id') else str(s) for s in shot_segments]), (durs := ([float(wav_durations[sid]) for sid in ids] if isinstance(wav_durations, Mapping) else [
      float(d) for d in wav_durations])))
    if len(durs) != len(ids):
        raise ValueError('wav_durations length must match shot_segments')
    if any(d < 0 for d in durs):
        raise ValueError('wav_durations must be non-negative')
    _ = ((k := len(durs)), (shot_dur := float(shot_end_s - shot_start_s)), (gap := max(0.12, 2.0 / fps)), (needed := (sum(durs) + gap * (k - 1))))
    if needed > shot_dur + 0.05:
        overflow = needed - shot_dur
        raise AudioDurationMismatchError(f"shot segments ({', '.join(ids)}) last {needed:.2f} s in a " + f'{shot_dur:.2f} s shot (overflow {overflow:.2f}' +
          ' s); shorten the text, raise speed, or lengthen the shot')
    _ = ((packed := []), (cur := float(shot_start_s)), (frame_s := (1.0 / fps)))
    for i, dur in enumerate(durs):
        if cur >= float(shot_end_s) - 1e-06:
            overflow = max(needed - shot_dur, cur + dur - float(shot_end_s))
            raise AudioDurationMismatchError(f'shot segment {ids[i]} starts at {cur:.2f} s, at or past shot end ' + f'{shot_end_s:.2f} s (overflow {overflow:.2f}' +
              ' s); shorten preceding text, raise speed, or lengthen the shot')
        _ = ((audio_start := cur), (audio_end := min(float(shot_end_s), cur + dur)), (next_start := (cur + dur + gap)), (card_end := (float(shot_end_s) if i == k - 1 else min(
          float(shot_end_s), next_start - frame_s))), packed.append(PackedSegment(audio_start_s=audio_start, audio_end_s=audio_end, card_end_s=card_end)), (cur := next_start))
    return packed
def synthesize(s: Segment, folder: Path, *, voice: str | None=None) -> Path:
    eff_voice, (p, out, mark), instr = (s.voice if voice is None else voice, (provider(s), folder / f'{s.id}.wav', folder / f'{s.id}.json'), s.voice_instruction.strip())
    key_payload = {'provider': p.name, 'engine': p.key(), 'text': s.text, 'voice': eff_voice, 'speed': s.speed, 'source': sha256_file(s.audio_path.path) if s.audio_path else ''}
    if instr:
        key_payload['voice_instruction'] = instr
    _ = ((key := sha256_json(key_payload)), (old := (json.loads(mark.read_text(encoding='utf-8')) if mark.is_file() else {})))
    if not out.is_file() or old != {'key': key, 'wav': sha256_file(out)}:
        _ = (speak_instruct(s.text, out, eff_voice, s.speed, instr) if instr and callable(speak_instruct := getattr(p, 'speak_instruct', None)) else p.speak(s.text, out,
          eff_voice, s.speed), atomic_write_json(mark, {'key': key, 'wav': sha256_file(out)}))
    return out
class Timer:
    def __init__(self, vo: Voiceover):
        self.vo, self.asr = (vo, FasterWhisperAligner(vo.asr_model))
    def close(self) -> None:
        self.asr.close()
    def words(self, s: Segment, wav: Path) -> tuple[list[Word], str, str]:
        why = 'asked for'
        if s.provider == 'silent':
            why = 'silent placeholder'
        elif self.vo.align == 'faster_whisper' or (self.vo.align == 'auto' and self.asr.installed()):
            try:
                return (self.asr.words(s.text, wav, s.id), self.asr.timing_source, '')
            except Exception as e:
                if self.vo.align == 'faster_whisper':
                    raise e if isinstance(e, BackendError) else BackendError(f'faster-whisper: {type(e).__name__}: {e}') from e
                why = f'faster-whisper: {type(e).__name__}: {e}'[:300]
        elif self.vo.align == 'auto':
            why = 'faster-whisper is not installed'
        return ((estimate := ScriptTimingEstimator()), (estimate.words(s.text, wav, s.id), estimate.timing_source, why))[-1]
def track(clips: Iterable[tuple[float, Path]], seconds: float, out: Path) -> Path:
    mix = np.zeros(round(seconds * RATE), np.int32)
    for start, clip in clips:
        with wave.open(str(clip), 'rb') as f:
            x = np.frombuffer(f.readframes(f.getnframes()), '<i2')
        at = round(start * RATE)
        if at < 0:
            _ = ((x := x[-at:]), (at := 0))
        if at >= len(mix) or len(x) == 0:
            continue
        x = x[:len(mix) - at]
        mix[at:at + len(x)] += x
    with wave.open(str(out), 'wb') as f:
        _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(RATE), f.writeframes(np.clip(mix, -32768, 32767).astype('<i2').tobytes()))
    return out
