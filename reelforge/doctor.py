'Find a broken install, missing tools, missing tokens and installed plugins.'
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import platform
import re
import sys
import urllib.error
from importlib import metadata

from reelforge import memory, net_guard, requirement

OPENCV, PACKAGES, EXTRAS = ({'opencv-python', 'opencv-python-headless', 'opencv-contrib-python', 'opencv-contrib-python-headless'}, ('numpy', 'cv2', 'PIL', 'pydantic', 'yaml'), {
  'render': 'playwright', 'manim': 'manim', 'diffusers': 'diffusers', 'ffmpeg': 'imageio_ffmpeg'})
def row(check: str, status: str, detail: str, fix: str='') -> dict:
    return {'check': check, 'status': status, 'detail': detail, 'fix': fix}
def installed() -> dict[str, str]:
    return {re.sub('[-_.]+', '-', name).lower(): d.version for d in metadata.distributions() if (name := d.metadata['Name'])}
def conflicts(have: dict[str, str]) -> list[dict]:
    pip, out = (f'"{sys.executable}" -m pip', [])
    return (out.append(row('package name', 'error', 'the unrelated third-party distribution "framecraft" ' + f"{have['framecraft']} is installed alongside reelforge",
      f'{pip} uninstall -y framecraft framecraft-studio && {pip} install {requirement()}')) if 'framecraft' in have else out.append(row('package name', 'ok',
      f"reelforge {have.get('reelforge', 'runs from a source folder')}")), out.append(row('opencv', 'error', f"{' and '.join(cv)} share the folder cv2 and break each other",
      f"{pip} uninstall -y {' '.join(cv)} && {pip}" + ' install --force-reinstall --no-deps opencv-python-headless')) if len(cv := sorted(OPENCV & have.keys())) > 1 else
      out.append(row('opencv', 'ok' if cv else 'error', cv[0] if cv else 'not installed', '' if cv else f'{pip} install opencv-python-headless')), out)[-1]
def dependencies() -> list[dict]:
    bad = []
    for name in PACKAGES:
        try:
            importlib.import_module(name)
        except Exception as e:
            bad.append(f'{name} ({type(e).__name__})')
    return [row('dependencies', 'error' if bad else 'ok', f"cannot import {', '.join(bad)}" if bad else 'all import',
      f'"{sys.executable}" -m pip install --force-reinstall {requirement()}' if bad else '')]
def media_tools() -> list[dict]:
    from reelforge.media import find_tool, run
    out = []
    if (path := find_tool('ffmpeg')):
        try:
            _ = ((encoders := run([path, '-hide_banner', '-encoders'], timeout=30).stdout.decode('utf-8', 'replace')), (good := ('libx264' in encoders)), out.append(row('ffmpeg',
              'ok' if good else 'error', 'found, with libx264' if good else 'found, but it was built without libx264', '' if good else f"pip install {requirement('ffmpeg')}")))
        except (OSError, RuntimeError) as e:
            out.append(row('ffmpeg', 'error', f'does not start: {type(e).__name__}', f"pip install {requirement('ffmpeg')}"))
    else:
        out.append(row('ffmpeg', 'error', 'not found', f"install FFmpeg, or pip install {requirement('ffmpeg')}"))
    return (out.append(row('ffprobe', 'ok', 'found') if find_tool('ffprobe') else row('ffprobe', 'info', 'not found; ffmpeg alone is used instead')), out)[-1]
def hardware_encoders() -> list[dict]:
    from reelforge import hardware
    if not (found := hardware.listed(1080, 1920)):
        return [row('hardware encoder', 'info', 'none in this FFmpeg for this system; libx264 is used')]
    out = []
    for name, codec in found.items():
        _ = ((bad := hardware.check(codec, 1080, 1920)), out.append(row(f'encoder {name}', 'info' if bad else 'ok', f'not usable here: {bad}' if bad else
          '12 test frames at 1080x1920 came back right; used by --draft and --encoder auto')))
    return out
def fonts() -> list[dict]:
    from reelforge.post.master_assembler import find_font
    try:
        find_font()
    except FileNotFoundError:
        return [row('font', 'warning', 'no CJK font. Latin text uses the font built into Pillow; Chinese, Japanese and Korea' 'n cards will fail',
          'install Noto Sans CJK, or set REELFORGE_FONT to a font file')]
    return [row('font', 'ok', 'CJK font found')]
def faces() -> list[dict]:
    from reelforge.clip.faces import detector_name
    if (label := detector_name()):
        return [row('face detector', 'ok', label)]
    return [row('face detector', 'info', 'no local face detector available; reframe follows motion instead, and covers --faces' ' does not work',
      f'"{sys.executable}" -m pip install "opencv-python-headless>=4.10,<6"')]
def extras() -> list[dict]:
    out = []
    for name, module in EXTRAS.items():
        _ = ((have := (importlib.util.find_spec(module) is not None)), out.append(row(f'extra {name}', 'ok' if have else 'info', 'installed' if have else 'not installed', '' if
          have else f'pip install {requirement(name)}')))
    return out
def voice() -> list[dict]:
    from reelforge.audio import voice_setup
    from reelforge.audio.asr import FasterWhisperAligner
    from reelforge.audio.tts import ExternalCLITTSProvider, KokoroSubprocessTTSProvider
    out = []
    for p, given, fix in ((ExternalCLITTSProvider(), 'command', 'set REELFORGE_TTS_COMMAND to a JSON list with {text} and {out_wav}'), (KokoroSubprocessTTSProvider(), 'python',
      'install kokoro in a Python environment of its own and set REELFORGE_KOKORO_PYTHON to' ' its python')):
        if not getattr(p, given):
            out.append(row(f'voice {p.name}', 'info', 'optional, skipped: not configured', fix))
            continue
        _ = ((bad := p.errors('af_heart' if p.name == 'kokoro' or any(('{voice}' in x for x in p.command)) else '')), out.append(row(f'voice {p.name}', 'warning' if bad else 'ok',
          '; '.join(bad) or 'configured; not started by this check', fix if bad else '')))
    return ((ready := voice_setup.installed()), out.append(row('voice breezyvoice', 'ok' if ready else 'info', 'installed; not started by this check' if ready else
      'optional, skipped: not installed', '' if ready else 'reelforge voice install')), (have := FasterWhisperAligner.installed()), out.append(row('voice faster-whisper', 'ok' if
      have else 'info', 'installed' if have else 'optional, skipped: caption times are estimated from the script', '' if have else
      f'"{sys.executable}" -m pip install faster-whisper')), out)[-1]
def chromium() -> list[dict]:
    fix = 'python -m playwright install chromium'
    if (path := os.environ.get('REELFORGE_CHROMIUM')):
        return ((good := os.path.isfile(path)), [row('chromium', 'ok' if good else 'error', 'REELFORGE_CHROMIUM is set' if good else
          'REELFORGE_CHROMIUM names a file that does not exist')])[-1]
    if importlib.util.find_spec('playwright') is None:
        return [row('chromium', 'info', 'needs the render extra; only the threejs engine uses it', f"pip install {requirement('render')}")]
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as p:
            good = os.path.isfile(p.chromium.executable_path)
    except Exception as e:
        return [row('chromium', 'warning', f'playwright does not start: {type(e).__name__}', fix)]
    return [row('chromium', 'ok' if good else 'info', 'installed' if good else 'not downloaded; only the threejs engine uses it', '' if good else fix)]
def comfyui(url: str | None) -> list[dict]:
    url = url or os.environ.get('REELFORGE_COMFY_URL') or os.environ.get('REELFORGE_COMFY_LOCAL_URL')
    if not url:
        return [row('comfyui', 'info', 'no address given; not checked')]
    try:
        with net_guard.safe_opener().open(url.rstrip('/') + '/system_stats', timeout=5) as r:
            return [row('comfyui', 'ok', f'answers with HTTP {r.status}')]
    except urllib.error.HTTPError as e:
        return [row('comfyui', 'ok' if e.code in (401, 403) else 'warning', f'answers with HTTP {e.code}')]
    except (OSError, ValueError):
        return [row('comfyui', 'warning', 'not reachable', 'start the server, or correct the address')]
def local_gpu_lock() -> list[dict]:
    _ = ((env := (os.environ.get('REELFORGE_DISABLE_LOCAL_GPU', '').strip().lower() in ('1', 'true', 'yes', 'on'))), (locked := env))
    try:
        from reelforge.backends.registry import local_gpu_disabled
        locked = local_gpu_disabled()
    except Exception:
        pass
    if locked:
        return [row('local gpu', 'ok', 'locked (REELFORGE_DISABLE_LOCAL_GPU / --no-local-gpu active; local_gpu backends skipped)')]
    return [row('local gpu', 'info', 'unlocked (set REELFORGE_DISABLE_LOCAL_GPU=1 or --no-local-gpu to isolate local GPU)')]
def keys() -> list[dict]:
    def state(names):
        return ', '.join(f"{e} {('set' if os.environ.get(e) else 'not set')}" for e in names)
    _ = ((llm := ('REELFORGE_LLM_BASE_URL', 'REELFORGE_LLM_MODEL', 'REELFORGE_LLM_API_KEY')), (good := all(os.environ.get(e) for e in llm[:2])), (out := [row('planner llm',
      'ok' if good else 'info', f'{state(llm)}. Only autopilot --topic uses it', '' if good else 'set the address of an OpenAI-compatible server, ending in /v1, and a model name')
      ]), [out.append(row(f'stock {name}', 'ok' if os.environ.get(env) else 'info', f'{state((env,))}. Only shots with stock_query use it')) for name, env in (('pexels',
      'PEXELS_API_KEY'), ('pixabay', 'PIXABAY_API_KEY'))], out.append(row('engine fal_video', 'ok' if os.environ.get('FAL_KEY') else 'info',
      f"{state(('FAL_KEY',))}. Optional; only shots with this engine use it, and only with --max-usd")), (sw_url := os.environ.get('REELFORGE_SWARMUI_URL', '').strip()), (
      sw_local := (bool(sw_url) and net_guard.is_local(sw_url))), (sw_locked := (sw_local and os.environ.get('REELFORGE_DISABLE_LOCAL_GPU', '').strip().lower() in ('1', 'true',
      'yes', 'on'))))
    if sw_locked:
        _ = ((sw_status := 'info'), (sw_detail := (f"{state(('REELFORGE_SWARMUI_URL', 'REELFORGE_SWARMUI_TOKEN'))}" +
          '. Optional; local address blocked while local GPU is locked')))
    elif sw_url and (sw_local or sw_url.startswith('https://')):
        _ = ((sw_status := 'ok'), (sw_detail := f"{state(('REELFORGE_SWARMUI_URL', 'REELFORGE_SWARMUI_TOKEN'))}. Optional; configured"))
    else:
        _ = ((sw_status := 'info'), (sw_detail := f"{state(('REELFORGE_SWARMUI_URL', 'REELFORGE_SWARMUI_TOKEN'))}. Optional; not configured"))
    return (out.append(row('engine swarmui', sw_status, sw_detail)), (hj_env := os.environ.get('REELFORGE_HTTP_JOB_API_KEY_ENV', 'REELFORGE_HTTP_JOB_API_KEY')), (
      hj_url := os.environ.get('REELFORGE_HTTP_JOB_SUBMIT_URL', '').strip()), out.append(row('engine http_job', 'ok' if hj_url.startswith('https://') else 'info',
      f"{state(('REELFORGE_HTTP_JOB_SUBMIT_URL', hj_env))}" + '. Optional; requires explicit --max-usd budget lock')), out)[-1]
def plugin_list() -> list[dict]:
    from reelforge.plugins import load
    return ((out := [row(f'plugin {p.name}', 'ok' if p.status == 'ok' else 'warning', f'{p.group} from {p.package}' + (f': {p.status}, {p.detail}' if p.detail else
      '; its licence claims count as unknown' if p.group == 'reelforge.sources' else ''), '' if p.status == 'ok' else 'uninstall or update that package') for p in load()]), out or
      [row('plugins', 'info', 'none installed')])[-1]
def tokens() -> list[dict]:
    from reelforge.publish.platforms import PLATFORMS
    out = []
    for name, cls in PLATFORMS.items():
        if not cls.env:
            out.append(row(f'publish {name}', 'info', 'package for upload by hand; no token'))
            continue
        names, ready = ([*cls.env, *getattr(cls, 'refresh_env', ())], not cls().missing_env())
        _ = ((state := ', '.join((f"{e} {('set' if os.environ.get(e) else 'not set')}" for e in names))), (state := (state if cls.in_all or ready else f'optional: {state}')),
          out.append(row(f'publish {name}', 'ok' if ready else 'info', f'{state}. Automatic token refresh: {cls.refresh}')))
    return out
def hardware_profile() -> list[dict]:
    from reelforge import profile
    return ((p := profile.detect(probe_services=False)), (gpu_name := ((p.get('gpu') or {}).get('name') or 'none')), [row('hardware profile', 'ok',
      f"tier={p['local_tier']} effective_local=" + f"{p['effective_local_tier']} ram_gib={p['ram_gib']} gpu={gpu_name}")])[-1]
def providers_check() -> list[dict]:
    from reelforge.providers import capabilities_summary
    s = capabilities_summary()
    if s['errors']:
        return [row('providers registry', 'error', '; '.join(s['errors']), 'fix providers.yaml (never store plaintext secrets; use api_key_env)')]
    _ = ((ready_known := s['ready_known_platforms']), (out := [row('cloud catalog', 'ok' if ready_known else 'info', f"{len(ready_known)}/{s['known_platform_count']}" +
      ' built-in cloud/web platforms have API keys set' + (f": {', '.join(ready_known[:8])}" if ready_known else ''))]))
    if not s['configured']:
        return (out.append(row('providers registry', 'info', 'optional, skipped: providers.yaml not present')), out)[-1]
    for p in s['providers']:
        _ = ((state := ('info' if p['blocked_by_local_gpu_lock'] or not p['enabled'] else 'ok')), (detail := (f"category={p['category']} host={p['host_class']} accel=" +
          f"{p['accelerator']} commercial={p['commercial_class']} key_set=" + f"{p['api_key_env_set']}")))
        if p['blocked_by_local_gpu_lock']:
            detail += ' (blocked by --no-local-gpu)'
        out.append(row(f"provider {p['id']}", state, detail))
    return out
def report(comfy_url: str | None=None) -> dict:
    rows = [row('python', 'ok' if sys.version_info >= (3, 11) else 'error', f'{platform.python_version()} on {platform.system()} {platform.machine()}'), row('memory', 'ok',
      f'profile {memory.describe()}'), *local_gpu_lock(), *conflicts(installed()), *dependencies()]
    for check, args in ((hardware_profile, ()), (media_tools, ()), (hardware_encoders, ()), (fonts, ()), (faces, ()), (extras, ()), (voice, ()), (chromium, ()), (comfyui, (
      comfy_url,)), (keys, ()), (providers_check, ()), (plugin_list, ()), (tokens, ())):
        try:
            rows += check(*args)
        except Exception as e:
            rows.append(row(check.__name__, 'error', f'could not run: {type(e).__name__}', 'fix the errors above first'))
    return {'ok': all(r['status'] != 'error' for r in rows), 'checks': rows}
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge doctor', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('--json',
      action='store_true'), ap.add_argument('--comfy-url', metavar='URL', help='also check whether this ComfyUI answers'), memory.add_option(ap), (a := ap.parse_args(argv)),
      memory.use(a.memory_profile), (r := report(a.comfy_url)))
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        _ = ([print(f"{x['status'].upper():<8}{x['check']:<28}{x['detail']}" + (f"\n{'':<36}fix: {x['fix']}" if x['fix'] else '')) for x in r['checks']], print('ready' if r['ok']
          else 'fix the lines marked ERROR first'))
    return 0 if r['ok'] else 1
if __name__ == '__main__':
    sys.exit(main())
