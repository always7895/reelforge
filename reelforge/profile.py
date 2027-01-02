'Orthogonal cross-hardware and cloud-lane detector (`reelforge init`).'
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from reelforge import memory, vram
from reelforge.backends.registry import local_gpu_disabled
from reelforge.media import atomic_write_json
from reelforge.net_guard import is_local, safe_opener
from reelforge.publish.receipts import state_dir

HIGH_VRAM_MIB, MID_VRAM_MIB, _OPENER, _NO_WINDOW = (22000, 7500, safe_opener(ignore_proxy=True), getattr(subprocess, 'CREATE_NO_WINDOW', 0))
def _probe_nvidia() -> tuple[str, int, int] | None:
    gpu_id = vram._visible_gpu_id()
    if gpu_id is None:
        return None
    try:
        return ((r := subprocess.run(['nvidia-smi', '-i', gpu_id, '--query-gpu=name,memory.total,memory.free', '--format=csv,noheader,nounits'], stdin=subprocess.DEVNULL,
          capture_output=True, text=True, check=True, timeout=3.0, creationflags=_NO_WINDOW)), (parts := [p.strip() for p in r.stdout.strip().splitlines()[0].split(',')]), (parts[
          0], int(parts[1]), int(parts[2])))[-1]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
def _probe_linux_drm() -> int | None:
    if sys.platform != 'linux':
        return None
    best = 0
    for card in sorted(Path('/sys/class/drm').glob('card*/device/mem_info_vram_total')):
        try:
            best = max(best, int(card.read_text(encoding='utf-8').strip()) // (1024 * 1024))
        except (OSError, ValueError):
            continue
    return best or None
def _probe_comfy_local(url: str) -> dict[str, Any]:
    if not is_local(url):
        return {'online': False, 'vram_total_mib': None}
    try:
        with _OPENER.open(urllib.request.Request(url.rstrip('/') + '/system_stats'), timeout=0.5) as r:
            d = json.loads(r.read())
        return ((devs := (d.get('devices') or [])), (vram_tot := max((int(x.get('vram_total', 0)) // (1024 * 1024) for x in devs if isinstance(x, dict)), default=0)), {'online':
          True, 'vram_total_mib': vram_tot or None})[-1]
    except (OSError, ValueError, urllib.error.URLError):
        return {'online': False, 'vram_total_mib': None}
def detect(*, probe_services: bool=True) -> dict[str, Any]:
    _ = ((locked := local_gpu_disabled()), (ram_gib := round(memory.usable() / 1024 ** 3, 1)))
    (gpu_name, total_mib, free_mib), comfy_info, unified = (('', None, None), {'online': False, 'vram_total_mib': None}, sys.platform == 'darwin' and platform.machine().lower() in
      ('arm64', 'aarch64'))
    if not locked:
        if (nv := _probe_nvidia()):
            gpu_name, total_mib, free_mib = nv
        elif (drm_mib := _probe_linux_drm()):
            gpu_name, total_mib = ('linux-drm-gpu', drm_mib)
        if probe_services:
            _ = ((comfy_url := (os.environ.get('REELFORGE_COMFY_LOCAL_URL') or vram.DEFAULT_COMFY_URL)), (comfy_info := _probe_comfy_local(comfy_url)))
            if total_mib is None and comfy_info.get('vram_total_mib'):
                total_mib = int(comfy_info['vram_total_mib'])
    if total_mib is not None and total_mib >= HIGH_VRAM_MIB:
        local_tier = 'high_vram_gpu'
    else:
        local_tier = 'mid_gpu_or_unified' if total_mib is not None and total_mib >= MID_VRAM_MIB or (unified and ram_gib >= 12.0) else 'cpu'
    return ((effective_tier := ('cpu' if locked else local_tier)), (recommended_memory := ('low' if ram_gib < 12.0 else 'standard')), (dynamic_vram := (effective_tier ==
      'high_vram_gpu' and vram._auto_enabled())), (cloud_lanes := {'comfy_remote': bool(os.environ.get('REELFORGE_COMFY_URL', '').strip()), 'fal_video': bool(os.environ.get(
      'FAL_KEY', '').strip()), 'swarmui': bool(os.environ.get('REELFORGE_SWARMUI_URL', '').strip()), 'http_job': bool(os.environ.get('REELFORGE_HTTP_JOB_SUBMIT_URL', '').strip()),
      'stock': bool(os.environ.get('PEXELS_API_KEY', '').strip() or os.environ.get('PIXABAY_API_KEY', '').strip()), 'planner_llm': bool(os.environ.get('REELFORGE_LLM_BASE_URL',
      '').strip() and os.environ.get('REELFORGE_LLM_MODEL', '').strip())}), {'platform': sys.platform, 'arch': platform.machine(), 'ram_gib': ram_gib, 'local_gpu_locked': locked,
      'local_tier': local_tier, 'effective_local_tier': effective_tier, 'gpu': {'name': gpu_name, 'vram_total_mib': total_mib, 'vram_free_mib': free_mib, 'unified_memory':
      unified}, 'comfy_local_online': bool(comfy_info['online']), 'dynamic_vram_handoff': dynamic_vram, 'recommended_memory_profile': recommended_memory,
      'recommended_video_engine': 'comfy_local' if effective_tier == 'high_vram_gpu' else 'comfy_remote' if cloud_lanes['comfy_remote'] else 'diffusers_local' if effective_tier ==
      'mid_gpu_or_unified' else 'procedural', 'cloud_lanes': cloud_lanes})[-1]
def default_profile_path() -> Path:
    return state_dir() / 'profile.json'
def init_profile(out: Path | None=None, *, probe_services: bool=True) -> tuple[Path, dict[str, Any]]:
    return ((target := (Path(out) if out else default_profile_path())), target.parent.mkdir(parents=True, exist_ok=True), (data := detect(probe_services=probe_services)),
      atomic_write_json(target, data), (target, data))[-1]
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge init', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('--out', type=Path,
      help='output path (default: ~/.reelforge/profile.json)'), ap.add_argument('--no-probe', action='store_true', help='skip loopback ComfyUI probe'), ap.add_argument(
      '--dry-run', action='store_true', help='print detected profile without writing'), (a := ap.parse_args(argv)))
    try:
        if a.dry_run:
            _ = ((data := detect(probe_services=not a.no_probe)), print(json.dumps(data, ensure_ascii=False, indent=1)))
        else:
            path, data = init_profile(a.out, probe_services=not a.no_probe)
            print(json.dumps({'profile': str(path), **data}, ensure_ascii=False, indent=1))
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return 0
if __name__ == '__main__':
    sys.exit(main())
