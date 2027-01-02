from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from reelforge.backends.base import JobSpec

ALLOWED_JOB_EXTS, ALLOWED_SCENE_EXTS, ALLOWED_SCRIPT_EXTS = (frozenset({'.json'}), frozenset({'.blend', '.glb', '.gltf'}), frozenset({'.py'}))
def _ensure_in_sandbox(path: Path, root: Path, allowed_exts: frozenset[str] | None=None) -> Path:
    if path.name.startswith('-') or str(path).lstrip().startswith('-'):
        raise ValueError(f'leading-dash option-injection filename refused: {path.name!r}')
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f'path {path.name!r} escapes workspace sandbox')
    if allowed_exts is not None and resolved.suffix.lower() not in allowed_exts:
        raise ValueError(f'disallowed file extension {resolved.suffix!r}; allowed: {sorted(allowed_exts)}')
    return resolved
def build_blender_command(job_path: Path, script_path: Path, workspace_root: Path, *, blend_file: Path | None=None, blender_bin: str | None=None) -> list[str]:
    _ = ((root := workspace_root.resolve()), (job_safe := _ensure_in_sandbox(job_path, root, ALLOWED_JOB_EXTS)), (script_safe := _ensure_in_sandbox(script_path, root,
      ALLOWED_SCRIPT_EXTS)), JobSpec.model_validate_json(job_safe.read_bytes()), (exe := (blender_bin or os.environ.get('REELFORGE_BLENDER') or shutil.which('blender') or
      'blender')), (cmd := [exe, '--background', '--factory-startup', '--python-exit-code', '1']))
    if blend_file is not None:
        _ = ((blend_safe := _ensure_in_sandbox(blend_file, root, ALLOWED_SCENE_EXTS)), cmd.append(str(blend_safe)))
    cmd += ['--python', str(script_safe), '--', str(job_safe)]
    return cmd
def run_blender_bridge(job_path: Path, script_path: Path, workspace_root: Path, *, blend_file: Path | None=None, timeout_s: float=1800.0, dry_run: bool=False) -> dict[str, Any]:
    cmd = build_blender_command(job_path, script_path, workspace_root, blend_file=blend_file)
    if dry_run:
        return {'status': 'HOLD', 'dry_run': True, 'command': cmd}
    proc = subprocess.run(cmd, cwd=str(workspace_root.resolve()), stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout_s, shell=False, check=False)
    if proc.returncode != 0:
        err = proc.stderr.decode('utf-8', 'replace')[-400:].strip()
        raise RuntimeError(f'blender exited with {proc.returncode}: {err}')
    return {'status': 'HOLD', 'returncode': proc.returncode, 'command': cmd}
def main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(description='Safe Blender CLI bridge template (shell=False, sandboxed paths).')), ap.add_argument('--workspace', type=Path,
      default=Path.cwd(), help='sandbox root directory'), ap.add_argument('--script', type=Path, required=True, help='Blender Python scene script (.py) inside workspace'),
      ap.add_argument('--blend', type=Path, help='optional .blend scene file inside workspace'), ap.add_argument('--dry-run', action='store_true',
      help='validate and print command without launching Blender'), ap.add_argument('job', type=Path, help='path to job.json (pass `--` before path)'), (a := ap.parse_args(argv)))
    try:
        return ((res := run_blender_bridge(a.job, a.script, a.workspace, blend_file=a.blend, dry_run=a.dry_run)), print(json.dumps(res, ensure_ascii=False, indent=1)), 0)[-1]
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
if __name__ == '__main__':
    sys.exit(main())
