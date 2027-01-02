from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from reelforge.backends.base import BackendError, JobSpec
from reelforge.backends.colab import ColabBackend
from reelforge.media import is_media, sha256_file

ALLOWED_EXTS = frozenset({'.mp4', '.png', '.jpg', '.jpeg', '.webp'})
def enforce_zero_local_gpu() -> None:
    os.environ['REELFORGE_DISABLE_LOCAL_GPU'] = '1'
def stage_colab_bundle(job_path: Path, workspace_root: Path, out_dir: Path) -> dict[str, Any]:
    _ = (enforce_zero_local_gpu(), (root := workspace_root.resolve()), (resolved_job := job_path.resolve()), (resolved_out := out_dir.resolve()))
    if not resolved_job.is_relative_to(root) or not resolved_out.is_relative_to(root):
        raise ValueError('job and out paths must stay inside workspace sandbox')
    if resolved_job.suffix.lower() != '.json':
        raise ValueError('job file must be a .json file')
    job = JobSpec.model_validate_json(resolved_job.read_bytes())
    with tempfile.TemporaryDirectory(prefix='fc_colab_session_') as session_dir:
        _ = ((session := Path(session_dir)), (bundle := ColabBackend(session).submit(job)), resolved_out.mkdir(parents=True, exist_ok=True), (copied := []))
        for artifact in bundle.outputs:
            _ = ((dest := (resolved_out / artifact.name)), shutil.copy2(artifact, dest), copied.append(dest.name))
    return {'status': 'HOLD', 'job_id': job.id, 'local_gpu_disabled': True, 'bundle_files': copied, 'note':
      'Upload the staged notebook bundle to remote Colab GPU, run all cells, then validate ' 'the downloaded artifact via verify_downloaded_artifact().'}
def verify_downloaded_artifact(downloaded: Path, dest_dir: Path, job_id: str) -> dict[str, Any]:
    if downloaded.suffix.lower() not in ALLOWED_EXTS:
        raise ValueError(f'unsupported artifact extension: {downloaded.suffix}')
    if not downloaded.is_file():
        raise FileNotFoundError(f'artifact not found: {downloaded}')
    if downloaded.suffix.lower() == '.mp4' and (not is_media(downloaded)):
        raise ValueError('downloaded file is not a valid media container')
    return (dest_dir.mkdir(parents=True, exist_ok=True), (safe_dest := (dest_dir / f'{job_id}{downloaded.suffix.lower()}')), shutil.copy2(downloaded, safe_dest), {'status':
      'HOLD', 'output': safe_dest.name, 'sha256': sha256_file(safe_dest)})[-1]
def main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(description='Safe remote Colab bridge template (zero local GPU, auto session cleanup).')), ap.add_argument('--workspace', type=Path,
      default=Path.cwd(), help='sandbox root directory'), ap.add_argument('--out', type=Path, required=True, help='bundle destination inside workspace'), ap.add_argument('job',
      type=Path, help='path to job.json (pass `--` before path)'), (a := ap.parse_args(argv)))
    try:
        return ((report := stage_colab_bundle(a.job, a.workspace, a.out)), print(json.dumps(report, ensure_ascii=False, indent=1)), 0)[-1]
    except (ValueError, BackendError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
if __name__ == '__main__':
    sys.exit(main())
