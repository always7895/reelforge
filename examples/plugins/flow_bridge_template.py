from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

from reelforge.backends.base import BackendError, JobSpec
from reelforge.backends.flow import FlowBackend, FlowGate, FlowTransport
from reelforge.backends.registry import Backend

ALLOWED_JOB_FIELDS = frozenset({'id', 'project', 'kind', 'prompt', 'negative_prompt', 'width', 'height', 'fps', 'num_frames', 'seed', 'frames'})
def _sha256(path: Path) -> str:
    return hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()
def load_safe_job(job_path: Path, workspace_root: Path) -> dict[str, Any]:
    _ = ((root := workspace_root.resolve()), (resolved := job_path.resolve()))
    if not resolved.is_relative_to(root):
        raise ValueError(f'job path {resolved.name!r} lies outside workspace sandbox')
    if resolved.suffix.lower() != '.json':
        raise ValueError('job file must have .json extension')
    raw = json.loads(resolved.read_text(encoding='utf-8'))
    if not isinstance(raw, dict):
        raise ValueError('job.json must contain a JSON object')
    spec = JobSpec.model_validate(raw)
    if (errs := spec.errors()):
        raise ValueError('job validation failed: ' + '; '.join(errs))
    return ((dumped := spec.model_dump(mode='json')), {k: dumped[k] for k in ALLOWED_JOB_FIELDS if k in dumped})[-1]
class SafeFlowBridgeTransport(FlowTransport):
    def __init__(self, staging_dir: Path):
        _ = (setattr(self, 'staging_dir', Path(staging_dir)), self.staging_dir.mkdir(parents=True, exist_ok=True), setattr(self, '_token', os.environ.get('MY_FLOW_BRIDGE_TOKEN',
          '')))
    def read_balance(self) -> int:
        return ((env_balance := os.environ.get('MY_FLOW_BRIDGE_BALANCE', '100')), max(0, int(env_balance)))[-1]
    def send(self, payload: dict[str, Any]) -> str:
        return ((job_id := str(payload['job_id'])), (envelope := {'status': 'HOLD', 'job_id': job_id, 'prompt': payload.get('prompt', ''), 'start_sha256': payload.get(
          'start_sha256'), 'end_sha256': payload.get('end_sha256'), 'credits': payload.get('credits', 0)}), (out := (self.staging_dir / f'{job_id}.flow_envelope.json')),
          out.write_text(json.dumps(envelope, ensure_ascii=False, indent=1), encoding='utf-8'), f'staged-{job_id}')[-1]
def build_plugin_backend() -> Backend:
    return Backend('', FlowBackend, 'cloud', 'MY_FLOW_BRIDGE_TOKEN')
def main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(description='Safe Flow bridge template (reads -- job.json, outputs HOLD manifest).')), ap.add_argument('--workspace', type=Path,
      default=Path.cwd(), help='sandbox root directory'), ap.add_argument('--out', type=Path, required=True, help='output staging directory inside workspace'), ap.add_argument(
      'job', type=Path, help='path to job.json (pass `--` before path)'), (a := ap.parse_args(argv)))
    try:
        _ = ((root := a.workspace.resolve()), (out_dir := a.out.resolve()))
        if not out_dir.is_relative_to(root):
            raise ValueError('--out must lie inside --workspace')
        return ((safe_payload := load_safe_job(a.job, root)), out_dir.mkdir(parents=True, exist_ok=True), (gate := FlowGate(out_dir / 'flow_state.json')), (
          transport := SafeFlowBridgeTransport(out_dir / 'envelopes')), (spec := JobSpec.model_validate_json(a.job.read_bytes())), (result := FlowBackend(gate, transport).plan(
          spec)), (delivery := {'status': 'HOLD', 'job_id': safe_payload['id'], 'plan': result.model_dump(mode='json'), 'note':
          'Delivery remains on HOLD; human review is required before external submission or pub' 'lishing.'}), (manifest := (out_dir / f"{safe_payload['id']}.hold.json")),
          manifest.write_text(json.dumps(delivery, ensure_ascii=False, indent=1), encoding='utf-8'), print(json.dumps(delivery, ensure_ascii=False, indent=1)), 0)[-1]
    except (ValueError, BackendError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
if __name__ == '__main__':
    sys.exit(main())
