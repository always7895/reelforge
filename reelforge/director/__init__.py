'Deterministic 7-stage Director state machine with SHA256 receipt chain & hard human-approval locks.'
from __future__ import annotations

import argparse
import hashlib
import importlib as _importlib
import json
import sys
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from reelforge.backends.base import Strict
from reelforge.media import atomic_write_json, sha256_json
from reelforge.orchestration.cpm_dag import Task, critical_path, index, schedule, verify_schedule

__all__ = ['DirectorProject', 'DirectorStage', 'STAGE_ORDER', 'director_status', 'run_director', 'verify_receipt_chain']
class DirectorStage(StrEnum):
    BRIEF = 'BRIEF'
    SCRIPT_BIBLE = 'SCRIPT_BIBLE'
    AUDIO_FIRST_ALIGN = 'AUDIO_FIRST_ALIGN'
    ASSET_AND_MODEL_ROUTE = 'ASSET_AND_MODEL_ROUTE'
    ASSEMBLE = 'ASSEMBLE'
    MULTI_GATE_QA = 'MULTI_GATE_QA'
    HOLD_BUNDLE = 'HOLD_BUNDLE'
STAGE_ORDER: tuple[DirectorStage, ...] = (DirectorStage.BRIEF, DirectorStage.SCRIPT_BIBLE, DirectorStage.AUDIO_FIRST_ALIGN, DirectorStage.ASSET_AND_MODEL_ROUTE,
  DirectorStage.ASSEMBLE, DirectorStage.MULTI_GATE_QA, DirectorStage.HOLD_BUNDLE)
GENESIS_HASH = '0' * 64
class DirectorTaskSpec(Strict):
    id: str = Field(min_length=1)
    lane: str = 'local'
    duration_s: float = Field(default=5.0, ge=0.0)
    deps: tuple[str, ...] = ()
    credits: int = Field(default=0, ge=0)
class DirectorProject(Strict):
    project_id: str = Field(min_length=1)
    topic: str = Field(min_length=1)
    profile: str = 'documentary_interview'
    aspect: str = '9:16'
    target_duration_s: float = Field(default=30.0, gt=0.0)
    tasks: tuple[DirectorTaskSpec, ...] = ()
    auto_publish_allowed: bool = False
    approve_spend: bool = False
    @model_validator(mode='after')
    def _enforce_hard_locks(self) -> DirectorProject:
        if self.auto_publish_allowed:
            raise ValueError('director hard lock: auto_publish_allowed must remain False (human HOLD required)')
        if self.approve_spend:
            raise ValueError('director hard lock: approve_spend must remain False (explicit human approval required)')
        return self
def _receipt_hash(payload: dict[str, Any]) -> str:
    return ((body := {k: v for k, v in payload.items() if k != 'receipt_sha256'}), hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
      .encode('utf-8')).hexdigest())[-1]
def _default_tasks(project: DirectorProject) -> list[Task]:
    if project.tasks:
        return [Task(id=t.id, lane=t.lane, duration_s=t.duration_s, deps=t.deps, project=project.project_id, credits=t.credits) for t in project.tasks]
    return [Task(id='script_bible', lane='local', duration_s=2.0, project=project.project_id), Task(id='audio_align', lane='local', duration_s=3.0, deps=('script_bible',),
      project=project.project_id), Task(id='asset_route', lane='local', duration_s=4.0, deps=('audio_align',), project=project.project_id), Task(id='assemble_master',
      lane='local', duration_s=6.0, deps=('asset_route',), project=project.project_id), Task(id='multi_gate_qa', lane='local', duration_s=3.0, deps=('assemble_master',),
      project=project.project_id)]
def run_director(project: DirectorProject, out_dir: Path | str) -> dict[str, Any]:
    _ = ((dest := Path(out_dir)), (stages_dir := (dest / 'stages')), stages_dir.mkdir(parents=True, exist_ok=True), (tasks := _default_tasks(project)), (dag := index(tasks)), (
      cpm := critical_path(dag)), (slots := schedule(dag, budget=0)), (sched_errors := verify_schedule(dag, slots, budget=0)))
    if sched_errors:
        raise RuntimeError('cpm_dag schedule verification failed: ' + '; '.join(sched_errors))
    _ = ((stage_payloads := {DirectorStage.BRIEF: {'project_id': project.project_id, 'topic': project.topic, 'profile': project.profile, 'aspect': project.aspect,
      'target_duration_s': project.target_duration_s}, DirectorStage.SCRIPT_BIBLE: {'bible_ready': True, 'brief_sha256': sha256_json(project.model_dump(mode='json'))},
      DirectorStage.AUDIO_FIRST_ALIGN: {'alignment_mode': 'audio_first_lj_cut', 'profile': project.profile}, DirectorStage.ASSET_AND_MODEL_ROUTE: {'scheduler':
      'reelforge.orchestration.cpm_dag', 'makespan_s': round(float(cpm['makespan_s']), 3), 'critical_path': list(cpm['path']), 'slots': [s.model_dump(mode='json') for s in slots],
      'budget_credits': 0}, DirectorStage.ASSEMBLE: {'assembler': 'reelforge.post.master_assembler', 'frame_exact': True, 'hold_enforced': True}, DirectorStage.MULTI_GATE_QA: {
      'gates': ['lip_sync_gate', 'shorts_rhythm_gate', 'color_truth_gate', 'safezone_gate', 'vqa_gate'], 'verdict': 'HOLD_PENDING_MEDIA_QA'}, DirectorStage.HOLD_BUNDLE: {'status':
      'HOLD', 'auto_publish_allowed': False, 'approve_spend': False, 'human_signoff_required': True}}), (receipts := []), (prev_hash := GENESIS_HASH))
    for idx_stage, stage in enumerate(STAGE_ORDER, 1):
        _ = ((art_path := (stages_dir / f'{idx_stage:02d}_{stage.value.lower()}.json')), atomic_write_json(art_path, stage_payloads[stage]), (receipt := {'schema':
          'reelforge.director.receipt.v1', 'stage_index': idx_stage, 'stage': stage.value, 'project_id': project.project_id, 'artifact_file': art_path.name, 'artifact_sha256':
          sha256_json(stage_payloads[stage]), 'prev_receipt_sha256': prev_hash, 'auto_publish_allowed': False, 'approve_spend': False, 'recorded_at_utc': datetime.now(UTC)
          .isoformat()}), receipt.__setitem__('receipt_sha256', _receipt_hash(receipt)), (prev_hash := receipt['receipt_sha256']), receipts.append(receipt))
    return ((chain_doc := {'schema': 'reelforge.director.stage_receipt_chain.v1', 'project_id': project.project_id, 'status': 'HOLD', 'current_stage':
      DirectorStage.HOLD_BUNDLE.value, 'auto_publish_allowed': False, 'approve_spend': False, 'stage_count': len(receipts), 'head_receipt_sha256': prev_hash, 'receipts': receipts}
      ), atomic_write_json(dest / 'stage_receipt.json', chain_doc), chain_doc)[-1]
def director_status(out_dir: Path | str) -> dict[str, Any]:
    rp = Path(out_dir) / 'stage_receipt.json'
    if not rp.is_file():
        raise FileNotFoundError(f'no stage_receipt.json found in {out_dir}')
    return ((data := json.loads(rp.read_text(encoding='utf-8'))), {'project_id': data.get('project_id'), 'status': data.get('status'), 'current_stage': data.get('current_stage'),
      'stage_count': data.get('stage_count'), 'auto_publish_allowed': bool(data.get('auto_publish_allowed', False)), 'approve_spend': bool(data.get('approve_spend', False)),
      'head_receipt_sha256': data.get('head_receipt_sha256')})[-1]
def verify_receipt_chain(out_dir: Path | str) -> dict[str, Any]:
    _ = ((dest := Path(out_dir)), (rp := (dest / 'stage_receipt.json')))
    if not rp.is_file():
        raise FileNotFoundError(f'no stage_receipt.json found in {out_dir}')
    _ = ((data := json.loads(rp.read_text(encoding='utf-8'))), (receipts := (data.get('receipts') or [])), (fails := []), fails.append(
      'LOCK_VIOLATION: auto_publish_allowed and approve_spend must both be False') if data.get('auto_publish_allowed') is not False or data.get('approve_spend') is not False else
      None, fails.append(f'STAGE_COUNT_MISMATCH: expected {len(STAGE_ORDER)} stages, got {len(receipts)}') if len(receipts) != len(STAGE_ORDER) else None, (prev := GENESIS_HASH))
    for i, rec in enumerate(receipts):
        _ = ((expected_stage := (STAGE_ORDER[i].value if i < len(STAGE_ORDER) else None)), fails.append(
          f"STAGE_ORDER_MISMATCH at index {i}: expected {expected_stage}, got {rec.get('stage')}") if expected_stage and rec.get('stage') != expected_stage else None,
          fails.append(f"CHAIN_BROKEN at {rec.get('stage')}: prev_receipt_sha256 mismatch") if rec.get('prev_receipt_sha256') != prev else None, (computed := _receipt_hash(rec)),
          fails.append(f"RECEIPT_TAMPERED at {rec.get('stage')}: sha256 mismatch") if rec.get('receipt_sha256') != computed else None, fails.append(
          f"STAGE_LOCK_VIOLATION at {rec.get('stage')}") if rec.get('auto_publish_allowed') is not False or rec.get('approve_spend') is not False else None, (art_path := (
          dest / 'stages' / str(rec.get('artifact_file', '')))))
        if not art_path.is_file():
            fails.append(f"MISSING_ARTIFACT at {rec.get('stage')}: {art_path.name}")
        else:
            _ = ((art_sha := sha256_json(json.loads(art_path.read_text(encoding='utf-8')))), fails.append(f"ARTIFACT_TAMPERED at {rec.get('stage')}: {art_path.name}") if
              art_sha != rec.get('artifact_sha256') else None)
        prev = str(rec.get('receipt_sha256', ''))
    return (fails.append('HEAD_HASH_MISMATCH: head_receipt_sha256 does not match final stage receipt') if receipts and data.get('head_receipt_sha256') != prev else None, {
      'out_dir': str(dest), 'stages_verified': len(receipts), 'head_receipt_sha256': data.get('head_receipt_sha256'), 'fails': fails, 'verdict': 'FAIL' if fails else 'PASS'})[-1]
def main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge director', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), (sub := ap.add_subparsers(
      dest='cmd', required=True)), (p_run := sub.add_parser('run')), p_run.add_argument('project', type=Path), p_run.add_argument('--out', type=Path, required=True))
    for cmd in ('status', 'verify'):
        _ = ((p := sub.add_parser(cmd)), p.add_argument('project', type=Path, nargs='?', default=None), p.add_argument('--out', type=Path, required=True))
    a = ap.parse_args(argv)
    try:
        if a.cmd == 'run':
            return ((proj := DirectorProject.model_validate_json(a.project.read_bytes())), (r := run_director(proj, a.out)), print(json.dumps(r, ensure_ascii=False, indent=1)),
              0)[-1]
        if a.cmd == 'status':
            return ((r := director_status(a.out)), print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
        return ((r := verify_receipt_chain(a.out)), print(json.dumps(r, ensure_ascii=False, indent=1)), 1 if r['fails'] else 0)[-1]
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
