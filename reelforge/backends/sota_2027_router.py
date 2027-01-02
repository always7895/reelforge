'Generic cloud/local ComfyUI model stack manager (`comfy-stack-manifest/v1`).'
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

import yaml
from pydantic import Field, field_validator, model_validator

from reelforge.backends.base import SAFE_ID, BackendError, JobSpec, RenderBackend, RenderResult, Strict
from reelforge.backends.comfy_remote import ComfyRemoteBackend
from reelforge.backends.registry import local_gpu_disabled
from reelforge.benchmark.style_benchmarks import StyleBenchmark, get_style_benchmark
from reelforge.env import env_get
from reelforge.media import atomic_write_json, probe, run, sha256_file, tool
from reelforge.net_guard import is_local
from reelforge.post.lipsync_adapters import MIN_HEAD_PAD_S, MIN_TAIL_PAD_S, pad_audio_to_4n_plus_1, require_biometric_consent

PAINTER_I2V_DEFAULTS: dict[str, Any] = {'node': 'PainterI2VAdvanced', 'motion_amplitude': 1.15, 'color_protect': True, 'correct_strength': 0.02}
SOTA_2027_CAPABILITY_MATRIX: dict[str, dict[str, Any]] = {'i2v': {'priority_1': ('flow', 'colab'), 'priority_2': ('lightx2v', 'diffsynth', 'comfy_remote'), 'priority_3': (
  'canvas2d', 'threejs'), 'recommended_models': ('wan_2_2', 'lightx2v_wan22_4step', 'ltx_2_5', 'minimax_h3', 'magi_2'), 'i2v_conditioning': PAINTER_I2V_DEFAULTS},
  'talking_portrait': {'priority_1': ('colab', 'flow'), 'priority_2': ('lightx2v', 'comfy_remote'), 'priority_3': ('canvas2d',), 'recommended_models': ('longcat_avatar_1_5',
  'infinitetalk', 'wan_s2v')}, 't2i_keyframe': {'priority_1': ('flow', 'colab'), 'priority_2': ('diffsynth', 'comfy_remote'), 'priority_3': ('canvas2d',), 'recommended_models': (
  'qwen_image_2_1', 'flux_schnell')}, 'upscale_v2v': {'priority_1': ('colab',), 'priority_2': ('comfy_remote', 'lightx2v'), 'priority_3': ('procedural',), 'recommended_models': (
  'seedvr2_int8', 'seedvr2_bf16', 'realesrgan')}, 'scene3d_motion': {'priority_1': ('colab',), 'priority_2': ('comfy_remote',), 'priority_3': ('blender_local', 'threejs',
  'canvas2d'), 'recommended_models': ('blender_cycles_pbr_neutral', 'declarative_shots_table')}}
def validate_seedvr2_precision(gpu_tier: str, runtime_dtype: str, *, weight_training_dtype: str='bf16') -> dict[str, Any]:
    _ = ((tier := gpu_tier.strip().upper()), (dt := runtime_dtype.strip().lower()), (wdt := weight_training_dtype.strip().lower()))
    if tier in ('T4', 'SM75', 'TURING') and wdt == 'bf16' and (dt in ('fp16', 'float16')):
        return {'ok': False, 'code': 'FAIL_T4_BF16_TO_FP16_OVERFLOW', 'recommended_dtype': 'int8', 'detail':
          'T4 lacks native BF16; casting BF16-trained SeedVR2 weights to FP16 overflows high-co' 'ntrast edges. Use seedvr2_int8 or L4/A100 bf16.'}
    return {'ok': True, 'code': 'PASS', 'recommended_dtype': 'int8' if tier in ('T4', 'SM75', 'TURING') else 'bf16'}
def load_external_sota_stack(stack_path: Path | None=None) -> dict[str, Any]:
    cand = Path(stack_path) if stack_path else Path(p) if (p := os.environ.get('REELFORGE_SOTA_STACK_DIR', '').strip()) else None
    if cand is None:
        return {'loaded': False, 'reason': 'not_configured'}
    mf = cand / 'SOTA_2027_MODEL_LORA_MANIFEST.json' if cand.is_dir() else cand
    if not mf.is_file() and cand.is_dir():
        for alt in ('stack_manifest.json', 'manifest.json', 'sota_2027_manifest.json', 'MANIFEST.json'):
            if (cand / alt).is_file():
                mf = cand / alt
                break
    if not mf.is_file():
        return {'loaded': False, 'reason': 'manifest_not_found', 'file_name': mf.name}
    _ = ((raw := json.loads(mf.read_text(encoding='utf-8'))), (routing_schema := ''))
    if cand.is_dir() and (cand / 'engine_routing_config.json').is_file():
        _ = ((rcfg := json.loads((cand / 'engine_routing_config.json').read_text(encoding='utf-8'))), (routing_schema := str(rcfg.get('schema_version', ''))))
    return ((nodes := (raw.get('pinned_repositories') or raw.get('pinned_custom_nodes') or raw.get('custom_nodes') or ())), (role_count := sum((len(v) for k, v in raw.items() if (
      k in ('models', 'model_catalog') or k.endswith('_models')) and isinstance(v, (list, dict))))), {'loaded': True, 'schema': raw.get('schema_version', raw.get('schema',
      'sota_2027_stack/v1')), 'routing_schema': routing_schema, 'status': raw.get('status', 'STANDBY_HOLD'), 'local_gpu_enabled': bool(raw.get('local_gpu_enabled', False)),
      'roles': role_count, 'nodes': len(nodes)})[-1]
def route_sota_2027(capability: str='i2v', *, gpu_tier: str='T4', runtime_dtype: str='int8', disable_local_gpu: bool | None=None, stack_path: Path | None=None) -> dict[str, Any]:
    from reelforge.backends.registry import local_gpu_disabled, ready, uses_local_gpu
    if capability not in SOTA_2027_CAPABILITY_MATRIX:
        raise ValueError(f"unknown capability {capability!r}; choose {', '.join(SOTA_2027_CAPABILITY_MATRIX)}")
    _ = ((locked := (local_gpu_disabled() if disable_local_gpu is None else bool(disable_local_gpu))), (spec := SOTA_2027_CAPABILITY_MATRIX[capability]), (prec := (
      validate_seedvr2_precision(gpu_tier, runtime_dtype) if capability == 'upscale_v2v' else {'ok': True, 'code': 'PASS', 'recommended_dtype': runtime_dtype})), (tiers_out := {})
      , (selected := None))
    for tier_key in ('priority_1', 'priority_2', 'priority_3'):
        rows = []
        for bname in spec[tier_key]:
            _ = ((blocked := (locked and uses_local_gpu(bname))), (st := (False if blocked else ready(bname))), (row := {'backend': bname, 'tier': tier_key, 'ready': st,
              'blocked_local_gpu': blocked}), rows.append(row))
            if selected is None and (not blocked) and (st is not False):
                selected = row
        tiers_out[tier_key] = rows
    return {'capability': capability, 'local_gpu_locked': locked, 'colab_teardown_contract': 'Active assignments == 0', 'precision_check': prec, 'selected': selected, 'tiers':
      tiers_out, 'recommended_models': list(spec['recommended_models']), 'i2v_conditioning': spec.get('i2v_conditioning', {}), 'external_stack': load_external_sota_stack(
      stack_path)}
class _HeadlessStandbyBackend(RenderBackend):
    kinds = frozenset({'video', 'image'})
    env_url_key: str = ''
    framework: str = ''
    def __init__(self, out: Path) -> None:
        self.out = Path(out)
    def _endpoint(self) -> str:
        from reelforge.backends.registry import local_gpu_disabled
        url = (env_get(self.env_url_key, '') or '').strip()
        if url and is_local(url) and local_gpu_disabled():
            raise BackendError(f'{self.name}: local loopback endpoint refused while REELFORGE_DISABLE_LOCAL_GPU=1')
        return url
    def validate(self, job: JobSpec) -> list[str]:
        _ = ((errs := super().validate(job)), (dt := str(job.params.get('runtime_dtype', 'int8'))), (tier := str(job.params.get('gpu_tier', 'T4'))))
        if 'seedvr2' in str(job.params.get('model', '')).lower():
            _ = ((chk := validate_seedvr2_precision(tier, dt)), errs.append(chk['detail']) if not chk['ok'] else None)
        return errs
    def workflow(self, job: JobSpec) -> dict[str, Any]:
        return {'framework': self.framework, 'distilled_steps': int(job.params.get('steps', 4)), 'cfg_free': bool(job.params.get('cfg_free', True)), 'painter_i2v':
          PAINTER_I2V_DEFAULTS if job.frames else None, 'pre_decode_vram_unload': True}
    def plan(self, job: JobSpec) -> RenderResult:
        return (self.check(job), self._endpoint(), (spec := {'job_id': job.id, 'kind': job.kind, 'width': job.width, 'height': job.height, 'num_frames': job.num_frames, 'fps':
          job.fps, **self.workflow(job)}), (plan_file := (self.out / f'{job.id}.{self.name}.plan.json')), self.out.mkdir(parents=True, exist_ok=True), plan_file.write_text(
          json.dumps(spec, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'), RenderResult(job_id=job.id, backend=self.name, status='planned', outputs=(plan_file,),
          metadata=spec))[-1]
    def submit(self, job: JobSpec) -> RenderResult:
        url = self._endpoint()
        if not url:
            raise BackendError(f'{self.name} standby backend requires REELFORGE_{self.env_url_key} remote HTTPS endpoint')
        return self.plan(job)
class LightX2VBackend(_HeadlessStandbyBackend):
    name = 'lightx2v'
    env_url_key = 'LIGHTX2V_URL'
    framework = 'ModelTC/LightX2V'
class DiffSynthBackend(_HeadlessStandbyBackend):
    name = 'diffsynth'
    env_url_key = 'DIFFSYNTH_URL'
    framework = 'modelscope/DiffSynth-Studio'
def main(argv: Sequence[str] | None=None) -> int:
    return ((ap := argparse.ArgumentParser(prog='reelforge sota-stack', description='Inspect SOTA 2027 3-tier multi-engine priority routing.')), ap.add_argument('--capability',
      choices=tuple(SOTA_2027_CAPABILITY_MATRIX), default='i2v'), ap.add_argument('--gpu-tier', default='T4', help='target cloud GPU tier (T4, L4, A100)'), ap.add_argument(
      '--dtype', default='int8', help='runtime weight dtype (int8, bf16, fp16)'), ap.add_argument('--stack-dir', type=Path, default=None,
      help='optional external sota_2027_stack folder or manifest'), (a := ap.parse_args(list(sys.argv[1:] if argv is None else argv))), (res := route_sota_2027(a.capability,
      gpu_tier=a.gpu_tier, runtime_dtype=a.dtype, stack_path=a.stack_dir)), print(json.dumps(res, ensure_ascii=False, indent=2)), 0 if res['precision_check']['ok'] else 1)[-1]
if __name__ == '__main__':
    sys.exit(main())
SCHEMA_VERSION, DEFAULT_DRIVE_MODELS_DIR, LicenseTier, _HEX64, _HF_REPO_RX = ('comfy-stack-manifest/v1', '/content/drive/MyDrive/comfyui_models', Literal['L1_COMMERCIAL_OK',
  'L2_CONDITIONAL', 'L3_NON_COMMERCIAL_ONLY'], re.compile('^[0-9a-fA-F]{64}$'), re.compile('^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$'))
_MOUNT_KEYS: tuple[tuple[str, str], ...] = (('diffusion_models', 'diffusion_models'), ('unet', 'diffusion_models'), ('text_encoders', 'text_encoders'), ('clip', 'text_encoders'),
  ('vae', 'vae'), ('loras', 'loras'), ('clip_vision', 'clip_vision'), ('audio_encoders', 'audio_encoders'), ('wav2vec2', 'wav2vec2'), ('model_patches', 'model_patches'), (
  'controlnet', 'controlnet'))
def default_manifest_path() -> Path:
    return ((env_dir := os.environ.get('REELFORGE_MODELS_DIR', '').strip()), (base := (Path(env_dir) if env_dir else Path(DEFAULT_DRIVE_MODELS_DIR))), base / 'MANIFEST.json')[-1]
class ModelEntry(Strict):
    role_id: str = Field(min_length=1)
    tier: str = Field(min_length=1)
    hf_repo: str = Field(min_length=1)
    hf_revision: str = Field(min_length=7)
    hf_filename: str = Field(min_length=1)
    drive_rel_path: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    sha256: str = ''
    license_id: str = Field(min_length=1)
    license_tier: LicenseTier
    commercial_use: bool = False
    l2_terms_verified: bool = False
    verified_at_utc: str = ''
    @field_validator('sha256')
    @classmethod
    def _check_sha(cls, v: str) -> str:
        s = v.strip().lower()
        if s and (not _HEX64.fullmatch(s)):
            raise ValueError(f'sha256 must be 64 hex characters or empty, got {v!r}')
        return s
class ComfyStackManifest(Strict):
    schema_version: Literal['comfy-stack-manifest/v1'] = SCHEMA_VERSION
    generated_at_utc: str = ''
    pinned_custom_nodes: dict[str, str] = {}
    models: tuple[ModelEntry, ...] = ()
def load_manifest(manifest: Path | str | Mapping[str, Any] | ComfyStackManifest) -> ComfyStackManifest:
    if isinstance(manifest, ComfyStackManifest):
        return manifest
    if isinstance(manifest, Mapping):
        return ComfyStackManifest.model_validate(dict(manifest))
    p = Path(manifest)
    if not p.is_file():
        raise FileNotFoundError(f'manifest not found: {p}')
    return ComfyStackManifest.model_validate_json(p.read_bytes())
def parse_hf_lfs_sha256(item: Mapping[str, Any]) -> str:
    lfs = item.get('lfs')
    if not isinstance(lfs, Mapping):
        raise ValueError(f"HF paths-info entry missing 'lfs' metadata: {item.get('path', '')!r}")
    _ = ((raw := (lfs.get('sha256') or lfs.get('oid') or '')), (hex_str := str(raw).strip().lower()))
    hex_str = hex_str.removeprefix('sha256:') if hex_str.startswith('sha256:') else hex_str
    if len(hex_str) != 64 or not _HEX64.fullmatch(hex_str):
        raise ValueError(f'HF LFS hash must be 64 hex chars (got {raw!r})')
    return hex_str
def query_hf_paths_info(repo_id: str, paths: list[str], *, revision: str='main', timeout_s: float=30.0, token: str | None=None) -> list[dict[str, Any]]:
    if not _HF_REPO_RX.fullmatch(repo_id):
        raise ValueError(f"invalid Hugging Face repo_id {repo_id!r}; expected 'owner/name'")
    if not revision or not revision.strip():
        raise ValueError('revision cannot be empty')
    _ = ((rev_q := urllib.parse.quote(revision.strip(), safe='')), (url := f'https://huggingface.co/api/models/{repo_id}/paths-info/{rev_q}'), (body := json.dumps({'paths': paths,
      'expand': True}).encode('utf-8')), (headers := {'Content-Type': 'application/json', 'Accept': 'application/json', 'User-Agent': 'reelforge-comfy-stack/7.0'}))
    if token:
        headers['Authorization'] = f'Bearer {token}'
    req = urllib.request.Request(url, data=body, headers=headers, method='POST')
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    if not isinstance(data, list):
        raise ValueError(f'unexpected HF paths-info response type: {type(data).__name__}')
    return data
def audit_manifest(manifest: Path | str | Mapping[str, Any] | ComfyStackManifest, *, commercial_only: bool=False, allow_l2_conditional: bool=False) -> dict[str, Any]:
    _ = ((mf := load_manifest(manifest)), (allowed := []), (blocked := []), (fails := []))
    for m in mf.models:
        if m.license_tier == 'L1_COMMERCIAL_OK':
            allowed.append(m.role_id)
        elif m.license_tier == 'L3_NON_COMMERCIAL_ONLY':
            if commercial_only:
                _ = ((reason := f'L3_NON_COMMERCIAL_ONLY ({m.license_id}) forbidden in commercial_only mode'), blocked.append({'role_id': m.role_id, 'license_tier':
                m.license_tier, 'reason': reason}), fails.append(f'COMMERCIAL_LICENSE_BLOCKED: {m.role_id}: {reason}'))
            else:
                allowed.append(m.role_id)
        elif commercial_only:
            if allow_l2_conditional and m.l2_terms_verified:
                allowed.append(m.role_id)
            else:
                _ = ((reason := ('L2_CONDITIONAL requires --allow-l2-conditional AND l2_terms_verified=true' if not allow_l2_conditional else
                'L2_CONDITIONAL entry has l2_terms_verified=false')), blocked.append({'role_id': m.role_id, 'license_tier': m.license_tier, 'reason': reason}), fails.append(
                f'COMMERCIAL_LICENSE_BLOCKED: {m.role_id}: {reason}'))
        else:
            allowed.append(m.role_id)
    return {'schema_version': mf.schema_version, 'commercial_only': commercial_only, 'allow_l2_conditional': allow_l2_conditional, 'total_models': len(mf.models), 'allowed_roles':
      allowed, 'blocked': blocked, 'fails': fails, 'verdict': 'FAIL' if fails else 'PASS'}
def plan_stack_storage(manifest: Path | str | Mapping[str, Any] | ComfyStackManifest, *, free_gb: float, buffer_gb: float=20.0, existing_rel_paths: Iterable[str]=(), tiers:
  Iterable[str] | None=None) -> dict[str, Any]:
    if free_gb < 0 or buffer_gb < 0:
        raise ValueError('free_gb and buffer_gb must be non-negative')
    _ = ((mf := load_manifest(manifest)), (existing := {str(p).replace('\\', '/') for p in existing_rel_paths}), (tier_set := (set(tiers) if tiers is not None else None)), (
      to_download := []), (already_present := []), (need_bytes := 0))
    for m in mf.models:
        if tier_set is not None and m.tier not in tier_set:
            continue
        rel = m.drive_rel_path.replace('\\', '/')
        if rel in existing:
            already_present.append(m.role_id)
            continue
        need_bytes += int(m.size_bytes)
        to_download.append({'role_id': m.role_id, 'tier': m.tier, 'drive_rel_path': rel, 'size_gb': round(m.size_bytes / 1024 ** 3, 3)})
    return ((need_gb := (need_bytes / 1024 ** 3)), (required_free_gb := (need_gb + float(buffer_gb))), (ok := (float(free_gb) >= required_free_gb)), (fails := ([] if ok else [
      f'INSUFFICIENT_FREE_STORAGE: need {need_gb:.2f} GB + ' + f'{buffer_gb:.1f} GB buffer = {required_free_gb:.2f} GB, only ' + f'{free_gb:.2f}' +
      ' GB free (auto-deletion is strictly forbidden; request human cleanup approval)'])), {'free_gb': round(float(free_gb), 2), 'buffer_gb': round(float(buffer_gb), 2),
      'needed_gb': round(need_gb, 3), 'required_free_gb': round(required_free_gb, 3), 'deletions_allowed': False, 'already_present': already_present, 'to_download': to_download,
      'fails': fails, 'verdict': 'PASS' if ok else 'FAIL'})[-1]
def build_mount_yaml(manifest: Path | str | Mapping[str, Any] | ComfyStackManifest, *, models_root: Path | str, hot_ssd_dir: Path | str | None=None, commercial_only: bool=False,
  allow_l2_conditional: bool=False) -> str:
    mf = load_manifest(manifest)
    if commercial_only:
        _ = ((audit := audit_manifest(mf, commercial_only=True, allow_l2_conditional=allow_l2_conditional)), (noncommercial_present := [m.drive_rel_path for m in mf.models if
          'noncommercial_lab_only' in m.drive_rel_path.replace('\\', '/')]))
    else:
        _ = ((audit := None), (noncommercial_present := []))
    _ = ((root_str := str(models_root).replace('\\', '/').rstrip('/')), (doc := {}))
    if hot_ssd_dir is not None and str(hot_ssd_dir).strip():
        _ = ((hot_str := str(hot_ssd_dir).replace('\\', '/').rstrip('/')), doc.__setitem__('hot_ssd', {'base_path': hot_str, 'is_default': False, **{k: folder for k, folder in
          _MOUNT_KEYS}}))
    drive_block = {'base_path': root_str, 'is_default': False}
    for k, folder in _MOUNT_KEYS:
        drive_block[k] = folder
    if not commercial_only:
        drive_block['noncommercial_lab_only'] = 'noncommercial_lab_only'
    return (doc.__setitem__('drive_models', drive_block), (header := [f'# Generated by reelforge comfy-stack ({mf.schema_version})',
      f'# commercial_only={commercial_only} allow_l2_conditional={allow_l2_conditional}']), header.append(
      f'# Physically excluded {len(noncommercial_present)} noncommercial_lab_only/ path(s)') if commercial_only and noncommercial_present else None, header.append(
      '# Blocked roles in commercial_only mode: ' + f"{', '.join(b['role_id'] for b in audit['blocked'])}") if audit is not None and audit['blocked'] else None, '\n'.join(
      header) + '\n' + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True))[-1]
def verify_manifest(manifest: Path | str | Mapping[str, Any] | ComfyStackManifest, *, models_root: Path | str | None=None, check_remote: bool=False) -> dict[str, Any]:
    _ = ((mf := load_manifest(manifest)), (fails := []), (checked := []), (root := (Path(models_root) if models_root is not None else None)))
    for m in mf.models:
        entry_res = {'role_id': m.role_id, 'drive_rel_path': m.drive_rel_path, 'ok': True}
        if not m.sha256:
            _ = (entry_res.__setitem__('ok', False), fails.append(f'MISSING_SHA256: {m.role_id} has empty sha256'))
        if root is not None:
            fp = root / m.drive_rel_path
            if not fp.is_file():
                _ = (entry_res.__setitem__('ok', False), fails.append(f'MISSING_FILE: {m.role_id} not found at {fp}'))
            else:
                sz = fp.stat().st_size
                if m.size_bytes and sz != m.size_bytes:
                    _ = (entry_res.__setitem__('ok', False), fails.append(f'SIZE_MISMATCH: {m.role_id} expected {m.size_bytes} bytes, got {sz}'))
                h = hashlib.sha256()
                with fp.open('rb') as fh:
                    _ = [h.update(chunk) for chunk in iter(lambda: fh.read(1024 * 1024), b'')]
                _ = ((actual := h.hexdigest()), entry_res.__setitem__('disk_sha256', actual))
                if m.sha256 and actual != m.sha256:
                    _ = (entry_res.__setitem__('ok', False), fails.append(f'SHA256_MISMATCH: {m.role_id} disk={actual[:16]} != manifest={m.sha256[:16]}'))
        if check_remote:
            try:
                items = query_hf_paths_info(m.hf_repo, [m.hf_filename], revision=m.hf_revision)
                if not items:
                    _ = (entry_res.__setitem__('ok', False), fails.append(f'REMOTE_MISSING: {m.hf_repo}/{m.hf_filename}@{m.hf_revision}'))
                else:
                    _ = ((remote_sha := parse_hf_lfs_sha256(items[0])), entry_res.__setitem__('remote_sha256', remote_sha))
                    if m.sha256 and remote_sha != m.sha256:
                        _ = (entry_res.__setitem__('ok', False), fails.append(f'REMOTE_SHA_MISMATCH: {m.role_id} remote={remote_sha[:16]} != manifest={m.sha256[:16]}'))
            except (urllib.error.URLError, OSError, ValueError) as e:
                _ = (entry_res.__setitem__('ok', False), fails.append(f'REMOTE_QUERY_ERROR: {m.role_id}: {e}'))
        checked.append(entry_res)
    return {'schema_version': mf.schema_version, 'models_checked': len(checked), 'entries': checked, 'fails': fails, 'verdict': 'FAIL' if fails else 'PASS'}
def _comfy_stack_main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge comfy-stack', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), (sub := ap.add_subparsers(
      dest='cmd', required=True)), (p_plan := sub.add_parser('plan')), p_plan.add_argument('--manifest', type=Path, default=None), p_plan.add_argument('--free-gb', type=float,
      required=True), p_plan.add_argument('--buffer-gb', type=float, default=20.0), (p_ver := sub.add_parser('verify')), p_ver.add_argument('--manifest', type=Path, default=None),
      p_ver.add_argument('--models-root', type=Path, default=None), p_ver.add_argument('--remote', action='store_true'), (p_mnt := sub.add_parser('mount-yaml')),
      p_mnt.add_argument('--manifest', type=Path, default=None), p_mnt.add_argument('--models-root', type=Path, default=Path(DEFAULT_DRIVE_MODELS_DIR)), p_mnt.add_argument(
      '--hot-ssd-dir', type=Path, default=None), p_mnt.add_argument('--commercial-only', action='store_true'), p_mnt.add_argument('--allow-l2-conditional', action='store_true'),
      p_mnt.add_argument('--out', type=Path, default=None), (p_aud := sub.add_parser('audit')), p_aud.add_argument('--manifest', type=Path, default=None), p_aud.add_argument(
      '--commercial-only', action='store_true'), p_aud.add_argument('--allow-l2-conditional', action='store_true'), (a := ap.parse_args(argv)), (mf_path := (a.manifest or
      default_manifest_path())))
    try:
        if a.cmd == 'plan':
            return ((r := plan_stack_storage(mf_path, free_gb=a.free_gb, buffer_gb=a.buffer_gb)), print(json.dumps(r, ensure_ascii=False, indent=1)), 1 if r['fails'] else 0)[-1]
        if a.cmd == 'verify':
            return ((r := verify_manifest(mf_path, models_root=a.models_root, check_remote=a.remote)), print(json.dumps(r, ensure_ascii=False, indent=1)), 1 if r['fails'] else 0)[
              -1]
        if a.cmd == 'mount-yaml':
            text = build_mount_yaml(mf_path, models_root=a.models_root, hot_ssd_dir=a.hot_ssd_dir, commercial_only=a.commercial_only, allow_l2_conditional=a.allow_l2_conditional)
            if a.out is not None:
                _ = (a.out.parent.mkdir(parents=True, exist_ok=True), a.out.write_text(text, encoding='utf-8'))
            else:
                print(text, end='')
            return 0
        return ((r := audit_manifest(mf_path, commercial_only=a.commercial_only, allow_l2_conditional=a.allow_l2_conditional)), print(json.dumps(r, ensure_ascii=False, indent=1)),
          1 if r['fails'] else 0)[-1]
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
MIN_BLOCKSWAP_HOST_RAM_GB, INFINITETALK_REQUIRED_ROLES, WAN22_S2V_REQUIRED_ROLES = (24.0, ('infinitetalk_base_i2v_14b', 'infinitetalk_single_patch', 'infinitetalk_lightx2v_lora',
  'wan_shared_umt5_fp8', 'wan21_vae', 'wan_clip_vision_h'), ('wan22_s2v_14b_dit', 'wan_shared_umt5_fp8', 'wan21_vae'))
class InsufficientHostMemoryError(BackendError):
    pass
class GPUPrecisionPlan(NamedTuple):
    comfy_cli_flags: tuple[str, ...]
    node_base_precision: Literal['bf16', 'fp16']
    node_attention_mode: Literal['sageattn', 'sdpa']
    blocks_to_swap: int
def select_gpu_precision(cc_major: int, vram_gb: float, host_ram_gb: float) -> GPUPrecisionPlan:
    if cc_major < 5 or vram_gb <= 0 or host_ram_gb <= 0:
        raise ValueError(f'invalid hardware spec: cc_major={cc_major}, vram_gb={vram_gb}, host_ram_gb={host_ram_gb}')
    if cc_major >= 8:
        _ = ((cli_flags := ('--use-sage-attention',)), (base_precision := 'bf16'), (attn_mode := 'sageattn'))
    else:
        _ = ((cli_flags := ('--fp16-unet', '--fp16-vae', '--fp16-text-enc', '--lowvram')), (base_precision := 'fp16'), (attn_mode := 'sdpa'))
    blocks = 0 if vram_gb >= 38.0 else 14 if vram_gb >= 22.0 else 26
    if blocks > 0 and host_ram_gb < MIN_BLOCKSWAP_HOST_RAM_GB:
        raise InsufficientHostMemoryError(f'blocks_to_swap={blocks} requires host_ram_gb >= ' + f'{MIN_BLOCKSWAP_HOST_RAM_GB:.1f} GB to avoid Host OOM (got ' +
          f'{host_ram_gb:.1f} GB; switch to a High-RAM runtime)')
    return GPUPrecisionPlan(cli_flags, base_precision, attn_mode, blocks)
class TalkingPortraitSpec(Strict):
    job_id: str = Field(min_length=1)
    model: Literal['infinitetalk', 'wan22_s2v'] = 'infinitetalk'
    preset: Literal['default', 'draft_4step', 'master_20step'] = 'default'
    portrait_image: Path
    audio_wav: Path
    prompt: str = Field(min_length=1)
    negative_prompt: str = ''
    width: int = Field(default=512, ge=256, le=1280)
    height: int = Field(default=896, ge=256, le=1280)
    fps: int | None = None
    target_master_fps: int = Field(default=24, ge=12, le=60)
    num_frames: int | None = Field(default=None, ge=5)
    seed: int = Field(default=42, ge=0, le=2 ** 32 - 1)
    steps: int | None = Field(default=None, ge=2, le=60)
    cfg: float | None = Field(default=None, ge=0.5, le=15.0)
    shift: float | None = Field(default=None, ge=1.0, le=16.0)
    lora_strength: float | None = Field(default=None, ge=0.0, le=2.0)
    language: Literal['zh', 'en', 'auto'] = 'zh'
    consent_recorded: bool = False
    commercial_only: bool = True
    cc_major: int = Field(default=8, ge=5, le=12)
    vram_gb: float = Field(default=24.0, gt=0.0)
    host_ram_gb: float = Field(default=32.0, gt=0.0)
    frame_window_size: int = Field(default=77, ge=25, le=161)
    motion_frame: int = Field(default=25, ge=5, le=49)
    colormatch: str = 'hm-mvgd-hm'
    head_pad_s: float = Field(default=MIN_HEAD_PAD_S, ge=MIN_HEAD_PAD_S)
    tail_pad_s: float = Field(default=MIN_TAIL_PAD_S, ge=MIN_TAIL_PAD_S)
    max_frames: int = Field(default=161, ge=5)
    context_options: dict[str, Any] | None = None
    @model_validator(mode='after')
    def _validate_contract(self) -> TalkingPortraitSpec:
        require_biometric_consent(f'talking_portrait:{self.model}', self.consent_recorded)
        if self.width % 16 != 0 or self.height % 16 != 0:
            raise ValueError(f'size {self.width}x{self.height} must be a multiple of 16')
        if self.num_frames is not None and (self.num_frames - 1) % 4 != 0:
            raise ValueError(f'num_frames {self.num_frames} must satisfy (N - 1) % 4 == 0')
        if self.model == 'infinitetalk':
            if self.context_options is not None:
                raise ValueError('infinitetalk forbids WanVideoContextOptions (mutually exclusive with InfiniteTalk windowing)')
            if self.fps is not None and self.fps != 25:
                raise ValueError(f'infinitetalk native fps must be 25 (got {self.fps}); conform to target_master_fps afterward')
            if self.preset != 'default':
                raise ValueError(f"infinitetalk only accepts preset='default' (got {self.preset!r})")
        else:
            if self.fps is not None and self.fps not in (16, 24):
                raise ValueError(f'wan22_s2v native fps must be 16 or 24 (got {self.fps})')
            eff_preset = 'master_20step' if self.preset == 'default' else self.preset
            if eff_preset == 'draft_4step':
                if self.steps is not None and (not 4 <= self.steps <= 6):
                    raise ValueError(f'wan22_s2v draft_4step requires steps in 4..6 (got {self.steps})')
                if self.cfg is not None and self.cfg > 1.5:
                    raise ValueError(f'wan22_s2v draft_4step forbids cfg > 1.5 with distilled LoRA (got {self.cfg})')
            elif eff_preset == 'master_20step':
                if self.lora_strength is not None and self.lora_strength > 0:
                    raise ValueError('wan22_s2v master_20step must NOT attach distilled T2V LoRA (lora_strength must be None or 0)')
        return self
def _load_manifest(manifest: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(manifest, Mapping):
        data = dict(manifest)
    else:
        p = Path(manifest)
        if not p.is_file():
            raise FileNotFoundError(f'missing comfy-stack manifest: {p}')
        data = json.loads(p.read_text(encoding='utf-8'))
    if data.get('schema_version') != 'comfy-stack-manifest/v1':
        raise ValueError('unsupported manifest schema_version ' + f"{data.get('schema_version')!r}" + "; expected 'comfy-stack-manifest/v1'")
    if not isinstance(data.get('models'), list):
        raise ValueError('manifest.models must be a list')
    return data
def resolve_manifest_roles(manifest: Path | str | Mapping[str, Any], required_roles: Sequence[str], *, commercial_only: bool=True, allow_l2_conditional: bool=False) -> dict[str,
  dict[str, Any]]:
    _ = ((data := _load_manifest(manifest)), (by_role := {}))
    for entry in data['models']:
        rid = str(entry.get('role_id', '')).strip()
        if rid:
            by_role[rid] = entry
    _ = ((resolved := {}), (missing := [r for r in required_roles if r not in by_role]))
    if missing:
        raise ValueError(f"manifest missing required role_ids: {', '.join(missing)}")
    for rid in required_roles:
        _ = ((entry := by_role[rid]), (tier := str(entry.get('license_tier', 'L3_NON_COMMERCIAL_ONLY'))), (rel_path := str(entry.get('drive_rel_path', '')).strip()))
        if not rel_path:
            raise ValueError(f'manifest entry {rid!r} is missing drive_rel_path')
        if commercial_only:
            if tier == 'L3_NON_COMMERCIAL_ONLY':
                raise BackendError(f'role {rid!r} is L3_NON_COMMERCIAL_ONLY and blocked in commercial_only mode')
            if tier == 'L2_CONDITIONAL' and (not (allow_l2_conditional and bool(entry.get('l2_terms_verified', False)))):
                raise BackendError(f'role {rid!r} is L2_CONDITIONAL and requires allow_l2_conditional + l2_terms_verified=True')
        resolved[rid] = {'role_id': rid, 'drive_rel_path': rel_path, 'filename': Path(rel_path).name, 'license_tier': tier, 'sha256': str(entry.get('sha256', ''))}
    return resolved
def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {'class_type': class_type, 'inputs': inputs}
def build_talking_portrait_workflow(spec: TalkingPortraitSpec, manifest: Path | str | Mapping[str, Any], *, num_frames_override: int | None=None, audio_filename_override: str |
  None=None, allow_l2_conditional: bool=False) -> dict[str, Any]:
    _ = ((gpu_plan := select_gpu_precision(spec.cc_major, spec.vram_gb, spec.host_ram_gb)), (num_frames := int(num_frames_override if num_frames_override is not None else
      spec.num_frames or 81)))
    if (num_frames - 1) % 4 != 0:
        raise ValueError(f'num_frames {num_frames} must satisfy (N - 1) % 4 == 0')
    wav2vec_role = 'wav2vec2_zh_base' if spec.language in ('zh', 'auto') else 'wav2vec2_en_large'
    if spec.model == 'infinitetalk':
        _ = ((native_fps := 25), (eff_preset := 'default'), (roles := resolve_manifest_roles(manifest, [*INFINITETALK_REQUIRED_ROLES, wav2vec_role],
          commercial_only=spec.commercial_only, allow_l2_conditional=allow_l2_conditional)), (steps := (spec.steps or 6)), (cfg := (1.0 if spec.cfg is None else spec.cfg)), (
          shift := (7.0 if spec.shift is None else spec.shift)), (lora_strength := (1.0 if spec.lora_strength is None else spec.lora_strength)))
        graph = {'block_swap': _node('WanVideoBlockSwap', blocks_to_swap=gpu_plan.blocks_to_swap, offload_img_emb=False, offload_txt_emb=False), 'lora': _node(
          'WanVideoLoraSelect', lora=roles['infinitetalk_lightx2v_lora']['filename'], strength=lora_strength), 'multitalk_model': _node('MultiTalkModelLoader', model=roles[
          'infinitetalk_single_patch']['filename']), 'model': _node('WanVideoModelLoader', model=roles['infinitetalk_base_i2v_14b']['filename'],
          base_precision=gpu_plan.node_base_precision, quantization='fp8_e4m3fn_scaled', load_device='offload_device', attention_mode=gpu_plan.node_attention_mode,
          block_swap_args=['block_swap', 0], lora=['lora', 0], multitalk_model=['multitalk_model', 0]), 'vae': _node('WanVideoVAELoader', model_name=roles['wan21_vae']['filename']
          , precision='bf16' if gpu_plan.node_base_precision == 'bf16' else 'fp16'), 'text_encoder': _node('LoadWanVideoT5TextEncoder', model_name=roles['wan_shared_umt5_fp8'][
          'filename'], precision=gpu_plan.node_base_precision), 'clip_vision': _node('CLIPVisionLoader', clip_name=roles['wan_clip_vision_h']['filename']), 'wav2vec': _node(
          'DownloadAndLoadWav2VecModel', model=roles[wav2vec_role]['filename'], base_precision='fp16', load_device='main_device'), 'portrait': _node('LoadImage',
          image=spec.portrait_image.name), 'audio': _node('LoadAudio', audio=audio_filename_override or spec.audio_wav.name), 'audio_embeds': _node('MultiTalkWav2VecEmbeds',
          wav2vec_model=['wav2vec', 0], audio_1=['audio', 0], fps=native_fps, num_frames=num_frames), 'text_embeds': _node('WanVideoTextEncode', t5=['text_encoder', 0],
          positive_prompt=spec.prompt, negative_prompt=spec.negative_prompt), 'clip_embeds': _node('WanVideoClipVisionEncode', clip_vision=['clip_vision', 0], image_1=['portrait',
          0]), 'image_embeds': _node('WanVideoImageToVideoMultiTalk', vae=['vae', 0], start_image=['portrait', 0], clip_embeds=['clip_embeds', 0], width=spec.width,
          height=spec.height, frame_window_size=spec.frame_window_size, motion_frame=spec.motion_frame, colormatch=spec.colormatch), 'sampler': _node('WanVideoSampler', model=[
          'model', 0], image_embeds=['image_embeds', 0], text_embeds=['text_embeds', 0], multitalk_embeds=['audio_embeds', 0], steps=steps, cfg=cfg, shift=shift, seed=spec.seed),
          'decode': _node('WanVideoDecode', vae=['vae', 0], samples=['sampler', 0]), 'save': _node('VHS_VideoCombine', images=['decode', 0], frame_rate=native_fps,
          filename_prefix=f'reelforge/{spec.job_id}', format='video/h264-mp4', crf=15)}
    else:
        _ = ((native_fps := (spec.fps or 24)), (eff_preset := ('master_20step' if spec.preset == 'default' else spec.preset)))
        req_roles = [*WAN22_S2V_REQUIRED_ROLES, wav2vec_role]
        _ = (req_roles.append('wan22_t2v_lightx2v_lora') if eff_preset == 'draft_4step' else None, (roles := resolve_manifest_roles(manifest, req_roles,
          commercial_only=spec.commercial_only, allow_l2_conditional=allow_l2_conditional)))
        if eff_preset == 'draft_4step':
            _ = ((steps := (spec.steps or 4)), (cfg := (1.0 if spec.cfg is None else spec.cfg)), (shift := (6.0 if spec.shift is None else spec.shift)), (lora_strength := (0.8 if
              spec.lora_strength is None else spec.lora_strength)))
        else:
            _ = ((steps := (spec.steps or 20)), (cfg := (6.0 if spec.cfg is None else spec.cfg)), (shift := (8.0 if spec.shift is None else spec.shift)), (lora_strength := 0.0))
        graph = {'block_swap': _node('WanVideoBlockSwap', blocks_to_swap=gpu_plan.blocks_to_swap, offload_img_emb=False, offload_txt_emb=False), 'model': _node(
          'WanVideoModelLoader', model=roles['wan22_s2v_14b_dit']['filename'], base_precision=gpu_plan.node_base_precision, quantization='fp8_e4m3fn_scaled',
          load_device='offload_device', attention_mode=gpu_plan.node_attention_mode, block_swap_args=['block_swap', 0]), 'vae': _node('WanVideoVAELoader', model_name=roles[
          'wan21_vae']['filename'], precision=gpu_plan.node_base_precision), 'text_encoder': _node('LoadWanVideoT5TextEncoder', model_name=roles['wan_shared_umt5_fp8']['filename']
          , precision=gpu_plan.node_base_precision), 'audio_encoder': _node('AudioEncoderLoader', audio_encoder_name=roles[wav2vec_role]['filename']), 'portrait': _node(
          'LoadImage', image=spec.portrait_image.name), 'audio': _node('LoadAudio', audio=audio_filename_override or spec.audio_wav.name), 'audio_encode': _node(
          'AudioEncoderEncode', audio_encoder=['audio_encoder', 0], audio=['audio', 0]), 'text_embeds': _node('WanVideoTextEncode', t5=['text_encoder', 0],
          positive_prompt=spec.prompt, negative_prompt=spec.negative_prompt), 's2v_cond': _node('WanSoundImageToVideo', positive=['text_embeds', 0], vae=['vae', 0],
          audio_encoder_output=['audio_encode', 0], ref_image=['portrait', 0], width=spec.width, height=spec.height, length=num_frames, fps=native_fps), 'sampler': _node(
          'WanVideoSampler', model=['model', 0], image_embeds=['s2v_cond', 0], text_embeds=['text_embeds', 0], steps=steps, cfg=cfg, shift=shift, seed=spec.seed), 'decode': _node(
          'WanVideoDecode', vae=['vae', 0], samples=['sampler', 0]), 'save': _node('VHS_VideoCombine', images=['decode', 0], frame_rate=native_fps,
          filename_prefix=f'reelforge/{spec.job_id}', format='video/h264-mp4', crf=15)}
        if eff_preset == 'draft_4step':
            _ = (graph.__setitem__('lora', _node('WanVideoLoraSelect', lora=roles['wan22_t2v_lightx2v_lora']['filename'], strength=lora_strength)), graph['model']['inputs']
              .__setitem__('lora', ['lora', 0]))
    return {'schema': 'reelforge.talking_portrait.workflow.v1', 'job_id': spec.job_id, 'model': spec.model, 'preset': eff_preset, 'native_fps': native_fps, 'target_master_fps':
      spec.target_master_fps, 'num_frames': num_frames, 'gpu_plan': gpu_plan._asdict(), 'roles_resolved': roles, 'graph': graph}
def conform_fps_with_audio_remux(video_in: Path | str, lossless_wav_48k: Path | str, out_mp4: Path | str, *, target_fps: int=24, mode: Literal['fps', 'minterpolate']='fps', crf:
  int=16) -> dict[str, Any]:
    _ = ((vin := Path(video_in)), (aud := Path(lossless_wav_48k)), (out := Path(out_mp4)))
    if not vin.is_file():
        raise FileNotFoundError(f'missing source video {vin}')
    if not aud.is_file():
        raise FileNotFoundError(f'missing lossless 48 kHz audio {aud}')
    if target_fps <= 0:
        raise ValueError('target_fps must be positive')
    return (out.parent.mkdir(parents=True, exist_ok=True), (vf := (f'minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,format=yuv420p' if mode ==
      'minterpolate' else f'fps={target_fps},format=yuv420p')), run([tool('ffmpeg'), '-v', 'error', '-y', '-nostdin', '-i', str(vin), '-i', str(aud), '-map', '0:v:0', '-map',
      '1:a:0', '-vf', vf, '-c:v', 'libx264', '-preset', 'medium', '-crf', str(int(crf)), '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '256k', '-ar', '48000', '-ac', '2',
      '-shortest', '-movflags', '+faststart', str(out)], out=out), (info := probe(out)), {'out': str(out), 'sha256': sha256_file(out), 'target_fps': target_fps, 'mode': mode,
      'audio_offset_ms': 0.0, 'audio_sample_rate': int(info.get('sample_rate') or 48000), 'probe': info})[-1]
def plan_talking_portrait(spec: TalkingPortraitSpec, manifest: Path | str | Mapping[str, Any], out_dir: Path | str, *, allow_l2_conditional: bool=False) -> dict[str, Any]:
    return ((dest := Path(out_dir)), dest.mkdir(parents=True, exist_ok=True), (native_fps := (25 if spec.model == 'infinitetalk' else spec.fps or 24)), (
      pad_info := pad_audio_to_4n_plus_1(spec.audio_wav, dest / f'{spec.job_id}_48k_padded.wav', dest / f'{spec.job_id}_16k_mono.wav', fps=native_fps, head_pad_s=spec.head_pad_s,
      tail_pad_s=spec.tail_pad_s, max_frames=spec.max_frames)), (num_frames := (spec.num_frames if spec.num_frames is not None else pad_info['num_frames'])), (audio_node_name := (
      Path(pad_info['wav_16k_mono']).name if pad_info.get('wav_16k_mono') else Path(pad_info['wav_48k']).name)), (wf := build_talking_portrait_workflow(spec, manifest,
      num_frames_override=num_frames, audio_filename_override=audio_node_name, allow_l2_conditional=allow_l2_conditional)), (wf_path := (dest / f'{spec.job_id}_workflow_api.json')
      ), atomic_write_json(wf_path, wf['graph']), (plan_path := (dest / f'{spec.job_id}_plan.json')), (payload := {'status': 'HOLD', 'job_id': spec.job_id, 'model': wf['model'],
      'preset': wf['preset'], 'native_fps': wf['native_fps'], 'target_master_fps': wf['target_master_fps'], 'num_frames': num_frames, 'gpu_plan': wf['gpu_plan'], 'audio_pad':
      pad_info, 'workflow_path': str(wf_path), 'roles_resolved': wf['roles_resolved']}), atomic_write_json(plan_path, payload), payload)[-1]
def submit_talking_portrait(spec: TalkingPortraitSpec, manifest: Path | str | Mapping[str, Any], out_dir: Path | str, *, url: str | None=None, token: str | None=None,
  allow_l2_conditional: bool=False) -> dict[str, Any]:
    remote = ComfyRemoteBackend(Path(out_dir), url=url, token=token)
    if not remote.url:
        raise BackendError('no ComfyUI URL is set; pass --url or set REELFORGE_COMFY_URL')
    if is_local(remote.url) and local_gpu_disabled():
        raise BackendError('local ComfyUI blocked because local GPU is disabled (REELFORGE_DISABLE_LOCAL_GPU)')
    if not spec.portrait_image.is_file():
        raise FileNotFoundError(f'missing portrait image {spec.portrait_image}')
    _ = ((plan := plan_talking_portrait(spec, manifest, out_dir, allow_l2_conditional=allow_l2_conditional)), (audio_to_upload := Path(plan['audio_pad']['wav_16k_mono'] or plan[
      'audio_pad']['wav_48k'])), remote._upload(spec.portrait_image, spec.portrait_image.name), remote._upload(audio_to_upload, audio_to_upload.name), (wf_graph := json.loads(
      Path(plan['workflow_path']).read_text(encoding='utf-8'))), (payload_bytes := json.dumps({'prompt': wf_graph, 'client_id': f'reelforge-{spec.job_id}'}).encode('utf-8')), (
      resp := remote._json('/prompt', payload_bytes)))
    if resp.get('error') or resp.get('node_errors'):
        raise BackendError(f"ComfyUI /prompt rejected workflow: {resp.get('error') or resp.get('node_errors')}")
    prompt_id = str(resp.get('prompt_id', ''))
    if not prompt_id:
        raise BackendError(f'ComfyUI server did not return prompt_id: {resp}')
    return {**plan, 'status': 'submitted', 'prompt_id': prompt_id, 'server_url': remote.url, 'uploaded_inputs': [spec.portrait_image.name, audio_to_upload.name]}
def _talking_portrait_main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge talking-portrait', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), (sub := ap.add_subparsers(
      dest='cmd', required=True)))
    for name in ('plan', 'submit'):
        _ = ((p := sub.add_parser(name)), p.add_argument('spec', type=Path), p.add_argument('--manifest', type=Path, required=True), p.add_argument('--out', type=Path,
          default=Path('out/talking_portrait')), p.add_argument('--allow-l2-conditional', action='store_true'), p.add_argument('--url', default=None) if name == 'submit' else
          None)
    a = ap.parse_args(argv)
    try:
        spec = TalkingPortraitSpec.model_validate_json(a.spec.read_bytes())
        if a.cmd == 'plan':
            res = plan_talking_portrait(spec, a.manifest, a.out, allow_l2_conditional=a.allow_l2_conditional)
        else:
            res = submit_talking_portrait(spec, a.manifest, a.out, url=a.url, allow_l2_conditional=a.allow_l2_conditional)
    except (ValueError, OSError, BackendError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(res, ensure_ascii=False, indent=1)), 0)[-1]
BlenderMode, BlenderStagePipeline, _ALLOWED_IMPORTS, _BANNED_CALLS, _LOOPBACK_HOSTS = (Literal['dry_run_bundle', 'colab_gpu', 'local_cpu', 'blender_mcp'], Literal[
  'product_cinema', 'cinematic_city', 'spatial_room', 'character_turnaround', 'custom_glb'], frozenset({'__future__', 'argparse', 'bmesh', 'bpy', 'colorsys', 'itertools', 'json',
  'math', 'mathutils', 'pathlib', 'random', 'sys'}), frozenset({'eval', 'exec', 'compile', '__import__', 'getattr', 'setattr', 'delattr', 'globals', 'locals', 'vars', 'open',
  'system', 'popen', 'Popen', 'check_output', 'check_call', 'remove', 'unlink', 'rmdir', 'rmtree', 'read_text', 'read_bytes', 'write_text', 'write_bytes'}), frozenset({
  '127.0.0.1', 'localhost', '::1'}))
class BlenderRenderPolicy(Strict):
    engine: Literal['CYCLES', 'BLENDER_EEVEE_NEXT'] = 'CYCLES'
    samples: int = Field(default=128, ge=8, le=512)
    use_denoising: bool = True
    pixel_filter_type: Literal['BLACKMAN_HARRIS', 'GAUSSIAN', 'BOX'] = 'BLACKMAN_HARRIS'
    filter_width: float = Field(default=1.0, ge=0.5, le=2.5)
    view_transform: Literal['Khronos PBR Neutral', 'AgX', 'Filmic'] = 'Khronos PBR Neutral'
    exposure: float = Field(default=0.0, ge=-4.0, le=4.0)
    allow_light_pack_anti_clip: bool = True
class BlenderStageSpec(Strict):
    stage_id: str = Field(pattern=SAFE_ID)
    pipeline: BlenderStagePipeline = 'product_cinema'
    mode: BlenderMode = 'dry_run_bundle'
    width: int = Field(default=1080, ge=64, le=4096)
    height: int = Field(default=1920, ge=64, le=4096)
    fps: int = Field(default=24, ge=1, le=120)
    frames: int = Field(default=76, ge=1, le=2400)
    render_policy: BlenderRenderPolicy = Field(default_factory=BlenderRenderPolicy)
    model_glb: Path | None = None
    mcp_host: str = '127.0.0.1'
    mcp_port: int = Field(default=9876, ge=1024, le=65535)
def validate_blender_script_ast(source: str) -> list[str]:
    violations = []
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f'SYNTAX_ERROR: {e}']
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                _ = ((root_mod := alias.name.split('.', 1)[0]), violations.append(f'DISALLOWED_IMPORT: {alias.name}') if root_mod not in _ALLOWED_IMPORTS else None)
        elif isinstance(node, ast.ImportFrom):
            _ = ((root_mod := (node.module or '').split('.', 1)[0]), violations.append(f'DISALLOWED_IMPORT_FROM: {node.module}') if root_mod not in _ALLOWED_IMPORTS else None)
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _BANNED_CALLS:
                violations.append(f'BANNED_CALL: {fn.id}()')
            else:
                _ = violations.append(f'BANNED_ATTR_CALL: .{fn.attr}()') if isinstance(fn, ast.Attribute) and fn.attr in _BANNED_CALLS else None
    return violations
def _build_stage_script(spec: BlenderStageSpec, *, force_cpu: bool=False) -> str:
    _ = ((pol := spec.render_policy), (cfg := {'stage_id': spec.stage_id, 'pipeline': spec.pipeline, 'width': spec.width, 'height': spec.height, 'fps': spec.fps, 'frames':
      spec.frames, 'engine': pol.engine, 'samples': pol.samples, 'use_denoising': pol.use_denoising, 'pixel_filter_type': pol.pixel_filter_type, 'filter_width': pol.filter_width,
      'view_transform': pol.view_transform, 'exposure': pol.exposure, 'allow_light_pack_anti_clip': pol.allow_light_pack_anti_clip, 'force_cpu': bool(force_cpu), 'model_glb': str(
      spec.model_glb) if spec.model_glb else ''}), (cfg_json := json.dumps(cfg, ensure_ascii=False, sort_keys=True)))
    src = f'"""Auto-generated ReelForge Blender Stage script ({spec.stage_id}' + f' / {spec.pipeline}' + (
      ').\nRun headless:\n    blender -b --factory-startup --python-exit-code 1 -P scene.py' ' -- --out render.mp4\n"""\nfrom __future__ import annotations\nimport argparse\nimpo'
      'rt json\nimport math\nimport sys\nfrom pathlib import Path\nimport bpy\nCONFIG = ') + f'{cfg_json}' + (
      '\ndef _apply_view_transform(sc: bpy.types.Scene, preferred: str) -> str:\n    for ca' 'nd in (preferred, "Khronos PBR Neutral", "AgX", "Filmic", "Standard"):\n        try:'
      '\n            sc.view_settings.view_transform = cand\n            return cand\n     ' '   except Exception:\n            continue\n    return "Standard"\ndef _configure_re'
      'nder(sc: bpy.types.Scene, out_path: str) -> None:\n    sc.render.engine = str(CONFIG' '["engine"])\n    sc.render.resolution_x = int(CONFIG["width"])\n    sc.render.resolu'
      'tion_y = int(CONFIG["height"])\n    sc.render.resolution_percentage = 100\n    sc.re' 'nder.fps = int(CONFIG["fps"])\n    sc.frame_start = 1\n    sc.frame_end = int(CONFIG'
      '["frames"])\n    sc.render.filepath = out_path\n    sc.render.image_settings.file_fo' 'rmat = "FFMPEG"\n    sc.render.ffmpeg.format = "MPEG4"\n    sc.render.ffmpeg.codec ='
      ' "H264"\n    sc.render.ffmpeg.constant_rate_factor = "HIGH"\n    _apply_view_transfo' 'rm(sc, str(CONFIG["view_transform"]))\n    sc.view_settings.exposure = float(CONFIG['
      '"exposure"])\n    if sc.render.engine == "CYCLES":\n        sc.cycles.samples = int(' 'CONFIG["samples"])\n        sc.cycles.use_denoising = bool(CONFIG["use_denoising"])'
      '\n        sc.cycles.use_adaptive_sampling = True\n        sc.cycles.adaptive_thresho' 'ld = 0.010\n        sc.cycles.pixel_filter_type = str(CONFIG["pixel_filter_type"])\n'
      '        sc.cycles.filter_width = float(CONFIG["filter_width"])\n        if CONFIG.ge' 't("force_cpu", False):\n            sc.cycles.device = "CPU"\n        else:\n       '
      '     enabled_gpu = False\n            try:\n                prefs = bpy.context.pref' 'erences.addons["cycles"].preferences\n                for backend in ("OPTIX", "CUDA'
      '"):\n                    try:\n                        prefs.compute_device_type = b' 'ackend\n                        prefs.get_devices()\n                        if any('
      'd.type != "CPU" for d in prefs.devices):\n                            for d in prefs' '.devices:\n                                d.use = (d.type != "CPU")\n              '
      '              sc.cycles.device = "GPU"\n                            enabled_gpu = Tr' 'ue\n                            break\n                    except Exception:\n      '
      '                  continue\n            except Exception:\n                pass\n   ' '         if not enabled_gpu:\n                sc.cycles.device = "CPU"\ndef _add_are'
      'a_light(name: str, loc: tuple[float, float, float], energy: float, size: float, colo' 'r: tuple[float, float, float]):\n    ld = bpy.data.lights.new(name=name, type="AREA"'
      ')\n    ld.energy = energy\n    ld.size = size\n    ld.color = color\n    obj = bpy.d' 'ata.objects.new(name=name, object_data=ld)\n    bpy.context.scene.collection.objects'
      '.link(obj)\n    obj.location = loc\n    return obj\ndef build(out_path: str, render:' ' bool = False) -> dict:\n    bpy.ops.wm.read_factory_settings(use_empty=True)\n    s'
      'c = bpy.context.scene\n    _configure_render(sc, out_path)\n    # Dark studio obsidi' 'an floor + sculpted hero mesh (or custom GLB)\n    bpy.ops.mesh.primitive_plane_add('
      'size=3.0, location=(0.0, 0.0, 0.0))\n    floor = bpy.context.active_object\n    floo' 'r.name = "StudioFloor"\n    if CONFIG.get("model_glb") and Path(str(CONFIG["model_gl'
      'b"])).is_file():\n        bpy.ops.import_scene.gltf(filepath=str(CONFIG["model_glb"]' '))\n        hero = bpy.context.selected_objects[0] if bpy.context.selected_objects e'
      'lse floor\n    else:\n        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.' '0, 0.0, 0.065))\n        hero = bpy.context.active_object\n        hero.name = "Hero'
      'Product"\n        hero.scale = (0.045, 0.022, 0.065)\n    key_energy = 38.0 if CONFI' 'G.get("allow_light_pack_anti_clip", True) else 52.0\n    _add_area_light("KeySoftbox'
      '", (0.55, -0.60, 0.45), key_energy, 0.42, (1.0, 0.94, 0.86))\n    _add_area_light("F' 'illSoftbox", (-0.65, -0.40, 0.36), 10.0, 0.65, (0.82, 0.90, 1.0))\n    _add_area_lig'
      'ht("RimWarm", (-0.10, 0.68, 0.44), 28.0, 0.28, (1.0, 0.84, 0.58))\n    cam_data = bp' 'y.data.cameras.new("StageCam")\n    cam_data.lens = 72.0\n    cam_obj = bpy.data.obj'
      'ects.new("StageCam", cam_data)\n    sc.collection.objects.link(cam_obj)\n    sc.came' 'ra = cam_obj\n    con = cam_obj.constraints.new(type="TRACK_TO")\n    con.target = h'
      'ero\n    con.track_axis = "TRACK_NEGATIVE_Z"\n    con.up_axis = "UP_Y"\n    frames =' ' int(CONFIG["frames"])\n    for f in (1, frames // 2, frames):\n        u = (f - 1) '
      '/ float(max(1, frames - 1))\n        ang = -0.35 + 0.70 * u\n        rad = 0.46 - 0.' '08 * u\n        cam_obj.location = (rad * math.sin(ang), -rad * math.cos(ang), 0.13 '
      '+ 0.03 * u)\n        cam_obj.keyframe_insert(data_path="location", frame=f)\n    if ' 'render:\n        Path(out_path).parent.mkdir(parents=True, exist_ok=True)\n        b'
      'py.ops.render.render(animation=True)\n    return {"stage_id": CONFIG["stage_id"], "f' 'rames": frames, "device": sc.cycles.device if sc.render.engine == "CYCLES" else "EEV'
      'EE"}\nif __name__ == "__main__":\n    argv = sys.argv[sys.argv.index("--") + 1:] if ' '"--" in sys.argv else []\n    ap = argparse.ArgumentParser()\n    ap.add_argument("-'
      '-out", default=f"{CONFIG[\'stage_id\']}.mp4")\n    ap.add_argument("--render", action='
      '"store_true")\n    a = ap.parse_args(argv)\n    print(json.dumps(build(a.out, render' '=a.render)))\n')
    errs = validate_blender_script_ast(src)
    if errs:
        raise RuntimeError(f'generated Blender stage script failed AST check: {errs}')
    return src
def _mcp_call(host: str, port: int, method: str, params: dict[str, Any] | None=None, timeout_s: float=5.0) -> dict[str, Any]:
    if host.strip().lower() not in _LOOPBACK_HOSTS:
        raise ValueError(f'blender_mcp refuses non-loopback host {host!r}; only 127.0.0.1 / localhost is permitted')
    payload = json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params or {}}).encode('utf-8') + b'\n'
    with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
        _ = (sock.settimeout(timeout_s), sock.sendall(payload), (chunks := []))
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b'\n' in data:
                break
    raw = b''.join(chunks).decode('utf-8', errors='replace').strip()
    if not raw:
        raise RuntimeError('blender_mcp server returned empty response')
    return json.loads(raw.splitlines()[0])
def compile_blender_stage(spec: BlenderStageSpec, out_dir: Path) -> dict[str, Any]:
    _ = ((out := Path(out_dir)), out.mkdir(parents=True, exist_ok=True), (force_cpu := (spec.mode == 'local_cpu' or (spec.mode != 'colab_gpu' and local_gpu_disabled()))), (
      scene_src := _build_stage_script(spec, force_cpu=force_cpu)), (scene_bytes := scene_src.encode('utf-8')), (scene_path := (out / 'scene.py')), scene_path.write_bytes(
      scene_bytes), (job_obj := {'schema': 'reelforge.blender_stage.job.v1', 'status': 'HOLD', 'approve_spend': False, 'spec': spec.model_dump(mode='json'), 'force_cpu':
      force_cpu, 'scene_py': str(scene_path), 'scene_sha256': hashlib.sha256(scene_bytes).hexdigest()}), (job_path := (out / 'job.json')), job_path.write_text(json.dumps(job_obj,
      ensure_ascii=False, indent=2) + '\n', encoding='utf-8'), (files := [{'file': 'scene.py', 'sha256': job_obj['scene_sha256']}, {'file': 'job.json', 'sha256': hashlib.sha256(
      job_path.read_bytes()).hexdigest()}]))
    if spec.mode == 'colab_gpu':
        _ = ((nb := {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'accelerator': 'GPU'},
          'cells': [{'cell_type': 'markdown', 'metadata': {}, 'source': [f'# ReelForge Blender Stage `{spec.stage_id}' + '` (Colab GPU, HOLD)\n\n- Filter: `' +
          f'{spec.render_policy.pixel_filter_type}` width `' + f'{spec.render_policy.filter_width}`\n- View Transform: `' + f'{spec.render_policy.view_transform}`\n']}, {
          'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': ['!nvidia-smi\n',
          '!blender -b --factory-startup --python-exit-code 1 -P scene.py -- --out /content/' + f'{spec.stage_id}.mp4 --render\n',
          '# Always stop Colab GPU runtime immediately after download:\n', '# from google.colab import runtime; runtime.unassign()\n']}]}), (nb_path := (
          out / f'{spec.stage_id}_colab.ipynb')), (nb_bytes := (json.dumps(nb, ensure_ascii=False, indent=2) + '\n').encode('utf-8')), nb_path.write_bytes(nb_bytes), files.append(
          {'file': nb_path.name, 'sha256': hashlib.sha256(nb_bytes).hexdigest()}))
    return ((manifest := {'schema': 'reelforge.blender_stage.manifest.v1', 'status': 'HOLD', 'approve_spend': False, 'stage_id': spec.stage_id, 'mode': spec.mode, 'force_cpu':
      force_cpu, 'ast_valid': True, 'render_policy': spec.render_policy.model_dump(mode='json'), 'files': files}), (out / 'stage_manifest.json').write_text(json.dumps(manifest,
      ensure_ascii=False, indent=2) + '\n', encoding='utf-8'), manifest)[-1]
def run_blender_stage(spec: BlenderStageSpec, out_dir: Path, *, approve_spend: bool=False) -> dict[str, Any]:
    manifest = compile_blender_stage(spec, out_dir)
    if spec.mode == 'dry_run_bundle':
        return manifest
    if spec.mode == 'colab_gpu':
        return {**manifest, 'execution': 'PACKAGED_FOR_COLAB_HOLD', 'approve_spend': bool(approve_spend)}
    if spec.mode == 'blender_mcp':
        scene_src = (Path(out_dir) / 'scene.py').read_text(encoding='utf-8')
        if (errs := validate_blender_script_ast(scene_src)):
            raise ValueError(f'blender_mcp refused unsafe script: {errs}')
        return ((info := _mcp_call(spec.mcp_host, spec.mcp_port, 'get_scene_info', {})), {**manifest, 'execution': 'BLENDER_MCP_CONNECTED', 'mcp_response': info})[-1]
    if spec.mode == 'local_cpu':
        blender_bin = shutil.which('blender')
        if not blender_bin:
            return {**manifest, 'execution': 'BLENDER_NOT_INSTALLED', 'note': "Install headless Blender or use mode='colab_gpu'"}
        return ((out_mp4 := (Path(out_dir) / f'{spec.stage_id}.mp4')), (cmd := [blender_bin, '-b', '--factory-startup', '--python-exit-code', '1', '-P', str(Path(out_dir)
          / 'scene.py'), '--', '--out', str(out_mp4), '--render']), (proc := subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)), {**manifest,
          'execution': 'LOCAL_CPU_DONE' if proc.returncode == 0 else 'LOCAL_CPU_FAILED', 'returncode': proc.returncode, 'output': str(out_mp4)})[-1]
    raise ValueError(f'unknown mode: {spec.mode!r}')
def _blender_stage_main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge blender-stage', description='Native Blender-in-the-Loop + Blender MCP 4-mode bridge.')), ap.add_argument('spec', type=Path,
      help='path to BlenderStageSpec JSON'), ap.add_argument('--out', type=Path, required=True, help='output directory for stage bundle'), ap.add_argument('--mode', choices=(
      'dry_run_bundle', 'colab_gpu', 'local_cpu', 'blender_mcp'), default=None), ap.add_argument('--json', action='store_true', dest='as_json', help='emit JSON output'), (
      args := ap.parse_args(argv)))
    try:
        raw = json.loads(args.spec.read_text(encoding='utf-8'))
        if args.mode:
            raw['mode'] = args.mode
        return ((spec := BlenderStageSpec.model_validate(raw)), (res := run_blender_stage(spec, args.out)), print(json.dumps(res, ensure_ascii=False, indent=2)), 0)[-1]
    except (ValueError, OSError, RuntimeError, json.JSONDecodeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
CloudTarget = Literal['colab', 'flow']
_ASPECT_DIMS: dict[str, tuple[int, int]] = {'9:16': (1080, 1920), '16:9': (1920, 1080), '1:1': (1080, 1080)}
def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
def _style_blender_body(bench: StyleBenchmark) -> str:
    sid = bench.style_id
    if sid == 'anime_cinematic_cm':
        return ('    # Stepped anime cel shader + backlit golden Tyndall sunbeam\n    world = bpy.dat'
          'a.worlds.new("AnimeSkyWorld")\n    sc.world = world\n    world.use_nodes = True\n   '
          ' nt = world.node_tree\n    bg = nt.nodes.get("Background")\n    if bg is not None:\n'
          '        bg.inputs["Color"].default_value = (0.14, 0.28, 0.58, 1.0)\n        bg.input'
          's["Strength"].default_value = 0.85\n    bpy.ops.mesh.primitive_plane_add(size=3.0, l'
          'ocation=(0.0, 0.0, 0.0))\n    desk = bpy.context.active_object\n    desk.name = "Sun'
          'litTable"\n    desk.data.materials.append(_make_cel_material("WarmWoodCel", (0.58, 0'
          '.36, 0.22), (0.28, 0.16, 0.12)))\n    bpy.ops.mesh.primitive_cylinder_add(vertices=4'
          '8, radius=0.042, depth=0.145, location=(0.0, 0.0, 0.073))\n    glass = bpy.context.a'
          'ctive_object\n    glass.name = "HeroGlass"\n    glass.data.materials.append(_make_gl'
          'ass_material("CrystalGlass", ior=1.48, roughness=0.04, tint=(0.94, 0.98, 1.0)))\n   '
          ' # Golden sunset Tyndall rim + cool cerulean sky fill\n    _add_area_light("SunsetRi'
          'm", (0.55, 0.72, 0.42), 65.0, 0.28, (0.0, 0.0, 0.075), color=(1.0, 0.72, 0.36))\n   '
          ' _add_area_light("SkyFill", (-0.65, -0.45, 0.55), 14.0, 0.80, (0.0, 0.0, 0.075), col'
          'or=(0.55, 0.76, 1.0))\n    _add_volumetric_beam("TyndallShaft", location=(0.18, 0.18' ', 0.20), scale=(0.45, 0.45, 0.45), density=0.045)\n    hero = glass')
    if sid == 'hd2d_pixel_diorama':
        return ('    # HD-2D miniature diorama stage with shallow tilt-shift DOF + warm volumetric li'
          'ght + pixel quantize compositor\n    world = bpy.data.worlds.new("DioramaTwilight")'
          '\n    sc.world = world\n    world.use_nodes = True\n    bg = world.node_tree.nodes.g'
          'et("Background")\n    if bg is not None:\n        bg.inputs["Color"].default_value ='
          ' (0.04, 0.05, 0.10, 1.0)\n        bg.inputs["Strength"].default_value = 0.65\n    bp'
          'y.ops.mesh.primitive_plane_add(size=2.4, location=(0.0, 0.0, 0.0))\n    stage = bpy.'
          'context.active_object\n    stage.name = "DioramaStage"\n    stage.data.materials.app'
          'end(_make_pbr_material("TimberPlanks", (0.34, 0.21, 0.13), roughness=0.62))\n    bpy'
          '.ops.mesh.primitive_cube_add(size=0.09, location=(-0.12, 0.06, 0.045))\n    prop_a ='
          ' bpy.context.active_object\n    prop_a.name = "MiniatureCrate"\n    prop_a.data.mate'
          'rials.append(_make_pbr_material("AgedCedar", (0.48, 0.28, 0.14), roughness=0.58))\n '
          '   bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.040, depth=0.135, locat'
          'ion=(0.02, 0.0, 0.068))\n    hero = bpy.context.active_object\n    hero.name = "Dior'
          'amaHeroGlass"\n    hero.data.materials.append(_make_glass_material("DioramaGlass", i'
          'or=1.46, roughness=0.05, tint=(0.98, 0.94, 0.86)))\n    _add_area_light("LanternWarm'
          'Key", (0.42, -0.35, 0.36), 42.0, 0.22, (0.0, 0.0, 0.065), color=(1.0, 0.68, 0.30))\n'
          '    _add_area_light("IndigoRim", (-0.55, 0.45, 0.42), 16.0, 0.55, (0.0, 0.0, 0.065),'
          ' color=(0.35, 0.52, 0.96))\n    _add_volumetric_beam("DioramaGodRays", location=(0.0'
          ', 0.0, 0.18), scale=(0.55, 0.55, 0.40), density=0.06)\n    _enable_pixel_compositor(' 'sc, pixel_scale=4)')
    if sid == 'hyper_asmr_bev_food':
        return ('    # High-contrast macro liquid & refractive crystal ice caustics stage\n    world '
          '= bpy.data.worlds.new("MacroDarkWorld")\n    sc.world = world\n    world.use_nodes ='
          ' True\n    bg = world.node_tree.nodes.get("Background")\n    if bg is not None:\n   '
          '     bg.inputs["Color"].default_value = (0.025, 0.022, 0.020, 1.0)\n        bg.input'
          's["Strength"].default_value = 0.40\n    bpy.ops.mesh.primitive_plane_add(size=2.0, l'
          'ocation=(0.0, 0.0, 0.0))\n    table = bpy.context.active_object\n    table.name = "D'
          'arkSlate"\n    table.data.materials.append(_make_pbr_material("WetSlate", (0.08, 0.0'
          '8, 0.09), roughness=0.18, metallic=0.05))\n    bpy.ops.mesh.primitive_cylinder_add(v'
          'ertices=64, radius=0.044, depth=0.150, location=(0.0, 0.0, 0.075))\n    hero = bpy.c'
          'ontext.active_object\n    hero.name = "CausticGlass"\n    hero.data.materials.append'
          '(_make_glass_material("RefractiveGlass", ior=1.50, roughness=0.02, tint=(0.97, 0.99,'
          ' 1.0)))\n    for k, loc in enumerate([(0.0, 0.0, 0.045), (0.014, -0.010, 0.082), (-0'
          '.012, 0.011, 0.110)]):\n        bpy.ops.mesh.primitive_cube_add(size=0.026, location'
          '=loc)\n        ice = bpy.context.active_object\n        ice.name = f"CrystalIce_{k}"'
          '\n        ice.rotation_euler = (0.3 * k, 0.45 * k, 0.25 * k)\n        ice.data.mater'
          'ials.append(_make_glass_material(f"IceMat_{k}", ior=1.31, roughness=0.06, tint=(0.92'
          ', 0.97, 1.0)))\n    _add_area_light("CausticBackKey", (0.38, 0.58, 0.34), 72.0, 0.20'
          ', (0.0, 0.0, 0.075), color=(1.0, 0.88, 0.72))\n    _add_area_light("EdgeRimLeft", (-' '0.52, -0.22, 0.28), 24.0, 0.18, (0.0, 0.0, 0.075), color=(0.86, 0.94, 1.0))')
    return ('    # Dark-luxury / commercial PBR Cycles GPU stage with sculpted key-fill-rim & vol'
      'umetric depth\n    world = bpy.data.worlds.new("StudioCinemaWorld")\n    sc.world = ' 'world\n    world.use_nodes = True\n    bg = world.node_tree.nodes.get("Background")'
      '\n    if bg is not None:\n        bg.inputs["Color"].default_value = (0.02, 0.022, 0' '.028, 1.0)\n        bg.inputs["Strength"].default_value = 0.45\n    bpy.ops.mesh.pri'
      'mitive_plane_add(size=3.2, location=(0.0, 0.0, 0.0))\n    floor = bpy.context.active' '_object\n    floor.name = "ObsidianPedestal"\n    floor.data.materials.append(_make_'
      'pbr_material("MatteStone", (0.07, 0.075, 0.085), roughness=0.26, metallic=0.08))\n  ' '  bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.065))\n    hero = '
      'bpy.context.active_object\n    hero.name = "HeroSubject"\n    hero.scale = (0.045, 0' '.022, 0.065)\n    hero.data.materials.append(_make_pbr_material("HeroFinish", (0.86,'
      ' 0.38, 0.16), roughness=0.22, metallic=0.10))\n    _add_area_light("SculptKey", (0.5' '2, -0.58, 0.46), 48.0, 0.36, (0.0, 0.0, 0.065), color=(1.0, 0.92, 0.82))\n    _add_a'
      'rea_light("CoolFill", (-0.65, -0.38, 0.35), 11.0, 0.65, (0.0, 0.0, 0.065), color=(0.' '76, 0.86, 1.0))\n    _add_area_light("GoldRim", (-0.12, 0.68, 0.42), 34.0, 0.24, (0.'
      '0, 0.0, 0.065), color=(1.0, 0.82, 0.56))\n    _add_volumetric_beam("StudioRimHaze", ' 'location=(0.0, 0.10, 0.16), scale=(0.65, 0.65, 0.45), density=0.025)')
def compile_colab_blender_script(bench: StyleBenchmark, *, width: int=1080, height: int=1920, fps: int=24, frames: int=96, samples: int=128, sharpen: float=0.15) -> str:
    _ = ((cfg := {'style_id': bench.style_id, 'width': width, 'height': height, 'fps': fps, 'frames': frames, 'samples': max(128, int(samples)), 'filter_width': 1.0, 'sharpen':
      max(0.0, min(0.35, float(sharpen))), 'dof_fstop': 1.4 if bench.style_id == 'hd2d_pixel_diorama' else 2.2, 'lens_mm': 75.0 if bench.style_id in ('luxury_editorial',
      'hyper_asmr_bev_food') else 55.0}), (cfg_json := json.dumps(cfg, ensure_ascii=False, sort_keys=True)), (body := _style_blender_body(bench)))
    src = '"""Auto-generated ReelForge Cloud Cycles GPU Blender 4.x script for style `' + f'{bench.style_id}' + (
      '`.\nRun on Colab GPU (T4 / L4 / A100):\n    blender -b --factory-startup --python-ex' 'it-code 1 -P render_'
      ) + f'{bench.style_id}_cycles.py -- --out /content/out/{bench.style_id}' + ('.mp4\n"""\nfrom __future__ import annotations\nimport argparse\nimport json\nimport '
      'math\nimport sys\nfrom pathlib import Path\nimport bpy\nCONFIG = ') + f'{cfg_json}' + (
      '\ndef _parse_args() -> argparse.Namespace:\n    argv = sys.argv[sys.argv.index("--")' ' + 1:] if "--" in sys.argv else []\n    ap = argparse.ArgumentParser()\n    ap.add_a'
      'rgument("--out", default=f"{CONFIG[\'style_id\']}_cycles_gpu.mp4")\n    ap.add_argumen'
      't("--samples", type=int, default=int(CONFIG["samples"]))\n    ap.add_argument("--fra' 'mes", type=int, default=int(CONFIG["frames"]))\n    ap.add_argument("--sharpen", typ'
      'e=float, default=float(CONFIG["sharpen"]), help="restrained compositor detail sharpe' 'n [0.0, 0.35]")\n    return ap.parse_args(argv)\ndef _enable_cycles_gpu(sc: bpy.type'
      's.Scene, samples: int) -> None:\n    sc.render.engine = "CYCLES"\n    sc.cycles.samp' 'les = max(128, int(samples))\n    sc.cycles.use_denoising = True\n    sc.cycles.use_'
      'adaptive_sampling = True\n    sc.cycles.adaptive_threshold = 0.015\n    sc.cycles.pi' 'xel_filter_type = "BLACKMAN_HARRIS"\n    sc.cycles.filter_width = float(CONFIG.get("'
      'filter_width", 1.0))\n    sc.cycles.max_bounces = 8\n    sc.cycles.transmission_boun' 'ces = 8\n    sc.view_settings.view_transform = "AgX"\n    try:\n        prefs = bpy.'
      'context.preferences.addons["cycles"].preferences\n        for backend in ("OPTIX", "' 'CUDA"):\n            try:\n                prefs.compute_device_type = backend\n    '
      '            prefs.get_devices()\n                if any(d.type != "CPU" for d in pre' 'fs.devices):\n                    for d in prefs.devices:\n                        d'
      '.use = (d.type != "CPU")\n                    sc.cycles.device = "GPU"\n            ' '        return\n            except Exception:\n                continue\n    except '
      'Exception:\n        pass\n    sc.cycles.device = "CPU"\ndef _make_pbr_material(name:' ' str, rgb: tuple[float, float, float], roughness: float = 0.3, metallic: float = 0.0'
      '):\n    mat = bpy.data.materials.new(name=name)\n    mat.use_nodes = True\n    bsdf ' '= mat.node_tree.nodes.get("Principled BSDF")\n    if bsdf is not None:\n        bsdf'
      '.inputs["Base Color"].default_value = (*rgb, 1.0)\n        bsdf.inputs["Roughness"].' 'default_value = roughness\n        bsdf.inputs["Metallic"].default_value = metallic'
      '\n    return mat\ndef _make_glass_material(name: str, ior: float = 1.48, roughness: ' 'float = 0.03, tint: tuple[float, float, float] = (0.96, 0.99, 1.0)):\n    mat = bpy.'
      'data.materials.new(name=name)\n    mat.use_nodes = True\n    bsdf = mat.node_tree.no' 'des.get("Principled BSDF")\n    if bsdf is not None:\n        bsdf.inputs["Base Colo'
      'r"].default_value = (*tint, 1.0)\n        bsdf.inputs["Roughness"].default_value = r' 'oughness\n        bsdf.inputs["IOR"].default_value = ior\n        if "Transmission W'
      'eight" in bsdf.inputs:\n            bsdf.inputs["Transmission Weight"].default_value' ' = 0.96\n    return mat\ndef _make_cel_material(name: str, lit_rgb: tuple[float, flo'
      'at, float], shadow_rgb: tuple[float, float, float]):\n    mat = bpy.data.materials.n' 'ew(name=name)\n    mat.use_nodes = True\n    nt = mat.node_tree\n    nt.nodes.clear('
      ')\n    out = nt.nodes.new("ShaderNodeOutputMaterial")\n    diff = nt.nodes.new("Shad' 'erNodeBsdfDiffuse")\n    diff.inputs["Color"].default_value = (*lit_rgb, 1.0)\n    s'
      '2rgb = nt.nodes.new("ShaderNodeShaderToRGB")\n    ramp = nt.nodes.new("ShaderNodeVal' 'ToRGB")\n    ramp.color_ramp.interpolation = "CONSTANT"\n    ramp.color_ramp.element'
      's[0].position = 0.0\n    ramp.color_ramp.elements[0].color = (*shadow_rgb, 1.0)\n   ' ' ramp.color_ramp.elements[1].position = 0.38\n    ramp.color_ramp.elements[1].color '
      '= (*lit_rgb, 1.0)\n    nt.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])\n ' '   nt.links.new(s2rgb.outputs["Color"], ramp.inputs["Fac"])\n    nt.links.new(ramp.o'
      'utputs["Color"], out.inputs["Surface"])\n    return mat\ndef _add_volumetric_beam(na' 'me: str, location: tuple[float, float, float], scale: tuple[float, float, float], de'
      'nsity: float = 0.035):\n    bpy.ops.mesh.primitive_cube_add(size=1.0, location=locat' 'ion)\n    vol = bpy.context.active_object\n    vol.name = name\n    vol.scale = scal'
      'e\n    mat = bpy.data.materials.new(name=f"{name}_VolMat")\n    mat.use_nodes = True' '\n    nt = mat.node_tree\n    nt.nodes.clear()\n    out = nt.nodes.new("ShaderNodeOu'
      'tputMaterial")\n    scatter = nt.nodes.new("ShaderNodeVolumeScatter")\n    scatter.i' 'nputs["Color"].default_value = (1.0, 0.90, 0.72, 1.0)\n    scatter.inputs["Density"]'
      '.default_value = density\n    scatter.inputs["Anisotropy"].default_value = 0.62\n   ' ' nt.links.new(scatter.outputs["Volume"], out.inputs["Volume"])\n    vol.data.materia'
      'ls.append(mat)\n    return vol\ndef _enable_pixel_compositor(sc: bpy.types.Scene, pi' 'xel_scale: int = 4) -> None:\n    sc.use_nodes = True\n    nt = sc.node_tree\n    nt'
      '.nodes.clear()\n    rl = nt.nodes.new("CompositorNodeRLayers")\n    down = nt.nodes.' 'new("CompositorNodeScale")\n    down.space = "RELATIVE"\n    down.inputs["X"].defaul'
      't_value = 1.0 / float(pixel_scale)\n    down.inputs["Y"].default_value = 1.0 / float' '(pixel_scale)\n    up = nt.nodes.new("CompositorNodeScale")\n    up.space = "RELATIV'
      'E"\n    up.inputs["X"].default_value = float(pixel_scale)\n    up.inputs["Y"].defaul' 't_value = float(pixel_scale)\n    comp = nt.nodes.new("CompositorNodeComposite")\n  '
      '  nt.links.new(rl.outputs["Image"], down.inputs["Image"])\n    nt.links.new(down.out' 'puts["Image"], up.inputs["Image"])\n    nt.links.new(up.outputs["Image"], comp.input'
      's["Image"])\ndef _enable_detail_sharpen_compositor(sc: bpy.types.Scene, amount: floa' 't) -> None:\n    amt = max(0.0, min(0.35, float(amount)))\n    if amt <= 0.0 or sc.u'
      'se_nodes:\n        return\n    sc.use_nodes = True\n    nt = sc.node_tree\n    nt.no' 'des.clear()\n    rl = nt.nodes.new("CompositorNodeRLayers")\n    flt = nt.nodes.new('
      '"CompositorNodeFilter")\n    flt.filter_type = "SHARPEN"\n    flt.inputs["Fac"].defa' 'ult_value = amt\n    comp = nt.nodes.new("CompositorNodeComposite")\n    nt.links.ne'
      'w(rl.outputs["Image"], flt.inputs["Image"])\n    nt.links.new(flt.outputs["Image"], ' 'comp.inputs["Image"])\ndef _add_area_light(\n    name: str,\n    loc: tuple[float, f'
      'loat, float],\n    energy: float,\n    size: float,\n    target: tuple[float, float,' ' float],\n    color: tuple[float, float, float] = (1.0, 1.0, 1.0),\n):\n    ld = bpy'
      '.data.lights.new(name=name, type="AREA")\n    ld.energy = energy\n    ld.size = size' '\n    ld.color = color\n    obj = bpy.data.objects.new(name=name, object_data=ld)\n '
      '   bpy.context.scene.collection.objects.link(obj)\n    obj.location = loc\n    direc' 'tion = tuple(t - p for t, p in zip(target, loc))\n    if hasattr(bpy, "mathutils"):'
      '\n        obj.rotation_euler = bpy.mathutils.Vector(direction).to_track_quat("-Z", "' 'Y").to_euler()\n    return obj\ndef build(out_path: str, samples: int, frames: int, '
      'sharpen: float = 0.15) -> None:\n    bpy.ops.wm.read_factory_settings(use_empty=True' ')\n    sc = bpy.context.scene\n    _enable_cycles_gpu(sc, samples=samples)\n    sc.r'
      'ender.resolution_x = int(CONFIG["width"])\n    sc.render.resolution_y = int(CONFIG["' 'height"])\n    sc.render.resolution_percentage = 100\n    sc.render.fps = int(CONFIG'
      '["fps"])\n    sc.frame_start = 1\n    sc.frame_end = frames\n    sc.render.filepath ' '= out_path\n    sc.render.image_settings.file_format = "FFMPEG"\n    sc.render.ffmpe'
      'g.format = "MPEG4"\n    sc.render.ffmpeg.codec = "H264"\n    sc.render.ffmpeg.consta' 'nt_rate_factor = "HIGH"\n') + f'{body}' + (
      '\n    cam_data = bpy.data.cameras.new("HeroCam")\n    cam_data.lens = float(CONFIG["' 'lens_mm"])\n    cam_data.dof.use_dof = True\n    cam_data.dof.focus_object = hero\n '
      '   cam_data.dof.aperture_fstop = float(CONFIG["dof_fstop"])\n    cam_obj = bpy.data.' 'objects.new("HeroCam", cam_data)\n    sc.collection.objects.link(cam_obj)\n    sc.ca'
      'mera = cam_obj\n    track = cam_obj.constraints.new(type="TRACK_TO")\n    track.targ' 'et = hero\n    track.track_axis = "TRACK_NEGATIVE_Z"\n    track.up_axis = "UP_Y"\n  '
      '  for f in (1, frames // 3, (2 * frames) // 3, frames):\n        u = (f - 1) / float' '(max(1, frames - 1))\n        ang = -0.42 + 0.84 * u\n        rad = 0.48 - 0.11 * u'
      '\n        cam_obj.location = (rad * math.sin(ang), -rad * math.cos(ang), 0.14 + 0.04' ' * u)\n        cam_obj.keyframe_insert(data_path="location", frame=f)\n    _enable_d'
      'etail_sharpen_compositor(sc, amount=sharpen)\n    Path(out_path).parent.mkdir(parent' 's=True, exist_ok=True)\n    bpy.ops.render.render(animation=True)\n    print(json.du'
      'mps({"status": "HOLD", "style_id": CONFIG["style_id"], "out": out_path, "frames": fr' 'ames}))\nif __name__ == "__main__":\n    a = _parse_args()\n    build(a.out, a.sampl'
      'es, a.frames, a.sharpen)\n')
    return (ast.parse(src), src)[-1]
def _build_colab_notebook(bench: StyleBenchmark, script_name: str) -> dict[str, Any]:
    refs_md = '\n'.join(f'- **{r.creator_or_brand}** ({r.title}): {r.trust_anti_toy_signal}' for r in bench.references[:4])
    cells = [{'cell_type': 'markdown', 'metadata': {}, 'source': [f'# ReelForge Cloud GPU Pipeline: `{bench.style_id}` ({bench.name})\n\n',
      f'Benchmark thresholds: `min_excellence_score >= {bench.thresholds.min_excellence_score}`, ', f'`min_dynamic_range_luma >= {bench.thresholds.min_dynamic_range_luma}`, ',
      f'`min_micro_contrast >= {bench.thresholds.min_micro_contrast}`.\n\n', '## Same-Track Viral References\n', refs_md + '\n']}, {'cell_type': 'code', 'execution_count': None,
      'metadata': {}, 'outputs': [], 'source': ['!nvidia-smi\n', 'import os, pathlib\n', "OUT_DIR = pathlib.Path('/content/reelforge_out')\n",
      'OUT_DIR.mkdir(parents=True, exist_ok=True)\n', "print('GPU workspace ready:', OUT_DIR)\n"]}, {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
      'source': ['# Stage 1: Install Blender 4.x headless + ReelForge on Colab GPU (no hardcoded secrets)\n',
      '!apt-get -qq update && apt-get -qq install -y xz-utils libxrender1 libxi6 libxxf86vm' '1 libxfixes3 libgl1\n',
      '!pip -q install git+https://github.com/always7895/reelforge.git\n', '# Run physically-based Cycles GPU render\n', '!blender -b --factory-startup --python-exit-code 1 -P ' +
      f'{script_name} -- --out /content/reelforge_out/{bench.style_id}' + '_cycles.mp4 --samples 128 --sharpen 0.15\n']}, {'cell_type': 'code', 'execution_count': None,
      'metadata': {}, 'outputs': [], 'source': ['# Stage 2 (Optional): ComfyUI / Diffusers high-craft refinement pass (FLUX / Wan 2.2' ' / ControlNet)\n',
      'COMFY_DIFFUSERS_SPEC = {\n', f"    'style_id': {bench.style_id!r},\n", f"    'lighting': {bench.lighting_profile['key_to_fill_ratio']!r},\n",
      f"    'color_curve': {bench.color_profile['contrast_curve']!r},\n", "    'hf_token_env': 'HF_TOKEN',  # read from os.environ only; never hardcode keys\n",
      "    'status': 'HOLD',\n", '}\n', "print('Refinement recipe ready:', COMFY_DIFFUSERS_SPEC)\n"]}, {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': []
      , 'source': ['# Stage 3: Mandatory Anti-Toy-Quality Visual Excellence Gate (>= 85 required)\n', f'!reelforge benchmark-style --style {bench.style_id}' +
      f' --video /content/reelforge_out/{bench.style_id}' + '_cycles.mp4 --json\n', '# Stage 4: Always release Colab GPU immediately after downloading artifacts\n',
      '# from google.colab import runtime; runtime.unassign()\n']}]
    return {'nbformat': 4, 'nbformat_minor': 5, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'accelerator': 'GPU'}, 'cells':
      cells}
def _build_flow_shot_sheet(bench: StyleBenchmark, *, subject: str, aspect: str, fps: int) -> dict[str, Any]:
    (w, h), hero_subject, (asl_lo, asl_hi) = (_ASPECT_DIMS.get(aspect, (1080, 1920)), subject.strip() or f'{bench.name} flagship hero subject', bench.thresholds.asl_range_s)
    _ = ((mid_asl := round((asl_lo + asl_hi) * 0.5, 2)), (anti_distortion := ['no deformed hands, extra fingers, or warped faces',
      'no unreadable gibberish text or melted brand labels', 'no flat washed-out grey lighting or plastic low-poly shading',
      'no repetitive duplicate framing across consecutive shots', 'no cheap opaque boxed subtitle bars']), (acts := [('Act 1: Sensory Hook', 'S01', round(max(1.6, asl_lo), 2),
      'macro_impact', 'direct cut-in on peak physical motion at t=0.05s'), ('Act 1: Texture Escalation', 'S02', mid_asl, 'speed_ramp_close',
      'fluid/material secondary motion showing high micro-contrast'), ('Act 2: Context Contrast', 'S03', mid_asl, 'wide_context',
      'relatable environmental framing establishing visual contrast'), ('Act 3: Craft Proof', 'S04', mid_asl, 'pov_tactile_macro',
      'physical interaction with authentic specular light and shadows'), ('Act 4: Aspiration Hold', 'S05', round(min(3.5, asl_hi), 2), 'golden_hour_motion',
      'confident subject movement with generous breathing negative space'), ('Act 5: Hero Resolve & Loop', 'S06', round(min(3.4, asl_hi), 2), 'dark_studio_hero',
      'high-contrast hero reveal resolving cleanly back to S01 loop seam')]), (transitions := ['hard_cut_beat', 'whip', 'luma_wipe', 'hard_cut_beat', 'dip_dark', 'match_zoom']), (
      shots := []), [shots.append({'shot_id': sid, 'act': act, 'duration_s': dur_s, 'frames': int(round(dur_s * fps)), 'transition_in': transitions[idx], 'keyframe_2k': {
      'resolution': f'{w}x{h}', 'prompt': f"{hero_subject}, {shot_type.replace('_', ' ')}, " + f"{bench.camera_profile['lens_mm']}, " +
      f"{bench.lighting_profile['key_to_fill_ratio']}, " + f"{bench.lighting_profile['color_temp_k']}, " + f"{bench.color_profile['palette_strategy']}" +
      ', clean clear air, crisp natural optical texture', 'negative_constraints': anti_distortion}, 'omni_veo_motion': {'engine_hint': 'flow_omni_veo', 'camera_motion':
      bench.camera_profile['movement'], 'physical_cause': motion_goal, 'first_motion_s_max': bench.thresholds.first_motion_s}}) for idx, (act, sid, dur_s, shot_type, motion_goal)
      in enumerate(acts)])
    return {'schema': 'reelforge.cloud_recipe.flow.v1', 'status': 'HOLD', 'approve_spend': False, 'style_id': bench.style_id, 'style_name': bench.name, 'subject': hero_subject,
      'aspect': aspect, 'fps': fps, 'thresholds': bench.thresholds.to_dict(), 'camera_profile': dict(bench.camera_profile), 'lighting_profile': dict(bench.lighting_profile),
      'color_profile': dict(bench.color_profile), 'audio_profile': dict(bench.audio_profile), 'benchmark_references': [{'ref_id': r.ref_id, 'creator_or_brand': r.creator_or_brand,
      'source_url': r.source_url} for r in bench.references], 'shots': shots, 'qa_gate_command':
      f'reelforge benchmark-style --style {bench.style_id} --video <RENDERED.mp4> --json', 'forecast': {'status': 'UNVERIFIED', 'note':
      'Shot sheet targets structural visual excellence >= 85; live reach requires A/B testing.'}}
def _render_flow_markdown(sheet: dict[str, Any]) -> str:
    _ = ((lines := [f"# Flow 2K Keyframe + Omni/Veo Shot Sheet: `{sheet['style_id']}` (HOLD)", '', f"- **Status**: `{sheet['status']}` (`approve_spend: false`)",
      f"- **Subject**: {sheet['subject']}", f"- **Aspect / FPS**: `{sheet['aspect']}` @ `{sheet['fps']} fps`", '- **Excellence Gate**: `overall_score >= ' +
      f"{sheet['thresholds']['min_excellence_score']}" + '` (`PASS_EXCELLENCE`)', f"- **Camera**: {sheet['camera_profile']['lens_mm']} | {sheet['camera_profile']['movement']}",
      f"- **Lighting**: {sheet['lighting_profile']['key_to_fill_ratio']}" + f" | {sheet['lighting_profile']['color_temp_k']}", '', '## Same-Track Viral References']), [
      lines.append(f"- `{r['ref_id']}` ({r['creator_or_brand']}): {r['source_url']}") for r in sheet['benchmark_references']])
    lines += ['', '## Shot Sheet (2K Keyframe + Omni/Veo Motion)', '', '| Shot | Act | Dur (s) | Transition In | Physical Cause / Motion | 2K Keyframe Prompt |',
      '|---|---|---:|---|---|---|']
    for s in sheet['shots']:
        lines.append(f"| `{s['shot_id']}` | {s['act']} | {s['duration_s']} | `" + f"{s['transition_in']}` | {s['omni_veo_motion']['physical_cause']}" +
          f" | {s['keyframe_2k']['prompt']} |")
    lines += ['', '## Mandatory Verification Gate', '', '```bash', sheet['qa_gate_command'], '```', '']
    return '\n'.join(lines)
def generate_cloud_recipe(style_id: str, target: CloudTarget, out_dir: Path, *, subject: str='', aspect: str='9:16', fps: int=24, frames: int=96) -> dict[str, Any]:
    if target not in ('colab', 'flow'):
        raise ValueError(f"unsupported cloud recipe target {target!r}; expected 'colab' or 'flow'")
    if aspect not in _ASPECT_DIMS:
        raise ValueError(f'unsupported aspect {aspect!r}; expected one of {sorted(_ASPECT_DIMS)}')
    _ = ((bench := get_style_benchmark(style_id)), (out := Path(out_dir)), out.mkdir(parents=True, exist_ok=True))
    (w, h), written = (_ASPECT_DIMS[aspect], [])
    if target == 'colab':
        _ = ((script_name := f'render_{bench.style_id}_cycles.py'), (script_src := compile_colab_blender_script(bench, width=w, height=h, fps=fps, frames=frames)), (
          script_path := (out / script_name)), (script_bytes := script_src.encode('utf-8')), script_path.write_bytes(script_bytes), written.append({'file': script_name, 'kind':
          'blender_cycles_gpu_script', 'ast_valid': True, 'sha256': _sha256_bytes(script_bytes)}), (nb_name := f'{bench.style_id}_colab_gpu_pipeline.ipynb'), (
          nb_dict := _build_colab_notebook(bench, script_name)), (nb_bytes := (json.dumps(nb_dict, ensure_ascii=False, indent=2) + '\n').encode('utf-8')), (out / nb_name)
          .write_bytes(nb_bytes), written.append({'file': nb_name, 'kind': 'colab_gpu_notebook', 'sha256': _sha256_bytes(nb_bytes)}))
    else:
        _ = ((sheet := _build_flow_shot_sheet(bench, subject=subject, aspect=aspect, fps=fps)), (json_name := f'{bench.style_id}_flow_shot_sheet.json'), (json_bytes := (
          json.dumps(sheet, ensure_ascii=False, indent=2) + '\n').encode('utf-8')), (out / json_name).write_bytes(json_bytes), written.append({'file': json_name, 'kind':
          'flow_shot_sheet_json', 'sha256': _sha256_bytes(json_bytes)}), (md_name := f'{bench.style_id}_flow_shot_sheet.md'), (md_bytes := _render_flow_markdown(sheet).encode(
          'utf-8')), (out / md_name).write_bytes(md_bytes), written.append({'file': md_name, 'kind': 'flow_shot_sheet_markdown', 'sha256': _sha256_bytes(md_bytes)}))
    return ((manifest := {'schema': 'reelforge.cloud_recipe.manifest.v1', 'status': 'HOLD', 'approve_spend': False, 'target': target, 'style_id': bench.style_id, 'style_name':
      bench.name, 'aspect': aspect, 'reference_count': len(bench.references), 'thresholds': bench.thresholds.to_dict(), 'files': written, 'out_dir': str(out)}), (
      manifest_bytes := (json.dumps(manifest, ensure_ascii=False, indent=2) + '\n').encode('utf-8')), (out / 'recipe_manifest.json').write_bytes(manifest_bytes), manifest)[-1]
def _cloud_recipes_main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge cloud-recipe', description='Generate benchmark-aligned Colab GPU (Blender 4.x Cycles + ComfyUI/Diffusers) or Flo'
      'w (2K Keyframe + Omni/Veo) cloud recipes.')), ap.add_argument('--style', required=True, help='style benchmark id or alias'), ap.add_argument('--target', required=True,
      choices=('colab', 'flow'), help='cloud execution target'), ap.add_argument('--out', type=Path, required=True, help='output directory for generated recipe files'),
      ap.add_argument('--subject', default='', help='optional hero subject description for shot prompts'), ap.add_argument('--aspect', choices=tuple(_ASPECT_DIMS), default='9:16',
      help='output aspect ratio'), ap.add_argument('--fps', type=int, default=24, help='target frames per second'), ap.add_argument('--frames', type=int, default=96,
      help='target frame count for Cycles render script'), ap.add_argument('--json', action='store_true', dest='as_json', help='emit JSON manifest output'), (
      args := ap.parse_args(argv)))
    try:
        return ((res := generate_cloud_recipe(args.style, args.target, args.out, subject=args.subject, aspect=args.aspect, fps=args.fps, frames=args.frames)), print(json.dumps(
          res, ensure_ascii=False, indent=2)), 0)[-1]
    except (ValueError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
