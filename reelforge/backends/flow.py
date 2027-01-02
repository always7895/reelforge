from __future__ import annotations

import argparse
import base64
import binascii
import http.client
import ipaddress
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Collection, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol

from pydantic import Field

from reelforge import __version__, net_guard
from reelforge.backends.base import BackendError, JobSpec, RenderBackend, RenderResult, Strict, cache_key
from reelforge.backends.registry import local_gpu_disabled
from reelforge.media import atomic_write_json, is_media, probe, read_image, sha256_file, sha256_json
from reelforge.net_guard import NoRedirect as _NoRedirect
from reelforge.net_guard import SafeHTTPHandler, SafeHTTPSHandler, build_safe_opener, is_local
from reelforge.providers import API_KEY_ENV_RX, KNOWN_CLOUD_PLATFORMS, validate_safe_url
from reelforge.publish.receipts import Receipts, state_dir


class FlowPolicy(Strict):
    video_cost: int = Field(default=24, gt=0)
    global_gap_s: float = Field(default=241, gt=0)
    wave_max: int = Field(default=5, ge=1)
    wave_cooldown_s: float = Field(default=50 * 60, gt=0)
    daily_topup: int = Field(default=50, ge=0)
    utc_offset_h: float = 8
    def cost(self, kind: str) -> int:
        return self.video_cost if kind == 'video' else 0
class FlowHalted(BackendError):
    pass
class FlowChallengeError(FlowHalted):
    pass
class FlowNotReady(BackendError):
    def __init__(self, reason: str, retry_at: float | None=None):
        _ = (super().__init__(reason), setattr(self, 'retry_at', retry_at))
def next_slot(policy: FlowPolicy, sends: Sequence[tuple[float, bool]], paid: bool, now: float) -> float:
    t = max(now, sends[-1][0] + policy.global_gap_s) if sends else now
    if not paid:
        return t
    _ = ((times := [s for s, p in sends if p]), (wave := 0))
    for i, s in enumerate(times):
        wave = wave + 1 if i and s - times[i - 1] < policy.wave_cooldown_s else 1
    return max(t, times[-1] + policy.wave_cooldown_s) if wave >= policy.wave_max else t
class FlowTransport(Protocol):
    def read_balance(self) -> int:
        ...
    def send(self, payload: dict) -> str:
        pass
class FlowGate:
    def __init__(self, state_path: Path, policy: FlowPolicy | None=None, clock: Callable[[], float]=time.time):
        self.path, self.policy, self.clock = (Path(state_path), policy or FlowPolicy(), clock)
    @contextmanager
    def locked(self):
        _ = (self.path.parent.mkdir(parents=True, exist_ok=True), (lock := self.path.with_name(self.path.name + '.lock')))
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except (FileExistsError, PermissionError):
            raise FlowNotReady(f'another process holds {lock.name}; delete it only after checking Flow for a stray send') from None
        try:
            os.close(fd)
            yield
        finally:
            lock.unlink()
    def load(self) -> dict:
        if self.path.is_file():
            return json.loads(self.path.read_text(encoding='utf-8'))
        return {'balance': None, 'balance_day': None, 'topup_days': [], 'sends': [], 'owed': 0, 'uncertain': 0, 'busy': {}, 'halted': None}
    def save(self, s: dict) -> None:
        atomic_write_json(self.path, s)
    def day(self, t: float) -> str:
        return datetime.fromtimestamp(t, UTC).astimezone(timezone(timedelta(hours=self.policy.utc_offset_h))).date().isoformat()
    def state(self) -> str:
        return ((s := self.load()), 'HALTED' if s['halted'] else 'SENDING' if s['uncertain'] else 'READY')[-1]
    def reconcile(self, s: dict, balance: int) -> None:
        now = self.clock()
        if s['halted']:
            raise FlowHalted(s['halted'])
        today = datetime.fromisoformat(self.day(now)).date()
        if s['balance'] is not None:
            _ = ((first := datetime.fromisoformat(s['balance_day']).date()), (free := [d for i in range((today - first).days + 1) if (d := (first + timedelta(i)).isoformat()) not
              in s['topup_days']]), (delta := (balance - s['balance'])), (topup := self.policy.daily_topup), (match := sorted((k, extra) for extra in sorted({0, s['uncertain']})
              for k in range(len(free) + 1) if delta == topup * k - s['owed'] - extra)))
            if not match:
                _ = ((maybe := (f" or -{s['owed'] + s['uncertain']}" if s['uncertain'] else '')), s.__setitem__('halted',
                f"credits not conserved: {s['balance']} -> {balance} ({delta:+d}" + f"), expected -{s['owed']}{maybe} plus at most {len(free)}" + f' top-up(s) of {topup}'),
                self.save(s))
                raise FlowHalted(s['halted'])
            s['topup_days'] = sorted({*s['topup_days'], *free[:match[0][0]]})[-60:]
        s.update(balance=balance, balance_day=today.isoformat(), owed=0, uncertain=0)
    def observe(self, balance: int) -> None:
        with self.locked():
            _ = ((s := self.load()), self.reconcile(s, balance), self.save(s))
    def clear_halt(self, balance: int, reason: str) -> None:
        if not reason.strip():
            raise ValueError('a reason is required')
        with self.locked():
            _ = ((s := self.load()), s.setdefault('overrides', []).append({'time': self.clock(), 'was': s['halted'], 'balance': balance, 'reason': reason}), s.update(halted=None,
              balance=balance, balance_day=self.day(self.clock()), owed=0, uncertain=0, busy={}), self.save(s))
    def halt(self, reason: str) -> None:
        with self.locked():
            _ = ((s := self.load()), s.__setitem__('halted', reason.strip() or 'halted by transport'), self.save(s))
    def release(self, project: str, job_id: str) -> None:
        with self.locked():
            s = self.load()
            if s['busy'].get(project) != job_id:
                raise BackendError(f'{project} is not held by {job_id}')
            del s['busy'][project]
            self.save(s)
    def complete(self, project: str, job_id: str, new_balance: int) -> None:
        with self.locked():
            s = self.load()
            if s['busy'].get(project) != job_id:
                raise BackendError(f'{project} is not held by {job_id}')
            self.reconcile(s, new_balance)
            del s['busy'][project]
            self.save(s)
    def send(self, job: JobSpec, payload: dict, transport: FlowTransport) -> tuple[str, int]:
        cost, paid = (self.policy.cost(job.kind), job.kind == 'video')
        with self.locked():
            s, now = (self.load(), self.clock())
            if s['halted']:
                raise FlowHalted(s['halted'])
            if any(x['job'] == job.id for x in s['sends']):
                raise BackendError(f'{job.id} was already sent; use a new id for a deliberate retake')
            if (held := s['busy'].get(job.project)):
                raise FlowNotReady(f'project {job.project} is busy with {held}')
            at = next_slot(self.policy, [(x['t'], x['cost'] > 0) for x in s['sends']], paid, now)
            if at > now:
                raise FlowNotReady(f'next slot in {at - now:.0f} s', at)
            try:
                bal = transport.read_balance()
            except FlowChallengeError as e:
                _ = (s.__setitem__('halted', f'challenge halted before send: {e}'), self.save(s))
                raise FlowHalted(s['halted']) from None
            self.reconcile(s, bal)
            if s['balance'] < cost:
                self.save(s)
                raise BackendError(f"balance {s['balance']} is below cost {cost}")
            _ = (s['sends'].append({'job': job.id, 'project': job.project, 't': now, 'cost': cost}), s['busy'].__setitem__(job.project, job.id), s.__setitem__('uncertain', cost),
              self.save(s))
            try:
                remote = transport.send(payload)
            except FlowChallengeError as e:
                _ = (s.__setitem__('halted', f'challenge halted during send: {e}'), self.save(s))
                raise FlowHalted(s['halted']) from None
            if isinstance(transport, StagedFlowTransport):
                s['owed'], s['uncertain'] = (0, cost)
            else:
                s['owed'], s['uncertain'] = (cost, 0)
            return (self.save(s), (remote, cost))[-1]
class StagedFlowTransport:
    def __init__(self, outbox: Path, inbox: Path):
        self.outbox, self.inbox = (Path(outbox), Path(inbox))
    def read_balance(self) -> int:
        receipt = self.inbox / 'balance.json'
        if not receipt.is_file():
            raise FlowNotReady(f'write current Flow balance to {receipt.name} (e.g. {{"balance": 100}})')
        data = json.loads(receipt.read_text(encoding='utf-8'))
        if data.get('captcha') or data.get('login_required') or data.get('challenge'):
            raise FlowChallengeError('human reported login wall or CAPTCHA in Flow; stopping immediately')
        last_mark = self.outbox / '_last_staged.json'
        if last_mark.is_file():
            staged_info = json.loads(last_mark.read_text(encoding='utf-8'))
            if data.get('after_job') != staged_info.get('job_id') and receipt.stat().st_mtime_ns < last_mark.stat().st_mtime_ns:
                raise FlowNotReady(f"waiting for human to update {receipt.name} after staged send {staged_info.get('job_id')}")
        bal = data.get('balance')
        if not isinstance(bal, int) or isinstance(bal, bool) or bal < 0:
            raise BackendError(f'{receipt.name}: balance must be a non-negative integer')
        return bal
    def send(self, payload: dict) -> str:
        return (self.outbox.mkdir(parents=True, exist_ok=True), (job_id := str(payload['job_id'])), atomic_write_json(self.outbox / f'{job_id}.request.json', payload),
          atomic_write_json(self.outbox / '_last_staged.json', {'job_id': job_id, 'time': time.time()}), f'staged:{job_id}')[-1]
class FlowBackend(RenderBackend):
    name = 'flow'
    kinds = frozenset({'video', 'image', 'image_edit'})
    def __init__(self, gate: FlowGate, transport: FlowTransport | None=None):
        self.gate, self.transport = (gate, transport)
    def validate(self, job: JobSpec) -> list[str]:
        return ((out := super().validate(job)), out.append('prompt is empty') if not job.prompt.strip() else None, out.append(
          'video needs a start and end frame, or params.start_only = true') if job.kind == 'video' and (not (job.frames and (job.frames.end or job.params.get('start_only') is
          True))) else None, out.append('start_only is set but an end frame is given') if job.frames and job.frames.end and job.params.get('start_only') else None, out)[-1]
    def payload(self, job: JobSpec) -> dict:
        p = {'job_id': job.id, 'kind': job.kind, 'prompt': job.prompt, 'seed': job.seed, 'num_frames': job.num_frames, 'fps': job.fps, 'credits': self.gate.policy.cost(job.kind),
          'aspect': '9:16' if job.height > job.width else '1:1' if job.width == job.height else '16:9'}
        if job.edit_from:
            p |= {'edit_from': str(job.edit_from), 'edit_from_sha256': job.edit_from_sha256}
        if job.frames:
            p |= {k: str(v) if isinstance(v, Path) else v for k, v in job.frames.model_dump(exclude_none=True).items()}
        return p
    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        s, now = (self.gate.load(), self.gate.clock())
        return ((at := next_slot(self.gate.policy, [(x['t'], x['cost'] > 0) for x in s['sends']], job.kind == 'video', now)), RenderResult(job_id=job.id, backend=self.name,
          status='planned', metadata={'payload': self.payload(job), 'wait_s': at - now, 'state': self.gate.state()}))[-1]
    def submit(self, job: JobSpec) -> RenderResult:
        if self.transport is None:
            raise BackendError('no FlowTransport configured; plan() works offline or pass StagedFlowTransport')
        self.check(job)
        remote, cost = self.gate.send(job, self.payload(job), self.transport)
        return RenderResult(job_id=job.id, backend=self.name, status='submitted', credits_spent=cost, metadata={'remote_id': remote})
    def resume(self, job: JobSpec, artifact: Path | None=None, new_balance: int | None=None) -> RenderResult | None:
        if artifact is None or new_balance is None:
            if isinstance(self.transport, StagedFlowTransport):
                _ = ((ext := ('.png' if job.kind in ('image', 'image_edit') else '.mp4')), (cand := (self.transport.inbox / f'{job.id}{ext}')))
                if cand.is_file() and (self.transport.inbox / 'balance.json').is_file():
                    return ((bal := self.transport.read_balance()), self.resume(job, cand, bal))[-1]
            return None
        art = Path(artifact)
        if not art.is_file():
            raise FileNotFoundError(f'missing delivered Flow artifact {art.name}')
        if job.kind == 'video' and (not is_media(art)):
            raise ValueError(f'{art.name} is not a valid video container')
        return (read_image(art) if job.kind in ('image', 'image_edit') else None, self.gate.complete(job.project, job.id, new_balance), RenderResult(job_id=job.id,
          backend=self.name, status='succeeded', outputs=(art,), metadata={'sha256': sha256_file(art), 'balance': new_balance, 'state': self.gate.state()}))[-1]
class BudgetLimitError(BackendError):
    pass
def parse_usd(value: Any, *, field: str='usd', allow_zero: bool=True) -> Decimal:
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f'{field} must be a non-negative USD amount, got {value!r}') from None
    if not dec.is_finite() or dec < 0 or (not allow_zero and dec == 0):
        raise ValueError(f"{field} must be a {('non-negative' if allow_zero else 'positive')} USD amount, got {value!r}")
    return dec
_cloud_ledger__to_usd = parse_usd
class AtomicJsonLedger:
    _damaged_hint = 'repair it before sending paid cloud jobs'
    def __init__(self, path: Path):
        _ = (setattr(self, 'path', Path(path)), setattr(self, '_lock', Receipts(self.path.parent)._lock))
    def _load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            rows = json.loads(self.path.read_text(encoding='utf-8'))['requests']
            if not isinstance(rows, list):
                raise TypeError('requests must be a list')
            return rows
        except (ValueError, KeyError, TypeError):
            raise BackendError(f'{self.path.name} is damaged; {self._damaged_hint}') from None
    @contextmanager
    def edit(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock(self.path.stem, 30) as got:
            if not got:
                raise BackendError(f'{self.path.name} is locked by another process')
            _ = ((rows := self._load()), (before := json.dumps(rows, sort_keys=True)))
            yield rows
            _ = atomic_write_json(self.path, {'schema_version': 1, 'requests': rows}) if json.dumps(rows, sort_keys=True) != before else None
    @staticmethod
    def sum_usd(rows: list[dict[str, Any]], project: str) -> Decimal:
        return sum((parse_usd(r.get('usd', '0')) for r in rows if r.get('project') == project and r.get('status') != 'rejected'), Decimal('0'))
class CloudJobLedger(AtomicJsonLedger):
    def __init__(self, path: Path | None=None):
        super().__init__(Path(path) if path is not None else state_dir() / 'cloud_ledger.json')
    def spent_usd(self, project: str) -> Decimal:
        with self.edit() as rows:
            return self.sum_usd(rows, project)
    def find(self, *, job_id: str, project: str, request_sha256: str, worker_instance_id: str='') -> dict[str, Any] | None:
        with self.edit() as rows:
            for r in reversed(rows):
                if r.get('status') == 'rejected':
                    continue
                if r.get('request_sha256') == request_sha256 and r.get('project') == project and (r.get('job_id') == job_id):
                    if worker_instance_id and r.get('worker_instance_id') and (r.get('worker_instance_id') != worker_instance_id):
                        continue
                    return dict(r)
        return None
    def begin(
        self,
        *,
        backend: str,
        job_id: str,
        project: str,
        request_payload: dict[str, Any],
        usd: Decimal,
        max_usd: Decimal,
        worker_instance_id: str = "",
        endpoint_host: str = "",
        force_resend: bool = False,
    ) -> dict[str, Any]:
        if max_usd <= 0:
            raise BudgetLimitError(f'{job_id}: --max-usd budget lock ({max_usd} USD) must be positive to submit paid cloud jobs')
        if usd <= 0:
            raise ValueError(f'{job_id}: estimated USD cost must be positive, got {usd}')
        req_hash = sha256_json(request_payload)
        with self.edit() as rows:
            if not force_resend:
                for r in reversed(rows):
                    if r.get('status') != 'rejected' and (r.get('request_sha256'), r.get('project'), r.get('job_id')) == (req_hash, project, job_id):
                        raise BackendError(
                            f"{job_id}: already recorded in {self.path.name} with status=" + f"{r.get('status')!r}" + "; resume it or pass force_resend=True to pay again"
                        )
            already = self.sum_usd(rows, project)
            if already + usd > max_usd:
                raise BudgetLimitError(f'{job_id}: projected project spend {already + usd}' + f' USD exceeds --max-usd budget lock ({max_usd} USD)')
            return ((now := round(time.time(), 3)), (row := {'id': uuid.uuid4().hex, 'backend': backend, 'job_id': job_id, 'project': project, 'request_sha256': req_hash,
              'worker_instance_id': worker_instance_id, 'endpoint_host': endpoint_host, 'remote_id': '', 'status_url': '', 'usd': str(usd), 'status': 'submitting',
              'output_sha256': '', 'created_at': now, 'updated_at': now}), rows.append(row), dict(row))[-1]
    def update(self, entry_id: str, **changes: Any) -> dict[str, Any]:
        with self.edit() as rows:
            for r in rows:
                if r.get('id') == entry_id:
                    return (r.update(changes), r.__setitem__('updated_at', round(time.time(), 3)), dict(r))[-1]
        raise BackendError(f'cloud ledger entry {entry_id} not found')
def _probe_json(url: str, *, opener: Any, headers: dict[str, str] | None, timeout: float, max_bytes: int, raise_http: bool) -> dict[str, Any] | None:
    req = urllib.request.Request(url, headers={'Accept': 'application/json', **(headers or {})}, method='GET')
    try:
        with opener(req, timeout=timeout) as r:
            obj = json.loads(r.read(max_bytes))
        return obj if isinstance(obj, dict) else None
    except urllib.error.HTTPError as e:
        if raise_http and e.code != 404:
            raise BackendError(f'worker receipt probe HTTP {e.code}') from None
        return None
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError):
        return None
def probe_worker_receipt(base_url: str, request_sha256: str, *, opener: Any, headers: dict[str, str] | None=None, timeout: float=15.0) -> dict[str, Any] | None:
    return ((url := (base_url.rstrip('/') + f"/reelforge/receipts/{urllib.parse.quote(request_sha256, safe='')}")), _probe_json(url, opener=opener, headers=headers,
      timeout=timeout, max_bytes=1024 * 1024, raise_http=True))[-1]
def probe_worker_instance_id(base_url: str, *, opener: Any, headers: dict[str, str] | None=None, timeout: float=10.0) -> str:
    return ((obj := _probe_json(base_url.rstrip('/') + '/reelforge/health', opener=opener, headers=headers, timeout=timeout, max_bytes=65536, raise_http=False)), obj[
      'worker_instance_id'].strip() if obj and isinstance(obj.get('worker_instance_id'), str) else os.environ.get('REELFORGE_WORKER_INSTANCE_ID', '').strip())[-1]
DEFAULT_API_KEY_ENV, DEFAULT_COST_USD, MAX_RESPONSE_BYTES, _REJECTED_HTTP_CODES, _http_job__to_usd = ('REELFORGE_HTTP_JOB_API_KEY', Decimal('0.25'), 256 * 1024 * 1024, frozenset({
  400, 401, 402, 403, 404, 405, 406, 409, 410, 413, 415, 422}), parse_usd)
class _HttpStatusError(BackendError):
    def __init__(self, code: int, msg: str):
        _ = (super().__init__(msg), setattr(self, 'code', code))
def mask_secret(text: str, secret: str | None) -> str:
    return ((out := (text.replace(secret, '***') if secret else text)), (out := re.sub('(?i)(authorization\\s*[:=]\\s*(?:bearer|token|key)\\s+)\\S+', '\\1***', out)), ' '.join(
      out.split())[:500])[-1]
class HttpJobBackend(RenderBackend):
    name = 'http_job'
    kinds = frozenset({'video', 'image', 'scene3d', 'fx'})
    def __init__(self, out_dir: Path, *, submit_url: str | None=None, status_url_template: str | None=None, api_key_env: str | None=None, auth_scheme: str | None=None,
      cost_per_job_usd: Any=None, max_usd: Any=Decimal('0.0'), dry_run: bool=False, allow_loopback: bool=False, timeout_s: float=1800.0, poll_s: float=2.0, opener: Callable[...,
      Any] | None=None, sleep: Callable[[float], None]=time.sleep, clock: Callable[[], float]=time.monotonic, ledger: CloudJobLedger | None=None, worker_instance_id: str='',
      worker_protocol: bool=False, force_resend: bool=False):
        _ = (setattr(self, 'out_dir', Path(out_dir)), setattr(self, 'submit_url', (submit_url if submit_url is not None else os.environ.get('REELFORGE_HTTP_JOB_SUBMIT_URL', ''))
          .strip()), setattr(self, 'status_url_template', (status_url_template if status_url_template is not None else os.environ.get('REELFORGE_HTTP_JOB_STATUS_URL', '')).strip()
          ), (env_name := (api_key_env or os.environ.get('REELFORGE_HTTP_JOB_API_KEY_ENV') or DEFAULT_API_KEY_ENV).strip()))
        if not API_KEY_ENV_RX.fullmatch(env_name):
            raise ValueError(f'api_key_env {env_name!r} is outside the allowed provider env prefix whitelist')
        _ = (setattr(self, 'api_key_env', env_name), setattr(self, 'auth_scheme', (auth_scheme or os.environ.get('REELFORGE_HTTP_JOB_AUTH_SCHEME') or 'Bearer').strip()), (
          raw_cost := (cost_per_job_usd if cost_per_job_usd is not None else os.environ.get('REELFORGE_HTTP_JOB_COST_USD', DEFAULT_COST_USD))), setattr(self, 'cost_per_job_usd',
          parse_usd(raw_cost, field='cost_per_job_usd', allow_zero=False)), setattr(self, 'max_usd', parse_usd(max_usd, field='max_usd', allow_zero=True)))
        self.dry_run, self.allow_loopback = (bool(dry_run), bool(allow_loopback))
        self.timeout_s, self.poll_s = (float(timeout_s), float(poll_s))
        self._open, self._sleep, self._clock = (opener or build_safe_opener().open, sleep, clock)
        _ = (setattr(self, 'ledger', ledger or CloudJobLedger()), setattr(self, 'worker_instance_id', worker_instance_id.strip()), setattr(self, 'worker_protocol', bool(
          worker_protocol or self.worker_instance_id)), setattr(self, 'force_resend', bool(force_resend)))
    @classmethod
    def for_platform(cls, platform_id: str, out_dir: Path, **kwargs: Any) -> HttpJobBackend:
        key = platform_id.strip().lower()
        if key not in KNOWN_CLOUD_PLATFORMS:
            raise ValueError(f'unknown cloud platform {platform_id!r}')
        prof = KNOWN_CLOUD_PLATFORMS[key]
        if prof.integration_mode in ('staged_ingest', 'batch_notebook'):
            raise ValueError(f'platform {platform_id!r} uses {prof.integration_mode}' + f' (not direct HTTP queue): {prof.tos_note}')
        custom_base, custom_submit, custom_status = (kwargs.pop('base_url', None), kwargs.pop('submit_url', None), kwargs.pop('status_url_template', None))
        if prof.default_base_url and prof.integration_mode in ('official_api', 'openai_compatible'):
            want = urllib.parse.urlsplit(prof.default_base_url)
            for override in (custom_base, custom_submit, custom_status):
                if override:
                    got = urllib.parse.urlsplit(str(override).strip())
                    if (got.scheme, got.netloc) != (want.scheme, want.netloc):
                        raise ValueError(
                            f"platform {platform_id!r}: refusing to override official origin "
                            + f"{want.scheme}://{want.netloc} (prevents forwarding "
                            + f"{prof.api_key_env} to another host)"
                        )
        base = custom_base or prof.default_base_url
        if not base and (not custom_submit):
            raise ValueError(f'platform {platform_id!r}' + ' needs an explicit base_url (e.g. your Modal/Colab Pro HTTPS endpoint)')
        submit_path, status_path = (kwargs.pop('submit_path', '/v1/jobs'), kwargs.pop('status_path', '/v1/jobs/{job_id}'))
        return cls(out_dir, submit_url=custom_submit or base.rstrip('/') + '/' + submit_path.lstrip('/'), status_url_template=custom_status or base.rstrip('/') + '/' +
          status_path.lstrip('/'), api_key_env=kwargs.pop('api_key_env', None) or prof.api_key_env or DEFAULT_API_KEY_ENV, worker_protocol=kwargs.pop('worker_protocol',
          prof.integration_mode == 'comfy_worker'), **kwargs)
    def _token(self) -> str:
        return os.environ.get(self.api_key_env, '').strip()
    def _validate_url(self, url: str, label: str, *, allow_loopback_here: bool | None=None) -> None:
        _ = ((allow_lb := (self.allow_loopback if allow_loopback_here is None else allow_loopback_here)), validate_safe_url(url, f'http_job: {label}', allow_query=True,
          allow_loopback=allow_lb, block_local_gpu=True, error_cls=BackendError))
    @staticmethod
    def _same_origin(url_a: str, url_b: str) -> bool:
        a, b = (urllib.parse.urlsplit(url_a), urllib.parse.urlsplit(url_b))
        return (a.scheme, a.netloc) == (b.scheme, b.netloc)
    def estimate_cost(self, job: JobSpec) -> Decimal:
        unit_cost = parse_usd(job.params.get('cost_per_job_usd', self.cost_per_job_usd), field='cost_per_job_usd', allow_zero=False)
        if unit_cost < self.cost_per_job_usd:
            raise ValueError(f'params.cost_per_job_usd ({unit_cost}' + f') cannot be lower than configured floor ({self.cost_per_job_usd})')
        units_raw = job.params.get('cost_units', 1)
        if isinstance(units_raw, bool) or not isinstance(units_raw, (int, float, Decimal)) or float(units_raw) <= 0:
            raise ValueError('params.cost_units must be a positive number')
        est = (unit_cost * Decimal(str(units_raw))).quantize(Decimal('0.0001'))
        if est <= 0:
            raise ValueError('estimated job cost must be positive (> 0.0000 USD)')
        return est
    def validate(self, job: JobSpec) -> list[str]:
        _ = ((out := super().validate(job)), out.append('prompt or params.payload is required') if not job.prompt.strip() and (not job.params.get('payload')) else None)
        try:
            self.estimate_cost(job)
        except ValueError as e:
            out.append(str(e))
        return out
    def workflow(self, job: JobSpec) -> dict[str, Any]:
        payload = {'job_id': job.id, 'project': job.project, 'kind': job.kind, 'prompt': job.prompt, 'negative_prompt': job.negative_prompt, 'width': job.width, 'height':
          job.height, 'fps': job.fps, 'num_frames': job.num_frames, 'seed': job.seed}
        if job.frames is not None:
            frames_d = {'start_sha256': job.frames.start_sha256, 'start_name': job.frames.start.name}
            if job.frames.end is not None:
                frames_d |= {'end_sha256': job.frames.end_sha256, 'end_name': job.frames.end.name}
            payload['frames'] = frames_d
        if job.refs:
            payload['refs'] = [{'name': r.path.name, 'sha256': r.sha256 or (sha256_file(r.path) if r.path.is_file() else '')} for r in job.refs]
        if isinstance((extra := job.params.get('payload')), dict):
            payload['input'] = extra
        return payload
    def _wire_payload(self, job: JobSpec) -> dict[str, Any]:
        body = self.workflow(job)
        if job.frames is not None and job.frames.start.is_file():
            body['start_image_b64'] = base64.b64encode(job.frames.start.read_bytes()).decode('ascii')
            if job.frames.end is not None and job.frames.end.is_file():
                body['end_image_b64'] = base64.b64encode(job.frames.end.read_bytes()).decode('ascii')
        if job.refs:
            body['ref_images_b64'] = [base64.b64encode(r.path.read_bytes()).decode('ascii') for r in job.refs if r.path.is_file()]
        return body
    def estimate_report(self, job: JobSpec) -> dict[str, Any]:
        return ((est := self.estimate_cost(job)), {'dry_run': True, 'job_id': job.id, 'estimated_usd': str(est), 'max_usd': str(self.max_usd), 'within_budget': self.max_usd >
          0 and est <= self.max_usd, 'api_key_env': self.api_key_env, 'api_key_set': bool(self._token()), 'submit_host': urllib.parse.urlsplit(self.submit_url).netloc if
          self.submit_url else '', 'payload': self.workflow(job)})[-1]
    def plan(self, job: JobSpec) -> RenderResult:
        return (self.check(job), RenderResult(job_id=job.id, backend=self.name, status='planned', metadata=self.estimate_report(job)))[-1]
    def _auth_headers(self, url: str | None=None) -> dict[str, str]:
        return ((target := (url if url is not None else self.submit_url)), (tok := self._token()), {'Authorization': f'{self.auth_scheme} {tok}' if self.auth_scheme else tok} if
          tok and target.startswith('https://') else {})[-1]
    def _request(self, method: str, url: str, body: dict[str, Any] | None=None, *, send_auth: bool=True) -> bytes:
        _ = ((token := self._token()), (headers := {'Accept': 'application/json', **(self._auth_headers(url) if send_auth else {})}), (data := None))
        if body is not None:
            _ = ((data := json.dumps(body, ensure_ascii=False).encode('utf-8')), headers.__setitem__('Content-Type', 'application/json'))
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._open(req, timeout=min(self.timeout_s, 120.0)) as r:
                raw = r.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise BackendError(f'http_job: response exceeded {MAX_RESPONSE_BYTES >> 20} MB limit')
                return raw
        except urllib.error.HTTPError as e:
            try:
                said = e.read(1000).decode('utf-8', 'replace')
            except (OSError, http.client.HTTPException):
                said = ''
            raise _HttpStatusError(e.code, f'http_job: HTTP {e.code} {mask_secret(said, token)}') from None
        except (OSError, http.client.HTTPException) as e:
            raise BackendError(f'http_job: request failed: {mask_secret(str(e), token)}') from None
    def _json_request(self, method: str, url: str, body: dict[str, Any] | None=None) -> dict[str, Any]:
        try:
            obj = json.loads(self._request(method, url, body=body, send_auth=True))
        except ValueError:
            raise BackendError('http_job: endpoint returned invalid JSON') from None
        if not isinstance(obj, dict):
            raise BackendError('http_job: endpoint returned non-object JSON')
        return obj
    def _resolve_status_url(self, remote_id: str, submit_res: dict[str, Any]) -> str:
        if isinstance((s_url := submit_res.get('status_url')), str) and s_url.strip():
            cand = s_url.strip()
        elif self.status_url_template:
            cand = self.status_url_template.format(job_id=urllib.parse.quote(remote_id, safe=''))
        else:
            raise BackendError('http_job: set REELFORGE_HTTP_JOB_STATUS_URL or return status_url from submit endpoint')
        if not self._same_origin(self.submit_url, cand):
            raise BackendError('http_job: status_url points to a different origin; refused')
        return cand
    def _fetch_output(self, status_res: dict[str, Any]) -> bytes:
        if isinstance((b64 := status_res.get('output_base64')), str) and b64:
            try:
                return base64.b64decode(b64, validate=True)
            except ValueError:
                raise BackendError('http_job: invalid output_base64 payload') from None
        url = status_res.get('output_url') or (status_res.get('output', {}).get('url') if isinstance(status_res.get('output'), dict) else None)
        if not isinstance(url, str) or not url.strip():
            raise BackendError('http_job: completed job returned neither output_url nor output_base64')
        return ((url := url.strip()), self._validate_url(url, 'output_url', allow_loopback_here=self.allow_loopback and is_local(self.submit_url)), self._request('GET', url,
          body=None, send_auth=self._same_origin(self.submit_url, url) and url.startswith('https://')))[-1]
    def _origin(self) -> str:
        return ((u := urllib.parse.urlsplit(self.submit_url)), f'{u.scheme}://{u.netloc}')[-1]
    def _out_path(self, job: JobSpec) -> Path:
        return self.out_dir / f"{job.id}{('.png' if job.kind == 'image' else '.mp4')}"
    def _write_output(self, job: JobSpec, raw: bytes) -> Path:
        _ = (self.out_dir.mkdir(parents=True, exist_ok=True), (out := self._out_path(job)), (part := out.with_name(f'{out.stem}.part{out.suffix}')))
        try:
            part.write_bytes(raw)
            if job.kind == 'image':
                try:
                    read_image(part)
                except (ValueError, OSError) as e:
                    raise BackendError(f'http_job: downloaded image for {job.id} is invalid: {e}') from None
            elif not is_media(part):
                raise BackendError(f'http_job: downloaded video for {job.id} is not a valid media container')
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
        return out
    def _local_resumed(self, job: JobSpec, prev: dict[str, Any] | None, worker_id: str='') -> RenderResult | None:
        if prev is None or self.force_resend or prev.get('status') != 'succeeded':
            return None
        out = self._out_path(job)
        if not (out.is_file() and prev.get('output_sha256') == sha256_file(out)):
            return None
        return RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata={'remote_id': prev.get('remote_id', ''), 'resumed': True,
          'worker_instance_id': worker_id or prev.get('worker_instance_id', '')})
    def _finalize_output(self, job: JobSpec, entry_id: str, remote_id: str, raw: bytes, est: Decimal, worker_id: str, *, resumed: bool, **ledger_extra: Any) -> RenderResult:
        if not raw:
            raise BackendError(f'http_job: remote job {remote_id} returned empty output')
        return ((out := self._write_output(job, raw)), self.ledger.update(entry_id, status='succeeded', output_sha256=sha256_file(out), **ledger_extra), RenderResult(
          job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata={'remote_id': remote_id, 'resumed': resumed, 'worker_instance_id': worker_id,
          'estimated_usd': str(est), 'max_usd': str(self.max_usd), 'api_key_env': self.api_key_env}))[-1]
    def submit(self, job: JobSpec, *, dry_run: bool | None=None) -> RenderResult:
        _ = (self.check(job), (est := self.estimate_cost(job)))
        if self.dry_run if dry_run is None else bool(dry_run):
            return RenderResult(job_id=job.id, backend=self.name, status='planned', metadata=self.estimate_report(job))
        _ = ((wf := self.workflow(job)), (req_hash := sha256_json(wf)), (prev := self.ledger.find(job_id=job.id, project=job.project, request_sha256=req_hash)))
        if (hit := self._local_resumed(job, prev, self.worker_instance_id)):
            return hit
        if self.max_usd <= 0 or est > self.max_usd:
            raise BudgetLimitError(f'{job.id}: estimated cost {est}' + f' USD exceeds --max-usd budget lock ({self.max_usd}' +
              ' USD); pass an explicit positive --max-usd limit to authorize spending')
        self._validate_url(self.submit_url, 'submit_url')
        if self.status_url_template:
            _ = ((probe_s := self.status_url_template.format(job_id='probe')), self._validate_url(probe_s, 'status_url_template'))
            if not self._same_origin(self.submit_url, probe_s):
                raise BackendError('http_job: status_url_template must share the exact scheme and host of submit_url')
        _ = ((origin := self._origin()), (cur_host := urllib.parse.urlsplit(origin).netloc), (auth_h := self._auth_headers()), (url_rotated := bool(prev and prev.get(
          'endpoint_host') and (prev.get('endpoint_host') != cur_host))), (worker_id := self.worker_instance_id))
        if not worker_id and (self.worker_protocol or url_rotated):
            worker_id = probe_worker_instance_id(origin, opener=self._open, headers=auth_h)
            if worker_id and prev and prev.get('worker_instance_id') and (prev['worker_instance_id'] != worker_id):
                prev = None
        if prev is not None and (not self.force_resend):
            if (hit := self._local_resumed(job, prev, worker_id)):
                return hit
            if self.worker_protocol or url_rotated:
                if (receipt := probe_worker_receipt(origin, req_hash, opener=self._open, headers=auth_h)):
                    st = str(receipt.get('status', '')).strip().lower()
                    if st in ('succeeded', 'completed', 'done'):
                        return (
                            (rid := str(receipt.get("job_id") or prev.get("remote_id") or req_hash[:12])),
                            self._finalize_output(job, prev["id"], rid, self._fetch_output(receipt), est, worker_id, resumed=True, endpoint_host=cur_host),
                        )[-1]
                    if st in ('queued', 'running', 'pending', 'processing'):
                        if (remote_id := str(receipt.get('job_id') or prev.get('remote_id') or '').strip()):
                            return self._poll_to_finish(job, prev['id'], remote_id, self._resolve_status_url(remote_id, receipt), est, worker_id, resumed=True)
                    if st in ('failed', 'error', 'canceled', 'cancelled'):
                        self.ledger.update(prev['id'], status='failed')
                        raise BackendError(f'http_job: prior remote job {job.id} failed on worker; pass force_resend=True to retry')
            if prev.get('status') == 'submitted' and prev.get('status_url') and self._same_origin(self.submit_url, prev['status_url']):
                return self._poll_to_finish(job, prev['id'], str(prev.get('remote_id', '')), prev['status_url'], est, worker_id, resumed=True)
            raise BackendError(f'http_job: {job.id} has prior ledger entry status=' + f"{prev.get('status')!r}" + '; refusing to double-submit without force_resend=True')
        _ = ((entry := self.ledger.begin(backend=self.name, job_id=job.id, project=job.project, request_payload=wf, usd=est, max_usd=self.max_usd, worker_instance_id=worker_id,
          endpoint_host=cur_host, force_resend=self.force_resend)), (wire := self._wire_payload(job)))
        if self.worker_protocol:
            wire['request_sha256'] = req_hash
        try:
            res = self._json_request('POST', self.submit_url, wire)
        except _HttpStatusError as e:
            _ = self.ledger.update(entry['id'], status='rejected') if e.code in _REJECTED_HTTP_CODES else None
            raise
        remote_id = str(res.get('job_id') or res.get('id') or res.get('request_id') or '').strip()
        if not remote_id:
            raise BackendError('http_job: submit endpoint did not return a job_id / id / request_id')
        return ((status_url := self._resolve_status_url(remote_id, res)), self._validate_url(status_url, 'status_url'), self.ledger.update(entry['id'], status='submitted',
          remote_id=remote_id, status_url=status_url), self._poll_to_finish(job, entry['id'], remote_id, status_url, est, worker_id, initial_state=res, resumed=False))[-1]
    def _poll_to_finish(self, job: JobSpec, entry_id: str, remote_id: str, status_url: str, est: Decimal, worker_id: str, *, initial_state: dict[str, Any] | None=None, resumed:
      bool=False) -> RenderResult:
        _ = ((deadline := (self._clock() + self.timeout_s)), (state := (initial_state if initial_state is not None else self._json_request('GET', status_url))))
        while True:
            st = str(state.get('status', '')).strip().lower()
            if st in ('succeeded', 'completed', 'done'):
                break
            if st in ('failed', 'error', 'canceled', 'cancelled'):
                _ = ((detail := mask_secret(str(state.get('error') or state.get('detail') or st), self._token())), self.ledger.update(entry_id, status='failed'))
                raise BackendError(f'http_job: remote job {remote_id} failed: {detail}')
            if self._clock() >= deadline:
                raise BackendError(f'http_job: remote job {remote_id} timed out after {self.timeout_s:g} s')
            _ = (self._sleep(self.poll_s), (state := self._json_request('GET', status_url)))
        return self._finalize_output(job, entry_id, remote_id, self._fetch_output(state), est, worker_id, resumed=resumed)
def validate_service_url(endpoint: str, path: str='', *, label: str='service', allow_local_gpu: bool=False) -> tuple[str, bool]:
    raw = (endpoint or '').strip()
    if not raw:
        raise BackendError(f'{label}: endpoint URL is required')
    u = urllib.parse.urlsplit(raw)
    if u.username or u.password:
        raise BackendError(f'{label}: endpoint URL must not embed credentials')
    if u.query or u.fragment:
        raise BackendError(f'{label}: endpoint URL must not contain query parameters or fragments')
    host = (u.hostname or '').lower()
    if not host:
        raise BackendError(f'{label}: endpoint URL missing host')
    is_loop = net_guard.is_local_host(host)
    if u.scheme == 'http':
        if not is_loop:
            raise BackendError(f'{label}: refused insecure non-local endpoint; remote endpoint must use https://')
    elif u.scheme != 'https':
        raise BackendError(f'{label}: unsupported URL scheme {u.scheme!r}')
    try:
        ipaddress.ip_address(host.strip('[]'))
    except ValueError:
        pass
    else:
        try:
            net_guard.validate_ip(host.strip('[]'), allow_local=is_loop)
        except net_guard.SSRFError as e:
            raise BackendError(f'{label}: {e}') from e
    if is_loop and local_gpu_disabled() and (not allow_local_gpu):
        raise BackendError(f"{label}: local loopback worker blocked ({raw.rstrip('/')}" + ') while local GPU is disabled (--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)')
    return ((base := raw.rstrip('/')), (full := (f"{base}/{path.lstrip('/')}" if path else base)), (full, is_loop))[-1]
def validate_api_key_env(api_key_env: str, *, label: str='service') -> str:
    env_name = (api_key_env or '').strip()
    if env_name and (not API_KEY_ENV_RX.fullmatch(env_name)):
        raise BackendError(f'{label}: invalid api_key_env {env_name!r} (must match API key whitelist)')
    return env_name
def post_media_json(
    url: str,
    payload: dict[str, Any],
    *,
    label: str = "service",
    accept: str = "application/octet-stream",
    token_env: str = "",
    strict_https_token: bool = False,
    timeout: float = 300.0,
    max_bytes: int = 512 * 1024 * 1024,
    json_b64_keys: tuple[str, ...] = (),
    opener: Callable[..., Any] | None = None,
) -> bytes:
    _ = ((headers := {'Content-Type': 'application/json', 'Accept': accept}), (tok := (os.environ.get(token_env, '').strip() if token_env else '')))
    if tok:
        if url.startswith('http://'):
            if strict_https_token:
                raise BackendError(f'{label}: refusing to send bearer token over plain HTTP')
        elif url.startswith('https://'):
            headers['Authorization'] = f'Bearer {tok}'
    _ = ((req := urllib.request.Request(url, data=json.dumps(payload, ensure_ascii=False).encode('utf-8'), headers=headers, method='POST')), (do_open := (opener or
      net_guard.urlopen_safe)))
    try:
        with do_open(req, timeout=timeout) as resp:
            _ = ((raw := resp.read(max_bytes + 1)), (hdrs := getattr(resp, 'headers', None)), (ctype := ((hdrs.get('Content-Type') if hdrs else '') or '').lower()))
    except urllib.error.HTTPError as e:
        raise BackendError(f'{label} HTTP {e.code}') from None
    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
        raise BackendError(f'{label} unreachable: {mask_secret(str(e), tok)}') from None
    except Exception as e:
        raise BackendError(f'{label} request failed: {mask_secret(str(e), tok)}') from None
    if len(raw) > max_bytes:
        raise BackendError(f'{label}: response exceeded {max_bytes} byte limit')
    if json_b64_keys and 'application/json' in ctype:
        try:
            obj = json.loads(raw.decode('utf-8'))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise BackendError(f'{label}: invalid JSON response: {e}') from None
        if not isinstance(obj, dict):
            raise BackendError(f'{label}: JSON response must be an object')
        b64 = next((obj.get(k) for k in json_b64_keys if isinstance(obj.get(k), str) and obj.get(k)), None)
        if not b64:
            raise BackendError(f'{label}: JSON response missing {json_b64_keys[0]}')
        try:
            raw = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as e:
            raise BackendError(f'{label}: invalid base64 payload: {e}') from None
    if not raw:
        raise BackendError(f'{label}: returned empty payload')
    return raw
def atomic_write_verified_media(raw: bytes, dest: Path, *, label: str='service', max_bytes: int=512 * 1024 * 1024, default_suffix: str='.mp4', verify_fn: Callable[[Path], Any] |
  None=None) -> tuple[Path, Any]:
    if not raw:
        raise BackendError(f'{label}: returned empty media payload')
    if len(raw) > max_bytes:
        raise BackendError(f'{label}: payload exceeds {max_bytes} byte limit')
    _ = ((out := Path(dest)), out.parent.mkdir(parents=True, exist_ok=True), (part := out.with_name(f'{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix or default_suffix}')))
    try:
        part.write_bytes(raw)
        if not is_media(part):
            raise BackendError(f'{label}: output {out.name} is not a valid media container')
        return ((meta := (verify_fn(part) if verify_fn is not None else None)), os.replace(part, out), (out, meta))[-1]
    finally:
        part.unlink(missing_ok=True)
class HTTPVideoWorkerBase:
    provider_id: str = 'worker'
    route_path: str = '/v1/process'
    max_bytes: int = 512 * 1024 * 1024
    def __init__(self, endpoint: str, *, api_key_env: str='', timeout_s: float=240.0):
        self.endpoint, self.is_loopback = validate_service_url(endpoint, label=self.provider_id)
        _ = (setattr(self, 'api_key_env', validate_api_key_env(api_key_env, label=self.provider_id)), setattr(self, 'timeout_s', float(timeout_s)))
    def _read_video_b64(self, source: Path) -> tuple[Path, str, str]:
        if self.is_loopback and local_gpu_disabled():
            raise BackendError(f'{self.provider_id}' + ': local loopback worker blocked while --no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1 is active')
        src = Path(source)
        if not src.is_file() or not is_media(src):
            raise BackendError(f'{self.provider_id}: invalid source clip {src.name}')
        if src.stat().st_size > self.max_bytes:
            raise BackendError(f'{self.provider_id}: source clip exceeds {self.max_bytes} byte limit')
        return (src, sha256_file(src), base64.b64encode(src.read_bytes()).decode('ascii'))
    def _post_video_payload(self, payload: dict[str, Any], *, json_b64_keys: tuple[str, ...]) -> bytes:
        return post_media_json(f'{self.endpoint}{self.route_path}', payload, label=self.provider_id, accept='application/octet-stream, video/mp4, application/json',
          token_env=self.api_key_env, strict_https_token=True, timeout=self.timeout_s, max_bytes=self.max_bytes, json_b64_keys=json_b64_keys)
QUEUE, PRICES = ('queue.fal.run', 'api.fal.ai')
ESTIMATE, MODEL, MEDIA, SECONDS = (f'https://{PRICES}/v1/models/pricing/estimate?expand=account_pricing', '(?a)[A-Za-z0-9][\\w.-]*(?:/[A-Za-z0-9][\\w.-]*)+',
  '(?:[a-z0-9-]+\\.)*fal\\.media', '\\d+(\\.\\d+)?s?')
WAIT_S, POLL_S, MAX_BYTES, MAX_ANSWER = (1800, 5, 512 * 1024 ** 2, 4 * 1024 ** 2)
_open = urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open
def usd(text: Any) -> Decimal:
    return parse_usd(text, field='USD', allow_zero=True)
def price_usd(text: Any) -> Decimal:
    if not (x := usd(text)):
        raise ValueError('a price has to be more than 0 US dollars')
    return x
def add_options(ap: argparse.ArgumentParser) -> None:
    _ = ((g := ap.add_argument_group('fal.ai, engine fal_video')), g.add_argument('--max-usd', type=usd, default=Decimal(0), metavar='USD',
      help='most that this brief may cost over all runs, by estimate; nothing is sent without it'), g.add_argument('--accept-usd', type=price_usd, metavar='USD',
      help='more than 0: you accept this price per clip where fal.ai gives no exact one; it is c' 'ounted in full'), g.add_argument('--force-resend', action='append', default=[],
      metavar='SHOT', help='send this shot again although it was sent before, which costs again; also for ComfyUI'))
def options(a: argparse.Namespace) -> dict[str, Any]:
    return {'max_usd': a.max_usd, 'accept_usd': a.accept_usd, 'force_resend': tuple(a.force_resend)}
class Ledger(AtomicJsonLedger):
    _damaged_hint = 'repair it, because it says what was paid for'
    def __init__(self, folder: Path | None=None):
        super().__init__(Path(folder or state_dir()) / 'fal_ledger.json')
    def last(self, key: str, job: str, project: str, request: str) -> dict | None:
        with self.edit() as rows:
            return sent(rows, key, job, project, request)
    def update(self, row: dict, **changes) -> dict:
        with self.edit() as rows:
            mine = next(r for r in rows if r['id'] == row['id'])
            mine |= changes
            return dict(mine)
def sent(rows: list[dict], key: str, job: str, project: str, request: str) -> dict | None:
    return next((r for r in reversed(rows) if r['status'] != 'rejected' and (r['key'] == key or (r['job'], r['project'], r['request']) == (job, project, request))), None)
def spent(rows: list[dict], project: str) -> Decimal:
    return AtomicJsonLedger.sum_usd(rows, project)
class FalVideoBackend(RenderBackend):
    name = 'fal_video'
    kinds = frozenset({'video'})
    def __init__(self, out, *, max_usd: Any=0, accept_usd: Any=None, force_resend: Collection[str]=(), sleep: Callable[[float], None]=time.sleep, clock: Callable[[], float]
      =time.monotonic):
        self.out, self.max, self.accept = (Path(out), usd(max_usd), None if accept_usd is None else price_usd(accept_usd))
        self.force, self.sleep, self.clock, self.ledger = (set(force_resend), sleep, clock, Ledger())
    def validate(self, job: JobSpec) -> list[str]:
        out, p = (super().validate(job), job.params)
        _ = (out.append('fal_video makes video from text only; leave start and end out') if job.frames else None, out.append('prompt is empty') if not job.prompt.strip() else
          None, out.append(f'unknown params {sorted(bad)}; fields of the model belong into params.input') if (bad := (set(p) - {'model', 'input', 'seconds'})) else None)
        model, given = (p.get('model'), p.get('input', {}))
        if not isinstance(model, str) or not re.fullmatch(MODEL, model) or 'text-to-video' not in model.split('/'):
            out.append('params.model has to be a text-to-video endpoint such as "fal-ai/wan-25-preview/text-to-video"')
        if not isinstance(given, dict):
            return [*out, 'params.input has to be an object']
        _ = (out.append(f'{sorted(twice)} of params.input come from the shot itself') if (twice := (given.keys() & {'prompt', 'negative_prompt'})) else None, out.append(
          f'params.input names files in {files}; fal_video makes video from text only') if (files := [k for k, v in given.items() if k.endswith(('_url', '_urls')) or re.search(
          '"(?:https?:|data:)', json.dumps(v), re.I)]) else None)
        length, need = (str(p.get('seconds', given.get('duration', ''))), job.num_frames / job.fps)
        _ = ((asked := str(given.get('duration', length))), out.append(f'params.seconds says {length} and params.input.duration {asked}' +
          '; leave params.seconds out when the model has a duration') if re.fullmatch(SECONDS, length) and re.fullmatch(SECONDS, asked) and (float(length.rstrip('s')) != float(
          asked.rstrip('s'))) else None)
        if not re.fullmatch(SECONDS, length):
            out.append('give the length of the clip as params.input.duration, or as params.seconds when the model has no such field')
        else:
            _ = out.append(f"the clip lasts {length.rstrip('s')} s and the shot needs {need:.2f} s") if float(length.rstrip('s')) + 1 / job.fps < need else None
        return out
    def workflow(self, job: JobSpec) -> dict:
        return ((text := ({'prompt': job.prompt} | ({'negative_prompt': job.negative_prompt} if job.negative_prompt else {}))), {'endpoint_id': job.params.get('model'), 'input': {
          **job.params.get('input', {}), **text}})[-1]
    def rights(self, job: JobSpec) -> dict[str, str]:
        return {'model': job.params['model'], 'commercial_use': 'unknown'}
    def _last(self, job: JobSpec) -> dict | None:
        return ((request := self.workflow(job)), self.ledger.last(cache_key(self.name, job, request), job.id, job.project, sha256_json(request)))[-1]
    def plan(self, job: JobSpec) -> RenderResult:
        _ = (self.check(job), (old := self._last(job)))
        with self.ledger.edit() as rows:
            paid = spent(rows, job.project)
        return RenderResult(job_id=job.id, backend=self.name, status='planned', metadata={'request': self.workflow(job), 'spent_usd': str(paid), 'sent_before': old and {k: old[k]
          for k in ('status', 'request_id', 'usd')}, 'note': 'The price is asked for right before sending.'})
    def _ask(self, method: str, url: str, body: dict | None=None, **headers: str) -> dict:
        u = urllib.parse.urlsplit(url)
        if u.scheme != 'https' or u.netloc not in (QUEUE, PRICES):
            raise BackendError('fal.ai: refused to send the key to another host')
        _ = ((data := (None if body is None else json.dumps(body, ensure_ascii=False).encode())), (req := urllib.request.Request(url, data, {'Authorization': f'Key {self._key()}',
          'User-Agent': f'reelforge/{__version__}', 'Accept': 'application/json', **({'Content-Type': 'application/json'} if data else {}), **headers}, method=method)))
        with _open(req, timeout=60) as r:
            got = json.loads(r.read(MAX_ANSWER))
        if not isinstance(got, dict):
            raise ValueError('the answer is no object')
        return got
    @staticmethod
    def _key() -> str:
        if not (key := os.environ.get('FAL_KEY', '').strip()):
            raise BackendError('fal.ai: set FAL_KEY')
        return key
    def _why(self, e: Exception) -> str:
        text = f'{type(e).__name__}: {e}'
        if isinstance(e, urllib.error.HTTPError):
            try:
                text = f"HTTP {e.code} {e.read(2000).decode('utf-8', 'replace')}"
            except (OSError, http.client.HTTPException):
                text = f'HTTP {e.code}'
        return ' '.join(text.replace(self._key(), '***').split())[:400]
    def price(self, request: dict) -> tuple[Decimal, str]:
        quote, why = (None, '')
        try:
            got = self._ask('POST', ESTIMATE, {'items': [request]})
            if got.get('cost_total') is not None and got.get('currency') == 'USD':
                quote = usd(got['cost_total'])
            if quote is not None and got.get('status') == 'complete' and (got.get('confidence') == 'exact'):
                return (quote, 'estimate')
            _ = ((item := (got.get('items') or [{}])[0]), (why := (f"status {got.get('status')}, confidence {got.get('confidence')}" + (f", {item['error'].get('type')}" if
              item.get('error') else ''))))
        except (OSError, http.client.HTTPException, ValueError, AttributeError, TypeError, KeyError) as e:
            why = self._why(e)
        about = f"fal.ai gives no exact price ({why}{(f', about {quote} USD' if quote is not None else '')})"
        if self.accept is None:
            raise BackendError(f'{about}; not sent. State what one clip may cost with --accept-usd to go on')
        if quote is not None and quote > self.accept:
            raise BackendError(f'{about}; that is more than --accept-usd {self.accept}; not sent')
        return (self.accept, 'accepted by you')
    def resume(self, job: JobSpec) -> RenderResult | None:
        old = self._last(job)
        if old is None or job.id in self.force:
            return None
        again = f'To send it again and pay again, use --force-resend {job.id}'
        if old['status'] == 'submitting':
            raise BackendError(f'{job.id}' + ' was sent to fal.ai or is being sent right now, and no answer is on record' + f"{(': ' + old['detail'] if old['detail'] else '')}" +
              f'. Look at the requests in your fal.ai dashboard first. {again}')
        if old['status'] == 'failed':
            raise BackendError(f"{job.id} failed at fal.ai, request {old['request_id']}: {old['detail']}. {again}")
        return self._collect(job, old)
    def submit(self, job: JobSpec) -> RenderResult:
        _ = (self.check(job), self._key())
        if (done := self.resume(job)):
            return done
        if not self.max:
            raise BackendError('fal.ai costs money: give a budget with --max-usd')
        request = self.workflow(job)
        cost, source = self.price(request)
        row = {'id': uuid.uuid4().hex, 'key': cache_key(self.name, job, request), 'request': sha256_json(request), 'job': job.id, 'project': job.project, 'model': request[
          'endpoint_id'], 'usd': str(cost), 'usd_source': source, 'time': int(time.time()), 'status': 'submitting', 'request_id': '', 'detail': ''}
        with self.ledger.edit() as rows:
            if job.id not in self.force and sent(rows, *(row[k] for k in ('key', 'job', 'project', 'request'))):
                raise BackendError(f'{job.id}' + ' was just sent by another run; not sent again. Run the same command again to fetch its clip')
            if (total := (spent(rows, job.project) + cost)) > self.max:
                raise BackendError(f'{job.id} costs {cost} USD, which brings {job.project} to {total}' + f' USD; --max-usd is {self.max}. Not sent')
            rows.append(row)
        try:
            got = self._ask('POST', f"https://{QUEUE}/{request['endpoint_id']}", request['input'], **{'X-Fal-No-Retry': '1'})
        except (urllib.error.HTTPError, OSError, http.client.HTTPException, ValueError) as e:
            why = self._why(e)
            if isinstance(e, urllib.error.HTTPError) and 400 <= e.code < 500 and (e.code not in (408, 499)):
                self.ledger.update(row, status='rejected', detail=why)
                raise BackendError(f'fal.ai refused {job.id}: {why}') from None
            self.ledger.update(row, detail=why)
            raise BackendError(f'{job.id}: no clear answer from fal.ai ({why}' + '); it may have been accepted and is not sent again') from None
        rid, urls = (str(got.get('request_id') or '')[:200], {k: str(got.get(k) or '') for k in ('status_url', 'response_url')})
        if not rid or not all(u.startswith(f'https://{QUEUE}/') for u in urls.values()):
            self.ledger.update(row, request_id=rid, detail='the answer has no usable request_id, status_url and response_url')
            raise BackendError(f'{job.id}: fal.ai answered without usable addresses, request ' + f"{rid or 'without an id'}; it is not sent again")
        return self._collect(job, self.ledger.update(row, status='submitted', request_id=rid, **urls))
    def _collect(self, job: JobSpec, row: dict) -> RenderResult:
        out, rid = (self.out / f'{job.id}.mp4', row['request_id'])
        facts = {'request_id': rid, 'model': row['model'], 'usd': row['usd'], 'usd_source': row['usd_source']}
        if not (row['status'] == 'succeeded' and out.is_file() and (sha256_file(out) == row.get('clip'))):
            _ = ((later := f'request {rid} is paid for and kept; run the same command again to fetch it'), (end := (self.clock() + WAIT_S)))
            try:
                while (state := self._poll(row['status_url'])).get('status') != 'COMPLETED':
                    if self.clock() >= end:
                        raise BackendError(f'{job.id} is not finished after {WAIT_S // 60} minutes; {later}')
                    self.sleep(POLL_S)
                if state.get('error'):
                    _ = ((why := ' '.join(f"{state.get('error_type') or ''} {state['error']}".split())[:400]), self.ledger.update(row, status='failed', detail=why))
                    raise BackendError(f'{job.id} failed at fal.ai, request {rid}: {why}')
                _ = ((video := self._ask('GET', row['response_url']).get('video')), (url := (video.get('url') if isinstance(video, dict) else None)))
                if not isinstance(url, str):
                    raise BackendError(f'{job.id}: the result has no video; {later}')
                try:
                    self._download(url, out, rid)
                except urllib.error.HTTPError as e:
                    raise BackendError(f'{job.id}: the clip could not be fetched, {self._why(e)}; {later}') from None
            except urllib.error.HTTPError as e:
                why = self._why(e)
                if e.code in (400, 422):
                    self.ledger.update(row, status='failed', detail=why)
                    raise BackendError(f'{job.id} failed at fal.ai, request {rid}: {why}') from None
                raise BackendError(f'{job.id}: {why}; {later}') from None
            except (OSError, http.client.HTTPException, ValueError) as e:
                raise BackendError(f'{job.id}: {self._why(e)}; {later}') from None
            self.ledger.update(row, status='succeeded', clip=sha256_file(out))
        return RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata=facts)
    def _poll(self, url: str) -> dict:
        try:
            return self._ask('GET', url)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
        except (OSError, http.client.HTTPException, ValueError):
            pass
        return {}
    def _download(self, url: str, out: Path, rid: str) -> None:
        u = urllib.parse.urlsplit(url)
        if u.scheme != 'https' or not re.fullmatch(MEDIA, u.netloc):
            host = re.sub('[^A-Za-z0-9.:-]', '?', u.netloc)[:100]
            raise BackendError(f'the clip of request {rid} lies on a host that is not fal.media: ' + f'{host}. It was not fetched and the shot is not sent again')
        self.out.mkdir(parents=True, exist_ok=True)
        part, size = (out.with_name(f'{out.name}.{os.getpid()}.part'), 0)
        try:
            with _open(urllib.request.Request(url, headers={'User-Agent': f'reelforge/{__version__}'}), timeout=60) as r, open(part, 'wb') as f:
                want = r.headers.get('Content-Length')
                while (data := r.read(1 << 20)):
                    if (size := (size + len(data))) > MAX_BYTES:
                        raise ValueError(f'the clip is larger than {MAX_BYTES >> 20} MB')
                    f.write(data)
            if want and size != int(want):
                raise ValueError(f'the download stopped at {size} of {want} bytes')
            if not is_media(part):
                raise ValueError('the download is no video')
            try:
                probe(part)
            except (RuntimeError, KeyError, ValueError):
                raise ValueError('the clip cannot be decoded') from None
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
