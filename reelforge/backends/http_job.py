"""Generic async cloud HTTP Submit+Poll backend (Modal, Replicate, fal, RunPod, Kling, Runway, Luma, or custom workers).

Enforces positive --max-usd budget locks, atomic write-ahead CloudJobLedger (with URL-rotation resume),
net_guard SSRF/loopback protections, and allowlisted HTTPS-only credential forwarding.
"""
from __future__ import annotations

import base64
import http.client
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

from reelforge.media import is_media, read_image, sha256_file, sha256_json
from reelforge.net_guard import build_safe_opener, is_local
from reelforge.providers import API_KEY_ENV_RX, KNOWN_CLOUD_PLATFORMS, validate_safe_url

from .base import BackendError, JobSpec, RenderBackend, RenderResult
from .cloud_ledger import BudgetLimitError, CloudJobLedger, parse_usd, probe_worker_instance_id, probe_worker_receipt

DEFAULT_API_KEY_ENV = "REELFORGE_HTTP_JOB_API_KEY"
DEFAULT_COST_USD = Decimal("0.25")
MAX_RESPONSE_BYTES = 256 * 1024 * 1024
_REJECTED_HTTP_CODES = frozenset({400, 401, 402, 403, 404, 405, 406, 409, 410, 413, 415, 422})
_to_usd = parse_usd


class _HttpStatusError(BackendError):
    def __init__(self, code: int, msg: str):
        super().__init__(msg)
        self.code = code


def mask_secret(text: str, secret: str | None) -> str:
    """Replace any occurrence of the API token and strip Authorization headers from error text."""
    out = text.replace(secret, "***") if secret else text
    out = re.sub(r"(?i)(authorization\s*[:=]\s*(?:bearer|token|key)\s+)\S+", r"\1***", out)
    return " ".join(out.split())[:500]


class HttpJobBackend(RenderBackend):
    name = "http_job"
    kinds = frozenset({"video", "image", "scene3d", "fx"})

    def __init__(
        self,
        out_dir: Path,
        *,
        submit_url: str | None = None,
        status_url_template: str | None = None,
        api_key_env: str | None = None,
        auth_scheme: str | None = None,
        cost_per_job_usd: Any = None,
        max_usd: Any = Decimal("0.0"),
        dry_run: bool = False,
        allow_loopback: bool = False,
        timeout_s: float = 1800.0,
        poll_s: float = 2.0,
        opener: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        ledger: CloudJobLedger | None = None,
        worker_instance_id: str = "",
        worker_protocol: bool = False,
        force_resend: bool = False,
    ):
        self.out_dir = Path(out_dir)
        self.submit_url = (submit_url if submit_url is not None else os.environ.get("REELFORGE_HTTP_JOB_SUBMIT_URL", "")).strip()
        self.status_url_template = (status_url_template if status_url_template is not None else os.environ.get("REELFORGE_HTTP_JOB_STATUS_URL", "")).strip()
        env_name = (api_key_env or os.environ.get("REELFORGE_HTTP_JOB_API_KEY_ENV") or DEFAULT_API_KEY_ENV).strip()
        if not API_KEY_ENV_RX.fullmatch(env_name):
            raise ValueError(f"api_key_env {env_name!r} is outside the allowed provider env prefix whitelist")
        self.api_key_env = env_name
        self.auth_scheme = (auth_scheme or os.environ.get("REELFORGE_HTTP_JOB_AUTH_SCHEME") or "Bearer").strip()
        raw_cost = cost_per_job_usd if cost_per_job_usd is not None else os.environ.get("REELFORGE_HTTP_JOB_COST_USD", DEFAULT_COST_USD)
        self.cost_per_job_usd = parse_usd(raw_cost, field="cost_per_job_usd", allow_zero=False)
        self.max_usd = parse_usd(max_usd, field="max_usd", allow_zero=True)
        self.dry_run, self.allow_loopback = bool(dry_run), bool(allow_loopback)
        self.timeout_s, self.poll_s = float(timeout_s), float(poll_s)
        self._open, self._sleep, self._clock = opener or build_safe_opener().open, sleep, clock
        self.ledger = ledger or CloudJobLedger()
        self.worker_instance_id = worker_instance_id.strip()
        self.worker_protocol = bool(worker_protocol or self.worker_instance_id)
        self.force_resend = bool(force_resend)

    @classmethod
    def for_platform(cls, platform_id: str, out_dir: Path, **kwargs: Any) -> HttpJobBackend:
        """Instantiate an idempotent budget-locked HttpJobBackend from KNOWN_CLOUD_PLATFORMS."""
        key = platform_id.strip().lower()
        if key not in KNOWN_CLOUD_PLATFORMS:
            raise ValueError(f"unknown cloud platform {platform_id!r}")
        prof = KNOWN_CLOUD_PLATFORMS[key]
        if prof.integration_mode in ("staged_ingest", "batch_notebook"):
            raise ValueError(f"platform {platform_id!r} uses {prof.integration_mode} (not direct HTTP queue): {prof.tos_note}")
        custom_base, custom_submit, custom_status = kwargs.pop("base_url", None), kwargs.pop("submit_url", None), kwargs.pop("status_url_template", None)
        if prof.default_base_url and prof.integration_mode in ("official_api", "openai_compatible"):
            want = urllib.parse.urlsplit(prof.default_base_url)
            for override in (custom_base, custom_submit, custom_status):
                if override:
                    got = urllib.parse.urlsplit(str(override).strip())
                    if (got.scheme, got.netloc) != (want.scheme, want.netloc):
                        raise ValueError(
                            f"platform {platform_id!r}: refusing to override official origin {want.scheme}://{want.netloc} "
                            f"(prevents forwarding {prof.api_key_env} to another host)"
                        )
        base = custom_base or prof.default_base_url
        if not base and not custom_submit:
            raise ValueError(f"platform {platform_id!r} needs an explicit base_url (e.g. your Modal/Colab Pro HTTPS endpoint)")
        submit_path, status_path = kwargs.pop("submit_path", "/v1/jobs"), kwargs.pop("status_path", "/v1/jobs/{job_id}")
        return cls(
            out_dir,
            submit_url=custom_submit or (base.rstrip("/") + "/" + submit_path.lstrip("/")),
            status_url_template=custom_status or (base.rstrip("/") + "/" + status_path.lstrip("/")),
            api_key_env=kwargs.pop("api_key_env", None) or prof.api_key_env or DEFAULT_API_KEY_ENV,
            worker_protocol=kwargs.pop("worker_protocol", prof.integration_mode == "comfy_worker"),
            **kwargs,
        )

    def _token(self) -> str:
        return os.environ.get(self.api_key_env, "").strip()

    def _validate_url(self, url: str, label: str, *, allow_loopback_here: bool | None = None) -> None:
        allow_lb = self.allow_loopback if allow_loopback_here is None else allow_loopback_here
        validate_safe_url(url, f"http_job: {label}", allow_query=True, allow_loopback=allow_lb, block_local_gpu=True, error_cls=BackendError)

    @staticmethod
    def _same_origin(url_a: str, url_b: str) -> bool:
        a, b = urllib.parse.urlsplit(url_a), urllib.parse.urlsplit(url_b)
        return (a.scheme, a.netloc) == (b.scheme, b.netloc)

    def estimate_cost(self, job: JobSpec) -> Decimal:
        """Estimate positive job cost in USD prior to submission; job.params cannot lower unit cost below floor."""
        unit_cost = parse_usd(job.params.get("cost_per_job_usd", self.cost_per_job_usd), field="cost_per_job_usd", allow_zero=False)
        if unit_cost < self.cost_per_job_usd:
            raise ValueError(f"params.cost_per_job_usd ({unit_cost}) cannot be lower than configured floor ({self.cost_per_job_usd})")
        units_raw = job.params.get("cost_units", 1)
        if isinstance(units_raw, bool) or not isinstance(units_raw, (int, float, Decimal)) or float(units_raw) <= 0:
            raise ValueError("params.cost_units must be a positive number")
        est = (unit_cost * Decimal(str(units_raw))).quantize(Decimal("0.0001"))
        if est <= 0:
            raise ValueError("estimated job cost must be positive (> 0.0000 USD)")
        return est

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        if not job.prompt.strip() and not job.params.get("payload"):
            out.append("prompt or params.payload is required")
        try:
            self.estimate_cost(job)
        except ValueError as e:
            out.append(str(e))
        return out

    def workflow(self, job: JobSpec) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "job_id": job.id, "project": job.project, "kind": job.kind, "prompt": job.prompt,
            "negative_prompt": job.negative_prompt, "width": job.width, "height": job.height,
            "fps": job.fps, "num_frames": job.num_frames, "seed": job.seed,
        }
        if job.frames is not None:
            frames_d: dict[str, Any] = {"start_sha256": job.frames.start_sha256, "start_name": job.frames.start.name}
            if job.frames.end is not None:
                frames_d |= {"end_sha256": job.frames.end_sha256, "end_name": job.frames.end.name}
            payload["frames"] = frames_d
        if job.refs:
            payload["refs"] = [{"name": r.path.name, "sha256": r.sha256 or (sha256_file(r.path) if r.path.is_file() else "")} for r in job.refs]
        if isinstance(extra := job.params.get("payload"), dict):
            payload["input"] = extra
        return payload

    def _wire_payload(self, job: JobSpec) -> dict[str, Any]:
        body = self.workflow(job)
        if job.frames is not None and job.frames.start.is_file():
            body["start_image_b64"] = base64.b64encode(job.frames.start.read_bytes()).decode("ascii")
            if job.frames.end is not None and job.frames.end.is_file():
                body["end_image_b64"] = base64.b64encode(job.frames.end.read_bytes()).decode("ascii")
        if job.refs:
            body["ref_images_b64"] = [base64.b64encode(r.path.read_bytes()).decode("ascii") for r in job.refs if r.path.is_file()]
        return body

    def estimate_report(self, job: JobSpec) -> dict[str, Any]:
        est = self.estimate_cost(job)
        return {
            "dry_run": True, "job_id": job.id, "estimated_usd": str(est), "max_usd": str(self.max_usd),
            "within_budget": self.max_usd > 0 and est <= self.max_usd, "api_key_env": self.api_key_env,
            "api_key_set": bool(self._token()), "submit_host": urllib.parse.urlsplit(self.submit_url).netloc if self.submit_url else "",
            "payload": self.workflow(job),
        }

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata=self.estimate_report(job))

    def _auth_headers(self, url: str | None = None) -> dict[str, str]:
        target = url if url is not None else self.submit_url
        tok = self._token()
        if tok and target.startswith("https://"):
            return {"Authorization": f"{self.auth_scheme} {tok}" if self.auth_scheme else tok}
        return {}

    def _request(self, method: str, url: str, body: dict[str, Any] | None = None, *, send_auth: bool = True) -> bytes:
        token = self._token()
        headers: dict[str, str] = {"Accept": "application/json", **(self._auth_headers(url) if send_auth else {})}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with self._open(req, timeout=min(self.timeout_s, 120.0)) as r:
                raw = r.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise BackendError(f"http_job: response exceeded {MAX_RESPONSE_BYTES >> 20} MB limit")
                return raw
        except urllib.error.HTTPError as e:
            try:
                said = e.read(1000).decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):
                said = ""
            raise _HttpStatusError(e.code, f"http_job: HTTP {e.code} {mask_secret(said, token)}") from None
        except (OSError, http.client.HTTPException) as e:
            raise BackendError(f"http_job: request failed: {mask_secret(str(e), token)}") from None

    def _json_request(self, method: str, url: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        try:
            obj = json.loads(self._request(method, url, body=body, send_auth=True))
        except ValueError:
            raise BackendError("http_job: endpoint returned invalid JSON") from None
        if not isinstance(obj, dict):
            raise BackendError("http_job: endpoint returned non-object JSON")
        return obj

    def _resolve_status_url(self, remote_id: str, submit_res: dict[str, Any]) -> str:
        if isinstance(s_url := submit_res.get("status_url"), str) and s_url.strip():
            cand = s_url.strip()
        elif self.status_url_template:
            cand = self.status_url_template.format(job_id=urllib.parse.quote(remote_id, safe=""))
        else:
            raise BackendError("http_job: set REELFORGE_HTTP_JOB_STATUS_URL or return status_url from submit endpoint")
        if not self._same_origin(self.submit_url, cand):
            raise BackendError("http_job: status_url points to a different origin; refused")
        return cand

    def _fetch_output(self, status_res: dict[str, Any]) -> bytes:
        if isinstance(b64 := status_res.get("output_base64"), str) and b64:
            try:
                return base64.b64decode(b64, validate=True)
            except ValueError:
                raise BackendError("http_job: invalid output_base64 payload") from None
        url = status_res.get("output_url") or (status_res.get("output", {}).get("url") if isinstance(status_res.get("output"), dict) else None)
        if not isinstance(url, str) or not url.strip():
            raise BackendError("http_job: completed job returned neither output_url nor output_base64")
        url = url.strip()
        self._validate_url(url, "output_url", allow_loopback_here=self.allow_loopback and is_local(self.submit_url))
        return self._request("GET", url, body=None, send_auth=self._same_origin(self.submit_url, url) and url.startswith("https://"))

    def _origin(self) -> str:
        u = urllib.parse.urlsplit(self.submit_url)
        return f"{u.scheme}://{u.netloc}"

    def _out_path(self, job: JobSpec) -> Path:
        return self.out_dir / f"{job.id}{'.png' if job.kind == 'image' else '.mp4'}"

    def _write_output(self, job: JobSpec, raw: bytes) -> Path:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out = self._out_path(job)
        part = out.with_name(f"{out.stem}.part{out.suffix}")
        try:
            part.write_bytes(raw)
            if job.kind == "image":
                try:
                    read_image(part)
                except (ValueError, OSError) as e:
                    raise BackendError(f"http_job: downloaded image for {job.id} is invalid: {e}") from None
            elif not is_media(part):
                raise BackendError(f"http_job: downloaded video for {job.id} is not a valid media container")
            os.replace(part, out)
        finally:
            part.unlink(missing_ok=True)
        return out

    def _local_resumed(self, job: JobSpec, prev: dict[str, Any] | None, worker_id: str = "") -> RenderResult | None:
        if prev is None or self.force_resend or prev.get("status") != "succeeded":
            return None
        out = self._out_path(job)
        if not (out.is_file() and prev.get("output_sha256") == sha256_file(out)):
            return None
        return RenderResult(
            job_id=job.id, backend=self.name, status="succeeded", outputs=(out,),
            metadata={"remote_id": prev.get("remote_id", ""), "resumed": True, "worker_instance_id": worker_id or prev.get("worker_instance_id", "")},
        )

    def _finalize_output(
        self, job: JobSpec, entry_id: str, remote_id: str, raw: bytes, est: Decimal, worker_id: str, *, resumed: bool, **ledger_extra: Any,
    ) -> RenderResult:
        if not raw:
            raise BackendError(f"http_job: remote job {remote_id} returned empty output")
        out = self._write_output(job, raw)
        self.ledger.update(entry_id, status="succeeded", output_sha256=sha256_file(out), **ledger_extra)
        return RenderResult(
            job_id=job.id, backend=self.name, status="succeeded", outputs=(out,),
            metadata={"remote_id": remote_id, "resumed": resumed, "worker_instance_id": worker_id,
                      "estimated_usd": str(est), "max_usd": str(self.max_usd), "api_key_env": self.api_key_env},
        )

    def submit(self, job: JobSpec, *, dry_run: bool | None = None) -> RenderResult:
        self.check(job)
        est = self.estimate_cost(job)
        if self.dry_run if dry_run is None else bool(dry_run):
            return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata=self.estimate_report(job))

        wf = self.workflow(job)
        req_hash = sha256_json(wf)
        prev = self.ledger.find(job_id=job.id, project=job.project, request_sha256=req_hash)
        if hit := self._local_resumed(job, prev, self.worker_instance_id):
            return hit

        if self.max_usd <= 0 or est > self.max_usd:
            raise BudgetLimitError(
                f"{job.id}: estimated cost {est} USD exceeds --max-usd budget lock ({self.max_usd} USD); "
                "pass an explicit positive --max-usd limit to authorize spending"
            )

        self._validate_url(self.submit_url, "submit_url")
        if self.status_url_template:
            probe_s = self.status_url_template.format(job_id="probe")
            self._validate_url(probe_s, "status_url_template")
            if not self._same_origin(self.submit_url, probe_s):
                raise BackendError("http_job: status_url_template must share the exact scheme and host of submit_url")

        origin = self._origin()
        cur_host = urllib.parse.urlsplit(origin).netloc
        auth_h = self._auth_headers()
        url_rotated = bool(prev and prev.get("endpoint_host") and prev.get("endpoint_host") != cur_host)
        worker_id = self.worker_instance_id
        if not worker_id and (self.worker_protocol or url_rotated):
            worker_id = probe_worker_instance_id(origin, opener=self._open, headers=auth_h)
            if worker_id and prev and prev.get("worker_instance_id") and prev["worker_instance_id"] != worker_id:
                prev = None

        if prev is not None and not self.force_resend:
            if hit := self._local_resumed(job, prev, worker_id):
                return hit
            if self.worker_protocol or url_rotated:
                if receipt := probe_worker_receipt(origin, req_hash, opener=self._open, headers=auth_h):
                    st = str(receipt.get("status", "")).strip().lower()
                    if st in ("succeeded", "completed", "done"):
                        rid = str(receipt.get("job_id") or prev.get("remote_id") or req_hash[:12])
                        return self._finalize_output(job, prev["id"], rid, self._fetch_output(receipt), est, worker_id, resumed=True, endpoint_host=cur_host)
                    if st in ("queued", "running", "pending", "processing"):
                        if remote_id := str(receipt.get("job_id") or prev.get("remote_id") or "").strip():
                            return self._poll_to_finish(job, prev["id"], remote_id, self._resolve_status_url(remote_id, receipt), est, worker_id, resumed=True)
                    if st in ("failed", "error", "canceled", "cancelled"):
                        self.ledger.update(prev["id"], status="failed")
                        raise BackendError(f"http_job: prior remote job {job.id} failed on worker; pass force_resend=True to retry")
            if prev.get("status") == "submitted" and prev.get("status_url") and self._same_origin(self.submit_url, prev["status_url"]):
                return self._poll_to_finish(job, prev["id"], str(prev.get("remote_id", "")), prev["status_url"], est, worker_id, resumed=True)
            raise BackendError(f"http_job: {job.id} has prior ledger entry status={prev.get('status')!r}; refusing to double-submit without force_resend=True")

        entry = self.ledger.begin(
            backend=self.name, job_id=job.id, project=job.project, request_payload=wf, usd=est, max_usd=self.max_usd,
            worker_instance_id=worker_id, endpoint_host=cur_host, force_resend=self.force_resend,
        )
        wire = self._wire_payload(job)
        if self.worker_protocol:
            wire["request_sha256"] = req_hash
        try:
            res = self._json_request("POST", self.submit_url, wire)
        except _HttpStatusError as e:
            if e.code in _REJECTED_HTTP_CODES:
                self.ledger.update(entry["id"], status="rejected")
            raise
        remote_id = str(res.get("job_id") or res.get("id") or res.get("request_id") or "").strip()
        if not remote_id:
            raise BackendError("http_job: submit endpoint did not return a job_id / id / request_id")
        status_url = self._resolve_status_url(remote_id, res)
        self._validate_url(status_url, "status_url")
        self.ledger.update(entry["id"], status="submitted", remote_id=remote_id, status_url=status_url)
        return self._poll_to_finish(job, entry["id"], remote_id, status_url, est, worker_id, initial_state=res, resumed=False)

    def _poll_to_finish(
        self, job: JobSpec, entry_id: str, remote_id: str, status_url: str, est: Decimal, worker_id: str,
        *, initial_state: dict[str, Any] | None = None, resumed: bool = False,
    ) -> RenderResult:
        deadline = self._clock() + self.timeout_s
        state = initial_state if initial_state is not None else self._json_request("GET", status_url)
        while True:
            st = str(state.get("status", "")).strip().lower()
            if st in ("succeeded", "completed", "done"):
                break
            if st in ("failed", "error", "canceled", "cancelled"):
                detail = mask_secret(str(state.get("error") or state.get("detail") or st), self._token())
                self.ledger.update(entry_id, status="failed")
                raise BackendError(f"http_job: remote job {remote_id} failed: {detail}")
            if self._clock() >= deadline:
                raise BackendError(f"http_job: remote job {remote_id} timed out after {self.timeout_s:g} s")
            self._sleep(self.poll_s)
            state = self._json_request("GET", status_url)
        return self._finalize_output(job, entry_id, remote_id, self._fetch_output(state), est, worker_id, resumed=resumed)
