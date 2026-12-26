"""Unified idempotent write-ahead ledgers supporting atomic locks, budget caps, and worker URL-rotation resume.

Provides `AtomicJsonLedger` (shared by `CloudJobLedger` and `fal_video.Ledger`), `parse_usd`, and worker probes.
"""
from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from reelforge.media import atomic_write_json, sha256_json
from reelforge.publish.receipts import Receipts, state_dir

from .base import BackendError


class BudgetLimitError(BackendError):
    """Raised when estimated or cumulative project spend exceeds the configured --max-usd budget lock."""


def parse_usd(value: Any, *, field: str = "usd", allow_zero: bool = True) -> Decimal:
    """Validate and parse a finite non-negative (or strictly positive) USD Decimal."""
    try:
        dec = Decimal(str(value))
    except (InvalidOperation, ValueError):
        raise ValueError(f"{field} must be a non-negative USD amount, got {value!r}") from None
    if not dec.is_finite() or dec < 0 or (not allow_zero and dec == 0):
        raise ValueError(f"{field} must be a {'non-negative' if allow_zero else 'positive'} USD amount, got {value!r}")
    return dec


_to_usd = parse_usd


class AtomicJsonLedger:
    """Atomic, file-locked write-ahead JSON ledger storing `{"schema_version": 1, "requests": [...]}`."""

    _damaged_hint = "repair it before sending paid cloud jobs"

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = Receipts(self.path.parent)._lock

    def _load(self) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))["requests"]
            if not isinstance(rows, list):
                raise TypeError("requests must be a list")
            return rows
        except (ValueError, KeyError, TypeError):
            raise BackendError(f"{self.path.name} is damaged; {self._damaged_hint}") from None

    @contextmanager
    def edit(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock(self.path.stem, 30) as got:
            if not got:
                raise BackendError(f"{self.path.name} is locked by another process")
            rows = self._load()
            before = json.dumps(rows, sort_keys=True)
            yield rows
            if json.dumps(rows, sort_keys=True) != before:
                atomic_write_json(self.path, {"schema_version": 1, "requests": rows})

    @staticmethod
    def sum_usd(rows: list[dict[str, Any]], project: str) -> Decimal:
        """Total USD across all non-rejected requests for `project` (uncertain rows count as paid)."""
        return sum((parse_usd(r.get("usd", "0")) for r in rows if r.get("project") == project and r.get("status") != "rejected"), Decimal("0"))


class CloudJobLedger(AtomicJsonLedger):
    """Atomic, file-locked write-ahead ledger for remote cloud GPU and API jobs."""

    def __init__(self, path: Path | None = None):
        super().__init__(Path(path) if path is not None else (state_dir() / "cloud_ledger.json"))

    def spent_usd(self, project: str) -> Decimal:
        with self.edit() as rows:
            return self.sum_usd(rows, project)

    def find(self, *, job_id: str, project: str, request_sha256: str, worker_instance_id: str = "") -> dict[str, Any] | None:
        """Find latest non-rejected entry matching (job_id, project, request_sha256)."""
        with self.edit() as rows:
            for r in reversed(rows):
                if r.get("status") == "rejected":
                    continue
                if r.get("request_sha256") == request_sha256 and r.get("project") == project and r.get("job_id") == job_id:
                    if worker_instance_id and r.get("worker_instance_id") and r.get("worker_instance_id") != worker_instance_id:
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
        """Atomically verify non-duplicate + project budget and persist a `submitting` row BEFORE network dispatch."""
        if max_usd <= 0:
            raise BudgetLimitError(f"{job_id}: --max-usd budget lock ({max_usd} USD) must be positive to submit paid cloud jobs")
        if usd <= 0:
            raise ValueError(f"{job_id}: estimated USD cost must be positive, got {usd}")
        req_hash = sha256_json(request_payload)
        with self.edit() as rows:
            if not force_resend:
                for r in reversed(rows):
                    if r.get("status") != "rejected" and (r.get("request_sha256"), r.get("project"), r.get("job_id")) == (req_hash, project, job_id):
                        raise BackendError(
                            f"{job_id}: already recorded in {self.path.name} with status={r.get('status')!r}; "
                            "resume it or pass force_resend=True to pay again"
                        )
            already = self.sum_usd(rows, project)
            if already + usd > max_usd:
                raise BudgetLimitError(f"{job_id}: projected project spend {already + usd} USD exceeds --max-usd budget lock ({max_usd} USD)")
            now = round(time.time(), 3)
            row = {
                "id": uuid.uuid4().hex, "backend": backend, "job_id": job_id, "project": project,
                "request_sha256": req_hash, "worker_instance_id": worker_instance_id, "endpoint_host": endpoint_host,
                "remote_id": "", "status_url": "", "usd": str(usd), "status": "submitting", "output_sha256": "",
                "created_at": now, "updated_at": now,
            }
            rows.append(row)
            return dict(row)

    def update(self, entry_id: str, **changes: Any) -> dict[str, Any]:
        with self.edit() as rows:
            for r in rows:
                if r.get("id") == entry_id:
                    r.update(changes)
                    r["updated_at"] = round(time.time(), 3)
                    return dict(r)
        raise BackendError(f"cloud ledger entry {entry_id} not found")


def _probe_json(url: str, *, opener: Any, headers: dict[str, str] | None, timeout: float, max_bytes: int, raise_http: bool) -> dict[str, Any] | None:
    req = urllib.request.Request(url, headers={"Accept": "application/json", **(headers or {})}, method="GET")
    try:
        with opener(req, timeout=timeout) as r:
            obj = json.loads(r.read(max_bytes))
        return obj if isinstance(obj, dict) else None
    except urllib.error.HTTPError as e:
        if raise_http and e.code != 404:
            raise BackendError(f"worker receipt probe HTTP {e.code}") from None
        return None
    except (urllib.error.URLError, OSError, http.client.HTTPException, ValueError):
        return None


def probe_worker_receipt(base_url: str, request_sha256: str, *, opener: Any, headers: dict[str, str] | None = None, timeout: float = 15.0) -> dict[str, Any] | None:
    """Query `/reelforge/receipts/<request_sha256>` on a reconnected HTTPS worker after URL rotation."""
    url = base_url.rstrip("/") + f"/reelforge/receipts/{urllib.parse.quote(request_sha256, safe='')}"
    return _probe_json(url, opener=opener, headers=headers, timeout=timeout, max_bytes=1024 * 1024, raise_http=True)


def probe_worker_instance_id(base_url: str, *, opener: Any, headers: dict[str, str] | None = None, timeout: float = 10.0) -> str:
    """Read persistent `worker_instance_id` from `/reelforge/health` on a ReelForge HTTPS Worker."""
    obj = _probe_json(base_url.rstrip("/") + "/reelforge/health", opener=opener, headers=headers, timeout=timeout, max_bytes=65536, raise_http=False)
    if obj and isinstance(obj.get("worker_instance_id"), str):
        return obj["worker_instance_id"].strip()
    return os.environ.get("REELFORGE_WORKER_INSTANCE_ID", "").strip()
