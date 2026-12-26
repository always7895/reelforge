"""Shared SSRF-guarded HTTP JSON/media adapter helpers for TTS, Music, LipSync, Matting, and Enhance workers.

Consolidates URL validation, --no-local-gpu loopback locks, API key whitelist + HTTPS-only bearer forwarding,
secret-masked error handling, JSON base64/binary decoding, and atomic `.part` + `is_media()` writes in one place.
"""
from __future__ import annotations

import base64
import binascii
import http.client
import ipaddress
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from reelforge import net_guard
from reelforge.backends.base import BackendError
from reelforge.backends.http_job import mask_secret
from reelforge.backends.registry import local_gpu_disabled
from reelforge.media import is_media, sha256_file
from reelforge.providers import API_KEY_ENV_RX


def validate_service_url(
    endpoint: str,
    path: str = "",
    *,
    label: str = "service",
    allow_local_gpu: bool = False,
) -> tuple[str, bool]:
    """Validate an adapter endpoint URL against SSRF, credential/query injection, and --no-local-gpu."""
    raw = (endpoint or "").strip()
    if not raw:
        raise BackendError(f"{label}: endpoint URL is required")
    u = urllib.parse.urlsplit(raw)
    if u.username or u.password:
        raise BackendError(f"{label}: endpoint URL must not embed credentials")
    if u.query or u.fragment:
        raise BackendError(f"{label}: endpoint URL must not contain query parameters or fragments")
    host = (u.hostname or "").lower()
    if not host:
        raise BackendError(f"{label}: endpoint URL missing host")
    is_loop = net_guard.is_local_host(host)
    if u.scheme == "http":
        if not is_loop:
            raise BackendError(f"{label}: refused insecure non-local endpoint; remote endpoint must use https://")
    elif u.scheme != "https":
        raise BackendError(f"{label}: unsupported URL scheme {u.scheme!r}")
    try:
        ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        pass
    else:
        try:
            net_guard.validate_ip(host.strip("[]"), allow_local=is_loop)
        except net_guard.SSRFError as e:
            raise BackendError(f"{label}: {e}") from e
    if is_loop and local_gpu_disabled() and not allow_local_gpu:
        raise BackendError(
            f"{label}: local loopback worker blocked ({raw.rstrip('/')}) while local GPU is disabled "
            "(--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)"
        )
    base = raw.rstrip("/")
    full = f"{base}/{path.lstrip('/')}" if path else base
    return full, is_loop


def validate_api_key_env(api_key_env: str, *, label: str = "service") -> str:
    env_name = (api_key_env or "").strip()
    if env_name and not API_KEY_ENV_RX.fullmatch(env_name):
        raise BackendError(f"{label}: invalid api_key_env {env_name!r} (must match API key whitelist)")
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
    """POST JSON payload via net_guard, enforce size cap, optionally unwrap base64 JSON response, and mask secrets."""
    headers = {"Content-Type": "application/json", "Accept": accept}
    tok = os.environ.get(token_env, "").strip() if token_env else ""
    if tok:
        if url.startswith("http://"):
            if strict_https_token:
                raise BackendError(f"{label}: refusing to send bearer token over plain HTTP")
        elif url.startswith("https://"):
            headers["Authorization"] = f"Bearer {tok}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    do_open = opener or net_guard.urlopen_safe
    try:
        with do_open(req, timeout=timeout) as resp:
            raw = resp.read(max_bytes + 1)
            hdrs = getattr(resp, "headers", None)
            ctype = ((hdrs.get("Content-Type") if hdrs else "") or "").lower()
    except urllib.error.HTTPError as e:
        raise BackendError(f"{label} HTTP {e.code}") from None
    except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
        raise BackendError(f"{label} unreachable: {mask_secret(str(e), tok)}") from None
    except Exception as e:
        raise BackendError(f"{label} request failed: {mask_secret(str(e), tok)}") from None
    if len(raw) > max_bytes:
        raise BackendError(f"{label}: response exceeded {max_bytes} byte limit")
    if json_b64_keys and "application/json" in ctype:
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as e:
            raise BackendError(f"{label}: invalid JSON response: {e}") from None
        if not isinstance(obj, dict):
            raise BackendError(f"{label}: JSON response must be an object")
        b64 = next((obj.get(k) for k in json_b64_keys if isinstance(obj.get(k), str) and obj.get(k)), None)
        if not b64:
            raise BackendError(f"{label}: JSON response missing {json_b64_keys[0]}")
        try:
            raw = base64.b64decode(b64, validate=True)
        except (binascii.Error, ValueError) as e:
            raise BackendError(f"{label}: invalid base64 payload: {e}") from None
    if not raw:
        raise BackendError(f"{label}: returned empty payload")
    return raw


def atomic_write_verified_media(
    raw: bytes,
    dest: Path,
    *,
    label: str = "service",
    max_bytes: int = 512 * 1024 * 1024,
    default_suffix: str = ".mp4",
    verify_fn: Callable[[Path], Any] | None = None,
) -> tuple[Path, Any]:
    """Write media bytes to a unique `.part` file, verify container via is_media() / verify_fn, then atomically replace."""
    if not raw:
        raise BackendError(f"{label}: returned empty media payload")
    if len(raw) > max_bytes:
        raise BackendError(f"{label}: payload exceeds {max_bytes} byte limit")
    out = Path(dest)
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix or default_suffix}")
    try:
        part.write_bytes(raw)
        if not is_media(part):
            raise BackendError(f"{label}: output {out.name} is not a valid media container")
        meta = verify_fn(part) if verify_fn is not None else None
        os.replace(part, out)
        return out, meta
    finally:
        part.unlink(missing_ok=True)


class HTTPVideoWorkerBase:
    """Shared base for Stage 3.5 enhance & matting HTTP workers (endpoint/key validation, loopback lock, bounded b64 upload)."""

    provider_id: str = "worker"
    route_path: str = "/v1/process"
    max_bytes: int = 512 * 1024 * 1024

    def __init__(self, endpoint: str, *, api_key_env: str = "", timeout_s: float = 240.0):
        self.endpoint, self.is_loopback = validate_service_url(endpoint, label=self.provider_id)
        self.api_key_env = validate_api_key_env(api_key_env, label=self.provider_id)
        self.timeout_s = float(timeout_s)

    def _read_video_b64(self, source: Path) -> tuple[Path, str, str]:
        if self.is_loopback and local_gpu_disabled():
            raise BackendError(
                f"{self.provider_id}: local loopback worker blocked while --no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1 is active"
            )
        src = Path(source)
        if not src.is_file() or not is_media(src):
            raise BackendError(f"{self.provider_id}: invalid source clip {src.name}")
        if src.stat().st_size > self.max_bytes:
            raise BackendError(f"{self.provider_id}: source clip exceeds {self.max_bytes} byte limit")
        return src, sha256_file(src), base64.b64encode(src.read_bytes()).decode("ascii")

    def _post_video_payload(self, payload: dict[str, Any], *, json_b64_keys: tuple[str, ...]) -> bytes:
        return post_media_json(
            f"{self.endpoint}{self.route_path}",
            payload,
            label=self.provider_id,
            accept="application/octet-stream, video/mp4, application/json",
            token_env=self.api_key_env,
            strict_https_token=True,
            timeout=self.timeout_s,
            max_bytes=self.max_bytes,
            json_b64_keys=json_b64_keys,
        )
