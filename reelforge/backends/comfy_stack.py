"""Generic cloud/local ComfyUI model stack manager (`comfy-stack-manifest/v1`).

  reelforge comfy-stack plan --manifest MANIFEST.json --free-gb 120
  reelforge comfy-stack verify --manifest MANIFEST.json [--models-root DIR] [--remote]
  reelforge comfy-stack mount-yaml --manifest MANIFEST.json --models-root DIR [--hot-ssd-dir DIR] [--commercial-only]
  reelforge comfy-stack audit --manifest MANIFEST.json [--commercial-only] [--allow-l2-conditional]

Zero third-party HTTP dependencies (stdlib `urllib.request` only). Enforces exact 64-hex LFS SHA256
(`oid` / `sha256` dual compatibility), strict commercial license gating (`L1_COMMERCIAL_OK` /
`L2_CONDITIONAL` / `L3_NON_COMMERCIAL_ONLY`), non-destructive storage planning (never deletes existing
files), and priority-ordered `hot_ssd` + full 10-key ComfyUI `extra_model_paths.yaml` emission.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator

from reelforge.backends.base import Strict

SCHEMA_VERSION = "comfy-stack-manifest/v1"
DEFAULT_DRIVE_MODELS_DIR = "/content/drive/MyDrive/comfyui_models"
LicenseTier = Literal["L1_COMMERCIAL_OK", "L2_CONDITIONAL", "L3_NON_COMMERCIAL_ONLY"]
_HEX64 = re.compile(r"^[0-9a-fA-F]{64}$")
_HF_REPO_RX = re.compile(r"^[A-Za-z0-9._-]+/[A-Za-z0-9._-]+$")
_MOUNT_KEYS: tuple[tuple[str, str], ...] = (
    ("diffusion_models", "diffusion_models"),
    ("unet", "diffusion_models"),
    ("text_encoders", "text_encoders"),
    ("clip", "text_encoders"),
    ("vae", "vae"),
    ("loras", "loras"),
    ("clip_vision", "clip_vision"),
    ("audio_encoders", "audio_encoders"),
    ("wav2vec2", "wav2vec2"),
    ("model_patches", "model_patches"),
    ("controlnet", "controlnet"),
)


def default_manifest_path() -> Path:
    env_dir = os.environ.get("REELFORGE_MODELS_DIR", "").strip()
    base = Path(env_dir) if env_dir else Path(DEFAULT_DRIVE_MODELS_DIR)
    return base / "MANIFEST.json"


class ModelEntry(Strict):
    role_id: str = Field(min_length=1)
    tier: str = Field(min_length=1)
    hf_repo: str = Field(min_length=1)
    hf_revision: str = Field(min_length=7)
    hf_filename: str = Field(min_length=1)
    drive_rel_path: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    sha256: str = ""
    license_id: str = Field(min_length=1)
    license_tier: LicenseTier
    commercial_use: bool = False
    l2_terms_verified: bool = False
    verified_at_utc: str = ""

    @field_validator("sha256")
    @classmethod
    def _check_sha(cls, v: str) -> str:
        s = v.strip().lower()
        if s and not _HEX64.fullmatch(s):
            raise ValueError(f"sha256 must be 64 hex characters or empty, got {v!r}")
        return s


class ComfyStackManifest(Strict):
    schema_version: Literal["comfy-stack-manifest/v1"] = SCHEMA_VERSION
    generated_at_utc: str = ""
    pinned_custom_nodes: dict[str, str] = {}
    models: tuple[ModelEntry, ...] = ()


def load_manifest(manifest: Path | str | Mapping[str, Any] | ComfyStackManifest) -> ComfyStackManifest:
    if isinstance(manifest, ComfyStackManifest):
        return manifest
    if isinstance(manifest, Mapping):
        return ComfyStackManifest.model_validate(dict(manifest))
    p = Path(manifest)
    if not p.is_file():
        raise FileNotFoundError(f"manifest not found: {p}")
    return ComfyStackManifest.model_validate_json(p.read_bytes())


def parse_hf_lfs_sha256(item: Mapping[str, Any]) -> str:
    """Extract and assert a strict 64-hex SHA256 from HF paths-info response (supports both lfs.oid and lfs.sha256)."""
    lfs = item.get("lfs")
    if not isinstance(lfs, Mapping):
        raise ValueError(f"HF paths-info entry missing 'lfs' metadata: {item.get('path', '')!r}")
    raw = lfs.get("sha256") or lfs.get("oid") or ""
    hex_str = str(raw).strip().lower()
    if hex_str.startswith("sha256:"):
        hex_str = hex_str.removeprefix("sha256:")
    if len(hex_str) != 64 or not _HEX64.fullmatch(hex_str):
        raise ValueError(f"HF LFS hash must be 64 hex chars (got {raw!r})")
    return hex_str


def query_hf_paths_info(
    repo_id: str,
    paths: list[str],
    *,
    revision: str = "main",
    timeout_s: float = 30.0,
    token: str | None = None,
) -> list[dict[str, Any]]:
    """Query Hugging Face `POST /api/models/{repo}/paths-info/{revision}` using stdlib urllib only."""
    if not _HF_REPO_RX.fullmatch(repo_id):
        raise ValueError(f"invalid Hugging Face repo_id {repo_id!r}; expected 'owner/name'")
    if not revision or not revision.strip():
        raise ValueError("revision cannot be empty")
    rev_q = urllib.parse.quote(revision.strip(), safe="")
    url = f"https://huggingface.co/api/models/{repo_id}/paths-info/{rev_q}"
    body = json.dumps({"paths": paths, "expand": True}).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json", "User-Agent": "reelforge-comfy-stack/7.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"unexpected HF paths-info response type: {type(data).__name__}")
    return data


def audit_manifest(
    manifest: Path | str | Mapping[str, Any] | ComfyStackManifest,
    *,
    commercial_only: bool = False,
    allow_l2_conditional: bool = False,
) -> dict[str, Any]:
    """Audit manifest license compliance; commercial_only hard-blocks L3 and unverified L2 entries."""
    mf = load_manifest(manifest)
    allowed: list[str] = []
    blocked: list[dict[str, Any]] = []
    fails: list[str] = []

    for m in mf.models:
        if m.license_tier == "L1_COMMERCIAL_OK":
            allowed.append(m.role_id)
        elif m.license_tier == "L3_NON_COMMERCIAL_ONLY":
            if commercial_only:
                reason = f"L3_NON_COMMERCIAL_ONLY ({m.license_id}) forbidden in commercial_only mode"
                blocked.append({"role_id": m.role_id, "license_tier": m.license_tier, "reason": reason})
                fails.append(f"COMMERCIAL_LICENSE_BLOCKED: {m.role_id}: {reason}")
            else:
                allowed.append(m.role_id)
        else:  # L2_CONDITIONAL
            if commercial_only:
                if allow_l2_conditional and m.l2_terms_verified:
                    allowed.append(m.role_id)
                else:
                    reason = (
                        "L2_CONDITIONAL requires --allow-l2-conditional AND l2_terms_verified=true"
                        if not allow_l2_conditional
                        else "L2_CONDITIONAL entry has l2_terms_verified=false"
                    )
                    blocked.append({"role_id": m.role_id, "license_tier": m.license_tier, "reason": reason})
                    fails.append(f"COMMERCIAL_LICENSE_BLOCKED: {m.role_id}: {reason}")
            else:
                allowed.append(m.role_id)

    return {
        "schema_version": mf.schema_version,
        "commercial_only": commercial_only,
        "allow_l2_conditional": allow_l2_conditional,
        "total_models": len(mf.models),
        "allowed_roles": allowed,
        "blocked": blocked,
        "fails": fails,
        "verdict": "FAIL" if fails else "PASS",
    }


def plan_stack_storage(
    manifest: Path | str | Mapping[str, Any] | ComfyStackManifest,
    *,
    free_gb: float,
    buffer_gb: float = 20.0,
    existing_rel_paths: Iterable[str] = (),
    tiers: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Pre-flight storage planner checking free_gb with >= buffer_gb safety margin; NEVER deletes existing files."""
    if free_gb < 0 or buffer_gb < 0:
        raise ValueError("free_gb and buffer_gb must be non-negative")
    mf = load_manifest(manifest)
    existing = {str(p).replace("\\", "/") for p in existing_rel_paths}
    tier_set = set(tiers) if tiers is not None else None

    to_download: list[dict[str, Any]] = []
    already_present: list[str] = []
    need_bytes = 0
    for m in mf.models:
        if tier_set is not None and m.tier not in tier_set:
            continue
        rel = m.drive_rel_path.replace("\\", "/")
        if rel in existing:
            already_present.append(m.role_id)
            continue
        need_bytes += int(m.size_bytes)
        to_download.append({
            "role_id": m.role_id,
            "tier": m.tier,
            "drive_rel_path": rel,
            "size_gb": round(m.size_bytes / (1024 ** 3), 3),
        })

    need_gb = need_bytes / (1024 ** 3)
    required_free_gb = need_gb + float(buffer_gb)
    ok = float(free_gb) >= required_free_gb
    fails = [] if ok else [
        f"INSUFFICIENT_FREE_STORAGE: need {need_gb:.2f} GB + {buffer_gb:.1f} GB buffer = {required_free_gb:.2f} GB, "
        f"only {free_gb:.2f} GB free (auto-deletion is strictly forbidden; request human cleanup approval)"
    ]
    return {
        "free_gb": round(float(free_gb), 2),
        "buffer_gb": round(float(buffer_gb), 2),
        "needed_gb": round(need_gb, 3),
        "required_free_gb": round(required_free_gb, 3),
        "deletions_allowed": False,
        "already_present": already_present,
        "to_download": to_download,
        "fails": fails,
        "verdict": "PASS" if ok else "FAIL",
    }


def build_mount_yaml(
    manifest: Path | str | Mapping[str, Any] | ComfyStackManifest,
    *,
    models_root: Path | str,
    hot_ssd_dir: Path | str | None = None,
    commercial_only: bool = False,
    allow_l2_conditional: bool = False,
) -> str:
    """Emit ComfyUI extra_model_paths.yaml with optional priority-1 hot_ssd block and 10+ model folder mappings."""
    mf = load_manifest(manifest)
    if commercial_only:
        audit = audit_manifest(mf, commercial_only=True, allow_l2_conditional=allow_l2_conditional)
        # Commercial mode physically excludes noncommercial_lab_only paths and warns/filters non-commercial entries
        noncommercial_present = [
            m.drive_rel_path for m in mf.models if "noncommercial_lab_only" in m.drive_rel_path.replace("\\", "/")
        ]
    else:
        audit = None
        noncommercial_present = []

    root_str = str(models_root).replace("\\", "/").rstrip("/")
    doc: dict[str, Any] = {}
    if hot_ssd_dir is not None and str(hot_ssd_dir).strip():
        hot_str = str(hot_ssd_dir).replace("\\", "/").rstrip("/")
        doc["hot_ssd"] = {
            "base_path": hot_str,
            "is_default": False,
            **{k: folder for k, folder in _MOUNT_KEYS},
        }
    drive_block: dict[str, Any] = {"base_path": root_str, "is_default": False}
    for k, folder in _MOUNT_KEYS:
        drive_block[k] = folder
    if not commercial_only:
        drive_block["noncommercial_lab_only"] = "noncommercial_lab_only"
    doc["drive_models"] = drive_block

    header = [
        f"# Generated by reelforge comfy-stack ({mf.schema_version})",
        f"# commercial_only={commercial_only} allow_l2_conditional={allow_l2_conditional}",
    ]
    if commercial_only and noncommercial_present:
        header.append(f"# Physically excluded {len(noncommercial_present)} noncommercial_lab_only/ path(s)")
    if audit is not None and audit["blocked"]:
        header.append(f"# Blocked roles in commercial_only mode: {', '.join(b['role_id'] for b in audit['blocked'])}")
    return "\n".join(header) + "\n" + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)


def verify_manifest(
    manifest: Path | str | Mapping[str, Any] | ComfyStackManifest,
    *,
    models_root: Path | str | None = None,
    check_remote: bool = False,
) -> dict[str, Any]:
    """Verify manifest schema, 64-hex SHA256s, optional local disk files, and optional remote HF LFS OIDs."""
    mf = load_manifest(manifest)
    fails: list[str] = []
    checked: list[dict[str, Any]] = []
    root = Path(models_root) if models_root is not None else None

    for m in mf.models:
        entry_res: dict[str, Any] = {"role_id": m.role_id, "drive_rel_path": m.drive_rel_path, "ok": True}
        if not m.sha256:
            entry_res["ok"] = False
            fails.append(f"MISSING_SHA256: {m.role_id} has empty sha256")
        if root is not None:
            fp = root / m.drive_rel_path
            if not fp.is_file():
                entry_res["ok"] = False
                fails.append(f"MISSING_FILE: {m.role_id} not found at {fp}")
            else:
                sz = fp.stat().st_size
                if m.size_bytes and sz != m.size_bytes:
                    entry_res["ok"] = False
                    fails.append(f"SIZE_MISMATCH: {m.role_id} expected {m.size_bytes} bytes, got {sz}")
                h = hashlib.sha256()
                with fp.open("rb") as fh:
                    for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                        h.update(chunk)
                actual = h.hexdigest()
                entry_res["disk_sha256"] = actual
                if m.sha256 and actual != m.sha256:
                    entry_res["ok"] = False
                    fails.append(f"SHA256_MISMATCH: {m.role_id} disk={actual[:16]} != manifest={m.sha256[:16]}")
        if check_remote:
            try:
                items = query_hf_paths_info(m.hf_repo, [m.hf_filename], revision=m.hf_revision)
                if not items:
                    entry_res["ok"] = False
                    fails.append(f"REMOTE_MISSING: {m.hf_repo}/{m.hf_filename}@{m.hf_revision}")
                else:
                    remote_sha = parse_hf_lfs_sha256(items[0])
                    entry_res["remote_sha256"] = remote_sha
                    if m.sha256 and remote_sha != m.sha256:
                        entry_res["ok"] = False
                        fails.append(f"REMOTE_SHA_MISMATCH: {m.role_id} remote={remote_sha[:16]} != manifest={m.sha256[:16]}")
            except (urllib.error.URLError, OSError, ValueError) as e:
                entry_res["ok"] = False
                fails.append(f"REMOTE_QUERY_ERROR: {m.role_id}: {e}")
        checked.append(entry_res)

    return {
        "schema_version": mf.schema_version,
        "models_checked": len(checked),
        "entries": checked,
        "fails": fails,
        "verdict": "FAIL" if fails else "PASS",
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge comfy-stack", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--manifest", type=Path, default=None)
    p_plan.add_argument("--free-gb", type=float, required=True)
    p_plan.add_argument("--buffer-gb", type=float, default=20.0)

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--manifest", type=Path, default=None)
    p_ver.add_argument("--models-root", type=Path, default=None)
    p_ver.add_argument("--remote", action="store_true")

    p_mnt = sub.add_parser("mount-yaml")
    p_mnt.add_argument("--manifest", type=Path, default=None)
    p_mnt.add_argument("--models-root", type=Path, default=Path(DEFAULT_DRIVE_MODELS_DIR))
    p_mnt.add_argument("--hot-ssd-dir", type=Path, default=None)
    p_mnt.add_argument("--commercial-only", action="store_true")
    p_mnt.add_argument("--allow-l2-conditional", action="store_true")
    p_mnt.add_argument("--out", type=Path, default=None)

    p_aud = sub.add_parser("audit")
    p_aud.add_argument("--manifest", type=Path, default=None)
    p_aud.add_argument("--commercial-only", action="store_true")
    p_aud.add_argument("--allow-l2-conditional", action="store_true")

    a = ap.parse_args(argv)
    mf_path = a.manifest or default_manifest_path()
    try:
        if a.cmd == "plan":
            r = plan_stack_storage(mf_path, free_gb=a.free_gb, buffer_gb=a.buffer_gb)
            print(json.dumps(r, ensure_ascii=False, indent=1))
            return 1 if r["fails"] else 0
        if a.cmd == "verify":
            r = verify_manifest(mf_path, models_root=a.models_root, check_remote=a.remote)
            print(json.dumps(r, ensure_ascii=False, indent=1))
            return 1 if r["fails"] else 0
        if a.cmd == "mount-yaml":
            text = build_mount_yaml(
                mf_path, models_root=a.models_root, hot_ssd_dir=a.hot_ssd_dir,
                commercial_only=a.commercial_only, allow_l2_conditional=a.allow_l2_conditional,
            )
            if a.out is not None:
                a.out.parent.mkdir(parents=True, exist_ok=True)
                a.out.write_text(text, encoding="utf-8")
            else:
                print(text, end="")
            return 0
        r = audit_manifest(mf_path, commercial_only=a.commercial_only, allow_l2_conditional=a.allow_l2_conditional)
        print(json.dumps(r, ensure_ascii=False, indent=1))
        return 1 if r["fails"] else 0
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
