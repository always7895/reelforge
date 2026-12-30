"""Free disk space and manage workspace hygiene safely. Without --apply it only lists candidates.

  reelforge clean out                                            preview: legacy runs/cache/temp older than 30 days
  reelforge clean out --preset workspace                         preview smart backups/scratch/redundant + runs/cache/temp
  reelforge clean out --preset workspace --quarantine --apply    move safely to .reelforge_quarantine/<run_id>/
  reelforge clean out --restore <run_id>                         restore every file from a quarantine batch
  reelforge clean out --purge-quarantine --older-than-days 14    permanently delete expired quarantine batches

Everything not explicitly eligible stays protected: every film_A.mp4 / film_B.mp4, HOLD reports,
publish_report_*.json, provenance.json, publish/, receipts, .git/, locked folders, and every file
referenced by brief.json, manifest*.json, timeline*.json, report.json, storyboard.json, *_INDEX*.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from pydantic import Field

from reelforge import plugins
from reelforge.backends.base import Quiet
from reelforge.backends.registry import BACKENDS
from reelforge.media import atomic_write_json, sha256_file
from reelforge.publish.receipts import state_dir

LEGACY_CATEGORIES = ("runs", "cache", "temp", "downloads")
SMART_CATEGORIES = ("backups", "scratch", "redundant")
CATEGORIES = (*LEGACY_CATEGORIES, *SMART_CATEGORIES)
WORKSPACE_PRESET = ("runs", "cache", "temp", "backups", "scratch", "redundant")
QUARANTINE_DIRNAME = ".reelforge_quarantine"
MANIFEST_NAME = "quarantine_manifest.json"
DAY = 86400
MINUTE = 60

SOUND = re.compile(r"(?:score|bed|bed_foley|mix|voiceover|master)_[AB]\.wav|master_[AB]\.made\.json")
# as Encoder, assemble(), atomic_write_text() and the download of fal_video name them
LEFTOVER = re.compile(r".+\.[0-9a-f]{8}\.(?:tmp|part\.mp4(?:\.log)?)|.+\.mp4\.(?:log|\d+\.part)")
STOCK = re.compile(r"(?:search-)?[0-9a-f]{32}\.(?:json|mp4)|[0-9a-f]{32}\.\d+\.part")

BACKUP_RX = re.compile(
    r"^(.+?)(?:\.bak(?:[._-][A-Za-z0-9._-]+)?|\.orig|\.old|~)$",
    re.IGNORECASE,
)
BACKUP_PRIMARY_EXT_EXCLUSIONS = frozenset({
    "mp4", "mov", "mkv", "wav", "mp3", "flac", "png", "jpg", "jpeg", "webp",
    "json", "py", "js", "ts", "md", "csv", "txt", "yaml", "yml",
})
SCRATCH_DIR_NAMES = frozenset({"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"})
SCRATCH_DIR_RX = re.compile(r"^(?:_tmp.*|\.tmp.*|tmp_.*)$", re.IGNORECASE)
SCRATCH_FILE_RX = re.compile(r"^(?:.*\.(?:pyc|pyo|tmp)|_tmp_.*)$", re.IGNORECASE)
LOCK_NAMES = frozenset({"_flow_lock.d", ".lock", "_pause_all.flag"})
REDUNDANT_DRAFT_RX = re.compile(
    r"(?:_archived|_rejected)(?:[._-][A-Za-z0-9._-]*)?\.(?:mp4|mov|mkv|webm|wav|mp3|png|jpg|jpeg|webp)$",
    re.IGNORECASE,
)
HARD_PROTECT_FILE_RX = re.compile(
    r"^(?:film_[AB]\.mp4|film_[AB]\.(?:made|timeline)\.json|publish_report_.*\.json|provenance\.json)$",
    re.IGNORECASE,
)
SHIELD_MANIFEST_RX = re.compile(
    r"^(?:brief\.json|manifest.*\.json|provenance\.json|timeline.*\.json|.*_index.*\.json|report\.json|.*_report.*\.json|publish_report.*\.json|storyboard\.json)$",
    re.IGNORECASE,
)
WIN_RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)
HARD_SKIP_DIRS = frozenset({".git", "publish", QUARANTINE_DIRNAME})


class Item(NamedTuple):
    category: str
    path: Path
    size: int
    reason: str = ""


class AutoCleanPolicy(Quiet):
    """Policy controlling post-pipeline automatic quarantine cleanup."""
    enabled: bool = False
    quarantine: bool = True
    keep_backups: int = Field(default=1, ge=0, le=20)
    min_age_minutes: float = Field(default=60.0, ge=0.0)
    categories: tuple[str, ...] = ("temp", "scratch", "backups")
    purge_quarantine_days: int | None = Field(default=None, ge=1)


def _json(path: Path) -> dict[str, Any]:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _names(x: Any) -> Iterator[str]:
    """The last part of every string in JSON. Relative paths vary by cwd, so names are compared too."""
    if isinstance(x, str):
        stripped = x.strip()
        if stripped and len(stripped) < 1024:
            yield re.split(r"[\\/]", stripped)[-1].casefold()
    elif isinstance(x, dict):
        for y in x.values():
            yield from _names(y)
    elif isinstance(x, list):
        for y in x:
            yield from _names(y)


def _is_link_or_junction(path: Path) -> bool:
    """True when path is a symlink or Windows junction / reparse point."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        reparse = getattr(st, "st_file_attributes", 0) & 0x400  # FILE_ATTRIBUTE_REPARSE_POINT
        if reparse:
            return True
        return path.resolve() != path.parent.resolve() / path.name
    except OSError:
        return True


def _own(folder: Path) -> bool:
    """A real directory (never a symlink or Windows junction)."""
    return folder.is_dir() and not _is_link_or_junction(folder)


def _files(folder: Path) -> list[Path]:
    """Plain files directly inside this real folder (no symlinks)."""
    if not _own(folder):
        return []
    return sorted(p for p in folder.iterdir() if p.is_file() and not _is_link_or_junction(p))


def _inside_root(root: Path, target: Path) -> bool:
    """Ensure target resolves strictly inside root (prevents traversal & symlink escapes)."""
    try:
        root_r = root.resolve()
        tgt_r = target.resolve()
        tgt_r.relative_to(root_r)
        return tgt_r != root_r
    except (OSError, ValueError):
        return False


def _validate_run_id(run_id: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", run_id):
        raise ValueError(f"unsafe quarantine run_id: {run_id!r}")
    if run_id.casefold() in WIN_RESERVED_NAMES:
        raise ValueError(f"reserved device name in quarantine run_id: {run_id!r}")
    return run_id


def _has_active_lock(folder: Path) -> bool:
    """True if folder or any nested non-symlink subfolder holds an active lock / in-progress marker."""
    try:
        for cur, subdirs, files_list in os.walk(folder, followlinks=False):
            cp = Path(cur)
            if _is_link_or_junction(cp):
                subdirs[:] = []
                continue
            for nm in (*subdirs, *files_list):
                low = nm.casefold()
                if low in LOCK_NAMES or low.endswith(".lock") or low.endswith(".inprogress"):
                    return True
            subdirs[:] = [d for d in subdirs if not _is_link_or_junction(cp / d)]
    except OSError:
        return True
    return False


def _locked_roots(root: Path) -> list[Path]:
    """Collect directories directly guarded by an active lock / in-progress marker."""
    locked: list[Path] = []

    def _has_local_lock(folder: Path) -> bool:
        try:
            return any(
                (low := p.name.casefold()) in LOCK_NAMES or low.endswith(".lock") or low.endswith(".inprogress")
                for p in folder.iterdir()
            )
        except OSError:
            return True

    def _walk(cur: Path) -> None:
        if not _own(cur) or cur.name in HARD_SKIP_DIRS:
            return
        if _has_local_lock(cur):
            locked.append(cur.resolve())
            return
        for child in cur.iterdir():
            if _own(child) and child.name not in HARD_SKIP_DIRS:
                _walk(child)

    _walk(root)
    return locked


def _is_under_locked(path: Path, locked: list[Path]) -> bool:
    try:
        rp = path.resolve()
    except OSError:
        return True
    for lr in locked:
        if rp == lr or lr in rp.parents:
            return True
    return False


def build_referenced_shield(root: Path) -> tuple[set[str], set[str]]:
    """Scan manifests under root and return (protected_basenames_lower, protected_resolved_paths_lower)."""
    names: set[str] = set()
    paths: set[str] = set()

    def _collect_strings(obj: Any, base_dir: Path) -> None:
        if isinstance(obj, str):
            s = obj.strip()
            if not s or len(s) >= 1024:
                return
            base = re.split(r"[\\/]", s)[-1].casefold()
            if base:
                names.add(base)
            if "/" in s or "\\" in s or "." in base:
                cand = Path(s)
                with_base = cand if cand.is_absolute() else (base_dir / cand)
                try:
                    if with_base.exists():
                        paths.add(str(with_base.resolve()).casefold())
                except OSError:
                    pass
        elif isinstance(obj, dict):
            for v in obj.values():
                _collect_strings(v, base_dir)
        elif isinstance(obj, list):
            for v in obj:
                _collect_strings(v, base_dir)

    def _walk(cur: Path) -> None:
        if not _own(cur) or cur.name in (".git", QUARANTINE_DIRNAME):
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for p in entries:
            if _is_link_or_junction(p):
                continue
            if p.is_file() and SHIELD_MANIFEST_RX.fullmatch(p.name):
                paths.add(str(p.resolve()).casefold())
                data = _json(p)
                if data:
                    _collect_strings(data, cur)
            elif p.is_dir() and p.name not in (".git", QUARANTINE_DIRNAME):
                _walk(p)

    _walk(root)
    return names, paths


def _is_shielded(path: Path, shielded_names: set[str], shielded_paths: set[str]) -> bool:
    if HARD_PROTECT_FILE_RX.fullmatch(path.name):
        return True
    if path.name.casefold() in shielded_names:
        return True
    try:
        if str(path.resolve()).casefold() in shielded_paths:
            return True
    except OSError:
        return True
    parts_low = {pt.casefold() for pt in path.parts}
    return bool(parts_low & HARD_SKIP_DIRS)


def projects(root: Path) -> list[Path]:
    """Folders in which autopilot has worked: root itself and those in it."""
    here = [root, *sorted(p for p in root.iterdir() if _own(p))]
    return [p for p in here if (p / "brief.json").is_file() and any((p / f).is_file() for f in ("report.json", "draft_report.json", "storyboard.json"))]


# ---------- Legacy category scanners (100% backward compatible) ----------
def _runs(project: Path) -> Iterator[tuple[Path, ...]]:
    yield from ((p,) for p in _files(project) if re.fullmatch(r"draft_(?:[AB]\.mp4|report\.json)", p.name))
    report = _json(project / "report.json")
    stages = report.get("stages")
    if report.get("status") in ("FAIL", "WAITING") and isinstance(stages, list) and stages and isinstance(stages[-1], dict) and stages[-1].get("name", "publish") != "publish":
        yield (project / "report.json",)


def _cache(project: Path) -> Iterator[tuple[Path, ...]]:
    yield from ((p,) for p in _files(project) if SOUND.fullmatch(p.name))
    ucache = project / "cache"
    if _own(ucache):
        yield from ((p,) for p in _files(ucache))
    clips = project / "clips"
    for p in _files(clips) if _own(clips) else ():
        if p.name.endswith(".fit.mp4"):
            mark = p.with_suffix(".json")
            if _json(mark).get("clip") == sha256_file(p):
                yield p, mark
        elif p.suffix == ".mp4":
            mark, job = p.with_suffix(".done.json"), p.with_suffix(".job.json")
            engine = BACKENDS.get(str(_json(job).get("engine")))
            if engine and engine.free and _json(job).get("engine") and _json(mark).get("clip") == sha256_file(p):
                yield p, mark, job


def _temp(project: Path) -> Iterator[tuple[Path, ...]]:
    for folder in (project, project / "clips", project / "voice", project / "publish"):
        yield from ((p,) for p in (_files(folder) if folder == project or _own(folder) else ()) if LEFTOVER.fullmatch(p.name))


def _downloads() -> Iterator[tuple[Path, ...]]:
    stock, sources = state_dir() / "stock", state_dir() / "sources"
    yield from ((p,) for p in (_files(stock) if _own(stock) else ()) if STOCK.fullmatch(p.name))
    for mark in sorted(sources.glob("*/*/source.json")) if _own(sources) else ():
        if _own(mark.parent) and _own(mark.parent.parent):
            yield mark, *(p for p in _files(mark.parent) if p != mark)


# ---------- Smart v7.1.0 category scanners ----------
def _scan_backups(
    root: Path,
    *,
    keep_backups: int,
    min_age_s: float,
    now: float,
    locked: list[Path],
    shielded_names: set[str],
    shielded_paths: set[str],
) -> list[Item]:
    """Group backup files by base stem; keep newest `keep_backups` and NEVER delete if primary file is missing."""
    groups: dict[tuple[Path, str], list[Path]] = {}
    out: list[Item] = []

    def _walk(cur: Path) -> None:
        if not _own(cur) or cur.name in HARD_SKIP_DIRS or _is_under_locked(cur, locked):
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for p in entries:
            if _is_link_or_junction(p):
                continue
            if p.is_dir():
                _walk(p)
            elif p.is_file():
                m = BACKUP_RX.fullmatch(p.name)
                if not m:
                    continue
                # Avoid misclassifying e.g. foo.bak.mp4 as a backup of foo
                tail_ext = p.name.rsplit(".", 1)[-1].casefold() if "." in p.name else ""
                if tail_ext in BACKUP_PRIMARY_EXT_EXCLUSIONS and ".bak." in p.name.casefold():
                    continue
                stem = m.group(1)
                primary = cur / stem
                # Hard safety invariant: NEVER delete a backup if its primary file is absent
                if not primary.is_file():
                    continue
                if _is_shielded(p, shielded_names, shielded_paths):
                    continue
                groups.setdefault((cur, stem), []).append(p)

    _walk(root)
    for (_folder, stem), baks in sorted(groups.items()):
        # Sort newest first by mtime (tie-break by name descending)
        baks_sorted = sorted(baks, key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
        for p in baks_sorted[keep_backups:]:
            try:
                st = p.stat()
            except OSError:
                continue
            if now - st.st_mtime < min_age_s:
                continue
            out.append(Item("backups", p, st.st_size, f"excess backup of {stem} (keep={keep_backups})"))
    return out


def _scan_scratch(
    root: Path,
    *,
    min_age_s: float,
    now: float,
    locked: list[Path],
    shielded_names: set[str],
    shielded_paths: set[str],
) -> list[Item]:
    """Find aged residual _tmp*/tmp_*/__pycache__/.pytest_cache/*.pyc scratch files safely."""
    out: list[Item] = []

    def _dir_has_fresh_file(d: Path) -> bool:
        try:
            for cur, subdirs, files_list in os.walk(d, followlinks=False):
                cp = Path(cur)
                if _is_link_or_junction(cp):
                    subdirs[:] = []
                    continue
                if now - cp.stat().st_mtime < min_age_s:
                    return True
                for nm in files_list:
                    fp = cp / nm
                    if not _is_link_or_junction(fp) and now - fp.stat().st_mtime < min_age_s:
                        return True
                subdirs[:] = [sd for sd in subdirs if not _is_link_or_junction(cp / sd)]
        except OSError:
            return True
        return False

    def _collect_dir_files(d: Path, reason: str) -> None:
        if not _own(d) or _is_under_locked(d, locked) or _has_active_lock(d) or _dir_has_fresh_file(d):
            return
        try:
            entries = sorted(d.iterdir())
        except OSError:
            return
        for p in entries:
            if _is_link_or_junction(p) or _is_shielded(p, shielded_names, shielded_paths):
                continue
            if p.is_dir():
                _collect_dir_files(p, reason)
            elif p.is_file():
                try:
                    st = p.stat()
                except OSError:
                    continue
                if now - st.st_mtime >= min_age_s:
                    out.append(Item("scratch", p, st.st_size, reason))

    def _walk(cur: Path) -> None:
        if not _own(cur) or cur.name in HARD_SKIP_DIRS or _is_under_locked(cur, locked):
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for p in entries:
            if _is_link_or_junction(p) or p.name in HARD_SKIP_DIRS:
                continue
            if p.is_dir():
                if _is_under_locked(p, locked):
                    continue
                if p.name in SCRATCH_DIR_NAMES or SCRATCH_DIR_RX.fullmatch(p.name):
                    # Respect age of the directory itself and every child inside
                    try:
                        if now - p.stat().st_mtime >= min_age_s:
                            _collect_dir_files(p, f"scratch dir {p.name}")
                    except OSError:
                        pass
                else:
                    _walk(p)
            elif p.is_file():
                if not SCRATCH_FILE_RX.fullmatch(p.name) or _is_shielded(p, shielded_names, shielded_paths):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if now - st.st_mtime >= min_age_s:
                    out.append(Item("scratch", p, st.st_size, f"scratch file {p.name}"))

    _walk(root)
    return out


def _scan_redundant(
    root: Path,
    *,
    min_age_s: float,
    now: float,
    locked: list[Path],
    shielded_names: set[str],
    shielded_paths: set[str],
) -> list[Item]:
    """Find archived/rejected drafts and exact SHA256 duplicates strictly outside the Referenced-Asset Shield."""
    out: list[Item] = []
    seen_paths: set[Path] = set()
    by_size: dict[int, list[Path]] = {}

    def _walk(cur: Path) -> None:
        if not _own(cur) or cur.name in HARD_SKIP_DIRS or _is_under_locked(cur, locked):
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for p in entries:
            if _is_link_or_junction(p) or p.name in HARD_SKIP_DIRS:
                continue
            if p.is_dir():
                if not (p.name in SCRATCH_DIR_NAMES or SCRATCH_DIR_RX.fullmatch(p.name)):
                    _walk(p)
            elif p.is_file():
                if _is_shielded(p, shielded_names, shielded_paths):
                    continue
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_size == 0 or now - st.st_mtime < min_age_s:
                    continue
                if REDUNDANT_DRAFT_RX.search(p.name):
                    out.append(Item("redundant", p, st.st_size, "archived/rejected draft"))
                    seen_paths.add(p)
                else:
                    by_size.setdefault(st.st_size, []).append(p)

    _walk(root)

    # Exact SHA256 duplicate detection (shielded copies act as canonical anchor, unreferenced duplicates are flagged)
    for sz, group in sorted(by_size.items()):
        if sz < 16:
            continue
        by_hash: dict[str, list[Path]] = {}
        for p in group:
            try:
                h = sha256_file(p)
            except OSError:
                continue
            by_hash.setdefault(h, []).append(p)
        for h, dupes in by_hash.items():
            if not dupes:
                continue
            # Also check if any shielded file already holds this exact hash+size
            if len(dupes) == 1:
                if _is_hash_shielded(h, sz, root, shielded_names, shielded_paths):
                    cand = dupes[0]
                    if cand not in seen_paths and not _is_shielded(cand, shielded_names, shielded_paths):
                        out.append(Item("redundant", cand, sz, f"duplicate sha256={h[:12]} of shielded asset"))
                        seen_paths.add(cand)
                continue
            # Prefer keeping the earliest-created / shallowest / lexicographically first file
            dupes_sorted = sorted(dupes, key=lambda p: (len(p.parts), p.stat().st_mtime, p.name))
            canonical = dupes_sorted[0]
            keep_first = not _is_hash_shielded(h, sz, root, shielded_names, shielded_paths)
            for extra in (dupes_sorted[1:] if keep_first else dupes_sorted):
                if extra not in seen_paths and not _is_shielded(extra, shielded_names, shielded_paths):
                    reason = f"duplicate sha256={h[:12]} of {'shielded asset' if not keep_first else canonical.name}"
                    out.append(Item("redundant", extra, sz, reason))
                    seen_paths.add(extra)
    return out


def _is_hash_shielded(
    digest: str,
    size_bytes: int,
    root: Path,
    shielded_names: set[str],
    shielded_paths: set[str],
) -> bool:
    """True when at least one shielded or hard-protected file under root already matches (size_bytes, sha256)."""
    candidates: set[Path] = {Path(sp_str) for sp_str in shielded_paths}
    for nm in ("film_A.mp4", "film_B.mp4"):
        for cur, subdirs, files_list in os.walk(root, followlinks=False):
            cp = Path(cur)
            if _is_link_or_junction(cp) or cp.name in (".git", QUARANTINE_DIRNAME):
                subdirs[:] = []
                continue
            if nm in files_list:
                candidates.add(cp / nm)
    for sp in candidates:
        try:
            if sp.is_file() and not _is_link_or_junction(sp) and sp.stat().st_size == size_bytes and sha256_file(sp) == digest:
                return True
        except OSError:
            continue
    return False


def find(
    root: Path,
    categories: tuple[str, ...] | list[str] = ("runs", "cache", "temp"),
    days: float = 30,
    now: float | None = None,
    *,
    keep_backups: int = 1,
    min_age_minutes: float | None = None,
) -> list[Item]:
    """Return eligible cleanup candidates. Preserves legacy defaults & API 100%."""
    now = time.time() if now is None else now
    plugins.load()  # an engine of a plugin may be free too
    legacy_cats = tuple(c for c in categories if c in LEGACY_CATEGORIES)
    smart_cats = tuple(c for c in categories if c in SMART_CATEGORIES)

    used = {n for p in [root, *(x for x in root.iterdir() if x.is_dir())] for n in _names(_json(p / "brief.json"))}
    groups = [("downloads", g) for g in _downloads()] if "downloads" in legacy_cats else []
    for project in projects(root):
        groups += [(c, g) for c, fn in (("runs", _runs), ("cache", _cache), ("temp", _temp)) if c in legacy_cats for g in fn(project)]
    out: list[Item] = []
    seen: set[Path] = set()
    for c, group in groups:
        old = now - group[0].stat().st_mtime >= (max(days, 1) if c == "temp" else days) * DAY
        if old and not any(p.name.casefold() in used for p in group):
            for p in group:
                if p.is_file() and not _is_link_or_junction(p) and p not in seen:
                    out.append(Item(c, p, p.stat().st_size, f"legacy {c}"))
                    seen.add(p)

    if smart_cats:
        min_age_s = (float(min_age_minutes) * MINUTE) if min_age_minutes is not None else (float(days) * DAY if days > 0 else 0.0)
        locked = _locked_roots(root)
        sh_names, sh_paths = build_referenced_shield(root)
        for cat, fn in (("backups", _scan_backups), ("scratch", _scan_scratch), ("redundant", _scan_redundant)):
            if cat not in smart_cats:
                continue
            extra_kw = {"keep_backups": keep_backups} if cat == "backups" else {}
            for it in fn(root, min_age_s=min_age_s, now=now, locked=locked, shielded_names=sh_names, shielded_paths=sh_paths, **extra_kw):
                if it.path not in seen:
                    out.append(it)
                    seen.add(it.path)
    return out


def quarantine_items(root: Path, items: list[Item], *, run_id: str | None = None) -> dict[str, Any]:
    """Move eligible items safely into <root>/.reelforge_quarantine/<run_id>/ with full restore manifest."""
    if not items:
        return {"run_id": None, "moved": [], "failed": [], "bytes_moved": 0, "manifest": None}
    rid = _validate_run_id(run_id or f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}")
    q_dir = root / QUARANTINE_DIRNAME / rid
    q_dir.mkdir(parents=True, exist_ok=True)
    moved: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    bytes_moved = 0
    interrupted = False
    root_r = root.resolve()
    manifest_path = q_dir / MANIFEST_NAME

    try:
        for it in items:
            if not it.path.is_file() or _is_link_or_junction(it.path) or not _inside_root(root, it.path):
                failed.append({"path": str(it.path), "error": "refused symlink/outside-root/non-file"})
                continue
            try:
                rel = it.path.resolve().relative_to(root_r).as_posix()
                digest = sha256_file(it.path)
                dst_name = hashlib.sha256(rel.encode("utf-8")).hexdigest()[:12] + "__" + it.path.name
                dst = q_dir / dst_name
                shutil.move(str(it.path), str(dst))
                moved.append({
                    "category": it.category,
                    "reason": it.reason,
                    "original_rel": rel,
                    "quarantined_file": dst_name,
                    "sha256": digest,
                    "size": it.size,
                })
                bytes_moved += it.size
            except OSError as e:
                failed.append({"path": str(it.path), "error": str(e)})
    except BaseException:
        interrupted = True
        raise
    finally:
        manifest = {
            "schema": "reelforge_quarantine_manifest/1.0",
            "run_id": rid,
            "created_at_utc": datetime.now(UTC).isoformat(),
            "root_name": root.name,
            "interrupted": interrupted,
            "count": len(moved),
            "bytes_moved": bytes_moved,
            "entries": moved,
        }
        atomic_write_json(manifest_path, manifest)
    # Remove any now-empty scratch directories left behind
    _prune_empty_scratch_dirs(root)
    return {"run_id": rid, "moved": moved, "failed": failed, "bytes_moved": bytes_moved, "manifest": str(manifest_path)}


def _prune_empty_scratch_dirs(root: Path) -> None:
    """Remove strictly empty scratch directories without touching active/project/hard-skip folders."""
    dirs: list[Path] = []
    for cur, subdirs, _files_list in os.walk(root):
        cp = Path(cur)
        if cp.name in HARD_SKIP_DIRS or _is_link_or_junction(cp):
            subdirs[:] = []
            continue
        subdirs[:] = [d for d in subdirs if d not in HARD_SKIP_DIRS]
        if cp != root and (cp.name in SCRATCH_DIR_NAMES or SCRATCH_DIR_RX.fullmatch(cp.name)):
            dirs.append(cp)
    for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        try:
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        except OSError:
            pass


def restore_quarantine(root: Path, run_id: str) -> dict[str, Any]:
    """Restore every file from <root>/.reelforge_quarantine/<run_id>/ to its original path (with SHA256 verification)."""
    _validate_run_id(run_id)
    q_root = root / QUARANTINE_DIRNAME
    q_dir = q_root / run_id
    if q_dir.resolve() == q_root.resolve() or not _inside_root(q_root, q_dir):
        raise ValueError(f"unsafe quarantine run_id: {run_id!r}")
    manifest_path = q_dir / MANIFEST_NAME
    if not manifest_path.is_file() or _is_link_or_junction(q_dir):
        raise FileNotFoundError(f"quarantine batch not found: {run_id}")
    manifest = _json(manifest_path)
    restored: list[str] = []
    failed: list[dict[str, str]] = []
    root_r = root.resolve()

    for ent in manifest.get("entries") or []:
        rel = str(ent.get("original_rel") or "")
        qfile = str(ent.get("quarantined_file") or "")
        exp_sha = str(ent.get("sha256") or "")
        src = q_dir / qfile
        if not rel or ".." in Path(rel).parts or Path(rel).is_absolute():
            failed.append({"rel": rel, "error": "unsafe original_rel"})
            continue
        dst = (root_r / rel)
        if not _inside_root(root_r, dst) or not src.is_file() or _is_link_or_junction(src):
            failed.append({"rel": rel, "error": "missing source or escapes root"})
            continue
        try:
            if dst.exists() or dst.is_symlink():
                failed.append({"rel": rel, "error": "target already exists"})
                continue
            if exp_sha and sha256_file(src) != exp_sha:
                failed.append({"rel": rel, "error": "sha256 mismatch"})
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            restored.append(rel)
        except OSError as e:
            failed.append({"rel": rel, "error": str(e)})

    if not failed:
        try:
            manifest_path.unlink(missing_ok=True)
            if not any(q_dir.iterdir()):
                q_dir.rmdir()
        except OSError:
            pass
    return {"run_id": run_id, "restored": restored, "failed": failed}


def purge_quarantine(root: Path, *, older_than_days: float = 14.0, now: float | None = None, apply: bool = False) -> dict[str, Any]:
    """List or permanently delete expired quarantine batches."""
    now = time.time() if now is None else now
    q_root = root / QUARANTINE_DIRNAME
    if not _own(q_root):
        return {"batches": [], "bytes_total": 0, "applied": apply}
    cutoff_s = max(0.0, float(older_than_days)) * DAY
    purged: list[dict[str, Any]] = []
    total_b = 0
    for batch in sorted(q_root.iterdir()):
        if not _own(batch):
            continue
        age_s = now - batch.stat().st_mtime
        if age_s < cutoff_s:
            continue
        sz = sum(p.stat().st_size for p in batch.rglob("*") if p.is_file() and not _is_link_or_junction(p))
        purged.append({"run_id": batch.name, "size": sz, "age_days": round(age_s / DAY, 2)})
        total_b += sz
        if apply:
            shutil.rmtree(batch)
    return {"batches": purged, "bytes_total": total_b, "applied": apply}


def auto_clean_workspace(root: Path, policy: AutoCleanPolicy | None = None, *, succeeded: bool = True) -> dict[str, Any]:
    """Safe post-pipeline hygiene hook. NEVER deletes files when `succeeded` is False."""
    env_flag = os.environ.get("REELFORGE_AUTO_CLEAN", "").strip().lower() in ("1", "true", "yes", "on")
    pol = policy if policy is not None else AutoCleanPolicy(enabled=env_flag)
    if not pol.enabled:
        return {"skipped": True, "reason": "disabled"}
    if not succeeded:
        return {"skipped": True, "reason": "run_failed_preserve_for_debug"}
    if not _own(root):
        return {"skipped": True, "reason": "invalid_root"}

    items = find(
        root,
        categories=pol.categories,
        days=0,
        keep_backups=pol.keep_backups,
        min_age_minutes=pol.min_age_minutes,
    )
    if pol.quarantine:
        res = quarantine_items(root, items)
        res["mode"] = "quarantine"
    else:
        deleted, failed = [], []
        for it in items:
            try:
                it.path.unlink()
                deleted.append(str(it.path))
            except OSError as e:
                failed.append({"path": str(it.path), "error": str(e)})
        res = {"mode": "delete", "deleted": deleted, "failed": failed}
    if pol.purge_quarantine_days is not None:
        res["purged_quarantine"] = purge_quarantine(root, older_than_days=pol.purge_quarantine_days, apply=True)
    res["skipped"] = False
    return res


def size(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge clean", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, metavar="DIR")
    ap.add_argument("--days", type=int, default=30, help="only files that were last written at least this many days ago; 30 when left out, 0 for all")
    ap.add_argument("--category", action="append", choices=CATEGORIES, help="runs, cache and temp when left out")
    ap.add_argument("--preset", choices=("legacy", "workspace"), default=None, help="workspace = runs+cache+temp+backups+scratch+redundant")
    ap.add_argument("--keep-backups", type=int, default=1, help="newest backup copies to retain per primary file (default: 1)")
    ap.add_argument("--min-age-minutes", type=float, default=None, help="minimum age in minutes for smart categories (backups/scratch/redundant)")
    ap.add_argument("--quarantine", action="store_true", help="move candidates into DIR/.reelforge_quarantine/<run_id>/ instead of unlinking")
    ap.add_argument("--restore", metavar="RUN_ID", default=None, help="restore every file from a quarantine batch")
    ap.add_argument("--purge-quarantine", action="store_true", help="list or delete expired quarantine batches")
    ap.add_argument("--older-than-days", type=float, default=14.0, help="age cutoff for --purge-quarantine (default: 14)")
    ap.add_argument("--max-gb", type=float, default=None, help="prune oldest cache files until total cache size is at most this many GiB")
    ap.add_argument("--json", action="store_true", help="emit JSON report")
    ap.add_argument("--apply", action="store_true", help="execute deletion/quarantine/purge")
    a = ap.parse_args(argv)
    if a.days < 0:
        ap.error("--days cannot be negative")
    if a.keep_backups < 0:
        ap.error("--keep-backups cannot be negative")
    if a.max_gb is not None and a.max_gb < 0:
        ap.error("--max-gb cannot be negative")
    if not a.folder.is_dir():
        print(f"error: no folder {a.folder}", file=sys.stderr)
        return 1

    try:
        if a.restore:
            res = restore_quarantine(a.folder, a.restore)
            if a.json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                print(f"Restored {len(res['restored'])} files from {a.restore}.")
            return 1 if res["failed"] else 0

        if a.purge_quarantine:
            res = purge_quarantine(a.folder, older_than_days=a.older_than_days, apply=a.apply)
            if a.json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                verb = "Purged" if a.apply else "Would purge"
                print(f"{verb} {len(res['batches'])} batches, {size(res['bytes_total'])}.")
            return 0

        cats = a.category or (WORKSPACE_PRESET if a.preset == "workspace" else CATEGORIES[:3])
        items = find(a.folder, cats, a.days, keep_backups=a.keep_backups, min_age_minutes=a.min_age_minutes)
        if a.max_gb is not None:
            from reelforge.cache import enforce_max_gb
            extra_paths = set(enforce_max_gb(a.folder, a.max_gb, apply=False))
            have = {x.path for x in items}
            items += [Item("cache", p, p.stat().st_size, "max-gb cache trim") for p in sorted(extra_paths - have) if p.is_file()]
    except (OSError, ValueError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    if a.quarantine and a.apply:
        qres = quarantine_items(a.folder, items)
        if a.json:
            print(json.dumps(qres, ensure_ascii=False, indent=2))
        else:
            print(f"Quarantined {len(qres['moved'])} files, {size(qres['bytes_moved'])} -> {qres['run_id']}.")
        return 1 if qres["failed"] else 0

    gone, failed = [], 0
    for x in items:
        if a.apply:
            try:
                x.path.unlink()
            except OSError as e:  # open in another program, such as a player
                print(f"error: kept {x.path}: {e.strerror}", file=sys.stderr)
                failed += 1
                continue
        gone.append(x)
        if not a.json:
            print(f"{x.category:<10}{size(x.size):>10}  {x.path}")
    total_b = sum(x.size for x in gone)
    if a.json:
        print(json.dumps({
            "applied": bool(a.apply),
            "mode": "quarantine_preview" if a.quarantine else ("delete" if a.apply else "preview"),
            "count": len(gone),
            "bytes": total_b,
            "failed": failed,
            "items": [{"category": x.category, "path": str(x.path), "size": x.size, "reason": x.reason} for x in gone],
        }, ensure_ascii=False, indent=2))
    else:
        total = f"{len(gone)} files, {size(total_b)}"
        print("Nothing to clean up." if not items else f"Deleted {total}." if a.apply else f"{total}. Nothing was deleted; add --apply to delete them.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
