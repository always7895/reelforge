'Free disk space and manage workspace hygiene safely. Without --apply it only lists candidates.'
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

LEGACY_CATEGORIES, SMART_CATEGORIES = (('runs', 'cache', 'temp', 'downloads'), ('backups', 'scratch', 'redundant'))
CATEGORIES, WORKSPACE_PRESET, QUARANTINE_DIRNAME, MANIFEST_NAME, DAY, MINUTE, SOUND, LEFTOVER, STOCK, BACKUP_RX, BACKUP_PRIMARY_EXT_EXCLUSIONS = ((*LEGACY_CATEGORIES, *
  SMART_CATEGORIES), ('runs', 'cache', 'temp', 'backups', 'scratch', 'redundant'), '.reelforge_quarantine', 'quarantine_manifest.json', 86400, 60, re.compile(
  '(?:score|bed|bed_foley|mix|voiceover|master)_[AB]\\.wav|master_[AB]\\.made\\.json'), re.compile(
  '.+\\.[0-9a-f]{8}\\.(?:tmp|part\\.mp4(?:\\.log)?)|.+\\.mp4\\.(?:log|\\d+\\.part)'), re.compile('(?:search-)?[0-9a-f]{32}\\.(?:json|mp4)|[0-9a-f]{32}\\.\\d+\\.part'), re.compile(
  '^(.+?)(?:\\.bak(?:[._-][A-Za-z0-9._-]+)?|\\.orig|\\.old|~)$', re.IGNORECASE), frozenset({'mp4', 'mov', 'mkv', 'wav', 'mp3', 'flac', 'png', 'jpg', 'jpeg', 'webp', 'json', 'py',
  'js', 'ts', 'md', 'csv', 'txt', 'yaml', 'yml'}))
SCRATCH_DIR_NAMES, SCRATCH_DIR_RX, SCRATCH_FILE_RX, LOCK_NAMES, REDUNDANT_DRAFT_RX, HARD_PROTECT_FILE_RX, SHIELD_MANIFEST_RX = (frozenset({'__pycache__', '.pytest_cache',
  '.mypy_cache', '.ruff_cache'}), re.compile('^(?:_tmp.*|\\.tmp.*|tmp_.*|_ablation_wt_.*|\\.tmp_wt_.*)$', re.IGNORECASE), re.compile('^(?:.*\\.(?:pyc|pyo|tmp|trf)|_tmp_.*)$',
  re.IGNORECASE), frozenset({'_flow_lock.d', '.lock', '_pause_all.flag'}), re.compile('(?:_archived|_rejected|_overflow_fp16)(?:[._-][A-Za-z0-9._-]*)?\\.(?:mp4|mov|mkv|web'
  'm|wav|mp3|png|jpg|jpeg|webp)$', re.IGNORECASE), re.compile('^(?:film_[AB]\\.mp4|film_[AB]\\.(?:made|timeline)\\.json|publish_report_.*\\.json|pr' 'ovenance\\.json)$',
  re.IGNORECASE), re.compile('^(?:brief\\.json|manifest.*\\.json|provenance\\.json|timeline.*\\.json|.*_index.*\\.'
  'json|report\\.json|.*_report.*\\.json|publish_report.*\\.json|storyboard\\.json)$', re.IGNORECASE))
WIN_RESERVED_NAMES, HARD_SKIP_DIRS = (frozenset({'con', 'prn', 'aux', 'nul', *(f'com{i}' for i in range(1, 10)), *(f'lpt{i}' for i in range(1, 10))}), frozenset({'.git',
  'publish', QUARANTINE_DIRNAME}))
class Item(NamedTuple):
    category: str
    path: Path
    size: int
    reason: str = ''
class AutoCleanPolicy(Quiet):
    enabled: bool = False
    quarantine: bool = True
    keep_backups: int = Field(default=1, ge=0, le=20)
    min_age_minutes: float = Field(default=60.0, ge=0.0)
    categories: tuple[str, ...] = ('temp', 'scratch', 'backups')
    purge_quarantine_days: int | None = Field(default=None, ge=1)
    max_workspace_mb: float | None = Field(default=None, ge=1.0)
    prune_worktrees: bool = True
def _json(path: Path) -> dict[str, Any]:
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}
def _names(x: Any) -> Iterator[str]:
    if isinstance(x, str):
        stripped = x.strip()
        if stripped and len(stripped) < 1024:
            yield re.split('[\\\\/]', stripped)[-1].casefold()
    elif isinstance(x, dict):
        for y in x.values():
            yield from _names(y)
    elif isinstance(x, list):
        for y in x:
            yield from _names(y)
def _is_link_or_junction(path: Path) -> bool:
    try:
        if path.is_symlink():
            return True
        return ((st := os.lstat(path)), (reparse := (getattr(st, 'st_file_attributes', 0) & 1024)), True if reparse else path.resolve() != path.parent.resolve() / path.name)[-1]
    except OSError:
        return True
def _own(folder: Path) -> bool:
    return folder.is_dir() and (not _is_link_or_junction(folder))
def _files(folder: Path) -> list[Path]:
    return [] if not _own(folder) else sorted(p for p in folder.iterdir() if p.is_file() and (not _is_link_or_junction(p)))
def _inside_root(root: Path, target: Path) -> bool:
    try:
        return ((root_r := root.resolve()), (tgt_r := target.resolve()), tgt_r.relative_to(root_r), tgt_r != root_r)[-1]
    except (OSError, ValueError):
        return False
def _validate_run_id(run_id: str) -> str:
    if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_-]{0,127}', run_id):
        raise ValueError(f'unsafe quarantine run_id: {run_id!r}')
    if run_id.casefold() in WIN_RESERVED_NAMES:
        raise ValueError(f'reserved device name in quarantine run_id: {run_id!r}')
    return run_id
def _has_active_lock(folder: Path) -> bool:
    try:
        for cur, subdirs, files_list in os.walk(folder, followlinks=False):
            cp = Path(cur)
            if _is_link_or_junction(cp):
                subdirs[:] = []
                continue
            for nm in (*subdirs, *files_list):
                low = nm.casefold()
                if low in LOCK_NAMES or low.endswith('.lock') or low.endswith('.inprogress'):
                    return True
            subdirs[:] = [d for d in subdirs if not _is_link_or_junction(cp / d)]
    except OSError:
        return True
    return False
def _locked_roots(root: Path) -> list[Path]:
    locked = []
    def _has_local_lock(folder: Path) -> bool:
        try:
            return any((low := p.name.casefold()) in LOCK_NAMES or low.endswith('.lock') or low.endswith('.inprogress') for p in folder.iterdir())
        except OSError:
            return True
    def _walk(cur: Path) -> None:
        if not _own(cur) or cur.name in HARD_SKIP_DIRS:
            return
        if _has_local_lock(cur):
            return (locked.append(cur.resolve()), None)[-1]
        for child in cur.iterdir():
            _ = _walk(child) if _own(child) and child.name not in HARD_SKIP_DIRS else None
    return (_walk(root), locked)[-1]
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
    _ = ((names := set()), (paths := set()))
    def _collect_strings(obj: Any, base_dir: Path) -> None:
        if isinstance(obj, str):
            s = obj.strip()
            if not s or len(s) >= 1024:
                return
            _ = ((base := re.split('[\\\\/]', s)[-1].casefold()), names.add(base) if base else None)
            if '/' in s or '\\' in s or '.' in base:
                _ = ((cand := Path(s)), (with_base := (cand if cand.is_absolute() else base_dir / cand)))
                try:
                    _ = paths.add(str(with_base.resolve()).casefold()) if with_base.exists() else None
                except OSError:
                    pass
        elif isinstance(obj, dict):
            _ = [_collect_strings(v, base_dir) for v in obj.values()]
        elif isinstance(obj, list):
            _ = [_collect_strings(v, base_dir) for v in obj]
    def _walk(cur: Path) -> None:
        if not _own(cur) or cur.name in ('.git', QUARANTINE_DIRNAME):
            return
        try:
            entries = sorted(cur.iterdir())
        except OSError:
            return
        for p in entries:
            if _is_link_or_junction(p):
                continue
            if p.is_file() and SHIELD_MANIFEST_RX.fullmatch(p.name):
                _ = (paths.add(str(p.resolve()).casefold()), (data := _json(p)), _collect_strings(data, cur) if data else None)
            else:
                _ = _walk(p) if p.is_dir() and p.name not in ('.git', QUARANTINE_DIRNAME) else None
    return (_walk(root), (names, paths))[-1]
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
    return ((parts_low := {pt.casefold() for pt in path.parts}), bool(parts_low & HARD_SKIP_DIRS))[-1]
def projects(root: Path) -> list[Path]:
    here = [root, *sorted(p for p in root.iterdir() if _own(p))]
    return [p for p in here if (p / 'brief.json').is_file() and any((p / f).is_file() for f in ('report.json', 'draft_report.json', 'storyboard.json'))]
def _runs(project: Path) -> Iterator[tuple[Path, ...]]:
    yield from ((p,) for p in _files(project) if re.fullmatch('draft_(?:[AB]\\.mp4|report\\.json)', p.name))
    _ = ((report := _json(project / 'report.json')), (stages := report.get('stages')))
    if report.get('status') in ('FAIL', 'WAITING') and isinstance(stages, list) and stages and isinstance(stages[-1], dict) and (stages[-1].get('name', 'publish') != 'publish'):
        yield (project / 'report.json',)
def _cache(project: Path) -> Iterator[tuple[Path, ...]]:
    yield from ((p,) for p in _files(project) if SOUND.fullmatch(p.name))
    ucache = project / 'cache'
    if _own(ucache):
        yield from ((p,) for p in _files(ucache))
    clips = project / 'clips'
    for p in _files(clips) if _own(clips) else ():
        if p.name.endswith('.fit.mp4'):
            mark = p.with_suffix('.json')
            if _json(mark).get('clip') == sha256_file(p):
                yield (p, mark)
        elif p.suffix == '.mp4':
            mark, job = (p.with_suffix('.done.json'), p.with_suffix('.job.json'))
            engine = BACKENDS.get(str(_json(job).get('engine')))
            if engine and engine.free and _json(job).get('engine') and (_json(mark).get('clip') == sha256_file(p)):
                yield (p, mark, job)
def _temp(project: Path) -> Iterator[tuple[Path, ...]]:
    for folder in (project, project / 'clips', project / 'voice', project / 'publish'):
        yield from ((p,) for p in (_files(folder) if folder == project or _own(folder) else ()) if LEFTOVER.fullmatch(p.name))
def _downloads() -> Iterator[tuple[Path, ...]]:
    stock, sources = (state_dir() / 'stock', state_dir() / 'sources')
    yield from ((p,) for p in (_files(stock) if _own(stock) else ()) if STOCK.fullmatch(p.name))
    for mark in sorted(sources.glob('*/*/source.json')) if _own(sources) else ():
        if _own(mark.parent) and _own(mark.parent.parent):
            yield (mark, *(p for p in _files(mark.parent) if p != mark))
def _scan_backups(root: Path, *, keep_backups: int, min_age_s: float, now: float, locked: list[Path], shielded_names: set[str], shielded_paths: set[str]) -> list[Item]:
    _ = ((groups := {}), (out := []))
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
                tail_ext = p.name.rsplit('.', 1)[-1].casefold() if '.' in p.name else ''
                if tail_ext in BACKUP_PRIMARY_EXT_EXCLUSIONS and '.bak.' in p.name.casefold():
                    continue
                _ = ((stem := m.group(1)), (primary := (cur / stem)))
                if not primary.is_file():
                    continue
                if _is_shielded(p, shielded_names, shielded_paths):
                    continue
                groups.setdefault((cur, stem), []).append(p)
    _walk(root)
    for (_folder, stem), baks in sorted(groups.items()):
        baks_sorted = sorted(baks, key=lambda p: (p.stat().st_mtime, p.name), reverse=True)
        for p in baks_sorted[keep_backups:]:
            try:
                st = p.stat()
            except OSError:
                continue
            if now - st.st_mtime < min_age_s:
                continue
            out.append(Item('backups', p, st.st_size, f'excess backup of {stem} (keep={keep_backups})'))
    return out
def _scan_scratch(root: Path, *, min_age_s: float, now: float, locked: list[Path], shielded_names: set[str], shielded_paths: set[str]) -> list[Item]:
    out = []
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
                _ = out.append(Item('scratch', p, st.st_size, reason)) if now - st.st_mtime >= min_age_s else None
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
                    try:
                        _ = _collect_dir_files(p, f'scratch dir {p.name}') if now - p.stat().st_mtime >= min_age_s else None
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
                _ = out.append(Item('scratch', p, st.st_size, f'scratch file {p.name}')) if now - st.st_mtime >= min_age_s else None
    return (_walk(root), out)[-1]
def _scan_redundant(root: Path, *, min_age_s: float, now: float, locked: list[Path], shielded_names: set[str], shielded_paths: set[str]) -> list[Item]:
    _ = ((out := []), (seen_paths := set()), (by_size := {}))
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
                _ = _walk(p) if not (p.name in SCRATCH_DIR_NAMES or SCRATCH_DIR_RX.fullmatch(p.name)) else None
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
                    _ = (out.append(Item('redundant', p, st.st_size, 'archived/rejected draft')), seen_paths.add(p))
                else:
                    by_size.setdefault(st.st_size, []).append(p)
    _walk(root)
    for sz, group in sorted(by_size.items()):
        if sz < 16:
            continue
        by_hash = {}
        for p in group:
            try:
                h = sha256_file(p)
            except OSError:
                continue
            by_hash.setdefault(h, []).append(p)
        for h, dupes in by_hash.items():
            if not dupes:
                continue
            if len(dupes) == 1:
                if _is_hash_shielded(h, sz, root, shielded_names, shielded_paths):
                    cand = dupes[0]
                    if cand not in seen_paths and (not _is_shielded(cand, shielded_names, shielded_paths)):
                        _ = (out.append(Item('redundant', cand, sz, f'duplicate sha256={h[:12]} of shielded asset')), seen_paths.add(cand))
                continue
            _ = ((dupes_sorted := sorted(dupes, key=lambda p: (len(p.parts), p.stat().st_mtime, p.name))), (canonical := dupes_sorted[0]), (keep_first := (not _is_hash_shielded(h,
              sz, root, shielded_names, shielded_paths))))
            for extra in dupes_sorted[1:] if keep_first else dupes_sorted:
                if extra not in seen_paths and (not _is_shielded(extra, shielded_names, shielded_paths)):
                    _ = (
                        (reason := f"duplicate sha256={h[:12]} of {('shielded asset' if not keep_first else canonical.name)}"),
                        out.append(Item("redundant", extra, sz, reason)),
                        seen_paths.add(extra),
                    )
    return out
def _is_hash_shielded(digest: str, size_bytes: int, root: Path, shielded_names: set[str], shielded_paths: set[str]) -> bool:
    candidates = {Path(sp_str) for sp_str in shielded_paths}
    for nm in ('film_A.mp4', 'film_B.mp4'):
        for cur, subdirs, files_list in os.walk(root, followlinks=False):
            cp = Path(cur)
            if _is_link_or_junction(cp) or cp.name in ('.git', QUARANTINE_DIRNAME):
                subdirs[:] = []
                continue
            _ = candidates.add(cp / nm) if nm in files_list else None
    for sp in candidates:
        try:
            if sp.is_file() and (not _is_link_or_junction(sp)) and (sp.stat().st_size == size_bytes) and (sha256_file(sp) == digest):
                return True
        except OSError:
            continue
    return False
def find(root: Path, categories: tuple[str, ...] | list[str]=('runs', 'cache', 'temp'), days: float=30, now: float | None=None, *, keep_backups: int=1, min_age_minutes: float |
  None=None) -> list[Item]:
    _ = ((now := (time.time() if now is None else now)), plugins.load(), (legacy_cats := tuple(c for c in categories if c in LEGACY_CATEGORIES)), (smart_cats := tuple(c for
      c in categories if c in SMART_CATEGORIES)), (used := {n for p in [root, *(x for x in root.iterdir() if x.is_dir())] for n in _names(_json(p / 'brief.json'))}), (groups := (
      [('downloads', g) for g in _downloads()] if 'downloads' in legacy_cats else [])))
    for project in projects(root):
        groups += [(c, g) for c, fn in (('runs', _runs), ('cache', _cache), ('temp', _temp)) if c in legacy_cats for g in fn(project)]
    _ = ((out := []), (seen := set()))
    for c, group in groups:
        old = now - group[0].stat().st_mtime >= (max(days, 1) if c == 'temp' else days) * DAY
        if old and (not any(p.name.casefold() in used for p in group)):
            for p in group:
                if p.is_file() and (not _is_link_or_junction(p)) and (p not in seen):
                    _ = (out.append(Item(c, p, p.stat().st_size, f'legacy {c}')), seen.add(p))
    if smart_cats:
        _ = ((min_age_s := (float(min_age_minutes) * MINUTE if min_age_minutes is not None else float(days) * DAY if days > 0 else 0.0)), (locked := _locked_roots(root)))
        sh_names, sh_paths = build_referenced_shield(root)
        for cat, fn in (('backups', _scan_backups), ('scratch', _scan_scratch), ('redundant', _scan_redundant)):
            if cat not in smart_cats:
                continue
            extra_kw = {'keep_backups': keep_backups} if cat == 'backups' else {}
            for it in fn(root, min_age_s=min_age_s, now=now, locked=locked, shielded_names=sh_names, shielded_paths=sh_paths, **extra_kw):
                if it.path not in seen:
                    _ = (out.append(it), seen.add(it.path))
    return out
def quarantine_items(root: Path, items: list[Item], *, run_id: str | None=None) -> dict[str, Any]:
    if not items:
        return {'run_id': None, 'moved': [], 'failed': [], 'bytes_moved': 0, 'manifest': None}
    _ = ((rid := _validate_run_id(run_id or f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}")), (q_dir := (root / QUARANTINE_DIRNAME / rid)), q_dir.mkdir(
      parents=True, exist_ok=True), (moved := []), (failed := []), (bytes_moved := 0), (interrupted := False), (root_r := root.resolve()), (manifest_path := (
      q_dir / MANIFEST_NAME)))
    try:
        for it in items:
            if not it.path.is_file() or _is_link_or_junction(it.path) or (not _inside_root(root, it.path)):
                failed.append({'path': str(it.path), 'error': 'refused symlink/outside-root/non-file'})
                continue
            try:
                _ = ((rel := it.path.resolve().relative_to(root_r).as_posix()), (digest := sha256_file(it.path)), (dst_name := (hashlib.sha256(rel.encode('utf-8')).hexdigest()[:
                12] + '__' + it.path.name)), (dst := (q_dir / dst_name)), shutil.move(str(it.path), str(dst)), moved.append({'category': it.category, 'reason': it.reason,
                'original_rel': rel, 'quarantined_file': dst_name, 'sha256': digest, 'size': it.size}))
                bytes_moved += it.size
            except OSError as e:
                failed.append({'path': str(it.path), 'error': str(e)})
    except BaseException:
        interrupted = True
        raise
    finally:
        _ = ((manifest := {'schema': 'reelforge_quarantine_manifest/1.0', 'run_id': rid, 'created_at_utc': datetime.now(UTC).isoformat(), 'root_name': root.name, 'interrupted':
          interrupted, 'count': len(moved), 'bytes_moved': bytes_moved, 'entries': moved}), atomic_write_json(manifest_path, manifest))
    return (_prune_empty_scratch_dirs(root), {'run_id': rid, 'moved': moved, 'failed': failed, 'bytes_moved': bytes_moved, 'manifest': str(manifest_path)})[-1]
def _prune_empty_scratch_dirs(root: Path) -> None:
    dirs = []
    for cur, subdirs, _files_list in os.walk(root):
        cp = Path(cur)
        if cp.name in HARD_SKIP_DIRS or _is_link_or_junction(cp):
            subdirs[:] = []
            continue
        subdirs[:] = [d for d in subdirs if d not in HARD_SKIP_DIRS]
        _ = dirs.append(cp) if cp != root and (cp.name in SCRATCH_DIR_NAMES or SCRATCH_DIR_RX.fullmatch(cp.name)) else None
    for d in sorted(dirs, key=lambda p: len(p.parts), reverse=True):
        try:
            _ = d.rmdir() if d.is_dir() and (not any(d.iterdir())) else None
        except OSError:
            pass
def restore_quarantine(root: Path, run_id: str) -> dict[str, Any]:
    _ = (_validate_run_id(run_id), (q_root := (root / QUARANTINE_DIRNAME)), (q_dir := (q_root / run_id)))
    if q_dir.resolve() == q_root.resolve() or not _inside_root(q_root, q_dir):
        raise ValueError(f'unsafe quarantine run_id: {run_id!r}')
    manifest_path = q_dir / MANIFEST_NAME
    if not manifest_path.is_file() or _is_link_or_junction(q_dir):
        raise FileNotFoundError(f'quarantine batch not found: {run_id}')
    _ = ((manifest := _json(manifest_path)), (restored := []), (failed := []), (root_r := root.resolve()))
    for ent in manifest.get('entries') or []:
        _ = ((rel := str(ent.get('original_rel') or '')), (qfile := str(ent.get('quarantined_file') or '')), (exp_sha := str(ent.get('sha256') or '')), (src := (q_dir / qfile)))
        if not rel or '..' in Path(rel).parts or Path(rel).is_absolute():
            failed.append({'rel': rel, 'error': 'unsafe original_rel'})
            continue
        dst = root_r / rel
        if not _inside_root(root_r, dst) or not src.is_file() or _is_link_or_junction(src):
            failed.append({'rel': rel, 'error': 'missing source or escapes root'})
            continue
        try:
            if dst.exists() or dst.is_symlink():
                failed.append({'rel': rel, 'error': 'target already exists'})
                continue
            if exp_sha and sha256_file(src) != exp_sha:
                failed.append({'rel': rel, 'error': 'sha256 mismatch'})
                continue
            _ = (dst.parent.mkdir(parents=True, exist_ok=True), shutil.move(str(src), str(dst)), restored.append(rel))
        except OSError as e:
            failed.append({'rel': rel, 'error': str(e)})
    if not failed:
        try:
            _ = (manifest_path.unlink(missing_ok=True), q_dir.rmdir() if not any(q_dir.iterdir()) else None)
        except OSError:
            pass
    return {'run_id': run_id, 'restored': restored, 'failed': failed}
def purge_quarantine(root: Path, *, older_than_days: float=14.0, now: float | None=None, apply: bool=False) -> dict[str, Any]:
    _ = ((now := (time.time() if now is None else now)), (q_root := (root / QUARANTINE_DIRNAME)))
    if not _own(q_root):
        return {'batches': [], 'bytes_total': 0, 'applied': apply}
    _ = ((cutoff_s := (max(0.0, float(older_than_days)) * DAY)), (purged := []), (total_b := 0))
    for batch in sorted(q_root.iterdir()):
        if not _own(batch):
            continue
        age_s = now - batch.stat().st_mtime
        if age_s < cutoff_s:
            continue
        _ = ((sz := sum((p.stat().st_size for p in batch.rglob('*') if p.is_file() and (not _is_link_or_junction(p))))), purged.append({'run_id': batch.name, 'size': sz,
          'age_days': round(age_s / DAY, 2)}))
        total_b += sz
        _ = shutil.rmtree(batch) if apply else None
    return {'batches': purged, 'bytes_total': total_b, 'applied': apply}
def auto_clean_workspace(root: Path, policy: AutoCleanPolicy | None=None, *, succeeded: bool=True) -> dict[str, Any]:
    _ = ((env_flag := (os.environ.get('REELFORGE_AUTO_CLEAN', '').strip().lower() in ('1', 'true', 'yes', 'on'))), (pol := (policy if policy is not None else AutoCleanPolicy(
      enabled=env_flag))))
    if not pol.enabled:
        return {'skipped': True, 'reason': 'disabled'}
    if not succeeded:
        return {'skipped': True, 'reason': 'run_failed_preserve_for_debug'}
    if not _own(root):
        return {'skipped': True, 'reason': 'invalid_root'}
    items = find(root, categories=pol.categories, days=0, keep_backups=pol.keep_backups, min_age_minutes=pol.min_age_minutes)
    if pol.quarantine:
        _ = ((res := quarantine_items(root, items)), res.__setitem__('mode', 'quarantine'))
    else:
        deleted, failed = ([], [])
        for it in items:
            try:
                _ = (it.path.unlink(), deleted.append(str(it.path)))
            except OSError as e:
                failed.append({'path': str(it.path), 'error': str(e)})
        res = {'mode': 'delete', 'deleted': deleted, 'failed': failed}
    if pol.purge_quarantine_days is not None:
        res['purged_quarantine'] = purge_quarantine(root, older_than_days=pol.purge_quarantine_days, apply=True)
    if pol.prune_worktrees:
        res['pruned_worktrees'] = prune_expired_worktrees(root, min_age_minutes=pol.min_age_minutes, apply=True)
    if pol.max_workspace_mb is not None:
        res['workspace_cap'] = enforce_workspace_mb_cap(root, pol.max_workspace_mb, quarantine=pol.quarantine)
    return (res.__setitem__('skipped', False), res)[-1]
def prune_expired_worktrees(root: Path, *, min_age_minutes: float=60.0, now: float | None=None, apply: bool=False) -> dict[str, Any]:
    now = time.time() if now is None else now
    if not _own(root):
        return {'pruned': [], 'bytes_freed': 0, 'applied': apply}
    _ = ((min_age_s := (max(0.0, float(min_age_minutes)) * MINUTE)), (locked := _locked_roots(root)), (wt_rx := re.compile('^(?:_ablation_wt_.*|\\.tmp_wt_.*)$', re.IGNORECASE)), (
      pruned := []), (freed := 0))
    for child in sorted(root.iterdir()):
        if not _own(child) or not wt_rx.fullmatch(child.name) or (not _inside_root(root, child)):
            continue
        if _is_under_locked(child, locked) or _has_active_lock(child):
            continue
        try:
            if now - child.stat().st_mtime < min_age_s:
                continue
            _ = ((sz := sum((p.stat().st_size for p in child.rglob('*') if p.is_file() and (not _is_link_or_junction(p))))), shutil.rmtree(child) if apply else None,
              pruned.append(child.name))
            freed += sz
        except OSError:
            continue
    return {'pruned': pruned, 'bytes_freed': freed, 'applied': apply}
def enforce_workspace_mb_cap(root: Path, max_mb: float, *, quarantine: bool=True, now: float | None=None) -> dict[str, Any]:
    if max_mb <= 0:
        raise ValueError('max_mb must be positive')
    if not _own(root):
        return {'trimmed': [], 'bytes_trimmed': 0, 'within_cap': True}
    _ = ((cap_bytes := int(float(max_mb) * 1024 * 1024)), (total_bytes := sum(p.stat().st_size for p in root.rglob('*') if p.is_file() and (not _is_link_or_junction(p)) and (
      QUARANTINE_DIRNAME not in p.parts) and ('.git' not in p.parts))))
    if total_bytes <= cap_bytes:
        return {'trimmed': [], 'bytes_trimmed': 0, 'within_cap': True, 'total_bytes': total_bytes}
    _ = ((candidates := find(root, categories=WORKSPACE_PRESET, days=0, now=now, keep_backups=0, min_age_minutes=0.0)), candidates.sort(key=lambda it: (it.path.stat().st_mtime if
      it.path.is_file() else 0.0, -it.size)), (need_trim := (total_bytes - cap_bytes)), (picked := []), (acc := 0))
    for it in candidates:
        if acc >= need_trim:
            break
        picked.append(it)
        acc += it.size
    if quarantine:
        _ = ((q := quarantine_items(root, picked)), (trimmed := [m['original_rel'] for m in q['moved']]), (bytes_trimmed := int(q['bytes_moved'])))
    else:
        trimmed, bytes_trimmed = ([], 0)
        for it in picked:
            try:
                _ = (it.path.unlink(), trimmed.append(str(it.path)))
                bytes_trimmed += it.size
            except OSError:
                continue
    return ((rem := max(0, total_bytes - bytes_trimmed)), {'trimmed': trimmed, 'bytes_trimmed': bytes_trimmed, 'within_cap': rem <= cap_bytes, 'remaining_bytes': rem})[-1]
run_post_pipeline_prune = auto_clean_workspace
def size(n: float) -> str:
    for unit in ('B', 'KB', 'MB'):
        if n < 1024:
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024
    return f'{n:.1f} GB'
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge clean', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('folder', type=Path,
      metavar='DIR'), ap.add_argument('--days', type=int, default=30, help='only files that were last written at least this many days ago; 30 when left out, 0 for all'),
      ap.add_argument('--category', action='append', choices=CATEGORIES, help='runs, cache and temp when left out'), ap.add_argument('--preset', choices=('legacy', 'workspace'),
      default=None, help='workspace = runs+cache+temp+backups+scratch+redundant'), ap.add_argument('--keep-backups', type=int, default=1,
      help='newest backup copies to retain per primary file (default: 1)'), ap.add_argument('--min-age-minutes', type=float, default=None,
      help='minimum age in minutes for smart categories (backups/scratch/redundant)'), ap.add_argument('--quarantine', action='store_true',
      help='move candidates into DIR/.reelforge_quarantine/<run_id>/ instead of unlinking'), ap.add_argument('--restore', metavar='RUN_ID', default=None,
      help='restore every file from a quarantine batch'), ap.add_argument('--purge-quarantine', action='store_true', help='list or delete expired quarantine batches'),
      ap.add_argument('--older-than-days', type=float, default=14.0, help='age cutoff for --purge-quarantine (default: 14)'), ap.add_argument('--max-gb', type=float, default=None,
      help='prune oldest cache files until total cache size is at most this many GiB'), ap.add_argument('--max-workspace-mb', type=float, default=None,
      help='enforce unshielded workspace cap in MiB'), ap.add_argument('--json', action='store_true', help='emit JSON report'), ap.add_argument('--apply', action='store_true',
      help='execute deletion/quarantine/purge'), (a := ap.parse_args(argv)), ap.error('--days cannot be negative') if a.days < 0 else None, ap.error(
      '--keep-backups cannot be negative') if a.keep_backups < 0 else None, ap.error('--max-gb cannot be negative') if a.max_gb is not None and a.max_gb < 0 else None)
    if not a.folder.is_dir():
        return (print(f'error: no folder {a.folder}', file=sys.stderr), 1)[-1]
    try:
        if a.restore:
            return ((res := restore_quarantine(a.folder, a.restore)), print(json.dumps(res, ensure_ascii=False, indent=2)) if a.json else print(
              f"Restored {len(res['restored'])} files from {a.restore}."), 1 if res['failed'] else 0)[-1]
        if a.max_workspace_mb is not None and a.apply:
            return ((cap_res := enforce_workspace_mb_cap(a.folder, a.max_workspace_mb, quarantine=a.quarantine)), print(json.dumps(cap_res, ensure_ascii=False, indent=2)) if
              a.json else print(f"Workspace cap trimmed {len(cap_res['trimmed'])} files, {size(cap_res['bytes_trimmed'])}."), 0)[-1]
        if a.purge_quarantine:
            res = purge_quarantine(a.folder, older_than_days=a.older_than_days, apply=a.apply)
            if a.json:
                print(json.dumps(res, ensure_ascii=False, indent=2))
            else:
                _ = ((verb := ('Purged' if a.apply else 'Would purge')), print(f"{verb} {len(res['batches'])} batches, {size(res['bytes_total'])}."))
            return 0
        _ = ((cats := (a.category or (WORKSPACE_PRESET if a.preset == 'workspace' else CATEGORIES[:3]))), (items := find(a.folder, cats, a.days, keep_backups=a.keep_backups,
          min_age_minutes=a.min_age_minutes)))
        if a.max_gb is not None:
            from reelforge.cache import enforce_max_gb
            _ = ((extra_paths := set(enforce_max_gb(a.folder, a.max_gb, apply=False))), (have := {x.path for x in items}))
            items += [Item('cache', p, p.stat().st_size, 'max-gb cache trim') for p in sorted(extra_paths - have) if p.is_file()]
    except (OSError, ValueError, FileNotFoundError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    if a.quarantine and a.apply:
        return ((qres := quarantine_items(a.folder, items)), print(json.dumps(qres, ensure_ascii=False, indent=2)) if a.json else print(
          f"Quarantined {len(qres['moved'])} files, {size(qres['bytes_moved'])} -> {qres['run_id']}."), 1 if qres['failed'] else 0)[-1]
    gone, failed = ([], 0)
    for x in items:
        if a.apply:
            try:
                x.path.unlink()
            except OSError as e:
                print(f'error: kept {x.path}: {e.strerror}', file=sys.stderr)
                failed += 1
                continue
        _ = (gone.append(x), print(f'{x.category:<10}{size(x.size):>10}  {x.path}') if not a.json else None)
    total_b = sum(x.size for x in gone)
    if a.json:
        print(json.dumps({'applied': bool(a.apply), 'mode': 'quarantine_preview' if a.quarantine else 'delete' if a.apply else 'preview', 'count': len(gone), 'bytes': total_b,
          'failed': failed, 'items': [{'category': x.category, 'path': str(x.path), 'size': x.size, 'reason': x.reason} for x in gone]}, ensure_ascii=False, indent=2))
    else:
        _ = ((total := f'{len(gone)} files, {size(total_b)}'), print('Nothing to clean up.' if not items else f'Deleted {total}.' if a.apply else
          f'{total}. Nothing was deleted; add --apply to delete them.'))
    return 1 if failed else 0
if __name__ == '__main__':
    sys.exit(main())
