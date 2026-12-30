"""Tests for ReelForge v7.1.0 smart hygiene: backups, scratch, redundant, shield, quarantine/restore & auto-clean."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from reelforge import __version__, clean, cli

OLD_2H = time.time() - 2 * 3600
OLD_20D = time.time() - 20 * 86400


def _put(path: Path, data: str | dict = "payload-data-1234567890") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
    os.utime(path, (OLD_2H, OLD_2H))
    return path


def test_version_is_7_1_0():
    assert __version__ == "7.1.0"


def test_backups_keep_newest_and_preserve_when_primary_missing(tmp_path: Path):
    ws = tmp_path / "ws"
    _put(ws / "script.py", "print('ok')")
    b1 = _put(ws / "script.py.bak_1", "old1")
    b2 = _put(ws / "script.py.bak_2", "old2")
    b3 = _put(ws / "script.py.bak_3", "newest")
    os.utime(b1, (OLD_2H - 300, OLD_2H - 300))
    os.utime(b2, (OLD_2H - 200, OLD_2H - 200))
    os.utime(b3, (OLD_2H - 100, OLD_2H - 100))
    # Orphan backup whose primary file does NOT exist MUST be preserved!
    orphan = _put(ws / "missing.json.bak", "{}")

    items = clean.find(ws, ("backups",), days=0, keep_backups=1, min_age_minutes=60)
    paths = {it.path for it in items}
    assert paths == {b1, b2}
    assert b3 not in paths
    assert orphan not in paths


def test_scratch_respects_active_locks_and_grace_period(tmp_path: Path):
    ws = tmp_path / "ws"
    stale = _put(ws / "_tmp_old/junk.bin", "stale-bytes-12345678")
    os.utime(ws / "_tmp_old", (OLD_2H, OLD_2H))

    fresh = _put(ws / "_tmp_fresh/live.bin", "fresh-bytes")
    os.utime(fresh, (time.time(), time.time()))
    os.utime(ws / "_tmp_fresh", (time.time(), time.time()))

    locked_dir = ws / "active_job"
    _put(locked_dir / "working.lock", "pid")
    locked_tmp = _put(locked_dir / "_tmp_work/frame.raw", "frame-bytes")
    os.utime(locked_tmp, (OLD_2H, OLD_2H))
    os.utime(locked_dir / "_tmp_work", (OLD_2H, OLD_2H))

    items = clean.find(ws, ("scratch",), days=0, min_age_minutes=60)
    paths = {it.path for it in items}
    assert stale in paths
    assert fresh not in paths
    assert locked_tmp not in paths


def test_referenced_asset_shield_protects_duplicates_and_archived(tmp_path: Path):
    ws = tmp_path / "ws"
    dup_content = "identical-content-block-0123456789ABCDEF"
    orig = _put(ws / "assets/hero.mp4", dup_content)
    dup_free = _put(ws / "drafts/hero_copy.mp4", dup_content)
    dup_shielded = _put(ws / "other/hero_archived.mp4", dup_content)
    unshielded_arch = _put(ws / "drafts/old_take_rejected.mp4", "rejected-take-content-999999")
    _put(ws / "manifest.json", {"keep": "other/hero_archived.mp4", "hero": str(orig)})

    items = clean.find(ws, ("redundant",), days=0, min_age_minutes=60)
    paths = {it.path for it in items}
    assert dup_free in paths
    assert unshielded_arch in paths
    assert orig not in paths
    assert dup_shielded not in paths


def test_symlink_and_junction_never_followed(tmp_path: Path):
    ws = tmp_path / "ws"
    outside = tmp_path / "outside"
    ext_file = _put(outside / "_tmp_ext/secret.bak", "do-not-touch")
    os.utime(outside / "_tmp_ext", (OLD_2H, OLD_2H))
    ws.mkdir()
    try:
        os.symlink(outside, ws / "linked", target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi
        _winapi.CreateJunction(str(outside), str(ws / "linked"))

    items = clean.find(ws, ("backups", "scratch", "redundant"), days=0, min_age_minutes=0)
    assert not items
    assert ext_file.is_file()


def test_quarantine_roundtrip_restore_and_purge(tmp_path: Path):
    ws = tmp_path / "ws"
    _put(ws / "notes.txt", "keep-primary")
    old_bak = _put(ws / "notes.txt.bak_1", "old-bak-content")
    new_bak = _put(ws / "notes.txt.bak_2", "new-bak-content")
    os.utime(old_bak, (OLD_2H - 100, OLD_2H - 100))
    os.utime(new_bak, (OLD_2H, OLD_2H))
    tmp_f = _put(ws / "_tmp_run/a.tmp", "tmp-payload-123456")
    os.utime(ws / "_tmp_run", (OLD_2H, OLD_2H))

    assert cli.main(["clean", str(ws), "--preset", "workspace", "--min-age-minutes", "60", "--quarantine", "--apply", "--json"]) == 0
    assert not old_bak.exists() and not tmp_f.exists() and new_bak.is_file()

    q_root = ws / clean.QUARANTINE_DIRNAME
    batches = [p.name for p in q_root.iterdir() if p.is_dir()]
    assert len(batches) == 1
    rid = batches[0]

    # Restore roundtrip verifies SHA256 and puts every file back exactly where it lived
    assert cli.main(["clean", str(ws), "--restore", rid]) == 0
    assert old_bak.read_text(encoding="utf-8") == "old-bak-content"
    assert tmp_f.read_text(encoding="utf-8") == "tmp-payload-123456"

    # Purge only deletes expired quarantine batches
    q_res = clean.quarantine_items(ws, clean.find(ws, ("backups", "scratch"), days=0, min_age_minutes=60), run_id="old_batch")
    assert q_res["run_id"] == "old_batch"
    os.utime(q_root / "old_batch", (OLD_20D, OLD_20D))
    dry = clean.purge_quarantine(ws, older_than_days=14, apply=False)
    assert len(dry["batches"]) == 1 and (q_root / "old_batch").is_dir()
    done = clean.purge_quarantine(ws, older_than_days=14, apply=True)
    assert len(done["batches"]) == 1 and not (q_root / "old_batch").exists()


def test_auto_clean_skips_on_failure_and_quarantines_on_success(tmp_path: Path):
    ws = tmp_path / "ws"
    junk = _put(ws / "_tmp_job/part.tmp", "temp-data-123456")
    os.utime(ws / "_tmp_job", (OLD_2H, OLD_2H))
    pol = clean.AutoCleanPolicy(enabled=True, quarantine=True, min_age_minutes=60)

    res_fail = clean.auto_clean_workspace(ws, pol, succeeded=False)
    assert res_fail["skipped"] is True and junk.is_file()

    res_ok = clean.auto_clean_workspace(ws, pol, succeeded=True)
    assert res_ok["skipped"] is False and res_ok["mode"] == "quarantine"
    assert not junk.exists() and res_ok["run_id"] is not None
    assert len(res_ok["moved"]) == 1


def test_adversarial_run_id_nested_lock_and_bak_media_guard(tmp_path: Path):
    import pytest

    ws = tmp_path / "ws"
    _put(ws / "foo", "primary")
    media_bak_name = _put(ws / "foo.bak.mp4", "real-video-bytes-123456")
    nested_lock_tmp = _put(ws / "_tmp_nested/sub/job.lock", "lock")
    nested_lock_file = _put(ws / "_tmp_nested/sub/frame.raw", "frame-bytes-123456")
    os.utime(ws / "_tmp_nested", (OLD_2H, OLD_2H))
    os.utime(ws / "_tmp_nested/sub", (OLD_2H, OLD_2H))

    items = clean.find(ws, ("backups", "scratch"), days=0, min_age_minutes=60)
    paths = {it.path for it in items}
    assert media_bak_name not in paths
    assert nested_lock_tmp not in paths
    assert nested_lock_file not in paths

    for bad_id in ("", ".", "..", "C:evil", "../escape", "a/b", "a\\b", "-bad", "CON", "nul", "COM1", "lpt9"):
        with pytest.raises(ValueError):
            clean.restore_quarantine(ws, bad_id)
        with pytest.raises(ValueError):
            clean._validate_run_id(bad_id)


def test_hard_protect_film_publish_report_and_no_overwrite_restore(tmp_path: Path):
    ws = tmp_path / "ws"
    # Earlier copy must NOT cause film_A.mp4 to be flagged as duplicate
    older_copy = _put(ws / "film_A_copy.mp4", "identical-master-video-bytes-0001")
    os.utime(older_copy, (OLD_2H - 500, OLD_2H - 500))
    master_film = _put(ws / "film_A.mp4", "identical-master-video-bytes-0001")
    # publish_report_A.json must protect referenced media
    pub_ref = _put(ws / "clips/s01_archived.mp4", "referenced-by-publish-report")
    _put(ws / "publish_report_A.json", {"source": "clips/s01_archived.mp4"})
    # Non-media markdown summary with _rejected in name must NOT be flagged
    md_note = _put(ws / "notes/why_v1_rejected_summary.md", "audit notes")
    # Scratch dir containing a fresh file must skip the entire dir
    mix_old = _put(ws / "_tmp_mix/old.tmp", "old-bytes-123456")
    mix_fresh = _put(ws / "_tmp_mix/fresh.tmp", "fresh-bytes-123456")
    os.utime(mix_fresh, (time.time(), time.time()))
    os.utime(ws / "_tmp_mix", (OLD_2H, OLD_2H))

    items = clean.find(ws, ("scratch", "redundant"), days=0, min_age_minutes=60)
    paths = {it.path for it in items}
    assert older_copy in paths
    assert master_film not in paths
    assert pub_ref not in paths
    assert md_note not in paths
    assert mix_old not in paths and mix_fresh not in paths

    # Restore must refuse to overwrite an existing newer file at original path
    q_res = clean.quarantine_items(ws, [clean.Item("redundant", older_copy, older_copy.stat().st_size, "dup")])
    _put(older_copy, "user-created-newer-file")
    rest = clean.restore_quarantine(ws, q_res["run_id"])
    assert rest["restored"] == [] and len(rest["failed"]) == 1
    assert older_copy.read_text(encoding="utf-8") == "user-created-newer-file"
