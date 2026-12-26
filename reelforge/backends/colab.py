"""Google Colab adapter: writes a ready-to-run notebook with the job filled in. Open it in Colab and choose Run all.

Colab has no public job API for personal accounts, so submit() ends at a bundle on disk; it never drives a browser.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import sys
import uuid
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from pydantic import Field

from reelforge.media import atomic_write_json, is_media, read_image, sha256_file

from .base import SAFE_ID, SHA256, BackendError, JobSpec, RenderBackend, RenderResult, Strict
from .comfy_remote import IMAGE_MODELS, VIDEO_MODELS, WAN22_TI2V_5B_MODELS, ComfyParams, build_workflow, comfy_errors, input_name
from .registry import native, native_size
from .threejs_fx import HEX

TEMPLATES = Path(__file__).parent / "colab_templates"
BLENDER, COMFY = TEMPLATES / "blender_3d_studio.ipynb", TEMPLATES / "comfyui_cloud_start_end.ipynb"
FREE_BATCH = TEMPLATES / "colab_free_t4_batch.ipynb"
PRO_WORKER = TEMPLATES / "colab_pro_https_worker.ipynb"
ALLOWED_IMPORT_EXTS = frozenset({".mp4", ".png", ".jpg", ".jpeg", ".webp", ".wav"})
IMAGE_IMPORT_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})
MAX_MANIFEST_BYTES = 1 * 1024 * 1024
MAX_SINGLE_FILE_BYTES = 512 * 1024 * 1024
MAX_TOTAL_IMPORT_BYTES = 2 * 1024 * 1024 * 1024
_SHA256_RX = re.compile(SHA256)
_SAFE_ID_RX = re.compile(SAFE_ID)
_COLAB_VIDEO_ENGINES = frozenset({"wan", "wan22_ti2v_5b"})


class BlenderParams(Strict):
    """params of a scene3d job. model_glb is a file name inside the job's Drive folder; empty uses a placeholder cylinder."""
    model_glb: str = Field(default="", pattern=r"^(?:[\w-]+\.glb)?$")
    samples: int = Field(default=128, ge=1, le=4096)
    orbit_deg: float = Field(default=40, ge=-360, le=360)
    background: str = Field(default="#C9CDD0", pattern=HEX)
    subject_color: str = Field(default="#B9C4C9", pattern=HEX)


def job_document(job: JobSpec) -> dict:
    """What the notebook receives. Contains no local paths."""
    d = {"id": job.id, "kind": job.kind, "width": job.width, "height": job.height, "fps": job.fps, "num_frames": job.num_frames, "seed": job.seed}
    if job.kind == "scene3d":
        return d | BlenderParams(**job.params).model_dump()
    inputs = {}
    models = IMAGE_MODELS
    if job.kind == "video":
        models = WAN22_TI2V_5B_MODELS if ComfyParams(**job.params).engine == "wan22_ti2v_5b" else VIDEO_MODELS
        if job.frames:
            inputs[input_name(job, "start")] = job.frames.start_sha256
            if job.frames.end:
                inputs[input_name(job, "end")] = job.frames.end_sha256
    return d | {"inputs": inputs, "models": models, "workflow": build_workflow(job)}


def fill(template: Path, document: dict) -> dict:
    """Replace the cell tagged "parameters" (papermill convention)."""
    nb = json.loads(template.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if "parameters" in c["metadata"].get("tags", [])]
    if len(cells) != 1:
        raise ValueError(f"{template.name} needs exactly one cell tagged parameters")
    cells[0]["source"] = ["import json\n", f"JOB = json.loads({json.dumps(document, ensure_ascii=False)!r})"]
    return nb


class ColabBackend(RenderBackend):
    name = "colab"
    kinds = frozenset({"scene3d", "video", "image"})

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        if job.kind == "scene3d":
            try:
                BlenderParams(**job.params)
            except (ValueError, TypeError) as e:
                out.append(str(e))
            return out
        out += comfy_errors(job)
        # The notebook downloads a fixed, hash-checked model list, so other engines and file names would fail in Colab.
        if not out and (job.kind == "video" and ComfyParams(**job.params).engine not in _COLAB_VIDEO_ENGINES or ComfyParams(**job.params).files):
            out.append("the Colab notebook runs the default Wan or FLUX models only")
        return out

    def workflow(self, job: JobSpec) -> dict:
        nb = json.loads((BLENDER if job.kind == "scene3d" else COMFY).read_text(encoding="utf-8"))
        return {"cells": [c["source"] for c in nb["cells"]], "job": job_document(job)}

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata={"job": job_document(job)})

    def submit(self, job: JobSpec) -> RenderResult:
        """Write <out_dir>/<job id>/ with the notebook and input frames. Upload the folder to Drive as MyDrive/reelforge/<job id>."""
        doc = self.plan(job).metadata["job"]
        folder = self.out_dir / job.id
        if folder.exists():
            raise BackendError(f"{folder.name} already exists; use a new job id")
        folder.mkdir(parents=True)
        nb = folder / f"{job.id}.ipynb"
        nb.write_text(json.dumps(fill(BLENDER if job.kind == "scene3d" else COMFY, doc), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
        files = [nb]
        for slot in ("start", "end"):
            src = getattr(job.frames, slot) if job.kind == "video" else None
            if src:
                files.append(Path(shutil.copyfile(src, folder / input_name(job, slot))))
        return RenderResult(job_id=job.id, backend=self.name, status="planned", outputs=tuple(files),
                            metadata={"next": f"upload the folder to MyDrive/reelforge/{job.id}, open the notebook in Colab, Run all"})


def fill_batch(template: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    """Fill the `parameters` cell of `colab_free_t4_batch.ipynb` with the whole-brief batch manifest."""
    nb = json.loads(template.read_text(encoding="utf-8"))
    cells = [c for c in nb["cells"] if "parameters" in c["metadata"].get("tags", [])]
    if len(cells) != 1:
        raise ValueError(f"{template.name} needs exactly one cell tagged parameters")
    cells[0]["source"] = ["import json\n", f"BATCH = json.loads({json.dumps(manifest, ensure_ascii=False)!r})"]
    return nb


def pack_colab_batch(brief_or_path: Any, out_dir: Path) -> dict[str, Any]:
    """Package an entire Brief into one ToS-safe offline Free T4 batch folder (zero tunnels, zero personal paths)."""
    from reelforge.pipeline.autopilot import Brief
    from reelforge.pipeline.timing import resolve_timing

    brief = brief_or_path if isinstance(brief_or_path, Brief) else Brief.model_validate_json(Path(brief_or_path).read_bytes())
    variants = "AB" if len(brief.hooks) == 2 else "A"
    timings = resolve_timing(brief, variants)
    shots_map = {s.id: s for s in (*brief.hooks, *brief.shots)}
    shot_frames = {st.id: st.frames for t in timings.values() for st in t.shots}
    handles: dict[str, int] = {}
    for t in timings.values():
        for a_st, b_st in zip(t.shots, t.shots[1:]):
            tr = shots_map[b_st.id].transition
            if tr and tr.handle:
                handles[a_st.id] = max(handles.get(a_st.id, 0), tr.handle)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    inputs_dir = out / "inputs"
    inputs_dir.mkdir(exist_ok=True)

    jobs: list[dict[str, Any]] = []
    copied_inputs: dict[str, str] = {}
    for s in (*brief.hooks, *brief.shots):
        if s.source or s.stock_query or s.fetch:
            continue
        job_inputs: dict[str, str] = {}
        for slot, ref in (("start", s.start), ("end", s.end)):
            if ref is not None and ref.path.is_file():
                digest = sha256_file(ref.path)
                fname = f"{digest[:12]}_{slot}{ref.path.suffix.lower() or '.png'}"
                dest = inputs_dir / fname
                if not dest.is_file():
                    shutil.copy2(ref.path, dest)
                job_inputs[slot] = f"inputs/{fname}"
                copied_inputs[f"inputs/{fname}"] = digest
        raw_frames = shot_frames.get(s.id, max(1, round(s.seconds * brief.fps))) + handles.get(s.id, 0)
        if s.kind == "video":
            job_w, job_h = native_size("comfy_remote", "video", s.params, brief.width, brief.height)
            need_frames, job_fps = native("comfy_remote", "video", s.params, raw_frames, brief.fps)
        elif s.kind == "image":
            job_w, job_h = native_size("comfy_remote", "image", s.params, brief.width, brief.height)
            need_frames, job_fps = 1, brief.fps
        else:
            job_w, job_h, need_frames, job_fps = brief.width, brief.height, raw_frames, brief.fps
        jobs.append({
            "job_id": s.id,
            "kind": s.kind,
            "prompt": f"{s.picture}. Motion: {s.cause}. {brief.scene}",
            "width": job_w,
            "height": job_h,
            "fps": job_fps,
            "num_frames": need_frames,
            "ext": ".png" if s.kind == "image" else ".mp4",
            "inputs": job_inputs,
        })
    if brief.music is not None and brief.music.provider in ("ace_step", "diffrhythm", "auto") and brief.music.source is None:
        total_s = sum(s.seconds for s in (brief.hooks[0], *brief.shots))
        jobs.append({
            "job_id": "music_bed",
            "kind": "music",
            "provider": brief.music.provider,
            "prompt": brief.music.prompt or brief.meta.title,
            "instrumental": brief.music.instrumental,
            "seconds": round(total_s, 3),
            "ext": ".wav",
            "inputs": {},
        })

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "brief_id": brief.id,
        "status": "HOLD",
        "tos_mode": "offline_batch_no_tunnel",
        "jobs": jobs,
        "inputs_sha256": copied_inputs,
    }
    manifest_path = out / "batch_manifest.json"
    atomic_write_json(manifest_path, manifest)
    nb_path = out / "colab_free_t4_batch.ipynb"
    nb_path.write_text(json.dumps(fill_batch(FREE_BATCH, manifest), ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    return {
        "status": "HOLD",
        "brief_id": brief.id,
        "tos_mode": "offline_batch_no_tunnel",
        "job_count": len(jobs),
        "manifest": str(manifest_path),
        "notebook": str(nb_path),
    }


def execute_batch_manifest(work_dir: Path, runner: Callable[[dict[str, Any], Path], None]) -> dict[str, Any]:
    """Execute `batch_manifest.json` with atomic `.part` + SHA-256 receipt checkpointing and produce `deliverables.zip`.

    Exact Python equivalent of `colab_free_t4_batch.ipynb` so interrupted runs resume cleanly skipping verified receipts.
    """
    work = Path(work_dir)
    manifest = json.loads((work / "batch_manifest.json").read_text(encoding="utf-8"))
    out = work / "outputs"
    if work.is_symlink() or out.is_symlink():
        raise BackendError("refusing to execute batch inside symlink directory")
    out.mkdir(parents=True, exist_ok=True)
    out_resolved = out.resolve()
    files_sha: dict[str, str] = {}
    skipped: list[str] = []
    ran: list[str] = []

    for job in manifest.get("jobs", []):
        jid = str(job.get("job_id", ""))
        ext = str(job.get("ext", ".mp4")).lower()
        if not _SAFE_ID_RX.fullmatch(jid):
            raise BackendError(f"unsafe batch job_id rejected: {jid!r}")
        if ext not in ALLOWED_IMPORT_EXTS:
            raise BackendError(f"unsupported batch job extension rejected: {ext!r}")
        final_p = out / f"{jid}{ext}"
        rcpt_p = out / f"{jid}{ext}.receipt.json"
        part_p = out / f"{jid}.part{ext}"
        for cand in (final_p, rcpt_p, part_p):
            if cand.is_symlink() or not cand.resolve().is_relative_to(out_resolved):
                raise BackendError(f"batch path escapes outputs directory: {jid!r}")
        if final_p.is_file() and rcpt_p.is_file():
            rcpt = json.loads(rcpt_p.read_text(encoding="utf-8"))
            if rcpt.get("sha256") == sha256_file(final_p):
                files_sha[final_p.name] = rcpt["sha256"]
                skipped.append(jid)
                continue
        try:
            runner(job, part_p)
            if not part_p.is_file():
                raise BackendError(f"batch runner did not write {part_p.name}")
            digest = sha256_file(part_p)
            os.replace(part_p, final_p)
            atomic_write_json(rcpt_p, {"job_id": jid, "sha256": digest, "status": "HOLD"})
            files_sha[final_p.name] = digest
            ran.append(jid)
        finally:
            part_p.unlink(missing_ok=True)

    sha_manifest = {"schema_version": 1, "brief_id": manifest["brief_id"], "status": "HOLD", "files": files_sha}
    sha_path = work / "deliverables.sha256.json"
    atomic_write_json(sha_path, sha_manifest)
    zip_path = work / "deliverables.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.write(sha_path, arcname="deliverables.sha256.json")
        for fname in sorted(files_sha):
            zf.write(out / fname, arcname=f"outputs/{fname}")
    return {
        "status": "HOLD",
        "zip": str(zip_path),
        "skipped": skipped,
        "ran": ran,
        "files": files_sha,
    }


def _read_zip_bounded(zf: zipfile.ZipFile, info: zipfile.ZipInfo, max_bytes: int, dest_fd: int | None = None) -> bytes | int:
    """Stream a ZIP entry enforcing strict decompressed byte caps (blocks Zip Bombs) and rejecting symlinks."""
    if stat.S_ISLNK(info.external_attr >> 16):
        raise BackendError(f"refused symlink entry inside zip archive: {info.filename!r}")
    if info.file_size > max_bytes:
        raise BackendError(f"zip entry {info.filename!r} exceeds {max_bytes} byte safety cap")
    total = 0
    chunks: list[bytes] = []
    with zf.open(info, "r") as src:
        while True:
            buf = src.read(1 << 20)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise BackendError(f"zip entry {info.filename!r} exceeded {max_bytes} byte decompressed limit (zip bomb guard)")
            if dest_fd is not None:
                os.write(dest_fd, buf)
            else:
                chunks.append(buf)
    return total if dest_fd is not None else b"".join(chunks)


def import_colab_deliverables(zip_path: Path, out_dir: Path, *, verify_media: bool = True) -> dict[str, Any]:
    """Verify SHA-256 manifest, block Zip Slip/symlinks/Zip Bombs, and land verified Colab deliverables into `out_dir/clips/`."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"missing deliverables archive: {zp.name}")
    out_root = Path(out_dir)
    dest_clips = out_root / "clips"
    if out_root.is_symlink() or dest_clips.is_symlink():
        raise BackendError("refusing to import into symlink destination directory")
    dest_clips.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest_clips.resolve()
    imported: dict[str, str] = {}
    total_bytes = 0

    with zipfile.ZipFile(zp, "r") as zf:
        by_name = {info.filename: info for info in zf.infolist()}
        if "deliverables.sha256.json" not in by_name:
            raise BackendError("deliverables.zip is missing deliverables.sha256.json")
        raw_manifest = _read_zip_bounded(zf, by_name["deliverables.sha256.json"], MAX_MANIFEST_BYTES)
        assert isinstance(raw_manifest, bytes)
        manifest = json.loads(raw_manifest.decode("utf-8"))
        expected_files = manifest.get("files")
        if not isinstance(expected_files, dict) or not expected_files:
            raise BackendError("deliverables.sha256.json has no files to import")

        for fname, expected_sha in expected_files.items():
            if not isinstance(fname, str) or "/" in fname or "\\" in fname or ".." in fname or Path(fname).name != fname:
                raise BackendError(f"unsafe deliverable filename rejected: {fname!r}")
            if not isinstance(expected_sha, str) or not _SHA256_RX.fullmatch(expected_sha):
                raise BackendError(f"invalid sha256 digest for deliverable {fname!r}")
            ext = Path(fname).suffix.lower()
            if ext not in ALLOWED_IMPORT_EXTS:
                raise BackendError(f"unsupported deliverable extension: {fname!r}")
            arc = f"outputs/{fname}"
            if arc not in by_name:
                raise BackendError(f"deliverables.zip missing declared file {arc}")
            target = dest_clips / fname
            if target.is_symlink() or not target.resolve().is_relative_to(dest_resolved):
                raise BackendError(f"zip path escapes destination or targets symlink: {fname!r}")
            part = dest_clips / f"{target.stem}.{uuid.uuid4().hex[:8]}.part{ext}"
            fd = os.open(str(part), os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0), 0o600)
            try:
                try:
                    n_written = _read_zip_bounded(zf, by_name[arc], min(MAX_SINGLE_FILE_BYTES, MAX_TOTAL_IMPORT_BYTES - total_bytes), dest_fd=fd)
                    assert isinstance(n_written, int)
                    total_bytes += n_written
                finally:
                    os.close(fd)
                actual_sha = sha256_file(part)
                if actual_sha != expected_sha:
                    raise BackendError(f"SHA-256 mismatch on {fname}: expected {expected_sha[:12]}, got {actual_sha[:12]}")
                if verify_media:
                    if ext in (".mp4", ".wav") and not is_media(part):
                        raise BackendError(f"deliverable {fname} is not a valid media container")
                    if ext in IMAGE_IMPORT_EXTS:
                        try:
                            read_image(part)
                        except (OSError, ValueError) as e:
                            raise BackendError(f"deliverable {fname} failed image verification: {e}") from e
                os.replace(part, target)
            finally:
                part.unlink(missing_ok=True)
            imported[fname] = actual_sha

    return {
        "status": "HOLD",
        "brief_id": manifest.get("brief_id", ""),
        "imported_count": len(imported),
        "clips_dir": str(dest_clips),
        "files": imported,
    }


def main_pack(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge colab-pack", description="Package a brief into a ToS-safe Free Colab T4 batch notebook.")
    ap.add_argument("brief", type=Path, help="Path to brief.json")
    ap.add_argument("--out", type=Path, default=Path("out/colab_batch"), help="Destination folder")
    a = ap.parse_args(argv)
    try:
        r = pack_colab_batch(a.brief, a.out)
    except (BackendError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


def main_import(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge colab-import", description="Verify and import deliverables.zip from Google Colab.")
    ap.add_argument("archive", type=Path, help="Path to deliverables.zip")
    ap.add_argument("--out", type=Path, default=Path("out/autopilot"), help="Autopilot output folder")
    a = ap.parse_args(argv)
    try:
        r = import_colab_deliverables(a.archive, a.out)
    except (BackendError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0
