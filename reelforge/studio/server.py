"""Web page for the films of one folder: watch them, compare A and B, read the reports, edit brief.json and run it again.

  reelforge studio --root out      prints an address for the browser on this machine; Ctrl+C ends it

A project is a folder with a brief.json inside DIR, such as the --out folder of autopilot. The page is a viewer, not an editor with a timeline.
It cannot publish: for a film on HOLD it only shows the command for your terminal. Runs start without --submit, so no cloud or GPU shot is sent. What
your brief and settings run without --submit does run, such as a voice command of yours, and that may be a paid service.
Only 127.0.0.1 is served. Every start makes a new token, which is part of the address, so keep the address to yourself.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import hmac
import json
import os
import re
import secrets
import shlex
import socketserver
import subprocess
import sys
import threading
import time
import urllib.parse
from collections import deque
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, ValidationError, model_validator

from reelforge.backends.base import SAFE_ID, Strict
from reelforge.mcp_server import RpcError, Workspace, explain, finite
from reelforge.media import atomic_write_json, atomic_write_text

from . import tree

HOST = "127.0.0.1"
PAGES = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript; charset=utf-8"), "/style.css": ("style.css", "text/css; charset=utf-8")}
MEDIA = {
    r"(?:film|draft)_[AB]\.mp4": "video/mp4",
    r"report_[AB]\.png": "image/png",
    r"covers_[AB]/cover_[1-9]\.png": "image/png",
    r"autocut/(?:film|clip_0[1-9]|vertical)\.mp4": "video/mp4",
}  # nothing else is served
HEADERS = {"Content-Security-Policy": "default-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'; object-src 'none'", "X-Content-Type-Options": "nosniff",
           "Referrer-Policy": "no-referrer", "Cross-Origin-Resource-Policy": "same-origin", "Cross-Origin-Opener-Policy": "same-origin", "X-Frame-Options": "DENY",
           "Cache-Control": "no-store"}
MAX_BODY, CHUNK = 1 << 20, 1 << 16


class Refused(Exception):
    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


# ---------- what the page may ask for: a project by name and an action from a list, never a command, an engine option or a path ----------
class SaveArgs(Strict):
    project: str
    text: str
    sha256: str  # of the text the page started from


class RunArgs(Strict):
    project: str
    action: Literal["film", "draft", "covers"]
    variant: Literal["A", "B"] = "A"  # for covers


class CancelArgs(Strict):
    job: int = Field(ge=1)


class CleanArgs(Strict):
    project: str | None = None
    apply: bool = False
    quarantine: bool = True
    keep_backups: int = Field(default=1, ge=0, le=20)
    min_age_minutes: float = Field(default=60.0, ge=0.0)
    restore_run_id: str | None = None


class RerollShotArgs(Strict):
    project: str | None = None
    project_dir: str | None = None
    shot_id: str = Field(pattern=SAFE_ID)
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)
    prompt_override: str | None = Field(default=None, min_length=1, max_length=2000)
    asset_path: str | None = Field(default=None, min_length=1, max_length=500)
    rerun: bool = True

    @model_validator(mode="after")
    def _project(self):
        if not (self.project or self.project_dir):
            raise ValueError("give project or project_dir")
        return self


class BenchmarkArgs(Strict):
    project: str | None = None
    project_dir: str | None = None
    variant: Literal["A", "B"] = "A"
    track: str = "explainer_edu"

    @model_validator(mode="after")
    def _project(self):
        if not (self.project or self.project_dir):
            raise ValueError("give project or project_dir")
        return self


class AutocutArgs(Strict):
    project: str
    source: str = Field(min_length=1, max_length=200)
    action: Literal["trim-silence", "reframe"] = "reframe"
    layout: Literal["single", "auto", "split"] = "auto"


class CreateArgs(Strict):
    project: str = Field(pattern=SAFE_ID)
    topic: str | None = Field(default=None, min_length=1, max_length=500)
    script: str | None = Field(default=None, min_length=1, max_length=20000)
    title: str = Field(default="", max_length=120)
    style: str = "vox_documentary"
    aspect: Literal["9:16", "16:9", "1:1"] = "9:16"
    pacing: Literal["steady", "accelerating", "wave_pulse"] = "accelerating"
    voice: str = Field(default="", max_length=80)
    seconds: float = Field(default=24.0, ge=8.0, le=180.0)
    run: bool = False
    draft: bool = False

    @model_validator(mode="after")
    def _check(self):
        from reelforge.styles import get_style
        if bool(self.topic) == bool(self.script):
            raise ValueError("give either topic or script, not both")
        get_style(self.style)
        return self


class Job:
    def __init__(self, number: int, project: str, action: str, command: list[str]):
        self.number, self.project, self.action, self.command = number, project, action, command
        self.state, self.log, self.process = "queued", deque(maxlen=200), None

    def row(self) -> dict:
        return {"job": self.number, "project": self.project, "action": self.action, "state": self.state, "log": list(self.log)}


class Runner:
    """One child process at a time, the others wait. Cancelling ends the whole tree, FFmpeg included."""

    def __init__(self, cwd: Path):
        self.cwd, self.jobs, self.lock, self.wake, self.closed = cwd, [], threading.Lock(), threading.Event(), False
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def add(self, project: str, action: str, command: list[str]) -> dict:
        with self.lock:
            if self._busy(project):
                raise Refused(HTTPStatus.CONFLICT, "this project is already running or waiting")
            job = Job(self.jobs[-1].number + 1 if self.jobs else 1, project, action, command)
            self.jobs = [*self.jobs[-19:], job] if len(self.jobs) >= 20 and self.jobs[0].state not in ("queued", "running") else [*self.jobs, job]
            self.wake.set()
            return job.row()

    def _busy(self, project: str) -> bool:
        return any(j.project == project and j.state in ("queued", "running") for j in self.jobs)

    @contextlib.contextmanager
    def idle(self, project: str):
        """Holds back new runs of the project, for a change of its brief."""
        with self.lock:
            if self._busy(project):
                raise Refused(HTTPStatus.CONFLICT, "wait until the run has ended, or cancel it")
            yield

    def cancel(self, number: int) -> dict:
        with self.lock:
            job = next((j for j in self.jobs if j.number == number), None)
            if not job:
                raise Refused(HTTPStatus.NOT_FOUND, "no such job")
            if job.state in ("queued", "running"):
                job.state = "cancelled"
                if job.process:
                    job.process.kill_all()
            return job.row()

    def rows(self) -> list[dict]:
        with self.lock:
            return [j.row() for j in self.jobs]

    def _work(self) -> None:
        while True:
            self.wake.wait()
            with self.lock:
                if self.closed:
                    return
                job = next((j for j in self.jobs if j.state == "queued"), None)
                if not job:
                    self.wake.clear()
                    continue
                try:
                    job.process = tree.Tree(job.command, cwd=self.cwd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                except OSError as e:
                    job.state = "failed"
                    job.log.append(f"could not start: {type(e).__name__}")
                    continue
                job.state = "running"
            with job.process.stdout as out:
                for line in out:
                    job.log.append(line.decode("utf-8", "replace").rstrip()[:2000])
            code = job.process.wait()
            with self.lock:
                if job.state == "running":
                    job.state = {0: "done", 2: "waiting"}.get(code, "failed")
                job.process.release()

    def close(self) -> None:
        with self.lock:
            self.closed = True
            for j in self.jobs:
                if j.state in ("queued", "running"):
                    j.state = "cancelled"
                    if j.process:
                        j.process.kill_all()
            self.wake.set()
        self.thread.join(10)


class Studio:
    def __init__(self, root: Path, *, allow_local_gpu_submit: bool = False):
        self.work, self.token, self.media_token = Workspace(root), secrets.token_urlsafe(32), secrets.token_urlsafe(32)
        self.runner = Runner(self.work.root)
        self.allow_local_gpu_submit = bool(allow_local_gpu_submit)
        self._vram_cache: tuple[float, dict[str, Any]] = (0.0, {})

    # ---------- reading ----------
    def projects(self) -> list[str]:
        """Folders with a brief.json, by name; "." is the root itself. Links that lead out are left out."""
        out = []
        for p in [self.work.root, *sorted(self.work.root.iterdir())]:
            name = "." if p == self.work.root else p.name
            with contextlib.suppress(RpcError, OSError):
                if self.work.path(f"{name}/brief.json").is_file():
                    out.append(name)
        return out

    def known(self, name: str) -> str:
        if name not in self.projects():
            raise Refused(HTTPStatus.NOT_FOUND, "no such project")
        return name

    def json(self, name: str) -> Any:
        """A file of a project, or None when it is missing or broken."""
        try:
            return finite(json.loads(self.work.file(name).read_text(encoding="utf-8")))
        except (OSError, ValueError, RpcError):
            return None

    def file(self, project: str, name: str) -> tuple[Path, str]:
        kind = next((t for rx, t in MEDIA.items() if re.fullmatch(rx, name)), None)
        if not kind:
            raise Refused(HTTPStatus.NOT_FOUND, "no such file")
        return self.work.file(f"{self.known(project)}/{name}"), kind

    def project(self, name: str) -> dict:
        raw = self.work.file(f"{self.known(name)}/brief.json").read_bytes()
        text = raw.decode("utf-8", "replace")
        there = {}
        for f in ("film_A.mp4", "film_B.mp4", "draft_A.mp4", "draft_B.mp4", "report_A.png", "report_B.png", "autocut/vertical.mp4", "autocut/film.mp4"):
            with contextlib.suppress(OSError, RpcError):
                there[f] = self.work.file(f"{name}/{f}").stat().st_mtime_ns  # part of the address, so a new film is not taken from the old one's cache
        report = self.json(f"{name}/report.json")
        report = report if isinstance(report, dict) else None
        hold = bool(report) and report.get("status") == "HOLD"
        seen = hold and report.get("brief_sha256") == hashlib.sha256(raw).hexdigest()  # the command sends that film and refuses another brief
        return {"name": name, "brief": text, "sha256": hashlib.sha256(text.encode()).hexdigest(), "report": report, "draft_report": self.json(f"{name}/draft_report.json"),
                "files": there, "covers": {v: self.json(f"{name}/covers_{v}/covers_report.json") for v in "AB"},
                "publish": self.publish_help(name, report) if seen else None, "stale": hold and not seen}

    def publish_help(self, name: str, report: dict) -> dict:
        """The command that a person types. There is no way to run it from here."""
        both, out = report.get("variants") == "AB", []
        for v in "AB" if both else str(report.get("variants", "A"))[:1]:
            out.append(command(["reelforge", "autopilot", f"{name}/brief.json", "--out", name, *(["--ab"] if both else []), "--variant", v, "--approve-publish"]))
        return {"folder": str(self.work.root), "commands": out}

    # ---------- doing ----------
    def save(self, a: SaveArgs) -> dict:
        from reelforge.pipeline.autopilot import Brief
        with self.runner.idle(self.known(a.project)):
            path = self.work.file(f"{a.project}/brief.json")
            if hashlib.sha256(path.read_bytes().decode("utf-8", "replace").encode()).hexdigest() != a.sha256:
                raise Refused(HTTPStatus.CONFLICT, "brief.json was changed by somebody else; reload the project")
            self.work._inside(Brief.model_validate_json(a.text).model_dump())  # raises for a path that leads out of the root
            atomic_write_text(path, a.text)
        return {"sha256": hashlib.sha256(a.text.encode()).hexdigest()}

    def run(self, a: RunArgs) -> dict:
        from reelforge.pipeline.autopilot import Brief
        name = self.known(a.project)
        folder = self.work.path(name)
        python = [sys.executable, "-P", "-m", "reelforge"]  # -P: a json.py in the root must not be imported
        if a.action == "covers":
            film = self.work.media(f"{name}/film_{a.variant}.mp4")
            return self.runner.add(name, a.action, [*python, "covers", str(film), "--out", str(self.work.path(f"{name}/covers_{a.variant}"))])
        brief = self.work.load(Brief, f"{name}/brief.json")
        return self.runner.add(name, a.action, [*python, "autopilot", str(self.work.file(f"{name}/brief.json")), "--out", str(folder),
                                                *(["--ab"] if len(brief.hooks) == 2 else []), *(["--draft"] if a.action == "draft" else [])])

    def cancel(self, a: CancelArgs) -> dict:
        return self.runner.cancel(a.job)

    def clean(self, a: CleanArgs) -> dict:
        from reelforge.clean import WORKSPACE_PRESET, find, quarantine_items, restore_quarantine
        target = self.work.path(self.known(a.project)) if a.project else self.work.root
        if a.restore_run_id:
            return restore_quarantine(target, a.restore_run_id)
        items = find(target, WORKSPACE_PRESET, days=0, keep_backups=a.keep_backups, min_age_minutes=a.min_age_minutes)
        if a.apply:
            if not a.quarantine:
                raise Refused(HTTPStatus.BAD_REQUEST, "hard delete without quarantine is disabled in Studio")
            return quarantine_items(target, items)
        return {
            "applied": False,
            "count": len(items),
            "bytes": sum(x.size for x in items),
            "items": [{"category": x.category, "path": x.path.name, "size": x.size, "reason": x.reason} for x in items],
        }

    def reroll_shot(self, a: RerollShotArgs) -> dict:
        """Update and optionally rerun ONLY one target shot inside the sandboxed project, preserving all other shots and HOLD status."""
        from reelforge.pipeline.autopilot import Brief

        name = self.known(a.project or a.project_dir or "")
        folder = self.work.path(name)
        with self.runner.idle(name):
            path = self.work.file(f"{name}/brief.json")
            old_text = path.read_bytes().decode("utf-8", "replace")
            brief_obj = self.work.load(Brief, f"{name}/brief.json")
            # Preserve existing relative paths in brief.json instead of baking resolved host paths into disk JSON
            raw_obj = json.loads(old_text)
            dumped = brief_obj.model_dump(mode="json")
            if isinstance(raw_obj, dict):
                # Synchronize canonical shot IDs while keeping raw relative path strings intact on untouched shots
                for grp in ("hooks", "shots"):
                    if isinstance(raw_obj.get(grp), list) and len(raw_obj[grp]) == len(dumped[grp]):
                        for r_item, d_item in zip(raw_obj[grp], dumped[grp]):
                            if isinstance(r_item, dict):
                                r_item.setdefault("id", d_item["id"])
                dumped = raw_obj

            place = 0
            target = next((s for s in dumped["hooks"] if s.get("id") == a.shot_id), None)
            if target is None:
                for idx_s, s in enumerate(dumped["shots"], 1):
                    if s.get("id") == a.shot_id:
                        target = s
                        place = idx_s
                        break
            if target is None:
                raise Refused(HTTPStatus.NOT_FOUND, f"no such shot: {a.shot_id}")

            untouched = [s["id"] for s in (*dumped["hooks"], *dumped["shots"]) if s.get("id") != a.shot_id]
            job_map = dict(target.get("job") or {})
            if a.prompt_override is not None:
                target["picture"] = a.prompt_override
            if a.seed is not None:
                job_map["seed"] = a.seed
            if a.asset_path is not None:
                asset_file = self.work.media(a.asset_path)
                target["source"] = self.work.rel(asset_file)
                target["engine"] = "source"
                target.pop("stock_query", None)
                target.pop("fetch", None)
            if a.seed is None and a.prompt_override is None and a.asset_path is None:
                # Autopilot.job() uses brief.seed + place as initial seed; advance past it so reroll never collides
                cur_seed = int(job_map.get("seed", int(dumped.get("seed", 1)) + place))
                job_map["seed"] = (cur_seed + 1) % (2**32)
            if job_map:
                target["job"] = job_map

            updated = Brief.model_validate(dumped)
            self.work._inside(updated.model_dump())

            # Atomic backup & audit log inside sandboxed project folder
            hist_dir = self.work.path(f"{name}/reroll_history")
            hist_dir.mkdir(parents=True, exist_ok=True)
            ts = int(time.time() * 1000)
            backup_name = f"brief_{a.shot_id}_{ts}.json"
            atomic_write_text(hist_dir / backup_name, old_text)

            log_path = hist_dir / "reroll_log.json"
            entries: list[dict[str, Any]] = []
            if log_path.is_file():
                with contextlib.suppress(OSError, ValueError):
                    raw_log = json.loads(log_path.read_text(encoding="utf-8"))
                    if isinstance(raw_log, list):
                        entries = raw_log
            entries.append({
                "timestamp_ms": ts,
                "shot_id": a.shot_id,
                "seed": job_map.get("seed"),
                "prompt_override": a.prompt_override,
                "asset_path": a.asset_path,
                "backup": f"reroll_history/{backup_name}",
                "status": "HOLD",
            })
            atomic_write_json(log_path, entries[-200:])

            new_text = json.dumps(dumped, ensure_ascii=False, indent=1)
            atomic_write_text(path, new_text)
            new_sha = hashlib.sha256(new_text.encode()).hexdigest()

        job_row = None
        if a.rerun:
            python = [sys.executable, "-P", "-m", "reelforge"]
            job_row = self.runner.add(
                name,
                f"reroll:{a.shot_id}",
                [*python, "autopilot", str(self.work.file(f"{name}/brief.json")), "--out", str(folder), *(["--ab"] if len(updated.hooks) == 2 else [])],
            )
        return {
            "status": "HOLD",
            "project": name,
            "shot_id": a.shot_id,
            "updated_shot": target,
            "untouched_shots": untouched,
            "backup": f"reroll_history/{backup_name}",
            "sha256": new_sha,
            "job": job_row,
        }

    def vram_status(self) -> dict[str, Any]:
        """5-second cached read-only hardware/VRAM summary (zero UUIDs or host paths; respects --no-local-gpu)."""
        from reelforge import profile as hw_profile
        from reelforge.backends.registry import local_gpu_disabled

        locked = local_gpu_disabled()
        now = time.monotonic()
        if self._vram_cache[1] and (now - self._vram_cache[0]) < 5.0 and self._vram_cache[1].get("local_gpu_locked") == locked:
            return self._vram_cache[1]
        det = hw_profile.detect(probe_services=not locked)
        snap = {
            "local_gpu_locked": locked,
            "effective_local_tier": det["effective_local_tier"],
            "free_mib": None if locked else det["gpu"]["vram_free_mib"],
            "total_mib": det["gpu"]["vram_total_mib"],
            "comfy_local_online": det["comfy_local_online"],
            "dynamic_vram_handoff": det["dynamic_vram_handoff"],
            "allow_local_gpu_submit": self.allow_local_gpu_submit,
        }
        self._vram_cache = (now, snap)
        return snap

    def workflows(self, name: str) -> list[dict[str, Any]]:
        """List validated ComfyUI API workflow JSONs already present inside <project>/workflows/."""
        from reelforge.backends.comfy_custom import load_workflow
        proj = self.known(name)
        wf_dir = self.work.path(f"{proj}/workflows")
        if not wf_dir.is_dir():
            return []
        out = []
        for p in sorted(wf_dir.glob("*.json")):
            with contextlib.suppress(RpcError, OSError, ValueError):
                safe_p = self.work.file(f"{proj}/workflows/{p.name}")
                graph = load_workflow(safe_p)
                out.append({"name": p.name, "nodes": len(graph)})
        return out

    def autocut(self, a: AutocutArgs) -> dict[str, Any]:
        """Queue a CPU-only sandboxed autocut job (`trim-silence` or `reframe`) on an existing project media file."""
        name = self.known(a.project)
        if "/" in a.source or "\\" in a.source or ".." in a.source:
            raise Refused(HTTPStatus.BAD_REQUEST, "source must be a filename inside the project")
        src = self.work.media(f"{name}/{a.source}")
        out_dir = self.work.path(f"{name}/autocut")
        out_dir.mkdir(parents=True, exist_ok=True)
        python = [sys.executable, "-P", "-m", "reelforge"]
        if a.action == "trim-silence":
            cmd = [*python, "trim-silence", str(src), "--out", str(out_dir), "--threshold-db", "auto"]
        else:
            cmd = [*python, "reframe", str(src), "--out", str(out_dir / "vertical.mp4"), "--layout", a.layout]
        return self.runner.add(name, f"autocut:{a.action}", cmd)

    def benchmark(self, a: BenchmarkArgs) -> dict:
        """Run the 12-gate viral_benchmark alignment check on a project's rendered film (forecast always UNVERIFIED)."""
        from reelforge.qa import viral_benchmark

        name = self.known(a.project or a.project_dir or "")
        film = self.work.media(f"{name}/film_{a.variant}.mp4")
        tl_path = None
        words_path = None
        with contextlib.suppress(RpcError, OSError):
            cand_tl = self.work.file(f"{name}/film_{a.variant}.timeline.json")
            if cand_tl.is_file():
                tl_path = cand_tl
        with contextlib.suppress(RpcError, OSError):
            cand_w = self.work.file(f"{name}/words_{a.variant}.json")
            if cand_w.is_file():
                words_path = cand_w
        res = viral_benchmark.evaluate_alignment(film, tl_path, track=a.track, words_path=words_path)
        return finite(res)

    def styles(self) -> list[dict[str, Any]]:
        """Return all declarative StylePacks with runtime availability."""
        from reelforge.styles import list_styles
        return [pack.to_dict() for pack in list_styles()]

    def create(self, a: CreateArgs) -> dict[str, Any]:
        """Create a sandboxed project brief from topic or script and optionally queue an offline CPU run (always HOLD)."""
        from reelforge.audio.tts import PROVIDERS
        from reelforge.crew.ideation import ideate as run_ideate
        from reelforge.pipeline.autopilot import Brief
        from reelforge.planner.script2video import script_to_brief
        from reelforge.planner.taste import TasteProfile

        folder = self.work.path(a.project)
        if (folder / "brief.json").exists():
            raise Refused(HTTPStatus.CONFLICT, f"project {a.project} already exists")
        voice_prov = ""
        taste_obj: TasteProfile | None = None
        if v := a.voice.strip():
            known_provs = {"auto", "prerecorded", "breezy", "kokoro-fastapi", "f5", *PROVIDERS}
            if v.lower() in known_provs:
                voice_prov = v.lower()
            else:
                voice_prov = "auto"
                taste_obj = TasteProfile(voice_id=v)
        if a.script is not None:
            brief = script_to_brief(
                a.script,
                title=a.title,
                style=a.style,
                aspect=a.aspect,
                pacing=a.pacing,
                taste=taste_obj,
                voice_provider=voice_prov,
                allow_path_str=False,
            )
        else:
            assert a.topic is not None
            pack = run_ideate(a.topic, style=a.style, aspect=a.aspect, seconds=a.seconds, voice_provider=voice_prov, taste=taste_obj)
            brief = Brief.model_validate(pack["brief"])
        dumped = brief.model_dump(mode="json")
        self.work._inside(brief.model_dump())
        folder.mkdir(parents=True, exist_ok=True)
        brief_path = folder / "brief.json"
        atomic_write_json(brief_path, dumped)
        job_row = None
        if a.run:
            python = [sys.executable, "-P", "-m", "reelforge"]
            cmd = [
                *python, "autopilot", str(self.work.file(f"{a.project}/brief.json")), "--out", str(folder),
                *(["--ab"] if len(brief.hooks) == 2 else []),
                *(["--draft"] if a.draft else []),
            ]
            job_row = self.runner.add(a.project, "draft" if a.draft else "film", cmd)
        return {
            "status": "HOLD",
            "project": a.project,
            "style": brief.style,
            "aspect": a.aspect,
            "brief_path": f"{a.project}/brief.json",
            "job": job_row,
        }


ACTIONS: dict[str, tuple[type[Strict], Callable[[Studio, Any], dict]]] = {
    "/api/save": (SaveArgs, Studio.save), "/api/run": (RunArgs, Studio.run), "/api/cancel": (CancelArgs, Studio.cancel)}
STUDIO_ACTIONS: dict[str, tuple[type[Strict], Callable[[Studio, Any], dict]]] = {
    "/api/reroll-shot": (RerollShotArgs, Studio.reroll_shot),
    "/api/benchmark": (BenchmarkArgs, Studio.benchmark),
    "/api/autocut": (AutocutArgs, Studio.autocut),
    "/api/create": (CreateArgs, Studio.create),
    "/api/clean": (CleanArgs, Studio.clean),
}


def command(words: list[str]) -> str:
    """For the terminal of this system. A name that a shell could read as an instruction is not put into a command."""
    if os.name != "nt":
        return shlex.join(words)
    if any(re.search(r'["`$%!^\u201c-\u201f]', w) for w in words):
        return "rename the project folder first: its name has characters that a terminal may take for an instruction"
    return " ".join(w if re.fullmatch(r"[\w./-]+", w, re.ASCII) else f'"{w}"' for w in words)


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """First and last byte of a Range header; None: the whole file. Raises ValueError when nothing of the file is asked for."""
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip(), re.ASCII)
    if not m or not (m[1] or m[2]) or m[1] and m[2] and int(m[1]) > int(m[2]):
        return None  # not a range, or several: RFC 9110 lets a server ignore those
    first, last = (int(m[1]), min(int(m[2] or size), size - 1)) if m[1] else (max(0, size - int(m[2])), size - 1)
    if first > last:
        raise ValueError("outside the file")
    return first, last


class Handler(BaseHTTPRequestHandler):
    protocol_version, timeout, server_version, sys_version = "HTTP/1.1", 60, "reelforge", ""
    server: Server

    def log_message(self, *_):
        pass  # addresses hold tokens

    def send(self, status: int, body: bytes = b"", kind: str = "application/json; charset=utf-8", **more: str) -> None:
        self.send_response(status)
        for k, v in {**HEADERS, "Content-Type": kind, "Content-Length": str(len(body)), **{k.replace("_", "-"): v for k, v in more.items()}}.items():
            self.send_header(k, v)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def answer(self, data: Any, status: int = 200) -> None:
        self.send(status, json.dumps(data, ensure_ascii=False, default=str, allow_nan=False).encode("utf-8", "replace"))

    def handle_one(self, what: Callable[[], None]) -> None:
        try:
            if self.headers.get_all("Host", []) != [self.server.address]:  # another name for this machine: DNS rebinding
                self.close_connection = True
                if self.command == "POST":  # unread, the body would be taken for the next request, or cut off the answer
                    with contextlib.suppress(Refused):
                        self.body()
                raise Refused(HTTPStatus.FORBIDDEN, "wrong Host")
            what()
        except Refused as e:
            self.answer({"error": str(e)}, e.status)
        except ConnectionError:
            self.close_connection = True  # the player closes a video that it no longer needs
        except TimeoutError:
            self.close_connection = True
        except RpcError as e:
            self.answer({"error": str(e)}, HTTPStatus.FORBIDDEN)
        except ValidationError as e:
            self.answer({"error": explain(e)}, HTTPStatus.UNPROCESSABLE_ENTITY)
        except (OSError, ValueError, RuntimeError, RecursionError) as e:
            self.answer({"error": str(e).replace(str(self.server.studio.work.root), ".") or type(e).__name__}, HTTPStatus.BAD_REQUEST)

    def do_GET(self):
        self.handle_one(self.get)

    do_HEAD = do_GET

    def do_POST(self):
        self.handle_one(self.post)

    def need(self, given: str | None, token: str) -> None:
        if not hmac.compare_digest((given or "").encode("utf-8", "replace"), token.encode()):
            raise Refused(HTTPStatus.FORBIDDEN, "wrong or missing token; open the address that the terminal shows")

    def get(self) -> None:
        studio, u = self.server.studio, urllib.parse.urlsplit(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query, max_num_fields=8).items()}
        if u.path in PAGES:
            name, kind = PAGES[u.path]
            return self.send(200, Path(__file__).with_name(name).read_bytes(), kind)
        if u.path == "/media":  # a video element sends no headers of ours, so these addresses carry a token of their own that can only read
            self.need(q.get("token"), studio.media_token)
            return self.stream(*studio.file(q.get("project", ""), q.get("file", "")))
        if u.path not in ("/api/projects", "/api/project", "/api/jobs", "/api/benchmark", "/api/vram", "/api/workflows", "/api/styles"):
            raise Refused(HTTPStatus.NOT_FOUND, "no such address")
        self.need(self.headers.get("X-ReelForge-Token") or self.headers.get("X-FrameCraft-Token"), studio.token)
        if u.path == "/api/projects":
            self.answer({"projects": studio.projects(), "media_token": studio.media_token})
        elif u.path == "/api/jobs":
            self.answer({"jobs": studio.runner.rows()})
        elif u.path == "/api/vram":
            self.answer(studio.vram_status())
        elif u.path == "/api/styles":
            self.answer({"styles": studio.styles()})
        elif u.path == "/api/workflows":
            self.answer({"workflows": studio.workflows(q.get("name", ""))})
        elif u.path == "/api/benchmark":
            args = BenchmarkArgs.model_validate({
                "project": q.get("name") or q.get("project") or q.get("project_dir") or "",
                "variant": q.get("variant", "A"),
                "track": q.get("track", "explainer_edu"),
            })
            self.answer(studio.benchmark(args))
        else:
            self.answer(studio.project(q.get("name", "")))

    def body(self) -> bytes:
        length = self.headers.get("Content-Length", "")
        if self.headers.get("Transfer-Encoding") or not re.fullmatch(r"\d{1,9}", length, re.ASCII) or int(length) > MAX_BODY:
            self.close_connection = True
            raise Refused(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "the request needs a length of at most 1 MB")
        return self.rfile.read(int(length))

    def post(self) -> None:
        body = self.body()  # read before anything is refused, or the rest would be taken for the next request
        if self.headers.get_all("Origin", []) != [f"http://{self.server.address}"]:
            raise Refused(HTTPStatus.FORBIDDEN, "wrong Origin")
        self.need(self.headers.get("X-ReelForge-Token") or self.headers.get("X-FrameCraft-Token"), self.server.studio.token)
        spec = ACTIONS.get(self.path) or STUDIO_ACTIONS.get(self.path)
        if not spec:
            raise Refused(HTTPStatus.NOT_FOUND, "no such action")
        if self.headers.get_content_type() != "application/json":
            raise Refused(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "send JSON")
        args, do = spec
        self.answer(do(self.server.studio, args.model_validate_json(body)))

    def stream(self, path: Path, kind: str) -> None:
        """The file, or the part of it that a player asks for. Safari plays no video from a server without this."""
        with path.open("rb") as f:
            s = os.fstat(f.fileno())
            tag = f'"{s.st_mtime_ns:x}-{s.st_size:x}"'
            wanted = self.headers.get("Range") if self.headers.get("If-Range", tag) == tag else None
            try:
                part = byte_range(wanted, s.st_size)
            except ValueError:
                return self.send(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE, Content_Range=f"bytes */{s.st_size}")
            first, last = part or (0, s.st_size - 1)
            self.send_response(HTTPStatus.PARTIAL_CONTENT if part else HTTPStatus.OK)
            for k, v in {**HEADERS, "Content-Type": kind, "Content-Length": str(last - first + 1), "Accept-Ranges": "bytes", "ETag": tag,
                         **({"Content-Range": f"bytes {first}-{last}/{s.st_size}"} if part else {})}.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command == "HEAD":
                return
            f.seek(first)
            left = last - first + 1
            while left and (data := f.read(min(CHUNK, left))):
                try:
                    self.wfile.write(data)
                except OSError:  # gone; nothing more can be said on this line
                    self.close_connection = True
                    return
                left -= len(data)
            self.close_connection = self.close_connection or left > 0  # the file shrank


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let another program take over the port

    def __init__(self, root: Path, port: int = 0, *, allow_local_gpu_submit: bool = False):
        super().__init__((HOST, port), Handler)
        self.address, self.studio = f"{HOST}:{self.server_address[1]}", Studio(root, allow_local_gpu_submit=allow_local_gpu_submit)

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)  # HTTPServer would look up a name for the address
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        pass  # a broken connection is no news

    @property
    def link(self) -> str:
        return f"http://{self.address}/#token={self.studio.token}"

    def server_close(self):
        super().server_close()
        if hasattr(self, "studio"):
            self.studio.runner.close()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge studio", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="the only folder the page can read and change")
    ap.add_argument("--port", type=int, default=0, help="default: a free one")
    ap.add_argument("--allow-local-gpu-submit", action="store_true", help="explicitly allow local GPU workflow submit from Studio (default: off)")
    a = ap.parse_args(argv)
    try:
        server = Server(a.root, a.port, allow_local_gpu_submit=a.allow_local_gpu_submit)
    except (OSError, OverflowError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"ReelForge Studio for {server.studio.work.root}\n{server.link}\nCtrl+C ends it", flush=True)
    with contextlib.suppress(KeyboardInterrupt):
        server.serve_forever()
    server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
