"""MCP server for AI agents: six tools that prepare and check a film, and none that can publish it.

  reelforge mcp --root DIR      JSON-RPC 2.0 over stdin and stdout, one message per line; an MCP client starts this command

It speaks two generations of the protocol, chosen per message. A request that names its version in _meta is served by revision 2026-07-28, without a
handshake. Everything else gets the older revisions, 2024-11-05 to 2025-11-25, which open with initialize.

Every path an agent names, also inside a timeline or a brief, has to lie in DIR after links are followed. Every tool that writes takes a new or
empty folder in DIR, so nothing is overwritten. Sending a film needs a person: reelforge publish --approve-publish in a terminal.
"""
from __future__ import annotations

import argparse
import contextlib
import functools
import json
import math
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import Field, ValidationError, model_validator

from reelforge import __version__
from reelforge.backends.base import Strict

PROTOCOLS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # these open with initialize
MODERN = ("2026-07-28",)  # no handshake: every request carries its version and the capabilities of the client in _meta
META = "io.modelcontextprotocol/"
CACHE = {"ttlMs": 300_000, "cacheScope": "public"}  # the same for everybody until the server is replaced by a newer one
PARSE, INVALID_REQUEST, NO_METHOD, INVALID_PARAMS, OUTSIDE_ROOT, BAD_VERSION = -32700, -32600, -32601, -32602, -32010, -32022
ME = {"name": "reelforge", "title": "ReelForge", "version": __version__}
RULE = "This server prepares and checks films. It cannot publish. A person watches the film and sends it with reelforge publish --approve-publish."


class RpcError(Exception):
    def __init__(self, code: int, error_code: str, message: str, **data):
        super().__init__(message)
        self.code, self.error_code, self.data = code, error_code, data


def explain(e: ValidationError) -> str:
    return "; ".join(f"{'.'.join(map(str, x['loc'])) or 'arguments'}: {x['msg']}" for x in e.errors(include_input=False, include_url=False))


# ---------- arguments ----------
OUT = Field(min_length=1, description="New or empty folder inside the root for the results")


class DoctorArgs(Strict):
    pass


class PlanArgs(Strict):
    out: str = OUT
    brief: str | None = Field(default=None, description="Path of an existing brief.json to check")
    template: str | None = Field(default=None, min_length=1, description="Title to put on the sample storyboard, as a start for a new brief")
    style: str | None = Field(default=None, min_length=1, description="Optional StylePack id or alias when starting from a template")
    target_lane: Literal["auto", "colab_free_batch", "cloud_worker", "local_cpu"] = Field(
        default="auto",
        description="Optional offline planning lane (colab_free_batch writes a colab_batch_manifest.json preflight without network access)",
    )

    @model_validator(mode="after")
    def _one(self):
        if (self.brief is None) == (self.template is None):
            raise ValueError("give either brief or template")
        if self.style is not None and self.template is None:
            raise ValueError("style is only used with template")
        return self


class AssembleArgs(Strict):
    out: str = OUT
    timeline: str | None = Field(default=None, description="Path of a timeline.json with finished clips")
    demo: bool = Field(default=False, description="Make the offline sample film with report and package instead")
    voice: str | None = Field(default=None, description="Narration file; the audio of the timeline becomes the music under it")
    words: str | None = Field(default=None, description="words.json for karaoke captions")

    @model_validator(mode="after")
    def _one(self):
        if (self.timeline is None) == (not self.demo):
            raise ValueError("give either timeline or demo")
        if self.demo and (self.voice or self.words):
            raise ValueError("voice and words need a timeline")
        return self


class AuditArgs(Strict):
    video: str = Field(min_length=1, description="Path of the finished film")
    timeline: str | None = Field(default=None, description="Its timeline.json. Without it text contrast is not measured, and size and frame rate are not judged")
    min_shots: int = Field(default=3, ge=1, description="1 for a one-take film")


class SubtitleArgs(Strict):
    words: str = Field(min_length=1, description="Path of words.json")
    out: str = OUT
    width: int = Field(default=1080, ge=16, description="Picture size of the film, for the ASS file")
    height: int = Field(default=1920, ge=16)


class PackArgs(Strict):
    video: str = Field(min_length=1, description="Path of the finished film")
    meta: str = Field(min_length=1, description="Path of a JSON file with title, description, tags, language, privacy")
    out: str = OUT
    platforms: tuple[str, ...] = Field(default=("all",), min_length=1, description="Built-in platform names, or all")
    provenance: str | None = Field(default=None, description="Default: provenance.json next to the film")


class ProduceBibleArgs(Strict):
    topic: str = Field(min_length=1, description="Subject or product concept for the 5-piece production bible")
    out: str = OUT
    style: str = Field(default="luxury_editorial", min_length=1, description="Style matrix id, benchmark id, or StylePack id")
    seconds: float = Field(default=24.0, ge=12.0, le=60.0)
    aspect: Literal["9:16", "16:9", "1:1"] = "9:16"
    viral_corpus: str | None = Field(default=None, description="Optional local JSON path inside root with custom numeric benchmarks")
    silent_luxury: bool = False


class AntiSlopArgs(Strict):
    video: str | None = Field(default=None, description="Optional path of film inside root to audit")
    texts: tuple[str, ...] = Field(default=(), description="Optional copy lines to check for AI cliches, catalog drone, and emoji clutter")
    style: str = Field(default="", description="Optional style id")
    strict: bool = False


# ---------- tools ----------
class Workspace:
    """The tools, limited to one folder."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(f"{root} is not a folder")

    # shortcut: checked before use, so a second program that swaps a folder for a link in between wins; run the server in a container against that
    def path(self, name: str) -> Path:
        """The real place of a path, links followed. Relative paths start at the root."""
        raw = Path(name) if "\0" not in name else None
        if raw is not None and (
            (raw.drive and not raw.root)
            or name.startswith(("\\", "/"))
            or (re.match(r"^[A-Za-z]:", name) and not raw.is_absolute())
        ):
            # Windows drive-relative (e.g. C:secret.yaml) or root-relative (\outside) rejected on all OSes
            if not raw.is_absolute():
                raise RpcError(OUTSIDE_ROOT, "PATH_OUTSIDE_ROOT", f"{name!r} is outside the root folder of this server")
        try:
            p = None if raw is None else (self.root / raw).resolve()
        except (OSError, ValueError, RuntimeError):
            p = None
        if p is None:
            raise RpcError(INVALID_PARAMS, "INVALID_ARGUMENT", f"not a usable path: {name!r}")
        if not p.is_relative_to(self.root):
            raise RpcError(OUTSIDE_ROOT, "PATH_OUTSIDE_ROOT", f"{name!r} is outside the root folder of this server")
        return p

    def file(self, name: str) -> Path:
        if not (p := self.path(name)).is_file():
            raise FileNotFoundError(f"no such file: {name}")
        return p

    def media(self, name: str | Path) -> Path:
        """A real video or sound file, and no playlist or script."""
        from reelforge.media import is_media
        p = self.file(str(name))
        if not is_media(p):
            raise ValueError(f"{p.name} is not a video or sound file (mp4, mov, mkv, webm, avi, wav, flac, ogg, mp3, aac)")
        return p

    def folder(self, name: str) -> Path:
        p = self.path(name)
        if p.exists() and (not p.is_dir() or any(p.iterdir())):
            raise FileExistsError(f"{name} already exists and is not empty; choose a new folder")
        p.mkdir(parents=True, exist_ok=True)
        return p

    def load(self, model, name: str):
        """A JSON file whose own paths are checked too, and made absolute."""
        found = model.model_validate_json(self.file(name).read_bytes())
        return model.model_validate(self._inside(found.model_dump()))

    def _inside(self, x: Any, loose: bool = False) -> Any:
        """loose: free text of an engine, where any string may or may not be a path."""
        if isinstance(x, Path):
            return self.path(str(x))
        if isinstance(x, dict):
            return {k: self._inside(v, loose or k in ("params", "job", "suite", "fetch")) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [self._inside(v, loose) for v in x]
        if loose and isinstance(x, str):
            if "\0" in x or re.match(r"^[A-Za-z]:", x) or x.startswith(("\\", "/")):
                self.path(x)
            with contextlib.suppress(OSError, ValueError):  # text that is no path at all
                p = Path(x)
                if p.is_absolute() or p.anchor or p.drive or p.root or ".." in p.parts or (self.root / p).exists():
                    self.path(x)
        return x

    def rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def files(self, folder: Path) -> list[str]:
        return sorted(self.rel(p) for p in folder.rglob("*") if p.is_file())

    def doctor(self, a: DoctorArgs) -> dict:
        from reelforge import profile
        from reelforge.doctor import report
        from reelforge.providers import capabilities_summary
        rep = report()
        rep["hardware_profile"] = profile.detect(probe_services=False)
        rep["providers"] = capabilities_summary()
        return rep

    def plan(self, a: PlanArgs) -> dict:
        from reelforge.backends.base import BackendError
        from reelforge.media import atomic_write_json
        from reelforge.pipeline.autopilot import Autopilot, Brief, from_template

        class Plan(Autopilot):
            """The offline stages only: no speech program, no stock search, no source plugin, no rendering."""
            def speak(self):
                return {}

            def find_stock(self):
                self.sources |= {k: None for k, s in self.shots.items() if s.stock_query or s.fetch}

            def clip(self, k):
                return self.out / "clips" / f"{k}.mp4"

        brief = self.load(Brief, a.brief) if a.brief else from_template(a.template)
        if a.style:
            from reelforge.styles import get_style, safe_area_for_aspect
            pack = get_style(a.style)
            brief = brief.model_copy(update={"style": pack.id, "safe_area": safe_area_for_aspect(brief.width, brief.height)})
        out = self.folder(a.out)
        atomic_write_json(out / "brief.json", brief.model_dump(mode="json"))
        plan, stages = Plan(brief, out, ab=len(brief.hooks) == 2), []
        for name, step in (("timing", plan.resolve), ("routing", plan.route), ("storyboard", plan.storyboard), ("schedule", plan.plan), ("look", plan.look), ("rules", plan.rules)):
            try:
                r = step()
            except (BackendError, ValueError, OSError, RuntimeError) as e:
                r = {"status": "FAIL", "detail": str(e)}
            stages.append({"name": name, **r})
            if r["status"] != "PASS":
                break
        ok = stages[-1]["status"] == "PASS"
        if ok and a.target_lane == "colab_free_batch":
            batch_jobs = [
                {"shot_id": sid, "engine": eng, "frames": plan.need(sid), "width": brief.width, "height": brief.height}
                for sid, eng in plan.engine.items()
                if eng != "source"
            ]
            atomic_write_json(out / "colab_batch_manifest.json", {
                "schema_version": 1,
                "brief_id": brief.id,
                "target_lane": "colab_free_batch",
                "status": "HOLD",
                "tos_mode": "offline_batch_no_tunnel",
                "jobs": batch_jobs,
            })
        return {"status": "HOLD" if ok else "FAIL", "target_lane": a.target_lane, "stages": stages, "files": self.files(out),
                "note": "A plan, not a film. " + ("The storyboard is sample material under your title; write your own shots in brief.json. " if a.template else "")
                + "Render it with reelforge autopilot BRIEF.json in a terminal."}

    def _check_timeline_media(self, tl) -> None:
        """Verify every video/matte/audio/split_stream path referenced by a Timeline via is_media() before FFmpeg."""
        paths = [
            *(c.source for c in tl.cuts),
            *(c.matte for c in tl.cuts if c.matte),
            *((tl.audio,) if tl.audio else ()),
            *((tl.split_stream.source,) if getattr(tl, "split_stream", None) else ()),
        ]
        for p in dict.fromkeys(paths):
            self.media(p)

    def assemble(self, a: AssembleArgs) -> dict:
        from reelforge.media import atomic_write_json
        from reelforge.pipeline.autopilot import DEMO, Autopilot, Brief
        from reelforge.post.master_assembler import Timeline, assemble, narrated
        if a.demo:
            out = self.folder(a.out)
            r = Autopilot(Brief.model_validate_json(DEMO.read_bytes()), out, submit=False, approve_publish=False).run()
            return {"status": r["status"], "error_code": r["error_code"], "stages": [{k: s[k] for k in ("name", "status", "detail")} for s in r["stages"]],
                    "film": self.rel(out / "film_A.mp4"), "files": self.files(out)}
        tl = self.load(Timeline, a.timeline)
        self._check_timeline_media(tl)
        voice, words = a.voice and self.media(a.voice), a.words and self.file(a.words)
        out = self.folder(a.out)
        film = out / "film.mp4"
        tl, sound = narrated(tl, film, voice, words) if voice or words else (tl, {})
        r = assemble(tl, film) | sound
        atomic_write_json(out / "film.timeline.json", tl.model_dump(mode="json"))
        return {"status": "HOLD", "film": self.rel(film), "timeline": self.rel(out / "film.timeline.json"), **r, "note": "Not checked yet: call reelforge_audit_qa next."}

    def audit(self, a: AuditArgs) -> dict:
        from reelforge.media import Encoder, audio_seconds, probe
        from reelforge.post.master_assembler import Timeline
        from reelforge.qa import hook_gate, structure_gate, vqa_gate
        film, tl = self.media(a.video), self.load(Timeline, a.timeline) if a.timeline else None
        if tl is not None:
            self._check_timeline_media(tl)
        info = probe(film)
        num, den = map(int, info["fps"].split("/"))
        want = {"width": tl.width, "height": tl.height, "fps": tl.fps, "total_frames": tl.total_frames} if tl else \
            {"width": info["width"], "height": info["height"], "fps": max(1, round(num / den))}
        tech = vqa_gate.run_gate(film, vqa_gate.Thresholds(**want), None, tl)
        kept = structure_gate.run_gate(film, structure_gate.StructurePolicy(min_shots=a.min_shots), tl)
        opening = hook_gate.run_gate(film, tl)
        fails, length = [*tech["fails"], *kept["fails"], *opening["fails"]], {"picture_s": round(info["frames"] * den / num, 3)}
        if info["channels"]:
            length["sound_s"] = round(audio_seconds(film), 3)
            if abs(length["sound_s"] - length["picture_s"]) > Encoder.AUDIO_TOLERANCE_S:
                fails.append(f"the sound lasts {length['sound_s']} s, the picture {length['picture_s']} s")
        return {"verdict": "FAIL" if fails else kept["verdict"], "fails": fails, "warnings": [*tech["warnings"], *kept["warnings"], *opening["warnings"]],
                "unmeasured": [*kept["unmeasured"], *opening["unmeasured"]],
                "length": length, "technical": tech, "structure": kept, "opening": opening, "note": "A PASS covers measurable defects only. A person still has to watch the film."}

    def subtitles(self, a: SubtitleArgs) -> dict:
        from reelforge.audio.words import Words
        from reelforge.post.subtitles import write
        source = self.file(a.words)
        words = Words.model_validate_json(source.read_bytes())
        out = self.folder(a.out)
        write(words, out, source.stem, a.width, a.height)
        return {"files": self.files(out), "captions": len(words.cues()), "timing_source": words.timing_source}

    def pack(self, a: PackArgs) -> dict:
        from reelforge.media import sha256_file
        from reelforge.publish import PLATFORMS, Meta, publish_all
        from reelforge.schema.provenance import Provenance

        def offline(*_, **__):
            raise RuntimeError("the MCP server never contacts a platform")

        film, meta = self.media(a.video), self.load(Meta, a.meta)
        # Platforms of plugins are left out: their publish() is somebody else's code and may not know what a dry run is.
        known = {n: functools.partial(c, http=offline) for n, c in PLATFORMS.items() if c.__module__ == "reelforge.publish.platforms"}
        names = list(known) if "all" in a.platforms else list(dict.fromkeys(a.platforms))
        if bad := set(names) - known.keys():
            raise RpcError(INVALID_PARAMS, "INVALID_ARGUMENT", f"unknown platforms {sorted(bad)}; known: {', '.join(known)}")
        record = self.file(a.provenance) if a.provenance else self.path(str(film.parent / "provenance.json"))
        p = Provenance.model_validate_json(record.read_bytes()) if record.is_file() else None
        rights: dict[str, Any] = {"verdict": "MISSING", "problems": ["no provenance.json: nothing is known about the rights in this film"]}
        if p:
            sha = sha256_file(film)
            bad = p.problems(sha)
            rights = {"verdict": "BLOCKED" if bad else "CLEARED", "intended_use": p.intended_use, "problems": bad,
                      "commercial_use_problems": p.model_copy(update={"intended_use": "commercial"}).problems(sha), "note": "As declared. ReelForge does not verify a licence."}
        out = self.folder(a.out)
        rows = publish_all(film, meta, out, names, dry_run=True, approve_publish=False, publishers=known, provenance=p)
        return {"status": "HOLD" if any(r.status == "dry_run" for r in rows) else "FAIL", "sent": False, "rights": rights, "platforms": [r.model_dump() for r in rows],
                "files": self.files(out), "note": RULE}

    def produce_bible(self, a: ProduceBibleArgs) -> dict:
        from reelforge.planner.production_bible import produce_bible as _produce_bible

        corpus = self.file(a.viral_corpus) if a.viral_corpus else None
        out = self.folder(a.out)
        res = _produce_bible(
            topic=a.topic,
            style=a.style,
            seconds=a.seconds,
            aspect=a.aspect,
            out_dir=out,
            viral_corpus=corpus,
            silent_luxury=a.silent_luxury,
        )
        return {**res, "files": self.files(out), "note": RULE}

    def anti_slop(self, a: AntiSlopArgs) -> dict:
        from reelforge.qa.anti_slop import audit_anti_slop

        film = self.media(a.video) if a.video else None
        rep = audit_anti_slop(video=film, texts=a.texts, style_id=a.style, strict=a.strict)
        return rep.to_dict() | {"note": RULE}


class Tool(NamedTuple):
    args: type[Strict]
    run: Callable[[Workspace, Any], dict]
    writes: bool
    title: str
    description: str


TOOLS = {
    "reelforge_doctor": Tool(DoctorArgs, Workspace.doctor, False, "Check the installation",
                              "Find a broken install, missing FFmpeg, fonts, optional programs and plugins. Tokens are reported as set or not set."),
    "reelforge_plan_brief": Tool(PlanArgs, Workspace.plan, True, "Plan or check a brief",
                                  "Check a brief.json offline (timing, engines, budget, cards, copy rules), or start one from the sample storyboard. Writes brief.json and "
                                  "storyboard.json. Renders nothing. The result is always HOLD or FAIL."),
    "reelforge_assemble": Tool(AssembleArgs, Workspace.assemble, True, "Assemble a film offline",
                                "Join finished clips of a timeline.json into film.mp4, with optional narration and karaoke captions, "
                                "or make the offline demo film. Can take minutes."),
    "reelforge_audit_qa": Tool(AuditArgs, Workspace.audit, False, "Audit a finished film",
                                "Measure frozen background, static, black and duplicate frames, flashes (WCAG 2.3.1), the opening, loudness, length of sound and picture, "
                                "structure, and with a timeline the WCAG contrast of top, center and bottom text on the encoded film."),
    "reelforge_export_subtitles": Tool(SubtitleArgs, Workspace.subtitles, True, "Export subtitle files", "Write .srt and .ass files from a words.json."),
    "reelforge_prepare_publish_pack": Tool(PackArgs, Workspace.pack, True, "Prepare an upload package (dry run)",
                                            "Check a film against platform limits, audit its rights in provenance.json and write an upload package. "
                                            "DRY RUN only: nothing is ever sent."),
    "reelforge_produce_bible": Tool(ProduceBibleArgs, Workspace.produce_bible, True, "Generate a 5-piece production bible",
                                     "Generate 01_SCREENPLAY.md, 02_SCRIPT.md, 03_STORYBOARD.json/.md, 04_BLENDER_STAGE.json, "
                                     "05_VIRAL_BENCHMARK_AUDIT.json (UNVERIFIED forecast) and brief.json inside a new folder. Always HOLD."),
    "reelforge_anti_slop": Tool(AntiSlopArgs, Workspace.anti_slop, False, "Run the 5-dimension anti-AI-slop gate",
                                 "Audit a film and/or copy offline on CPU for neon slop gradients, slideshow stiffness, AI cliches, and card clutter."),
}


# ---------- protocol ----------
def finite(x: Any) -> Any:
    """Silence measures as -inf LUFS, which JSON cannot hold."""
    if isinstance(x, dict):
        return {str(k): finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [finite(v) for v in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


class Server:
    def __init__(self, root: Path):
        self.work = Workspace(root)

    def handle(self, msg: Any) -> dict | list | None:
        """The answer to one message, or None when there is nothing to say."""
        if isinstance(msg, list) and msg:  # batches belong to revision 2025-03-26
            return [r for m in msg if (r := self.handle(m) if isinstance(m, dict) else self._error(None, INVALID_REQUEST, "INVALID_REQUEST", "not a request"))] or None
        if not isinstance(msg, dict):
            return self._error(None, INVALID_REQUEST, "INVALID_REQUEST", "not a request")
        if "method" not in msg and ("result" in msg or "error" in msg):
            return None  # an answer, but this server asks nothing
        rid = msg.get("id")
        good_id = isinstance(rid, (str, int)) and not isinstance(rid, bool)
        if msg.get("jsonrpc") != "2.0" or not isinstance(msg.get("method"), str) or "id" in msg and not good_id:
            return self._error(rid if good_id else None, INVALID_REQUEST, "INVALID_REQUEST", "not a JSON-RPC 2.0 request")
        if "id" not in msg:
            return None  # notifications/initialized and others
        try:
            params = msg.get("params", {})
            if not isinstance(params, dict):
                raise RpcError(INVALID_PARAMS, "INVALID_ARGUMENT", "params has to be an object")
            return {"jsonrpc": "2.0", "id": rid, "result": self._modern(msg["method"], params) if self._is_modern(params) else self._result(msg["method"], params)}
        except RpcError as e:
            return self._error(rid, e.code, e.error_code, str(e), **e.data)

    @staticmethod
    def _error(rid, code: int, error_code: str, message: str, **data) -> dict:
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": message, "data": {"error_code": error_code, **data}}}

    @staticmethod
    def _is_modern(params: dict) -> bool:
        """One of the fields is enough, so that a request that forgot the other is refused and not served by the old rules."""
        meta = params.get("_meta")
        return isinstance(meta, dict) and any(META + k in meta for k in ("protocolVersion", "clientCapabilities", "clientInfo"))

    def _modern(self, method: str, params: dict) -> dict:
        """Revision 2026-07-28. Nothing is remembered between two requests."""
        meta = params["_meta"]
        for key, kind in (("protocolVersion", str), ("clientCapabilities", dict)):
            if not isinstance(meta.get(META + key), kind):
                raise RpcError(INVALID_PARAMS, "INVALID_ARGUMENT", f"_meta needs {META}{key}")
        if (asked := meta[META + "protocolVersion"]) not in MODERN:
            raise RpcError(BAD_VERSION, "UNSUPPORTED_PROTOCOL_VERSION", "Unsupported protocol version", supported=list(MODERN), requested=asked)
        if method == "server/discover":
            r = {"supportedVersions": list(MODERN), "capabilities": {"tools": {}}, "instructions": RULE, **CACHE}
        elif method == "tools/list":
            r = self._result(method, params) | CACHE
        elif method == "tools/call":
            try:
                r = self._result(method, params)
            except RpcError as e:
                if e.error_code == "UNKNOWN_TOOL":
                    raise
                r = self._answer({"error_code": e.error_code, "message": str(e)}, True)  # this revision hands bad arguments to the model, to try again
        else:
            raise RpcError(NO_METHOD, "METHOD_NOT_FOUND", f"unknown method {method}")
        return {"resultType": "complete", **r, "_meta": {META + "serverInfo": ME}}

    def _result(self, method: str, params: dict) -> dict:
        if method == "initialize":
            if not isinstance(asked := params.get("protocolVersion"), str):
                raise RpcError(INVALID_PARAMS, "INVALID_ARGUMENT", "protocolVersion is missing")
            return {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0], "capabilities": {"tools": {}},
                    "serverInfo": ME, "instructions": RULE}
        if method == "ping":
            return {}
        if method == "tools/list":
            return {"tools": [{"name": n, "title": t.title, "description": t.description, "inputSchema": t.args.model_json_schema(),
                               "annotations": {"readOnlyHint": not t.writes, "destructiveHint": False, "openWorldHint": False}} for n, t in TOOLS.items()]}
        if method == "tools/call":
            return self._call(params.get("name"), params.get("arguments") or {})
        raise RpcError(NO_METHOD, "METHOD_NOT_FOUND", f"unknown method {method}")

    def _call(self, name: Any, arguments: Any) -> dict:
        tool = TOOLS.get(name) if isinstance(name, str) else None
        if not tool:
            raise RpcError(INVALID_PARAMS, "UNKNOWN_TOOL", f"unknown tool {name!r}")
        try:
            args = tool.args.model_validate(arguments)
        except ValidationError as e:
            raise RpcError(INVALID_PARAMS, "INVALID_ARGUMENT", explain(e)) from None
        failed = False
        try:
            with contextlib.chdir(self.work.root):  # relative names inside a brief
                data = finite(tool.run(self.work, args))
        except RpcError:
            raise
        except Exception as e:  # one bad file must not end the server
            text = explain(e) if isinstance(e, ValidationError) else f"{e}" or type(e).__name__
            data, failed = {"error_code": "TOOL_FAILED", "message": text.replace(str(self.work.root), ".")}, True
        return self._answer(data, failed)

    @staticmethod
    def _answer(data: dict, failed: bool) -> dict:
        return {"content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False, default=str)}], "structuredContent": data, "isError": failed}

    # shortcut: one message at a time, so a ping waits until a long assembly is done; use a worker thread if clients give up on that
    def serve(self, source, sink) -> None:
        for line in source:
            if not line.strip():
                continue
            try:
                answer = self.handle(json.loads(line))
            except (ValueError, RecursionError):
                answer = self._error(None, PARSE, "PARSE_ERROR", "not valid JSON")
            if answer is not None:
                sink.write(json.dumps(answer, ensure_ascii=False, default=str).encode("utf-8", "replace") + b"\n")
                sink.flush()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge mcp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="the only folder the tools can read and write")
    a = ap.parse_args(argv)
    try:
        server = Server(a.root)
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    # stdout belongs to the protocol: whatever a library or a child process prints goes to stderr
    sink = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    with contextlib.suppress(KeyboardInterrupt, BrokenPipeError):
        server.serve(sys.stdin.buffer, sink)
    return 0


if __name__ == "__main__":
    sys.exit(main())
