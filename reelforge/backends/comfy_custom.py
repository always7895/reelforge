"""Any ComfyUI workflow of yours as an engine: name it in params, say which inputs ReelForge fills in, done.

  "engine": "custom", "kind": "video", "start": "first.png",
  "params": {"workflow": "my_api.json",
             "bind": {"prompt": "6.inputs.text", "seed": ["3.inputs.seed"], "frames": "55.inputs.length", "image": "52.inputs.image"},
             "frame_step": 4, "rights": {"model": "Wan 2.2", "license_id": "Apache-2.0", "nc_restricted": false}}

workflow is the file from "Export (API)" in ComfyUI, not the normal save file. A target in bind is "<node id>.inputs.<field>", or a list of them.
What is not bound keeps the value of the file. Before anything is sent, the server is asked with /object_info whether it knows every node.
Goes to REELFORGE_COMFY_URL when it is set, else to the ComfyUI on this machine. Examples: examples/comfy_workflows.
"""
from __future__ import annotations

import json
import os
import re
from collections.abc import Collection
from pathlib import Path
from typing import Any

from pydantic import Field

from reelforge import vram
from reelforge.media import Encoder, conform, probe, read_image, sha256_file, write_image

from .base import BackendError, JobSpec, RenderResult, SourceRef, Strict
from .comfy_local import DEFAULT_URL
from .comfy_remote import ComfyRemoteBackend, input_name, is_local

CACHE_VERSION = 1  # raise it when the same workflow and bind give another result
TEXT = ("prompt", "negative_prompt", "image", "end_image", "ref_image", "style_image")
NUMBER = ("seed", "width", "height", "frames", "fps")
TARGET = re.compile(r"(.+?)\.inputs\.(.+)")
MOVIES = (".mp4", ".webm", ".mov", ".mkv", ".gif")


class WorkflowRights(Strict):
    """What you know about the licence of the models in the workflow. Changing it does not render the shot again."""
    model: str = ""
    license_id: str = ""
    license_url: str = ""
    nc_restricted: bool | None = None  # true: non-commercial licence, never in a commercial film. false: commercial use is allowed. null: unknown
    framework_model: str = ""   # e.g. "vace" or "framepack" (combined with base_weight_model via strictness lattice)
    base_weight_model: str = "" # e.g. "wan_2_2" or "flux_dev" (L3 base weights cannot be masked by L1 framework)
    consent_recorded: bool = False  # mandatory for biometric face/voice driving workflows (wan_animate, wan_s2v)


class CustomParams(Strict):
    workflow: Path
    bind: dict[str, str | list[str]] = {}
    output: str = ""  # node id of the result; needed only when several nodes save something
    frame_step: int = Field(default=1, ge=1)  # the model renders frame_step * n + 1 frames: 4 for Wan and Hunyuan, 8 for LTX
    rights: WorkflowRights = WorkflowRights()


def load_workflow(path: Path) -> dict[str, dict]:
    try:
        graph = json.loads(path.read_text(encoding="utf-8"))
    except OSError:
        raise ValueError(f"cannot read the workflow {path.name}") from None
    except ValueError:
        raise ValueError(f"the workflow {path.name} is not JSON") from None
    if isinstance(graph, dict) and isinstance(graph.get("nodes"), list):
        raise ValueError(f'{path.name} is a save file of the editor; use "Export (API)" in ComfyUI')
    if not isinstance(graph, dict) or not graph:
        raise ValueError(f"{path.name} holds no nodes")
    if bad := [k for k, v in graph.items() if not isinstance(v, dict) or not isinstance(v.get("class_type"), str) or not isinstance(v.get("inputs"), dict)]:
        raise ValueError(f"{path.name}: nodes without class_type or inputs: {', '.join(bad[:10])}")
    return graph


def _ref_input_name(ref: SourceRef) -> str:
    """Content-addressed upload name for a reference image: no local path leaks out."""
    sha = ref.sha256 or (sha256_file(ref.path) if ref.path.is_file() else "")
    return f"reelforge_ref_{sha[:16]}{ref.path.suffix.lower()}"


def values(job: JobSpec) -> dict[str, Any]:
    """What can be bound. None: this job has nothing to say, so the workflow keeps its own value."""
    f = job.frames
    ref0 = job.refs[0] if job.refs else None
    ref1 = job.refs[1] if len(job.refs) > 1 else ref0
    return {
        "prompt": job.prompt,
        "negative_prompt": job.negative_prompt or None,
        "seed": job.seed,
        "width": job.width,
        "height": job.height,
        "frames": job.num_frames,
        "fps": job.fps,
        "image": input_name(job, "start") if f else None,
        "end_image": input_name(job, "end") if f and f.end else None,
        "ref_image": _ref_input_name(ref0) if ref0 else None,
        "style_image": _ref_input_name(ref1) if ref1 else None,
    }


def build(job: JobSpec, p: CustomParams) -> tuple[dict[str, dict], list[str]]:
    """(the graph to send, all problems)"""
    try:
        graph = load_workflow(p.workflow)
    except ValueError as e:
        return {}, [str(e)]
    out, have, used = [], values(job), {}
    if p.output and p.output not in graph:
        out.append(f"output: the workflow has no node {p.output}")
    for key, targets in p.bind.items():
        if key not in have:
            out.append(f"bind: unknown value {key}; choose {', '.join(have)}")
            continue
        for target in [targets] if isinstance(targets, str) else targets:
            m = TARGET.fullmatch(target)
            if not m:
                out.append(f'bind {key}: "{target}" is not "<node id>.inputs.<field>"')
                continue
            node, field = m.groups()
            if node not in graph:
                out.append(f"bind {key}: the workflow has no node {node}")
                continue
            if field not in graph[node]["inputs"]:
                out.append(f"bind {key}: node {node} ({graph[node]['class_type']}) has no input {field}; it has {', '.join(graph[node]['inputs']) or 'none'}")
                continue
            if target in used:
                out.append(f"bind {key}: {target} is already bound to {used[target]}")
                continue
            used[target], old = key, graph[node]["inputs"][field]
            if isinstance(old, list):
                out.append(f"bind {key}: {target} is connected to node {old[0] if old else '?'}; bind the input of that node")
            elif not (isinstance(old, str) if key in TEXT else isinstance(old, (int, float)) and not isinstance(old, bool)):
                out.append(f"bind {key}: {target} holds {type(old).__name__}, expected {'text' if key in TEXT else 'a number'}")
            elif have[key] is not None:
                graph[node]["inputs"][field] = have[key]
    if "prompt" in p.bind and not job.prompt.strip():
        out.append("prompt is empty")
    for key, slot in (("image", "start"), ("end_image", "end")):
        given = have[key] is not None
        if given != (key in p.bind):
            out.append(f"the job has a {slot} frame, but bind has no {key}" if given else f"bind has {key}, but the job has no {slot} frame")
    for key in ("ref_image", "style_image"):
        if key in p.bind and have[key] is None:
            out.append(f"bind has {key}, but the job has no reference image")
    if job.kind == "video" and p.frame_step > 1 and job.num_frames % p.frame_step != 1:
        out.append(f"num_frames {job.num_frames} must be {p.frame_step}n+1")
    if _uses_biometric_workflow(p.rights, graph) and not p.rights.consent_recorded:
        out.append("biometric face/voice workflow (wan_animate / wan_s2v) requires explicit rights.consent_recorded=True")
    return graph, out


_BIOMETRIC_MODELS = frozenset({"wan_animate", "wan_s2v"})
_BIOMETRIC_COMPACT = frozenset(m.replace("_", "") for m in _BIOMETRIC_MODELS)


def _norm_model_key(name: str) -> str:
    from .registry import normalize_model_key

    return normalize_model_key(name)


def _uses_biometric_workflow(r: WorkflowRights, graph: dict[str, dict] | None = None) -> bool:
    for m in (r.framework_model, r.base_weight_model, r.model):
        mk = _norm_model_key(m)
        if mk in _BIOMETRIC_MODELS or mk.replace("_", "") in _BIOMETRIC_COMPACT:
            return True
    if graph:
        for node in graph.values():
            ct_norm = _norm_model_key(str(node.get("class_type", "")))
            ct_compact = ct_norm.replace("_", "")
            if any(b in ct_compact for b in _BIOMETRIC_COMPACT) or "wananimates2v" in ct_compact:
                return True
    return False


class ComfyCustomBackend(ComfyRemoteBackend):
    name = "custom"

    def __init__(self, out_dir: Path, url: str | None = None, token: str | None = None, *, max_pending: int = 0, timeout_s: float = 7200, poll_s: float = 2,
                 force_resend: Collection[str] = ()):
        """max_pending: how many jobs of other programs may already be queued on this machine."""
        url = url or os.environ.get("REELFORGE_COMFY_URL") or os.environ.get("REELFORGE_COMFY_LOCAL_URL") or DEFAULT_URL
        super().__init__(out_dir, url, token, allow_loopback=True, timeout_s=timeout_s, poll_s=poll_s, force_resend=force_resend)
        self.local, self.max_pending = is_local(url), max_pending
        if self.local:
            self._token = None  # the remote token is never sent to a local server

    def validate(self, job: JobSpec) -> list[str]:
        out = super(ComfyRemoteBackend, self).validate(job)  # not the rules of the built-in workflows
        try:
            p = CustomParams(**job.params)
        except (ValueError, TypeError) as e:
            return [*out, str(e)]
        return out + build(job, p)[1]

    def workflow(self, job: JobSpec) -> dict:
        p = CustomParams(**job.params)
        return {"cache_version": CACHE_VERSION, "workflow_sha256": sha256_file(p.workflow), "bind": p.bind}

    def rights(self, job: JobSpec) -> dict[str, str]:
        from .registry import model_license

        p = CustomParams(**job.params)
        r = p.rights
        declared = {None: "unknown", True: "forbidden", False: "allowed"}[r.nc_restricted]
        rank = {"allowed": 0, "unknown": 1, "forbidden": 2}
        uses = [declared]
        lic_ids = [r.license_id] if r.license_id else []
        for mk in (r.framework_model, r.base_weight_model):
            if mk.strip():
                ml = model_license(mk)
                uses.append(ml.commercial_use)
                if ml.license_id and ml.license_id not in lic_ids:
                    lic_ids.append(ml.license_id)
        graph = load_workflow(p.workflow) if p.workflow.is_file() else None
        if _uses_biometric_workflow(r, graph) and not r.consent_recorded:
            raise BackendError("biometric face/voice workflow (wan_animate / wan_s2v) requires explicit rights.consent_recorded=True")
        eff_use = max(uses, key=lambda u: rank[u])
        return {
            "model": r.model or "+".join(x for x in (r.framework_model, r.base_weight_model) if x),
            "license_id": " + ".join(lic_ids),
            "license_url": r.license_url,
            "commercial_use": eff_use,
        }

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        p = CustomParams(**job.params)
        return RenderResult(job_id=job.id, backend=self.name, status="planned",
                            metadata={**self.workflow(job), "workflow": build(job, p)[0], "not_bound": [k for k, v in values(job).items() if v is not None and k not in p.bind]})

    def preflight(self, graph: dict[str, dict]) -> None:
        """Refuse before anything is uploaded or queued when the server lacks a node."""
        if not (known := self._json("/object_info")):
            raise BackendError("ComfyUI /object_info gave no node list, so the workflow was not sent")
        missing: dict[str, list[str]] = {}
        for k, node in graph.items():
            if node["class_type"] not in known:
                missing.setdefault(node["class_type"], []).append(k)
        if missing:
            raise BackendError(f"this ComfyUI lacks {len(missing)} node types: " + "; ".join(f"{c} (node {', '.join(ids)})" for c, ids in sorted(missing.items())) +
                               ". Install the custom nodes there and restart it. Nothing was sent")

    def _result(self, outputs: dict, p: CustomParams) -> list[dict]:
        """The files of the one node that saved the result."""
        files = {k: [f for key in ("images", "gifs", "videos") for f in v.get(key) or [] if isinstance(f, dict) and f.get("filename")] for k, v in outputs.items()}
        files = {k: v for k, v in files.items() if v and (not p.output or k == p.output)}
        saved = {k: v for k, v in files.items() if any(f.get("type") == "output" for f in v)} or files  # previews only count when there is nothing else
        if len(saved) != 1:
            raise BackendError(f"nodes {', '.join(saved)} all saved something; name one in params.output" if saved else
                               "the workflow finished without a picture or video" + (f" from node {p.output}" if p.output else ""))
        return next(iter(saved.values()))

    def free_vram(self, *, force: bool = False) -> bool:
        """Unload local ComfyUI models and release VRAM when the queue is idle."""
        return vram.free_comfy_vram(self.url, force=force) if self.local else False

    def _send(self, job: JobSpec, graph: dict, slots: list[str]) -> RenderResult:
        """Upload keyframes and bound reference/style images, then send the graph via ComfyRemoteBackend."""
        uploaded: set[str] = set()
        for slot in slots:
            if slot in ("start", "end"):
                path, name = getattr(job.frames, slot), input_name(job, slot)
            elif slot == "ref_image":
                ref = job.refs[0]
                path, name = ref.path, _ref_input_name(ref)
            elif slot == "style_image":
                ref = job.refs[1] if len(job.refs) > 1 else job.refs[0]
                path, name = ref.path, _ref_input_name(ref)
            else:
                raise BackendError(f"unknown upload slot {slot!r}")
            if name not in uploaded:
                self._upload(path, name)
                uploaded.add(name)
        return super()._send(job, graph, [])

    def submit(self, job: JobSpec) -> RenderResult:
        from .registry import local_gpu_disabled

        if self.local and local_gpu_disabled():
            raise BackendError("local ComfyUI blocked because local GPU is disabled")
        self.check(job)
        if done := self.resume(job):  # before the questions about the queue and the nodes, which are for new runs
            return done
        p = CustomParams(**job.params)
        graph = build(job, p)[0]
        if self.local:
            self.refuse_busy(self.max_pending)
        self.preflight(graph)
        slots = [slot for key, slot in (("image", "start"), ("end_image", "end"), ("ref_image", "ref_image"), ("style_image", "style_image")) if key in p.bind]
        return self._send(job, graph, slots)

    def _graph(self, job: JobSpec) -> dict[str, dict]:
        return build(job, CustomParams(**job.params))[0]

    def _output(self, job: JobSpec) -> str:
        return CustomParams(**job.params).output

    def _outputs(self, job: JobSpec) -> int:
        known = self._json("/object_info")
        return sum(bool((known.get(node["class_type"]) or {}).get("output_node", True)) for node in self._graph(job).values())  # one we know nothing about counts

    def _collect(self, job: JobSpec, prompt_id: str, outputs: dict) -> RenderResult:
        """The clip has the size the workflow gave it, and the frame rate and number of frames of the job. Autopilot fits the size."""
        files = self._result(outputs, CustomParams(**job.params))
        folder = self.out_dir / job.id
        folder.mkdir(parents=True, exist_ok=True)
        out, assumed = self.out_dir / f"{job.id}.mp4", {}
        movie = next((f for f in files if Path(f["filename"]).suffix.lower() in MOVIES), None)
        if job.kind == "image":
            out = folder / "00000.png"  # our own names; the server's are never used as a path
            self._picture(files[0], out)
        elif movie:
            raw = folder / f"result{Path(movie['filename']).suffix.lower()}"
            raw.write_bytes(self._view(movie))
            info = probe(raw)
            assumed = conform(raw, out, info["width"] // 2 * 2, info["height"] // 2 * 2, job.fps, job.num_frames)
        else:
            if len(files) < job.num_frames:
                raise BackendError(f"got {len(files)} frames, expected {job.num_frames}; set frame_step, or job.num_frames to what the model can render")
            frames = [folder / f"{i:05d}.png" for i in range(job.num_frames)]
            for file, f in zip(files, frames):
                self._picture(file, f)
            height, width = read_image(frames[0]).shape[:2]
            with Encoder(out, width, height, job.fps) as enc:
                for f in frames:
                    im = read_image(f)
                    if im.shape[:2] != (height, width):
                        raise BackendError(f"frame {f.name} is {im.shape[1]}x{im.shape[0]}, the first one {width}x{height}")
                    enc.write(im.tobytes())
            if (got := probe(out)["frames"]) != job.num_frames:
                raise BackendError(f"encoded {got} frames, expected {job.num_frames}")
        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out,),
                            metadata={"prompt_id": prompt_id, **self.workflow(job), **({"assumed_color": assumed} if assumed else {})})

    def _picture(self, file: dict, out: Path) -> None:
        """Save as PNG whatever format the server used."""
        out.write_bytes(self._view(file))
        write_image(out, read_image(out))
