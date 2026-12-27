"""Native Blender-in-the-Loop + Blender MCP 4-mode stage bridge (100% Clean-Room).

  reelforge blender-stage SPEC.json --out DIR [--mode dry_run_bundle|colab_gpu|local_cpu|blender_mcp] [--json]

Four execution modes:
  1. `dry_run_bundle` (default, 0 compute): AST-verified `scene.py` + `job.json` + `stage_manifest.json` (HOLD).
  2. `colab_gpu`: Colab GPU Cycles notebook + AST-verified script (`BLACKMAN_HARRIS filter_width=1.0`, `Khronos PBR Neutral`, `approve_spend=False`).
  3. `local_cpu`: Headless `blender -b --factory-startup` strictly locked to `CYCLES CPU` (honors `REELFORGE_DISABLE_LOCAL_GPU=1`).
  4. `blender_mcp`: Clean-Room JSON-RPC over loopback TCP (`127.0.0.1`/`localhost` ONLY) with AST safety whitelist.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from reelforge.backends.base import SAFE_ID, Strict
from reelforge.backends.registry import local_gpu_disabled

BlenderMode = Literal["dry_run_bundle", "colab_gpu", "local_cpu", "blender_mcp"]
BlenderStagePipeline = Literal["product_cinema", "cinematic_city", "spatial_room", "character_turnaround", "custom_glb"]

_ALLOWED_IMPORTS = frozenset({
    "__future__",
    "argparse",
    "bmesh",
    "bpy",
    "colorsys",
    "itertools",
    "json",
    "math",
    "mathutils",
    "pathlib",
    "random",
    "sys",
})
_BANNED_CALLS = frozenset({
    "eval",
    "exec",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "open",
    "system",
    "popen",
    "Popen",
    "check_output",
    "check_call",
    "remove",
    "unlink",
    "rmdir",
    "rmtree",
    "read_text",
    "read_bytes",
    "write_text",
    "write_bytes",
})
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class BlenderRenderPolicy(Strict):
    """Anti-blur and color-accurate Cycles rendering defaults."""

    engine: Literal["CYCLES", "BLENDER_EEVEE_NEXT"] = "CYCLES"
    samples: int = Field(default=128, ge=8, le=512)
    use_denoising: bool = True
    pixel_filter_type: Literal["BLACKMAN_HARRIS", "GAUSSIAN", "BOX"] = "BLACKMAN_HARRIS"
    filter_width: float = Field(default=1.0, ge=0.5, le=2.5)
    view_transform: Literal["Khronos PBR Neutral", "AgX", "Filmic"] = "Khronos PBR Neutral"
    exposure: float = Field(default=0.0, ge=-4.0, le=4.0)
    allow_light_pack_anti_clip: bool = True


class BlenderStageSpec(Strict):
    """Declarative specification for one Blender-in-the-Loop stage."""

    stage_id: str = Field(pattern=SAFE_ID)
    pipeline: BlenderStagePipeline = "product_cinema"
    mode: BlenderMode = "dry_run_bundle"
    width: int = Field(default=1080, ge=64, le=4096)
    height: int = Field(default=1920, ge=64, le=4096)
    fps: int = Field(default=24, ge=1, le=120)
    frames: int = Field(default=76, ge=1, le=2400)
    render_policy: BlenderRenderPolicy = Field(default_factory=BlenderRenderPolicy)
    model_glb: Path | None = None
    mcp_host: str = "127.0.0.1"
    mcp_port: int = Field(default=9876, ge=1024, le=65535)


def validate_blender_script_ast(source: str) -> list[str]:
    """AST-scan a generated or submitted Blender script; return violation list (empty means safe)."""
    violations: list[str] = []
    try:
        tree = ast.parse(source)
    except SyntaxError as e:
        return [f"SYNTAX_ERROR: {e}"]

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root_mod = alias.name.split(".", 1)[0]
                if root_mod not in _ALLOWED_IMPORTS:
                    violations.append(f"DISALLOWED_IMPORT: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".", 1)[0]
            if root_mod not in _ALLOWED_IMPORTS:
                violations.append(f"DISALLOWED_IMPORT_FROM: {node.module}")
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in _BANNED_CALLS:
                violations.append(f"BANNED_CALL: {fn.id}()")
            elif isinstance(fn, ast.Attribute) and fn.attr in _BANNED_CALLS:
                violations.append(f"BANNED_ATTR_CALL: .{fn.attr}()")
    return violations


def _build_stage_script(spec: BlenderStageSpec, *, force_cpu: bool = False) -> str:
    pol = spec.render_policy
    cfg = {
        "stage_id": spec.stage_id,
        "pipeline": spec.pipeline,
        "width": spec.width,
        "height": spec.height,
        "fps": spec.fps,
        "frames": spec.frames,
        "engine": pol.engine,
        "samples": pol.samples,
        "use_denoising": pol.use_denoising,
        "pixel_filter_type": pol.pixel_filter_type,
        "filter_width": pol.filter_width,
        "view_transform": pol.view_transform,
        "exposure": pol.exposure,
        "allow_light_pack_anti_clip": pol.allow_light_pack_anti_clip,
        "force_cpu": bool(force_cpu),
        "model_glb": str(spec.model_glb) if spec.model_glb else "",
    }
    cfg_json = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    src = f'''"""Auto-generated ReelForge Blender Stage script ({spec.stage_id} / {spec.pipeline}).

Run headless:
    blender -b --factory-startup --python-exit-code 1 -P scene.py -- --out render.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy

CONFIG = {cfg_json}


def _apply_view_transform(sc: bpy.types.Scene, preferred: str) -> str:
    for cand in (preferred, "Khronos PBR Neutral", "AgX", "Filmic", "Standard"):
        try:
            sc.view_settings.view_transform = cand
            return cand
        except Exception:
            continue
    return "Standard"


def _configure_render(sc: bpy.types.Scene, out_path: str) -> None:
    sc.render.engine = str(CONFIG["engine"])
    sc.render.resolution_x = int(CONFIG["width"])
    sc.render.resolution_y = int(CONFIG["height"])
    sc.render.resolution_percentage = 100
    sc.render.fps = int(CONFIG["fps"])
    sc.frame_start = 1
    sc.frame_end = int(CONFIG["frames"])
    sc.render.filepath = out_path
    sc.render.image_settings.file_format = "FFMPEG"
    sc.render.ffmpeg.format = "MPEG4"
    sc.render.ffmpeg.codec = "H264"
    sc.render.ffmpeg.constant_rate_factor = "HIGH"
    _apply_view_transform(sc, str(CONFIG["view_transform"]))
    sc.view_settings.exposure = float(CONFIG["exposure"])
    if sc.render.engine == "CYCLES":
        sc.cycles.samples = int(CONFIG["samples"])
        sc.cycles.use_denoising = bool(CONFIG["use_denoising"])
        sc.cycles.use_adaptive_sampling = True
        sc.cycles.adaptive_threshold = 0.010
        sc.cycles.pixel_filter_type = str(CONFIG["pixel_filter_type"])
        sc.cycles.filter_width = float(CONFIG["filter_width"])
        if CONFIG.get("force_cpu", False):
            sc.cycles.device = "CPU"
        else:
            enabled_gpu = False
            try:
                prefs = bpy.context.preferences.addons["cycles"].preferences
                for backend in ("OPTIX", "CUDA"):
                    try:
                        prefs.compute_device_type = backend
                        prefs.get_devices()
                        if any(d.type != "CPU" for d in prefs.devices):
                            for d in prefs.devices:
                                d.use = (d.type != "CPU")
                            sc.cycles.device = "GPU"
                            enabled_gpu = True
                            break
                    except Exception:
                        continue
            except Exception:
                pass
            if not enabled_gpu:
                sc.cycles.device = "CPU"


def _add_area_light(name: str, loc: tuple[float, float, float], energy: float, size: float, color: tuple[float, float, float]):
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.size = size
    ld.color = color
    obj = bpy.data.objects.new(name=name, object_data=ld)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = loc
    return obj


def build(out_path: str, render: bool = False) -> dict:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    _configure_render(sc, out_path)

    # Dark studio obsidian floor + sculpted hero mesh (or custom GLB)
    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "StudioFloor"

    if CONFIG.get("model_glb") and Path(str(CONFIG["model_glb"])).is_file():
        bpy.ops.import_scene.gltf(filepath=str(CONFIG["model_glb"]))
        hero = bpy.context.selected_objects[0] if bpy.context.selected_objects else floor
    else:
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.065))
        hero = bpy.context.active_object
        hero.name = "HeroProduct"
        hero.scale = (0.045, 0.022, 0.065)

    key_energy = 38.0 if CONFIG.get("allow_light_pack_anti_clip", True) else 52.0
    _add_area_light("KeySoftbox", (0.55, -0.60, 0.45), key_energy, 0.42, (1.0, 0.94, 0.86))
    _add_area_light("FillSoftbox", (-0.65, -0.40, 0.36), 10.0, 0.65, (0.82, 0.90, 1.0))
    _add_area_light("RimWarm", (-0.10, 0.68, 0.44), 28.0, 0.28, (1.0, 0.84, 0.58))

    cam_data = bpy.data.cameras.new("StageCam")
    cam_data.lens = 72.0
    cam_obj = bpy.data.objects.new("StageCam", cam_data)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj
    con = cam_obj.constraints.new(type="TRACK_TO")
    con.target = hero
    con.track_axis = "TRACK_NEGATIVE_Z"
    con.up_axis = "UP_Y"

    frames = int(CONFIG["frames"])
    for f in (1, frames // 2, frames):
        u = (f - 1) / float(max(1, frames - 1))
        ang = -0.35 + 0.70 * u
        rad = 0.46 - 0.08 * u
        cam_obj.location = (rad * math.sin(ang), -rad * math.cos(ang), 0.13 + 0.03 * u)
        cam_obj.keyframe_insert(data_path="location", frame=f)

    if render:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.render.render(animation=True)
    return {{"stage_id": CONFIG["stage_id"], "frames": frames, "device": sc.cycles.device if sc.render.engine == "CYCLES" else "EEVEE"}}


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{{CONFIG['stage_id']}}.mp4")
    ap.add_argument("--render", action="store_true")
    a = ap.parse_args(argv)
    print(json.dumps(build(a.out, render=a.render)))
'''
    errs = validate_blender_script_ast(src)
    if errs:
        raise RuntimeError(f"generated Blender stage script failed AST check: {errs}")
    return src


def _mcp_call(host: str, port: int, method: str, params: dict[str, Any] | None = None, timeout_s: float = 5.0) -> dict[str, Any]:
    """Send one JSON-RPC request to a local loopback Blender MCP socket."""
    if host.strip().lower() not in _LOOPBACK_HOSTS:
        raise ValueError(f"blender_mcp refuses non-loopback host {host!r}; only 127.0.0.1 / localhost is permitted")
    payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}).encode("utf-8") + b"\n"
    with socket.create_connection((host, int(port)), timeout=timeout_s) as sock:
        sock.settimeout(timeout_s)
        sock.sendall(payload)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
            if b"\n" in data:
                break
    raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
    if not raw:
        raise RuntimeError("blender_mcp server returned empty response")
    return json.loads(raw.splitlines()[0])


def compile_blender_stage(spec: BlenderStageSpec, out_dir: Path) -> dict[str, Any]:
    """Compile AST-verified scene.py, job.json, and stage_manifest.json (strictly HOLD)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Remote colab_gpu always targets remote Cycles GPU (OPTIX/CUDA); local modes honor local GPU isolation lock
    force_cpu = (spec.mode == "local_cpu") or (spec.mode != "colab_gpu" and local_gpu_disabled())
    scene_src = _build_stage_script(spec, force_cpu=force_cpu)
    scene_bytes = scene_src.encode("utf-8")
    scene_path = out / "scene.py"
    scene_path.write_bytes(scene_bytes)

    job_obj = {
        "schema": "reelforge.blender_stage.job.v1",
        "status": "HOLD",
        "approve_spend": False,
        "spec": spec.model_dump(mode="json"),
        "force_cpu": force_cpu,
        "scene_py": str(scene_path),
        "scene_sha256": hashlib.sha256(scene_bytes).hexdigest(),
    }
    job_path = out / "job.json"
    job_path.write_text(json.dumps(job_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    files = [{"file": "scene.py", "sha256": job_obj["scene_sha256"]}, {"file": "job.json", "sha256": hashlib.sha256(job_path.read_bytes()).hexdigest()}]

    if spec.mode == "colab_gpu":
        nb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "accelerator": "GPU"},
            "cells": [
                {
                    "cell_type": "markdown",
                    "metadata": {},
                    "source": [f"# ReelForge Blender Stage `{spec.stage_id}` (Colab GPU, HOLD)\n\n"
                               f"- Filter: `{spec.render_policy.pixel_filter_type}` width `{spec.render_policy.filter_width}`\n"
                               f"- View Transform: `{spec.render_policy.view_transform}`\n"],
                },
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": [
                        "!nvidia-smi\n",
                        f"!blender -b --factory-startup --python-exit-code 1 -P scene.py -- --out /content/{spec.stage_id}.mp4 --render\n",
                        "# Always stop Colab GPU runtime immediately after download:\n",
                        "# from google.colab import runtime; runtime.unassign()\n",
                    ],
                },
            ],
        }
        nb_path = out / f"{spec.stage_id}_colab.ipynb"
        nb_bytes = (json.dumps(nb, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        nb_path.write_bytes(nb_bytes)
        files.append({"file": nb_path.name, "sha256": hashlib.sha256(nb_bytes).hexdigest()})

    manifest = {
        "schema": "reelforge.blender_stage.manifest.v1",
        "status": "HOLD",
        "approve_spend": False,
        "stage_id": spec.stage_id,
        "mode": spec.mode,
        "force_cpu": force_cpu,
        "ast_valid": True,
        "render_policy": spec.render_policy.model_dump(mode="json"),
        "files": files,
    }
    (out / "stage_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_blender_stage(spec: BlenderStageSpec, out_dir: Path, *, approve_spend: bool = False) -> dict[str, Any]:
    """Execute or package a BlenderStageSpec according to its configured mode."""
    manifest = compile_blender_stage(spec, out_dir)
    if spec.mode == "dry_run_bundle":
        return manifest
    if spec.mode == "colab_gpu":
        return {**manifest, "execution": "PACKAGED_FOR_COLAB_HOLD", "approve_spend": bool(approve_spend)}
    if spec.mode == "blender_mcp":
        scene_src = (Path(out_dir) / "scene.py").read_text(encoding="utf-8")
        if errs := validate_blender_script_ast(scene_src):
            raise ValueError(f"blender_mcp refused unsafe script: {errs}")
        info = _mcp_call(spec.mcp_host, spec.mcp_port, "get_scene_info", {})
        return {**manifest, "execution": "BLENDER_MCP_CONNECTED", "mcp_response": info}
    if spec.mode == "local_cpu":
        blender_bin = shutil.which("blender")
        if not blender_bin:
            return {**manifest, "execution": "BLENDER_NOT_INSTALLED", "note": "Install headless Blender or use mode='colab_gpu'"}
        out_mp4 = Path(out_dir) / f"{spec.stage_id}.mp4"
        cmd = [blender_bin, "-b", "--factory-startup", "--python-exit-code", "1", "-P", str(Path(out_dir) / "scene.py"), "--", "--out", str(out_mp4), "--render"]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600)
        return {**manifest, "execution": "LOCAL_CPU_DONE" if proc.returncode == 0 else "LOCAL_CPU_FAILED", "returncode": proc.returncode, "output": str(out_mp4)}
    raise ValueError(f"unknown mode: {spec.mode!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge blender-stage", description="Native Blender-in-the-Loop + Blender MCP 4-mode bridge.")
    ap.add_argument("spec", type=Path, help="path to BlenderStageSpec JSON")
    ap.add_argument("--out", type=Path, required=True, help="output directory for stage bundle")
    ap.add_argument("--mode", choices=("dry_run_bundle", "colab_gpu", "local_cpu", "blender_mcp"), default=None)
    ap.add_argument("--json", action="store_true", dest="as_json", help="emit JSON output")
    args = ap.parse_args(argv)
    try:
        raw = json.loads(args.spec.read_text(encoding="utf-8"))
        if args.mode:
            raw["mode"] = args.mode
        spec = BlenderStageSpec.model_validate(raw)
        res = run_blender_stage(spec, args.out)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, json.JSONDecodeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
