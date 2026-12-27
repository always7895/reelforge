"""Cloud high-craft recipe bridge for Colab GPU (Blender 4.x Cycles + ComfyUI/Diffusers) and Flow (2K Keyframe + Omni/Veo).

  reelforge cloud-recipe --style <id> --target colab|flow --out <dir> [--subject "..."] [--aspect 9:16] [--json]

Generates pure open-source, AST-verified cloud execution packs anchored to ReelForge's
7 same-track viral style benchmarks. Contains zero hardcoded secrets, zero personal paths,
and keeps all spend/publish flags locked at HOLD (`approve_spend: false`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal

from reelforge.benchmark.style_benchmarks import StyleBenchmark, get_style_benchmark

CloudTarget = Literal["colab", "flow"]

_ASPECT_DIMS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "16:9": (1920, 1080),
    "1:1": (1080, 1080),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _style_blender_body(bench: StyleBenchmark) -> str:
    sid = bench.style_id
    if sid == "anime_cinematic_cm":
        return '''    # Stepped anime cel shader + backlit golden Tyndall sunbeam
    world = bpy.data.worlds.new("AnimeSkyWorld")
    sc.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.14, 0.28, 0.58, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    bpy.ops.mesh.primitive_plane_add(size=3.0, location=(0.0, 0.0, 0.0))
    desk = bpy.context.active_object
    desk.name = "SunlitTable"
    desk.data.materials.append(_make_cel_material("WarmWoodCel", (0.58, 0.36, 0.22), (0.28, 0.16, 0.12)))

    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.042, depth=0.145, location=(0.0, 0.0, 0.073))
    glass = bpy.context.active_object
    glass.name = "HeroGlass"
    glass.data.materials.append(_make_glass_material("CrystalGlass", ior=1.48, roughness=0.04, tint=(0.94, 0.98, 1.0)))

    # Golden sunset Tyndall rim + cool cerulean sky fill
    _add_area_light("SunsetRim", (0.55, 0.72, 0.42), 65.0, 0.28, (0.0, 0.0, 0.075), color=(1.0, 0.72, 0.36))
    _add_area_light("SkyFill", (-0.65, -0.45, 0.55), 14.0, 0.80, (0.0, 0.0, 0.075), color=(0.55, 0.76, 1.0))
    _add_volumetric_beam("TyndallShaft", location=(0.18, 0.18, 0.20), scale=(0.45, 0.45, 0.45), density=0.045)
    hero = glass'''
    if sid == "hd2d_pixel_diorama":
        return '''    # HD-2D miniature diorama stage with shallow tilt-shift DOF + warm volumetric light + pixel quantize compositor
    world = bpy.data.worlds.new("DioramaTwilight")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.04, 0.05, 0.10, 1.0)
        bg.inputs["Strength"].default_value = 0.65

    bpy.ops.mesh.primitive_plane_add(size=2.4, location=(0.0, 0.0, 0.0))
    stage = bpy.context.active_object
    stage.name = "DioramaStage"
    stage.data.materials.append(_make_pbr_material("TimberPlanks", (0.34, 0.21, 0.13), roughness=0.62))

    bpy.ops.mesh.primitive_cube_add(size=0.09, location=(-0.12, 0.06, 0.045))
    prop_a = bpy.context.active_object
    prop_a.name = "MiniatureCrate"
    prop_a.data.materials.append(_make_pbr_material("AgedCedar", (0.48, 0.28, 0.14), roughness=0.58))

    bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=0.040, depth=0.135, location=(0.02, 0.0, 0.068))
    hero = bpy.context.active_object
    hero.name = "DioramaHeroGlass"
    hero.data.materials.append(_make_glass_material("DioramaGlass", ior=1.46, roughness=0.05, tint=(0.98, 0.94, 0.86)))

    _add_area_light("LanternWarmKey", (0.42, -0.35, 0.36), 42.0, 0.22, (0.0, 0.0, 0.065), color=(1.0, 0.68, 0.30))
    _add_area_light("IndigoRim", (-0.55, 0.45, 0.42), 16.0, 0.55, (0.0, 0.0, 0.065), color=(0.35, 0.52, 0.96))
    _add_volumetric_beam("DioramaGodRays", location=(0.0, 0.0, 0.18), scale=(0.55, 0.55, 0.40), density=0.06)
    _enable_pixel_compositor(sc, pixel_scale=4)'''
    if sid == "hyper_asmr_bev_food":
        return '''    # High-contrast macro liquid & refractive crystal ice caustics stage
    world = bpy.data.worlds.new("MacroDarkWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.025, 0.022, 0.020, 1.0)
        bg.inputs["Strength"].default_value = 0.40

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    table = bpy.context.active_object
    table.name = "DarkSlate"
    table.data.materials.append(_make_pbr_material("WetSlate", (0.08, 0.08, 0.09), roughness=0.18, metallic=0.05))

    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.044, depth=0.150, location=(0.0, 0.0, 0.075))
    hero = bpy.context.active_object
    hero.name = "CausticGlass"
    hero.data.materials.append(_make_glass_material("RefractiveGlass", ior=1.50, roughness=0.02, tint=(0.97, 0.99, 1.0)))

    for k, loc in enumerate([(0.0, 0.0, 0.045), (0.014, -0.010, 0.082), (-0.012, 0.011, 0.110)]):
        bpy.ops.mesh.primitive_cube_add(size=0.026, location=loc)
        ice = bpy.context.active_object
        ice.name = f"CrystalIce_{k}"
        ice.rotation_euler = (0.3 * k, 0.45 * k, 0.25 * k)
        ice.data.materials.append(_make_glass_material(f"IceMat_{k}", ior=1.31, roughness=0.06, tint=(0.92, 0.97, 1.0)))

    _add_area_light("CausticBackKey", (0.38, 0.58, 0.34), 72.0, 0.20, (0.0, 0.0, 0.075), color=(1.0, 0.88, 0.72))
    _add_area_light("EdgeRimLeft", (-0.52, -0.22, 0.28), 24.0, 0.18, (0.0, 0.0, 0.075), color=(0.86, 0.94, 1.0))'''
    # Default high-craft Cycles PBR stage for luxury_editorial, product_cinema_fooh, kinetic_explainer, silent_hook_twist
    return '''    # Dark-luxury / commercial PBR Cycles GPU stage with sculpted key-fill-rim & volumetric depth
    world = bpy.data.worlds.new("StudioCinemaWorld")
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.02, 0.022, 0.028, 1.0)
        bg.inputs["Strength"].default_value = 0.45

    bpy.ops.mesh.primitive_plane_add(size=3.2, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "ObsidianPedestal"
    floor.data.materials.append(_make_pbr_material("MatteStone", (0.07, 0.075, 0.085), roughness=0.26, metallic=0.08))

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 0.065))
    hero = bpy.context.active_object
    hero.name = "HeroSubject"
    hero.scale = (0.045, 0.022, 0.065)
    hero.data.materials.append(_make_pbr_material("HeroFinish", (0.86, 0.38, 0.16), roughness=0.22, metallic=0.10))

    _add_area_light("SculptKey", (0.52, -0.58, 0.46), 48.0, 0.36, (0.0, 0.0, 0.065), color=(1.0, 0.92, 0.82))
    _add_area_light("CoolFill", (-0.65, -0.38, 0.35), 11.0, 0.65, (0.0, 0.0, 0.065), color=(0.76, 0.86, 1.0))
    _add_area_light("GoldRim", (-0.12, 0.68, 0.42), 34.0, 0.24, (0.0, 0.0, 0.065), color=(1.0, 0.82, 0.56))
    _add_volumetric_beam("StudioRimHaze", location=(0.0, 0.10, 0.16), scale=(0.65, 0.65, 0.45), density=0.025)'''


def compile_colab_blender_script(
    bench: StyleBenchmark,
    *,
    width: int = 1080,
    height: int = 1920,
    fps: int = 24,
    frames: int = 96,
    samples: int = 128,
    sharpen: float = 0.15,
) -> str:
    """Compile an AST-verified Blender 4.x Cycles GPU script tuned to the style benchmark."""
    cfg = {
        "style_id": bench.style_id,
        "width": width,
        "height": height,
        "fps": fps,
        "frames": frames,
        "samples": max(128, int(samples)),
        "filter_width": 1.0,
        "sharpen": max(0.0, min(0.35, float(sharpen))),
        "dof_fstop": 1.4 if bench.style_id == "hd2d_pixel_diorama" else 2.2,
        "lens_mm": 75.0 if bench.style_id in ("luxury_editorial", "hyper_asmr_bev_food") else 55.0,
    }
    cfg_json = json.dumps(cfg, ensure_ascii=False, sort_keys=True)
    body = _style_blender_body(bench)
    src = f'''"""Auto-generated ReelForge Cloud Cycles GPU Blender 4.x script for style `{bench.style_id}`.

Run on Colab GPU (T4 / L4 / A100):
    blender -b --factory-startup --python-exit-code 1 -P render_{bench.style_id}_cycles.py -- --out /content/out/{bench.style_id}.mp4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import bpy

CONFIG = {cfg_json}


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{{CONFIG['style_id']}}_cycles_gpu.mp4")
    ap.add_argument("--samples", type=int, default=int(CONFIG["samples"]))
    ap.add_argument("--frames", type=int, default=int(CONFIG["frames"]))
    ap.add_argument("--sharpen", type=float, default=float(CONFIG["sharpen"]), help="restrained compositor detail sharpen [0.0, 0.35]")
    return ap.parse_args(argv)


def _enable_cycles_gpu(sc: bpy.types.Scene, samples: int) -> None:
    sc.render.engine = "CYCLES"
    sc.cycles.samples = max(128, int(samples))
    sc.cycles.use_denoising = True
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.015
    sc.cycles.pixel_filter_type = "BLACKMAN_HARRIS"
    sc.cycles.filter_width = float(CONFIG.get("filter_width", 1.0))
    sc.cycles.max_bounces = 8
    sc.cycles.transmission_bounces = 8
    sc.view_settings.view_transform = "AgX"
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
                    return
            except Exception:
                continue
    except Exception:
        pass
    sc.cycles.device = "CPU"


def _make_pbr_material(name: str, rgb: tuple[float, float, float], roughness: float = 0.3, metallic: float = 0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
    return mat


def _make_glass_material(name: str, ior: float = 1.48, roughness: float = 0.03, tint: tuple[float, float, float] = (0.96, 0.99, 1.0)):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (*tint, 1.0)
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["IOR"].default_value = ior
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.96
    return mat


def _make_cel_material(name: str, lit_rgb: tuple[float, float, float], shadow_rgb: tuple[float, float, float]):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (*lit_rgb, 1.0)
    s2rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*shadow_rgb, 1.0)
    ramp.color_ramp.elements[1].position = 0.38
    ramp.color_ramp.elements[1].color = (*lit_rgb, 1.0)
    nt.links.new(diff.outputs["BSDF"], s2rgb.inputs["Shader"])
    nt.links.new(s2rgb.outputs["Color"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], out.inputs["Surface"])
    return mat


def _add_volumetric_beam(name: str, location: tuple[float, float, float], scale: tuple[float, float, float], density: float = 0.035):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=location)
    vol = bpy.context.active_object
    vol.name = name
    vol.scale = scale
    mat = bpy.data.materials.new(name=f"{{name}}_VolMat")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    scatter = nt.nodes.new("ShaderNodeVolumeScatter")
    scatter.inputs["Color"].default_value = (1.0, 0.90, 0.72, 1.0)
    scatter.inputs["Density"].default_value = density
    scatter.inputs["Anisotropy"].default_value = 0.62
    nt.links.new(scatter.outputs["Volume"], out.inputs["Volume"])
    vol.data.materials.append(mat)
    return vol


def _enable_pixel_compositor(sc: bpy.types.Scene, pixel_scale: int = 4) -> None:
    sc.use_nodes = True
    nt = sc.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    down = nt.nodes.new("CompositorNodeScale")
    down.space = "RELATIVE"
    down.inputs["X"].default_value = 1.0 / float(pixel_scale)
    down.inputs["Y"].default_value = 1.0 / float(pixel_scale)
    up = nt.nodes.new("CompositorNodeScale")
    up.space = "RELATIVE"
    up.inputs["X"].default_value = float(pixel_scale)
    up.inputs["Y"].default_value = float(pixel_scale)
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], down.inputs["Image"])
    nt.links.new(down.outputs["Image"], up.inputs["Image"])
    nt.links.new(up.outputs["Image"], comp.inputs["Image"])


def _enable_detail_sharpen_compositor(sc: bpy.types.Scene, amount: float) -> None:
    amt = max(0.0, min(0.35, float(amount)))
    if amt <= 0.0 or sc.use_nodes:
        return
    sc.use_nodes = True
    nt = sc.node_tree
    nt.nodes.clear()
    rl = nt.nodes.new("CompositorNodeRLayers")
    flt = nt.nodes.new("CompositorNodeFilter")
    flt.filter_type = "SHARPEN"
    flt.inputs["Fac"].default_value = amt
    comp = nt.nodes.new("CompositorNodeComposite")
    nt.links.new(rl.outputs["Image"], flt.inputs["Image"])
    nt.links.new(flt.outputs["Image"], comp.inputs["Image"])


def _add_area_light(
    name: str,
    loc: tuple[float, float, float],
    energy: float,
    size: float,
    target: tuple[float, float, float],
    color: tuple[float, float, float] = (1.0, 1.0, 1.0),
):
    ld = bpy.data.lights.new(name=name, type="AREA")
    ld.energy = energy
    ld.size = size
    ld.color = color
    obj = bpy.data.objects.new(name=name, object_data=ld)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = loc
    direction = tuple(t - p for t, p in zip(target, loc))
    if hasattr(bpy, "mathutils"):
        obj.rotation_euler = bpy.mathutils.Vector(direction).to_track_quat("-Z", "Y").to_euler()
    return obj


def build(out_path: str, samples: int, frames: int, sharpen: float = 0.15) -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    _enable_cycles_gpu(sc, samples=samples)
    sc.render.resolution_x = int(CONFIG["width"])
    sc.render.resolution_y = int(CONFIG["height"])
    sc.render.resolution_percentage = 100
    sc.render.fps = int(CONFIG["fps"])
    sc.frame_start = 1
    sc.frame_end = frames
    sc.render.filepath = out_path
    sc.render.image_settings.file_format = "FFMPEG"
    sc.render.ffmpeg.format = "MPEG4"
    sc.render.ffmpeg.codec = "H264"
    sc.render.ffmpeg.constant_rate_factor = "HIGH"

{body}

    cam_data = bpy.data.cameras.new("HeroCam")
    cam_data.lens = float(CONFIG["lens_mm"])
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = hero
    cam_data.dof.aperture_fstop = float(CONFIG["dof_fstop"])
    cam_obj = bpy.data.objects.new("HeroCam", cam_data)
    sc.collection.objects.link(cam_obj)
    sc.camera = cam_obj
    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = hero
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    for f in (1, frames // 3, (2 * frames) // 3, frames):
        u = (f - 1) / float(max(1, frames - 1))
        ang = -0.42 + 0.84 * u
        rad = 0.48 - 0.11 * u
        cam_obj.location = (rad * math.sin(ang), -rad * math.cos(ang), 0.14 + 0.04 * u)
        cam_obj.keyframe_insert(data_path="location", frame=f)

    _enable_detail_sharpen_compositor(sc, amount=sharpen)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.render.render(animation=True)
    print(json.dumps({{"status": "HOLD", "style_id": CONFIG["style_id"], "out": out_path, "frames": frames}}))


if __name__ == "__main__":
    a = _parse_args()
    build(a.out, a.samples, a.frames, a.sharpen)
'''
    ast.parse(src)
    return src


def _build_colab_notebook(bench: StyleBenchmark, script_name: str) -> dict[str, Any]:
    """Build a valid nbformat v4 Colab GPU notebook pairing Blender 4.x Cycles with ComfyUI/Diffusers and the >=85 QA gate."""
    refs_md = "\n".join(f"- **{r.creator_or_brand}** ({r.title}): {r.trust_anti_toy_signal}" for r in bench.references[:4])
    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                f"# ReelForge Cloud GPU Pipeline: `{bench.style_id}` ({bench.name})\n\n",
                f"Benchmark thresholds: `min_excellence_score >= {bench.thresholds.min_excellence_score}`, ",
                f"`min_dynamic_range_luma >= {bench.thresholds.min_dynamic_range_luma}`, ",
                f"`min_micro_contrast >= {bench.thresholds.min_micro_contrast}`.\n\n",
                "## Same-Track Viral References\n",
                refs_md + "\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "!nvidia-smi\n",
                "import os, pathlib\n",
                "OUT_DIR = pathlib.Path('/content/reelforge_out')\n",
                "OUT_DIR.mkdir(parents=True, exist_ok=True)\n",
                "print('GPU workspace ready:', OUT_DIR)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Stage 1: Install Blender 4.x headless + ReelForge on Colab GPU (no hardcoded secrets)\n",
                "!apt-get -qq update && apt-get -qq install -y xz-utils libxrender1 libxi6 libxxf86vm1 libxfixes3 libgl1\n",
                "!pip -q install git+https://github.com/always7895/reelforge.git\n",
                "# Run physically-based Cycles GPU render\n",
                f"!blender -b --factory-startup --python-exit-code 1 -P {script_name} -- --out /content/reelforge_out/{bench.style_id}_cycles.mp4 --samples 128 --sharpen 0.15\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Stage 2 (Optional): ComfyUI / Diffusers high-craft refinement pass (FLUX / Wan 2.2 / ControlNet)\n",
                "COMFY_DIFFUSERS_SPEC = {\n",
                f"    'style_id': {bench.style_id!r},\n",
                f"    'lighting': {bench.lighting_profile['key_to_fill_ratio']!r},\n",
                f"    'color_curve': {bench.color_profile['contrast_curve']!r},\n",
                "    'hf_token_env': 'HF_TOKEN',  # read from os.environ only; never hardcode keys\n",
                "    'status': 'HOLD',\n",
                "}\n",
                "print('Refinement recipe ready:', COMFY_DIFFUSERS_SPEC)\n",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# Stage 3: Mandatory Anti-Toy-Quality Visual Excellence Gate (>= 85 required)\n",
                f"!reelforge benchmark-style --style {bench.style_id} --video /content/reelforge_out/{bench.style_id}_cycles.mp4 --json\n",
                "# Stage 4: Always release Colab GPU immediately after downloading artifacts\n",
                "# from google.colab import runtime; runtime.unassign()\n",
            ],
        },
    ]
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def _build_flow_shot_sheet(bench: StyleBenchmark, *, subject: str, aspect: str, fps: int) -> dict[str, Any]:
    """Build a benchmark-aligned 2K Keyframe + Omni/Veo Flow shot sheet (strictly HOLD)."""
    w, h = _ASPECT_DIMS.get(aspect, (1080, 1920))
    hero_subject = subject.strip() or f"{bench.name} flagship hero subject"
    asl_lo, asl_hi = bench.thresholds.asl_range_s
    mid_asl = round((asl_lo + asl_hi) * 0.5, 2)
    anti_distortion = [
        "no deformed hands, extra fingers, or warped faces",
        "no unreadable gibberish text or melted brand labels",
        "no flat washed-out grey lighting or plastic low-poly shading",
        "no repetitive duplicate framing across consecutive shots",
        "no cheap opaque boxed subtitle bars",
    ]
    acts = [
        ("Act 1: Sensory Hook", "S01", round(max(1.6, asl_lo), 2), "macro_impact", "direct cut-in on peak physical motion at t=0.05s"),
        ("Act 1: Texture Escalation", "S02", mid_asl, "speed_ramp_close", "fluid/material secondary motion showing high micro-contrast"),
        ("Act 2: Context Contrast", "S03", mid_asl, "wide_context", "relatable environmental framing establishing visual contrast"),
        ("Act 3: Craft Proof", "S04", mid_asl, "pov_tactile_macro", "physical interaction with authentic specular light and shadows"),
        ("Act 4: Aspiration Hold", "S05", round(min(3.5, asl_hi), 2), "golden_hour_motion", "confident subject movement with generous breathing negative space"),
        ("Act 5: Hero Resolve & Loop", "S06", round(min(3.4, asl_hi), 2), "dark_studio_hero", "high-contrast hero reveal resolving cleanly back to S01 loop seam"),
    ]
    transitions = ["hard_cut_beat", "whip", "luma_wipe", "hard_cut_beat", "dip_dark", "match_zoom"]
    shots = []
    for idx, (act, sid, dur_s, shot_type, motion_goal) in enumerate(acts):
        shots.append({
            "shot_id": sid,
            "act": act,
            "duration_s": dur_s,
            "frames": int(round(dur_s * fps)),
            "transition_in": transitions[idx],
            "keyframe_2k": {
                "resolution": f"{w}x{h}",
                "prompt": (
                    f"{hero_subject}, {shot_type.replace('_', ' ')}, {bench.camera_profile['lens_mm']}, "
                    f"{bench.lighting_profile['key_to_fill_ratio']}, {bench.lighting_profile['color_temp_k']}, "
                    f"{bench.color_profile['palette_strategy']}, clean clear air, crisp natural optical texture"
                ),
                "negative_constraints": anti_distortion,
            },
            "omni_veo_motion": {
                "engine_hint": "flow_omni_veo",
                "camera_motion": bench.camera_profile["movement"],
                "physical_cause": motion_goal,
                "first_motion_s_max": bench.thresholds.first_motion_s,
            },
        })
    return {
        "schema": "reelforge.cloud_recipe.flow.v1",
        "status": "HOLD",
        "approve_spend": False,
        "style_id": bench.style_id,
        "style_name": bench.name,
        "subject": hero_subject,
        "aspect": aspect,
        "fps": fps,
        "thresholds": bench.thresholds.to_dict(),
        "camera_profile": dict(bench.camera_profile),
        "lighting_profile": dict(bench.lighting_profile),
        "color_profile": dict(bench.color_profile),
        "audio_profile": dict(bench.audio_profile),
        "benchmark_references": [
            {"ref_id": r.ref_id, "creator_or_brand": r.creator_or_brand, "source_url": r.source_url}
            for r in bench.references
        ],
        "shots": shots,
        "qa_gate_command": f"reelforge benchmark-style --style {bench.style_id} --video <RENDERED.mp4> --json",
        "forecast": {
            "status": "UNVERIFIED",
            "note": "Shot sheet targets structural visual excellence >= 85; live reach requires A/B testing.",
        },
    }


def _render_flow_markdown(sheet: dict[str, Any]) -> str:
    lines = [
        f"# Flow 2K Keyframe + Omni/Veo Shot Sheet: `{sheet['style_id']}` (HOLD)",
        "",
        f"- **Status**: `{sheet['status']}` (`approve_spend: false`)",
        f"- **Subject**: {sheet['subject']}",
        f"- **Aspect / FPS**: `{sheet['aspect']}` @ `{sheet['fps']} fps`",
        f"- **Excellence Gate**: `overall_score >= {sheet['thresholds']['min_excellence_score']}` (`PASS_EXCELLENCE`)",
        f"- **Camera**: {sheet['camera_profile']['lens_mm']} | {sheet['camera_profile']['movement']}",
        f"- **Lighting**: {sheet['lighting_profile']['key_to_fill_ratio']} | {sheet['lighting_profile']['color_temp_k']}",
        "",
        "## Same-Track Viral References",
    ]
    for r in sheet["benchmark_references"]:
        lines.append(f"- `{r['ref_id']}` ({r['creator_or_brand']}): {r['source_url']}")
    lines += [
        "",
        "## Shot Sheet (2K Keyframe + Omni/Veo Motion)",
        "",
        "| Shot | Act | Dur (s) | Transition In | Physical Cause / Motion | 2K Keyframe Prompt |",
        "|---|---|---:|---|---|---|",
    ]
    for s in sheet["shots"]:
        lines.append(
            f"| `{s['shot_id']}` | {s['act']} | {s['duration_s']} | `{s['transition_in']}` | "
            f"{s['omni_veo_motion']['physical_cause']} | {s['keyframe_2k']['prompt']} |"
        )
    lines += [
        "",
        "## Mandatory Verification Gate",
        "",
        "```bash",
        sheet["qa_gate_command"],
        "```",
        "",
    ]
    return "\n".join(lines)


def generate_cloud_recipe(
    style_id: str,
    target: CloudTarget,
    out_dir: Path,
    *,
    subject: str = "",
    aspect: str = "9:16",
    fps: int = 24,
    frames: int = 96,
) -> dict[str, Any]:
    """Generate a ready-to-run Colab GPU or Flow cloud production recipe anchored to a viral benchmark."""
    if target not in ("colab", "flow"):
        raise ValueError(f"unsupported cloud recipe target {target!r}; expected 'colab' or 'flow'")
    if aspect not in _ASPECT_DIMS:
        raise ValueError(f"unsupported aspect {aspect!r}; expected one of {sorted(_ASPECT_DIMS)}")

    bench = get_style_benchmark(style_id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    w, h = _ASPECT_DIMS[aspect]
    written: list[dict[str, Any]] = []

    if target == "colab":
        script_name = f"render_{bench.style_id}_cycles.py"
        script_src = compile_colab_blender_script(bench, width=w, height=h, fps=fps, frames=frames)
        script_path = out / script_name
        script_bytes = script_src.encode("utf-8")
        script_path.write_bytes(script_bytes)
        written.append({"file": script_name, "kind": "blender_cycles_gpu_script", "ast_valid": True, "sha256": _sha256_bytes(script_bytes)})

        nb_name = f"{bench.style_id}_colab_gpu_pipeline.ipynb"
        nb_dict = _build_colab_notebook(bench, script_name)
        nb_bytes = (json.dumps(nb_dict, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        (out / nb_name).write_bytes(nb_bytes)
        written.append({"file": nb_name, "kind": "colab_gpu_notebook", "sha256": _sha256_bytes(nb_bytes)})
    else:
        sheet = _build_flow_shot_sheet(bench, subject=subject, aspect=aspect, fps=fps)
        json_name = f"{bench.style_id}_flow_shot_sheet.json"
        json_bytes = (json.dumps(sheet, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
        (out / json_name).write_bytes(json_bytes)
        written.append({"file": json_name, "kind": "flow_shot_sheet_json", "sha256": _sha256_bytes(json_bytes)})

        md_name = f"{bench.style_id}_flow_shot_sheet.md"
        md_bytes = _render_flow_markdown(sheet).encode("utf-8")
        (out / md_name).write_bytes(md_bytes)
        written.append({"file": md_name, "kind": "flow_shot_sheet_markdown", "sha256": _sha256_bytes(md_bytes)})

    manifest = {
        "schema": "reelforge.cloud_recipe.manifest.v1",
        "status": "HOLD",
        "approve_spend": False,
        "target": target,
        "style_id": bench.style_id,
        "style_name": bench.name,
        "aspect": aspect,
        "reference_count": len(bench.references),
        "thresholds": bench.thresholds.to_dict(),
        "files": written,
        "out_dir": str(out),
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (out / "recipe_manifest.json").write_bytes(manifest_bytes)
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="reelforge cloud-recipe",
        description="Generate benchmark-aligned Colab GPU (Blender 4.x Cycles + ComfyUI/Diffusers) or Flow (2K Keyframe + Omni/Veo) cloud recipes.",
    )
    ap.add_argument("--style", required=True, help="style benchmark id or alias")
    ap.add_argument("--target", required=True, choices=("colab", "flow"), help="cloud execution target")
    ap.add_argument("--out", type=Path, required=True, help="output directory for generated recipe files")
    ap.add_argument("--subject", default="", help="optional hero subject description for shot prompts")
    ap.add_argument("--aspect", choices=tuple(_ASPECT_DIMS), default="9:16", help="output aspect ratio")
    ap.add_argument("--fps", type=int, default=24, help="target frames per second")
    ap.add_argument("--frames", type=int, default=96, help="target frame count for Cycles render script")
    ap.add_argument("--json", action="store_true", dest="as_json", help="emit JSON manifest output")
    args = ap.parse_args(argv)

    try:
        res = generate_cloud_recipe(
            args.style,
            args.target,
            args.out,
            subject=args.subject,
            aspect=args.aspect,
            fps=args.fps,
            frames=args.frames,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
