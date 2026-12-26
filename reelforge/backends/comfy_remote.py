"""Remote ComfyUI over HTTP (RunPod, Colab tunnel or self-hosted). Reads REELFORGE_COMFY_URL and optional REELFORGE_COMFY_TOKEN.

Stills use FLUX.1 schnell. Video uses params.engine: wan (default, Wan 2.2), ltx (LTX-Video) or cogvideox. Wan, LTX and FLUX use core
nodes only. CogVideoX needs the custom nodes kijai/ComfyUI-CogVideoXWrapper on the server.
Frames come back as PNG, so frame count and pixels survive until the final encode.

The same graph goes to the same server once. <job id>.comfy.json in the output folder names the run before it is sent, so a later call finds it in the
history or the queue of the server and fetches it, also after a timeout or a crash. When nobody can tell whether it arrived, nothing is sent and
--force-resend SHOT decides. A run that failed on the server, or that the server refused, may be sent again.
"""
from __future__ import annotations

import http.client
import json
import math
import os
import socket
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from reelforge.cinema import CameraGrammar, compile_camera_prompt
from reelforge.media import Encoder, atomic_write_json, probe, read_image, sha256_file, sha256_json
from reelforge.net_guard import NoRedirect as _NoRedirect
from reelforge.net_guard import SafeHTTPHandler, SafeHTTPSHandler, is_local

from .base import BackendError, JobSpec, RenderBackend, RenderResult, SourceRef, Strict
from .registry import known_model, model

_WAN22, _WAN21 = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "Comfy-Org/Wan_2.1_ComfyUI_repackaged"
_REV = {_WAN22: "5df3a4a3ed0628002308022198249dbbbd045d09", _WAN21: "ddc3310a3aea914622253a6ef0f14b114ef62f3d",
        "Comfy-Org/flux1-schnell": "d31e04067066d92c55ece2b01748dcc337725d7a"}


def _model(repo: str, path: str, folder: str, sha256: str) -> dict:
    return {"repo": repo, "revision": _REV[repo], "path": path, "folder": folder, "sha256": sha256}


VIDEO_MODELS = [
    _model(_WAN22, "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "diffusion_models",
           "6122e79d55e0f235698d11d657f3b196c5273c830da00b2b013c5a048d5e6a42"),
    _model(_WAN22, "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "diffusion_models",
           "5471a457b6ac404202a5fbe6c11595a3d5641fc766b00f38763f72303fffc21e"),
    _model(_WAN21, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders",
           "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    _model(_WAN21, "split_files/vae/wan_2.1_vae.safetensors", "vae", "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"),
]
WAN22_TI2V_5B_MODELS = [
    _model(_WAN22, "split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors", "diffusion_models", ""),
    _model(_WAN21, "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", "text_encoders",
           "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
    _model(_WAN22, "split_files/vae/wan2.2_vae.safetensors", "vae", ""),
]
IMAGE_MODELS = [_model("Comfy-Org/flux1-schnell", "flux1-schnell-fp8.safetensors", "checkpoints",
                       "ead426278b49030e9da5df862994f25ce94ab2ee4df38b556ddddb3db093bf72")]
_OPTIONAL_FRAME_ENGINES = frozenset({"wan22_ti2v_5b", "ltx_2", "vace"})

_TRAJ_VECTORS: dict[str, tuple[float, float, float, float, int]] = {
    "static": (0.0, 0.0, 0.0, 0.0, 24), "dolly_in": (0.0, 0.0, 0.6, 0.0, 84), "dolly_out": (0.0, 0.0, -0.6, 0.0, 84),
    "truck_left": (-0.6, 0.0, 0.0, 0.0, 96), "truck_right": (0.6, 0.0, 0.0, 0.0, 96), "orbit": (0.5, 0.0, 0.15, 0.0, 118),
    "crane_up": (0.0, 0.6, 0.15, 0.0, 108), "handheld": (0.15, 0.1, 0.1, 3.0, 128), "rack_focus": (0.0, 0.0, 0.2, 0.0, 64),
    "whip_pan": (1.0, 0.0, 0.0, 0.0, 200),
}
_ANGLE_OFFSETS: dict[str, tuple[float, float]] = {
    "eye_level": (0.0, 0.0), "low_angle": (0.2, 0.0), "high_angle": (-0.2, 0.0), "dutch_tilt": (0.0, 12.0), "top_down": (-0.8, 0.0),
}


def compile_comfy_camera_conditioning(spec: CameraGrammar, *, shutter_angle_deg: float | None = None) -> dict[str, Any]:
    """Translate cinema.py CameraGrammar metadata into structured ComfyUI video camera conditioning."""
    pan, tilt, dolly, roll, bucket = _TRAJ_VECTORS[spec.trajectory]
    dtilt, droll = _ANGLE_OFFSETS[spec.angle]
    fov_deg = round(max(10.0, min(95.0, 2.0 * math.degrees(math.atan(24.0 / (2.0 * max(14, spec.focal_mm)))))), 2)
    return {
        "prompt_clause": compile_camera_prompt(spec), "shot_size": spec.shot_size, "angle": spec.angle,
        "trajectory": spec.trajectory, "focal_mm": spec.focal_mm, "fov_deg": fov_deg,
        "pan_speed": round(pan, 3), "tilt_speed": round(max(-1.0, min(1.0, tilt + dtilt)), 3),
        "dolly_speed": round(dolly, 3), "roll_deg": round(roll + droll, 2), "motion_bucket": bucket,
        "shutter_angle_deg": 180.0 if shutter_angle_deg is None else round(float(shutter_angle_deg), 2),
    }


class RetakeParams(Strict):
    """Localized temporal retake window for LTX-2 / LTX-2.5 graphs."""
    source_clip: str = Field(min_length=1)
    source_sha256: str = ""
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    prompt: str = ""
    reseed: bool = True

    @model_validator(mode="after")
    def _window(self):
        if self.end_s <= self.start_s:
            raise ValueError(f"retake end_s ({self.end_s}) must exceed start_s ({self.start_s})")
        return self


class ComfyParams(Strict):
    """params of a ComfyUI job. files replaces model names by graph node, for example {"high": "my_quantised_model.safetensors"}."""
    engine: str = "wan"
    steps: int | None = Field(default=None, ge=2, le=200)
    cfg: float | None = Field(default=None, ge=0, le=30)
    files: dict[str, str] = {}
    camera_prompt: str = ""
    camera_spec: CameraGrammar | None = None
    shutter_angle_deg: float | None = Field(default=None, ge=15.0, le=360.0)
    keep_native_audio: bool = False
    retake: RetakeParams | None = None
    vace_task: Literal["reference", "inpaint_replace", "depth", "pose", "extension"] = "reference"
    control_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    context_window: int = Field(default=9, ge=1, le=33)

    @field_validator("engine")
    @classmethod
    def _engine(cls, v):
        return known_model("comfy_remote", v)


def comfy_errors(job: JobSpec) -> list[str]:
    try:
        p = ComfyParams(**job.params)
    except (ValueError, TypeError) as e:
        return [str(e)]
    family = model("comfy_remote", {"engine": p.engine})
    out, (grid, step) = [], (family.grid, family.step) if job.kind == "video" else (16, 1)
    if not job.prompt.strip():
        out.append("prompt is empty")
    if job.width % grid or job.height % grid:
        out.append(f"size {job.width}x{job.height} must be a multiple of {grid}, for example {'704x1280' if grid == 32 else '720x1280'}")
    if job.kind == "video":
        if not job.frames and p.engine not in _OPTIONAL_FRAME_ENGINES:
            out.append("video needs a start frame")
        if job.num_frames % step != 1:
            out.append(f"num_frames {job.num_frames} must be {step}n+1, for example 81")
        if p.retake is not None:
            if p.engine != "ltx_2":
                out.append("params.retake requires engine='ltx_2'")
            elif p.retake.start_s >= job.num_frames / job.fps:
                out.append(f"retake start_s ({p.retake.start_s}) exceeds shot duration ({job.num_frames / job.fps:.2f}s)")
    if not out and p.files and job.kind in ("video", "image") and (bad := set(p.files) - {k for k, v in build_workflow(job).items() if v["class_type"] in LOADERS}):
        out.append(f"files names unknown loader nodes {sorted(bad)}")
    return out


def input_name(job: JobSpec, slot: str) -> str:
    """Content-addressed upload name: no local path leaks out and retries cannot collide."""
    path, sha = (job.frames.start, job.frames.start_sha256) if slot == "start" else (job.frames.end, job.frames.end_sha256)
    return f"reelforge_{sha[:16]}{path.suffix.lower()}"


def _ref_upload_name(ref: SourceRef) -> str:
    sha = ref.sha256 or (sha256_file(ref.path) if ref.path.is_file() else sha256_json(ref.path.name))
    return f"reelforge_ref_{sha[:16]}{ref.path.suffix.lower() or '.png'}"


def build_workflow(job: JobSpec) -> dict:
    """ComfyUI API-format graph. Pure function of the job."""
    p = ComfyParams(**job.params)
    builders = {
        "wan": _wan, "wan22_ti2v_5b": _wan22_ti2v_5b, "ltx": _ltx, "ltx_2": _ltx_2,
        "vace": _vace, "framepack": _framepack, "cogvideox": _cogvideox,
    }
    g = _flux(job, p) if job.kind == "image" else builders[p.engine](job, p)
    for node, name in p.files.items():
        if node in g and (key := LOADERS.get(g[node]["class_type"])):
            g[node]["inputs"][key] = name
    return g


LOADERS = {"CheckpointLoaderSimple": "ckpt_name", "UNETLoader": "unet_name", "CLIPLoader": "clip_name", "VAELoader": "vae_name",
           "DownloadAndLoadCogVideoModel": "model"}


def n(cls: str, **inputs) -> dict:
    return {"class_type": cls, "inputs": inputs}


def _positive_prompt(job: JobSpec, p: ComfyParams) -> str:
    """Append optional camera_prompt or camera_spec clause cleanly; when absent/blank, return job.prompt bit-identically."""
    cam = p.camera_prompt.strip() or (compile_camera_prompt(p.camera_spec) if p.camera_spec is not None else "")
    if not cam:
        return job.prompt
    base = job.prompt.rstrip()
    if not base:
        return cam
    sep = " " if base.endswith((",", ".", ";")) else ", "
    return f"{base}{sep}{cam}"


def _attach_camera_cond(g: dict, p: ComfyParams, pos_ref: list) -> list:
    """Wire structured cinema.py camera conditioning node only when camera_spec is explicitly set."""
    if p.camera_spec is None:
        return pos_ref
    cond = compile_comfy_camera_conditioning(p.camera_spec, shutter_angle_deg=p.shutter_angle_deg)
    g["camera_cond"] = n("CameraControlConditioning", positive=pos_ref, **{k: v for k, v in cond.items() if k != "prompt_clause"})
    return ["camera_cond", 0]


def _flux(job: JobSpec, p: ComfyParams) -> dict:
    return {
        "ckpt": n("CheckpointLoaderSimple", ckpt_name=IMAGE_MODELS[0]["path"]),
        "pos": n("CLIPTextEncode", clip=["ckpt", 1], text=_positive_prompt(job, p)),
        "neg": n("CLIPTextEncode", clip=["ckpt", 1], text=""),
        "latent": n("EmptySD3LatentImage", width=job.width, height=job.height, batch_size=1),
        "sample": n("KSampler", model=["ckpt", 0], positive=["pos", 0], negative=["neg", 0], latent_image=["latent", 0], seed=job.seed,
                    steps=p.steps or 4, cfg=1.0 if p.cfg is None else p.cfg, sampler_name="euler", scheduler="simple", denoise=1.0),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["ckpt", 2]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"reelforge/{job.id}"),
    }


def _wan(job: JobSpec, p: ComfyParams) -> dict:
    files = [Path(m["path"]).name for m in VIDEO_MODELS]
    steps, cfg, shift = p.steps or 20, 3.5 if p.cfg is None else p.cfg, 8.0
    split = steps // 2
    g = {
        "high": n("UNETLoader", unet_name=files[0], weight_dtype="default"),
        "low": n("UNETLoader", unet_name=files[1], weight_dtype="default"),
        "clip": n("CLIPLoader", clip_name=files[2], type="wan"),
        "vae": n("VAELoader", vae_name=files[3]),
        "high_s": n("ModelSamplingSD3", model=["high", 0], shift=shift),
        "low_s": n("ModelSamplingSD3", model=["low", 0], shift=shift),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=_positive_prompt(job, p)),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=job.negative_prompt),
        "start": n("LoadImage", image=input_name(job, "start")),
    }
    pos_ref = _attach_camera_cond(g, p, ["pos", 0])
    g["flf"] = n("WanFirstLastFrameToVideo", positive=pos_ref, negative=["neg", 0], vae=["vae", 0], width=job.width, height=job.height,
                 length=job.num_frames, batch_size=1, start_image=["start", 0])
    if job.frames.end:
        g["end"] = n("LoadImage", image=input_name(job, "end"))
        g["flf"]["inputs"]["end_image"] = ["end", 0]
    common = dict(noise_seed=job.seed, steps=steps, cfg=cfg, sampler_name="euler", scheduler="simple", positive=["flf", 0], negative=["flf", 1])
    g |= {
        "sample_high": n("KSamplerAdvanced", model=["high_s", 0], latent_image=["flf", 2], add_noise="enable", start_at_step=0, end_at_step=split,
                         return_with_leftover_noise="enable", **common),
        "sample_low": n("KSamplerAdvanced", model=["low_s", 0], latent_image=["sample_high", 0], add_noise="disable", start_at_step=split,
                        end_at_step=10000, return_with_leftover_noise="disable", **common),
        "decode": n("VAEDecode", samples=["sample_low", 0], vae=["vae", 0]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"reelforge/{job.id}"),
    }
    return g


def _wan22_ti2v_5b(job: JobSpec, p: ComfyParams) -> dict:
    """Wan 2.2 TI2V-5B single-model graph (fits 16GB Colab T4); supports both T2V and start/end I2V."""
    files = [Path(m["path"]).name for m in WAN22_TI2V_5B_MODELS]
    steps, cfg = p.steps or 24, 5.0 if p.cfg is None else p.cfg
    g = {
        "model": n("UNETLoader", unet_name=files[0], weight_dtype="fp8_e4m3fn"),
        "clip": n("CLIPLoader", clip_name=files[1], type="wan"),
        "vae": n("VAELoader", vae_name=files[2]),
        "model_s": n("ModelSamplingSD3", model=["model", 0], shift=8.0),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=_positive_prompt(job, p)),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=job.negative_prompt),
    }
    pos_ref = _attach_camera_cond(g, p, ["pos", 0])
    if job.frames:
        g["start"] = n("LoadImage", image=input_name(job, "start"))
        if job.frames.end:
            g["end"] = n("LoadImage", image=input_name(job, "end"))
            g["cond"] = n("WanFirstLastFrameToVideo", positive=pos_ref, negative=["neg", 0], vae=["vae", 0], width=job.width, height=job.height,
                          length=job.num_frames, batch_size=1, start_image=["start", 0], end_image=["end", 0])
            pos_out, neg_out, lat_out = ["cond", 0], ["cond", 1], ["cond", 2]
        else:
            g["latent"] = n("Wan22ImageToVideoLatent", vae=["vae", 0], width=job.width, height=job.height,
                            length=job.num_frames, batch_size=1, start_image=["start", 0])
            pos_out, neg_out, lat_out = pos_ref, ["neg", 0], ["latent", 0]
    else:
        g["latent"] = n("EmptyWanLatentVideo", width=job.width, height=job.height, length=job.num_frames, batch_size=1)
        pos_out, neg_out, lat_out = pos_ref, ["neg", 0], ["latent", 0]
    return g | {
        "sample": n("KSampler", model=["model_s", 0], positive=pos_out, negative=neg_out, latent_image=lat_out,
                    seed=job.seed, steps=steps, cfg=cfg, sampler_name="euler", scheduler="simple", denoise=1.0),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"reelforge/{job.id}"),
    }


def _ltx_2(job: JobSpec, p: ComfyParams) -> dict:
    """LTX-2 / LTX-2.5 synced audio-video graph with optional RetakeSpec temporal mask window."""
    prompt = _positive_prompt(job, p)
    if p.retake and p.retake.prompt.strip():
        prompt = f"{prompt}, {p.retake.prompt.strip()}" if prompt else p.retake.prompt.strip()
    seed = ((job.seed ^ 0x5A5A5A5A) & 0xFFFFFFFF) if (p.retake and p.retake.reseed) else job.seed
    g = {
        "ckpt": n("CheckpointLoaderSimple", ckpt_name="ltx-2-19b-dev-fp8.safetensors"),
        "clip": n("CLIPLoader", clip_name="gemma_3_12b_it_fp8.safetensors", type="ltxv"),
        "audio_vae": n("VAELoader", vae_name="ltx2_audio_vae.safetensors"),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=prompt),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=job.negative_prompt),
        "latent": n("EmptyLTXVLatentVideo", width=job.width, height=job.height, length=job.num_frames, batch_size=1),
        "audio_latent": n("EmptyLTX2AudioLatent", duration_s=round(job.num_frames / job.fps, 4), sample_rate=48000, batch_size=1),
    }
    pos_cur, neg_cur, lat_cur, has_guide = _attach_camera_cond(g, p, ["pos", 0]), ["neg", 0], ["latent", 0], False
    if job.frames:
        has_guide = True
        g["start"] = n("LoadImage", image=input_name(job, "start"))
        g["start_p"] = n("LTXVPreprocess", image=["start", 0], img_compression=35)
        g["guide"] = n("LTXVAddGuide", positive=pos_cur, negative=neg_cur, vae=["ckpt", 2], latent=lat_cur,
                       image=["start_p", 0], frame_idx=0, strength=1.0)
        pos_cur, neg_cur, lat_cur = ["guide", 0], ["guide", 1], ["guide", 2]
        if job.frames.end:
            g["end"] = n("LoadImage", image=input_name(job, "end"))
            g["end_p"] = n("LTXVPreprocess", image=["end", 0], img_compression=35)
            g["guide_end"] = n("LTXVAddGuide", positive=pos_cur, negative=neg_cur, vae=["ckpt", 2], latent=lat_cur,
                               image=["end_p", 0], frame_idx=-1, strength=1.0)
            pos_cur, neg_cur, lat_cur = ["guide_end", 0], ["guide_end", 1], ["guide_end", 2]
    g["cond"] = n("LTXVConditioning", positive=pos_cur, negative=neg_cur, frame_rate=float(job.fps))
    g["sigmas"] = n("LTXVScheduler", steps=p.steps or 28, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1, latent=lat_cur)
    g["sampler"] = n("KSamplerSelect", sampler_name="euler")
    sample_inputs: dict[str, Any] = {
        "model": ["ckpt", 0], "positive": ["cond", 0], "negative": ["cond", 1], "sampler": ["sampler", 0],
        "sigmas": ["sigmas", 0], "video_latent": lat_cur, "audio_latent": ["audio_latent", 0],
        "noise_seed": seed, "cfg": 3.5 if p.cfg is None else p.cfg, "sync_audio": True,
    }
    if p.retake is not None:
        start_f = max(0, min(job.num_frames - 1, round(p.retake.start_s * job.fps)))
        end_f = max(start_f + 1, min(job.num_frames, round(p.retake.end_s * job.fps)))
        ext = Path(p.retake.source_clip).suffix.lower() or ".mp4"
        src_name = f"reelforge_retake_{p.retake.source_sha256[:16]}{ext}" if p.retake.source_sha256 else Path(p.retake.source_clip).name
        g["retake_src"] = n("LoadVideo", video=src_name)
        g["retake_mask"] = n("LTX2RetakeTemporalMask", video=["retake_src", 0], start_frame=start_f, end_frame=end_f,
                             total_frames=job.num_frames, fps=float(job.fps), feather_frames=2)
        sample_inputs |= {"source_video": ["retake_src", 0], "retake_mask": ["retake_mask", 0]}
    g["sample"] = n("LTX2AVSampler", **sample_inputs)
    vid_lat = ["sample", 0]
    if has_guide:
        g["crop"] = n("LTXVCropGuides", positive=["cond", 0], negative=["cond", 1], latent=vid_lat)
        vid_lat = ["crop", 2]
    return g | {
        "decode": n("VAEDecode", samples=vid_lat, vae=["ckpt", 2]),
        "audio_decode": n("LTX2AudioVAEDecode", samples=["sample", 1], vae=["audio_vae", 0]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"reelforge/{job.id}"),
        "save_audio": n("SaveAudio", audio=["audio_decode", 0], filename_prefix=f"reelforge/{job.id}_audio"),
    }


def _vace(job: JobSpec, p: ComfyParams) -> dict:
    """VACE unified reference/control video graph (Wan 2.1/2.2 Apache-2.0 base)."""
    g = {
        "model": n("UNETLoader", unet_name="wan2.1_vace_14B_fp8_scaled.safetensors", weight_dtype="default"),
        "clip": n("CLIPLoader", clip_name="umt5_xxl_fp8_e4m3fn_scaled.safetensors", type="wan"),
        "vae": n("VAELoader", vae_name="wan_2.1_vae.safetensors"),
        "model_s": n("ModelSamplingSD3", model=["model", 0], shift=8.0),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=_positive_prompt(job, p)),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=job.negative_prompt),
    }
    vace_in: dict[str, Any] = {
        "positive": _attach_camera_cond(g, p, ["pos", 0]), "negative": ["neg", 0], "vae": ["vae", 0],
        "width": job.width, "height": job.height, "length": job.num_frames, "batch_size": 1,
        "vace_task": p.vace_task, "control_strength": p.control_strength,
    }
    if job.frames:
        g["start"] = n("LoadImage", image=input_name(job, "start"))
        vace_in["start_image"] = ["start", 0]
        if job.frames.end:
            g["end"] = n("LoadImage", image=input_name(job, "end"))
            vace_in["end_image"] = ["end", 0]
    for i, ref in enumerate(job.refs):
        g[f"ref_{i}"] = n("LoadImage", image=_ref_upload_name(ref))
        vace_in[f"reference_image_{i}"] = [f"ref_{i}", 0]
    g["vace_cond"] = n("WanVaceToVideo", **vace_in)
    return g | {
        "sample": n("KSampler", model=["model_s", 0], positive=["vace_cond", 0], negative=["vace_cond", 1], latent_image=["vace_cond", 2],
                    seed=job.seed, steps=p.steps or 24, cfg=5.0 if p.cfg is None else p.cfg, sampler_name="euler", scheduler="simple", denoise=1.0),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"reelforge/{job.id}"),
    }


def _framepack(job: JobSpec, p: ComfyParams) -> dict:
    """FramePack O(1)-VRAM progressive longshot graph."""
    g = {
        "model": n("UNETLoader", unet_name="framepack_i2v_hy_fp8_scaled.safetensors", weight_dtype="fp8_e4m3fn"),
        "clip": n("CLIPLoader", clip_name="llava_llama3_fp8_scaled.safetensors", type="hunyuan_video"),
        "vae": n("VAELoader", vae_name="hunyuan_video_vae_bf16.safetensors"),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=_positive_prompt(job, p)),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=job.negative_prompt),
        "start": n("LoadImage", image=input_name(job, "start")),
    }
    fp_in: dict[str, Any] = {
        "model": ["model", 0], "positive": _attach_camera_cond(g, p, ["pos", 0]), "negative": ["neg", 0], "vae": ["vae", 0],
        "start_image": ["start", 0], "width": job.width, "height": job.height, "length": job.num_frames,
        "fps": job.fps, "seed": job.seed, "steps": p.steps or 25, "cfg": 6.0 if p.cfg is None else p.cfg,
        "context_window": p.context_window, "o1_vram_mode": True,
    }
    if job.frames and job.frames.end:
        g["end"] = n("LoadImage", image=input_name(job, "end"))
        fp_in["end_image"] = ["end", 0]
    return g | {
        "sample": n("FramePackLongShotSampler", **fp_in),
        "decode": n("VAEDecode", samples=["sample", 0], vae=["vae", 0]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"reelforge/{job.id}"),
    }


def _ltx(job: JobSpec, p: ComfyParams) -> dict:
    """LTX-Video with guides on the first and last frame. The guides are appended to the latent, so LTXVCropGuides removes them before decoding."""
    g = {
        "ckpt": n("CheckpointLoaderSimple", ckpt_name="ltx-video-2b-v0.9.5.safetensors"),
        "clip": n("CLIPLoader", clip_name="t5xxl_fp16.safetensors", type="ltxv"),
        "pos": n("CLIPTextEncode", clip=["clip", 0], text=_positive_prompt(job, p)),
        "neg": n("CLIPTextEncode", clip=["clip", 0], text=job.negative_prompt),
        "latent": n("EmptyLTXVLatentVideo", width=job.width, height=job.height, length=job.num_frames, batch_size=1),
        "start": n("LoadImage", image=input_name(job, "start")),
        "start_p": n("LTXVPreprocess", image=["start", 0], img_compression=35),
        "guide": n("LTXVAddGuide", positive=["pos", 0], negative=["neg", 0], vae=["ckpt", 2], latent=["latent", 0], image=["start_p", 0], frame_idx=0, strength=1.0),
    }
    last = "guide"
    if job.frames.end:
        g["end"] = n("LoadImage", image=input_name(job, "end"))
        g["end_p"] = n("LTXVPreprocess", image=["end", 0], img_compression=35)
        g["guide_end"] = n("LTXVAddGuide", positive=["guide", 0], negative=["guide", 1], vae=["ckpt", 2], latent=["guide", 2], image=["end_p", 0], frame_idx=-1, strength=1.0)
        last = "guide_end"
    return g | {
        "cond": n("LTXVConditioning", positive=[last, 0], negative=[last, 1], frame_rate=float(job.fps)),
        "sigmas": n("LTXVScheduler", steps=p.steps or 30, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1, latent=[last, 2]),
        "sampler": n("KSamplerSelect", sampler_name="euler"),
        "sample": n("SamplerCustom", model=["ckpt", 0], add_noise=True, noise_seed=job.seed, cfg=3.0 if p.cfg is None else p.cfg, positive=["cond", 0],
                    negative=["cond", 1], sampler=["sampler", 0], sigmas=["sigmas", 0], latent_image=[last, 2]),
        "crop": n("LTXVCropGuides", positive=["cond", 0], negative=["cond", 1], latent=["sample", 0]),
        "decode": n("VAEDecode", samples=["crop", 2], vae=["ckpt", 2]),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"reelforge/{job.id}"),
    }


def _cogvideox(job: JobSpec, p: ComfyParams) -> dict:
    """The base image-to-video model takes a start frame only; an end frame needs the interpolation model. Both were trained at 720x480, 49 frames."""
    model = "feizhengcong/CogvideoX-Interpolation" if job.frames.end else "THUDM/CogVideoX-5b-I2V"
    scale = lambda src: n("ImageScale", image=[src, 0], upscale_method="lanczos", width=job.width, height=job.height, crop="center")  # noqa: E731
    g = {
        "model": n("DownloadAndLoadCogVideoModel", model=model, precision="bf16"),
        "clip": n("CLIPLoader", clip_name="t5xxl_fp16.safetensors", type="sd3"),
        "pos": n("CogVideoTextEncode", clip=["clip", 0], prompt=_positive_prompt(job, p)),
        "neg": n("CogVideoTextEncode", clip=["clip", 0], prompt=job.negative_prompt),
        "start": n("LoadImage", image=input_name(job, "start")),
        "start_s": scale("start"),
        "encode": n("CogVideoImageEncode", vae=["model", 1], start_image=["start_s", 0], enable_tiling=True),
    }
    if job.frames.end:
        g |= {"end": n("LoadImage", image=input_name(job, "end")), "end_s": scale("end")}
        g["encode"]["inputs"]["end_image"] = ["end_s", 0]
    return g | {
        "sample": n("CogVideoSampler", model=["model", 0], positive=["pos", 0], negative=["neg", 0], num_frames=job.num_frames, steps=p.steps or 50,
                    cfg=6.0 if p.cfg is None else p.cfg, seed=job.seed, scheduler="CogVideoXDDIM", image_cond_latents=["encode", 0]),
        "decode": n("CogVideoDecode", vae=["model", 1], samples=["sample", 0], enable_vae_tiling=True, tile_sample_min_height=240, tile_sample_min_width=360,
                    tile_overlap_factor_height=0.2, tile_overlap_factor_width=0.2, auto_tile_size=True),
        "save": n("SaveImage", images=["decode", 0], filename_prefix=f"reelforge/{job.id}"),
    }


class NotAccepted(BackendError):
    """The server refused the request, or it never reached the server."""


class RunFailed(BackendError):
    """The run ended with an error on the server."""


class ComfyRemoteBackend(RenderBackend):
    name = "comfy_remote"
    kinds = frozenset({"video", "image"})

    def __init__(self, out_dir: Path, url: str | None = None, token: str | None = None, *, allow_loopback: bool = False,
                 timeout_s: float = 3600, poll_s: float = 5, force_resend: Collection[str] = ()):
        """allow_loopback is for an SSH tunnel to a remote machine; otherwise a local address is refused, so no local GPU is used by accident.
        force_resend: ids of jobs that are sent whatever the record says."""
        self.url = (url or os.environ.get("REELFORGE_COMFY_URL", "")).rstrip("/")
        self._token = token or os.environ.get("REELFORGE_COMFY_TOKEN")
        self.out_dir, self.timeout_s, self.poll_s, self.force = Path(out_dir), timeout_s, poll_s, set(force_resend)
        self._open = urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open
        if self.url:
            local = is_local(self.url)
            if local and not allow_loopback:
                raise BackendError("the ComfyUI URL points to this machine; use ComfyLocalBackend, or pass allow_loopback=True for a tunnel to a remote GPU")
            if local and token is None:
                self._token = None  # inherited remote token is cleared whenever targeting a local endpoint
            if not local and not self.url.startswith("https://"):
                raise BackendError("a remote ComfyUI URL must use https")

    def validate(self, job: JobSpec) -> list[str]:
        return super().validate(job) + comfy_errors(job)

    def workflow(self, job: JobSpec) -> dict:
        return build_workflow(job)

    def rights(self, job: JobSpec) -> dict[str, str] | None:
        if job.kind == "image" and not job.params.get("files"):
            return {
                "model": "FLUX.1-schnell",
                "license_id": "Apache-2.0",
                "license_url": "https://huggingface.co/black-forest-labs/FLUX.1-schnell",
                "commercial_use": "allowed",
            }
        return None

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata={"workflow": build_workflow(job)})

    def _call(self, path: str, data: bytes | None = None, content_type: str = "application/json") -> bytes:
        headers = {"Content-Type": content_type} | ({"Authorization": f"Bearer {self._token}"} if self._token else {})
        try:
            with self._open(urllib.request.Request(self.url + path, data, headers), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            try:
                said = e.read()[:500].decode("utf-8", "replace")
            except (OSError, http.client.HTTPException):
                said = ""
            # 408, 499 and 5xx can come from a proxy after the server has the request
            kind = NotAccepted if 300 <= e.code < 500 and e.code not in (408, 499) else BackendError
            raise kind(f"ComfyUI {path.split('?')[0]} returned {e.code}: {said}") from None
        except (OSError, http.client.HTTPException) as e:
            why = getattr(e, "reason", e)
            kind = NotAccepted if isinstance(why, (ConnectionRefusedError, socket.gaierror, ssl.SSLCertVerificationError)) else BackendError
            raise kind(f"ComfyUI {path.split('?')[0]} unreachable: {why or type(why).__name__}") from None

    def _json(self, path: str, data: bytes | None = None) -> dict:
        try:
            got = json.loads(self._call(path, data))
        except ValueError:
            got = None
        if not isinstance(got, dict):
            raise BackendError(f"ComfyUI {path} gave no JSON object")
        return got

    def queue_status(self) -> dict:
        """Prompt ids that are running and pending. Read-only."""
        if not self.url:
            raise BackendError("no ComfyUI URL is set")
        q = self._json("/queue")
        return {k: [item[1] for item in q.get(f"queue_{k}", [])] for k in ("running", "pending")}

    def _upload(self, path: Path, name: str) -> None:
        b = uuid.uuid4().hex
        body = (f'--{b}\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{b}\r\nContent-Disposition: form-data; name="image"; '
                f'filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n').encode() + path.read_bytes() + f"\r\n--{b}--\r\n".encode()
        self._call("/upload/image", body, f"multipart/form-data; boundary={b}")

    def _wait(self, prompt_id: str) -> dict:
        """The outputs of a finished run, by node."""
        end = time.monotonic() + self.timeout_s
        while time.monotonic() < end:
            if h := self._history(prompt_id):
                if h.get("status", {}).get("status_str") == "error":
                    raise RunFailed(f"ComfyUI run {prompt_id} failed: {json.dumps(h['status'].get('messages', []))[-600:]}")
                outputs = h.get("outputs")
                return outputs if isinstance(outputs, dict) else {}
            time.sleep(self.poll_s)
        raise BackendError(f"ComfyUI run {prompt_id} timed out; it may still finish on the server. Run the same command again to fetch it")

    def _history(self, prompt_id: str) -> dict | None:
        return self._json(f"/history/{urllib.parse.quote(prompt_id, safe='')}").get(prompt_id)

    # ---------- what was sent ----------
    def _graph(self, job: JobSpec) -> dict:
        return build_workflow(job)

    def _output(self, job: JobSpec) -> str:
        """The node that gives the result. Empty: nobody named one."""
        return "save"

    def _outputs(self, job: JobSpec) -> int:
        """How many nodes of the workflow give something."""
        return 1

    def _rows(self, job: JobSpec) -> list[dict[str, Any]]:
        f = self.out_dir / f"{job.id}.comfy.json"
        if not f.is_file():
            return []
        try:
            rows = json.loads(f.read_text(encoding="utf-8"))["requests"]
            if all(isinstance(r[k], str) for r in rows for k in ("server", "request", "prompt_id", "status")):
                return rows
        except (ValueError, KeyError, TypeError):
            pass
        raise BackendError(f"{f.name} is damaged; it says what was sent. Look at the queue of the server, then delete the file")

    # shortcut: two runs that send the same job at the same moment do not see each other; lock the file, as fal_video.py does, if that becomes a use
    def _note(self, job: JobSpec, row: dict, status: str | None) -> None:
        """submitting: written before the request, and kept when no answer came. submitted: the server has it. succeeded: fetched. None: forget it."""
        rows = [r for r in self._rows(job) if (r["server"], r["request"]) != (row["server"], row["request"])]
        row["status"] = status
        self.out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(self.out_dir / f"{job.id}.comfy.json", {"schema_version": 1, "requests": [*rows, *([row] if status else [])]})

    def _request(self, graph: dict) -> dict[str, str]:
        """What makes two requests the same. Hashes, because an address can hold a secret."""
        return {"server": sha256_json(self.url), "request": sha256_json(graph)}

    def resume(self, job: JobSpec) -> RenderResult | None:
        """The result of a run that this server already has, waiting for it if necessary. None: there is none, so submit() may send.
        Raises when nobody can tell whether the server has it."""
        if not self.url or job.id in self.force or not (rows := self._rows(job)):
            return None
        self.check(job)
        same = self._request(self._graph(job))
        if not (row := next((r for r in rows if same.items() <= r.items()), None)):
            return None
        rid = row["prompt_id"]
        # the history twice, because a run can move there from the queue between the two questions
        if not (known := self._history(rid) or any(rid in ids for ids in self.queue_status().values()) or self._history(rid)):
            if row["status"] == "succeeded":
                return None  # it was fetched once, and the server has forgotten it since
            sent = "was accepted by" if row["status"] == "submitted" else "may have been sent to"
            raise BackendError(f"{job.id} {sent} this ComfyUI as run {rid}, which is neither in its history nor in its queue. It is not sent again by itself. "
                               f"Look at the server first; to send it again, use --force-resend {job.id}")
        try:
            return self._finish(job, row)
        except RunFailed:  # forgotten in _finish(). One that failed just now is news, and not a reason to send it again at once
            if known is True:
                raise
            return None
        except BackendError as e:
            raise BackendError(f"{e}. It was not sent again; to do that, use --force-resend {job.id}") from None

    def _send(self, job: JobSpec, graph: dict, slots: list[str]) -> RenderResult:
        """Upload these keyframes, note the run, send the graph and wait for the result."""
        for slot in slots:
            self._upload(getattr(job.frames, slot), input_name(job, slot))
        row = {**self._request(graph), "prompt_id": str(uuid.uuid4())}
        self._note(job, row, "submitting")
        try:
            r = self._json("/prompt", json.dumps({"prompt": graph, "client_id": uuid.uuid4().hex, "prompt_id": row["prompt_id"]}).encode())
        except NotAccepted:
            self._note(job, row, None)
            raise
        except BackendError as e:
            raise BackendError(f"{e}. {job.id} may have arrived all the same; run the same command again to look for it") from None
        refused = json.dumps(r["node_errors"])[:600] if r.get("node_errors") else ""
        err = json.dumps(r["error"])[:600] if r.get("error") else ""
        has_pid = isinstance(r.get("prompt_id"), str) and bool(r["prompt_id"].strip())
        if (refused or err) and not has_pid:
            self._note(job, row, None)
            raise BackendError(f"ComfyUI rejected the workflow: {refused or err}")
        if not has_pid:
            raise BackendError(f"ComfyUI answered without a prompt_id; {job.id} may be in its queue all the same")
        row["prompt_id"] = r["prompt_id"]  # an older ComfyUI ignores ours
        if refused:
            row["partly"] = True
        self._note(job, row, "submitted")
        if refused:  # ComfyUI runs the outputs that are in order all the same, and a person has to know that some are missing
            raise BackendError(f"ComfyUI refused a part of the workflow and runs the rest as {row['prompt_id']}: {refused}. "
                               f"Correct the workflow, or {'' if self._output(job) else 'name the node of the result in params.output and '}run the same command again to fetch it")
        return self._finish(job, row)

    def _finish(self, job: JobSpec, row: dict) -> RenderResult:
        try:
            outputs = self._wait(row["prompt_id"])
        except RunFailed:
            self._note(job, row, None)
            raise
        # the result may be what was refused, so what is left is no answer. "submitting": the answer that would tell was lost
        if not self._output(job) and (row.get("partly") or row["status"] == "submitting" and self._outputs(job) > 1):
            raise BackendError(f"ComfyUI {'refused' if row.get('partly') else 'may have refused'} a part of the workflow of run {row['prompt_id']}, "
                               "and nobody said which node gives the result. "
                               'Set params.output to its node id, such as "output": "9", and run again to fetch it')
        r = self._collect(job, row["prompt_id"], outputs)
        self._note(job, row, "succeeded")
        return r

    def _view(self, file: dict) -> bytes:
        return self._call("/view?" + urllib.parse.urlencode({k: file.get(k, "") for k in ("filename", "subfolder", "type")}))

    def refuse_busy(self, max_pending: int) -> None:
        q = self.queue_status()
        if (busy := len(q["running"]) + len(q["pending"])) > max_pending:
            raise BackendError(f"ComfyUI already has {busy} jobs, limit {max_pending}; try again later or raise max_pending")

    def submit(self, job: JobSpec) -> RenderResult:
        self.check(job)
        if not self.url:
            raise BackendError("set REELFORGE_COMFY_URL; plan() works offline")
        if done := self.resume(job):
            return done
        graph = self._graph(job)
        if job.kind == "video" and job.refs and job.params.get("engine") == "vace":
            uploaded: set[str] = set()
            for ref in job.refs:
                if (name := _ref_upload_name(ref)) not in uploaded:
                    self._upload(ref.path, name)
                    uploaded.add(name)
        return self._send(job, graph, [x for x in ("start", "end") if job.frames and getattr(job.frames, x)])

    def _collect(self, job: JobSpec, prompt_id: str, outputs: dict) -> RenderResult:
        """Fetch the files of a finished run and make the clip."""
        save_node = outputs.get("save") if isinstance(outputs, dict) else None
        images = save_node.get("images") if isinstance(save_node, dict) else None
        if not isinstance(images, list):
            raise BackendError(f"ComfyUI run {prompt_id} finished without 'save' images output")
        want = job.num_frames if job.kind == "video" else 1
        if len(images) != want:
            raise BackendError(f"got {len(images)} frames, expected {want}")
        folder = self.out_dir / job.id
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for i, im in enumerate(images):
            f = folder / f"{i:05d}.png"  # our own name; the server's is never used as a path
            f.write_bytes(self._view(im))
            files.append(f)
        out, meta = files[0], {"prompt_id": prompt_id}
        native_audio: Path | None = None
        if job.kind == "video":
            audio_node = outputs.get("save_audio") if isinstance(outputs, dict) else None
            audio_list = audio_node.get("audio") if isinstance(audio_node, dict) else None
            if isinstance(audio_list, list) and audio_list and isinstance(audio_list[0], dict):
                native_audio = folder / "native_audio.wav"
                native_audio.write_bytes(self._view(audio_list[0]))
                meta["native_audio"] = str(native_audio)
            out = self.out_dir / f"{job.id}.mp4"
            enc_audio = native_audio if (native_audio and job.params.get("keep_native_audio")) else None
            with Encoder(out, job.width, job.height, job.fps, audio=enc_audio) as enc:
                for f in files:
                    im = read_image(f)
                    if im.shape[:2] != (job.height, job.width):
                        raise BackendError(f"frame {f.name} is {im.shape[1]}x{im.shape[0]}")
                    enc.write(im.tobytes())
            if (got := probe(out)["frames"]) != want:
                raise BackendError(f"encoded {got} frames, expected {want}")
        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out,), metadata=meta)
