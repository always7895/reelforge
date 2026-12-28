"""ComfyUI 14B audio-driven talking-portrait backend (InfiniteTalk & Wan 2.2 S2V-14B).

  reelforge talking-portrait plan SPEC.json --manifest MANIFEST.json --out DIR
  reelforge talking-portrait submit SPEC.json --manifest MANIFEST.json --out DIR

Decouples all model filenames via `comfy-stack-manifest/v1` `role_id` lookup, enforces biometric
`consent_recorded=True` via `post.lipsync_adapters`, injects GPU-appropriate precision/attention/block-swap
directly into ComfyUI node JSON (`WanVideoModelLoader` / `WanVideoBlockSwap`), blocks low-RAM Host OOM,
and delegates remote queue/polling to `backends.comfy_remote.ComfyRemoteBackend`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, NamedTuple

from pydantic import Field, model_validator

from reelforge.backends.base import BackendError, Strict
from reelforge.backends.comfy_remote import ComfyRemoteBackend, is_local
from reelforge.backends.registry import local_gpu_disabled
from reelforge.media import atomic_write_json, probe, run, sha256_file, tool
from reelforge.post.lipsync_adapters import (
    MIN_HEAD_PAD_S,
    MIN_TAIL_PAD_S,
    pad_audio_to_4n_plus_1,
    require_biometric_consent,
)

MIN_BLOCKSWAP_HOST_RAM_GB = 24.0
INFINITETALK_REQUIRED_ROLES = (
    "infinitetalk_base_i2v_14b",
    "infinitetalk_single_patch",
    "infinitetalk_lightx2v_lora",
    "wan_shared_umt5_fp8",
    "wan21_vae",
    "wan_clip_vision_h",
)
WAN22_S2V_REQUIRED_ROLES = (
    "wan22_s2v_14b_dit",
    "wan_shared_umt5_fp8",
    "wan21_vae",
)


class InsufficientHostMemoryError(BackendError):
    """Raised when BlockSwap is required on a host with < 24 GB system RAM (high OOM risk)."""


class GPUPrecisionPlan(NamedTuple):
    comfy_cli_flags: tuple[str, ...]
    node_base_precision: Literal["bf16", "fp16"]
    node_attention_mode: Literal["sageattn", "sdpa"]
    blocks_to_swap: int


def select_gpu_precision(cc_major: int, vram_gb: float, host_ram_gb: float) -> GPUPrecisionPlan:
    """Select ComfyUI CLI flags, node precision, attention backend, and BlockSwap count for target GPU."""
    if cc_major < 5 or vram_gb <= 0 or host_ram_gb <= 0:
        raise ValueError(f"invalid hardware spec: cc_major={cc_major}, vram_gb={vram_gb}, host_ram_gb={host_ram_gb}")
    if cc_major >= 8:
        cli_flags = ("--use-sage-attention",)
        base_precision: Literal["bf16", "fp16"] = "bf16"
        attn_mode: Literal["sageattn", "sdpa"] = "sageattn"
    else:
        cli_flags = ("--fp16-unet", "--fp16-vae", "--fp16-text-enc", "--lowvram")
        base_precision = "fp16"
        attn_mode = "sdpa"

    if vram_gb >= 38.0:
        blocks = 0
    elif vram_gb >= 22.0:
        blocks = 14
    else:
        blocks = 26

    if blocks > 0 and host_ram_gb < MIN_BLOCKSWAP_HOST_RAM_GB:
        raise InsufficientHostMemoryError(
            f"blocks_to_swap={blocks} requires host_ram_gb >= {MIN_BLOCKSWAP_HOST_RAM_GB:.1f} GB to avoid Host OOM "
            f"(got {host_ram_gb:.1f} GB; switch to a High-RAM runtime)"
        )
    return GPUPrecisionPlan(cli_flags, base_precision, attn_mode, blocks)


class TalkingPortraitSpec(Strict):
    """Declarative specification for a ComfyUI 14B talking-portrait shot."""
    job_id: str = Field(min_length=1)
    model: Literal["infinitetalk", "wan22_s2v"] = "infinitetalk"
    preset: Literal["default", "draft_4step", "master_20step"] = "default"
    portrait_image: Path
    audio_wav: Path
    prompt: str = Field(min_length=1)
    negative_prompt: str = ""
    width: int = Field(default=512, ge=256, le=1280)
    height: int = Field(default=896, ge=256, le=1280)
    fps: int | None = None
    target_master_fps: int = Field(default=24, ge=12, le=60)
    num_frames: int | None = Field(default=None, ge=5)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    steps: int | None = Field(default=None, ge=2, le=60)
    cfg: float | None = Field(default=None, ge=0.5, le=15.0)
    shift: float | None = Field(default=None, ge=1.0, le=16.0)
    lora_strength: float | None = Field(default=None, ge=0.0, le=2.0)
    language: Literal["zh", "en", "auto"] = "zh"
    consent_recorded: bool = False
    commercial_only: bool = True
    cc_major: int = Field(default=8, ge=5, le=12)
    vram_gb: float = Field(default=24.0, gt=0.0)
    host_ram_gb: float = Field(default=32.0, gt=0.0)
    frame_window_size: int = Field(default=77, ge=25, le=161)
    motion_frame: int = Field(default=25, ge=5, le=49)
    colormatch: str = "hm-mvgd-hm"
    head_pad_s: float = Field(default=MIN_HEAD_PAD_S, ge=MIN_HEAD_PAD_S)
    tail_pad_s: float = Field(default=MIN_TAIL_PAD_S, ge=MIN_TAIL_PAD_S)
    max_frames: int = Field(default=161, ge=5)
    context_options: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _validate_contract(self) -> TalkingPortraitSpec:
        require_biometric_consent(f"talking_portrait:{self.model}", self.consent_recorded)
        if self.width % 16 != 0 or self.height % 16 != 0:
            raise ValueError(f"size {self.width}x{self.height} must be a multiple of 16")
        if self.num_frames is not None and (self.num_frames - 1) % 4 != 0:
            raise ValueError(f"num_frames {self.num_frames} must satisfy (N - 1) % 4 == 0")
        if self.model == "infinitetalk":
            if self.context_options is not None:
                raise ValueError("infinitetalk forbids WanVideoContextOptions (mutually exclusive with InfiniteTalk windowing)")
            if self.fps is not None and self.fps != 25:
                raise ValueError(f"infinitetalk native fps must be 25 (got {self.fps}); conform to target_master_fps afterward")
            if self.preset != "default":
                raise ValueError(f"infinitetalk only accepts preset='default' (got {self.preset!r})")
        else:
            if self.fps is not None and self.fps not in (16, 24):
                raise ValueError(f"wan22_s2v native fps must be 16 or 24 (got {self.fps})")
            eff_preset = "master_20step" if self.preset == "default" else self.preset
            if eff_preset == "draft_4step":
                if self.steps is not None and not (4 <= self.steps <= 6):
                    raise ValueError(f"wan22_s2v draft_4step requires steps in 4..6 (got {self.steps})")
                if self.cfg is not None and self.cfg > 1.5:
                    raise ValueError(f"wan22_s2v draft_4step forbids cfg > 1.5 with distilled LoRA (got {self.cfg})")
            elif eff_preset == "master_20step":
                if self.lora_strength is not None and self.lora_strength > 0:
                    raise ValueError("wan22_s2v master_20step must NOT attach distilled T2V LoRA (lora_strength must be None or 0)")
        return self


def _load_manifest(manifest: Path | str | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(manifest, Mapping):
        data = dict(manifest)
    else:
        p = Path(manifest)
        if not p.is_file():
            raise FileNotFoundError(f"missing comfy-stack manifest: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
    if data.get("schema_version") != "comfy-stack-manifest/v1":
        raise ValueError(f"unsupported manifest schema_version {data.get('schema_version')!r}; expected 'comfy-stack-manifest/v1'")
    if not isinstance(data.get("models"), list):
        raise ValueError("manifest.models must be a list")
    return data


def resolve_manifest_roles(
    manifest: Path | str | Mapping[str, Any],
    required_roles: Sequence[str],
    *,
    commercial_only: bool = True,
    allow_l2_conditional: bool = False,
) -> dict[str, dict[str, Any]]:
    """Resolve required role_ids from comfy-stack-manifest/v1 with zero hardcoded model filenames."""
    data = _load_manifest(manifest)
    by_role: dict[str, dict[str, Any]] = {}
    for entry in data["models"]:
        rid = str(entry.get("role_id", "")).strip()
        if rid:
            by_role[rid] = entry

    resolved: dict[str, dict[str, Any]] = {}
    missing = [r for r in required_roles if r not in by_role]
    if missing:
        raise ValueError(f"manifest missing required role_ids: {', '.join(missing)}")

    for rid in required_roles:
        entry = by_role[rid]
        tier = str(entry.get("license_tier", "L3_NON_COMMERCIAL_ONLY"))
        rel_path = str(entry.get("drive_rel_path", "")).strip()
        if not rel_path:
            raise ValueError(f"manifest entry {rid!r} is missing drive_rel_path")
        if commercial_only:
            if tier == "L3_NON_COMMERCIAL_ONLY":
                raise BackendError(f"role {rid!r} is L3_NON_COMMERCIAL_ONLY and blocked in commercial_only mode")
            if tier == "L2_CONDITIONAL" and not (allow_l2_conditional and bool(entry.get("l2_terms_verified", False))):
                raise BackendError(f"role {rid!r} is L2_CONDITIONAL and requires allow_l2_conditional + l2_terms_verified=True")
        resolved[rid] = {
            "role_id": rid,
            "drive_rel_path": rel_path,
            "filename": Path(rel_path).name,
            "license_tier": tier,
            "sha256": str(entry.get("sha256", "")),
        }
    return resolved


def _node(class_type: str, **inputs: Any) -> dict[str, Any]:
    return {"class_type": class_type, "inputs": inputs}


def build_talking_portrait_workflow(
    spec: TalkingPortraitSpec,
    manifest: Path | str | Mapping[str, Any],
    *,
    num_frames_override: int | None = None,
    audio_filename_override: str | None = None,
    allow_l2_conditional: bool = False,
) -> dict[str, Any]:
    """Compile a ComfyUI API graph for InfiniteTalk or Wan 2.2 S2V-14B with role_id resolution and GPU node injection."""
    gpu_plan = select_gpu_precision(spec.cc_major, spec.vram_gb, spec.host_ram_gb)
    num_frames = int(num_frames_override if num_frames_override is not None else (spec.num_frames or 81))
    if (num_frames - 1) % 4 != 0:
        raise ValueError(f"num_frames {num_frames} must satisfy (N - 1) % 4 == 0")

    wav2vec_role = "wav2vec2_zh_base" if spec.language in ("zh", "auto") else "wav2vec2_en_large"
    if spec.model == "infinitetalk":
        native_fps = 25
        eff_preset = "default"
        roles = resolve_manifest_roles(
            manifest, [*INFINITETALK_REQUIRED_ROLES, wav2vec_role],
            commercial_only=spec.commercial_only, allow_l2_conditional=allow_l2_conditional,
        )
        steps = spec.steps or 6
        cfg = 1.0 if spec.cfg is None else spec.cfg
        shift = 7.0 if spec.shift is None else spec.shift
        lora_strength = 1.0 if spec.lora_strength is None else spec.lora_strength

        graph: dict[str, dict[str, Any]] = {
            "block_swap": _node(
                "WanVideoBlockSwap",
                blocks_to_swap=gpu_plan.blocks_to_swap,
                offload_img_emb=False,
                offload_txt_emb=False,
            ),
            "lora": _node(
                "WanVideoLoraSelect",
                lora=roles["infinitetalk_lightx2v_lora"]["filename"],
                strength=lora_strength,
            ),
            "multitalk_model": _node(
                "MultiTalkModelLoader",
                model=roles["infinitetalk_single_patch"]["filename"],
            ),
            "model": _node(
                "WanVideoModelLoader",
                model=roles["infinitetalk_base_i2v_14b"]["filename"],
                base_precision=gpu_plan.node_base_precision,
                quantization="fp8_e4m3fn_scaled",
                load_device="offload_device",
                attention_mode=gpu_plan.node_attention_mode,
                block_swap_args=["block_swap", 0],
                lora=["lora", 0],
                multitalk_model=["multitalk_model", 0],
            ),
            "vae": _node("WanVideoVAELoader", model_name=roles["wan21_vae"]["filename"], precision="bf16" if gpu_plan.node_base_precision == "bf16" else "fp16"),
            "text_encoder": _node("LoadWanVideoT5TextEncoder", model_name=roles["wan_shared_umt5_fp8"]["filename"], precision=gpu_plan.node_base_precision),
            "clip_vision": _node("CLIPVisionLoader", clip_name=roles["wan_clip_vision_h"]["filename"]),
            "wav2vec": _node("DownloadAndLoadWav2VecModel", model=roles[wav2vec_role]["filename"], base_precision="fp16", load_device="main_device"),
            "portrait": _node("LoadImage", image=spec.portrait_image.name),
            "audio": _node("LoadAudio", audio=audio_filename_override or spec.audio_wav.name),
            "audio_embeds": _node(
                "MultiTalkWav2VecEmbeds",
                wav2vec_model=["wav2vec", 0],
                audio_1=["audio", 0],
                fps=native_fps,
                num_frames=num_frames,
            ),
            "text_embeds": _node("WanVideoTextEncode", t5=["text_encoder", 0], positive_prompt=spec.prompt, negative_prompt=spec.negative_prompt),
            "clip_embeds": _node("WanVideoClipVisionEncode", clip_vision=["clip_vision", 0], image_1=["portrait", 0]),
            "image_embeds": _node(
                "WanVideoImageToVideoMultiTalk",
                vae=["vae", 0],
                start_image=["portrait", 0],
                clip_embeds=["clip_embeds", 0],
                width=spec.width,
                height=spec.height,
                frame_window_size=spec.frame_window_size,
                motion_frame=spec.motion_frame,
                colormatch=spec.colormatch,
            ),
            "sampler": _node(
                "WanVideoSampler",
                model=["model", 0],
                image_embeds=["image_embeds", 0],
                text_embeds=["text_embeds", 0],
                multitalk_embeds=["audio_embeds", 0],
                steps=steps,
                cfg=cfg,
                shift=shift,
                seed=spec.seed,
            ),
            "decode": _node("WanVideoDecode", vae=["vae", 0], samples=["sampler", 0]),
            "save": _node("VHS_VideoCombine", images=["decode", 0], frame_rate=native_fps, filename_prefix=f"reelforge/{spec.job_id}", format="video/h264-mp4", crf=15),
        }
    else:
        native_fps = spec.fps or 24
        eff_preset = "master_20step" if spec.preset == "default" else spec.preset
        req_roles = [*WAN22_S2V_REQUIRED_ROLES, wav2vec_role]
        if eff_preset == "draft_4step":
            req_roles.append("wan22_t2v_lightx2v_lora")
        roles = resolve_manifest_roles(
            manifest, req_roles, commercial_only=spec.commercial_only, allow_l2_conditional=allow_l2_conditional,
        )
        if eff_preset == "draft_4step":
            steps = spec.steps or 4
            cfg = 1.0 if spec.cfg is None else spec.cfg
            shift = 6.0 if spec.shift is None else spec.shift
            lora_strength = 0.8 if spec.lora_strength is None else spec.lora_strength
        else:
            steps = spec.steps or 20
            cfg = 6.0 if spec.cfg is None else spec.cfg
            shift = 8.0 if spec.shift is None else spec.shift
            lora_strength = 0.0

        graph = {
            "block_swap": _node(
                "WanVideoBlockSwap",
                blocks_to_swap=gpu_plan.blocks_to_swap,
                offload_img_emb=False,
                offload_txt_emb=False,
            ),
            "model": _node(
                "WanVideoModelLoader",
                model=roles["wan22_s2v_14b_dit"]["filename"],
                base_precision=gpu_plan.node_base_precision,
                quantization="fp8_e4m3fn_scaled",
                load_device="offload_device",
                attention_mode=gpu_plan.node_attention_mode,
                block_swap_args=["block_swap", 0],
            ),
            "vae": _node("WanVideoVAELoader", model_name=roles["wan21_vae"]["filename"], precision=gpu_plan.node_base_precision),
            "text_encoder": _node("LoadWanVideoT5TextEncoder", model_name=roles["wan_shared_umt5_fp8"]["filename"], precision=gpu_plan.node_base_precision),
            "audio_encoder": _node("AudioEncoderLoader", audio_encoder_name=roles[wav2vec_role]["filename"]),
            "portrait": _node("LoadImage", image=spec.portrait_image.name),
            "audio": _node("LoadAudio", audio=audio_filename_override or spec.audio_wav.name),
            "audio_encode": _node("AudioEncoderEncode", audio_encoder=["audio_encoder", 0], audio=["audio", 0]),
            "text_embeds": _node("WanVideoTextEncode", t5=["text_encoder", 0], positive_prompt=spec.prompt, negative_prompt=spec.negative_prompt),
            "s2v_cond": _node(
                "WanSoundImageToVideo",
                positive=["text_embeds", 0],
                vae=["vae", 0],
                audio_encoder_output=["audio_encode", 0],
                ref_image=["portrait", 0],
                width=spec.width,
                height=spec.height,
                length=num_frames,
                fps=native_fps,
            ),
            "sampler": _node(
                "WanVideoSampler",
                model=["model", 0],
                image_embeds=["s2v_cond", 0],
                text_embeds=["text_embeds", 0],
                steps=steps,
                cfg=cfg,
                shift=shift,
                seed=spec.seed,
            ),
            "decode": _node("WanVideoDecode", vae=["vae", 0], samples=["sampler", 0]),
            "save": _node("VHS_VideoCombine", images=["decode", 0], frame_rate=native_fps, filename_prefix=f"reelforge/{spec.job_id}", format="video/h264-mp4", crf=15),
        }
        if eff_preset == "draft_4step":
            graph["lora"] = _node(
                "WanVideoLoraSelect",
                lora=roles["wan22_t2v_lightx2v_lora"]["filename"],
                strength=lora_strength,
            )
            graph["model"]["inputs"]["lora"] = ["lora", 0]

    return {
        "schema": "reelforge.talking_portrait.workflow.v1",
        "job_id": spec.job_id,
        "model": spec.model,
        "preset": eff_preset,
        "native_fps": native_fps,
        "target_master_fps": spec.target_master_fps,
        "num_frames": num_frames,
        "gpu_plan": gpu_plan._asdict(),
        "roles_resolved": roles,
        "graph": graph,
    }


def conform_fps_with_audio_remux(
    video_in: Path | str,
    lossless_wav_48k: Path | str,
    out_mp4: Path | str,
    *,
    target_fps: int = 24,
    mode: Literal["fps", "minterpolate"] = "fps",
    crf: int = 16,
) -> dict[str, Any]:
    """Resample video to target_fps (never header-hack FPS) and direct-mux lossless 48 kHz WAV at 0 ms offset."""
    vin = Path(video_in)
    aud = Path(lossless_wav_48k)
    out = Path(out_mp4)
    if not vin.is_file():
        raise FileNotFoundError(f"missing source video {vin}")
    if not aud.is_file():
        raise FileNotFoundError(f"missing lossless 48 kHz audio {aud}")
    if target_fps <= 0:
        raise ValueError("target_fps must be positive")
    out.parent.mkdir(parents=True, exist_ok=True)
    vf = (
        f"minterpolate=fps={target_fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1,format=yuv420p"
        if mode == "minterpolate"
        else f"fps={target_fps},format=yuv420p"
    )
    run([
        tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
        "-i", str(vin), "-i", str(aud),
        "-map", "0:v:0", "-map", "1:a:0",
        "-vf", vf,
        "-c:v", "libx264", "-preset", "medium", "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2",
        "-shortest", "-movflags", "+faststart", str(out),
    ], out=out)
    info = probe(out)
    return {
        "out": str(out),
        "sha256": sha256_file(out),
        "target_fps": target_fps,
        "mode": mode,
        "audio_offset_ms": 0.0,
        "audio_sample_rate": int(info.get("sample_rate") or 48000),
        "probe": info,
    }


def plan_talking_portrait(
    spec: TalkingPortraitSpec,
    manifest: Path | str | Mapping[str, Any],
    out_dir: Path | str,
    *,
    allow_l2_conditional: bool = False,
) -> dict[str, Any]:
    """Offline HOLD planner: pad audio to 4n+1 (48k + 16k mono) and compile role-resolved ComfyUI workflow JSON."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    native_fps = 25 if spec.model == "infinitetalk" else (spec.fps or 24)
    pad_info = pad_audio_to_4n_plus_1(
        spec.audio_wav,
        dest / f"{spec.job_id}_48k_padded.wav",
        dest / f"{spec.job_id}_16k_mono.wav",
        fps=native_fps,
        head_pad_s=spec.head_pad_s,
        tail_pad_s=spec.tail_pad_s,
        max_frames=spec.max_frames,
    )
    num_frames = spec.num_frames if spec.num_frames is not None else pad_info["num_frames"]
    audio_node_name = Path(pad_info["wav_16k_mono"]).name if pad_info.get("wav_16k_mono") else Path(pad_info["wav_48k"]).name
    wf = build_talking_portrait_workflow(
        spec, manifest, num_frames_override=num_frames, audio_filename_override=audio_node_name,
        allow_l2_conditional=allow_l2_conditional,
    )
    wf_path = dest / f"{spec.job_id}_workflow_api.json"
    atomic_write_json(wf_path, wf["graph"])
    plan_path = dest / f"{spec.job_id}_plan.json"
    payload = {
        "status": "HOLD",
        "job_id": spec.job_id,
        "model": wf["model"],
        "preset": wf["preset"],
        "native_fps": wf["native_fps"],
        "target_master_fps": wf["target_master_fps"],
        "num_frames": num_frames,
        "gpu_plan": wf["gpu_plan"],
        "audio_pad": pad_info,
        "workflow_path": str(wf_path),
        "roles_resolved": wf["roles_resolved"],
    }
    atomic_write_json(plan_path, payload)
    return payload


def submit_talking_portrait(
    spec: TalkingPortraitSpec,
    manifest: Path | str | Mapping[str, Any],
    out_dir: Path | str,
    *,
    url: str | None = None,
    token: str | None = None,
    allow_l2_conditional: bool = False,
) -> dict[str, Any]:
    """Plan, upload portrait + padded audio inputs, and dispatch workflow via ComfyRemoteBackend."""
    remote = ComfyRemoteBackend(Path(out_dir), url=url, token=token)
    if not remote.url:
        raise BackendError("no ComfyUI URL is set; pass --url or set REELFORGE_COMFY_URL")
    if is_local(remote.url) and local_gpu_disabled():
        raise BackendError("local ComfyUI blocked because local GPU is disabled (REELFORGE_DISABLE_LOCAL_GPU)")
    if not spec.portrait_image.is_file():
        raise FileNotFoundError(f"missing portrait image {spec.portrait_image}")

    plan = plan_talking_portrait(spec, manifest, out_dir, allow_l2_conditional=allow_l2_conditional)
    audio_to_upload = Path(plan["audio_pad"]["wav_16k_mono"] or plan["audio_pad"]["wav_48k"])
    remote._upload(spec.portrait_image, spec.portrait_image.name)
    remote._upload(audio_to_upload, audio_to_upload.name)

    wf_graph = json.loads(Path(plan["workflow_path"]).read_text(encoding="utf-8"))
    payload_bytes = json.dumps({"prompt": wf_graph, "client_id": f"reelforge-{spec.job_id}"}).encode("utf-8")
    resp = remote._json("/prompt", payload_bytes)
    if resp.get("error") or resp.get("node_errors"):
        raise BackendError(f"ComfyUI /prompt rejected workflow: {resp.get('error') or resp.get('node_errors')}")
    prompt_id = str(resp.get("prompt_id", ""))
    if not prompt_id:
        raise BackendError(f"ComfyUI server did not return prompt_id: {resp}")
    return {
        **plan,
        "status": "submitted",
        "prompt_id": prompt_id,
        "server_url": remote.url,
        "uploaded_inputs": [spec.portrait_image.name, audio_to_upload.name],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge talking-portrait", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "submit"):
        p = sub.add_parser(name)
        p.add_argument("spec", type=Path)
        p.add_argument("--manifest", type=Path, required=True)
        p.add_argument("--out", type=Path, default=Path("out/talking_portrait"))
        p.add_argument("--allow-l2-conditional", action="store_true")
        if name == "submit":
            p.add_argument("--url", default=None)
    a = ap.parse_args(argv)
    try:
        spec = TalkingPortraitSpec.model_validate_json(a.spec.read_bytes())
        if a.cmd == "plan":
            res = plan_talking_portrait(spec, a.manifest, a.out, allow_l2_conditional=a.allow_l2_conditional)
        else:
            res = submit_talking_portrait(spec, a.manifest, a.out, url=a.url, allow_l2_conditional=a.allow_l2_conditional)
    except (ValueError, OSError, BackendError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
