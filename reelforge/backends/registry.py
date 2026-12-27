"""The one list of backends: where they run, what they need and what they can deliver. Names in briefs, storyboards and jobs are checked here.

Importing this module loads no backend. Other packages add theirs through the entry point group reelforge.backends, see reelforge/plugins.py.
In a program of your own you can also put a Backend into BACKENDS before you load a brief.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from reelforge import plugins
from reelforge.env import env_get
from reelforge.media import find_tool

Use = Literal["allowed", "forbidden", "unknown"]


@dataclass(frozen=True)
class Model:
    """A video model family. grid: width and height are multiples of it. step: it renders step * n + 1 frames."""
    grid: int
    step: int
    license_id: str = ""
    license_url: str = ""
    commercial_use: Use = "unknown"  # of the default weights. unknown: read the model card and declare it in the brief


@dataclass(frozen=True)
class ModelLicense:
    """Weight-level three-tier commercial classification (L1 Commercial-Safe / L2 Conditional / L3 Non-Commercial)."""
    id: str
    tier: Literal["L1", "L2", "L3"]
    commercial_use: Use
    license_id: str
    note: str = ""


MODEL_LICENSES: dict[str, ModelLicense] = {
    # L1: Commercial-Safe (both code and official weights Apache-2.0 / MIT / BSD-3)
    "wan_2_1": ModelLicense("wan_2_1", "L1", "allowed", "Apache-2.0", "Wan 2.1 official weights"),
    "wan_2_2": ModelLicense("wan_2_2", "L1", "allowed", "Apache-2.0", "Wan 2.2 official weights"),
    "wan22_ti2v_5b": ModelLicense("wan22_ti2v_5b", "L1", "allowed", "Apache-2.0", "Wan 2.2 TI2V-5B official weights (fits 16GB Colab T4)"),
    "flux_schnell": ModelLicense("flux_schnell", "L1", "allowed", "Apache-2.0", "FLUX.1-schnell weights"),
    "sam2": ModelLicense("sam2", "L1", "allowed", "Apache-2.0", "Segment Anything 2 official weights"),
    "birefnet": ModelLicense("birefnet", "L1", "allowed", "MIT", "BiRefNet segmentation weights"),
    "seedvr2": ModelLicense("seedvr2", "L1", "allowed", "Apache-2.0", "SeedVR2 video upscaler"),
    "practical_rife": ModelLicense("practical_rife", "L1", "allowed", "MIT", "Practical-RIFE frame interpolation"),
    "realesrgan": ModelLicense("realesrgan", "L1", "allowed", "BSD-3-Clause", "Real-ESRGAN upscaler"),
    "echomimic": ModelLicense("echomimic", "L1", "allowed", "Apache-2.0", "EchoMimic talking-head; requires face consent"),
    "infinitetalk": ModelLicense("infinitetalk", "L1", "allowed", "Apache-2.0", "InfiniteTalk audio-driven lip-sync; requires face consent"),
    "liveportrait_yunet": ModelLicense("liveportrait_yunet", "L1", "allowed", "MIT", "LivePortrait with MIT YuNet/MediaPipe detector; requires face consent"),
    "ace_step_1_5": ModelLicense("ace_step_1_5", "L1", "allowed", "MIT", "ACE-Step 1.5 commercial-safe music generation"),
    "diffrhythm_2": ModelLicense("diffrhythm_2", "L1", "allowed", "Apache-2.0", "DiffRhythm 2 music generation"),
    "breezyvoice": ModelLicense("breezyvoice", "L1", "allowed", "Apache-2.0", "BreezyVoice-ONNX Mandarin TTS"),
    "kokoro_82m": ModelLicense("kokoro_82m", "L1", "allowed", "Apache-2.0", "Kokoro-82M TTS weights"),
    "qwen3_tts": ModelLicense("qwen3_tts", "L1", "allowed", "Apache-2.0", "Qwen3-TTS Apache-2.0; voice_design L1 commercial-safe, clone requires consent_recorded=True"),
    "talker_t2av": ModelLicense("talker_t2av", "L1", "allowed", "Apache-2.0", "Talker-T2AV Apache-2.0 commercial-safe video-to-audio Foley"),
    "vace": ModelLicense("vace", "L1", "allowed", "Apache-2.0", "VACE unified video editing framework (Apache-2.0); inherit base weight license via combined()"),
    "framepack": ModelLicense("framepack", "L1", "allowed", "Apache-2.0", "FramePack O(1)-VRAM long-shot framework (Apache-2.0); inherit base weight license via combined()"),
    "wan_animate": ModelLicense("wan_animate", "L1", "allowed", "Apache-2.0", "Wan-Animate character replacement (Apache-2.0); requires explicit face consent_recorded=True"),
    "wan_s2v": ModelLicense("wan_s2v", "L1", "allowed", "Apache-2.0", "Wan-S2V speech-to-video (Apache-2.0); requires explicit face/voice consent_recorded=True"),
    # L2: Conditional (revenue cap, regional exclusions, subscription tier, or dataset caveats)
    "sam3": ModelLicense(
        "sam3", "L2", "unknown", "Meta-SAM-License",
        "Meta custom SAM 3 license; verify commercial terms or use L1 sam2 + birefnet",
    ),
    "ltx_video": ModelLicense("ltx_video", "L2", "unknown", "LTX-Community", "Commercial allowed under $10M annual revenue cap"),
    "ltx_2": ModelLicense("ltx_2", "L2", "unknown", "LTX-2-Community", "LTX-2 / LTX-2.5 synced AV + Retake; commercial allowed under $10M annual revenue cap"),
    "moss_tts_builtin": ModelLicense(
        "moss_tts_builtin", "L2", "unknown", "Apache-2.0-code/voice-rights",
        "MOSS-TTS built-in voices require commercial license & consent verification",
    ),
    "stable_audio_open_small": ModelLicense("stable_audio_open_small", "L2", "unknown", "Stability-Community", "Commercial allowed under $1M annual revenue cap"),
    "hunyuan_foley": ModelLicense("hunyuan_foley", "L2", "unknown", "Tencent-Hunyuan-Community", "Regional commercial exclusions apply (EU/UK/KR)"),
    "demucs_htdemucs": ModelLicense(
        "demucs_htdemucs", "L2", "unknown", "MIT-code/MUSDB18-HQ-weights",
        "Code is MIT; pretrained htdemucs weights trained on non-commercial MUSDB18-HQ",
    ),
    "chatterbox": ModelLicense("chatterbox", "L2", "unknown", "MIT", "Verify voice reference consent before commercial use"),
    "suno_pro": ModelLicense("suno_pro", "L2", "unknown", "Suno-Pro-Premier", "Owner must hold active Pro/Premier subscription during generation and declare in Brief.assets"),
    "udio_pro": ModelLicense("udio_pro", "L2", "unknown", "Udio-Standard-Pro", "Owner must hold active Udio paid subscription during generation and declare in Brief.assets"),
    # L3: Non-Commercial (hard-locked commercial_use='forbidden')
    "matanyone": ModelLicense("matanyone", "L3", "forbidden", "S-Lab-1.0", "NTU S-Lab License 1.0 is strictly non-commercial; use sam2 + birefnet for commercial projects"),
    "matanyone2": ModelLicense("matanyone2", "L3", "forbidden", "S-Lab-1.0", "NTU S-Lab License 1.0 is strictly non-commercial; use sam2 + birefnet for commercial projects"),
    "mmaudio": ModelLicense("mmaudio", "L3", "forbidden", "CC-BY-NC-4.0-weights", "Code is MIT but official MMAudio weights are CC BY-NC 4.0 (non-commercial)"),
    "tangoflux": ModelLicense("tangoflux", "L3", "forbidden", "CC-BY-NC-SA-4.0", "Trained on WavCaps non-commercial subset"),
    "flux_dev": ModelLicense("flux_dev", "L3", "forbidden", "FLUX.1-dev-NC", "Non-commercial weights; use flux_schnell for commercial projects"),
    "liveportrait_insightface": ModelLicense(
        "liveportrait_insightface", "L3", "forbidden", "InsightFace-NC",
        "Bundled InsightFace buffalo_l detector is non-commercial; switch detector to yunet or mediapipe",
    ),
    "f5_tts": ModelLicense("f5_tts", "L3", "forbidden", "CC-BY-NC-4.0-weights", "Default F5-TTS pretrained weights are CC BY-NC 4.0"),
    "suno_free": ModelLicense("suno_free", "L3", "forbidden", "Suno-Basic-Free", "Suno Basic/Free outputs are strictly non-commercial"),
    "udio_free": ModelLicense("udio_free", "L3", "forbidden", "Udio-Free", "Udio Free tier outputs are strictly non-commercial"),
    "omni2sound": ModelLicense(
        "omni2sound", "L3", "forbidden", "CC-BY-NC-4.0",
        "Omni2Sound weights are CC BY-NC 4.0 (strictly non-commercial); use talker_t2av for commercial V2A",
    ),
}


_MODEL_SEP_RX = re.compile(r"[\s.\-]+")
_MODEL_LICENSE_COMPACT: dict[str, ModelLicense] = {k.replace("_", ""): v for k, v in MODEL_LICENSES.items()}


def normalize_model_key(name: str) -> str:
    """Normalize model names across whitespace, hyphens, dots, and case."""
    return _MODEL_SEP_RX.sub("_", name.strip().lower()).strip("_")


def model_license(name: str) -> ModelLicense:
    """Lookup weight-level commercial license classification; unknown models default to L2 unknown."""
    key = normalize_model_key(name)
    if key in MODEL_LICENSES:
        return MODEL_LICENSES[key]
    if (compact := key.replace("_", "")) in _MODEL_LICENSE_COMPACT:
        return _MODEL_LICENSE_COMPACT[compact]
    return ModelLicense(key or "unknown", "L2", "unknown", "", "Model license not in built-in registry; verify model card")


def liveportrait_license(detector: str = "yunet") -> ModelLicense:
    """LivePortrait is L1 commercial-safe only when locked to yunet or mediapipe (never InsightFace)."""
    det = detector.strip().lower()
    if det in ("yunet", "mediapipe"):
        return MODEL_LICENSES["liveportrait_yunet"]
    return MODEL_LICENSES["liveportrait_insightface"]


_WAN = Model(16, 4, "Apache-2.0", "https://huggingface.co/Wan-AI", "allowed")
_WAN_5B = Model(16, 4, "Apache-2.0", "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B", "allowed")
_DIFFUSERS = {"wan": _WAN, "ltx": Model(32, 8), "cogvideox": Model(16, 4), "hunyuan": Model(16, 4)}
_COMFY = {
    "wan": _WAN,
    "wan22_ti2v_5b": _WAN_5B,
    "ltx": Model(32, 8),
    "ltx_2": Model(32, 8, "LTX-2-Community", "https://huggingface.co/Lightricks", "unknown"),
    "vace": Model(16, 4, "Apache-2.0", "https://huggingface.co/ali-vilab/VACE", "allowed"),
    "framepack": Model(16, 4, "Apache-2.0", "https://huggingface.co/lllyasviel/FramePackI2V_HY", "unknown"),
    "cogvideox": Model(16, 4),
}


@dataclass(frozen=True)
class Backend:
    module: str             # inside reelforge.backends; unused when cls is a class
    cls: str | type
    runs: str
    needs: str
    lane: str = ""          # jobs in the same lane wait for each other; empty: its own lane
    estimate_s: int = 60    # planning value for one shot, not a measurement
    free: bool = False      # runs on this CPU without asking
    fps: tuple[int, ...] = ()  # frame rates it can deliver; empty: any, because we encode its frames ourselves
    models: dict[str, Model] = field(default_factory=dict)  # for kind video; the first one is the default of params.engine
    commercial_use: Use = "unknown"  # of its output when no model is involved


BACKENDS: dict[str, Backend] = {
    "flow": Backend("flow", "FlowBackend", "cloud", "your own FlowTransport, from Python", estimate_s=180, fps=(24,)),
    "colab": Backend("colab", "ColabBackend", "cloud", "a Google account", estimate_s=1200, models={"wan": _WAN, "wan22_ti2v_5b": _WAN_5B}, commercial_use="allowed"),
    # not in the list for engine "auto": it costs dollars, so a brief has to name it
    "fal_video": Backend("fal_video", "FalVideoBackend", "cloud", "FAL_KEY, and --max-usd", estimate_s=240),
    "swarmui": Backend("swarmui", "SwarmUIBackend", "cloud or local", "REELFORGE_SWARMUI_URL", estimate_s=300),
    "http_job": Backend("http_job", "HttpJobBackend", "cloud", "REELFORGE_HTTP_JOB_SUBMIT_URL, and --max-usd", estimate_s=240),
    "comfy_remote": Backend("comfy_remote", "ComfyRemoteBackend", "cloud", "REELFORGE_COMFY_URL", estimate_s=420, models=_COMFY),
    "comfy_local": Backend("comfy_local", "ComfyLocalBackend", "local", "a running ComfyUI", "local_gpu", 600, models=_COMFY),
    # Your own workflow says what it renders, so there is no model family here. It may run on this machine, so it shares the lane of the local GPU.
    "custom": Backend("comfy_custom", "ComfyCustomBackend", "cloud or local", "REELFORGE_COMFY_URL or a running ComfyUI, and an exported workflow", "local_gpu", 600),
    "diffusers_local": Backend("diffusers_local", "DiffusersLocalBackend", "local", "torch and diffusers", "local_gpu", 900,
                               models=_DIFFUSERS),
    "blender_local": Backend("blender_local", "BlenderLocalBackend", "local", "Blender", "local", 1800, commercial_use="allowed"),
    "threejs": Backend("threejs_fx", "ThreeJsBackend", "local CPU", "playwright and ffmpeg", free=True, commercial_use="allowed"),
    "manim": Backend("manim_fx", "ManimBackend", "local CPU", "manim", "local", 45, free=True, commercial_use="allowed"),
    "procedural": Backend("procedural", "ProceduralBackend", "local CPU", "nothing beyond ffmpeg", "local", 5, free=True, commercial_use="allowed"),
    "canvas2d": Backend("canvas2d", "Canvas2DBackend", "local CPU", "nothing beyond ffmpeg", "local", 8, free=True, commercial_use="allowed"),
}
SOURCE = "source"  # not a backend: the shot is a finished clip that somebody provided
_DISABLE_LOCAL_GPU = False


def set_disable_local_gpu(flag: bool) -> None:
    """Process-wide lock preventing selection of any lane == 'local_gpu' backend."""
    global _DISABLE_LOCAL_GPU
    _DISABLE_LOCAL_GPU = bool(flag)


def local_gpu_disabled() -> bool:
    """True when --no-local-gpu or REELFORGE_DISABLE_LOCAL_GPU=1 (or legacy FRAMECRAFT_DISABLE_LOCAL_GPU=1) is active."""
    env = (env_get("DISABLE_LOCAL_GPU", "") or "").strip().lower()
    return _DISABLE_LOCAL_GPU or env in ("1", "true", "yes", "on")


def uses_local_gpu(name: str) -> bool:
    """True when backend `name` would execute on this machine's local GPU under current environment settings."""
    if name in ("comfy_local", "diffusers_local"):
        return True
    if name == "custom":
        from reelforge.net_guard import is_local
        url = (env_get("COMFY_URL") or env_get("COMFY_LOCAL_URL") or "http://127.0.0.1:8188").strip()
        return is_local(url)
    if name == "swarmui":
        from reelforge.net_guard import is_local
        sw = (env_get("SWARMUI_URL", "") or "").strip()
        return bool(sw) and is_local(sw)
    return False


def route_candidates(kind: str, *, engines: dict[str, tuple[str, ...]] | None = None, disable_local_gpu: bool | None = None) -> dict:
    """Inspect routing order and chosen backend for a shot kind under current hardware & GPU lock settings."""
    default_order = {
        "fx": ("procedural", "threejs", "manim"),
        "scene3d": ("blender_local", "colab"),
        "video": ("comfy_remote", "swarmui", "colab", "flow", "diffusers_local", "comfy_local"),
    }
    table = engines or default_order
    if kind not in table:
        raise ValueError(f"unknown shot kind {kind!r}; choose {', '.join(table)}")
    locked = local_gpu_disabled() if disable_local_gpu is None else bool(disable_local_gpu)
    candidates, skipped = [], {}
    chosen = None
    for name in table[kind]:
        info = BACKENDS[name]
        if locked and info.lane == "local_gpu":
            skipped[name] = "local GPU disabled (REELFORGE_DISABLE_LOCAL_GPU / --no-local-gpu)"
            continue
        if locked and name == "swarmui":
            from reelforge.net_guard import is_local
            sw_url = os.environ.get("REELFORGE_SWARMUI_URL", "").strip()
            if sw_url and is_local(sw_url):
                skipped[name] = "SwarmUI points to local loopback while local GPU is disabled (REELFORGE_DISABLE_LOCAL_GPU / --no-local-gpu)"
                continue
        state = ready(name)
        candidates.append({"backend": name, "lane": info.lane or name, "runs": info.runs, "ready": state})
        if chosen is None and state is not False:
            chosen = {"backend": name, "lane": info.lane or name, "runs": info.runs, "ready": state}
    return {"kind": kind, "local_gpu_locked": locked, "selected": chosen, "candidates": candidates, "skipped": skipped}


def known(name: str, *extra: str) -> str:
    """Return the name, or raise ValueError with the choices."""
    plugins.load()
    if name not in BACKENDS and name not in extra:
        raise ValueError(f"unknown engine {name}; choose {', '.join([*extra, *BACKENDS])}")
    return name


def known_model(backend: str, name: str) -> str:
    if name not in BACKENDS[backend].models:
        raise ValueError(f"unknown engine {name} for {backend}; choose {', '.join(BACKENDS[backend].models)}")
    return name


def model(backend: str, params: dict) -> Model | None:
    """The model family a video job uses, or None when the backend has none or the name is unknown."""
    models = BACKENDS[backend].models
    return models.get(params.get("engine", next(iter(models), "")))


def native(backend: str, kind: str, params: dict, frames: int, fps: int) -> tuple[int, int]:
    """(num_frames, fps) to ask for so that at least `frames` frames at `fps` can be cut from the result."""
    rates = BACKENDS[backend].fps
    rate = fps if not rates or fps in rates else min(rates, key=lambda r: abs(r - fps))
    need = -(-frames * rate // fps)
    family = model(backend, params) if kind == "video" else None
    own = params.get("frame_step") if kind == "video" else None  # engine custom: the workflow knows its rule, we do not
    step = family.step if family else own if type(own) is int and own > 0 else 1
    return (need + step - 2) // step * step + 1 if step > 1 else need, rate


def native_size(backend: str, kind: str, params: dict, width: int, height: int) -> tuple[int, int]:
    """Align (width, height) to the model family's grid (e.g. 16 or 32) without upscaling, preserving aspect ratio closely."""
    family = model(backend, params) if kind == "video" else None
    own = params.get("grid")
    if family:
        grid = family.grid
    elif type(own) is int and own > 0:
        grid = own
    elif kind == "image" and backend in ("comfy_remote", "comfy_local", "diffusers_local"):
        grid = 16
    else:
        grid = 1
    if grid <= 1:
        return width, height
    return max(grid, (width // grid) * grid), max(grid, (height // grid) * grid)


def ready(name: str) -> bool | None:
    """True or False when it can be checked without the network, else None."""
    if local_gpu_disabled() and uses_local_gpu(name):
        return False
    module = {"threejs": "playwright", "manim": "manim", "diffusers_local": "diffusers"}.get(name)
    if module:
        return importlib.util.find_spec(module) is not None
    if name in ("procedural", "canvas2d"):
        return find_tool("ffmpeg") is not None
    if name == "blender_local":
        return bool(os.environ.get("REELFORGE_BLENDER") or shutil.which("blender"))
    if name == "swarmui":
        from reelforge.net_guard import is_local
        url = os.environ.get("REELFORGE_SWARMUI_URL", "").strip()
        if not url:
            return False
        if is_local(url):
            return not local_gpu_disabled()
        return url.startswith("https://")
    if name == "http_job":
        url = os.environ.get("REELFORGE_HTTP_JOB_SUBMIT_URL", "").strip()
        return bool(url) and url.startswith("https://")
    env = {"comfy_remote": "REELFORGE_COMFY_URL", "fal_video": "FAL_KEY"}.get(name)
    return bool(os.environ.get(env)) if env else None


def backend(name: str, out: Path, paid: dict | None = None):
    """paid: limits for engines that cost dollars, such as max_usd; see fal_video.py."""
    known(name)
    cls = BACKENDS[name].cls
    if isinstance(cls, str):
        cls = getattr(importlib.import_module(f"reelforge.backends.{BACKENDS[name].module}"), cls)
    if name == "flow":
        from reelforge.backends.flow import FlowGate
        return cls(FlowGate(out / "flow_state.json"))
    if name == "fal_video":
        return cls(out, **(paid or {}))
    if name == "http_job":
        return cls(out, max_usd=(paid or {}).get("max_usd", 0))
    if name in ("comfy_remote", "comfy_local", "custom"):
        return cls(out, force_resend=(paid or {}).get("force_resend", ()))
    return cls(out)
