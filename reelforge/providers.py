"""Declarative multimodal service registry (~/.reelforge/providers.yaml) with five hard security locks.

Security & Isolation Contract:
  1. Loads only from `REELFORGE_PROVIDERS_FILE` or `<state_dir>/providers.yaml` (never CWD, brief.json, or MCP root).
  2. Rejects inline plaintext secrets, secret-like prefixes, custom `headers`, and URLs with userinfo or query strings.
  3. `api_key_env` must match `API_KEY_ENV_RX`; Authorization headers are never sent over plain HTTP.
  4. Every URL passes `validate_safe_url` (`net_guard` SSRF/IP checks, HTTPS or loopback only).
  5. Under `--no-local-gpu`, only `tts`/`asr`/`llm` loopback services may declare `accelerator: cpu` (with health check).
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, ValidationError, model_validator

from reelforge.backends.base import SAFE_ID, BackendError, Strict
from reelforge.backends.registry import local_gpu_disabled
from reelforge.env import env_get
from reelforge.net_guard import SSRFError, is_local, is_local_host, safe_opener, validate_ip

ProviderCategory = Literal["video", "image", "music", "foley", "tts", "asr", "llm", "lipsync", "matting", "enhance"]
AcceleratorKind = Literal["auto", "cpu", "local_gpu", "cloud"]
CommercialClass = Literal["allowed", "unknown", "forbidden"]
PlatformCategory = Literal["video", "image", "music", "voice", "lipsync", "compute", "llm", "stock"]
IntegrationMode = Literal["official_api", "openai_compatible", "comfy_worker", "batch_notebook", "staged_ingest"]

FORBIDDEN_KEY_NAMES: frozenset[str] = frozenset({
    "api_key", "apikey", "token", "access_token", "refresh_token", "bearer", "secret", "client_secret",
    "password", "passwd", "cookie", "cookies", "authorization", "auth", "headers", "private_key",
})
SECRET_VALUE_RX = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"sk-[A-Za-z0-9_-]{8,}|Bearer\s+\S+|fal_[A-Za-z0-9_-]{8,}|"
    r"gh[opsur]_[A-Za-z0-9]{12,}|github_pat_[A-Za-z0-9_]{12,}|"
    r"AIza[0-9A-Za-z_-]{16,}|r8_[A-Za-z0-9]{10,}|a[ks]-[A-Za-z0-9]{10,}|"
    r"hf_[A-Za-z0-9]{12,}|rpa_[A-Za-z0-9]{10,}|xox[abprs]-[A-Za-z0-9-]{10,}|ya29\.[A-Za-z0-9._-]{12,}"
    r")"
)
API_KEY_ENV_RX = re.compile(
    r"^(?:REELFORGE_[A-Z0-9_]+|FAL_KEY|REPLICATE_API_TOKEN|RUNPOD_API_KEY|HF_TOKEN|"
    r"OPENAI_API_KEY|ANTHROPIC_API_KEY|GEMINI_API_KEY|GOOGLE_API_KEY|OPENROUTER_API_KEY|"
    r"DEEPSEEK_API_KEY|GROQ_API_KEY|TOGETHER_API_KEY|FIREWORKS_API_KEY|"
    r"ELEVENLABS_API_KEY|FISH_API_KEY|CARTESIA_API_KEY|MINIMAX_API_KEY|"
    r"RUNWAYML_API_SECRET|KLING_API_KEY|LUMA_API_KEY|PIKA_API_KEY|VIDU_API_KEY|PIXVERSE_API_KEY|"
    r"DASHSCOPE_API_KEY|ARK_API_KEY|HUNYUAN_API_KEY|HEYGEN_API_KEY|DID_API_KEY|HEDRA_API_KEY|"
    r"BFL_API_KEY|IDEOGRAM_API_KEY|RECRAFT_API_KEY|STABILITY_API_KEY|"
    r"COMFYDEPLOY_API_KEY|RUNNINGHUB_API_KEY|MUREKA_API_KEY|"
    r"PEXELS_API_KEY|PIXABAY_API_KEY|FREESOUND_API_KEY)$"
)
CPU_EXEMPT_CATEGORIES: frozenset[str] = frozenset({"tts", "asr", "llm"})
_open = safe_opener().open


class CloudPlatformProfile(Strict):
    """Declarative metadata for a well-known cloud/web AI platform."""
    id: str = Field(pattern=SAFE_ID)
    name: str
    category: PlatformCategory
    integration_mode: IntegrationMode
    default_base_url: str = ""
    api_key_env: str = ""
    supports_i2v: bool = False
    supports_t2v: bool = False
    supports_t2i: bool = False
    commercial_use: CommercialClass = "unknown"
    tos_note: str = ""


# (id, name, category, mode, url, env, flags[t2v/i2v/t2i], tos_note)
_PLATFORM_ROWS: tuple[tuple[str, str, PlatformCategory, IntegrationMode, str, str, str, str], ...] = (
    ("kling", "Kling AI", "video", "official_api", "https://api.klingai.com", "KLING_API_KEY", "vii", "Official Kling REST API"),
    ("runway", "Runway Gen-3/Gen-4", "video", "official_api", "https://api.dev.runwayml.com", "RUNWAYML_API_SECRET", "vi", "Official Runway API"),
    ("luma", "Luma Dream Machine", "video", "official_api", "https://api.lumalabs.ai", "LUMA_API_KEY", "vii", "Official Luma API"),
    ("hailuo", "MiniMax Hailuo", "video", "official_api", "https://api.minimax.chat", "MINIMAX_API_KEY", "vi", "Official MiniMax Hailuo API"),
    ("seedance", "ByteDance Seedance (Ark)", "video", "official_api", "https://ark.cn-beijing.volces.com", "ARK_API_KEY", "vii", "Official Ark API"),
    ("veo", "Google Gemini / Vertex Veo", "video", "official_api", "https://generativelanguage.googleapis.com", "GEMINI_API_KEY", "vii", "Official Veo API"),
    ("google_flow", "Google Flow", "video", "staged_ingest", "", "", "vi", "ToS-safe FlowGate / StagedFlowTransport; zero login or CAPTCHA bypass"),
    ("sora", "OpenAI Sora", "video", "official_api", "https://api.openai.com", "OPENAI_API_KEY", "vi", "Official OpenAI video API"),
    ("vidu", "Vidu", "video", "official_api", "https://api.vidu.com", "VIDU_API_KEY", "vi", "Official Vidu reference/I2V API"),
    ("pixverse", "PixVerse", "video", "official_api", "https://app-api.pixverse.ai", "PIXVERSE_API_KEY", "vi", "Official PixVerse API"),
    ("wan_dashscope", "Alibaba Wan (DashScope)", "video", "official_api", "https://dashscope.aliyuncs.com", "DASHSCOPE_API_KEY", "vii", "Official DashScope API"),
    ("hunyuan_video", "Tencent Hunyuan Video", "video", "official_api",
     "https://hunyuan.tencentcloudapi.com", "HUNYUAN_API_KEY", "vi", "Official Hunyuan API; check region licence"),
    ("pika", "Pika", "video", "official_api", "https://api.pika.art", "PIKA_API_KEY", "vi", "Official Pika API or via fal.ai"),
    ("heygen", "HeyGen", "lipsync", "official_api", "https://api.heygen.com", "HEYGEN_API_KEY", "i", "Official HeyGen API; requires consent_recorded=True"),
    ("hedra", "Hedra", "lipsync", "official_api", "https://api.hedra.com", "HEDRA_API_KEY", "i", "Official Hedra API; requires consent_recorded=True"),
    ("did", "D-ID", "lipsync", "official_api", "https://api.d-id.com", "DID_API_KEY", "i", "Official D-ID API; requires consent_recorded=True"),
    ("fal", "fal.ai", "compute", "official_api", "https://queue.fal.run", "FAL_KEY", "vii", "Official fal.ai queue; requires --max-usd"),
    ("replicate", "Replicate", "compute", "official_api", "https://api.replicate.com", "REPLICATE_API_TOKEN", "vii", "Official Replicate API; requires --max-usd"),
    ("runpod", "RunPod Serverless / Pods", "compute", "comfy_worker", "https://api.runpod.ai", "RUNPOD_API_KEY", "vii", "Official RunPod Serverless or HTTPS Worker"),
    ("modal", "Modal", "compute", "comfy_worker", "", "REELFORGE_MODAL_TOKEN", "vii", "User-deployed Modal HTTPS endpoint with bearer token"),
    ("huggingface", "Hugging Face Inference Router", "compute", "official_api", "https://router.huggingface.co", "HF_TOKEN", "vii", "Official HF Inference API"),
    ("comfydeploy", "ComfyDeploy / Comfy Cloud", "compute", "comfy_worker", "https://api.comfydeploy.com", "COMFYDEPLOY_API_KEY", "vii", "Official ComfyDeploy API"),
    ("runninghub", "RunningHub (Cloud ComfyUI)", "compute", "comfy_worker", "https://www.runninghub.cn", "RUNNINGHUB_API_KEY", "vii", "Official RunningHub workflow API"),
    ("colab_free", "Google Colab Free (T4 Batch)", "compute", "batch_notebook", "", "", "vii", "Offline batch notebook + Drive receipts + runtime.unassign(); zero tunnels"),
    ("colab_pro", "Google Colab Pro (HTTPS Worker)", "compute", "comfy_worker", "", "REELFORGE_COLAB_WORKER_TOKEN", "vii", "Paid Colab Pro only; ephemeral 256-bit bearer token"),
    ("kaggle", "Kaggle Notebooks (T4x2/P100)", "compute", "batch_notebook", "", "", "vii", "Offline batch notebook export/import with SHA-256 verification"),
    ("lightning_ai", "Lightning AI / Vast.ai / Lambda", "compute", "comfy_worker", "", "REELFORGE_COMFY_TOKEN", "vii", "Self-hosted cloud GPU HTTPS Comfy/Media Worker"),
    ("bfl_flux", "Black Forest Labs FLUX API", "image", "official_api", "https://api.bfl.ai", "BFL_API_KEY", "t", "Official BFL FLUX Pro/Kontext API"),
    ("ideogram", "Ideogram", "image", "official_api", "https://api.ideogram.ai", "IDEOGRAM_API_KEY", "t", "Official Ideogram API"),
    ("recraft", "Recraft", "image", "official_api", "https://external.api.recraft.ai", "RECRAFT_API_KEY", "t", "Official Recraft API"),
    ("stability", "Stability AI", "image", "official_api", "https://api.stability.ai", "STABILITY_API_KEY", "it", "Official Stability AI API"),
    ("midjourney", "Midjourney", "image", "staged_ingest", "", "", "t", "ToS-safe local export folder ingest with SHA-256; zero Discord automation"),
    ("suno", "Suno", "music", "staged_ingest", "", "", "", "ToS-safe local export folder ingest + beatsync + license_tier gate (basic_free=forbidden); zero scraping"),
    ("udio", "Udio", "music", "staged_ingest", "", "", "", "ToS-safe local export folder ingest + beatsync + license_tier gate; zero scraping"),
    ("mureka", "Mureka AI Music", "music", "official_api", "https://api.mureka.ai", "MUREKA_API_KEY", "", "Official Mureka music API"),
    ("elevenlabs", "ElevenLabs", "voice", "official_api", "https://api.elevenlabs.io", "ELEVENLABS_API_KEY", "", "Official ElevenLabs TTS/SFX/dubbing API"),
    ("fish_audio", "Fish Audio", "voice", "official_api", "https://api.fish.audio", "FISH_API_KEY", "", "Official Fish Audio multilingual TTS API"),
    ("cartesia", "Cartesia Sonic", "voice", "official_api", "https://api.cartesia.ai", "CARTESIA_API_KEY", "", "Official Cartesia voice API"),
    ("openai", "OpenAI", "llm", "openai_compatible", "https://api.openai.com/v1", "OPENAI_API_KEY", "", "Official OpenAI API"),
    ("anthropic", "Anthropic Claude", "llm", "official_api", "https://api.anthropic.com", "ANTHROPIC_API_KEY", "", "Official Anthropic Messages API"),
    ("gemini", "Google Gemini", "llm", "openai_compatible",
     "https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "", "Official Gemini OpenAI-compatible API"),
    ("openrouter", "OpenRouter", "llm", "openai_compatible", "https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", "", "Official OpenRouter multi-model router"),
    ("deepseek", "DeepSeek API", "llm", "openai_compatible", "https://api.deepseek.com/v1", "DEEPSEEK_API_KEY", "", "Official DeepSeek API"),
    ("groq", "Groq", "llm", "openai_compatible", "https://api.groq.com/openai/v1", "GROQ_API_KEY", "", "Official Groq API"),
    ("together", "Together AI", "llm", "openai_compatible", "https://api.together.xyz/v1", "TOGETHER_API_KEY", "t", "Official Together AI API"),
    ("fireworks", "Fireworks AI", "llm", "openai_compatible", "https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY", "", "Official Fireworks AI API"),
    ("pexels", "Pexels", "stock", "official_api", "https://api.pexels.com", "PEXELS_API_KEY", "", "Official Pexels video/photo API"),
    ("pixabay", "Pixabay", "stock", "official_api", "https://pixabay.com/api", "PIXABAY_API_KEY", "", "Official Pixabay video/audio API"),
    ("freesound", "Freesound", "stock", "official_api", "https://freesound.org/apiv2", "FREESOUND_API_KEY", "", "Official Freesound API; filter CC0 for commercial use"),
)
KNOWN_CLOUD_PLATFORMS: dict[str, CloudPlatformProfile] = {
    pid: CloudPlatformProfile(
        id=pid, name=name, category=cat, integration_mode=mode, default_base_url=url, api_key_env=env,
        supports_t2v="v" in flags, supports_i2v="i" in flags, supports_t2i=("t" in flags or flags == "vii"), tos_note=tos,
    )
    for pid, name, cat, mode, url, env, flags, tos in _PLATFORM_ROWS
}


def list_known_platforms(category: str | None = None) -> list[dict[str, Any]]:
    """Return privacy-safe status of all built-in cloud/web platform profiles (whether API key env is set)."""
    return [
        {
            "id": p.id, "name": p.name, "category": p.category, "integration_mode": p.integration_mode,
            "api_key_env": p.api_key_env or None, "api_key_env_set": bool(p.api_key_env and os.environ.get(p.api_key_env, "").strip()),
            "supports_t2v": p.supports_t2v, "supports_i2v": p.supports_i2v, "supports_t2i": p.supports_t2i,
            "commercial_class": p.commercial_use, "tos_note": p.tos_note,
        }
        for p in KNOWN_CLOUD_PLATFORMS.values()
        if not category or p.category == category
    ]


def _scan_raw_for_secrets(obj: Any, path: str = "providers.yaml") -> None:
    """Recursively reject inline secret keys, custom headers, and secret-like literal values."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).strip().lower() in FORBIDDEN_KEY_NAMES:
                raise ValueError(f"{path}.{k}: inline secrets or custom headers are forbidden; use api_key_env instead")
            _scan_raw_for_secrets(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, item in enumerate(obj):
            _scan_raw_for_secrets(item, f"{path}[{i}]")
    elif isinstance(obj, str) and SECRET_VALUE_RX.search(obj):
        raise ValueError(f"{path}: literal credential/token prefix detected; store keys in environment variables only")


def validate_safe_url(
    raw_url: str,
    field_name: str = "base_url",
    *,
    allow_query: bool = False,
    allow_loopback: bool = True,
    block_local_gpu: bool = False,
    error_cls: type[Exception] = ValueError,
) -> tuple[str, bool]:
    """Validate HTTPS or loopback URL with SSRF/IP checks and zero embedded userinfo/fragments. Returns (clean_url, is_loopback)."""
    url = raw_url.strip()
    if not url:
        raise error_cls(f"{field_name} cannot be empty")
    u = urllib.parse.urlsplit(url)
    if u.username or u.password:
        raise error_cls(f"{field_name}: embedded userinfo credentials are forbidden")
    if u.fragment or (not allow_query and u.query):
        raise error_cls(f"{field_name}: query parameters and fragments are forbidden (avoid leaking tokens in URLs)")
    host = (u.hostname or "").lower()
    if not host:
        raise error_cls(f"{field_name}: missing host")
    try:
        ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        try:
            validate_ip(host, allow_local=is_local_host(host))
        except SSRFError as e:
            raise error_cls(f"{field_name}: {e}") from None
    loopback = is_local_host(host)
    local = loopback or is_local(url)
    if local:
        if block_local_gpu and local_gpu_disabled():
            raise error_cls(f"{field_name} points to localhost while local GPU is disabled (--no-local-gpu)")
        if not allow_loopback:
            raise error_cls(f"{field_name} points to localhost; pass allow_loopback=True for local tunnel testing")
        if not loopback:
            raise error_cls(f"{field_name}: non-loopback local/private address is forbidden")
        if u.scheme not in ("http", "https"):
            raise error_cls(f"{field_name}: unsupported scheme {u.scheme!r}; use https:// or localhost")
        return url.rstrip("/"), True
    if u.scheme != "https":
        raise error_cls(f"{field_name}: non-local endpoints must use https://")
    return url.rstrip("/"), False


def _validate_safe_url(raw_url: str, field_name: str = "base_url") -> tuple[str, bool]:
    return validate_safe_url(raw_url, field_name, allow_query=False, allow_loopback=True, block_local_gpu=False, error_cls=ValueError)


class ProviderEntry(Strict):
    id: str = Field(pattern=SAFE_ID)
    category: ProviderCategory
    base_url: str = Field(min_length=8)
    api_key_env: str = ""
    accelerator: AcceleratorKind = "auto"
    commercial_use: CommercialClass = "unknown"
    health_path: str = ""
    model: str = ""
    enabled: bool = True

    @model_validator(mode="after")
    def _check(self):
        clean, loopback = _validate_safe_url(self.base_url, f"provider {self.id}.base_url")
        object.__setattr__(self, "base_url", clean)
        if self.api_key_env and not API_KEY_ENV_RX.match(self.api_key_env):
            raise ValueError(
                f"provider {self.id}.api_key_env {self.api_key_env!r} is outside the allowed env prefix list "
                "(REELFORGE_*, FAL_KEY, PEXELS_API_KEY, PIXABAY_API_KEY)"
            )
        if self.health_path and (any(ch in self.health_path for ch in (" ", "\t", "\r", "\n", "#", "?")) or "://" in self.health_path or ".." in self.health_path):
            raise ValueError(f"provider {self.id}.health_path must be a clean relative path without whitespace, fragments, or query strings")
        if loopback and self.accelerator == "cpu":
            if self.category not in CPU_EXEMPT_CATEGORIES:
                raise ValueError(
                    f"provider {self.id}: category {self.category!r} cannot claim accelerator='cpu' on loopback "
                    f"(only {sorted(CPU_EXEMPT_CATEGORIES)} may claim CPU exemption)"
                )
            if not self.health_path.strip():
                raise ValueError(f"provider {self.id}: loopback accelerator='cpu' requires an explicit health_path for pre-flight GPU verification")
        return self

    @property
    def is_loopback(self) -> bool:
        return is_local(self.base_url) or is_local_host((urllib.parse.urlsplit(self.base_url).hostname or "").lower())

    @property
    def host_class(self) -> Literal["loopback", "remote_https"]:
        return "loopback" if self.is_loopback else "remote_https"

    def api_key(self) -> str:
        """Return token only for HTTPS endpoints (never sent over plain HTTP)."""
        return os.environ.get(self.api_key_env, "").strip() if self.api_key_env and self.base_url.startswith("https://") else ""

    def blocked_by_local_gpu_lock(self) -> bool:
        return bool(local_gpu_disabled() and self.is_loopback and not (self.category in CPU_EXEMPT_CATEGORIES and self.accelerator == "cpu"))

    def safe_summary(self) -> dict[str, Any]:
        """Privacy-safe representation for doctor / MCP (never exposes raw private URL or token)."""
        return {
            "id": self.id, "category": self.category, "host_class": self.host_class, "accelerator": self.accelerator,
            "commercial_class": self.commercial_use, "api_key_env": self.api_key_env or None,
            "api_key_env_set": bool(self.api_key_env and os.environ.get(self.api_key_env, "").strip()),
            "enabled": self.enabled, "blocked_by_local_gpu_lock": self.blocked_by_local_gpu_lock(),
        }


class ProviderRegistry(Strict):
    schema_version: Literal[1] = 1
    providers: tuple[ProviderEntry, ...] = ()

    @model_validator(mode="after")
    def _unique_ids(self):
        if len({p.id for p in self.providers}) != len(self.providers):
            raise ValueError("duplicate provider id in providers.yaml")
        return self

    def by_category(self, category: ProviderCategory) -> list[ProviderEntry]:
        return [p for p in self.providers if p.enabled and p.category == category]

    def get(self, provider_id: str) -> ProviderEntry | None:
        return next((p for p in self.providers if p.id == provider_id and p.enabled), None)


def providers_file() -> Path:
    """Resolve the authoritative providers.yaml path (never CWD or brief directory)."""
    if explicit := (env_get("PROVIDERS_FILE", "") or "").strip():
        return Path(explicit).expanduser().resolve()
    base = (env_get("STATE_DIR", "") or "").strip()
    return (Path(base).expanduser().resolve() if base else (Path.home() / ".reelforge")) / "providers.yaml"


def load_providers(path: Path | None = None) -> ProviderRegistry:
    """Load and validate providers.yaml with all 5 hard security locks."""
    target = Path(path).resolve() if path is not None else providers_file()
    if not target.is_file():
        return ProviderRegistry()
    raw = yaml.safe_load(target.read_text(encoding="utf-8"))
    if raw is None:
        return ProviderRegistry()
    if not isinstance(raw, dict):
        raise ValueError("providers.yaml root must be a YAML mapping")
    _scan_raw_for_secrets(raw)
    return ProviderRegistry.model_validate(raw)


def verify_endpoint_allowed(entry: ProviderEntry, *, timeout: float = 3.0) -> None:
    """Enforce --no-local-gpu lock and verify loopback accelerator='cpu' health does not report GPU/VRAM."""
    if entry.blocked_by_local_gpu_lock():
        raise BackendError(f"provider {entry.id}: blocked loopback endpoint while local GPU is disabled (--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)")
    if local_gpu_disabled() and entry.is_loopback and entry.accelerator == "cpu":
        if not entry.health_path.strip():
            raise BackendError(f"provider {entry.id}: loopback accelerator='cpu' requires health_path when local GPU is disabled")
        req = urllib.request.Request(entry.base_url + "/" + entry.health_path.lstrip("/"), headers={"Accept": "application/json"}, method="GET")
        try:
            with _open(req, timeout=timeout) as r:
                body = r.read(65536).decode("utf-8", "replace")
        except (urllib.error.URLError, OSError) as e:
            raise BackendError(f"provider {entry.id}: CPU health verification failed: {e}") from None
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            payload = {"raw": body}
        _assert_no_gpu_in_health(entry.id, payload)


_GPU_HARD_RX = re.compile(r"(?:cuda|rocm|vulkan|directml|tensorrt|dmlexecutionprovider|nvidia|geforce|\brtx\b|radeon)|(?:^|[^a-z0-9])(mps|dml)(?:[^a-z0-9]|$)")
_GPU_SOFT_RX = re.compile(r"(?:^|[^a-z0-9])(gpu|vram)(?:[^a-z0-9]|$)")
_GPU_NEGATED_RX = re.compile(r"(?:no[\s_-]+(?:gpu|vram)|(?:use_gpu|has_gpu|gpu|vram(?:_used|_total|_mb|_free)?)\s*[:=]\s*(?:false|0(?:\.0+)?|none|off|no)(?:\s|$|[,;}\]\"']))")
_GPU_TOKENS = ("cuda", "rocm", "vulkan", "mps", "directml", "dml", "tensorrt", "gpu")
_VRAM_KEYS = frozenset({"vram_total", "vram_total_mb", "vram_mb", "vram_used", "vram_free", "gpu_memory_mb", "gpu_count"})
_FLAG_KEYS = frozenset({"gpu", "use_gpu", "has_gpu", "cuda", "cuda_available"})
_NAME_KEYS = frozenset({"gpu_name", "gpu_model", "gpu_device", "cuda_device"})
_DEV_KEYS = frozenset({"device", "devices", "backend", "backends", "accelerator", "accelerators", "runtime", "provider", "providers", "execution_providers", "hardware"})


def _str_reports_gpu(text: str) -> bool:
    low = text.lower()
    return bool(_GPU_HARD_RX.search(low) or _GPU_SOFT_RX.search(_GPU_NEGATED_RX.sub(" ", low)))


def _assert_no_gpu_in_health(provider_id: str, payload: Any) -> None:
    """Reject any loopback health payload that reports GPU/VRAM backends under --no-local-gpu."""
    if isinstance(payload, dict):
        for k, v in payload.items():
            kl = str(k).lower()
            if kl in _VRAM_KEYS:
                try:
                    num = float(m.group(1)) if isinstance(v, str) and (m := re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)", v)) else float(v)
                    if num > 0:
                        raise BackendError(f"provider {provider_id}: loopback health reported {k}={v} while local GPU is disabled")
                except (TypeError, ValueError):
                    pass
            elif kl in _FLAG_KEYS and (
                v is True
                or (isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0)
                or (isinstance(v, str) and v.strip().lower() in ("true", "yes", "1", "on"))
            ):
                raise BackendError(f"provider {provider_id}: loopback health reported {k}={v!r} while local GPU is disabled")
            elif kl in _NAME_KEYS and isinstance(v, str) and v.strip() and v.strip().lower() not in ("none", "null", "false", "cpu", "n/a", "0"):
                raise BackendError(f"provider {provider_id}: loopback health reported {k}={v!r} while local GPU is disabled")
            elif kl in _DEV_KEYS:
                for item in (v if isinstance(v, (list, tuple)) else (v,)):
                    if isinstance(item, str) and (any(tok in item.lower() for tok in _GPU_TOKENS) or _str_reports_gpu(item)):
                        raise BackendError(f"provider {provider_id}: loopback health reported {k}={item!r} while local GPU is disabled")
            _assert_no_gpu_in_health(provider_id, v)
    elif isinstance(payload, (list, tuple)):
        for item in payload:
            _assert_no_gpu_in_health(provider_id, item)
    elif isinstance(payload, str) and _str_reports_gpu(payload):
        raise BackendError(f"provider {provider_id}: loopback health reported GPU backend while local GPU is disabled")


def _safe_error(e: Exception) -> str:
    """Sanitize load/validation errors so external providers.yaml raw values or paths never leak to doctor/MCP."""
    if isinstance(e, ValidationError):
        parts = [f"{'.'.join(map(str, err['loc'])) or 'providers.yaml'}: {err['msg']}" for err in e.errors(include_input=False, include_url=False)]
        return "; ".join(parts) or "providers.yaml validation failed"
    if isinstance(e, yaml.YAMLError):
        return "providers.yaml syntax error (invalid YAML)"
    if isinstance(e, OSError):
        return f"providers.yaml unreadable ({type(e).__name__})"
    return "providers.yaml rejected: invalid or unsafe configuration"


def capabilities_summary(path: Path | None = None) -> dict[str, Any]:
    """Return privacy-safe summary of configured providers and built-in cloud/web platform readiness."""
    target = Path(path).resolve() if path is not None else providers_file()
    known = list_known_platforms()
    base = {"known_platform_count": len(known), "ready_known_platforms": [p["id"] for p in known if p["api_key_env_set"]]}
    if not target.is_file():
        return {"configured": False, "count": 0, "providers": [], "errors": [], **base}
    try:
        reg = load_providers(target)
    except (ValidationError, ValueError, OSError, yaml.YAMLError) as e:
        return {"configured": True, "count": 0, "providers": [], "errors": [_safe_error(e)], **base}
    return {"configured": True, "count": len(reg.providers), "providers": [p.safe_summary() for p in reg.providers], "errors": [], **base}
