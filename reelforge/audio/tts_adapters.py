"""Pluggable open-source TTS and video-to-Foley HTTP adapters (Kokoro-FastAPI, Chatterbox, F5-TTS, Qwen3-TTS, CosyVoice 3, MMAudio, Talker-T2AV, HunyuanVideo-Foley).

Zero added runtime dependencies (stdlib urllib + wave). Enforces HTTPS/loopback SSRF defense via net_guard,
--no-local-gpu loopback locks, explicit consent_recorded=True for voice cloning, honest L1/L2/L3 provenance,
and automatic audio_realism_gate verification for video-to-Foley outputs.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Literal

from reelforge.backends._http_media import atomic_write_verified_media, post_media_json, validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.registry import model_license
from reelforge.media import sha256_file
from reelforge.net_guard import safe_opener
from reelforge.qa.audio_realism_gate import check_foley

from .tts import PROVIDERS, TTSProvider

MAX_AUDIO_BYTES = 128 * 1024 * 1024  # 128 MB safety cap
_open = safe_opener().open


def _safe_url(base_url: str, path: str, *, allow_local_gpu: bool = False) -> str:
    url, _ = validate_service_url(base_url, path, label="audio service", allow_local_gpu=allow_local_gpu)
    return url


def _post_audio(url: str, payload: dict[str, Any], *, token_env: str = "", timeout: float = 120.0) -> bytes:
    return post_media_json(
        url, payload, label="audio service", accept="audio/wav, application/octet-stream",
        token_env=token_env, timeout=timeout, max_bytes=MAX_AUDIO_BYTES, opener=_open,
    )


def _write_audio_receipt(name: str, rights: dict[str, str], raw: bytes, out: Path) -> dict[str, Any]:
    dest, _ = atomic_write_verified_media(raw, Path(out), label=name, max_bytes=MAX_AUDIO_BYTES, default_suffix=".wav")
    return {"provider": name, "path": str(dest), "sha256": sha256_file(dest), "rights": dict(rights)}


class _HTTPTTSClient:
    """Declarative base for HTTP TTS clients (Kokoro-FastAPI, Chatterbox, F5-TTS)."""

    name: str = ""
    env_url: str = ""
    env_key: str = ""
    endpoint_path: str = "/v1/tts"
    rights: dict[str, str] = {"commercial_use": "unknown"}

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get(self.env_url, "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def _call_audio(self, payload: dict[str, Any], out: Path) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError(f"set {self.env_url} for {self.name}")
        url = _safe_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)
        return _write_audio_receipt(self.name, self.rights, _post_audio(url, payload, token_env=self.env_key), out)


class KokoroFastAPIProvider(_HTTPTTSClient):
    """OpenAI-compatible Kokoro-FastAPI local/HTTPS TTS adapter."""
    name, env_url, env_key, endpoint_path = "kokoro_fastapi", "REELFORGE_KOKORO_API_URL", "REELFORGE_KOKORO_API_KEY", "/v1/audio/speech"
    rights = {"commercial_use": "unknown", "caveat": "check Kokoro model & voice pack licence"}

    def __init__(self, base_url: str | None = None, *, default_voice: str = "af_heart", allow_local_gpu: bool = False):
        super().__init__(base_url, allow_local_gpu=allow_local_gpu)
        self.default_voice = default_voice

    def speak(self, text: str, out: Path, voice: str = "", speed: float = 1.0) -> dict[str, Any]:
        return self._call_audio(
            {"model": "kokoro", "input": text, "voice": voice or self.default_voice, "speed": float(speed), "response_format": "wav"},
            out,
        )


class ChatterboxTTSProvider(_HTTPTTSClient):
    """Chatterbox open-source expressive TTS HTTP adapter (Resemble AI MIT)."""
    name, env_url, env_key, endpoint_path = "chatterbox", "REELFORGE_CHATTERBOX_URL", "REELFORGE_CHATTERBOX_KEY", "/v1/tts"
    rights = {"commercial_use": "unknown", "caveat": "Chatterbox code is MIT; verify voice reference consent"}

    def speak(
        self, text: str, out: Path, voice: str = "", speed: float = 1.0, *,
        exaggeration: float = 0.5, ref_audio: Path | None = None, consent_recorded: bool = False,
        voice_instruction: str = "",
    ) -> dict[str, Any]:
        if ref_audio is not None and not consent_recorded:
            raise BackendError("voice cloning requires explicit consent_recorded=True")
        payload: dict[str, Any] = {"text": text, "voice": voice, "speed": float(speed), "exaggeration": float(exaggeration)}
        if voice_instruction.strip():
            payload["voice_instruction"] = voice_instruction.strip()
        if ref_audio is not None:
            payload["ref_audio_b64"] = base64.b64encode(Path(ref_audio).read_bytes()).decode("ascii")
        return self._call_audio(payload, out)


class F5TTSProvider(_HTTPTTSClient):
    """F5-TTS zero-shot multilingual (Mandarin + English) HTTP adapter (default weights CC BY-NC 4.0)."""
    name, env_url, env_key, endpoint_path = "f5_tts", "REELFORGE_F5TTS_URL", "REELFORGE_F5TTS_KEY", "/v1/synthesize"
    rights = {
        "commercial_use": "forbidden",
        "license_id": "CC-BY-NC-4.0-weights",
        "caveat": "Default F5-TTS pretrained weights are CC BY-NC 4.0 (non-commercial) and require speaker consent",
    }

    def speak(self, text: str, out: Path, *, ref_audio: Path, ref_text: str, consent_recorded: bool = False, speed: float = 1.0) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_F5TTS_URL for f5_tts")
        if not consent_recorded:
            raise BackendError("F5-TTS voice cloning requires explicit consent_recorded=True before sending reference audio")
        if not ref_text.strip():
            raise BackendError("F5-TTS requires ref_text matching ref_audio")
        return self._call_audio({
            "gen_text": text,
            "ref_text": ref_text,
            "ref_audio_b64": base64.b64encode(Path(ref_audio).read_bytes()).decode("ascii"),
            "speed": float(speed),
        }, out)


class _ClientBackedTTSAdapter(TTSProvider):
    """Shared TTSProvider adapter delegating URL validation & synthesis to an _HTTPTTSClient."""

    client: _HTTPTTSClient

    def _url_errors(self) -> list[str]:
        if not self.client.base_url:
            return [f"set {self.client.env_url} for {self.client.name}"]
        try:
            _safe_url(self.client.base_url, self.client.endpoint_path, allow_local_gpu=self.client.allow_local_gpu)
        except BackendError as e:
            return [str(e)]
        return []


class KokoroFastAPITTSAdapter(_ClientBackedTTSAdapter):
    """TTSProvider wrapper around KokoroFastAPIProvider for tts.PROVIDERS['kokoro_fastapi']."""
    name = KokoroFastAPIProvider.name
    rights = dict(KokoroFastAPIProvider.rights)

    def __init__(self, base_url: str | None = None, *, default_voice: str = "af_heart", allow_local_gpu: bool = False):
        self.client = KokoroFastAPIProvider(base_url, default_voice=default_voice, allow_local_gpu=allow_local_gpu)

    def key(self) -> object:
        return {"base_url": self.client.base_url, "default_voice": self.client.default_voice}

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        return self._url_errors()

    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        self.client.speak(text, out, voice=voice, speed=speed)
        return out


class ChatterboxTTSAdapter(_ClientBackedTTSAdapter):
    """TTSProvider wrapper around ChatterboxTTSProvider for tts.PROVIDERS['chatterbox']."""
    name = ChatterboxTTSProvider.name
    rights = dict(ChatterboxTTSProvider.rights)

    def __init__(
        self, base_url: str | None = None, *, exaggeration: float = 0.5, ref_audio: Path | str | None = None,
        consent_recorded: bool = False, allow_local_gpu: bool = False,
    ):
        self.client = ChatterboxTTSProvider(base_url, allow_local_gpu=allow_local_gpu)
        self.exaggeration = float(exaggeration)
        self.ref_audio = Path(ref_audio) if ref_audio is not None else None
        self.consent_recorded = bool(consent_recorded)
        self._active_instruction = ""

    def key(self) -> object:
        return {
            "base_url": self.client.base_url,
            "exaggeration": self.exaggeration,
            "ref_audio": sha256_file(self.ref_audio) if self.ref_audio and self.ref_audio.is_file() else "",
        }

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        out = self._url_errors()
        if self.ref_audio is not None:
            if not self.consent_recorded:
                out.append("voice cloning requires explicit consent_recorded=True")
            if not self.ref_audio.is_file():
                out.append(f"missing ref_audio {self.ref_audio.name}")
        return out

    def speak_instruct(self, text: str, out: Path, voice: str, speed: float, voice_instruction: str) -> Path:
        self._active_instruction = voice_instruction
        try:
            return self.speak(text, out, voice, speed)
        finally:
            self._active_instruction = ""

    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        self.client.speak(
            text, out, voice=voice, speed=speed, exaggeration=self.exaggeration,
            ref_audio=self.ref_audio, consent_recorded=self.consent_recorded,
            voice_instruction=self._active_instruction,
        )
        return out


class F5TTSAdapter(_ClientBackedTTSAdapter):
    """TTSProvider wrapper around F5TTSProvider for tts.PROVIDERS['f5_tts']. Enforces explicit consent_recorded=True."""
    name = F5TTSProvider.name
    rights = dict(F5TTSProvider.rights)

    def __init__(
        self, base_url: str | None = None, *, ref_audio: Path | str | None = None, ref_text: str | None = None,
        consent_recorded: bool = False, allow_local_gpu: bool = False,
    ):
        self.client = F5TTSProvider(base_url, allow_local_gpu=allow_local_gpu)
        ref_env = os.environ.get("REELFORGE_F5TTS_REF_AUDIO", "").strip()
        self.ref_audio = Path(ref_audio) if ref_audio is not None else (Path(ref_env) if ref_env else None)
        self.ref_text = (ref_text if ref_text is not None else os.environ.get("REELFORGE_F5TTS_REF_TEXT", "")).strip()
        self.consent_recorded = bool(consent_recorded)

    def key(self) -> object:
        return {
            "base_url": self.client.base_url,
            "ref_audio": sha256_file(self.ref_audio) if self.ref_audio and self.ref_audio.is_file() else "",
            "ref_text": self.ref_text,
        }

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        out = self._url_errors()
        if not self.consent_recorded:
            out.append("F5-TTS voice cloning requires explicit consent_recorded=True before sending reference audio")
        if self.ref_audio is None:
            out.append("F5-TTS requires ref_audio")
        elif not self.ref_audio.is_file():
            out.append(f"missing ref_audio {self.ref_audio.name}")
        if not self.ref_text:
            out.append("F5-TTS requires ref_text matching ref_audio")
        return out

    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        if self.ref_audio is None:
            raise BackendError("F5-TTS requires ref_audio")
        self.client.speak(text, out, ref_audio=self.ref_audio, ref_text=self.ref_text, consent_recorded=self.consent_recorded, speed=speed)
        return out


class _InstructTTSAdapter(TTSProvider):
    """Shared base for expressive instruction-driven HTTP TTS adapters (Qwen3-TTS, CosyVoice 3)."""

    name: str = ""
    env_url: str = ""
    env_key: str = ""
    endpoint_path: str = "/v1/tts"
    display_name: str = ""
    clone_caveat: str = ""
    rights: dict[str, str] = {}

    def __init__(
        self,
        base_url: str | None = None,
        *,
        mode: Literal["voice_design", "clone"] = "voice_design",
        voice_instruction: str = "clear warm studio narrator, steady documentary pacing",
        ref_audio: Path | str | None = None,
        consent_recorded: bool = False,
        allow_local_gpu: bool = False,
    ):
        self.base_url = (base_url or os.environ.get(self.env_url, "")).strip()
        self.mode = mode
        self.voice_instruction = voice_instruction.strip()
        self.ref_audio = Path(ref_audio) if ref_audio is not None else None
        self.consent_recorded = bool(consent_recorded)
        self.allow_local_gpu = bool(allow_local_gpu)
        self.rights = dict(type(self).rights)
        if self.mode == "clone" and self.clone_caveat:
            self.rights["caveat"] = self.clone_caveat
        self._override_instruction = ""

    def key(self) -> object:
        return {
            "base_url": self.base_url,
            "mode": self.mode,
            "voice_instruction": self.voice_instruction,
            "ref_audio": sha256_file(self.ref_audio) if self.ref_audio and self.ref_audio.is_file() else "",
        }

    def errors(self, voice: str = "", speed: float = 1.0) -> list[str]:
        out: list[str] = []
        if self.mode not in ("voice_design", "clone"):
            out.append(f"{self.display_name} invalid mode {self.mode!r}; choose 'voice_design' or 'clone'")
        if not self.base_url:
            out.append(f"set {self.env_url} for {self.name}")
        else:
            try:
                _safe_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)
            except BackendError as e:
                out.append(str(e))
        if self.mode == "clone" or self.ref_audio is not None:
            if not self.consent_recorded:
                out.append(f"{self.display_name} voice cloning / ref_audio requires explicit consent_recorded=True")
            if self.ref_audio is None or not self.ref_audio.is_file():
                out.append(f"{self.display_name} mode='clone' requires an existing ref_audio file")
        return out

    def speak_instruct(self, text: str, out: Path, voice: str, speed: float, voice_instruction: str) -> Path:
        self._override_instruction = voice_instruction.strip()
        try:
            return self.speak(text, out, voice, speed)
        finally:
            self._override_instruction = ""

    def _make(self, text: str, out: Path, voice: str, speed: float) -> Path | None:
        url = _safe_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)
        payload: dict[str, Any] = {
            "text": text,
            "mode": self.mode,
            "voice": voice,
            "voice_instruction": self._override_instruction or self.voice_instruction,
            "speed": float(speed),
        }
        if self.mode == "clone" and self.ref_audio is not None:
            payload["ref_audio_b64"] = base64.b64encode(self.ref_audio.read_bytes()).decode("ascii")
        raw = _post_audio(url, payload, token_env=self.env_key)
        dest, _ = atomic_write_verified_media(raw, Path(out), label=self.name, max_bytes=MAX_AUDIO_BYTES, default_suffix=".wav")
        return dest


class Qwen3TTSAdapter(_InstructTTSAdapter):
    """Qwen3-TTS commercial-safe Apache-2.0 HTTP adapter (v5.0 L1 replacement for CC BY-NC F5-TTS)."""
    name, display_name = "qwen3_tts", "Qwen3-TTS"
    env_url, env_key, endpoint_path = "REELFORGE_QWEN3_TTS_URL", "REELFORGE_QWEN3_TTS_KEY", "/v1/qwen3_tts"
    clone_caveat = "Qwen3-TTS Apache-2.0 clone; likeness_and_voice_consent_recorded"
    rights = {
        "commercial_use": model_license("qwen3_tts").commercial_use,
        "license_id": model_license("qwen3_tts").license_id,
        "caveat": "Qwen3-TTS Apache-2.0; voice_design is L1 commercial-safe, clone requires consent_recorded=True",
    }


class CosyVoice3TTSAdapter(_InstructTTSAdapter):
    """CosyVoice 3 open-source expressive/cross-lingual HTTP TTS adapter (Apache-2.0, supports breath/laughter/style instructions)."""
    name, display_name = "cosyvoice3", "CosyVoice-3"
    env_url, env_key, endpoint_path = "REELFORGE_COSYVOICE3_URL", "REELFORGE_COSYVOICE3_KEY", "/v1/cosyvoice3"
    clone_caveat = "CosyVoice 3 Apache-2.0 zero-shot clone; likeness_and_voice_consent_recorded"
    rights = {
        "commercial_use": "allowed",
        "license_id": "Apache-2.0",
        "caveat": "CosyVoice 3 Apache-2.0; voice_design is L1 commercial-safe, clone requires consent_recorded=True",
    }


class _HTTPFoleyAdapter:
    """Shared base for video-to-Foley HTTP adapters with automatic audio_realism_gate verification."""

    name: str = ""
    env_url: str = ""
    env_key: str = ""
    endpoint_path: str = "/v1/foley"
    default_negative: str = "speech, music, clipping distortion"
    rights: dict[str, str] = {"commercial_use": "unknown"}

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get(self.env_url, "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def synthesize_foley(
        self, video: Path, prompt: str, material: str, out: Path, *,
        negative_prompt: str | None = None, bgm_rms_dbfs: float | None = None,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError(f"set {self.env_url} for {self.name}")
        url = _safe_url(self.base_url, self.endpoint_path, allow_local_gpu=self.allow_local_gpu)
        raw = _post_audio(url, {
            "video_name": Path(video).name,
            "video_sha256": sha256_file(video),
            "prompt": prompt,
            "negative_prompt": self.default_negative if negative_prompt is None else negative_prompt,
            "material": material,
        }, token_env=self.env_key)
        dest, _ = atomic_write_verified_media(raw, Path(out), label=self.name, max_bytes=MAX_AUDIO_BYTES, default_suffix=".wav")
        realism = check_foley(material, stem=dest, source_name=prompt, bgm_rms_dbfs=bgm_rms_dbfs)
        return {"provider": self.name, "path": str(dest), "sha256": sha256_file(dest), "rights": dict(self.rights), "realism_gate": realism}


class MMAudioFoleyAdapter(_HTTPFoleyAdapter):
    """MMAudio (video-to-Foley) HTTP adapter (weights CC BY-NC 4.0 -> hard-locked commercial_use='forbidden')."""
    name, env_url, env_key, endpoint_path = "mmaudio", "REELFORGE_MMAUDIO_URL", "REELFORGE_MMAUDIO_KEY", "/v1/foley"
    default_negative = "plastic wrapper, loud crunch, music, speech"
    rights = {
        "commercial_use": "forbidden",
        "license_id": "CC-BY-NC-4.0-weights",
        "caveat": "MMAudio code is MIT, but official pretrained weights are CC BY-NC 4.0 (non-commercial)",
    }


class TalkerT2AVAdapter(_HTTPFoleyAdapter):
    """Talker-T2AV commercial-safe Apache-2.0 video-to-Foley HTTP adapter."""
    name, env_url, env_key, endpoint_path = "talker_t2av", "REELFORGE_TALKER_T2AV_URL", "REELFORGE_TALKER_T2AV_KEY", "/v1/t2av/foley"
    rights = {
        "commercial_use": model_license("talker_t2av").commercial_use,
        "license_id": model_license("talker_t2av").license_id,
        "caveat": "Talker-T2AV Apache-2.0 commercial-safe video-aligned Foley/SFX",
    }


class HunyuanVideoFoleyAdapter(_HTTPFoleyAdapter):
    """HunyuanVideo-Foley HTTP worker adapter (Tencent Hunyuan Community License -> L2 conditional)."""
    name, env_url, env_key, endpoint_path = "hunyuan_foley", "REELFORGE_HUNYUAN_FOLEY_URL", "REELFORGE_HUNYUAN_FOLEY_KEY", "/v1/hunyuan/foley"
    rights = {
        "commercial_use": model_license("hunyuan_foley").commercial_use,
        "license_id": model_license("hunyuan_foley").license_id,
        "caveat": model_license("hunyuan_foley").note,
    }


PROVIDERS.update({
    KokoroFastAPITTSAdapter.name: KokoroFastAPITTSAdapter,
    ChatterboxTTSAdapter.name: ChatterboxTTSAdapter,
    F5TTSAdapter.name: F5TTSAdapter,
    Qwen3TTSAdapter.name: Qwen3TTSAdapter,
    CosyVoice3TTSAdapter.name: CosyVoice3TTSAdapter,
})
