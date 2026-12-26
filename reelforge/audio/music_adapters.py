"""AI Music generation adapters (ACE-Step 1.5, DiffRhythm 2), ToS-safe Suno/Udio local ingest, and Demucs stem separation.

Zero added runtime dependencies (stdlib urllib + wave). Enforces L1/L2/L3 commercial license guarantees,
zero web scraping/cookie theft for Suno/Udio, net_guard SSRF defense, and --no-local-gpu loopback locks.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Literal

from reelforge.backends._http_media import atomic_write_verified_media, post_media_json, validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.registry import model_license
from reelforge.clip.beatsync import find_beats
from reelforge.media import audio_seconds, is_media, sha256_file
from reelforge.post.audio_master import prepare_bed

MAX_MUSIC_BYTES = 256 * 1024 * 1024  # 256 MB cap
LicenseTier = Literal["unknown", "basic_free", "pro", "premier"]


def _safe_music_url(base_url: str, path: str, *, allow_local_gpu: bool = False) -> str:
    url, _ = validate_service_url(base_url, path, label="music adapter", allow_local_gpu=allow_local_gpu)
    return url


def _post_music(url: str, payload: dict[str, Any], *, token_env: str = "", timeout: float = 300.0) -> bytes:
    return post_media_json(
        url, payload, label="music service", accept="audio/wav, application/octet-stream",
        token_env=token_env, timeout=timeout, max_bytes=MAX_MUSIC_BYTES,
    )


def _write_verified_audio(out: Path, raw: bytes) -> Path:
    dest, _ = atomic_write_verified_media(raw, out, label="music service", max_bytes=MAX_MUSIC_BYTES, default_suffix=".wav")
    return dest


class _HTTPMusicGenAdapter:
    """Declarative base for open-source HTTP music generation adapters."""

    name: str = ""
    model_id: str = ""
    prompt_field: str = "prompt"
    env_url: str = ""
    env_key: str = ""
    max_seconds: float = 600.0
    rights: dict[str, str] = {}

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get(self.env_url, "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def generate(
        self, prompt: str, out: Path, *, seconds: float = 24.0, lyrics: str = "",
        instrumental: bool = True, seed: int = 42,
    ) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError(f"set {self.env_url} for {self.name}")
        if not prompt.strip():
            raise ValueError("music prompt cannot be empty")
        if not (4.0 <= seconds <= self.max_seconds):
            raise ValueError(f"seconds must be between 4 and {int(self.max_seconds)}")
        url = _safe_music_url(self.base_url, "/v1/music/generate", allow_local_gpu=self.allow_local_gpu)
        raw = _post_music(url, {
            "model": self.model_id,
            self.prompt_field: prompt.strip(),
            "lyrics": "" if instrumental else lyrics,
            "instrumental": bool(instrumental),
            "duration_s": float(seconds),
            "seed": int(seed),
            "format": "wav",
        }, token_env=self.env_key)
        dest = _write_verified_audio(Path(out), raw)
        return {
            "provider": self.name,
            "path": str(dest),
            "sha256": sha256_file(dest),
            "seconds": round(audio_seconds(dest), 3),
            "rights": dict(self.rights),
        }


class ACEStepMusicAdapter(_HTTPMusicGenAdapter):
    """ACE-Step 1.5 open-source music generation HTTP adapter (MIT, L1 Commercial-Safe)."""
    name, model_id, prompt_field = "ace_step_1_5", "ace-step-1.5", "prompt"
    env_url, env_key, max_seconds = "REELFORGE_ACESTEP_URL", "REELFORGE_ACESTEP_KEY", 600.0
    rights = {
        "commercial_use": model_license("ace_step_1_5").commercial_use,
        "license_id": model_license("ace_step_1_5").license_id,
        "caveat": "ACE-Step 1.5 MIT open-source weights",
    }


class DiffRhythmMusicAdapter(_HTTPMusicGenAdapter):
    """DiffRhythm 2 open-source music generation HTTP adapter (Apache-2.0, L1 Commercial-Safe)."""
    name, model_id, prompt_field = "diffrhythm_2", "diffrhythm-2", "style_prompt"
    env_url, env_key, max_seconds = "REELFORGE_DIFFRHYTHM_URL", "REELFORGE_DIFFRHYTHM_KEY", 285.0
    rights = {
        "commercial_use": model_license("diffrhythm_2").commercial_use,
        "license_id": model_license("diffrhythm_2").license_id,
        "caveat": "DiffRhythm 2 Apache-2.0 open-source weights",
    }


class DemucsStemAdapter:
    """Demucs vocal/instrumental stem separation HTTP adapter (L2 Conditional: MUSDB18-HQ weights caveat)."""
    name = "demucs_htdemucs"
    rights = {
        "commercial_use": model_license("demucs_htdemucs").commercial_use,
        "license_id": model_license("demucs_htdemucs").license_id,
        "caveat": model_license("demucs_htdemucs").note,
    }

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get("REELFORGE_DEMUCS_URL", "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def separate(self, source_audio: Path, out_dir: Path, *, stem: Literal["no_vocals", "vocals"] = "no_vocals") -> dict[str, Any]:
        if not self.base_url:
            raise BackendError("set REELFORGE_DEMUCS_URL for demucs_htdemucs")
        src = Path(source_audio)
        if not src.is_file():
            raise FileNotFoundError(f"missing source audio {src.name}")
        url = _safe_music_url(self.base_url, "/v1/stems/separate", allow_local_gpu=self.allow_local_gpu)
        raw = _post_music(
            url,
            {"model": "htdemucs", "stem": stem, "filename": src.name, "audio_b64": base64.b64encode(src.read_bytes()).decode("ascii")},
            token_env="REELFORGE_DEMUCS_KEY",
        )
        out_path = _write_verified_audio(Path(out_dir) / f"{src.stem}.{stem}.wav", raw)
        return {"provider": self.name, "stem": stem, "path": str(out_path), "sha256": sha256_file(out_path), "rights": dict(self.rights)}


def ingest_music_export(
    source_path: Path | str, out_wav: Path | str, *,
    platform: Literal["suno_ingest", "udio_ingest"] = "suno_ingest",
    license_tier: LicenseTier = "unknown", total_s: float | None = None,
    loop: bool = False, seamless_loop: bool = False, fade_out_s: float = 0.6,
) -> dict[str, Any]:
    """ToS-safe ingest of a user's locally exported Suno or Udio audio file (ZERO web scraping or cookie access)."""
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f"missing exported music file: {src.name}")
    if not is_media(src):
        raise ValueError(f"{src.name} is not a recognized audio/media file")

    src_sha = sha256_file(src)
    target_s = float(total_s) if total_s is not None else max(0.5, audio_seconds(src))
    bed_path = prepare_bed(src, out_wav, total_s=target_s, loop=loop, fade_out_s=fade_out_s, seamless_loop=seamless_loop)
    beats_info = find_beats(bed_path)
    tier_tag = "pro" if license_tier in ("pro", "premier") else "free"
    lic = model_license(f"{'udio' if platform == 'udio_ingest' else 'suno'}_{tier_tag}")
    return {
        "provider": platform,
        "source_name": src.name,
        "source_sha256": src_sha,
        "bed_path": str(bed_path),
        "bed_sha256": sha256_file(bed_path),
        "duration_s": round(target_s, 3),
        "license_tier": license_tier,
        "rights": {"commercial_use": lic.commercial_use, "license_id": lic.license_id, "caveat": lic.note},
        "beats": beats_info,
    }
