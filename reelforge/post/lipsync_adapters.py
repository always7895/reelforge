"""Audio-driven talking-head & lip-sync HTTP adapters (EchoMimic, InfiniteTalk, LivePortrait+YuNet).

Enforces mandatory biometric consent_recorded=True, L1/L3 detector licensing (InsightFace hard-locked L3),
net_guard SSRF defense, --no-local-gpu loopback locks, and optional lip_sync_gate verification.
"""
from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Any, Literal

from reelforge.backends._http_media import atomic_write_verified_media, post_media_json, validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.registry import liveportrait_license, model_license
from reelforge.media import sha256_file
from reelforge.qa import lip_sync_gate

MAX_VIDEO_BYTES = 512 * 1024 * 1024
DetectorKind = Literal["yunet", "mediapipe", "insightface"]


class _BaseLipSyncAdapter:
    name: str = ""
    env_url: str = ""
    env_key: str = ""
    endpoint_path: str = "/v1/lipsync"

    def __init__(self, base_url: str | None = None, *, allow_local_gpu: bool = False):
        self.base_url = (base_url or os.environ.get(self.env_url, "")).strip()
        self.allow_local_gpu = bool(allow_local_gpu)

    def _rights(self, detector: DetectorKind = "yunet") -> dict[str, str]:
        lic = liveportrait_license(detector) if (detector == "insightface" or self.name == "liveportrait") else model_license(self.name)
        return {"commercial_use": lic.commercial_use, "license_id": lic.license_id, "caveat": f"{lic.note}; likeness_and_voice_consent_recorded"}

    def animate(
        self, face_or_video: Path, audio: Path, out: Path, *, consent_recorded: bool = False,
        detector: DetectorKind = "yunet", fps: int = 24, max_lag_ms: float = 45.0, run_qa: bool = True,
    ) -> dict[str, Any]:
        if not consent_recorded:
            raise BackendError(f"{self.name}: face/likeness lip-sync requires explicit consent_recorded=True (applies to commercial and noncommercial)")
        if not self.base_url:
            raise BackendError(f"set {self.env_url} for {self.name}")
        face_p, audio_p = Path(face_or_video), Path(audio)
        if not face_p.is_file():
            raise FileNotFoundError(f"missing face/source media {face_p.name}")
        if not audio_p.is_file():
            raise FileNotFoundError(f"missing driving audio {audio_p.name}")
        url, _ = validate_service_url(self.base_url, self.endpoint_path, label="lipsync adapter", allow_local_gpu=self.allow_local_gpu)
        raw = post_media_json(
            url,
            {
                "model": self.name, "detector": detector, "fps": int(fps),
                "face_name": face_p.name, "face_b64": base64.b64encode(face_p.read_bytes()).decode("ascii"),
                "audio_name": audio_p.name, "audio_b64": base64.b64encode(audio_p.read_bytes()).decode("ascii"),
            },
            label="lipsync service", accept="video/mp4, application/octet-stream",
            token_env=self.env_key, timeout=600.0, max_bytes=MAX_VIDEO_BYTES,
        )
        dest, _ = atomic_write_verified_media(raw, Path(out), label=self.name, max_bytes=MAX_VIDEO_BYTES, default_suffix=".mp4")
        qa = lip_sync_gate.run_gate(dest, max_lag_ms=max_lag_ms) if run_qa else {"verdict": "SKIPPED"}
        return {
            "provider": self.name, "detector": detector, "path": str(dest), "sha256": sha256_file(dest),
            "consent_recorded": True, "rights": self._rights(detector), "lip_sync_gate": qa,
        }


class EchoMimicAdapter(_BaseLipSyncAdapter):
    name, env_url, env_key = "echomimic", "REELFORGE_ECHOMIMIC_URL", "REELFORGE_ECHOMIMIC_KEY"


class InfiniteTalkAdapter(_BaseLipSyncAdapter):
    name, env_url, env_key = "infinitetalk", "REELFORGE_INFINITETALK_URL", "REELFORGE_INFINITETALK_KEY"


class LivePortraitAdapter(_BaseLipSyncAdapter):
    name, env_url, env_key = "liveportrait", "REELFORGE_LIVEPORTRAIT_URL", "REELFORGE_LIVEPORTRAIT_KEY"
