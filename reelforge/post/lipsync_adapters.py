"""Audio-driven talking-head & lip-sync unified adapters (EchoMimic, InfiniteTalk, LivePortrait+YuNet, ComfyUI 14B).

Enforces mandatory biometric consent_recorded=True, L1/L3 detector licensing (InsightFace hard-locked L3),
net_guard SSRF defense, --no-local-gpu loopback locks, 4n+1 audio padding with lossless 48 kHz + 16 kHz mono export,
and optional lip_sync_gate verification.
"""
from __future__ import annotations

import base64
import math
import os
import wave
from pathlib import Path
from typing import Any, Literal

import numpy as np

from reelforge.backends._http_media import atomic_write_verified_media, post_media_json, validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.registry import liveportrait_license, model_license
from reelforge.media import run, sha256_file, tool
from reelforge.qa import lip_sync_gate

MAX_VIDEO_BYTES = 512 * 1024 * 1024
AUDIO_RATE_48K = 48000
AUDIO_RATE_16K = 16000
MIN_HEAD_PAD_S = 0.20
MIN_TAIL_PAD_S = 0.24
DetectorKind = Literal["yunet", "mediapipe", "insightface"]


def _read_audio_48k_stereo(path: Path) -> np.ndarray:
    """Read any audio file into float32 stereo samples at 48 kHz in [-1, 1]."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"missing driving audio {p.name}")
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                sr, sw, ch = w.getframerate(), w.getsampwidth(), w.getnchannels()
                if sr == AUDIO_RATE_48K and sw == 2 and ch in (1, 2):
                    raw = w.readframes(w.getnframes())
                    x = np.frombuffer(raw, "<i2").reshape(-1, ch).astype(np.float32) / 32768.0
                    return np.repeat(x, 2, axis=1) if ch == 1 else x
        except (wave.Error, EOFError):
            pass
    raw = run([
        tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(p),
        "-map", "0:a:0", "-ac", "2", "-ar", str(AUDIO_RATE_48K), "-f", "f32le", "-",
    ]).stdout
    if not raw:
        raise ValueError(f"driving audio {p.name} decoded to 0 samples")
    return np.frombuffer(raw, "<f4").reshape(-1, 2).copy()


def _write_pcm16_wav(path: Path, samples: np.ndarray, sr: int) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    ch = 1 if arr.ndim == 1 else arr.shape[1]
    pcm = (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(ch)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(pcm.tobytes())
    return path


def _downsample_48k_to_16k_mono(stereo_48k: np.ndarray) -> np.ndarray:
    """Pure-NumPy anti-aliased 3x decimation from 48 kHz stereo to 16 kHz mono for wav2vec2."""
    mono = stereo_48k.mean(axis=1).astype(np.float64)
    if mono.size == 0:
        return np.zeros(0, dtype=np.float32)
    # 31-tap windowed-sinc low-pass filter with cutoff at 7.2 kHz (< 8 kHz Nyquist of 16 kHz)
    taps = 31
    mid = taps // 2
    n = np.arange(taps, dtype=np.float64) - mid
    fc = 7200.0 / AUDIO_RATE_48K
    h = 2.0 * fc * np.sinc(2.0 * fc * n) * np.hanning(taps)
    h /= h.sum()
    filtered = np.convolve(mono, h, mode="same")
    return filtered[::3].astype(np.float32)


def pad_audio_to_4n_plus_1(
    audio_wav: Path | str,
    out_48k_wav: Path | str,
    out_16k_wav: Path | str | None = None,
    *,
    fps: int = 25,
    head_pad_s: float = MIN_HEAD_PAD_S,
    tail_pad_s: float = MIN_TAIL_PAD_S,
    max_frames: int = 161,
) -> dict[str, Any]:
    """Pad lossless 48 kHz WAV with >=0.20s head and >=0.24s tail silence to exact 4n+1 video frames.

    Optionally exports a clean 16 kHz mono PCM16 WAV for wav2vec2 audio feature extraction.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    if head_pad_s < MIN_HEAD_PAD_S - 1e-9:
        raise ValueError(f"head_pad_s ({head_pad_s}) must be >= {MIN_HEAD_PAD_S:.2f}s to prevent opening mouth pop")
    if tail_pad_s < MIN_TAIL_PAD_S - 1e-9:
        raise ValueError(f"tail_pad_s ({tail_pad_s}) must be >= {MIN_TAIL_PAD_S:.2f}s to prevent closing cut-off")
    if max_frames < 5 or (max_frames - 1) % 4 != 0:
        raise ValueError(f"max_frames ({max_frames}) must be 4n+1 and >= 5")

    src_48k = _read_audio_48k_stereo(Path(audio_wav))
    src_s = len(src_48k) / AUDIO_RATE_48K
    min_total_s = src_s + float(head_pad_s) + float(tail_pad_s)
    raw_frames = max(5, int(math.ceil(min_total_s * fps)))
    rem = (raw_frames - 1) % 4
    target_frames = raw_frames if rem == 0 else raw_frames + (4 - rem)
    target_s = target_frames / float(fps)
    target_samples = int(round(target_s * AUDIO_RATE_48K))
    head_n = int(round(float(head_pad_s) * AUDIO_RATE_48K))
    tail_n = max(0, target_samples - head_n - len(src_48k))

    padded_48k = np.zeros((head_n + len(src_48k) + tail_n, 2), dtype=np.float32)
    padded_48k[head_n:head_n + len(src_48k)] = src_48k
    p48 = _write_pcm16_wav(Path(out_48k_wav), padded_48k, AUDIO_RATE_48K)

    p16: Path | None = None
    if out_16k_wav is not None:
        mono_16k = _downsample_48k_to_16k_mono(padded_48k)
        p16 = _write_pcm16_wav(Path(out_16k_wav), mono_16k, AUDIO_RATE_16K)

    exceeds = target_frames > max_frames
    warning = (
        f"num_frames={target_frames} exceeds max_frames={max_frames} (two-window budget); split dialogue or increase max_frames"
        if exceeds else ""
    )
    return {
        "source_duration_s": round(src_s, 6),
        "head_pad_s": round(head_n / AUDIO_RATE_48K, 6),
        "tail_pad_s": round(tail_n / AUDIO_RATE_48K, 6),
        "padded_duration_s": round(len(padded_48k) / AUDIO_RATE_48K, 6),
        "fps": int(fps),
        "num_frames": int(target_frames),
        "max_frames": int(max_frames),
        "exceeds_max_frames": exceeds,
        "warning": warning,
        "wav_48k": str(p48),
        "wav_16k_mono": str(p16) if p16 is not None else None,
        "wav_48k_sha256": sha256_file(p48),
    }


def require_biometric_consent(provider: str, consent_recorded: bool) -> None:
    """Shared biometric likeness/voice consent guard across HTTP and ComfyUI talking-portrait adapters."""
    if not consent_recorded:
        raise BackendError(f"{provider}: face/likeness lip-sync requires explicit consent_recorded=True (applies to commercial and noncommercial)")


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
        require_biometric_consent(self.name, consent_recorded)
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
