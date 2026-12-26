"""Stage 3.5 Per-Shot Super-Resolution & Optical-Flow VFI Enhancers (M3 / v4.0.0).

Runs per-shot BEFORE fit()/assemble() and caption drawing, conserving target_frames & target_fps via conform().
All built-in open-source enhancers are L1 commercial-safe (SeedVR2 Apache-2.0, RealESRGAN BSD-3-Clause, PracticalRIFE MIT).
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from reelforge.backends._http_media import HTTPVideoWorkerBase, atomic_write_verified_media, validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.registry import model_license
from reelforge.media import conform, is_media, probe, sha256_file

MAX_ENHANCE_BYTES = 512 * 1024 * 1024


def _validate_safe_url(endpoint: str, label: str = "enhance") -> tuple[str, bool]:
    return validate_service_url(endpoint, label=label)


def _write_verified_video(data: bytes, dest: Path) -> Path:
    out, _ = atomic_write_verified_media(data, dest, label="enhance", max_bytes=MAX_ENHANCE_BYTES, default_suffix=".mp4")
    return out


class _HTTPEnhanceAdapter(HTTPVideoWorkerBase):
    """Base HTTP worker adapter for Stage 3.5 per-shot upscaling or frame interpolation."""

    provider_id: str = "enhance"
    model_key: str = "unknown"
    route_path: str = "/v1/enhance"
    max_bytes = MAX_ENHANCE_BYTES

    def rights(self) -> dict[str, str]:
        lic = model_license(self.model_key)
        return {"tier": lic.tier, "commercial_use": lic.commercial_use, "license_id": lic.license_id, "caveat": lic.note}

    def _post_clip(self, source: Path, dest: Path, params: dict[str, Any], *, require_same_frames: bool = False) -> dict[str, Any]:
        src, src_sha, video_b64 = self._read_video_b64(source)
        src_info = probe(src)
        raw = self._post_video_payload(
            {**params, "provider": self.provider_id, "source_sha256": src_sha, "video_base64": video_b64},
            json_b64_keys=("video_base64", "output_base64"),
        )
        out = _write_verified_video(raw, dest)
        info = probe(out)
        if require_same_frames and int(info["frames"]) < int(src_info["frames"]):
            out.unlink(missing_ok=True)
            raise BackendError(
                f"{self.provider_id}: upscaled clip dropped frames (got {info['frames']}, source had {src_info['frames']})"
            )
        return {
            "provider": self.provider_id, "path": str(out), "sha256": sha256_file(out),
            "width": int(info["width"]), "height": int(info["height"]), "fps": info["fps"],
            "frames": int(info["frames"]), "rights": self.rights(), "status": "HOLD",
        }


class _HTTPScaleAdapter(_HTTPEnhanceAdapter):
    def upscale(self, source: Path, dest: Path, *, scale: int = 2) -> dict[str, Any]:
        if scale not in (1, 2, 4):
            raise ValueError(f"{self.provider_id}: unsupported scale {scale!r}, choose 1, 2 or 4")
        return self._post_clip(source, dest, {"scale": scale}, require_same_frames=True)


class SeedVR2UpscaleAdapter(_HTTPScaleAdapter):
    """L1 Apache-2.0 temporal-consistent diffusion video super-resolution adapter."""
    provider_id, model_key, route_path = "seedvr2", "seedvr2", "/v1/upscale/seedvr2"


class RealESRGANUpscaleAdapter(_HTTPScaleAdapter):
    """L1 BSD-3-Clause fast per-frame super-resolution adapter."""
    provider_id, model_key, route_path = "realesrgan", "realesrgan", "/v1/upscale/realesrgan"


class PracticalRIFEAdapter(_HTTPEnhanceAdapter):
    """L1 MIT per-shot optical-flow frame interpolation adapter (runs strictly inside shot boundaries)."""
    provider_id, model_key, route_path = "practical_rife", "practical_rife", "/v1/vfi/practical-rife"

    def interpolate(self, source: Path, dest: Path, *, target_fps: int) -> dict[str, Any]:
        if not (24 <= target_fps <= 60):
            raise ValueError(f"practical_rife: target_fps must be within [24, 60], got {target_fps}")
        return self._post_clip(source, dest, {"target_fps": target_fps})


def enhance_shot_clip(
    source: Path, dest: Path, *, target_width: int, target_height: int, target_fps: int, target_frames: int,
    scale: int = 1, vfi_fps: int | None = None,
    upscale_adapter: SeedVR2UpscaleAdapter | RealESRGANUpscaleAdapter | None = None,
    vfi_adapter: PracticalRIFEAdapter | None = None,
) -> dict[str, Any]:
    """Run Stage 3.5 per-shot upscale and/or VFI, then strictly conform to (width, height, fps, frames)."""
    if scale not in (1, 2, 4):
        raise ValueError(f"enhance_shot_clip: unsupported scale {scale!r}, choose 1, 2 or 4")
    if target_frames < 1:
        raise ValueError(f"enhance_shot_clip: target_frames must be >= 1, got {target_frames}")
    src, out = Path(source), Path(dest)
    if not src.is_file() or not is_media(src):
        raise BackendError(f"enhance_shot_clip: invalid source {src.name}")
    out.parent.mkdir(parents=True, exist_ok=True)
    current, steps, temps = src, [], []
    try:
        if upscale_adapter is not None and scale > 1:
            up_tmp = out.with_name(f"{out.stem}.up.{uuid.uuid4().hex[:6]}.mp4")
            temps.append(up_tmp)
            steps.append(upscale_adapter.upscale(current, up_tmp, scale=scale))
            current = up_tmp
        if vfi_adapter is not None and vfi_fps is not None:
            vfi_tmp = out.with_name(f"{out.stem}.vfi.{uuid.uuid4().hex[:6]}.mp4")
            temps.append(vfi_tmp)
            steps.append(vfi_adapter.interpolate(current, vfi_tmp, target_fps=vfi_fps))
            current = vfi_tmp
        part = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.part{out.suffix or '.mp4'}")
        temps.append(part)
        conform(current, part, target_width, target_height, target_fps, target_frames, in_s=0.0, hold=True)
        info = probe(part)
        if int(info["frames"]) != target_frames or info["fps"] != f"{target_fps}/1":
            raise BackendError(
                f"enhance_shot_clip: frame conservation broken (got {info['frames']}f @ {info['fps']}, "
                f"expected {target_frames}f @ {target_fps}/1)"
            )
        os.replace(part, out)
        return {
            "path": str(out), "sha256": sha256_file(out), "width": int(info["width"]), "height": int(info["height"]),
            "fps": info["fps"], "frames": int(info["frames"]), "steps": steps, "status": "HOLD",
        }
    finally:
        for t in temps:
            t.unlink(missing_ok=True)
