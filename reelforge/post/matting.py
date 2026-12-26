"""Foreground subject alpha-matte adapters (M3 / v4.0.0).

L1 Commercial-Safe default: SAM2BiRefNetMatteAdapter (SAM 2 Apache-2.0 + BiRefNet MIT).
Optional L3 non-commercial: MatAnyoneMatteAdapter (hard-locked commercial_use='forbidden').
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from reelforge.backends._http_media import HTTPVideoWorkerBase, atomic_write_verified_media, validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.registry import model_license
from reelforge.media import atomic_write_json, is_media, probe, sha256_file

MAX_MATTE_BYTES = 512 * 1024 * 1024


def _validate_safe_url(endpoint: str, label: str = "matting") -> tuple[str, bool]:
    return validate_service_url(endpoint, label=label)


def verify_matte(video_path: Path, matte_path: Path, *, fps: int | None = None) -> dict[str, Any]:
    """Verify that a foreground alpha matte video matches source clip frame rate and covers all frames."""
    vp, mp = Path(video_path), Path(matte_path)
    if not vp.is_file() or not is_media(vp):
        raise BackendError(f"matting: source video invalid or missing: {vp.name}")
    if not mp.is_file() or not is_media(mp):
        raise BackendError(f"matting: matte video invalid or missing: {mp.name}")
    vinfo, minfo = probe(vp), probe(mp)
    want_fps = f"{fps}/1" if fps is not None else vinfo["fps"]
    if minfo["fps"] != want_fps:
        raise BackendError(f"matting: matte fps {minfo['fps']} does not match expected {want_fps}")
    if int(minfo["frames"]) < int(vinfo["frames"]):
        raise BackendError(f"matting: matte has {minfo['frames']} frames, fewer than clip ({vinfo['frames']})")
    return {
        "frames": int(minfo["frames"]), "fps": minfo["fps"],
        "width": int(minfo["width"]), "height": int(minfo["height"]), "sha256": sha256_file(mp),
    }


def _write_verified_matte(data: bytes, video_path: Path, dest: Path, *, fps: int | None = None) -> dict[str, Any]:
    _, meta = atomic_write_verified_media(
        data, dest, label="matting", max_bytes=MAX_MATTE_BYTES, default_suffix=".mp4",
        verify_fn=lambda p: verify_matte(video_path, p, fps=fps),
    )
    return meta


class _HTTPMatteAdapter(HTTPVideoWorkerBase):
    """Base HTTP/Comfy adapter for foreground alpha-matte video generation."""

    provider_id: str = "matting"
    route_path: str = "/matte"
    max_bytes = MAX_MATTE_BYTES

    def __init__(self, endpoint: str, *, api_key_env: str = "", timeout_s: float = 180.0):
        super().__init__(endpoint, api_key_env=api_key_env, timeout_s=timeout_s)

    def _rights(self) -> dict[str, str]:
        raise NotImplementedError

    def extract_matte(
        self, video_path: Path, dest: Path, *, fps: int | None = None,
        subject_prompt: str = "foreground main subject", extra_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        vp, vid_sha, vid_b64 = self._read_video_b64(video_path)
        raw = self._post_video_payload(
            {**(extra_params or {}), "provider": self.provider_id, "subject_prompt": subject_prompt, "video_sha256": vid_sha, "video_base64": vid_b64},
            json_b64_keys=("matte_base64", "output_base64"),
        )
        meta = _write_verified_matte(raw, vp, dest, fps=fps)
        rights = self._rights()
        sidecar = Path(dest).with_suffix(".matte.json")
        atomic_write_json(sidecar, {"provider": self.provider_id, "sha256": meta["sha256"], "rights": rights, "status": "HOLD"})
        return {"provider": self.provider_id, "path": str(Path(dest)), "sidecar": str(sidecar), "rights": rights, "status": "HOLD", **meta}


class SAM2BiRefNetMatteAdapter(_HTTPMatteAdapter):
    """Commercial-safe L1 default foreground alpha-matte adapter (SAM 2 Apache-2.0 + BiRefNet MIT)."""
    provider_id, route_path = "sam2_birefnet", "/v1/matte/sam2-birefnet"

    def _rights(self) -> dict[str, str]:
        sam, bi = model_license("sam2"), model_license("birefnet")
        return {
            "tier": "L1",
            "commercial_use": "allowed" if (sam.commercial_use == "allowed" and bi.commercial_use == "allowed") else "unknown",
            "license_id": f"{sam.license_id}+{bi.license_id}",
            "caveat": f"{sam.note}; {bi.note}",
        }


class MatAnyoneMatteAdapter(_HTTPMatteAdapter):
    """Optional L3 MatAnyone / MatAnyone 2 adapter (NTU S-Lab 1.0, hard-locked commercial_use='forbidden')."""
    provider_id, route_path = "matanyone", "/v1/matte/matanyone"

    def _rights(self) -> dict[str, str]:
        lic = model_license("matanyone")
        return {"tier": lic.tier, "commercial_use": lic.commercial_use, "license_id": lic.license_id, "caveat": lic.note}
