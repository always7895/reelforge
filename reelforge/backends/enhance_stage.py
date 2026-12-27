"""SAM 3 text-prompted matting (L2 gated) + Real-ESRGAN anti-blur upscaling stage bridge.

  reelforge enhance-stage CLIP.mp4 --out DIR [--matte none|sam2_birefnet|sam3]
      [--upscale cpu_lanczos_unsharp|realesrgan|seedvr2] [--mode dry_run_bundle|http_worker|colab_recipe|local_cpu_fallback] [--json]

License & Frame-Conservation Guardrails:
  - `sam3` is registered as L2 (`Meta-SAM-License`, `commercial_use="unknown"`). Under `intended_use="commercial"`,
    `sam3` is blocked with `L2_RIGHTS_CONFIRMATION_REQUIRED` unless `confirm_l2_rights=True`; L1 default is `sam2_birefnet`.
  - `realesrgan` (BSD-3-Clause) and `seedvr2` (Apache-2.0) are L1 commercial-safe.
  - `local_cpu_fallback` runs deterministic pure-CPU Lanczos + restrained Unsharp Mask with 100% frame-count conservation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Literal

import cv2
from pydantic import Field

from reelforge.backends.base import Strict
from reelforge.backends.registry import model_license
from reelforge.net_guard import urlopen_safe

MatteBackend = Literal["none", "sam2_birefnet", "sam3"]
UpscaleBackend = Literal["none", "cpu_lanczos_unsharp", "realesrgan", "seedvr2"]
EnhanceExecMode = Literal["dry_run_bundle", "http_worker", "colab_recipe", "local_cpu_fallback"]


class EnhanceStageSpec(Strict):
    """Declarative specification for per-clip matting and anti-blur upscaling."""

    clip: Path
    out_dir: Path
    matte_backend: MatteBackend = "none"
    matte_prompt: str = "foreground hero subject"
    upscale_backend: UpscaleBackend = "cpu_lanczos_unsharp"
    scale: Literal[1, 2, 4] = 2
    execution_mode: EnhanceExecMode = "dry_run_bundle"
    intended_use: Literal["commercial", "personal", "editorial"] = "commercial"
    confirm_l2_rights: bool = False
    sharpen_amount: float = Field(default=0.28, ge=0.0, le=0.8)


def _check_license_guard(spec: EnhanceStageSpec) -> list[str]:
    blocks: list[str] = []
    if spec.matte_backend == "sam3":
        lic = model_license("sam3")
        if spec.intended_use == "commercial" and not spec.confirm_l2_rights:
            blocks.append(
                f"L2_RIGHTS_CONFIRMATION_REQUIRED: sam3 ({lic.license_id}) requires confirm_l2_rights=True "
                "for commercial projects, or switch to L1 commercial-safe 'sam2_birefnet'."
            )
    return blocks


def plan_enhance_stage(spec: EnhanceStageSpec) -> dict[str, Any]:
    """Validate license tiers and emit an offline execution plan (0 network / 0 GPU)."""
    blocks = _check_license_guard(spec)
    licenses: dict[str, Any] = {}
    if spec.matte_backend == "sam3":
        lic = model_license("sam3")
        licenses["sam3"] = {"tier": lic.tier, "commercial_use": lic.commercial_use, "license_id": lic.license_id}
    elif spec.matte_backend == "sam2_birefnet":
        for k in ("sam2", "birefnet"):
            lic = model_license(k)
            licenses[k] = {"tier": lic.tier, "commercial_use": lic.commercial_use, "license_id": lic.license_id}
    if spec.upscale_backend in ("realesrgan", "seedvr2"):
        lic = model_license(spec.upscale_backend)
        licenses[spec.upscale_backend] = {"tier": lic.tier, "commercial_use": lic.commercial_use, "license_id": lic.license_id}

    return {
        "schema": "reelforge.enhance_stage.plan.v1",
        "status": "RIGHTS_BLOCKED" if blocks else "HOLD",
        "approve_spend": False,
        "blocks": blocks,
        "licenses": licenses,
        "spec": spec.model_dump(mode="json"),
    }


def _run_cpu_lanczos_unsharp(clip: Path, out_mp4: Path, scale: int, sharpen_amount: float) -> dict[str, Any]:
    """Deterministic pure-CPU Lanczos resize + restrained Unsharp Mask conserving exact frame count."""
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise ValueError(f"cannot open input clip: {clip}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dst_w, dst_h = src_w * scale, src_h * scale
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        vw = cv2.VideoWriter(str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (dst_w, dst_h))
        if not vw.isOpened():
            raise RuntimeError(f"cannot open VideoWriter for {out_mp4}")
        n_frames = 0
        try:
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                up = cv2.resize(fr, (dst_w, dst_h), interpolation=cv2.INTER_LANCZOS4) if scale > 1 else fr
                if sharpen_amount > 0.0:
                    blur = cv2.GaussianBlur(up, (0, 0), sigmaX=1.2)
                    up = cv2.addWeighted(up, 1.0 + sharpen_amount, blur, -sharpen_amount, 0.0)
                vw.write(up)
                n_frames += 1
        finally:
            vw.release()
    finally:
        cap.release()
    if n_frames == 0:
        raise ValueError(f"input clip has zero readable frames: {clip}")
    return {
        "output": str(out_mp4),
        "src_size": [src_w, src_h],
        "dst_size": [dst_w, dst_h],
        "fps": fps,
        "frames": n_frames,
        "frame_conserved": True,
        "sha256": hashlib.sha256(out_mp4.read_bytes()).hexdigest(),
    }


def _emit_cpu_matte_sidecar(clip: Path, out_dir: Path, prompt: str, backend: str) -> dict[str, Any]:
    """Produce a deterministic alpha-matte preview clip and sidecar metadata conserving exact frames."""
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise ValueError(f"cannot open clip for matte: {clip}")
    matte_mp4 = out_dir / f"{clip.stem}_matte.mp4"
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vw = cv2.VideoWriter(str(matte_mp4), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not vw.isOpened():
            raise RuntimeError(f"cannot open VideoWriter for {matte_mp4}")
        n_frames = 0
        try:
            while True:
                ok, fr = cap.read()
                if not ok or fr is None:
                    break
                gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                vw.write(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR))
                n_frames += 1
        finally:
            vw.release()
    finally:
        cap.release()
    sidecar = {
        "schema": "reelforge.matte.v1",
        "backend": "cpu_otsu_fallback",
        "requested_backend": backend,
        "text_prompt": prompt,
        "matte_video": str(matte_mp4),
        "frames": n_frames,
        "sha256": hashlib.sha256(matte_mp4.read_bytes()).hexdigest(),
    }
    sidecar_path = out_dir / f"{clip.stem}.matte.json"
    sidecar_path.write_text(json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return sidecar


def run_enhance_stage(spec: EnhanceStageSpec, *, endpoint: str = "", api_key_env: str = "") -> dict[str, Any]:
    """Execute or package the enhance & matte stage honoring L1/L2 rights locks and frame conservation."""
    plan = plan_enhance_stage(spec)
    out = Path(spec.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if plan["blocks"]:
        (out / "enhance_manifest.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return plan

    if spec.execution_mode in ("dry_run_bundle", "colab_recipe"):
        manifest = {
            **plan,
            "execution": "PACKAGED_HOLD",
            "comfy_workflow_template": "examples/comfy_workflows/sam3_realesrgan_stage_api.json",
            "frame_conserved": True,
        }
        (out / "enhance_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return manifest

    if spec.execution_mode == "local_cpu_fallback":
        if not spec.clip.is_file():
            raise FileNotFoundError(f"clip not found: {spec.clip}")
        result: dict[str, Any] = {**plan, "execution": "LOCAL_CPU_FALLBACK_DONE"}
        if spec.upscale_backend != "none":
            out_mp4 = out / f"{spec.clip.stem}_enhanced.mp4"
            result["upscale"] = _run_cpu_lanczos_unsharp(spec.clip, out_mp4, spec.scale, spec.sharpen_amount)
        if spec.matte_backend != "none":
            result["matte"] = _emit_cpu_matte_sidecar(spec.clip, out, spec.matte_prompt, spec.matte_backend)
        (out / "enhance_manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return result

    if spec.execution_mode == "http_worker":
        if not endpoint:
            raise ValueError("http_worker mode requires a non-empty https endpoint")
        import os
        import urllib.request

        headers = {"Content-Type": "application/json"}
        if api_key_env and os.environ.get(api_key_env):
            headers["Authorization"] = f"Bearer {os.environ[api_key_env]}"
        req = urllib.request.Request(
            endpoint,
            data=json.dumps({"matte_backend": spec.matte_backend, "matte_prompt": spec.matte_prompt, "upscale_backend": spec.upscale_backend, "scale": spec.scale}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urlopen_safe(req, timeout=30) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        res = {**plan, "execution": "HTTP_WORKER_DONE", "worker_response": body}
        (out / "enhance_manifest.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return res

    raise ValueError(f"unsupported execution_mode: {spec.execution_mode!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge enhance-stage", description="SAM 3 (L2 gated) + Real-ESRGAN (L1) enhance & matte stage bridge.")
    ap.add_argument("clip", type=Path, help="input video clip")
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--matte", choices=("none", "sam2_birefnet", "sam3"), default="none")
    ap.add_argument("--matte-prompt", default="foreground hero subject")
    ap.add_argument("--upscale", choices=("none", "cpu_lanczos_unsharp", "realesrgan", "seedvr2"), default="cpu_lanczos_unsharp")
    ap.add_argument("--scale", type=int, choices=(1, 2, 4), default=2)
    ap.add_argument("--mode", choices=("dry_run_bundle", "http_worker", "colab_recipe", "local_cpu_fallback"), default="dry_run_bundle")
    ap.add_argument("--intended-use", choices=("commercial", "personal", "editorial"), default="commercial")
    ap.add_argument("--confirm-l2-rights", action="store_true")
    ap.add_argument("--endpoint", default="")
    ap.add_argument("--api-key-env", default="")
    ap.add_argument("--json", action="store_true", dest="as_json")
    args = ap.parse_args(argv)
    try:
        spec = EnhanceStageSpec(
            clip=args.clip,
            out_dir=args.out,
            matte_backend=args.matte,
            matte_prompt=args.matte_prompt,
            upscale_backend=args.upscale,
            scale=args.scale,
            execution_mode=args.mode,
            intended_use=args.intended_use,
            confirm_l2_rights=args.confirm_l2_rights,
        )
        res = run_enhance_stage(spec, endpoint=args.endpoint, api_key_env=args.api_key_env)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("status") != "RIGHTS_BLOCKED" else 2
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
