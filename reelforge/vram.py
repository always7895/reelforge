"""Dynamic local GPU VRAM handoff between ComfyUI, Blender/Diffusers and local LLM servers.

Coordinates single-GPU workstations without evicting running jobs or violating --no-local-gpu:
before switching between ComfyUI and another local GPU consumer (local GPU LLM, Diffusers,
Blender GPU), idle ComfyUI models are unloaded via POST /free and release completion is
confirmed via nvidia-smi.
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from typing import Any

from reelforge.env import env_get
from reelforge.net_guard import is_local, safe_opener

DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
_OPENER = safe_opener(ignore_proxy=True)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _auto_enabled() -> bool:
    return (env_get("AUTO_FREE_COMFY", "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _local_gpu_locked() -> bool:
    from reelforge.backends.registry import local_gpu_disabled
    return local_gpu_disabled()


def _visible_gpu_id() -> str | None:
    """Resolve the first visible GPU id/UUID from CUDA_VISIBLE_DEVICES, or None when GPUs are hidden."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None:
        return "0"
    tokens = [t.strip() for t in raw.split(",") if t.strip()]
    if not tokens or tokens[0].lower() in ("-1", "none", "nodevfiles"):
        return None
    return tokens[0]


def free_vram_mib(timeout_s: float = 5.0) -> int | None:
    """Free VRAM on the first visible NVIDIA GPU in MiB via nvidia-smi, or None if unavailable/hidden."""
    if _local_gpu_locked():
        return None
    gpu_id = _visible_gpu_id()
    if gpu_id is None:
        return None
    try:
        r = subprocess.run(
            ["nvidia-smi", "-i", gpu_id, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, check=True,
            timeout=timeout_s, creationflags=_NO_WINDOW,
        )
        return int(r.stdout.strip().splitlines()[0].strip())
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def comfy_queue_busy(url: str | None = None, *, timeout_s: float = 3.0) -> bool | None:
    """True if local ComfyUI has running or pending jobs, False if idle, None if unreachable or local GPU is locked."""
    if _local_gpu_locked():
        return None
    target = (url or env_get("COMFY_LOCAL_URL") or DEFAULT_COMFY_URL).rstrip("/")
    if not is_local(target):
        return None
    try:
        with _OPENER.open(urllib.request.Request(target + "/queue"), timeout=timeout_s) as r:
            q = json.loads(r.read())
        return bool(q.get("queue_running") or q.get("queue_pending"))
    except (OSError, ValueError, KeyError, urllib.error.URLError):
        return None


def free_comfy_vram(url: str | None = None, *, force: bool = False, timeout_s: float = 10.0) -> bool:
    """Ask a local ComfyUI server to unload models and free GPU memory when its queue is idle."""
    if _local_gpu_locked():
        return False
    target = (url or env_get("COMFY_LOCAL_URL") or DEFAULT_COMFY_URL).rstrip("/")
    if not is_local(target):
        return False
    if not force:
        busy = comfy_queue_busy(target, timeout_s=min(3.0, timeout_s))
        if busy is None or busy:
            return False
    payload = json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8")
    req = urllib.request.Request(target + "/free", data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with _OPENER.open(req, timeout=timeout_s) as r:
            return r.status == 200
    except (OSError, urllib.error.URLError):
        return False


def release_local_gpu(
    comfy_url: str | None = None,
    *,
    min_free_mib: int = 0,
    wait_s: float = 30.0,
    force_comfy: bool = False,
) -> dict[str, Any]:
    """Release idle local GPU caches (ComfyUI /free, GC, and initialized torch CUDA cache)."""
    if _local_gpu_locked():
        return {"comfy_freed": False, "free_mib": None, "ok": True}
    before = free_vram_mib() if (min_free_mib > 0) else None
    comfy_freed = free_comfy_vram(comfy_url, force=force_comfy) if _auto_enabled() else False
    gc.collect()
    torch_mod = sys.modules.get("torch")
    cuda_mod = getattr(torch_mod, "cuda", None) if torch_mod is not None else None
    if cuda_mod is not None and getattr(cuda_mod, "is_initialized", lambda: False)():
        try:
            cuda_mod.empty_cache()
        except Exception:
            pass
    if not comfy_freed and min_free_mib <= 0:
        return {"comfy_freed": False, "free_mib": before, "ok": True}
    free = free_vram_mib()
    # ComfyUI POST /free runs asynchronously on its worker thread; settle briefly so the next
    # consumer does not race with unload_all_models().
    if comfy_freed and free is not None:
        base = before if before is not None else free
        settle_end = time.monotonic() + min(3.0, max(0.3, wait_s))
        prev = free
        stable = 0
        while time.monotonic() < settle_end:
            if before is not None and free - base >= 512:
                break
            time.sleep(0.15)
            cur = free_vram_mib()
            if cur is None:
                break
            if cur - prev <= 64 and cur >= prev:
                stable += 1
                if stable >= 2:
                    free = cur
                    break
            else:
                stable = 0
            prev = free = cur
    if min_free_mib > 0 and free is not None and free < min_free_mib:
        deadline = time.monotonic() + max(0.0, wait_s)
        while free is not None and free < min_free_mib and time.monotonic() < deadline:
            time.sleep(0.5)
            free = free_vram_mib()
    ok = (min_free_mib <= 0) or (free is None) or (free >= min_free_mib)
    return {"comfy_freed": comfy_freed, "free_mib": free, "ok": ok}
