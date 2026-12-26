"""Deterministic Three.js / GLSL effects: validated scene spec, offline plan, headless render to MP4.

  python -m reelforge.backends.threejs_fx SCENE.json                 offline check, prints the resolved spec
  python -m reelforge.backends.threejs_fx SCENE.json --out clip.mp4  render with headless Chromium on the CPU and encode

Chromium runs with SwiftShader, so no GPU is used and the result does not depend on a graphics driver.
Rendering needs the "render" extra (playwright) and ffmpeg.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import Field, model_validator

from reelforge import requirement
from reelforge.media import Encoder, contrast, luminance, probe, sha256_file, sha256_json

from .base import SHA256, BackendError, JobSpec, Quiet, RenderBackend, RenderResult, Strict

WEB = Path(__file__).parent / "web_renderer"
SIZES = {"9:16": (1080, 1920), "16:9": (1920, 1080), "1:1": (1080, 1080)}
HEX = r"^#[0-9a-fA-F]{6}$"
MIN_CONTRAST = 4.5
CHROMIUM_ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--force-color-profile=srgb", "--font-render-hinting=none"]


def mulberry32(seed: int) -> Iterator[float]:
    """Same sequence as shaders.js, bit for bit."""
    a, m = seed & 0xFFFFFFFF, 0xFFFFFFFF
    while True:
        a = (a + 0x6D2B79F5) & m
        t = ((a ^ (a >> 15)) * (a | 1)) & m
        t ^= (t + (((t ^ (t >> 7)) * (t | 61)) & m)) & m
        yield ((t ^ (t >> 14)) & m) / 4294967296


def rgb(color: str) -> tuple[int, int, int]:
    return tuple(bytes.fromhex(color[1:]))


def caption_backing(color: str) -> str:
    """Weakest black or white backing that keeps the text at WCAG 4.5 over any possible picture."""
    text = luminance(rgb(color))
    under, worst = (0, 255) if text > 0.18 else (255, 0)
    for step in range(20, 95):
        shade = round(under * step / 100 + worst * (1 - step / 100))
        if contrast(text, luminance((shade,) * 3)) >= MIN_CONTRAST + 0.2:  # margin for 8-bit rounding
            return f"rgba({under},{under},{under},{step / 100})"
    raise ValueError(f"caption color {color} cannot reach contrast {MIN_CONTRAST}")


class Subject(Strict):
    """A built-in shape, or a self-contained .glb file (embedded textures, no Draco or KTX2, static pose). A GLB keeps its own materials."""
    glb: Path | None = None
    glb_sha256: str | None = Field(default=None, pattern=SHA256)
    shape: Literal["sphere", "cylinder", "torus"] = "cylinder"
    color: str = Field(default="#B9C4C9", pattern=HEX)
    roughness: float = Field(default=0.28, ge=0.02, le=1)
    metalness: float = Field(default=0.1, ge=0, le=1)
    clearcoat: float = Field(default=0.8, ge=0, le=1)

    @model_validator(mode="after")
    def _glb(self):
        if (self.glb is None) != (self.glb_sha256 is None):
            raise ValueError("glb and glb_sha256 must be given together")
        return self

    def errors(self) -> list[str]:
        if self.glb and (not self.glb.is_file() or sha256_file(self.glb) != self.glb_sha256):
            return [f"glb missing or hash mismatch: {self.glb.name}"]
        return []


class Palette(Strict):
    background: str = Field(default="#1B2024", pattern=HEX)
    key: str = Field(default="#FFE9C8", pattern=HEX)
    accent: str = Field(default="#8FD3FF", pattern=HEX)


class Camera(Quiet):
    orbit_deg: float = Field(default=36, ge=-360, le=360)
    spin_deg: float = Field(default=40, ge=-1080, le=1080)
    dolly: float = Field(default=0.12, ge=-0.5, le=0.5)
    height: float = Field(default=0.9, ge=0, le=4)
    fov_deg: float = Field(default=32.0, ge=10.0, le=95.0)
    tilt_deg: float = Field(default=0.0, ge=-60.0, le=60.0)
    roll_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    NEW: ClassVar[frozenset[str]] = frozenset({"fov_deg", "tilt_deg", "roll_deg"})


class Effects(Strict):
    caustics: float = Field(default=0.8, ge=0, le=2)
    volumetric: float = Field(default=0.7, ge=0, le=2)
    particles: int = Field(default=260, ge=0, le=20000)
    glow: float = Field(default=1.0, ge=0, le=3)


class Caption(Strict):
    text: str = Field(min_length=1, max_length=120)
    start: int = Field(ge=0)
    end: int = Field(ge=0)  # inclusive
    position: Literal["top", "center", "bottom"] = "bottom"
    size: float = Field(default=0.06, ge=0.03, le=0.2)  # share of the short side
    color: str = Field(default="#FFFFFF", pattern=HEX)
    fade: int = Field(default=6, ge=0)
    backing: str = ""

    @model_validator(mode="before")
    @classmethod
    def _backing(cls, d):
        if isinstance(d, dict):
            d = {**d, "backing": caption_backing(d.get("color", "#FFFFFF"))}  # always derived, never trusted from input
        return d

    @model_validator(mode="after")
    def _range(self):
        if self.end < self.start:
            raise ValueError("caption ends before it starts")
        return self


class SafeArea(Strict):
    top: float = Field(default=0.12, ge=0, lt=0.5)
    bottom: float = Field(default=0.2, ge=0, lt=0.5)
    left: float = Field(default=0.08, ge=0, lt=0.5)
    right: float = Field(default=0.12, ge=0, lt=0.5)


_TOKEN_RX = re.compile(r"[\x21-\x7e]+|.")
_NARROW_CH = frozenset("ilIjtfr1|.,:;!'\"()[]{}")
_WIDE_CH = frozenset("MWmw@#%&")


def _approx_text_width(text: str, size: float) -> float:
    """Deterministic glyph-width estimate mirroring scene_engine.html 600-weight sans-serif layout."""
    units = 0.0
    for ch in text:
        if ch == " ":
            units += 0.28
        elif unicodedata.east_asian_width(ch) in ("W", "F"):
            units += 1.0
        elif ch in _NARROW_CH:
            units += 0.35
        elif ch in _WIDE_CH:
            units += 0.85
        elif "A" <= ch <= "Z":
            units += 0.68
        else:
            units += 0.56
    return units * size


def _caption_fits_safe_area(c: Caption, width: int, height: int, sa: SafeArea) -> bool:
    """Mirror scene_engine.html wrap() + drawCaptions() safe-area check offline."""
    box_w = (1.0 - sa.left - sa.right) * width
    box_h = (1.0 - sa.top - sa.bottom) * height
    size = c.size * min(width, height)
    avail_w = box_w - 0.8 * size
    if avail_w <= 0 or box_h <= 0:
        return False
    lines: list[str] = []
    for para in c.text.split("\n"):
        line = ""
        for token in _TOKEN_RX.findall(para):
            if line and _approx_text_width(line + token, size) > avail_w:
                lines.append(line.rstrip())
                line = ""
            if line or token != " ":
                line += token
        lines.append(line.rstrip())
    wide = max((_approx_text_width(ln, size) for ln in lines), default=0.0)
    return len(lines) * (size * 1.7) <= box_h and wide <= avail_w + 1.0


class SceneSpec(Strict):
    aspect: Literal["9:16", "16:9", "1:1"] = "9:16"
    fps: int = Field(default=24, ge=1, le=60)
    total_frames: int = Field(default=96, ge=1, le=20000)
    seed: int = Field(default=0, ge=0, le=2**32 - 1)
    subject: Subject = Subject()
    palette: Palette = Palette()
    camera: Camera = Camera()
    effects: Effects = Effects()
    captions: tuple[Caption, ...] = ()
    safe_area: SafeArea = SafeArea()
    font_family: str = Field(default='"Noto Sans TC","Noto Sans CJK TC","Microsoft JhengHei",sans-serif', pattern=r'^[\w\s",-]+$')

    @model_validator(mode="after")
    def _captions(self):
        w, h = SIZES[self.aspect]
        for c in self.captions:
            if c.end >= self.total_frames:
                raise ValueError(f"caption {c.text!r} ends at {c.end}, film has {self.total_frames} frames")
            if not _caption_fits_safe_area(c, w, h, self.safe_area):
                raise ValueError(f"caption does not fit the safe area: {c.text!r}")
        for i, a in enumerate(self.captions):
            for b in self.captions[i + 1:]:
                if a.position == b.position and a.start <= b.end and b.start <= a.end:
                    raise ValueError(f"captions {a.text!r} and {b.text!r} overlap at {a.position}")
        return self

    def resolve(self) -> dict:
        """The exact object passed to renderFrame, plus values that let the browser side check itself. Holds no local path."""
        width, height = SIZES[self.aspect]
        g = mulberry32(self.seed)
        return {**self.model_dump(mode="json", exclude={"subject": {"glb"}}), "width": width, "height": height, "rng_probe": [next(g) for _ in range(4)]}


@contextmanager
def renderer(spec: SceneSpec):
    """Yield frame_index -> PNG bytes. Files are served from disk through request interception; the network is blocked."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        raise BackendError(f"install the renderer: pip install {requirement('render')} && playwright install chromium") from e
    if errors := spec.subject.errors():
        raise BackendError("; ".join(errors))
    origin, p = "http://engine.invalid/", spec.resolve()
    types = {".html": "text/html", ".js": "text/javascript"}

    def serve(route):
        url = route.request.url
        if url == origin + "model.glb" and spec.subject.glb:
            return route.fulfill(body=spec.subject.glb.read_bytes(), content_type="model/gltf-binary")
        f = (WEB / url.removeprefix(origin)).resolve()
        if url.startswith(origin) and f.is_relative_to(WEB.resolve()) and f.is_file():
            route.fulfill(body=f.read_bytes(), content_type=types.get(f.suffix, "application/octet-stream"))
        else:
            route.abort()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(args=CHROMIUM_ARGS, executable_path=os.environ.get("REELFORGE_CHROMIUM"))
        try:
            page = browser.new_page(viewport={"width": p["width"], "height": p["height"]})
            errors: list[str] = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on("console", lambda m: errors.append(m.text) if m.type == "error" and "favicon" not in m.location.get("url", "") else None)
            page.route("**/*", serve)
            page.goto(origin + "scene_engine.html")
            page.wait_for_function("window.engineReady")
            page.evaluate("p => { window.spec = p }", p)
            if spec.subject.glb:
                page.evaluate("loadModel()")

            def frame(i: int) -> bytes:
                data = page.evaluate("i => { renderFrame(i, spec.total_frames, spec); return captureFrame() }", i)
                if errors:  # shader compile errors only reach the console
                    raise BackendError("engine error: " + " | ".join(errors[:3]))
                return base64.b64decode(data.split(",", 1)[1])

            frame.gpu = lambda: page.evaluate("rendererName()")
            yield frame
        finally:
            browser.close()


class ThreeJsBackend(RenderBackend):
    """job.params holds SceneSpec fields other than size, fps, length and seed, which come from the job itself."""
    name = "threejs"
    kinds = frozenset({"fx"})

    def __init__(self, out_dir: Path):
        self.out_dir = Path(out_dir)

    def spec(self, job: JobSpec) -> SceneSpec:
        aspect = next((a for a, size in SIZES.items() if size == (job.width, job.height)), None)
        if aspect is None:
            raise ValueError(f"size {job.width}x{job.height} is not one of {list(SIZES.values())}")
        return SceneSpec(**{**job.params, "aspect": aspect, "fps": job.fps, "total_frames": job.num_frames, "seed": job.seed})

    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        try:
            out += self.spec(job).subject.errors()
        except (ValueError, TypeError) as e:
            out.append(str(e))
        return out

    def workflow(self, job: JobSpec) -> list[str]:
        return [sha256_file(WEB / f) for f in ("scene_engine.html", "shaders.js")]

    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        p = self.spec(job).resolve()
        return RenderResult(job_id=job.id, backend=self.name, status="planned", metadata={"spec": p, "spec_sha256": sha256_json(p)})

    def submit(self, job: JobSpec) -> RenderResult:
        meta = self.plan(job).metadata
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out = self.out_dir / f"{job.id}.mp4"
        render(self.spec(job), out)
        return RenderResult(job_id=job.id, backend=self.name, status="succeeded", outputs=(out,), metadata=meta)


def render(spec: SceneSpec, out) -> None:
    w, h = SIZES[spec.aspect]
    with renderer(spec) as frame, Encoder(out, w, h, spec.fps, images=True) as enc:
        for i in range(spec.total_frames):
            enc.write(frame(i))
    if (got := probe(out)["frames"]) != spec.total_frames:
        raise BackendError(f"encoded {got} frames, expected {spec.total_frames}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    try:
        spec = SceneSpec.model_validate_json(a.scene.read_text(encoding="utf-8"))
        if a.out:
            render(spec, a.out)
        else:
            print(json.dumps(spec.resolve(), ensure_ascii=False, indent=1))
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {' '.join(str(e).split())}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
