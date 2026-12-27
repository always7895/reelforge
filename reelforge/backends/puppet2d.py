"""2.5D Live2D layered character puppet, 52-blendshape expression rig, procedural motion & 8-dir pixel sprite animator.

Pure CPU NumPy/OpenCV/Pillow engine requiring zero GPU and zero external runtimes:
  - Multi-layer Live2D-style character animation (breathing, eye blinking, head tilt, secondary hair sway,
    procedural gesture waves, and audio RMS lip-sync).
  - Full 52-blendshape ARKit-compatible expression dictionary + curated expression presets & smooth interpolation.
  - 8-direction pixel character sprite-sheet slicer & walk/idle cycle animator with crisp nearest-neighbor scaling.
"""
from __future__ import annotations

import math
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from reelforge.media import Encoder, sha256_file

GestureKind = Literal["idle", "wave", "present", "nod", "celebrate"]
Direction8 = Literal["S", "SW", "W", "NW", "N", "NE", "E", "SE"]
DIRECTIONS_8: tuple[Direction8, ...] = ("S", "SW", "W", "NW", "N", "NE", "E", "SE")

ARKIT_52_BLENDSHAPES: tuple[str, ...] = (
    "browDownLeft", "browDownRight", "browInnerUp", "browOuterUpLeft", "browOuterUpRight",
    "cheekPuff", "cheekSquintLeft", "cheekSquintRight",
    "eyeBlinkLeft", "eyeBlinkRight", "eyeLookDownLeft", "eyeLookDownRight",
    "eyeLookInLeft", "eyeLookInRight", "eyeLookOutLeft", "eyeLookOutRight",
    "eyeLookUpLeft", "eyeLookUpRight", "eyeSquintLeft", "eyeSquintRight", "eyeWideLeft", "eyeWideRight",
    "jawForward", "jawLeft", "jawOpen", "jawRight",
    "mouthClose", "mouthDimpleLeft", "mouthDimpleRight", "mouthFrownLeft", "mouthFrownRight",
    "mouthFunnel", "mouthLeft", "mouthLowerDownLeft", "mouthLowerDownRight",
    "mouthPressLeft", "mouthPressRight", "mouthPucker", "mouthRight",
    "mouthRollLower", "mouthRollUpper", "mouthShrugLower", "mouthShrugUpper",
    "mouthSmileLeft", "mouthSmileRight", "mouthStretchLeft", "mouthStretchRight",
    "mouthUpperUpLeft", "mouthUpperUpRight",
    "noseSneerLeft", "noseSneerRight", "tongueOut",
)

EXPRESSION_PRESETS: dict[str, dict[str, float]] = {
    "neutral": {},
    "happy": {"mouthSmileLeft": 0.78, "mouthSmileRight": 0.78, "cheekSquintLeft": 0.42, "cheekSquintRight": 0.42, "eyeSquintLeft": 0.22, "eyeSquintRight": 0.22},
    "surprised": {"browInnerUp": 0.85, "browOuterUpLeft": 0.75, "browOuterUpRight": 0.75, "eyeWideLeft": 0.80, "eyeWideRight": 0.80, "jawOpen": 0.55},
    "wink_left": {"eyeBlinkLeft": 1.0, "mouthSmileLeft": 0.65, "mouthSmileRight": 0.55, "cheekSquintLeft": 0.50},
    "focused": {"browDownLeft": 0.45, "browDownRight": 0.45, "eyeSquintLeft": 0.30, "eyeSquintRight": 0.30, "mouthPressLeft": 0.25, "mouthPressRight": 0.25},
    "talking": {"jawOpen": 0.48, "mouthSmileLeft": 0.28, "mouthSmileRight": 0.28, "browInnerUp": 0.18},
    "thoughtful": {"browInnerUp": 0.35, "eyeLookUpLeft": 0.45, "eyeLookUpRight": 0.45, "mouthPucker": 0.25},
    "proud": {"mouthSmileLeft": 0.60, "mouthSmileRight": 0.60, "browOuterUpLeft": 0.30, "browOuterUpRight": 0.30},
}


def expression_weights(preset: str = "neutral", overrides: dict[str, float] | None = None) -> dict[str, float]:
    """Return a complete 52-blendshape dict clamped to [0.0, 1.0]."""
    if preset not in EXPRESSION_PRESETS:
        raise ValueError(f"unknown expression preset {preset!r}; choose {', '.join(EXPRESSION_PRESETS)}")
    weights = {k: 0.0 for k in ARKIT_52_BLENDSHAPES}
    weights.update(EXPRESSION_PRESETS[preset])
    if overrides:
        for k, v in overrides.items():
            if k not in weights:
                raise ValueError(f"unknown ARKit blendshape {k!r}")
            weights[k] = float(np.clip(v, 0.0, 1.0))
    return weights


def blend_expressions(a: dict[str, float], b: dict[str, float], alpha: float) -> dict[str, float]:
    """Smoothly interpolate two 52-blendshape dictionaries."""
    t = float(np.clip(alpha, 0.0, 1.0))
    return {k: round(float(a.get(k, 0.0) * (1.0 - t) + b.get(k, 0.0) * t), 4) for k in ARKIT_52_BLENDSHAPES}


def audio_rms_envelope(wav_path: Path | str, *, fps: int = 24, frames: int | None = None) -> np.ndarray:
    """Compute a normalized [0, 1] per-frame RMS amplitude envelope from a PCM WAV for lip-sync."""
    p = Path(wav_path)
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"expected 16-bit PCM WAV, got {sw * 8}-bit: {p}")
    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    n_frames = frames if frames is not None else max(1, int(math.ceil(len(pcm) / float(sr) * fps)))
    hop = max(1, int(round(sr / float(fps))))
    env = np.zeros(n_frames, dtype=np.float32)
    for i in range(n_frames):
        s0 = i * hop
        seg = pcm[s0 : min(len(pcm), s0 + hop)]
        if len(seg):
            env[i] = float(np.sqrt(np.mean(seg * seg)))
    peak = float(np.max(env))
    if peak > 1e-6:
        env = np.clip(env / (peak * 0.85), 0.0, 1.0)
    return env


@dataclass
class PuppetLayer:
    """Single RGBA layer inside a 2.5D Live2D character rig."""

    name: str
    rgba: np.ndarray  # (H, W, 4) uint8 RGBA
    z_order: int = 0
    pivot: tuple[float, float] = (0.5, 0.5)  # normalized (x, y)


@dataclass
class Puppet2DRig:
    """Layered 2.5D Live2D-style character rig rendered deterministically on CPU."""

    width: int = 540
    height: int = 960
    bg_top_bgr: tuple[int, int, int] = (242, 232, 224)
    bg_bottom_bgr: tuple[int, int, int] = (212, 194, 182)
    layers: list[PuppetLayer] = field(default_factory=list)
    blink_period_s: float = 3.4
    breath_hz: float = 0.28


def _alpha_blit(
    canvas_bgr: np.ndarray,
    layer_rgba: np.ndarray,
    dx: float = 0.0,
    dy: float = 0.0,
    angle_deg: float = 0.0,
    sx: float = 1.0,
    sy: float = 1.0,
    pivot: tuple[float, float] = (0.5, 0.5),
) -> None:
    h, w = canvas_bgr.shape[:2]
    lh, lw = layer_rgba.shape[:2]
    px, py = pivot[0] * lw, pivot[1] * lh
    mat = cv2.getRotationMatrix2D((px, py), angle_deg, 1.0)
    # Apply non-uniform scale around pivot + translation
    mat[0, 0] *= sx
    mat[0, 1] *= sx
    mat[1, 0] *= sy
    mat[1, 1] *= sy
    mat[0, 2] = px * (1.0 - mat[0, 0]) - py * mat[0, 1] + dx + (w - lw) * 0.5
    mat[1, 2] = -px * mat[1, 0] + py * (1.0 - mat[1, 1]) + dy + (h - lh) * 0.5
    warped = cv2.warpAffine(layer_rgba, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    alpha = warped[..., 3:4].astype(np.float32) / 255.0
    fg_bgr = warped[..., [2, 1, 0]].astype(np.float32)
    canvas_bgr[:] = np.clip(fg_bgr * alpha + canvas_bgr.astype(np.float32) * (1.0 - alpha), 0, 255).astype(np.uint8)


def make_demo_character_rig(width: int = 540, height: int = 960) -> Puppet2DRig:
    """Create a clean built-in stylized 2.5D character rig (hair, body, arm, head, eyes, mouth) for offline CPU rendering."""
    cx, cy = width // 2, int(height * 0.50)

    def _blank() -> np.ndarray:
        return np.zeros((height, width, 4), dtype=np.uint8)

    # Back hair
    hair_back = _blank()
    cv2.ellipse(hair_back, (cx, cy - int(height * 0.06)), (int(width * 0.25), int(height * 0.20)), 0, 0, 360, (48, 42, 68, 255), -1, cv2.LINE_AA)

    # Torso / cardigan
    body = _blank()
    pts = np.array([
        [cx - int(width * 0.22), height],
        [cx - int(width * 0.17), cy + int(height * 0.08)],
        [cx + int(width * 0.17), cy + int(height * 0.08)],
        [cx + int(width * 0.22), height],
    ], dtype=np.int32)
    cv2.fillConvexPoly(body, pts, (226, 212, 192, 255), cv2.LINE_AA)
    cv2.circle(body, (cx, cy + int(height * 0.08)), int(width * 0.07), (246, 224, 206, 255), -1, cv2.LINE_AA)

    # Waving right arm
    arm = _blank()
    cv2.line(arm, (cx + int(width * 0.14), cy + int(height * 0.13)), (cx + int(width * 0.27), cy + int(height * 0.02)), (226, 212, 192, 255), int(width * 0.06), cv2.LINE_AA)
    cv2.circle(arm, (cx + int(width * 0.28), cy + int(height * 0.01)), int(width * 0.036), (246, 224, 206, 255), -1, cv2.LINE_AA)

    # Head + blush
    head = _blank()
    cv2.ellipse(head, (cx, cy - int(height * 0.07)), (int(width * 0.17), int(height * 0.115)), 0, 0, 360, (248, 226, 208, 255), -1, cv2.LINE_AA)
    cv2.circle(head, (cx - int(width * 0.09), cy - int(height * 0.045)), int(width * 0.024), (244, 178, 172, 145), -1, cv2.LINE_AA)
    cv2.circle(head, (cx + int(width * 0.09), cy - int(height * 0.045)), int(width * 0.024), (244, 178, 172, 145), -1, cv2.LINE_AA)

    # Front bangs
    hair_front = _blank()
    cv2.ellipse(hair_front, (cx, cy - int(height * 0.13)), (int(width * 0.19), int(height * 0.075)), 0, 175, 365, (56, 48, 78, 255), -1, cv2.LINE_AA)

    return Puppet2DRig(
        width=width,
        height=height,
        layers=[
            PuppetLayer("hair_back", hair_back, z_order=0, pivot=(0.5, 0.36)),
            PuppetLayer("body", body, z_order=1, pivot=(0.5, 0.85)),
            PuppetLayer("arm", arm, z_order=2, pivot=(0.64, 0.63)),
            PuppetLayer("head", head, z_order=3, pivot=(0.5, 0.56)),
            PuppetLayer("hair_front", hair_front, z_order=5, pivot=(0.5, 0.35)),
        ],
    )


def render_puppet_frame(
    rig: Puppet2DRig,
    frame_idx: int,
    *,
    fps: int = 24,
    expression: dict[str, float] | None = None,
    gesture: GestureKind = "wave",
    mouth_open: float = 0.0,
) -> np.ndarray:
    """Render one 2.5D Live2D frame with procedural breathing, blink, head tilt, secondary hair sway & lip-sync."""
    t = frame_idx / float(max(1, fps))
    expr = expression if expression is not None else expression_weights("happy")

    # Background gradient
    yy = np.linspace(0.0, 1.0, rig.height, dtype=np.float32)[:, None, None]
    bt = np.array(rig.bg_top_bgr, dtype=np.float32)
    bb = np.array(rig.bg_bottom_bgr, dtype=np.float32)
    canvas = np.clip(np.broadcast_to(bt * (1.0 - yy) + bb * yy, (rig.height, rig.width, 3)), 0, 255).astype(np.uint8).copy()

    # Procedural physics signals
    breath = math.sin(2.0 * math.pi * rig.breath_hz * t)
    head_tilt = 3.2 * math.sin(2.0 * math.pi * 0.35 * t) + (4.0 * math.sin(2.0 * math.pi * 1.4 * t) if gesture == "nod" else 0.0)
    hair_sway = 4.6 * math.sin(2.0 * math.pi * 0.35 * t - 0.55)
    arm_angle = (
        18.0 * math.sin(2.0 * math.pi * 1.8 * t)
        if gesture == "wave"
        else 10.0 * math.sin(2.0 * math.pi * 0.9 * t)
        if gesture == "present"
        else 22.0 * abs(math.sin(2.0 * math.pi * 2.0 * t))
        if gesture == "celebrate"
        else 2.5 * breath
    )

    # Periodic natural eye blink
    phase = (t % max(0.8, rig.blink_period_s))
    auto_blink = math.sin(math.pi * (phase / 0.16)) if phase < 0.16 else 0.0
    blink_l = max(auto_blink, float(expr.get("eyeBlinkLeft", 0.0)))
    blink_r = max(auto_blink, float(expr.get("eyeBlinkRight", 0.0)))
    jaw = float(np.clip(max(mouth_open, expr.get("jawOpen", 0.0)), 0.0, 1.0))
    smile = 0.5 * (float(expr.get("mouthSmileLeft", 0.0)) + float(expr.get("mouthSmileRight", 0.0)))

    for layer in sorted(rig.layers, key=lambda x: x.z_order):
        if layer.name == "hair_back":
            _alpha_blit(canvas, layer.rgba, dx=hair_sway * 0.8, dy=breath * 2.5, angle_deg=hair_sway * 0.6, pivot=layer.pivot)
        elif layer.name == "body":
            _alpha_blit(canvas, layer.rgba, dy=breath * 3.0, sy=1.0 + 0.012 * breath, pivot=layer.pivot)
        elif layer.name == "arm":
            _alpha_blit(canvas, layer.rgba, dy=breath * 3.0, angle_deg=arm_angle, pivot=layer.pivot)
        elif layer.name == "head":
            _alpha_blit(canvas, layer.rgba, dy=breath * 4.0, angle_deg=head_tilt, pivot=layer.pivot)
            # Draw dynamic eyes & RMS lip-synced mouth synced to head transform
            cx = int(rig.width * 0.5 - head_tilt * 0.9)
            cy = int(rig.height * 0.43 + breath * 4.0)
            ex_off = int(rig.width * 0.068)
            eye_r = max(4, int(rig.width * 0.022))
            for side, blk in ((-1, blink_l), (1, blink_r)):
                ex = cx + side * ex_off
                eh = max(1, int(round(eye_r * (1.0 - 0.92 * blk))))
                if eh <= 2:
                    cv2.line(canvas, (ex - eye_r, cy), (ex + eye_r, cy), (38, 34, 48), 3, cv2.LINE_AA)
                else:
                    cv2.ellipse(canvas, (ex, cy), (eye_r, eh), 0, 0, 360, (38, 34, 48), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (ex - eye_r // 3, cy - eh // 3), max(2, eye_r // 3), (255, 255, 255), -1, cv2.LINE_AA)
            my = cy + int(rig.height * 0.042)
            mw = max(8, int(rig.width * (0.032 + 0.014 * smile)))
            mh = max(2, int(rig.width * 0.028 * jaw))
            if jaw > 0.14:
                cv2.ellipse(canvas, (cx, my), (mw, mh), 0, 0, 360, (112, 74, 152), -1, cv2.LINE_AA)
                cv2.ellipse(canvas, (cx, my), (mw, mh), 0, 0, 360, (56, 42, 62), 2, cv2.LINE_AA)
            else:
                cv2.ellipse(canvas, (cx, my - int(4 * smile)), (mw, max(3, int(7 * smile + 2))), 0, 15, 165, (64, 46, 62), 3, cv2.LINE_AA)
        elif layer.name == "hair_front":
            _alpha_blit(canvas, layer.rgba, dx=hair_sway * 0.5, dy=breath * 4.0, angle_deg=head_tilt + hair_sway * 0.4, pivot=layer.pivot)
        else:
            _alpha_blit(canvas, layer.rgba, dy=breath * 2.0, pivot=layer.pivot)

    return canvas


def render_puppet_video(
    rig: Puppet2DRig,
    out_mp4: Path,
    *,
    frames: int = 48,
    fps: int = 24,
    audio_wav: Path | str | None = None,
    expression: str = "happy",
    gesture: GestureKind = "wave",
) -> dict[str, Any]:
    """Render a deterministic CPU 2.5D Live2D puppet clip."""
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    expr = expression_weights(expression)
    env = audio_rms_envelope(audio_wav, fps=fps, frames=frames) if audio_wav else np.zeros(frames, dtype=np.float32)
    with Encoder(out_mp4, rig.width, rig.height, fps, frames=frames) as enc:
        for i in range(frames):
            enc.write(render_puppet_frame(rig, i, fps=fps, expression=expr, gesture=gesture, mouth_open=float(env[i])).tobytes())
    return {
        "engine": "puppet2d_cpu",
        "expression": expression,
        "gesture": gesture,
        "lip_sync_audio": str(audio_wav) if audio_wav else None,
        "width": rig.width,
        "height": rig.height,
        "fps": fps,
        "frames": frames,
        "output": str(out_mp4),
        "sha256": sha256_file(out_mp4),
    }


@dataclass(frozen=True)
class SpriteSheet8Dir:
    """8-direction pixel character sprite-sheet slicer & nearest-neighbor cycle animator."""

    sheet_rgba: np.ndarray  # (8 * cell_h, cols * cell_w, 4)
    cols: int = 4

    @property
    def cell_h(self) -> int:
        return self.sheet_rgba.shape[0] // 8

    @property
    def cell_w(self) -> int:
        return self.sheet_rgba.shape[1] // self.cols

    def frame(self, direction: Direction8, step: int, *, scale: int = 8) -> np.ndarray:
        row = DIRECTIONS_8.index(direction)
        col = step % self.cols
        y0, x0 = row * self.cell_h, col * self.cell_w
        tile = self.sheet_rgba[y0 : y0 + self.cell_h, x0 : x0 + self.cell_w]
        sc = max(1, int(scale))
        if sc == 1:
            return tile.copy()
        return cv2.resize(tile, (self.cell_w * sc, self.cell_h * sc), interpolation=cv2.INTER_NEAREST)


def make_demo_8dir_spritesheet(cell_size: int = 24, cols: int = 4) -> SpriteSheet8Dir:
    """Generate a deterministic 8-direction pixel character sprite sheet (rows: S,SW,W,NW,N,NE,E,SE)."""
    sheet = np.zeros((cell_size * 8, cell_size * cols, 4), dtype=np.uint8)
    for r, d in enumerate(DIRECTIONS_8):
        for c in range(cols):
            tile = np.zeros((cell_size, cell_size, 4), dtype=np.uint8)
            bob = 1 if (c % 2 == 1) else 0
            # Head & tunic
            tile[4 + bob : 11 + bob, 8:16] = (245, 218, 192, 255)
            tile[11 + bob : 18 + bob, 7:17] = (54, 108, 196, 255)
            # Directional facing visor / eyes so every direction is visually distinct
            eye_x = 10 if "W" in d else 13 if "E" in d else 11
            if "N" not in d:
                tile[7 + bob : 9 + bob, eye_x - 1 : eye_x + 3] = (32, 32, 46, 255)
            else:
                tile[4 + bob : 9 + bob, 8:16] = (52, 44, 72, 255)
            # Alternating walk legs
            lx = 8 + (1 if c == 1 else 0)
            rx = 13 - (1 if c == 3 else 0)
            tile[18:22, lx : lx + 3] = (42, 46, 62, 255)
            tile[18:22, rx : rx + 3] = (42, 46, 62, 255)
            sheet[r * cell_size : (r + 1) * cell_size, c * cell_size : (c + 1) * cell_size] = tile
    return SpriteSheet8Dir(sheet_rgba=sheet, cols=cols)
