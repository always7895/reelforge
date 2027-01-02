from __future__ import annotations

import argparse
import hashlib
import importlib as _importlib
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import Field

from reelforge.backends.base import Strict

__all__, MotionArchetype, PrincipleName = (['ANIMATION_PRINCIPLES', 'CameraNode', 'MOTION_ARCHETYPES', 'SHOT_RECIPES', 'SpringConfig', 'build_shotcraft_html',
  'compile_onetake_camera', 'cubic_bezier', 'list_shot_recipes', 'principle_curve', 'render_shotcraft', 'spring_eval', 'stagger_offsets'], Literal['snappy', 'smooth', 'bouncy',
  'editorial', 'mechanical'], Literal['anticipation', 'overshoot', 'follow_through', 'slow_in_out', 'arc', 'squash_stretch', 'secondary_drag', 'staging', 'exaggeration', 'timing',
  'appeal', 'solid_pose'])
ANIMATION_PRINCIPLES: tuple[PrincipleName, ...] = ('anticipation', 'overshoot', 'follow_through', 'slow_in_out', 'arc', 'squash_stretch', 'secondary_drag', 'staging',
  'exaggeration', 'timing', 'appeal', 'solid_pose')
@dataclass(frozen=True)
class SpringConfig:
    stiffness: float = 260.0
    damping: float = 24.0
    mass: float = 1.0
    initial_velocity: float = 0.0
    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
MOTION_ARCHETYPES: dict[MotionArchetype, SpringConfig] = {'snappy': SpringConfig(stiffness=420.0, damping=32.0, mass=1.0), 'smooth': SpringConfig(stiffness=180.0, damping=26.0,
  mass=1.0), 'bouncy': SpringConfig(stiffness=300.0, damping=14.0, mass=1.0), 'editorial': SpringConfig(stiffness=140.0, damping=24.0, mass=1.15), 'mechanical': SpringConfig(
  stiffness=520.0, damping=46.0, mass=1.0)}
def spring_eval(t_s: float, cfg: SpringConfig | None=None) -> float:
    if t_s <= 0.0:
        return 0.0
    _ = ((c := (cfg or SpringConfig())), (k := max(1e-06, float(c.stiffness))), (d := max(0.0, float(c.damping))), (m := max(1e-06, float(c.mass))), (v0 := float(
      c.initial_velocity)), (w0 := math.sqrt(k / m)), (zeta := (d / (2.0 * math.sqrt(k * m)))), (u0 := (-1.0)))
    if zeta < 1.0 - 1e-09:
        _ = ((wd := (w0 * math.sqrt(1.0 - zeta * zeta))), (decay := math.exp(-zeta * w0 * t_s)), (a := u0), (b := ((v0 + zeta * w0 * u0) / wd)), (u := (decay * (a * math.cos(wd *
          t_s) + b * math.sin(wd * t_s)))))
    elif zeta > 1.0 + 1e-09:
        _ = ((s := math.sqrt(zeta * zeta - 1.0)), (r1 := (-w0 * (zeta - s))), (r2 := (-w0 * (zeta + s))), (c2 := ((v0 - r1 * u0) / (r2 - r1))), (c1 := (u0 - c2)), (u := (c1 *
          math.exp(r1 * t_s) + c2 * math.exp(r2 * t_s))))
    else:
        _ = ((decay := math.exp(-w0 * t_s)), (u := (decay * (u0 + (v0 + w0 * u0) * t_s))))
    return float(1.0 + u)
def cubic_bezier(p1x: float, p1y: float, p2x: float, p2y: float, progress: float) -> float:
    x = max(0.0, min(1.0, float(progress)))
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lo, hi, u = (0.0, 1.0, x)
    for _ in range(12):
        _ = ((inv := (1.0 - u)), (bx := (3.0 * inv * inv * u * p1x + 3.0 * inv * u * u * p2x + u * u * u)), (err := (bx - x)))
        if abs(err) < 1e-06:
            break
        dbx = 3.0 * inv * inv * p1x + 6.0 * inv * u * (p2x - p1x) + 3.0 * u * u * (1.0 - p2x)
        if err > 0.0:
            hi = u
        else:
            lo = u
        if abs(dbx) > 1e-06:
            _ = ((cand := (u - err / dbx)), (u := (cand if lo <= cand <= hi else 0.5 * (lo + hi))))
        else:
            u = 0.5 * (lo + hi)
    return ((inv := (1.0 - u)), float(3.0 * inv * inv * u * p1y + 3.0 * inv * u * u * p2y + u * u * u))[-1]
def principle_curve(principle: PrincipleName, progress: float, *, strength: float=0.18) -> float:
    _ = ((p := max(0.0, min(1.0, float(progress)))), (s := max(0.0, min(0.65, float(strength)))))
    if principle == 'anticipation':
        if p < 0.22:
            return ((u := (p / 0.22)), float(-s * math.sin(u * math.pi)))[-1]
        return ((u := ((p - 0.22) / 0.78)), cubic_bezier(0.2, 0.0, 0.2, 1.0, u))[-1]
    if principle == 'overshoot':
        return float(1.0 - math.exp(-5.5 * p) * math.cos(p * math.pi * (1.0 + 1.5 * s)) * (1.0 - p))
    if principle == 'follow_through':
        return ((lagged := max(0.0, (p - 0.08) / 0.92)), float(cubic_bezier(0.16, 1.0, 0.3, 1.0, lagged) + s * 0.25 * math.sin(lagged * math.pi * 2.0) * (1.0 - lagged)))[-1]
    if principle == 'slow_in_out':
        return cubic_bezier(0.42, 0.0, 0.58, 1.0, p)
    if principle == 'arc':
        return float(math.sin(p * math.pi) * (0.5 + s))
    if principle == 'squash_stretch':
        return float(s * math.sin(p * math.pi * 2.0) * (1.0 - 0.5 * p))
    if principle == 'secondary_drag':
        return cubic_bezier(0.25, 0.1, 0.25, 1.0, max(0.0, (p - 0.12) / 0.88))
    if principle == 'staging':
        return cubic_bezier(0.22, 1.0, 0.36, 1.0, p / 0.18) if p < 0.18 else 1.0 if p > 0.82 else 1.0
    if principle == 'exaggeration':
        return cubic_bezier(0.15, 0.85 + s * 0.6, 0.25, 1.0, p)
    if principle == 'timing':
        return cubic_bezier(0.65, 0.0, 0.35, 1.0, p)
    if principle == 'appeal':
        return cubic_bezier(0.22, 1.0, 0.36, 1.0, p)
    if principle == 'solid_pose':
        return float(0.5 - 0.5 * math.cos(p * math.pi))
    raise ValueError(f'unknown animation principle: {principle!r}')
def stagger_offsets(count: int, *, step_s: float=0.06, mode: Literal['linear', 'ease_out', 'center_out']='ease_out') -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [0.0]
    _ = ((step := max(0.0, float(step_s))), (total := (step * (count - 1))))
    if mode == 'linear':
        return [round(i * step, 6) for i in range(count)]
    if mode == 'ease_out':
        return [round(total * (1.0 - (1.0 - i / float(count - 1)) ** 1.6), 6) for i in range(count)]
    if mode == 'center_out':
        return ((mid := ((count - 1) / 2.0)), (max_d := max(mid, 1.0)), [round(total * (abs(i - mid) / max_d), 6) for i in range(count)])[-1]
    raise ValueError(f'unknown stagger mode: {mode!r}')
_RECIPE_CATEGORIES: tuple[str, ...] = ('hero_reveal', 'perspective_tilt_25d', 'continuous_orbit', 'spotlight_callout', 'bento_grid_morph', 'split_compare', 'kinetic_metric',
  'cursor_gesture_flow', 'seamless_loop_outro')
def _build_shot_recipes() -> list[dict[str, Any]]:
    specs = [('hero_push_in', 'hero_reveal', 'Deliberate editorial zoom onto primary hero focal point', 'editorial', 'anticipation', 'Avoid static dead frame 0'), (
      'hero_iris_unveil', 'hero_reveal', 'Clean aperture focus pull opening onto hero card', 'smooth', 'staging', 'Keep background contrast >= 5.0'), ('hero_horizon_rise',
      'hero_reveal', 'Hero card rises from lower horizon with subtle deceleration', 'editorial', 'follow_through', 'Never clip headline safe zone'), ('hero_specular_sweep',
      'hero_reveal', 'Crisp diagonal specular sheen sweeps across product face', 'smooth', 'appeal', 'Avoid neon glow halo'), ('tilt_isometric_glide', 'perspective_tilt_25d',
      'Smooth isometric yaw/pitch tilt revealing depth layers', 'smooth', 'arc', 'Keep text legible under tilt'), ('tilt_card_fan', 'perspective_tilt_25d',
      'Layered UI sheets fan gently in perspective depth', 'bouncy', 'stagger', 'Limit stack to 3 cards max'), ('tilt_depth_rack', 'perspective_tilt_25d',
      'Foreground focal shift between hero and feature layer', 'editorial', 'staging', 'Keep focus target crisp'), ('tilt_horizon_bank', 'perspective_tilt_25d',
      'Camera banks slightly into turn toward next beat', 'smooth', 'arc', 'Clamp roll <= 6 deg'), ('orbit_smooth_arc', 'continuous_orbit',
      'Single continuous spline tracking across spatial canvas', 'editorial', 'arc', 'Zero abrupt velocity breaks'), ('orbit_macro_to_wide', 'continuous_orbit',
      'Starts tight on micro detail then pulls smoothly to full stage', 'editorial', 'slow_in_out', 'Maintain sharp micro-detail'), ('orbit_pan_connect', 'continuous_orbit',
      'Horizontal spatial pan linking two co-located workspace zones', 'smooth', 'follow_through', 'Match lighting across zones'), ('orbit_spiral_settle', 'continuous_orbit',
      'Gentle spiral settle locking final composition center', 'smooth', 'overshoot', 'Damp overshoot <= 4%'), ('spotlight_zoom_ring', 'spotlight_callout',
      'Dims periphery smoothly while zooming to key control', 'snappy', 'staging', 'Avoid opaque dark boxes'), ('spotlight_underline_trace', 'spotlight_callout',
      'Hairline accent trace highlights one focal metric', 'editorial', 'timing', 'One highlight per beat'), ('spotlight_magnify_loupe', 'spotlight_callout',
      'Optical loupe lens glides across crisp typography detail', 'smooth', 'arc', 'Preserve high-frequency sharpness'), ('spotlight_sidebar_focus', 'spotlight_callout',
      'Camera glides left to inspect crisp action panel', 'snappy', 'anticipation', 'Keep margin breathing room'), ('bento_cascade_in', 'bento_grid_morph',
      'Asymmetric bento tiles settle with ease-out stagger', 'snappy', 'stagger', 'Avoid mechanical symmetry'), ('bento_hero_expand', 'bento_grid_morph',
      'One focal tile smoothly expands to full stage', 'smooth', 'overshoot', 'Preserve text reflow clarity'), ('bento_column_shift', 'bento_grid_morph',
      'Editorial grid columns cross-glide cleanly', 'editorial', 'secondary_drag', 'Keep >= 45% negative space'), ('bento_tile_focus_hop', 'bento_grid_morph',
      'Continuous camera hops cleanly across 3 featured tiles', 'snappy', 'arc', 'Hold each tile >= 1.2s'), ('split_wipe_reveal', 'split_compare',
      'Crisp vertical divider wipes friction state into clean state', 'snappy', 'timing', 'Keep divider 2px hairline'), ('split_dual_sync', 'split_compare',
      'Side-by-side synchronized comparison without visual clutter', 'mechanical', 'staging', 'Max 2 concise labels'), ('split_before_after_zoom', 'split_compare',
      'Starts on chaotic baseline then zooms into refined result', 'snappy', 'anticipation', 'Clear visual contrast'), ('split_diff_highlight', 'split_compare',
      'Code or UI diff highlights only changed lines cleanly', 'mechanical', 'staging', 'High WCAG contrast'), ('metric_editorial_roll', 'kinetic_metric',
      'Crisp serif/tabular counter rolls cleanly to benchmark number', 'editorial', 'slow_in_out', 'Label UNVERIFIED if forecast'), ('metric_bar_bloom', 'kinetic_metric',
      'Minimalist bar grows with spring settle and clean label', 'snappy', 'overshoot', 'Zero rainbow clutter'), ('metric_delta_badge', 'kinetic_metric',
      'Single concise delta indicator pairs with physical proof', 'snappy', 'follow_through', 'Avoid pill-badge overload'), ('metric_sparkline_draw', 'kinetic_metric',
      'Clean hairline trend line draws smoothly across dark canvas', 'smooth', 'timing', 'Keep grid lines subtle'), ('cursor_arc_click', 'cursor_gesture_flow',
      'Natural curved cursor path with click anticipation', 'snappy', 'anticipation', 'Avoid rigid straight cursor paths'), ('cursor_drag_snap', 'cursor_gesture_flow',
      'Smooth drag-and-drop settling into slot with spring physics', 'bouncy', 'follow_through', 'Match physical weight'), ('gesture_swipe_scroll', 'cursor_gesture_flow',
      'Inertial touch scroll gliding smoothly to target section', 'smooth', 'slow_in_out', 'Keep text readable during scroll'), ('gesture_pinch_focus', 'cursor_gesture_flow',
      'Two-finger zoom reveal onto detailed visual evidence', 'smooth', 'staging', 'Zero pixelation on zoom'), ('loop_return_origin', 'seamless_loop_outro',
      'Camera returns smoothly to opening coordinates for seamless loop', 'editorial', 'arc', 'Verify end-to-start MAD < 4.0'), ('loop_dip_brand_mark', 'seamless_loop_outro',
      'Brief dark breath reveals crisp brand signature + hairline', 'editorial', 'staging', 'Zero sales clutter on end card'), ('loop_match_zoom_reset', 'seamless_loop_outro',
      'Final zoom-in matches frame-0 macro scale seamlessly', 'snappy', 'timing', 'Match luminance across seam'), ('loop_clean_resolve', 'seamless_loop_outro',
      "Don't sell past the close: crisp brand hold then clean exit", 'editorial', 'solid_pose', 'Reserve >= 55% breathing space')]
    return [{'id': rid, 'category': cat, 'intent': intent, 'archetype': arch, 'principle': princ, 'guardrail': guard} for rid, cat, intent, arch, princ, guard in specs]
SHOT_RECIPES: list[dict[str, Any]] = _build_shot_recipes()
_RECIPE_BY_ID: dict[str, dict[str, Any]] = {r['id']: r for r in SHOT_RECIPES}
def list_shot_recipes(*, category: str | None=None) -> list[dict[str, Any]]:
    if not category:
        return [dict(r) for r in SHOT_RECIPES]
    return ((cat := category.strip().lower()), [dict(r) for r in SHOT_RECIPES if r['category'] == cat])[-1]
class CameraNode(Strict):
    id: str = Field(min_length=1)
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    zoom: float = Field(default=1.0, gt=0.1, le=8.0)
    rot_deg: float = Field(default=0.0, ge=-45.0, le=45.0)
    tilt_x: float = Field(default=0.0, ge=-35.0, le=35.0)
    tilt_y: float = Field(default=0.0, ge=-35.0, le=35.0)
    duration_frames: int = Field(default=24, ge=4, le=1200)
    recipe_id: str = 'hero_push_in'
    archetype: MotionArchetype = 'editorial'
    label: str = ''
    accent_hex: str = '#D6B46C'
def compile_onetake_camera(nodes: Sequence[CameraNode], *, fps: int=24) -> list[dict[str, float]]:
    if not nodes:
        raise ValueError('at least one CameraNode is required')
    _ = ((fps_f := float(max(1, fps))), (frames_out := []))
    for idx, node in enumerate(nodes):
        _ = ((prev := (nodes[idx - 1] if idx > 0 else node)), (cfg := MOTION_ARCHETYPES[node.archetype]), (n_f := int(node.duration_frames)), (max_span_s := max(0.001, (n_f - 1)
          / fps_f)), (trans_s := min(max_span_s, max(0.25, n_f * 0.72 / fps_f))), (end_val := max(1e-06, spring_eval(trans_s, cfg))))
        for local_f in range(n_f):
            if idx == 0:
                _ = ((u := (local_f / float(max(1, n_f - 1)))), (ease := (spring_eval(u * trans_s, cfg) / end_val)), (pose := {'frame': float(len(frames_out)), 'x': float(node.x -
                18.0 * (1.0 - ease)), 'y': float(node.y + 10.0 * (1.0 - ease)), 'z': float(node.z), 'zoom': float(node.zoom * (0.94 + 0.06 * ease)), 'rot_deg': float(
                node.rot_deg * ease), 'tilt_x': float(node.tilt_x * ease), 'tilt_y': float(node.tilt_y * ease), 'node_index': float(idx)}))
            else:
                _ = ((t_s := min(trans_s, local_f / fps_f)), (w := (spring_eval(t_s, cfg) / end_val)), (pose := {'frame': float(len(frames_out)), 'x': float(prev.x + (node.x -
                prev.x) * w), 'y': float(prev.y + (node.y - prev.y) * w), 'z': float(prev.z + (node.z - prev.z) * w), 'zoom': float(prev.zoom + (node.zoom - prev.zoom) * w),
                'rot_deg': float(prev.rot_deg + (node.rot_deg - prev.rot_deg) * w), 'tilt_x': float(prev.tilt_x + (node.tilt_x - prev.tilt_x) * w), 'tilt_y': float(prev.tilt_y + (
                node.tilt_y - prev.tilt_y) * w), 'node_index': float(idx)}))
            frames_out.append(pose)
    return frames_out
def build_shotcraft_html(plan: dict[str, Any], out_html: Path) -> dict[str, Any]:
    _ = ((width := int(plan.get('width', 1080))), (height := int(plan.get('height', 1920))), (fps := int(plan.get('fps', 24))), (bg_hex := str(plan.get('bg_hex', '#101216'))), (
      fg_hex := str(plan.get('fg_hex', '#FAF6EE'))), (nodes := [CameraNode.model_validate(n) for n in plan.get('nodes', [])]))
    if not nodes:
        nodes = [CameraNode(id='beat_1', x=0.0, y=0.0, zoom=1.0, duration_frames=fps, label=str(plan.get('title', 'ReelForge Shotcraft'))), CameraNode(id='beat_2', x=180.0, y=-
          60.0, zoom=1.22, duration_frames=fps, recipe_id='orbit_smooth_arc', label='Continuous Spatial Motion')]
    _ = ((cam_frames := compile_onetake_camera(nodes, fps=fps)), (scene_payload := json.dumps({'width': width, 'height': height, 'fps': fps, 'bg': bg_hex, 'fg': fg_hex, 'nodes': [
      n.model_dump(mode='json') for n in nodes], 'camera': cam_frames}, ensure_ascii=False)))
    _ = ((html := ('<!DOCTYPE html>\n<html lang="en">\n<head>\n<meta charset="utf-8" />\n<meta name="vie' 'wport" content="width=' + f'{width}, height={height}' +
      ', initial-scale=1" />\n<title>ReelForge Shotcraft Deterministic Scene</title>\n<styl' 'e>\n  html, body { margin: 0; padding: 0; width: ' +
      f'{width}px; height: {height}px; overflow: hidden; background: ' + f'{bg_hex}; color: {fg_hex}' +
      '; font-family: Georgia, serif; }\n  #stage { position: relative; width: ' + f'{width}px; height: {height}' +
      'px; perspective: 1400px; overflow: hidden; }\n  #world { position: absolute; left: 5' '0%; top: 50%; transform-style: preserve-3d; will-change: transform; }\n  .card {\n  '
      '  position: absolute; width: 420px; padding: 36px; border-radius: 12px;\n    border:' ' 1px solid rgba(250,246,238,0.18); background: rgba(24,26,32,0.88); box-sizing: bord'
      'er-box;\n  }\n  .card h2 { margin: 0 0 12px 0; font-size: 32px; letter-spacing: 0.06' 'em; font-weight: 600; }\n  .card .hairline { height: 2px; width: 64px; margin-top: 1'
      '6px; }\n</style>\n</head>\n<body>\n<div id="stage"><div id="world"></div></div>\n<sc' 'ript>\nconst SCENE = ' + f'{scene_payload}' +
      ';\nconst worldEl = document.getElementById("world");\nSCENE.nodes.forEach((n, idx) =' '> {\n  const el = document.createElement("div");\n  el.className = "card";\n  el.sty'
      'le.left = `${n.x - 210}px`;\n  el.style.top = `${n.y - 110}px`;\n  const h2 = docume' 'nt.createElement("h2");\n  h2.textContent = n.label || n.id;\n  const bar = document'
      '.createElement("div");\n  bar.className = "hairline";\n  bar.style.background = n.ac' 'cent_hex || "#D6B46C";\n  el.appendChild(h2);\n  el.appendChild(bar);\n  worldEl.app'
      'endChild(el);\n});\nwindow.renderFrame = function renderFrame(frameIdx, totalFrames)' ' {\n  const idx = Math.max(0, Math.min(SCENE.camera.length - 1, Math.floor(frameIdx)'
      '));\n  const c = SCENE.camera[idx];\n  worldEl.style.transform = `translate3d(${-c.x' '}px, ${-c.y}px, ${c.z}px) scale(${c.zoom}) rotateZ(${c.rot_deg}deg) rotateX(${c.tilt'
      '_x}deg) rotateY(${c.tilt_y}deg)`;\n  return { frame: idx, total: totalFrames || SCEN' 'E.camera.length };\n};\nwindow.renderFrame(0, SCENE.camera.length);\n</script>\n</bo'
      'dy>\n</html>\n')), (out := Path(out_html)), out.parent.mkdir(parents=True, exist_ok=True), (raw := html.encode('utf-8')), out.write_bytes(raw))
    return {'html': str(out), 'frames': len(cam_frames), 'width': width, 'height': height, 'fps': fps, 'sha256': hashlib.sha256(raw).hexdigest()}
def _hex_to_bgr(code: str, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    h = code.strip().lstrip('#')
    if len(h) != 6:
        return fallback
    try:
        r, g, b = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        return (b, g, r)
    except ValueError:
        return fallback
def _render_cpu_pose(width: int, height: int, pose: dict[str, float], nodes: Sequence[CameraNode], bg_bgr: tuple[int, int, int], fg_bgr: tuple[int, int, int]) -> np.ndarray:
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    _ = ((xn := (xx / float(max(1, width)))), (yn := (yy / float(max(1, height)))), (cx := (0.5 - float(pose['x']) / float(max(1, width * 3)))), (cy := (0.42 - float(pose['y'])
      / float(max(1, height * 3)))), (rad := np.sqrt((xn - cx) ** 2 + (yn - cy) ** 2)), (glow := (np.clip(1.0 - rad * 1.35, 0.0, 1.0) ** 1.8)), (img := np.zeros((height, width, 3)
      , dtype=np.float32)))
    for c in range(3):
        hi = min(255.0, bg_bgr[c] + 54.0)
        img[:, :, c] = bg_bgr[c] * (1.0 - glow) + hi * glow
    frame, (cam_x, cam_y), zoom, rot_rad = (np.clip(img, 0, 255).astype(np.uint8), (float(pose['x']), float(pose['y'])), float(pose['zoom']), math.radians(float(pose['rot_deg'])))
    (cos_r, sin_r), (half_w, half_h) = ((math.cos(rot_rad), math.sin(rot_rad)), (width * 0.5, height * 0.5))
    for idx, node in enumerate(nodes):
        _ = ((dx := ((node.x - cam_x) * zoom)), (dy := ((node.y - cam_y) * zoom)), (rx := (dx * cos_r - dy * sin_r)), (ry := (dx * sin_r + dy * cos_r)), (sx := int(round(half_w +
          rx))), (sy := int(round(half_h + ry))), (card_w := max(40, int(round(width * 0.52 * zoom)))), (card_h := max(32, int(round(height * 0.16 * zoom)))))
        (x0, y0), (x1, y1) = ((sx - card_w // 2, sy - card_h // 2), (sx + card_w // 2, sy + card_h // 2))
        if x1 < 0 or y1 < 0 or x0 >= width or (y0 >= height):
            continue
        _ = ((acc_bgr := _hex_to_bgr(node.accent_hex, (108, 180, 214))), cv2.rectangle(frame, (x0, y0), (x1, y1), (28, 30, 38), -1), cv2.rectangle(frame, (x0, y0), (x1, y1),
          acc_bgr, 2), cv2.line(frame, (x0 + 20, y1 - 20), (min(x1 - 20, x0 + 20 + int(card_w * 0.35)), y1 - 20), acc_bgr, 3), cv2.circle(frame, (x1 - 36, y0 + 36), max(8, int(
          14 * zoom)), acc_bgr, -1), (lbl := (node.label or node.id)[:24]), cv2.putText(frame, lbl, (x0 + 20, y0 + max(32, card_h // 2)), cv2.FONT_HERSHEY_SIMPLEX, max(0.45,
          0.72 * zoom * (width / 720.0)), fg_bgr, 2, cv2.LINE_AA))
        if idx + 1 < len(nodes):
            _ = ((nxt := nodes[idx + 1]), (ndx := ((nxt.x - cam_x) * zoom)), (ndy := ((nxt.y - cam_y) * zoom)), (nsx := int(round(half_w + ndx * cos_r - ndy * sin_r))), (
              nsy := int(round(half_h + ndx * sin_r + ndy * cos_r))), cv2.line(frame, (sx, sy), (nsx, nsy), (70, 76, 90), 1, cv2.LINE_AA))
    return frame
def render_shotcraft(plan_path: Path, out_mp4: Path, *, renderer: Literal['auto', 'html_playwright', 'cpu_canvas']='auto', subframes: int=1, export_remotion_dir: Path |
  None=None) -> dict[str, Any]:
    _ = ((plan := json.loads(Path(plan_path).read_text(encoding='utf-8'))), (width := int(plan.get('width', 540))), (height := int(plan.get('height', 960))), (fps := int(plan.get(
      'fps', 24))), (bg_bgr := _hex_to_bgr(str(plan.get('bg_hex', '#101216')), (22, 18, 16))), (fg_bgr := _hex_to_bgr(str(plan.get('fg_hex', '#FAF6EE')), (238, 246, 250))), (
      nodes := [CameraNode.model_validate(n) for n in plan.get('nodes', [])]))
    if not nodes:
        raise ValueError("shotcraft plan requires at least one entry in 'nodes'")
    _ = ((cam_frames := compile_onetake_camera(nodes, fps=fps)), (sub := max(1, min(4, int(subframes)))), (out := Path(out_mp4)), out.parent.mkdir(parents=True, exist_ok=True), (
      html_info := build_shotcraft_html(plan, out.with_suffix('.shotcraft.html'))), (fallback_reason := ''))
    if renderer == 'html_playwright':
        _ = ((chosen := 'cpu_canvas_fallback'), (fallback_reason := 'Playwright headless Chromium is unavailable in offline CPU mode; emitted determinist'
          'ic HTML and rendered cpu_canvas_fallback.'))
    else:
        chosen = 'cpu_canvas'
    _ = ((fourcc := cv2.VideoWriter_fourcc(*'mp4v')), (vw := cv2.VideoWriter(str(out), fourcc, float(fps), (width, height))))
    if not vw.isOpened():
        raise RuntimeError(f'failed to open VideoWriter for {out}')
    try:
        n_total = len(cam_frames)
        for i in range(n_total):
            if sub == 1 or i == n_total - 1:
                fr = _render_cpu_pose(width, height, cam_frames[i], nodes, bg_bgr, fg_bgr)
            else:
                acc, (p0, p1) = (np.zeros((height, width, 3), dtype=np.float32), (cam_frames[i], cam_frames[i + 1]))
                for s in range(sub):
                    _ = ((alpha := (s / float(sub))), (interp := {k: p0[k] + (p1[k] - p0[k]) * alpha for k in p0}))
                    acc += _render_cpu_pose(width, height, interp, nodes, bg_bgr, fg_bgr).astype(np.float32)
                fr = np.clip(acc / float(sub), 0, 255).astype(np.uint8)
            vw.write(fr)
    finally:
        vw.release()
    remotion_file = None
    if export_remotion_dir is not None:
        from reelforge.export.opencut_remotion import to_remotion_props_v2
        _ = ((rdir := Path(export_remotion_dir)), rdir.mkdir(parents=True, exist_ok=True), (rprops := to_remotion_props_v2(width=width, height=height, fps=fps,
          duration_frames=len(cam_frames), camera_keyframes=cam_frames, shot_recipes=[_RECIPE_BY_ID.get(n.recipe_id, {'id': n.recipe_id}) for n in nodes], spring_curves={n.id:
          MOTION_ARCHETYPES[n.archetype].to_dict() for n in nodes}, composition_id=str(plan.get('composition_id', 'ReelForgeShotcraft')))), (rpath := (
          rdir / 'remotion_props_v2.json')), rpath.write_text(json.dumps(rprops, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'), (remotion_file := str(rpath)))
    return {'status': 'HOLD', 'renderer': chosen, 'fallback_reason': fallback_reason, 'video': str(out), 'html': html_info['html'], 'width': width, 'height': height, 'fps': fps,
      'frames': len(cam_frames), 'subframes': sub, 'remotion_v2': remotion_file, 'sha256': hashlib.sha256(out.read_bytes()).hexdigest()}
def main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge shotcraft', description='Shotcraft 36-recipe choreographer, One-Take continuous camera & deterministic HTML-t'
      'o-Video renderer.')), ap.add_argument('plan', nargs='?', type=Path, help='path to Shotcraft plan JSON'), ap.add_argument('--list-recipes', action='store_true',
      help='list all 36 Shot Recipe cards'), ap.add_argument('--category', default='', help='filter recipes by category'), ap.add_argument('--out', type=Path, default=None,
      help='output MP4 path when rendering a plan'), ap.add_argument('--renderer', choices=('auto', 'html_playwright', 'cpu_canvas'), default='auto'), ap.add_argument(
      '--subframes', type=int, default=1, help='temporal motion-blur subframes [1..4]'), ap.add_argument('--export-remotion', type=Path, default=None,
      help='optional directory to export Remotion v2 props'), ap.add_argument('--json', action='store_true', dest='as_json', help='emit JSON output'), (args := ap.parse_args(argv)
      ))
    try:
        if args.list_recipes or args.plan is None:
            return ((recs := list_shot_recipes(category=args.category or None)), (payload := {'total_recipes': len(recs), 'categories': list(_RECIPE_CATEGORIES), 'recipes': recs})
              , print(json.dumps(payload, ensure_ascii=False, indent=2)), 0)[-1]
        if args.out is None:
            raise ValueError('--out CLIP.mp4 is required when rendering a plan')
        return ((res := render_shotcraft(args.plan, args.out, renderer=args.renderer, subframes=args.subframes, export_remotion_dir=args.export_remotion)), print(json.dumps(res,
          ensure_ascii=False, indent=2)), 0)[-1]
    except (ValueError, OSError, json.JSONDecodeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
