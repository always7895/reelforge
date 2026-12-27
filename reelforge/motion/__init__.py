"""Deterministic motion physics (12 animation principles & damped springs) and Shotcraft continuous-camera engine."""
from __future__ import annotations

from reelforge.motion.physics import (
    ANIMATION_PRINCIPLES,
    MOTION_ARCHETYPES,
    SpringConfig,
    cubic_bezier,
    principle_curve,
    spring_eval,
    stagger_offsets,
)
from reelforge.motion.shotcraft import (
    SHOT_RECIPES,
    CameraNode,
    build_shotcraft_html,
    compile_onetake_camera,
    list_shot_recipes,
    render_shotcraft,
)

__all__ = [
    "ANIMATION_PRINCIPLES",
    "CameraNode",
    "MOTION_ARCHETYPES",
    "SHOT_RECIPES",
    "SpringConfig",
    "build_shotcraft_html",
    "compile_onetake_camera",
    "cubic_bezier",
    "list_shot_recipes",
    "principle_curve",
    "render_shotcraft",
    "spring_eval",
    "stagger_offsets",
]
