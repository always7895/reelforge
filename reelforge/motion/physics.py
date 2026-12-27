"""Closed-form damped harmonic spring physics and parameterized 12 animation principles (pure Python/NumPy).

Clean-Room deterministic motion math (zero randomness, zero wall-clock calls):
  - Exact analytical 2nd-order damped spring solver (`stiffness`, `damping`, `mass`, `initial_velocity`)
  - 5 canonical brand motion archetypes (`snappy`, `smooth`, `bouncy`, `editorial`, `mechanical`)
  - Parameterized 12 animation principles (`anticipation`, `overshoot`, `follow_through`, `slow_in_out`,
    `arc`, `squash_stretch`, `secondary_drag`, `staging`, `exaggeration`, `timing`, `appeal`, `solid_pose`)
  - Stagger cascade scheduling (`linear`, `ease_out`, `center_out`)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

MotionArchetype = Literal["snappy", "smooth", "bouncy", "editorial", "mechanical"]
PrincipleName = Literal[
    "anticipation",
    "overshoot",
    "follow_through",
    "slow_in_out",
    "arc",
    "squash_stretch",
    "secondary_drag",
    "staging",
    "exaggeration",
    "timing",
    "appeal",
    "solid_pose",
]

ANIMATION_PRINCIPLES: tuple[PrincipleName, ...] = (
    "anticipation",
    "overshoot",
    "follow_through",
    "slow_in_out",
    "arc",
    "squash_stretch",
    "secondary_drag",
    "staging",
    "exaggeration",
    "timing",
    "appeal",
    "solid_pose",
)


@dataclass(frozen=True)
class SpringConfig:
    """Parameters of a 2nd-order damped spring moving from 0.0 to 1.0."""

    stiffness: float = 260.0
    damping: float = 24.0
    mass: float = 1.0
    initial_velocity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


MOTION_ARCHETYPES: dict[MotionArchetype, SpringConfig] = {
    "snappy": SpringConfig(stiffness=420.0, damping=32.0, mass=1.0),
    "smooth": SpringConfig(stiffness=180.0, damping=26.0, mass=1.0),
    "bouncy": SpringConfig(stiffness=300.0, damping=14.0, mass=1.0),
    "editorial": SpringConfig(stiffness=140.0, damping=24.0, mass=1.15),
    "mechanical": SpringConfig(stiffness=520.0, damping=46.0, mass=1.0),
}


def spring_eval(t_s: float, cfg: SpringConfig | None = None) -> float:
    """Closed-form analytical response x(t) for a spring settling from 0.0 -> 1.0.

    Solves m * x'' + c * x' + k * (x - 1) = 0 with x(0) = 0, x'(0) = initial_velocity.
    Bit-exact deterministic across platforms for identical inputs.
    """
    if t_s <= 0.0:
        return 0.0
    c = cfg or SpringConfig()
    k = max(1e-6, float(c.stiffness))
    d = max(0.0, float(c.damping))
    m = max(1e-6, float(c.mass))
    v0 = float(c.initial_velocity)

    # Shift variable u(t) = x(t) - 1, so u(0) = -1, u'(0) = v0
    w0 = math.sqrt(k / m)
    zeta = d / (2.0 * math.sqrt(k * m))
    u0 = -1.0

    if zeta < 1.0 - 1e-9:  # Underdamped (overshoot / bounce)
        wd = w0 * math.sqrt(1.0 - zeta * zeta)
        decay = math.exp(-zeta * w0 * t_s)
        a = u0
        b = (v0 + zeta * w0 * u0) / wd
        u = decay * (a * math.cos(wd * t_s) + b * math.sin(wd * t_s))
    elif zeta > 1.0 + 1e-9:  # Overdamped (no overshoot)
        s = math.sqrt(zeta * zeta - 1.0)
        r1 = -w0 * (zeta - s)
        r2 = -w0 * (zeta + s)
        c2 = (v0 - r1 * u0) / (r2 - r1)
        c1 = u0 - c2
        u = c1 * math.exp(r1 * t_s) + c2 * math.exp(r2 * t_s)
    else:  # Critically damped
        decay = math.exp(-w0 * t_s)
        u = decay * (u0 + (v0 + w0 * u0) * t_s)

    return float(1.0 + u)


def cubic_bezier(p1x: float, p1y: float, p2x: float, p2y: float, progress: float) -> float:
    """Evaluate 1D cubic-bezier easing curve y(t) for normalized progress in [0, 1]."""
    x = max(0.0, min(1.0, float(progress)))
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0

    # Newton-Raphson with bisection fallback to find parametric u such that Bx(u) == x
    lo, hi, u = 0.0, 1.0, x
    for _ in range(12):
        inv = 1.0 - u
        bx = 3.0 * inv * inv * u * p1x + 3.0 * inv * u * u * p2x + u * u * u
        err = bx - x
        if abs(err) < 1e-6:
            break
        dbx = 3.0 * inv * inv * p1x + 6.0 * inv * u * (p2x - p1x) + 3.0 * u * u * (1.0 - p2x)
        if err > 0.0:
            hi = u
        else:
            lo = u
        if abs(dbx) > 1e-6:
            cand = u - err / dbx
            u = cand if (lo <= cand <= hi) else 0.5 * (lo + hi)
        else:
            u = 0.5 * (lo + hi)
    inv = 1.0 - u
    return float(3.0 * inv * inv * u * p1y + 3.0 * inv * u * u * p2y + u * u * u)


def principle_curve(
    principle: PrincipleName,
    progress: float,
    *,
    strength: float = 0.18,
) -> float:
    """Map normalized progress in [0, 1] through one of the 12 animation principles."""
    p = max(0.0, min(1.0, float(progress)))
    s = max(0.0, min(0.65, float(strength)))
    if principle == "anticipation":
        # Small wind-up pull back in first 22% before accelerating forward to 1.0
        if p < 0.22:
            u = p / 0.22
            return float(-s * math.sin(u * math.pi))
        u = (p - 0.22) / 0.78
        return cubic_bezier(0.20, 0.0, 0.20, 1.0, u)
    if principle == "overshoot":
        return float(1.0 - math.exp(-5.5 * p) * math.cos(p * math.pi * (1.0 + 1.5 * s)) * (1.0 - p))
    if principle == "follow_through":
        # Slight phase-lagged settle curve
        lagged = max(0.0, (p - 0.08) / 0.92)
        return float(cubic_bezier(0.16, 1.0, 0.30, 1.0, lagged) + s * 0.25 * math.sin(lagged * math.pi * 2.0) * (1.0 - lagged))
    if principle == "slow_in_out":
        return cubic_bezier(0.42, 0.0, 0.58, 1.0, p)
    if principle == "arc":
        # Smooth arc lift envelope peaking cleanly at mid-travel
        return float(math.sin(p * math.pi) * (0.5 + s))
    if principle == "squash_stretch":
        # Volume-preserving stretch factor deviation around 1.0 (returns signed delta)
        return float(s * math.sin(p * math.pi * 2.0) * (1.0 - 0.5 * p))
    if principle == "secondary_drag":
        return cubic_bezier(0.25, 0.10, 0.25, 1.0, max(0.0, (p - 0.12) / 0.88))
    if principle == "staging":
        # Hold crisp attention plateau in [0.18, 0.82]
        if p < 0.18:
            return cubic_bezier(0.22, 1.0, 0.36, 1.0, p / 0.18)
        if p > 0.82:
            return 1.0
        return 1.0
    if principle == "exaggeration":
        return cubic_bezier(0.15, 0.85 + s * 0.6, 0.25, 1.0, p)
    if principle == "timing":
        return cubic_bezier(0.65, 0.0, 0.35, 1.0, p)
    if principle == "appeal":
        return cubic_bezier(0.22, 1.0, 0.36, 1.0, p)
    if principle == "solid_pose":
        return float(0.5 - 0.5 * math.cos(p * math.pi))
    raise ValueError(f"unknown animation principle: {principle!r}")


def stagger_offsets(
    count: int,
    *,
    step_s: float = 0.06,
    mode: Literal["linear", "ease_out", "center_out"] = "ease_out",
) -> list[float]:
    """Generate deterministic element cascade start offsets in seconds."""
    if count <= 0:
        return []
    if count == 1:
        return [0.0]
    step = max(0.0, float(step_s))
    total = step * (count - 1)
    if mode == "linear":
        return [round(i * step, 6) for i in range(count)]
    if mode == "ease_out":
        return [round(total * (1.0 - (1.0 - i / float(count - 1)) ** 1.6), 6) for i in range(count)]
    if mode == "center_out":
        mid = (count - 1) / 2.0
        max_d = max(mid, 1.0)
        return [round(total * (abs(i - mid) / max_d), 6) for i in range(count)]
    raise ValueError(f"unknown stagger mode: {mode!r}")
