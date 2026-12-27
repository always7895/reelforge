"""ReelForge v6.3.0 Module (b): 12-Principle Damped Spring Physics, Shotcraft 36 Recipes, One-Take Camera & Remotion v2 tests."""
from __future__ import annotations

import json
import math
from pathlib import Path

from reelforge import cli
from reelforge.media import probe
from reelforge.motion import (
    ANIMATION_PRINCIPLES,
    MOTION_ARCHETYPES,
    SHOT_RECIPES,
    CameraNode,
    SpringConfig,
    build_shotcraft_html,
    compile_onetake_camera,
    cubic_bezier,
    list_shot_recipes,
    principle_curve,
    render_shotcraft,
    spring_eval,
    stagger_offsets,
)
from reelforge.qa.enforced_rules import lint_web_renderer


def test_damped_spring_physics_and_12_principles_deterministic():
    # Analytical start & convergence
    cfg_over = SpringConfig(stiffness=220.0, damping=36.0, mass=1.0)
    assert spring_eval(0.0, cfg_over) == 0.0
    assert abs(spring_eval(2.5, cfg_over) - 1.0) < 1e-3
    # Overdamped spring never overshoots > 1.0
    samples_over = [spring_eval(t * 0.05, cfg_over) for t in range(40)]
    assert max(samples_over) <= 1.0 + 1e-6

    # Underdamped bouncy spring overshoots > 1.0 cleanly
    cfg_bouncy = MOTION_ARCHETYPES["bouncy"]
    samples_bouncy = [spring_eval(t * 0.02, cfg_bouncy) for t in range(80)]
    assert max(samples_bouncy) > 1.05
    # Bit-exact determinism
    assert [spring_eval(t * 0.02, cfg_bouncy) for t in range(80)] == samples_bouncy

    # All 12 animation principles & cubic_bezier & stagger modes
    assert len(ANIMATION_PRINCIPLES) == 12
    for p in ANIMATION_PRINCIPLES:
        v0 = principle_curve(p, 0.0)
        v5 = principle_curve(p, 0.5)
        v1 = principle_curve(p, 1.0)
        assert all(math.isfinite(x) for x in (v0, v5, v1))
    assert principle_curve("anticipation", 0.11) < 0.0
    assert 0.0 <= cubic_bezier(0.42, 0.0, 0.58, 1.0, 0.5) <= 1.0
    assert stagger_offsets(4, step_s=0.05, mode="linear") == [0.0, 0.05, 0.1, 0.15]
    assert stagger_offsets(3, step_s=0.1, mode="center_out")[1] == 0.0


def test_shotcraft_36_recipes_onetake_html_determinism_and_cpu_render(tmp_path: Path, capsys):
    assert len(SHOT_RECIPES) == 36
    assert len(list_shot_recipes(category="hero_reveal")) == 4

    nodes = [
        CameraNode(id="n1", x=0.0, y=0.0, zoom=1.0, duration_frames=12, recipe_id="hero_push_in", archetype="editorial", label="Launch"),
        CameraNode(id="n2", x=220.0, y=-90.0, zoom=1.25, duration_frames=12, recipe_id="orbit_smooth_arc", archetype="smooth", label="Craft"),
        CameraNode(id="n3", x=0.0, y=0.0, zoom=1.0, duration_frames=12, recipe_id="loop_return_origin", archetype="editorial", label="Loop"),
    ]
    cam = compile_onetake_camera(nodes, fps=12)
    assert len(cam) == 36
    # Verify smooth continuity across beat boundary (no teleport jump between frame 11 and 12)
    jump_x = abs(cam[12]["x"] - cam[11]["x"])
    assert jump_x < 65.0

    plan_path = tmp_path / "plan.json"
    plan_obj = {
        "width": 360,
        "height": 640,
        "fps": 12,
        "nodes": [n.model_dump(mode="json") for n in nodes],
    }
    plan_path.write_text(json.dumps(plan_obj), encoding="utf-8")

    # Deterministic HTML passes web_renderer lint (0 Date/Math.random/rAF)
    html_dir = tmp_path / "html_check"
    html_info = build_shotcraft_html(plan_obj, html_dir / "scene.html")
    assert Path(html_info["html"]).is_file()
    # Extract inline script into .js to verify via lint_web_renderer
    html_txt = Path(html_info["html"]).read_text(encoding="utf-8")
    js_src = html_txt.split("<script>", 1)[1].split("</script>", 1)[0]
    (html_dir / "scene.js").write_text(js_src, encoding="utf-8")
    assert lint_web_renderer(html_dir)["verdict"] == "PASS"

    # Offline pure-CPU render + Remotion v2 pure-data props export
    out_mp4 = tmp_path / "shotcraft.mp4"
    rem_dir = tmp_path / "remotion_out"
    res = render_shotcraft(plan_path, out_mp4, renderer="cpu_canvas", subframes=2, export_remotion_dir=rem_dir)
    assert out_mp4.is_file() and res["frames"] == 36 and res["status"] == "HOLD"
    info = probe(out_mp4)
    assert (info["width"], info["height"], info["frames"]) == (360, 640, 36)

    rem_props = json.loads((rem_dir / "remotion_props_v2.json").read_text(encoding="utf-8"))
    assert rem_props["schema"] == "reelforge.remotion.props.v2"
    assert len(rem_props["cameraKeyframes"]) == 36 and len(rem_props["shotRecipes"]) == 3

    # CLI check
    assert cli.main(["shotcraft", "--list-recipes", "--json"]) == 0
    cli_recs = json.loads(capsys.readouterr().out)
    assert cli_recs["total_recipes"] == 36

    # Regression: short 4-frame beats @ 24fps must converge cleanly to target with zero seam jump
    short_nodes = [
        CameraNode(id="s1", x=0.0, y=0.0, zoom=1.0, duration_frames=4),
        CameraNode(id="s2", x=400.0, y=-120.0, zoom=1.3, duration_frames=4),
        CameraNode(id="s3", x=100.0, y=50.0, zoom=1.0, duration_frames=4),
    ]
    short_cam = compile_onetake_camera(short_nodes, fps=24)
    assert len(short_cam) == 12
    assert abs(short_cam[7]["x"] - 400.0) < 1e-3
    assert abs(short_cam[8]["x"] - short_cam[7]["x"]) < 1e-3

    # Regression: explicit html_playwright honestly reports cpu_canvas_fallback + fallback_reason
    fb_res = render_shotcraft(plan_path, tmp_path / "fb.mp4", renderer="html_playwright")
    assert fb_res["renderer"] == "cpu_canvas_fallback" and fb_res["fallback_reason"]
