"""Tests for ReelForge v3.1.0 Phase C1 & D1: canvas2d, StylePack registry, native_size, ComfyUI refs/rights, threejs 1:1."""
from __future__ import annotations

import json
import threading
from dataclasses import FrozenInstanceError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import privacy_scan as ps
import pytest
from conftest import ROOT, needs_ffmpeg

from reelforge import styles
from reelforge.backends import canvas2d
from reelforge.backends.base import BackendError, JobSpec, SourceRef, StartEndFrameSpec, cache_key
from reelforge.backends.canvas2d import Canvas2DBackend, Canvas2DSpec, mode_workflow_hash, painter
from reelforge.backends.comfy_custom import ComfyCustomBackend, values
from reelforge.backends.comfy_remote import ComfyRemoteBackend
from reelforge.backends.registry import BACKENDS, native_size, ready, uses_local_gpu
from reelforge.backends.threejs_fx import SIZES, SceneSpec, ThreeJsBackend
from reelforge.media import decode, probe, write_image
from reelforge.post.transitions import Transition
from reelforge.qa import declarative_eval, enforced_rules, flash_gate, vqa_gate

FLOWS = ROOT / "examples/comfy_workflows"


# ==================== Invariants & Registry ====================
def test_procedural_cache_key_invariant_and_canvas2d_registered():
    j = JobSpec(id="a", project="p", kind="fx", params={"effect": "nebula"})
    assert cache_key("procedural", j, None) == "ab53146feccefead17c24ff57e30d076aa4aa60ea0b7bd5218dd2bfd4c4dabb3"

    assert "canvas2d" in BACKENDS
    info = BACKENDS["canvas2d"]
    assert (info.module, info.cls, info.free, info.commercial_use, info.lane, info.estimate_s) == (
        "canvas2d", "Canvas2DBackend", True, "allowed", "local", 8,
    )
    assert isinstance(ready("canvas2d"), bool)


@pytest.mark.parametrize("backend, kind, params, size, expected", [
    ("comfy_remote", "video", {"engine": "wan"}, (1080, 1920), (1072, 1920)),
    ("comfy_remote", "video", {"engine": "wan"}, (720, 1280), (720, 1280)),
    ("comfy_remote", "video", {"engine": "ltx"}, (720, 1280), (704, 1280)),
    ("comfy_remote", "video", {"engine": "ltx"}, (1080, 1920), (1056, 1920)),
    ("comfy_remote", "image", {}, (1080, 1080), (1072, 1072)),
    ("comfy_remote", "image", {}, (1080, 1920), (1072, 1920)),
    ("custom", "video", {"grid": 32}, (1080, 1920), (1056, 1920)),
    ("canvas2d", "fx", {}, (1080, 1920), (1080, 1920)),
    ("procedural", "fx", {}, (1080, 1920), (1080, 1920)),
])
def test_native_size_grid_alignment(backend, kind, params, size, expected):
    w, h = native_size(backend, kind, params, *size)
    assert (w, h) == expected
    assert w <= size[0] and h <= size[1]


def test_uses_local_gpu_and_ready_under_local_gpu_lock(monkeypatch):
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    monkeypatch.delenv("REELFORGE_COMFY_URL", raising=False)
    monkeypatch.delenv("REELFORGE_COMFY_LOCAL_URL", raising=False)
    monkeypatch.delenv("REELFORGE_SWARMUI_URL", raising=False)

    # Pure local-GPU backends always use local GPU and are blocked by ready()
    assert uses_local_gpu("comfy_local") is True and ready("comfy_local") is False
    assert uses_local_gpu("diffusers_local") is True and ready("diffusers_local") is False
    assert uses_local_gpu("canvas2d") is False and uses_local_gpu("comfy_remote") is False

    # custom defaults to local 127.0.0.1:8188 -> blocked when lock is on
    assert uses_local_gpu("custom") is True and ready("custom") is False

    # Remote HTTPS custom ComfyUI does NOT use local GPU and is NOT blocked by ready()
    monkeypatch.setenv("REELFORGE_COMFY_URL", "https://comfy.example.com")
    assert uses_local_gpu("custom") is False and ready("custom") is not False

    # Local loopback SwarmUI uses local GPU -> blocked; remote HTTPS SwarmUI does not -> ready
    monkeypatch.setenv("REELFORGE_SWARMUI_URL", "http://127.0.0.1:7801")
    assert uses_local_gpu("swarmui") is True and ready("swarmui") is False
    monkeypatch.setenv("REELFORGE_SWARMUI_URL", "https://swarm.example.com")
    assert uses_local_gpu("swarmui") is False and ready("swarmui") is True


# ==================== Canvas2D Backend ====================
def test_canvas2d_mode_workflows_are_isolated_and_deterministic(tmp_path):
    b = Canvas2DBackend(tmp_path)
    modes = ("stick_figure", "manga_motion", "ken_burns_25d", "flat_infographic")
    hashes = {}
    for m in modes:
        j = JobSpec(id="j1", project="p", kind="fx", width=360, height=640, fps=24, num_frames=12, seed=7, params={"mode": m})
        w1 = b.workflow(j)
        w2 = b.workflow(j)
        assert w1 == w2 == mode_workflow_hash(m) and m in w1
        hashes[m] = w1
        # Determinism check: identical frames across two independent painters
        p1 = painter(Canvas2DSpec(mode=m), 360, 640, 7, duration_s=0.5)
        p2 = painter(Canvas2DSpec(mode=m), 360, 640, 7, duration_s=0.5)
        assert np.array_equal(p1(0, 24), p2(0, 24))
        assert np.array_equal(p1(6, 24), p2(6, 24))
    assert len(set(hashes.values())) == 4


@needs_ffmpeg
@pytest.mark.parametrize("pose", ["walk", "wave", "point_board", "think", "jump", "talk"])
def test_canvas2d_stick_figure_poses_and_canvases(tmp_path, pose):
    b = Canvas2DBackend(tmp_path)
    job = JobSpec(
        id=f"sf_{pose}", project="p", kind="fx", width=360, height=640, fps=24, num_frames=24, seed=42,
        params={"mode": "stick_figure", "pose": pose, "canvas": "whiteboard_paper", "boil_hz": 8.0, "stroke_progress": 1.0},
    )
    res = b.submit(job)
    assert res.status == "succeeded" and probe(res.outputs[0])["frames"] == 24
    # Verify frames actually move
    frames = list(decode(res.outputs[0], 180, 320, gray=True))
    diffs = [float(np.abs(b_.astype(np.int16) - a_).mean()) for a_, b_ in zip(frames, frames[1:])]
    assert max(diffs) > 0.4


@needs_ffmpeg
def test_canvas2d_stick_figure_whiteboard_variance_grid_drift_and_chalkboard_luma(tmp_path):
    # 1. whiteboard_paper background fiber variance <= 3.5 at 180x320
    p_wb = painter(Canvas2DSpec(mode="stick_figure", canvas="whiteboard_paper", boil_hz=8.0), 360, 640, 11, duration_s=1.0)
    f0_gray = cv2.cvtColor(cv2.resize(p_wb(0, 24), (180, 320), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Sample top clean paper strip (y in 0..48) in 8x8 tiles
    tile_vars = [float(f0_gray[y:y + 8, x:x + 8].var()) for y in range(0, 48, 8) for x in range(0, 176, 8)]
    assert max(tile_vars) <= 3.5

    # 2. grid_paper drifts across time
    p_gr = painter(Canvas2DSpec(mode="stick_figure", canvas="grid_paper", boil_hz=0.0), 360, 640, 11, duration_s=1.0)
    g0 = p_gr(0, 24)[:40, :80]
    g12 = p_gr(12, 24)[:40, :80]
    assert not np.array_equal(g0, g12)

    # 3. chalkboard luma >= 30 and never trips black_frames
    b = Canvas2DBackend(tmp_path)
    j_chalk = JobSpec(
        id="chalk", project="p", kind="fx", width=360, height=640, fps=24, num_frames=24, seed=5,
        params={"mode": "stick_figure", "canvas": "chalkboard", "pose": "point_board"},
    )
    out = b.submit(j_chalk).outputs[0]
    grays = np.stack(list(decode(out, 180, 320, gray=True)))
    assert float(grays.mean()) >= 30.0
    assert vqa_gate.black_frames(grays, 20, 40) == []


@needs_ffmpeg
def test_canvas2d_manga_motion_cadence_refs_and_flash_safe(tmp_path):
    # Create a clean synthetic input image for refs[0]
    img_path = tmp_path / "cel_ref.png"
    rng = np.random.default_rng(9)
    canvas = np.full((320, 180, 3), 210, np.uint8)
    cv2.circle(canvas, (90, 140), 55, (70, 110, 220), -1)
    cv2.rectangle(canvas, (30, 210), (150, 290), (45, 55, 85), -1)
    canvas = np.clip(canvas.astype(np.int16) + rng.integers(-6, 7, canvas.shape), 0, 255).astype(np.uint8)
    write_image(img_path, canvas)

    # Cadence=2 step-hold verification on raw frames
    spec2 = Canvas2DSpec(mode="manga_motion", cadence=2, speedlines="radial", speech_text="GO!")
    p2 = painter(spec2, 360, 640, 3, duration_s=1.5, src_img=canvas)
    assert np.array_equal(p2(0, 24), p2(1, 24))
    assert np.array_equal(p2(2, 24), p2(3, 24))
    assert not np.array_equal(p2(0, 24), p2(2, 24))

    # Full MP4 render with refs[0] AND without image (storyboard fallback), both flash_gate SAFE
    b = Canvas2DBackend(tmp_path)
    j_ref = JobSpec(
        id="manga_ref", project="p", kind="video", width=360, height=640, fps=24, num_frames=36, seed=3,
        refs=(SourceRef(path=img_path),),
        params={"mode": "manga_motion", "cadence": 2, "speedlines": "radial", "speech_text": "NEXT!"},
    )
    r_ref = b.submit(j_ref)
    assert r_ref.status == "succeeded" and probe(r_ref.outputs[0])["frames"] == 36
    assert flash_gate.run_gate(r_ref.outputs[0])["fails"] == []

    j_no_img = JobSpec(
        id="manga_gen", project="p", kind="fx", width=360, height=640, fps=24, num_frames=24, seed=4,
        params={"mode": "manga_motion", "cadence": 1, "speedlines": "diagonal"},
    )
    r_gen = b.submit(j_no_img)
    assert r_gen.status == "succeeded" and probe(r_gen.outputs[0])["frames"] == 24
    assert flash_gate.run_gate(r_gen.outputs[0])["fails"] == []


@needs_ffmpeg
@pytest.mark.parametrize("motion", ["push_in", "pull_out", "pan_lr", "parallax_depth", "specular_sweep"])
def test_canvas2d_ken_burns_25d_motions_and_synthetic_metadata(tmp_path, motion):
    b = Canvas2DBackend(tmp_path)
    img_path = tmp_path / "still.png"
    rng = np.random.default_rng(19)
    still = rng.integers(50, 210, (320, 180, 3), np.uint8)
    write_image(img_path, still)
    job = JobSpec(
        id=f"kb_{motion}", project="p", kind="video", width=360, height=640, fps=24, num_frames=24, seed=12,
        frames=StartEndFrameSpec.lock(img_path) if motion in ("push_in", "parallax_depth") else None,
        refs=(SourceRef(path=img_path),) if motion == "specular_sweep" else (),
        params={"mode": "ken_burns_25d", "motion": motion},
    )
    plan_res = b.plan(job)
    assert plan_res.metadata["motion_evidence"] == "synthetic"
    res = b.submit(job)
    assert res.status == "succeeded" and res.metadata["motion_evidence"] == "synthetic"
    assert probe(res.outputs[0])["frames"] == 24
    assert flash_gate.run_gate(res.outputs[0])["fails"] == []
    grays = np.stack(list(decode(res.outputs[0], 180, 320, gray=True)))
    assert vqa_gate.duplicate_frames(grays, 0.02, 0.05) == []


@needs_ffmpeg
@pytest.mark.parametrize("variant, size", [
    ("default", (360, 640)),
    ("title_split", (640, 360)),
    ("gauge", (360, 360)),
    ("checklist", (360, 640)),
    ("packshot", (360, 640)),
    ("storyboard_animatic", (640, 360)),
])
def test_canvas2d_flat_infographic_variants_and_aspects(tmp_path, variant, size):
    b = Canvas2DBackend(tmp_path)
    job = JobSpec(
        id=f"mg_{variant}", project="p", kind="fx", width=size[0], height=size[1], fps=24, num_frames=24, seed=8,
        params={"mode": "flat_infographic", "variant": variant, "title": "REELFORGE", "focal_mm": 50, "camera_move": "pan_right"},
    )
    res = b.submit(job)
    info = probe(res.outputs[0])
    assert (info["width"], info["height"], info["frames"]) == (size[0], size[1], 24)


# ==================== ComfyUI Custom Refs & Remote Rights ====================
def test_comfy_custom_ref_and_style_image_binding_and_upload(tmp_path, monkeypatch):
    ref1 = tmp_path / "char_sheet.png"
    ref2 = tmp_path / "style_palette.png"
    write_image(ref1, np.full((64, 64, 3), 120, np.uint8))
    write_image(ref2, np.full((64, 64, 3), 200, np.uint8))

    bind_ref = {
        "prompt": "6.inputs.text",
        "negative_prompt": "7.inputs.text",
        "seed": "3.inputs.seed",
        "width": "5.inputs.width",
        "height": "5.inputs.height",
        "ref_image": "12.inputs.image",
    }
    job1 = JobSpec(
        id="anime1", project="p", kind="image", prompt="cel hero portrait", width=64, height=64, seed=5,
        refs=(SourceRef(path=ref1),),
        params={"workflow": str(FLOWS / "anime_cel_ref_api.json"), "bind": bind_ref},
    )
    vals1 = values(job1)
    assert vals1["ref_image"].startswith("reelforge_ref_") and "char_sheet" not in vals1["ref_image"]
    assert vals1["style_image"] == vals1["ref_image"]  # falls back to refs[0] when only 1 ref

    job2 = job1.model_copy(update={"refs": (SourceRef(path=ref1), SourceRef(path=ref2))})
    vals2 = values(job2)
    assert vals2["ref_image"] != vals2["style_image"]

    # Missing refs when bind asks for ref_image raises BackendError
    job_no_ref = job1.model_copy(update={"refs": ()})
    with pytest.raises(BackendError, match="no reference image"):
        ComfyCustomBackend(tmp_path).plan(job_no_ref)

    # Plan binds ref_image cleanly into anime_cel_ref_api.json
    planned = ComfyCustomBackend(tmp_path).plan(job1).metadata["workflow"]
    assert planned["12"]["inputs"]["image"] == vals1["ref_image"]

    # Also verify blockbuster_t2i_i2v_api.json plans cleanly
    bb_bind = {
        "prompt": "6.inputs.text", "seed": "3.inputs.seed", "width": "55.inputs.width",
        "height": "55.inputs.height", "frames": "55.inputs.length", "image": "52.inputs.image",
    }
    bb_job = JobSpec(
        id="bb1", project="p", kind="video", prompt="anamorphic street rain", width=64, height=64, num_frames=9,
        frames=StartEndFrameSpec.lock(ref1),
        params={"workflow": str(FLOWS / "blockbuster_t2i_i2v_api.json"), "bind": bb_bind, "frame_step": 4},
    )
    bb_wf = ComfyCustomBackend(tmp_path).plan(bb_job).metadata["workflow"]
    assert bb_wf["52"]["inputs"]["image"].startswith("reelforge_") and bb_wf["55"]["inputs"]["length"] == 9

    # End-to-end mock ComfyUI server verifies /upload/image receives ref_image
    known = {n["class_type"]: {} for n in json.loads((FLOWS / "anime_cel_ref_api.json").read_text(encoding="utf-8")).values()}
    seen = {"uploads": [], "graph": None}
    png_bytes = ref1.read_bytes()

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            if self.path == "/upload/image":
                seen["uploads"].append(body.decode("latin1"))
            elif self.path == "/prompt":
                seen["graph"] = json.loads(body)["prompt"]
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"prompt_id": "p_ref", "node_errors": {}}')

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            if self.path == "/object_info":
                self.wfile.write(json.dumps(known).encode())
            elif self.path.startswith("/history"):
                hist = {"p_ref": {"status": {"status_str": "success"}, "outputs": {"9": {"images": [{"filename": "0.png", "subfolder": "", "type": "output"}]}}}}
                self.wfile.write(json.dumps(hist).encode())
            else:
                self.wfile.write(png_bytes)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        # Verify local GPU lock still blocks loopback ComfyCustomBackend when REELFORGE_DISABLE_LOCAL_GPU=1
        monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
        b_locked = ComfyCustomBackend(tmp_path / "locked", url=f"http://127.0.0.1:{srv.server_port}", poll_s=0.01)
        with pytest.raises(BackendError, match="local GPU is disabled"):
            b_locked.submit(job1)

        # Bypass local flag ONLY to exercise the fake Python HTTP mock server without touching any GPU
        b = ComfyCustomBackend(tmp_path / "out", url=f"http://127.0.0.1:{srv.server_port}", poll_s=0.01)
        b.local = False
        res = b.submit(job1)
        assert res.status == "succeeded" and len(seen["uploads"]) == 1
        assert vals1["ref_image"] in seen["uploads"][0]
        assert seen["graph"]["12"]["inputs"]["image"] == vals1["ref_image"]

        # Two distinct refs bound to ref_image and style_image upload both files
        wf_two = tmp_path / "two_refs.json"
        g_two = json.loads((FLOWS / "anime_cel_ref_api.json").read_text(encoding="utf-8"))
        g_two["15"] = {"inputs": {"image": "style_ref.png"}, "class_type": "LoadImage"}
        wf_two.write_text(json.dumps(g_two), encoding="utf-8")
        bind_two = {**bind_ref, "style_image": "15.inputs.image"}
        job_two = job2.model_copy(update={"id": "anime2", "params": {"workflow": str(wf_two), "bind": bind_two}})
        seen["uploads"].clear()
        res2 = b.submit(job_two)
        assert res2.status == "succeeded" and len(seen["uploads"]) == 2
        assert vals2["ref_image"] in seen["uploads"][0] and vals2["style_image"] in seen["uploads"][1]
        assert seen["graph"]["12"]["inputs"]["image"] == vals2["ref_image"]
        assert seen["graph"]["15"]["inputs"]["image"] == vals2["style_image"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_comfy_remote_flux_schnell_rights(tmp_path):
    b = ComfyRemoteBackend(tmp_path)
    img_default = JobSpec(id="i1", project="p", kind="image", prompt="ceramic cup", width=512, height=512)
    r = b.rights(img_default)
    assert r is not None
    assert r["commercial_use"] == "allowed"
    assert r["license_id"] == "Apache-2.0"
    assert r["license_url"] == "https://huggingface.co/black-forest-labs/FLUX.1-schnell"

    img_override = JobSpec(id="i2", project="p", kind="image", prompt="ceramic cup", width=512, height=512,
                           params={"files": {"ckpt": "custom_nc.safetensors"}})
    assert b.rights(img_override) is None

    vid = JobSpec(id="v1", project="p", kind="video", prompt="steam rises", width=512, height=512, num_frames=5)
    assert b.rights(vid) is None


# ==================== Three.js 1:1 Support ====================
def test_threejs_1_to_1_aspect_and_plan(tmp_path):
    assert SIZES["1:1"] == (1080, 1080)
    spec = SceneSpec(aspect="1:1")
    resolved = spec.resolve()
    assert (resolved["width"], resolved["height"]) == (1080, 1080)
    job = JobSpec(id="sq1", project="p", kind="fx", width=1080, height=1080, fps=24, num_frames=48, seed=1)
    planned = ThreeJsBackend(tmp_path).plan(job)
    assert planned.status == "planned" and planned.metadata["spec"]["aspect"] == "1:1"


# ==================== StylePack Registry ====================
def test_styles_registry_all_8_packs_aliases_safe_areas_and_cli(monkeypatch, capsys):
    packs = styles.list_styles()
    assert len(packs) == 22
    ids = [p.id for p in packs]
    assert ids == [
        "blockbuster", "commercial_ad", "motion_2d", "cgi_3d",
        "anime_cel", "stick_whiteboard", "fresh_pastel", "storybook_25d",
        "vox_documentary", "noir_mystery", "podcast_split", "kinetic_editorial",
        "claymation_stopmo", "faceless_split", "saas_demo", "kinetic_lyric", "donghua_3d",
        "hi_bit_pixel", "live2d_vtuber", "product_cinema_3d", "spatial_scan_3d", "procedural_mocap",
    ]
    for p in packs:
        # Frozen dataclass
        with pytest.raises(FrozenInstanceError):
            p.grain = 9.9  # type: ignore[misc]
        # Valid Canvas2DSpec params
        spec = Canvas2DSpec(**p.canvas2d_params)
        assert spec.mode == p.canvas2d_mode
        # Valid transitions and compliance suite
        for tr in p.transitions:
            Transition(kind=tr)
        declarative_eval.load_suite(p.suite)
        # Zero hype claims & zero banned prompt filler words
        blob = json.dumps(p.to_dict(), ensure_ascii=False)
        assert not enforced_rules._HYPE_RX.search(blob), f"hype in {p.id}"
        assert not enforced_rules._BANNED_RX.search(p.prompt_style_prefix), f"banned filler in {p.id}"

    # Spot-check key spec requirements
    bb = styles.get_style("blockbuster")
    assert (bb.lut, bb.grain, bb.letterbox, bb.caption_preset, bb.audio_mood, bb.default_sfx, bb.honesty_tier) == (
        "teal_orange", 1.2, "2.39:1", "cinema_minimal", "epic_brass_pad", "cinematic_riser", "animatic_preview",
    )
    assert bb.canvas2d_params["variant"] == "storyboard_animatic"

    ad = styles.get_style("commercial_ad")
    assert (ad.lut, ad.grain, ad.caption_preset, ad.audio_mood, ad.default_sfx, ad.honesty_tier) == (
        "commercial_clean", 0.3, "ad_packshot", "upbeat_pulse", "camera_shutter", "asset_driven_cpu",
    )
    assert ad.canvas2d_params["motion"] == "specular_sweep"

    anime = styles.get_style("anime_cel")
    assert (anime.lut, anime.grain, anime.caption_preset, anime.camera, anime.cadence) == (
        "cel_vivid", 0.2, "anime_outline", "2d_plate", 2,
    )

    wb = styles.get_style("stick_whiteboard")
    assert (wb.lut, wb.grain, wb.caption_preset, wb.audio_mood, wb.default_sfx, wb.camera, wb.honesty_tier) == (
        None, 0.0, "pastel_ink", "playful_pluck", "chalk_write", "2d_plate", "native_cpu",
    )

    # All 4 track aliases resolve cleanly
    for alias in ("short_drama", "documentary", "tech_explainer", "podcast_clip"):
        assert styles.get_style(alias).id in styles.STYLE_PACKS

    # Unknown style raises ValueError
    with pytest.raises(ValueError, match="unknown style"):
        styles.get_style("nonexistent_style")

    # cgi_3d dynamic engine fallback when neither threejs nor blender_local is ready
    monkeypatch.setattr(styles, "ready", lambda name: False)
    cgi_fb = styles.get_style("cgi_3d")
    assert cgi_fb.default_engine == "canvas2d" and cgi_fb.canvas2d_mode == "flat_infographic"
    monkeypatch.setattr(styles, "ready", lambda name: name == "threejs")
    cgi_3js = styles.get_style("cgi_3d")
    assert cgi_3js.default_engine == "threejs" and cgi_3js.honesty_tier == "native_cpu"

    # Aspect-aware safe areas
    sa_v = styles.safe_area_for_aspect(1080, 1920)
    assert (sa_v.top, sa_v.bottom, sa_v.left, sa_v.right) == (0.12, 0.25, 0.08, 0.19)
    sa_h = styles.safe_area_for_aspect(1920, 1080)
    assert (sa_h.top, sa_h.bottom, sa_h.left, sa_h.right) == (0.10, 0.14, 0.08, 0.08)
    sa_sq = styles.safe_area_for_aspect(1080, 1080)
    assert (sa_sq.top, sa_sq.bottom, sa_sq.left, sa_sq.right) == (0.10, 0.14, 0.08, 0.08)

    # CLI outputs
    assert styles.main(["--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert len(payload["styles"]) == 22 and len(payload["aliases"]) == 14
    assert styles.main([]) == 0
    assert "blockbuster" in capsys.readouterr().out
    assert styles.main(["--style", "short_drama", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["id"] == "blockbuster"
    assert styles.main(["--style", "bad_id"]) == 1


def test_new_files_pass_privacy_scan():
    targets = [
        ROOT / "reelforge/backends/canvas2d.py",
        ROOT / "reelforge/styles.py",
        ROOT / "reelforge/backends/registry.py",
        ROOT / "reelforge/backends/comfy_custom.py",
        ROOT / "reelforge/backends/comfy_remote.py",
        ROOT / "reelforge/backends/threejs_fx.py",
        FLOWS / "anime_cel_ref_api.json",
        FLOWS / "blockbuster_t2i_i2v_api.json",
        ROOT / "tests/test_v31_phase_c_engines.py",
    ]
    for path in targets:
        assert ps.scan_text(path.read_text(encoding="utf-8")) == [], f"privacy finding in {path.name}"
        assert canvas2d is not None
