"""ReelForge v6.3.0 Module (c): Native Blender-in-the-Loop + Blender MCP 4-mode bridge tests."""
from __future__ import annotations

import ast
import json
import socket
import threading
from pathlib import Path

import pytest

from reelforge import cli
from reelforge.backends.blender_stage import (
    BlenderRenderPolicy,
    BlenderStageSpec,
    compile_blender_stage,
    run_blender_stage,
    validate_blender_script_ast,
)


def test_blender_stage_dry_run_and_colab_sharp_defaults(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REELFORGE_DISABLE_LOCAL_GPU", "1")
    # Remote colab_gpu MUST stay force_cpu=False (OPTIX/CUDA enabled) even when local GPU is isolated
    spec = BlenderStageSpec(
        stage_id="hero_pack_v4",
        pipeline="product_cinema",
        mode="colab_gpu",
        frames=76,
        render_policy=BlenderRenderPolicy(),
    )
    out = tmp_path / "stage_colab"
    manifest = run_blender_stage(spec, out)
    assert manifest["status"] == "HOLD" and manifest["approve_spend"] is False
    assert manifest["ast_valid"] is True and manifest["execution"] == "PACKAGED_FOR_COLAB_HOLD"
    assert manifest["force_cpu"] is False
    assert (out / "scene.py").is_file() and (out / "job.json").is_file() and (out / "hero_pack_v4_colab.ipynb").is_file()

    src = (out / "scene.py").read_text(encoding="utf-8")
    ast.parse(src)
    assert '"pixel_filter_type": "BLACKMAN_HARRIS"' in src
    assert '"filter_width": 1.0' in src
    assert '"view_transform": "Khronos PBR Neutral"' in src
    assert '"force_cpu": false' in src
    assert '"OPTIX"' in src and '"CUDA"' in src

    # local_cpu strictly enforces force_cpu=True
    local_spec = BlenderStageSpec(stage_id="hero_local_cpu", mode="local_cpu", frames=24)
    local_man = compile_blender_stage(local_spec, tmp_path / "stage_local_cpu")
    assert local_man["force_cpu"] is True
    assert '"force_cpu": true' in (tmp_path / "stage_local_cpu" / "scene.py").read_text(encoding="utf-8")


def test_blender_stage_ast_guard_and_mcp_loopback_lock(tmp_path: Path, capsys):
    # True AST import allowlist + banned call guard catches all 6 red-team bypass payloads
    redteam_payloads = [
        "import os\nos.remove('/tmp/x')\n",
        "import os\nx = os.environ['SECRET']\n",
        "import importlib\nimportlib.import_module('subprocess')\n",
        "import builtins\ngetattr(builtins, 'eval')('1+1')\n",
        "open('/etc/passwd').read()\n",
        "from pathlib import Path\nPath('/etc/passwd').read_text()\n",
    ]
    for payload in redteam_payloads:
        errs = validate_blender_script_ast(payload)
        assert errs, f"AST allowlist failed to catch payload: {payload!r}"

    # Non-loopback hosts (both public IP and 0.0.0.0) are strictly refused in blender_mcp mode
    for bad_host in ("8.8.8.8", "0.0.0.0"):
        bad_spec = BlenderStageSpec(stage_id="remote_attempt", mode="blender_mcp", mcp_host=bad_host, mcp_port=9876)
        with pytest.raises(ValueError, match="refuses non-loopback host"):
            run_blender_stage(bad_spec, tmp_path / f"mcp_bad_{bad_host.replace('.', '_')}")

    # Mock loopback TCP JSON-RPC server validates blender_mcp roundtrip
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(1)

    def _serve_once():
        conn, _ = srv.accept()
        with conn:
            raw = conn.recv(4096)
            req = json.loads(raw.decode("utf-8"))
            resp = {"jsonrpc": "2.0", "id": req["id"], "result": {"objects": ["HeroProduct", "StageCam"]}}
            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        srv.close()

    t = threading.Thread(target=_serve_once, daemon=True)
    t.start()
    ok_spec = BlenderStageSpec(stage_id="local_mcp_ok", mode="blender_mcp", mcp_host="127.0.0.1", mcp_port=port)
    res = run_blender_stage(ok_spec, tmp_path / "mcp_ok")
    t.join(timeout=3.0)
    assert res["execution"] == "BLENDER_MCP_CONNECTED"
    assert res["mcp_response"]["result"]["objects"] == ["HeroProduct", "StageCam"]

    # CLI dry-run smoke
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(BlenderStageSpec(stage_id="cli_stage", mode="dry_run_bundle").model_dump_json(), encoding="utf-8")
    assert cli.main(["blender-stage", str(spec_path), "--out", str(tmp_path / "cli_out"), "--json"]) == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["status"] == "HOLD" and cli_res["ast_valid"] is True
    assert compile_blender_stage(BlenderStageSpec(stage_id="direct_c"), tmp_path / "direct_c")["ast_valid"] is True
