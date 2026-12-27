import io
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from conftest import ROOT, moving, needs_ffmpeg

import reelforge
from reelforge.audio.words import Words, estimate_words
from reelforge.mcp_server import TOOLS, Server
from reelforge.media import run, tool
from reelforge.sources.base import SOURCES

NAMES = {
    "reelforge_doctor",
    "reelforge_plan_brief",
    "reelforge_assemble",
    "reelforge_audit_qa",
    "reelforge_export_subtitles",
    "reelforge_prepare_publish_pack",
    "reelforge_produce_bible",
    "reelforge_anti_slop",
}


@pytest.fixture
def server(tmp_path):
    (tmp_path / "root").mkdir()
    return Server(tmp_path / "root")


def ask(server, method, params=None, rid=1):
    return server.handle({"jsonrpc": "2.0", "id": rid, "method": method, **({} if params is None else {"params": params})})


def call(server, name, **arguments):
    return ask(server, "tools/call", {"name": name, "arguments": arguments})


def good(answer):
    assert "error" not in answer, answer
    r = answer["result"]
    assert not r["isError"], r["structuredContent"]
    assert json.loads(r["content"][0]["text"]) == json.loads(json.dumps(r["structuredContent"], allow_nan=False))
    return r["structuredContent"]


def refused(answer, code, error_code):
    assert (answer["error"]["code"], answer["error"]["data"]["error_code"]) == (code, error_code), answer
    return answer["error"]["message"]


def put(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def film(server, make_video):
    """A clip with sound, copied into the root."""
    out = server.work.root / "clip.mp4"
    out.write_bytes(make_video(moving(96, 540, 960), audio="sine=frequency=440").read_bytes())
    return out


# ---------- protocol ----------
def test_handshake():
    s = Server(ROOT)
    r = ask(s, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})["result"]
    assert r["protocolVersion"] == "2025-06-18" and r["capabilities"] == {"tools": {}} and r["serverInfo"]["version"] == reelforge.__version__
    assert ask(s, "initialize", {"protocolVersion": "2099-01-01"})["result"]["protocolVersion"] == "2025-11-25"
    refused(ask(s, "initialize", {}), -32602, "INVALID_ARGUMENT")
    assert s.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert ask(s, "ping", rid="a") == {"jsonrpc": "2.0", "id": "a", "result": {}}


def test_exactly_six_tools_and_none_can_publish(server):
    tools = ask(server, "tools/list")["result"]["tools"]
    assert {t["name"] for t in tools} == NAMES and len(tools) == 8
    for t in tools:
        assert t["inputSchema"]["type"] == "object" and t["inputSchema"]["additionalProperties"] is False and t["description"]
        assert not {"approve_publish", "submit", "force_republish", "confirm_rights", "dry_run", "token"} & set(t["inputSchema"].get("properties", {}))
    refused(call(server, "reelforge_publish"), -32602, "UNKNOWN_TOOL")
    refused(call(server, "reelforge_prepare_publish_pack", video="a", meta="b", out="c", approve_publish=True), -32602, "INVALID_ARGUMENT")


@pytest.mark.parametrize("msg, code", [
    ([], -32600), ("x", -32600), ({"id": 1, "method": "ping"}, -32600), ({"jsonrpc": "2.0", "id": None, "method": "ping"}, -32600),
    ({"jsonrpc": "2.0", "id": True, "method": "ping"}, -32600),
    ({"jsonrpc": "2.0", "id": 1}, -32600), ({"jsonrpc": "2.0", "id": 1, "method": "server/discover"}, -32601),
    ({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]}, -32602)])
def test_bad_messages_have_the_standard_codes(server, msg, code):
    assert server.handle(msg)["error"]["code"] == code


def test_one_answer_per_line_and_a_bad_line_does_not_end_the_server(server):
    lines = [b"{oops\n", b"\n", b"\xff\xfe\n", b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n', b'{"jsonrpc":"2.0","id":9,"result":{}}\n',
             b'[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","method":"x"}]\n', b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n']
    out = io.BytesIO()
    server.serve(lines, out)
    got = [json.loads(x) for x in out.getvalue().splitlines()]
    assert [g["error"]["code"] for g in got[:2]] == [-32700, -32700] and got[2] == [{"jsonrpc": "2.0", "id": 1, "result": {}}] and got[3]["id"] == 2 and len(got) == 4


@needs_ffmpeg
def test_real_process_over_stdio(tmp_path):
    asked = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}}, {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
             {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "reelforge_plan_brief", "arguments": {"template": "光", "out": "plan"}}}]
    p = subprocess.run([sys.executable, "-m", "reelforge", "mcp", "--root", str(tmp_path)], input="".join(json.dumps(m) + "\n" for m in asked).encode(), capture_output=True,
                       timeout=120, env={**os.environ, "PYTHONPATH": str(ROOT)})
    got = [json.loads(x) for x in p.stdout.decode("utf-8").splitlines()]
    assert p.returncode == 0 and [g["id"] for g in got] == [1, 2, 3] and got[2]["result"]["structuredContent"]["status"] == "HOLD"
    assert (tmp_path / "plan/brief.json").is_file()


# ---------- revision 2026-07-28 ----------
MCP = "io.modelcontextprotocol/"
META = {MCP + "protocolVersion": "2026-07-28", MCP + "clientInfo": {"name": "t", "version": "1"}, MCP + "clientCapabilities": {}}
SCHEMA = json.loads((ROOT / "tests/fixtures/mcp_2026_07_28.schema.json").read_text(encoding="utf-8"))["$defs"]
KINDS = {"object": dict, "array": list, "string": str, "boolean": bool, "integer": int, "number": (int, float), "null": type(None)}


def flaws(x, s, at="$"):
    """What is wrong with x by a JSON Schema, for the keywords the official file uses here. An unknown keyword is an error, never ignored."""
    assert not s.keys() - {"$ref", "type", "const", "enum", "required", "properties", "additionalProperties", "items", "anyOf", "allOf", "minimum", "maximum", "format"}
    if "$ref" in s:
        yield from flaws(x, SCHEMA[s["$ref"].rsplit("/", 1)[1]], at)
    kinds = [s["type"]] if isinstance(s.get("type"), str) else s.get("type", [])
    if kinds and not any(isinstance(x, KINDS[k]) and (k == "boolean" or not isinstance(x, bool)) for k in kinds):
        yield f"{at} is no {kinds}"
        return
    if "const" in s and x != s["const"] or "enum" in s and x not in s["enum"]:
        yield f"{at} is {x!r}"
    if "minimum" in s and x < s["minimum"] or "maximum" in s and x > s["maximum"]:
        yield f"{at} is out of range"
    if isinstance(x, dict):
        yield from (f"{at}.{k} is missing" for k in s.get("required", ()) if k not in x)
        for k, v in x.items():
            if isinstance(rule := s.get("properties", {}).get(k, s.get("additionalProperties", {})), dict):
                yield from flaws(v, rule, f"{at}.{k}")
            elif not rule:
                yield f"{at}.{k} is not allowed"
    if isinstance(x, list) and "items" in s:
        for i, v in enumerate(x):
            yield from flaws(v, s["items"], f"{at}[{i}]")
    for one in s.get("allOf", ()):
        yield from flaws(x, one, at)
    if "anyOf" in s and all(any(flaws(x, one, at)) for one in s["anyOf"]):
        yield f"{at} matches none of the choices"


def modern(server, method, meta=META, **params):
    return ask(server, method, params | {"_meta": meta})


def fits(answer, name):
    answer = json.loads(json.dumps(answer, allow_nan=False))
    assert not list(flaws(answer, SCHEMA[name])), list(flaws(answer, SCHEMA[name]))
    return answer


def test_the_schema_check_finds_flaws(server):
    good_one = modern(server, "server/discover")
    assert not list(flaws(good_one, SCHEMA["DiscoverResultResponse"])) and not list(flaws(META, SCHEMA["RequestMetaObject"]))
    for change in ({"ttlMs": -1}, {"ttlMs": "1"}, {"ttlMs": True}, {"cacheScope": "all"}, {"supportedVersions": [1]}, {"capabilities": []},
                   {"_meta": {MCP + "serverInfo": {"name": "x"}}}):
        assert list(flaws(good_one | {"result": good_one["result"] | change}, SCHEMA["DiscoverResultResponse"])), change
    for gone in ("resultType", "ttlMs", "supportedVersions"):
        assert list(flaws(good_one | {"result": {k: v for k, v in good_one["result"].items() if k != gone}}, SCHEMA["DiscoverResultResponse"])), gone
    assert list(flaws(ask(server, "tools/list"), SCHEMA["ListToolsResultResponse"]))  # an answer by the old rules is not one by the new rules


def test_modern_discover_and_list_need_no_handshake(server):
    r = fits(modern(server, "server/discover"), "DiscoverResultResponse")["result"]
    assert r["supportedVersions"] == ["2026-07-28"] and r["capabilities"] == {"tools": {}} and "cannot publish" in r["instructions"]
    assert r["_meta"][MCP + "serverInfo"]["version"] == reelforge.__version__
    r = fits(modern(server, "tools/list"), "ListToolsResultResponse")["result"]
    assert r["resultType"] == "complete" and r["ttlMs"] > 0 and r["_meta"][MCP + "serverInfo"]["name"] == "reelforge"
    assert r["tools"] == modern(server, "tools/list")["result"]["tools"] == ask(server, "tools/list")["result"]["tools"]
    assert {t["name"] for t in r["tools"]} == NAMES and len(r["tools"]) == 8


def test_modern_call_and_its_errors(server, tmp_path):
    r = modern(server, "tools/call", name="reelforge_doctor", arguments={})
    fits(r["result"], "CallToolResult")
    assert good(r)["checks"] and r["result"]["resultType"] == "complete" and r["result"]["_meta"]
    secret = put(tmp_path / "secret.json", {})
    for name, args, code in (("reelforge_audit_qa", {"video": str(secret)}, "PATH_OUTSIDE_ROOT"), ("reelforge_audit_qa", {"video": 3}, "INVALID_ARGUMENT"),
                             ("reelforge_audit_qa", {"video": "none.mp4"}, "TOOL_FAILED"),
                             ("reelforge_prepare_publish_pack", {"video": "a", "meta": "b", "out": "c", "approve_publish": True}, "INVALID_ARGUMENT")):
        r = fits(modern(server, "tools/call", name=name, arguments=args)["result"], "CallToolResult")
        assert r["isError"] and r["structuredContent"]["error_code"] == code, r
    refused(modern(server, "tools/call", name="reelforge_publish", arguments={}), -32602, "UNKNOWN_TOOL")
    assert not list(server.work.root.iterdir())


@pytest.mark.parametrize("asked", ["1900-01-01", "2025-11-25", "2099-01-01"])
def test_modern_version_that_is_not_supported(server, asked):
    for method in ("server/discover", "tools/list", "initialize"):
        a = fits(modern(server, method, META | {MCP + "protocolVersion": asked}), "UnsupportedProtocolVersionError")
        assert a["error"]["code"] == -32022 and a["error"]["data"]["supported"] == ["2026-07-28"] and a["error"]["data"]["requested"] == asked


def test_modern_requests_that_are_incomplete_or_removed(server):
    for meta in ({k: v for k, v in META.items() if not k.endswith("clientCapabilities")}, {k: v for k, v in META.items() if not k.endswith("protocolVersion")},
                 META | {MCP + "clientCapabilities": []}, META | {MCP + "protocolVersion": 20260728}):
        assert list(flaws(meta, SCHEMA["RequestMetaObject"]))
        a = modern(server, "tools/list", meta)
        refused(a, -32602, "INVALID_ARGUMENT")
        fits(a["error"], "InvalidParamsError")
    for method in ("ping", "initialize", "logging/setLevel", "subscriptions/listen"):
        a = modern(server, method, protocolVersion="2025-11-25")
        refused(a, -32601, "METHOD_NOT_FOUND")
        fits(a["error"], "MethodNotFoundError")
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1, "_meta": META}}) is None


def test_both_generations_in_one_process_do_not_touch_each_other(tmp_path):
    old = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    asked = [("server/discover", {"_meta": META}), ("initialize", old), ("tools/list", {"_meta": META}), ("ping", {}), ("tools/list", {"_meta": {"progressToken": 1}}),
             ("ping", {"_meta": META}), ("tools/list", {}), ("tools/call", {"name": "reelforge_plan_brief", "arguments": {}, "_meta": META}),
             ("tools/call", {"name": "reelforge_plan_brief", "arguments": {}})]
    p = subprocess.run([sys.executable, "-m", "reelforge", "mcp", "--root", str(tmp_path)], capture_output=True, timeout=120, env={**os.environ, "PYTHONPATH": str(ROOT)},
                       input="".join(json.dumps({"jsonrpc": "2.0", "id": i, "method": m, "params": x}) + "\n" for i, (m, x) in enumerate(asked)).encode())
    got = [json.loads(x) for x in p.stdout.decode("utf-8").splitlines()]
    assert p.returncode == 0 and [g["id"] for g in got] == list(range(len(asked)))
    assert [g.get("result", {}).get("resultType") for g in got] == ["complete", None, "complete", None, None, None, None, "complete", None]
    assert got[1]["result"]["protocolVersion"] == "2025-06-18" and got[3]["result"] == {} and got[4]["result"] == got[6]["result"]
    assert got[5]["error"]["code"] == -32601 and got[7]["result"]["isError"] and got[8]["error"]["code"] == -32602


# ---------- sandbox ----------
@pytest.mark.parametrize("name", ["../secret.json", "a/../../secret.json", "ABSOLUTE"])
def test_paths_outside_the_root_are_refused(server, tmp_path, name):
    secret = put(tmp_path / "secret.json", {})
    name = str(secret) if name == "ABSOLUTE" else name
    for tool_name, args in (("reelforge_plan_brief", {"brief": name, "out": "o"}), ("reelforge_plan_brief", {"template": "x", "out": name}),
                            ("reelforge_assemble", {"timeline": name, "out": "o"}),
                            ("reelforge_assemble", {"demo": True, "out": name}), ("reelforge_audit_qa", {"video": name}),
                            ("reelforge_export_subtitles", {"words": name, "out": "o"}),
                            ("reelforge_prepare_publish_pack", {"video": name, "meta": "m", "out": "o"})):
        assert "outside the root" in refused(call(server, tool_name, **args), -32010, "PATH_OUTSIDE_ROOT")
    assert not list(server.work.root.iterdir()) and secret.read_text() == "{}"


def test_a_link_out_of_the_root_is_refused(server, tmp_path):
    outside, link = tmp_path / "outside", server.work.root / "link"
    outside.mkdir()
    put(outside / "words.json", {})
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:  # Windows without the right to make links: a junction needs none
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True, capture_output=True)
    refused(call(server, "reelforge_export_subtitles", words="link/words.json", out="o"), -32010, "PATH_OUTSIDE_ROOT")
    refused(call(server, "reelforge_plan_brief", template="x", out="link/new"), -32010, "PATH_OUTSIDE_ROOT")
    assert [p.name for p in outside.iterdir()] == ["words.json"]


def test_paths_inside_files_are_checked_too(server, tmp_path):
    root = server.work.root
    (tmp_path / "x.mp4").write_bytes(b"x")
    put(root / "t.json", {"total_frames": 2, "cuts": [{"id": "a", "first": 0, "last": 1, "source": "../x.mp4"}]})
    refused(call(server, "reelforge_assemble", timeline="t.json", out="o"), -32010, "PATH_OUTSIDE_ROOT")
    brief = json.loads((ROOT / "reelforge/pipeline/demo_brief.json").read_text(encoding="utf-8"))
    for change in ({"audio": "../x.mp4"}, {"suite": "../x.yaml"}, {"shots": [{"picture": "a", "cause": "b", "seconds": 2, "params": {"subject": {"glb": "../x.glb"}}}]},
                   {"shots": [{"picture": "a", "cause": "b", "seconds": 2, "source": str(tmp_path / "x.mp4")}]}):
        put(root / "b.json", brief | change)
        refused(call(server, "reelforge_plan_brief", brief="b.json", out="o"), -32010, "PATH_OUTSIDE_ROOT")
    assert not (root / "o").exists()


def test_a_playlist_is_not_a_video(server, tmp_path):
    (server.work.root / "list.mp4").write_text(f"#EXTM3U\n#EXTINF:1,\n{(tmp_path / 'x.ts').as_posix()}\n", encoding="utf-8")
    r = call(server, "reelforge_audit_qa", video="list.mp4")["result"]
    assert r["isError"] and r["structuredContent"]["error_code"] == "TOOL_FAILED" and "not a video" in r["structuredContent"]["message"]


def test_nothing_is_overwritten(server):
    (server.work.root / "full").mkdir()
    keep = put(server.work.root / "full/brief.json", {"mine": 1})
    r = call(server, "reelforge_plan_brief", template="x", out="full")["result"]
    assert r["isError"] and "not empty" in r["content"][0]["text"] and json.loads(keep.read_text()) == {"mine": 1}


@pytest.mark.parametrize("name, args", [("reelforge_doctor", {"x": 1}), ("reelforge_plan_brief", {"out": "o"}),
                                        ("reelforge_plan_brief", {"brief": "a", "template": "b", "out": "o"}),
                                        ("reelforge_assemble", {"out": "o"}), ("reelforge_assemble", {"demo": True, "words": "w", "out": "o"}), ("reelforge_audit_qa", {}),
                                        ("reelforge_audit_qa", {"video": 3}), ("reelforge_audit_qa", {"video": "a\0b"}),
                                        ("reelforge_export_subtitles", {"words": "w", "out": "o", "width": "wide"}),
                                        ("reelforge_audit_qa", [1])])
def test_bad_arguments_have_a_code(server, name, args):
    refused(ask(server, "tools/call", {"name": name, "arguments": args}), -32602, "INVALID_ARGUMENT")


# ---------- the tools at work ----------
def test_doctor(server):
    r = good(call(server, "reelforge_doctor"))
    assert {"python", "ffmpeg", "plugins"} <= {c["check"] for c in r["checks"]} | {"plugins"}


@needs_ffmpeg
def test_plan_brief(server, monkeypatch):
    monkeypatch.setattr("reelforge.pipeline.autopilot.synthesize", lambda *a, **k: pytest.fail("a plan must not start a speech program"))
    r = good(call(server, "reelforge_plan_brief", template="How rivers bend", out="plan"))
    assert r["status"] == "HOLD" and r["files"] == ["plan/brief.json", "plan/storyboard.json"] and "sample material" in r["note"]
    brief = json.loads((server.work.root / "plan/brief.json").read_text(encoding="utf-8"))
    brief["shots"][0] |= {"stock_query": "river", "params": {}}  # conftest fails the test if this searches
    brief["voiceover"] = {"segments": [{"id": "v", "shot_id": brief["shots"][0]["id"], "text": "Water turns.", "provider": "silent"}]}
    put(server.work.root / "mine.json", brief)
    assert good(call(server, "reelforge_plan_brief", brief="mine.json", out="again"))["status"] == "HOLD"
    monkeypatch.setitem(SOURCES, "clips", lambda: pytest.fail("a plan must not start a source plugin"))
    del brief["shots"][0]["stock_query"]
    brief["shots"][0]["fetch"] = {"plugin": "clips", "ref": "x"}
    put(server.work.root / "fetch.json", brief)
    assert good(call(server, "reelforge_plan_brief", brief="fetch.json", out="fetched"))["status"] == "HOLD"
    put(server.work.root / "bad.json", {k: v for k, v in brief.items() if k != "voiceover"} | {"shots": [brief["shots"][1] | {"engine": "flow", "kind": "video", "params": {}}]})
    r = good(call(server, "reelforge_plan_brief", brief="bad.json", out="third"))
    assert r["status"] == "FAIL" and r["stages"][-1]["detail"]


@needs_ffmpeg
def test_assemble_then_audit_and_subtitles(server, film):
    root = server.work.root
    words = Words(timing_source="script_estimated", words=tuple(estimate_words("Look at this", "a", 0.1, 1.8)))
    put(root / "words.json", words.model_dump(mode="json"))
    put(root / "t.json", {"width": 540, "height": 960, "total_frames": 96, "audio": "clip.mp4", "cuts": [{"id": "a", "first": 0, "last": 95, "source": "clip.mp4"}],
                          "cards": [{"text": "Up here", "first": 0, "last": 47, "position": "top", "backing": "edge_band"}]})
    r = good(call(server, "reelforge_assemble", timeline="t.json", words="words.json", out="film"))
    assert r["film"] == "film/film.mp4" and r["frames"] == 96 and [c["style"] for c in r["cards"]] == ["edge_band"] * 2
    r = good(call(server, "reelforge_audit_qa", video=r["film"], timeline=r["timeline"], min_shots=1))
    assert r["structure"]["contrast"]["top"] >= 4.5 and r["structure"]["contrast"]["karaoke_highlight"] >= 4.5 and r["technical"]["frozen_background"] == []
    assert abs(r["length"]["sound_s"] - r["length"]["picture_s"]) < 0.1 and not [f for f in r["fails"] if "sound lasts" in f]
    r = good(call(server, "reelforge_export_subtitles", words="words.json", out="subs", width=540, height=960))
    assert r["files"] == ["subs/words.ass", "subs/words.srt"] and "Look at this" in (root / "subs/words.srt").read_text(encoding="utf-8")


@needs_ffmpeg
def test_audit_finds_defects(server, make_video):
    root = server.work.root
    still = np.full((960, 540, 3), 90, np.uint8)
    (root / "still.mp4").write_bytes(make_video([still] * 48, audio="anullsrc").read_bytes())
    r = good(call(server, "reelforge_audit_qa", video="still.mp4"))
    assert r["verdict"] == "FAIL" and any("static" in f for f in r["fails"]) and r["technical"]["loudness"]["true_peak"] is None  # -inf is not JSON
    run([tool("ffmpeg"), "-v", "error", "-i", str(root / "still.mp4"), "-t", "1", "-c:v", "copy", "-an", str(root / "v.mp4")])
    run([tool("ffmpeg"), "-v", "error", "-i", str(root / "v.mp4"), "-f", "lavfi", "-t", "2", "-i", "sine", "-c:v", "copy", "-c:a", "aac", str(root / "long.mp4")])
    assert any("the sound lasts" in f for f in good(call(server, "reelforge_audit_qa", video="long.mp4"))["fails"])


@needs_ffmpeg
def test_publish_pack_is_always_a_dry_run(server, film, monkeypatch):
    from reelforge.media import sha256_file
    from reelforge.publish import PLATFORMS, base
    monkeypatch.setattr(base, "https", lambda *a, **k: pytest.fail("the network was used"))
    for e in ("REELFORGE_TIKTOK_TOKEN", "REELFORGE_X_TOKEN", "REELFORGE_YOUTUBE_TOKEN"):
        monkeypatch.setenv(e, "a-token")
    root = server.work.root
    put(root / "meta.json", {"title": "A clip", "privacy": "public"})
    r = good(call(server, "reelforge_prepare_publish_pack", video="clip.mp4", meta="meta.json", out="one"))
    assert r["status"] == "HOLD" and r["sent"] is False and r["rights"]["verdict"] == "MISSING"
    assert len(r["platforms"]) == 6 and {p["status"] for p in r["platforms"]} == {"dry_run"} and "one/manifest.json" in r["files"]
    with monkeypatch.context() as patch:
        patch.setattr(PLATFORMS["youtube_shorts"], "max_s", 0.1)  # one that refuses the film does not speak for the others
        mixed = good(call(server, "reelforge_prepare_publish_pack", video="clip.mp4", meta="meta.json", out="mixed"))
    assert mixed["status"] == r["status"] == "HOLD" and {p["status"] for p in mixed["platforms"]} == {"dry_run", "blocked"}
    asset = {"asset_id": "film-A", "sha256": sha256_file(film), "role": "film", "origin": "assembled", "provider": "reelforge"}
    for use, verdict, status in (("unknown", "BLOCKED", "FAIL"), ("allowed", "CLEARED", "HOLD")):
        put(root / "provenance.json", {"assets": [asset | {"commercial_use": use}]})
        r = good(call(server, "reelforge_prepare_publish_pack", video="clip.mp4", meta="meta.json", platforms=["tiktok"], out=use))
        assert (r["rights"]["verdict"], r["status"], r["sent"]) == (verdict, status, False)
    refused(call(server, "reelforge_prepare_publish_pack", video="clip.mp4", meta="meta.json", platforms=["myspace"], out="z"), -32602, "INVALID_ARGUMENT")


@needs_ffmpeg
def test_demo_film(server):
    r = good(call(server, "reelforge_assemble", demo=True, out="demo"))
    assert r["status"] == "HOLD" and (server.work.root / r["film"]).stat().st_size and "demo/provenance.json" in r["files"]


def test_tools_match_the_readme():
    for name in ("README.md", "README.zh-TW.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert set(TOOLS) == NAMES and all(f"`{n}`" in text for n in NAMES) and '"mcpServers"' in text
