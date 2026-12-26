import json

import pytest
from pydantic import ValidationError

from reelforge.qa import ablation_harness as ab

LONG = "Always describe the light source before the subject.\nNever reuse a shot from an earlier film.\n"
SHORT = "Keep every answer short and check your work.\n"


@pytest.fixture
def reg():
    return ab.Prereg(conditions={"long": {"RULES.md": LONG}, "short": {"GUIDE.md": SHORT}}, task="Write a shot list for a tea film.\n", deliverables=("out.md",),
                     rubric={"clarity": 10, "accuracy": 10}, repeats=2, model="m1")


def log(run, tid, *extra, **init):
    box = run / "trials" / tid
    events = [{"type": "init", "cwd": str(box.resolve()), "model": "m1"} | init, *extra, {"type": "end", "ok": True}]
    (run / f"_private/transcripts/{tid}.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8")


@pytest.fixture
def run(tmp_path, reg):
    r = tmp_path / "run"
    for tid in ab.prepare(r, reg):
        (r / "trials" / tid / "out.md").write_text(f"Shot list by {tid}, see RULES.md, commit 1a2b3c4d5e\n```\ncode\n```", encoding="utf-8")
        log(r, tid)
    return r


def trials(run):
    return json.loads((run / "_private/key.json").read_text(encoding="utf-8"))["trials"]


def test_full_run_keeps_long_set_only_with_margin(run, reg):
    packet = ab.pack(run, reg).read_text(encoding="utf-8")
    for secret in [*trials(run), "RULES.md", "GUIDE.md", "1a2b3c4d5e", str(run)]:
        assert secret not in packet
    ids = json.loads((run / "_private/blind.json").read_text(encoding="utf-8"))["ids"]
    judge = lambda long: {ids[t]: {"clarity": long if c == "long" else 5, "accuracy": 5} for t, c in trials(run).items()}  # noqa: E731
    assert ab.score(run, reg, [judge(7)])["keep"] == "long"
    assert ab.score(run, reg, [judge(6.5)])["keep"] == "short"
    assert ab.score(run, reg, [judge(9), judge(5)])["keep"] == "long"  # judges are averaged
    for bad in ([], [judge(11)], [{"CAND_01": {"clarity": 1, "accuracy": 1}}]):
        with pytest.raises(ValueError):
            ab.score(run, reg, bad)
    with pytest.raises(PermissionError):
        ab.score(run, reg.model_copy(update={"margin": 1}), [judge(7)])
    with pytest.raises(FileExistsError):
        ab.pack(run, reg)
    next((run / "trials").glob("*/out.md")).write_text("late edit", encoding="utf-8")
    with pytest.raises(ValueError, match="changed after packing"):
        ab.score(run, reg, [judge(7)])


def tool(name="Read", output="", error=False, **inp):
    return {"type": "tool", "name": name, "input": inp, "output": output, "error": error}


@pytest.mark.parametrize("event, problem", [
    (tool(file_path="/etc/passwd"), "OUTSIDE_ACCESS"), (tool("Bash", command="cat ../t_other/out.md"), "OUTSIDE_ACCESS"),
    (tool("Bash", command="cat ~/notes.md"), "OUTSIDE_ACCESS"), (tool("Bash", command="ls 'E:\\\\other'"), "OUTSIDE_ACCESS"),
    (tool("Bash", command="cat /e/other/x"), "OUTSIDE_ACCESS"), (tool("Grep", pattern="x", output="the other condition"), None),
    (tool("Bash", command="echo ok > /dev/null"), None), (tool(file_path="/etc/passwd", error=True), None),
    (tool("WebFetch", url="https://example.com/a/b"), None),
])
def test_audit_access(run, reg, event, problem):
    tid = next(iter(trials(run)))
    log(run, tid, event)
    problems = ab.audit(run, reg)[tid]["problems"]
    assert (problem in " ".join(problems)) if problem else problems == []


def test_audit_leaks_tampering_and_incomplete_runs(run, reg):
    by = {c: t for t, c in trials(run).items()}
    log(run, by["short"], tool("Bash", command="env", output="x\n" + LONG))
    log(run, by["long"], tool(file_path="RULES.md", output=LONG))
    a = ab.audit(run, reg)
    assert a[by["short"]]["problems"] == ["CROSS_LEAK Bash"]
    assert a[by["long"]] == {"valid": True, "problems": [], "opened": ["RULES.md"]}
    with pytest.raises(ValueError, match="INCONCLUSIVE"):
        ab.pack(run, reg)
    log(run, by["long"], model="m2", cwd="/tmp")
    (run / "trials" / by["long"] / "RULES.md").write_text("changed", encoding="utf-8")
    text = " ".join(ab.audit(run, reg)[by["long"]]["problems"])
    assert all(p in text for p in ("CWD_MISMATCH", "MODEL_MISMATCH", "TAMPERED"))
    (run / f"_private/transcripts/{by['long']}.jsonl").unlink()
    assert ab.audit(run, reg)[by["long"]]["problems"] == ["TRANSCRIPT FileNotFoundError"]


def test_strip_identity():
    text = ("Generated with SomeTool\nby a.b@example.com using GPT-5 and claude opus 4.8 in /srv/x or /root/repo at 2026-01-02T03:04:05Z, "
            "color #1a2b3c4 stays, https://example.com/a stays")
    out = ab.strip_identity(text)
    assert not any(s in out for s in ("SomeTool", "a.b@", "GPT", "opus", "/root", "03:04"))
    assert "#1a2b3c4" in out and "https://example.com/a" in out


def test_strip_identity_preserves_reelforge_domain_identifiers():
    diff_text = (
        'provider = "qwen3_tts"  # or qwen3-tts\n'
        'url = "llama.cpp"  # GEMINI_API_KEY / ANTHROPIC_API_KEY / DEEPSEEK_API_KEY\n'
        'plat = KNOWN_CLOUD_PLATFORMS["gemini"]\n'
        'cfg = "claude_desktop_config.json"\n'
        'Note: written by claude opus 4.8 and gemini 3 pro under A_full_current.\n'
    )
    out = ab.strip_identity(diff_text, literals=["A_full_current"])
    for keep in (
        '"qwen3_tts"', "qwen3-tts", '"llama.cpp"', "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY", 'KNOWN_CLOUD_PLATFORMS["gemini"]', "claude_desktop_config.json",
    ):
        assert keep in out
    assert "A_full_current" not in out and "opus" not in out


def test_audit_transcript_detailed_separates_opened_vs_system_prompt_only():
    own = {
        "a.md": "Unique rule A for creative production discipline.\n",
        "b.md": "Unique rule B injected only into system prompt.\n",
        "c.md": "Unique rule C sitting unopened on disk.\n",
    }
    others = [{"z.md": "Foreign exclusive rule line from another condition.\n"}]
    events = [
        {"type": "init", "cwd": "/box/t1", "model": "m1", "system_files": ["b.md"], "system_prompt": own["b.md"]},
        {"type": "tool", "name": "Read", "input": {"path": "/box/t1/a.md"}, "output": own["a.md"], "error": False},
        {"type": "end", "ok": True},
    ]
    res = ab.audit_transcript(events, "/box/t1", own, others, model="m1", detailed=True)
    assert res["valid"] is True
    assert res["opened_via_tool"] == ["a.md"]
    assert res["system_prompt_only"] == ["b.md"]
    assert res["never_opened"] == ["c.md"]

    # System prompt cross-leak MUST fail validation
    leaky = [{"type": "init", "cwd": "/box/t1", "model": "m1", "system_prompt": others[0]["z.md"]}, {"type": "end", "ok": True}]
    bad = ab.audit_transcript(leaky, "/box/t1", own, others, model="m1", detailed=True)
    assert bad["valid"] is False and "CROSS_LEAK init" in bad["problems"]


def test_paired_prereg_full_lifecycle_and_file_guardrail(tmp_path):
    preg = ab.PairedPrereg(
        conditions={
            "A_full": {
                "skills/s1.md": "Rule one for commercial rights verification and HOLD.\n",
                "docs/unused.md": "Verbose reference manual nobody ever opens during trials.\n" * 4,
            },
            "B_lean": {
                "skills/s1.md": "Rule one for commercial rights verification and HOLD.\n",
                "skills/s2.md": "Secondary unused skill note kept on disk without reading.\n",
            },
            "C_min": {
                "ROOT.md": "HOLD default; run schema.\n",
            },
        },
        tasks={
            "task1_prod": ab.TaskSpec(task="Build brief.\n", deliverables=("brief.json",), rubric={"craft": 10}, auto_probe_max=20.0),
            "task2_code": ab.TaskSpec(task="Fix defect.\n", deliverables=("git.diff",), rubric={"fit": 10}, auto_probe_max=20.0),
        },
        repeats=2,
        margin=2.0,
        model="m1",
        probe_sha256="a" * 64,
    )
    r = tmp_path / "paired_run"
    created = ab.prepare_paired(r, preg)
    assert set(created) == {"task1_prod", "task2_code"} and all(len(v) == 6 for v in created.values())
    key = json.loads((r / "_private/key.json").read_text(encoding="utf-8"))
    for task_id, trials_map in key["tasks"].items():
        deliv = preg.tasks[task_id].deliverables[0]
        for tid, cond in trials_map.items():
            box = r / "trials" / task_id / tid
            (box / deliv).write_text(f"deliverable for {cond} using qwen3_tts and llama.cpp\n", encoding="utf-8")
            ev = [{"type": "init", "cwd": str(box.resolve()), "model": "m1"}]
            if "skills/s1.md" in preg.conditions[cond]:
                ev.append(tool("Read", file_path=str(box / "skills/s1.md"), output=preg.conditions[cond]["skills/s1.md"]))
            ev.append({"type": "end", "ok": True})
            (r / f"_private/transcripts/{task_id}/{tid}.jsonl").write_text("\n".join(json.dumps(x) for x in ev), encoding="utf-8")

    pkts = ab.pack_paired(r, preg)
    for _task_id, pkt in pkts.items():
        body = pkt.read_text(encoding="utf-8")
        assert "A_full" not in body and "B_lean" not in body and "C_min" not in body
        assert "qwen3_tts" in body and "llama.cpp" in body

    blind = json.loads((r / "_private/blind.json").read_text(encoding="utf-8"))["tasks"]
    judges_by_task = {}
    auto_by_task = {}
    for task_id, trials_map in key["tasks"].items():
        crit = next(iter(preg.tasks[task_id].rubric))
        ids = blind[task_id]["ids"]
        judges_by_task[task_id] = [{
            ids[tid]: {crit: 9.0 if c in ("A_full", "B_lean") else 5.0}
            for tid, c in trials_map.items()
        }]
        auto_by_task[task_id] = {tid: 19.0 if c == "B_lean" else (18.5 if c == "A_full" else 14.0) for tid, c in trials_map.items()}

    sc = ab.score_paired(r, preg, judges_by_task, auto_by_task)
    # A_full (27.5) fails to beat B_lean (28.0) by >= 2.0 -> pruned; B_lean beats C_min (19.0) by +9.0 >= 2.0 -> kept
    assert sc["keep"] == "B_lean"
    assert sc["kept_files"] == ["skills/s1.md"]
    assert sc["pruned_never_opened_files"] == ["skills/s2.md"]
    with pytest.raises(PermissionError):
        ab.score_paired(r, preg.model_copy(update={"probe_sha256": "b" * 64}), judges_by_task, auto_by_task)


def test_prune_goes_from_longest_to_shortest():
    v = ab.prune_verdict({"a": [9], "b": [8], "c": [5]}, {"a": 3, "b": 2, "c": 1}, 2)
    assert [s["kept"] for s in v["steps"]] == ["b", "b"] and v["keep"] == "b"


@pytest.mark.parametrize("change", [{"deliverables": ("../x",)}, {"deliverables": ("TASK.md",)}, {"conditions": {"a": {"x": "1"}, "b": {"y": "2"}}},
                                    {"conditions": {"a": {"x": "1"}}}])
def test_prereg_rejects(reg, change):
    with pytest.raises(ValidationError):
        ab.Prereg(**{**reg.model_dump(), **change})


def test_prepare_refuses_a_used_folder(run, reg):
    with pytest.raises(FileExistsError):
        ab.prepare(run, reg)
