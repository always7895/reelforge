"""Unified pre-spend & post-render production audit + Flow/Colab CPM scheduler.

  reelforge audit-production PLAN.json [--preset viral_short|documentary] [--out schedule.json]

Audits ANY multi-backend production plan (cuts with subject tags, Foley cue list, optional pending Flow/Colab tasks,
prompt list, model license tiers, biometric consent actions, and transition discipline) in one offline 0-credit pass:
  1. Visual rhythm & anti-repetition gate (`visual_rhythm_gate`)
  2. Physical Foley loudness & wrong-proxy gate (`audio_realism_gate`)
  3. Prompt & copy hygiene (`enforced_rules`)
  4. Commercial L3 model lock, biometric consent, and transition-variety enforcement
  5. Multi-cloud Flow + Colab CPM schedule (`cpm_dag`) with verified pacing & budget bounds
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from reelforge.backends.flow import FlowPolicy
from reelforge.backends.registry import model_license
from reelforge.media import atomic_write_json
from reelforge.orchestration.cpm_dag import Task, critical_path, index, schedule, verify_schedule
from reelforge.qa.audio_realism_gate import check_foley
from reelforge.qa.enforced_rules import lint_prompt
from reelforge.qa.structure_gate import FORECAST
from reelforge.qa.visual_rhythm_gate import PRESETS, PresetName, analyze_sequence


def audit_production_plan(plan: dict[str, Any], *, preset: PresetName = "viral_short") -> dict[str, Any]:
    """Run all offline pre-spend quality, rights, consent & scheduling checks on a generic production plan dict."""
    fails: list[str] = []
    warnings: list[str] = []
    report: dict[str, Any] = {"name": plan.get("name", "unnamed"), "preset": preset, "forecast": FORECAST}

    # 1. Visual rhythm / anti-repetition
    cuts = plan.get("cuts") or []
    if cuts:
        labels = [str(c.get("subject", c.get("id", "unknown"))) for c in cuts]
        durs = [float(c["seconds"]) for c in cuts]
        pol = PRESETS[preset].model_copy(update={"single_subject_ok": bool(plan.get("single_subject_ok", False))})
        r_res = analyze_sequence(labels, durs, pol)
        report["rhythm"] = r_res
        fails += r_res["fails"]
        warnings += r_res["warnings"]

    # 2. Foley physical realism
    bgm_rms = plan.get("bgm_rms_dbfs")
    foley_cues = plan.get("foley_cues") or []
    if foley_cues:
        f_results = []
        for cue in foley_cues:
            res = check_foley(
                cue["material"],
                stem=Path(cue["stem"]) if cue.get("stem") else None,
                source_name=str(cue.get("source_name", "")),
                gain_dbfs=cue.get("gain_dbfs"),
                bgm_rms_dbfs=bgm_rms,
            )
            f_results.append({"id": cue.get("id", ""), **res})
            fails += [f"foley[{cue.get('id', '')}]: {f}" for f in res["fails"]]
            warnings += [f"foley[{cue.get('id', '')}]: {w}" for w in res["warnings"]]
        report["audio_realism"] = {
            "checked": len(f_results),
            "failed": sum(1 for r in f_results if r["verdict"] == "FAIL"),
            "cues": f_results,
        }

    # 3. Prompt / copy hygiene
    prompts = plan.get("prompts") or []
    if prompts:
        p_results = []
        for item in prompts:
            text = item if isinstance(item, str) else str(item.get("prompt", ""))
            cause = "" if isinstance(item, str) else str(item.get("cause", ""))
            res = lint_prompt(text, cause=cause)
            p_results.append({"id": "" if isinstance(item, str) else item.get("id", ""), **res})
            fails += res["fails"]
            warnings += res["warnings"]
        report["prompts"] = {"checked": len(p_results), "failed": sum(1 for r in p_results if r["verdict"] == "FAIL"), "items": p_results}

    # 4. Commercial L3 weight lock, biometric consent gate, and transition restraint
    intended_use = str(plan.get("intended_use", "commercial")).strip().lower()
    raw_models = plan.get("models") or []
    if raw_models:
        m_items = []
        for item in raw_models:
            name = item if isinstance(item, str) else str(item.get("model", ""))
            override = "" if isinstance(item, str) else str(item.get("commercial_override", ""))
            lic = model_license(name)
            blocked = (
                intended_use == "commercial"
                and lic.tier == "L3"
                and not ("Commercial-Override:" in override and "https://" in override)
            )
            m_items.append({"model": name, "tier": lic.tier, "commercial_use": lic.commercial_use, "blocked": blocked})
            if blocked:
                fails.append(f"L3_NONCOMMERCIAL_MODEL: {name!r} ({lic.license_id}) is forbidden in commercial plans")
        report["licenses"] = {"intended_use": intended_use, "checked": len(m_items), "items": m_items}

    biometrics = plan.get("biometric_actions") or []
    if biometrics:
        b_items = []
        for act in biometrics:
            aid = str(act.get("id", act.get("kind", "biometric")))
            ok = act.get("consent_recorded") is True
            b_items.append({"id": aid, "kind": str(act.get("kind", "")), "consent_recorded": ok})
            if not ok:
                fails.append(f"BIOMETRIC_CONSENT_REQUIRED: {aid!r} requires explicit consent_recorded=True")
        report["biometrics"] = {"checked": len(b_items), "items": b_items}

    transitions = [str(t) for t in (plan.get("transitions") or []) if str(t).strip()]
    if not transitions and cuts:
        transitions = [str(c["transition"]) for c in cuts if c.get("transition")]
    uniq_trans = sorted(set(transitions))
    if len(uniq_trans) > 2:
        warnings.append(f"EXCESSIVE_TRANSITION_VARIETY: plan uses {len(uniq_trans)} transition kinds {uniq_trans} (recommended <= 2)")

    # 5. Optional Flow + Colab + Local CPM DAG schedule
    raw_tasks = plan.get("tasks") or []
    if raw_tasks:
        tasks = [Task.model_validate(t) for t in raw_tasks]
        dag = index(tasks)
        pol = FlowPolicy.model_validate(plan["flow_policy"]) if plan.get("flow_policy") else FlowPolicy()
        budget = plan.get("credit_budget")
        slots = schedule(dag, policy=pol, budget=budget)
        v_errs = verify_schedule(dag, slots, policy=pol, budget=budget)
        if v_errs:
            fails += [f"schedule: {e}" for e in v_errs]
        cp = critical_path(dag)
        report["schedule"] = {
            "tasks": len(slots),
            "makespan_s": round(max((s.end for s in slots), default=0.0), 2),
            "critical_path_s": round(cp["makespan_s"], 2),
            "total_credits": sum(t.credits for t in tasks),
            "verified": not v_errs,
            "slots": [s.model_dump(mode="json") for s in slots],
        }

    report["fails"] = fails
    report["warnings"] = warnings
    report["verdict"] = "FAIL" if fails else "PASS"
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge audit-production", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan", type=Path, help="JSON production plan with cuts, foley_cues, prompts, models, biometric_actions and/or tasks")
    ap.add_argument("--preset", choices=("viral_short", "documentary"), default="viral_short")
    ap.add_argument("--out", type=Path, help="optional path to write full JSON audit report")
    a = ap.parse_args(argv)
    try:
        data = json.loads(a.plan.read_text(encoding="utf-8"))
        res = audit_production_plan(data, preset=a.preset)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(a.out, res)
    except (ValueError, OSError, KeyError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 1 if res["verdict"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
