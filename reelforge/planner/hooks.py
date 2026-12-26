"""One brief per hook variant: the control against a film that differs in exactly one thing.

  reelforge hooks BRIEF.json --axes AXES.json --out DIR

AXES.json names fields of a shot, and the first value of each is the control: {"card": ["Look closer", "What is this?"], "enter": ["cut", "punch"]}.
Fields: card, card_position, card_style, card_motion, card_layer, speed_ramp, enter, camera, picture, cause,
voiceover_text, voice, and params.NAME (supports string, numeric, boolean, and JSON values).
Every brief written holds hook A (control) and hook B (one change); run it with reelforge autopilot BRIEF --ab.
A variant is something to test with viewers, not a forecast.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path
from typing import Any

from reelforge.audio.words import speech_seconds
from reelforge.media import atomic_write_json
from reelforge.pipeline.autopilot import Brief
from reelforge.qa.declarative_eval import load_suite
from reelforge.qa.structure_gate import hook_matrix

FIELDS = (
    "card", "card_position", "card_style", "card_motion", "card_layer", "speed_ramp",
    "enter", "camera", "picture", "cause", "voiceover_text", "voice",
)
_VOICE_AXES = frozenset({"voiceover_text", "voice"})
_SPEED_RAMP_CURVES = frozenset({"ease_in_out", "punch_slow_mo", "hero_ramp"})


def _normalize_speed_ramp(val: Any) -> dict[str, Any] | None:
    if val is None or val == "" or val == "none":
        return None
    if isinstance(val, dict):
        return dict(val)
    if isinstance(val, str) and val in _SPEED_RAMP_CURVES:
        return {"curve": val, "strength": 0.45, "shutter_blend": True}
    raise ValueError(f"invalid speed_ramp axis value {val!r}; choose 'none', {', '.join(sorted(_SPEED_RAMP_CURVES))}, or SpeedRampSpec dict")


def _with(hook: dict[str, Any], axes: dict[str, Any]) -> dict[str, Any]:
    hook = hook | {"params": dict(hook["params"])}
    for k, v in axes.items():
        if k in _VOICE_AXES:
            continue
        if k.startswith("params."):
            hook["params"][k.removeprefix("params.")] = v
        elif k == "speed_ramp":
            sr = _normalize_speed_ramp(v)
            if sr is None:
                hook.pop("speed_ramp", None)
            else:
                hook["speed_ramp"] = sr
        else:
            hook[k] = v
    return hook


def _apply_voice_axes(segs: list[dict[str, Any]], axes: dict[str, Any], *, target_shot_id: str | None = None) -> list[dict[str, Any]]:
    if not (_VOICE_AXES & set(axes)):
        return segs
    out: list[dict[str, Any]] = []
    did_text = False
    for seg in segs:
        upd = dict(seg)
        if target_shot_id is None or seg.get("shot_id") == target_shot_id:
            if not did_text and "voiceover_text" in axes:
                upd["text"] = str(axes["voiceover_text"])
                did_text = True
            if "voice" in axes:
                upd["voice"] = str(axes["voice"])
        out.append(upd)
    return out


def variants(brief: Brief, axes: dict[str, list[Any]]) -> list[dict[str, Any]]:
    """hook_matrix() rows after the control, each with its brief."""
    if bad := [k for k in axes if k not in FIELDS and not (k.startswith("params.") and k[7:])]:
        raise ValueError(f"unknown axes {bad}; choose from {', '.join(FIELDS)} and params.NAME")
    control = brief.hooks[0]
    if {"picture", "cause"} & set(axes) and (control.kind == "fx" or control.source or control.stock_query):
        raise ValueError("picture and cause do not change a drawn effect or a finished clip, so both films would be the same; vary params.NAME instead")
    if (control.transition and "enter" in axes) or (control.source or control.stock_query) and any(k.startswith("params.") for k in axes):
        raise ValueError("an axis has no effect on this hook: enter does not go with transition, and params does not go with a finished clip")
    data = brief.model_dump(mode="json")
    hook, names = data["hooks"][0], control.asset_ids()
    for part, name in (("source", "clip"), ("start", "start"), ("end", "end")):
        if hook.get(part):
            hook[part]["asset_id"] = names[name]
    voices = (data.get("voiceover") or {}).get("segments", [])
    if (_VOICE_AXES & set(axes)) and not any(v.get("shot_id") == control.id for v in voices):
        raise ValueError("voiceover_text and voice axes require a voiceover segment bound to the control hook")
    gone = {h["id"] for h in data["hooks"][1:]}
    kept = [v for v in voices if v["shot_id"] not in gone]
    used_ids = {s.id for s in (*brief.hooks, *brief.shots)}
    other = next(iter(gone), next(x for x in itertools.chain(("hook-b",), (f"hook-b-{i}" for i in range(2, 1000))) if x not in used_ids))
    copies = []
    for v, s in zip(voices, brief.voiceover.segments if brief.voiceover else ()):
        if v["shot_id"] == control.id:
            if v.get("audio_path"):
                v["audio_path"]["asset_id"] = s.asset_id
            copies.append(v | {"id": f"{v['id'][:62]}-b", "shot_id": other})

    # Map typed axis values to string tokens for hook_matrix() while preserving duplicate detection
    token_maps: dict[str, dict[str, Any]] = {}
    str_axes: dict[str, list[str]] = {}
    for k, vals in axes.items():
        tmap: dict[str, Any] = {}
        svals: list[str] = []
        for val in vals:
            tok = val if isinstance(val, str) else json.dumps(val, sort_keys=True, ensure_ascii=False)
            tmap[tok] = val
            svals.append(tok)
        token_maps[k] = tmap
        str_axes[k] = svals

    out = []
    for row in hook_matrix(str_axes, load_suite(brief.suite))[1:]:
        base_raw = {k: vals[0] for k, vals in axes.items()}
        var_raw = {k: token_maps[k][v] for k, v in row["axes"].items()}
        h_a = _with(hook, base_raw)
        h_b = _with(hook, var_raw) | {"id": other}
        if "voiceover_text" in axes:
            need_s = max(
                float(h_a["seconds"]),
                speech_seconds(str(base_raw["voiceover_text"])) + 0.55,
                speech_seconds(str(var_raw["voiceover_text"])) + 0.55,
            )
            dur = round(max(1, round(need_s * brief.fps)) / brief.fps, 4)
            h_a["seconds"] = dur
            h_b["seconds"] = dur
        new = data | {"id": f"{brief.id[:59]}-{row['id']}", "hooks": [h_a, h_b], "assets": []}
        if voices:
            a_segs = _apply_voice_axes(kept, base_raw, target_shot_id=control.id)
            b_segs = _apply_voice_axes(copies, var_raw)
            new["voiceover"] = data["voiceover"] | {"segments": [*a_segs, *b_segs]}
        made = Brief.model_validate(new)
        used = {made.audio_id, *(x for s in (*made.hooks, *made.shots) for x in s.asset_ids().values()), *(v.asset_id for v in (made.voiceover.segments if made.voiceover else ()))}
        made = Brief.model_validate(new | {"assets": [a for a in data["assets"] if a["asset_id"] in used]})
        out.append(row | {"axes": var_raw, "brief": made})
    if not out:
        raise ValueError("no axis has a second value, so there is nothing to compare")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge hooks", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brief", type=Path)
    ap.add_argument("--axes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="a new or empty folder")
    a = ap.parse_args(argv)
    try:
        axes = json.loads(a.axes.read_text(encoding="utf-8"))
        if not isinstance(axes, dict) or not all(
            isinstance(v, list) and all(isinstance(x, (str, int, float, bool, dict, list)) or x is None for x in v)
            for v in axes.values()
        ):
            raise ValueError(f"{a.axes.name} has to be an object with a list of values for every axis")
        rows = variants(Brief.model_validate_json(a.brief.read_bytes()), axes)
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError(f"{a.out} is not empty")
        a.out.mkdir(parents=True, exist_ok=True)
        table = []
        for row in rows:
            name = f"{row['id']}.brief.json"
            atomic_write_json(a.out / name, row["brief"].model_dump(mode="json"))
            table.append({k: v for k, v in row.items() if k != "brief"} | {"control": {k: x[0] for k, x in axes.items()}, "brief": name})
        atomic_write_json(a.out / "matrix.json", table)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(table, ensure_ascii=False, indent=1))
    return 1 if any(r["copy_errors"] for r in table) else 0


if __name__ == "__main__":
    sys.exit(main())
