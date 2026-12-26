"""Mechanically enforced rules converted from prose docs/skills + live JSON Schema export.

  reelforge lint-rules --prompt "TEXT" [--web-dir DIR] [--brief BRIEF.json] [--all]
  reelforge schema brief | timeline | job | words | licenses

Turns recurring agent errors (schema guessing, L3 license misuse, quality-word prompt bloat, non-deterministic JS calls,
unsafe plugin bridges, and doc/skill drift) into executable checks.
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import tomllib
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

if TYPE_CHECKING:
    from reelforge.planner.taste import TasteProfile

# Quality-filler words that add noise without physical cause (from image-keyframe-craft)
BANNED_PROMPT_WORDS = (
    "8k", "4k", "uhd", "masterpiece", "best quality", "ultra detailed", "hyperrealistic",
    "trending on artstation", "award winning", "unreal engine 5",
)
HYPE_CLAIMS = (
    "guaranteed viral", "100m views", "million views guaranteed", "guaranteed views",
    "破億保證", "保證爆款", "必破億",
)
AI_CLICHE_PATTERNS = (
    "在這個快節奏的時代",
    "在这个快节奏的时代",
    "你有沒有想過",
    "你有没有想过",
    "今天我要跟大家分享",
    "今天我想和大家分享",
    "今天我們來聊聊",
    "今天我们来聊聊",
    "眾所周知",
    "众所周知",
    "隨著科技的發展",
    "随着科技的发展",
    "隨著時代的進步",
    "随着时代的进步",
    "歡迎回到我的頻道",
    "欢迎回到我的频道",
    "大家好，歡迎來到",
    "大家好，欢迎来到",
    "總而言之",
    "总而言之",
    "不容錯過",
    "不容错过",
    "let's dive in",
    "lets dive in",
    "dive right in",
    "in a world where",
    "without further ado",
    "in today's fast-paced world",
    "in this fast-paced world",
    "have you ever wondered",
    "welcome back to my channel",
    "hey guys welcome back",
    "game changer",
    "game-changer",
    "unlock the secret",
    "unlock your potential",
    "buckle up",
    "stay tuned until the end",
)
_BANNED_RX = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in BANNED_PROMPT_WORDS) + r")\b", re.I)
_HYPE_RX = re.compile("|".join(re.escape(w) for w in HYPE_CLAIMS), re.I)
_AI_CLICHE_RX = re.compile("|".join(re.escape(w) for w in AI_CLICHE_PATTERNS), re.I)
_MULTI_MOTION_RX = re.compile(r"\bthen\b.+\bthen\b", re.I)

# Non-deterministic JS/React APIs banned in CPU-deterministic web_renderer (from threejs-shader-motion)
_NONDET_JS_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Date", re.compile(r"\b(?:Date\.now|new\s+Date)\s*\(")),
    ("Math.random", re.compile(r"\bMath\.random\s*\(")),
    ("requestAnimationFrame", re.compile(r"\brequestAnimationFrame\s*\(")),
    ("useFrame", re.compile(r"\buseFrame\s*\(")),
)
_JS_COMMENT_RX = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_PERSONAL_PATH_RX = re.compile(r"(?:[A-Za-z]:\\+Users\\+|/Users/[A-Za-z0-9._-]+/|/home/[A-Za-z0-9._-]+/)")
_SKILL_RESTATED_RX = re.compile(
    r"\b(?:4n\+1|8n\+1|80\s*hz|-16\s*to\s*-13|0\.085|"
    r"image-keyframe-craft|threejs-shader-motion|audio-mastering-qa|ai-director)\b",
    re.I,
)
_BACKING_ENUM_TERMS = ("edge_band", "clean_shadow", "box", "outline")


def find_ai_cliches(text: str) -> list[str]:
    """Return sorted unique AI-cliche opening/filler phrases matched in text."""
    if not text:
        return []
    norm = unicodedata.normalize("NFKC", text)
    return sorted({m.group(0).lower() for m in _AI_CLICHE_RX.finditer(norm)})


def lint_prompt(prompt: str, *, cause: str | None = "") -> dict[str, Any]:
    """Check a shot prompt for banned quality-word filler, unverified view hype, AI cliches, and multi-motion clutter."""
    fails: list[str] = []
    warnings: list[str] = []
    text = prompt.strip()
    if not text:
        fails.append("PROMPT_EMPTY: prompt is empty")
    if hits := sorted({m.group(0).lower() for m in _BANNED_RX.finditer(text)}):
        fails.append(f"PROMPT_FILLER_WORDS: remove non-physical quality filler {hits}")
    if hype := sorted({m.group(0).lower() for m in _HYPE_RX.finditer(text)}):
        fails.append(f"UNVERIFIED_VIEW_CLAIM: remove hype/view guarantee {hype}")
    if cliches := find_ai_cliches(text):
        warnings.append(f"AI_CLICHE_PHRASE: replace generic AI opening/filler {cliches}")
    if _MULTI_MOTION_RX.search(text):
        warnings.append("MULTI_MOTION_CHAIN: prompt chains multiple 'then' actions; keep one motion per shot")
    if cause is not None and not cause.strip() and len(text.split()) >= 4:
        warnings.append("MISSING_PHYSICAL_CAUSE: name the physical force causing motion (wind, gravity, hand, pour)")
    return {"verdict": "FAIL" if fails else "PASS", "fails": fails, "warnings": warnings}


def _l3_model_keys() -> set[str]:
    from reelforge.backends.registry import MODEL_LICENSES
    return {k for k, v in MODEL_LICENSES.items() if v.tier == "L3"}


def _has_commercial_override(assets: list[Any], model_key: str) -> bool:
    for a in assets:
        blob = f"{getattr(a, 'attribution', '')} {getattr(a, 'license_url', '')} {getattr(a, 'license_id', '')}"
        if "Commercial-Override:" in blob and "https://" in blob:
            if not model_key or model_key in blob.lower() or model_key in getattr(a, "asset_id", "").lower():
                return True
    return False


def lint_docs_and_skills(
    repo_root: Path,
    *,
    max_skill_bytes: int = 3200,
    max_skill_lines: int = 40,
    strict_docs: bool = False,
) -> dict[str, Any]:
    """Mechanically enforce agent-facing prose hygiene and detect cross-file doc drift."""
    from reelforge import __version__
    from reelforge.backends.registry import MODEL_LICENSES

    root = Path(repo_root)
    fails: list[str] = []
    warnings: list[str] = []
    doc_drift: list[str] = []
    skill_dir = root / "reelforge" / "_skills"
    skill_bytes: dict[str, int] = {}
    skill_lines: dict[str, int] = {}

    if skill_dir.is_dir():
        for p in sorted(skill_dir.rglob("SKILL.md")):
            raw = p.read_text(encoding="utf-8")
            rel = p.relative_to(root).as_posix()
            skill_bytes[rel] = len(raw.encode("utf-8"))
            skill_lines[rel] = len(raw.splitlines())
            if skill_lines[rel] > max_skill_lines:
                fails.append(f"{rel}: {skill_lines[rel]} lines exceeds limit {max_skill_lines}")
            if hits := sorted({m.group(0) for m in _SKILL_RESTATED_RX.finditer(raw)}):
                fails.append(f"{rel}: restates code/threshold or legacy skill names {hits}")
            if all(re.search(rf"\b{t}\b", raw) for t in _BACKING_ENUM_TERMS):
                fails.append(f"{rel}: restates full backing enum {_BACKING_ENUM_TERMS} (query schema instead)")
            if re.search(r"\bv[1-9]\.\d+(?:\.\d+)?\b", raw):
                fails.append(f"{rel}: hardcoded release version string in skill prose")

    total_skill_bytes = sum(skill_bytes.values())
    if total_skill_bytes > max_skill_bytes:
        fails.append(f"SKILL_BYTE_BUDGET: total skill bytes {total_skill_bytes} exceeds limit {max_skill_bytes}")

    # Security policy checks
    sec = root / "SECURITY.md"
    if sec.is_file():
        sec_txt = sec.read_text(encoding="utf-8")
        if re.search(r"最新的\s*1\.x|latest\s+1\.x", sec_txt, re.I):
            fails.append("SECURITY.md: stale '1.x' supported version claim")
        major = __version__.split(".", 1)[0]
        if not re.search(rf"(?:最新的|latest)\s*{re.escape(major)}\.x", sec_txt, re.I):
            doc_drift.append(f"SECURITY.md: supported version series does not match current {major}.x")
        missing_l3 = sorted(
            k for k, v in MODEL_LICENSES.items()
            if v.tier == "L3" and k.replace("liveportrait_", "") not in sec_txt.lower() and k not in sec_txt.lower()
        )
        if missing_l3:
            doc_drift.append(f"SECURITY.md: missing L3 non-commercial models from registry {missing_l3}")

    # Cross-file version & content drift checks
    pyproject = root / "pyproject.toml"
    pkg_ver = __version__
    if pyproject.is_file():
        try:
            pkg_ver = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]["version"]
        except (KeyError, ValueError):
            pkg_ver = __version__
    for rname in ("README.md", "README.zh-TW.md"):
        rp = root / rname
        if rp.is_file():
            rtxt = rp.read_text(encoding="utf-8")
            if f"@v{pkg_ver}" not in rtxt:
                doc_drift.append(f"{rname}: install tag does not reference @v{pkg_ver}")

    tested = root / "docs" / "TESTED.md"
    if tested.is_file():
        ttxt = tested.read_text(encoding="utf-8")
        if "## 繁體中文" in ttxt:
            en_part, zh_part = ttxt.split("## 繁體中文", 1)
            en_rows = sum(1 for ln in en_part.splitlines() if ln.startswith("|"))
            zh_rows = sum(1 for ln in zh_part.splitlines() if ln.startswith("|"))
            if en_rows != zh_rows:
                doc_drift.append(f"docs/TESTED.md: EN/ZH table row parity mismatch ({en_rows} vs {zh_rows})")

    notice = root / "NOTICE.md"
    if notice.is_file() and "qwen3_tts" in MODEL_LICENSES:
        ntxt = notice.read_text(encoding="utf-8")
        if re.search(r"Qwen3-TTS[^\n]*not used by ReelForge", ntxt, re.I):
            doc_drift.append("NOTICE.md: claims Qwen3-TTS is not used despite active qwen3_tts registry entry")

    wf_readme = root / "examples" / "comfy_workflows" / "README.md"
    if wf_readme.is_file():
        wf_count = len(list(wf_readme.parent.glob("*_api.json")))
        wtxt = wf_readme.read_text(encoding="utf-8")
        if wf_count > 2 and re.search(r"Two plain workflows|兩份 API 格式", wtxt):
            doc_drift.append(f"examples/comfy_workflows/README.md: claims 2 workflows while directory holds {wf_count}")

    if strict_docs:
        fails.extend(doc_drift)
    else:
        warnings.extend(doc_drift)

    return {
        "verdict": "FAIL" if fails else "PASS",
        "skill_bytes": skill_bytes,
        "skill_lines": skill_lines,
        "total_skill_bytes": total_skill_bytes,
        "max_skill_bytes": max_skill_bytes,
        "fails": fails,
        "warnings": warnings,
        "doc_drift": doc_drift,
    }


def lint_plugin_templates(repo_root: Path) -> dict[str, Any]:
    """AST-scan examples/plugins/*.py to mechanically enforce plugin bridge security rules."""
    from reelforge.providers import SECRET_VALUE_RX

    plug_dir = Path(repo_root) / "examples" / "plugins"
    fails: list[str] = []
    scanned: list[str] = []
    if not plug_dir.is_dir():
        return {"verdict": "PASS", "scanned": 0, "files": [], "fails": []}

    for p in sorted(plug_dir.glob("*.py")):
        rel = p.relative_to(repo_root).as_posix()
        scanned.append(rel)
        text = p.read_text(encoding="utf-8")
        if SECRET_VALUE_RX.search(text):
            fails.append(f"PLUGIN_HARDCODED_SECRET: {rel} contains credential-like literal")
        if _PERSONAL_PATH_RX.search(text):
            fails.append(f"PLUGIN_PERSONAL_PATH: {rel} contains personal local path")
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as e:
            fails.append(f"PLUGIN_SYNTAX_ERROR: {rel}: {e}")
            continue
        uses_subprocess = False
        has_dashdash = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == "--":
                has_dashdash = True
            if isinstance(node, ast.Call):
                fn = node.func
                attr = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "os" and attr in {"system", "popen"}:
                    fails.append(f"PLUGIN_OS_SYSTEM: {rel} uses os.{attr}() (use subprocess.run([...], shell=False))")
                if attr in {"run", "Popen", "call", "check_call", "check_output"}:
                    if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "subprocess":
                        uses_subprocess = True
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        fails.append(f"PLUGIN_SHELL_TRUE: {rel} enables shell execution (use shell=False)")
        if uses_subprocess and not has_dashdash:
            fails.append(f"PLUGIN_MISSING_END_OF_OPTIONS: {rel} invokes subprocess without '--' separator")

    return {"verdict": "FAIL" if fails else "PASS", "scanned": len(scanned), "files": scanned, "fails": fails}


def lint_rule_presets(repo_root: Path) -> dict[str, Any]:
    """Mechanically enforce CONTRIBUTING rule #5 on reelforge/qa/rules/presets/*.yaml."""
    preset_dir = Path(repo_root) / "reelforge" / "qa" / "rules" / "presets"
    fails: list[str] = []
    scanned: list[str] = []
    if not preset_dir.is_dir():
        return {"verdict": "PASS", "scanned": 0, "files": [], "fails": []}

    for p in sorted(preset_dir.glob("*.yaml")):
        rel = p.relative_to(repo_root).as_posix()
        scanned.append(rel)
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        rules = data.get("rules") or []
        cases = data.get("cases") or []
        error_rule_ids = [r["id"] for r in rules if r.get("severity", "error") != "warning"]
        block_rules = {c.get("rule") for c in cases if c.get("expect") == "block" and not c.get("known_gap")}
        if missing := sorted(set(error_rule_ids) - block_rules):
            fails.append(f"{rel}: error rules missing block case {missing}")
        if not any(c.get("expect") == "pass" for c in cases):
            fails.append(f"{rel}: preset missing at least one expect='pass' case")
        if not any(c.get("known_gap") for c in cases):
            fails.append(f"{rel}: preset missing at least one known_gap=true case")

    return {"verdict": "FAIL" if fails else "PASS", "scanned": len(scanned), "files": scanned, "fails": fails}


def lint_with_taste(text: str, taste: TasteProfile | None = None) -> dict[str, Any]:
    """Lint text for standard prompt rules, AI cliches (WARN), and TasteProfile.banned_phrases (FAIL)."""
    base = lint_prompt(text, cause=None)
    fails = list(base["fails"])
    warnings = list(base["warnings"])
    cliche_hits = find_ai_cliches(text)
    banned_hits: list[str] = []
    if taste is not None and taste.banned_phrases:
        norm_text = unicodedata.normalize("NFKC", text)
        low_text = norm_text.lower()
        for phrase in taste.banned_phrases:
            p_norm = unicodedata.normalize("NFKC", phrase).strip()
            if not p_norm:
                continue
            matched = (p_norm.lower() in low_text) if p_norm.isascii() else (p_norm in norm_text)
            if matched and p_norm not in banned_hits:
                banned_hits.append(p_norm)
    if banned_hits:
        fails.append(f"TASTE_BANNED_PHRASE: remove taste-banned phrase(s) {banned_hits}")
    return {
        "verdict": "FAIL" if fails else "PASS",
        "fails": fails,
        "warnings": warnings,
        "banned_hits": banned_hits,
        "cliche_hits": cliche_hits,
        "taste": taste.name if taste is not None else "",
    }


def lint_web_renderer(root: Path | None = None) -> dict[str, Any]:
    """Scan JS/TS/JSX/TSX/MJS shader & renderer files for non-deterministic APIs (Date, Math.random, rAF, useFrame)."""
    target = Path(root) if root else Path(__file__).resolve().parents[1] / "backends" / "web_renderer"
    fails: list[str] = []
    scanned: list[str] = []
    if not target.is_dir():
        return {"verdict": "FAIL", "scanned": 0, "fails": [f"DIR_NOT_FOUND: {target}"]}
    for p in sorted(target.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in {".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"}:
            continue
        if {"node_modules", "vendor"} & set(p.parts):
            continue
        rel = p.relative_to(target).as_posix()
        scanned.append(rel)
        stripped = _JS_COMMENT_RX.sub("", p.read_text(encoding="utf-8", errors="replace"))
        for api, rx in _NONDET_JS_PATTERNS:
            if rx.search(stripped):
                fails.append(f"NONDETERMINISTIC_API: {rel} uses {api} (every frame must be a pure function of frame index)")
    return {"verdict": "FAIL" if fails else "PASS", "scanned": len(scanned), "files": scanned, "fails": fails}


def _extract_brief_model_refs(brief: Any) -> list[tuple[str, str]]:
    """Extract normalized structured model/provider identifiers referenced in a Brief (excluding free-text prompts)."""
    refs: list[tuple[str, str]] = []
    norm = lambda s: str(s).strip().lower().replace("-", "_").replace(".", "_")  # noqa: E731
    for i, s in enumerate([*brief.hooks, *brief.shots]):
        label = f"hook[{i}]" if i < len(brief.hooks) else f"shot[{i - len(brief.hooks)}]"
        if s.engine:
            refs.append((f"{label}.engine", norm(s.engine)))
        for k in ("model", "engine", "provider", "base_weight_model", "workflow"):
            val = (s.params or {}).get(k)
            if isinstance(val, str) and val.strip():
                refs.append((f"{label}.params.{k}", norm(val)))
        if getattr(s, "matte", None) and getattr(s.matte, "provider", ""):
            refs.append((f"{label}.matte.provider", norm(s.matte.provider)))
        if getattr(s, "lipsync", None) and getattr(s.lipsync, "detector", "") == "insightface":
            refs.append((f"{label}.lipsync.detector", "liveportrait_insightface"))
    if brief.voiceover:
        for seg in brief.voiceover.segments:
            if getattr(seg, "provider", ""):
                refs.append((f"voiceover[{seg.id}].provider", norm(seg.provider)))
    if getattr(brief, "music", None):
        for attr in ("provider", "model", "license_tier"):
            val = getattr(brief.music, attr, "")
            if isinstance(val, str) and val.strip():
                refs.append((f"music.{attr}", norm(val)))
    for a in brief.assets:
        for attr in ("asset_id", "license_id"):
            val = getattr(a, attr, "")
            if isinstance(val, str) and val.strip():
                refs.append((f"assets[{a.asset_id}].{attr}", norm(val)))
    return refs


def lint_brief(brief_path: Path) -> dict[str, Any]:
    """Validate Brief Pydantic schema + run mechanical prose, transition, A/B, LUT, and commercial-rights checks."""
    from reelforge.pipeline.autopilot import Brief

    raw = json.loads(Path(brief_path).read_text(encoding="utf-8"))
    brief = Brief.model_validate(raw)
    fails: list[str] = []
    warnings: list[str] = []
    if hype := sorted({m.group(0).lower() for m in _HYPE_RX.finditer(json.dumps(raw, ensure_ascii=False))}):
        fails.append(f"UNVERIFIED_VIEW_CLAIM: brief contains {hype}")

    all_shots = [*brief.hooks, *brief.shots]
    transition_kinds: set[str] = set()
    for i, s in enumerate(all_shots):
        label = f"hook[{i}]" if i < len(brief.hooks) else f"shot[{i - len(brief.hooks)}]"
        r = lint_prompt(s.picture, cause=s.cause)
        fails += [f"{label}: {f}" for f in r["fails"]]
        warnings += [f"{label}: {w}" for w in r["warnings"]]
        if s.card and (card_cliches := find_ai_cliches(s.card)):
            warnings.append(f"{label}.card: AI_CLICHE_PHRASE: replace generic AI opening/filler {card_cliches}")
        if s.transition is not None:
            transition_kinds.add(s.transition.kind)

    if len(transition_kinds) > 2:
        warnings.append(
            f"EXCESSIVE_TRANSITION_VARIETY: brief uses {len(transition_kinds)} transition kinds {sorted(transition_kinds)} (recommended <= 2)"
        )

    if len(brief.hooks) == 2:
        h0 = brief.hooks[0].model_dump(mode="json", exclude={"id", "estimate_s"})
        h1 = brief.hooks[1].model_dump(mode="json", exclude={"id", "estimate_s"})
        diff_fields: list[str] = []
        for k in sorted(set(h0) | set(h1)):
            if h0.get(k) != h1.get(k):
                if k == "params" and isinstance(h0.get(k), dict) and isinstance(h1.get(k), dict):
                    diff_fields += [f"params.{pk}" for pk in sorted(set(h0[k]) | set(h1[k])) if h0[k].get(pk) != h1[k].get(pk)]
                else:
                    diff_fields.append(k)
        if len(diff_fields) > 1:
            warnings.append(f"AB_MULTI_VARIABLE_CHANGE: hooks[0] vs hooks[1] vary {len(diff_fields)} fields {diff_fields} (change one variable per A/B test)")

    if brief.intended_use == "commercial":
        l3_keys = _l3_model_keys()
        for loc, token in _extract_brief_model_refs(brief):
            matched_l3 = next((k for k in sorted(l3_keys) if token == k or k in token.split("/")[-1]), None)
            if matched_l3 and not _has_commercial_override(list(brief.assets), matched_l3):
                fails.append(f"L3_NONCOMMERCIAL_MODEL_IN_COMMERCIAL_BRIEF: {loc} references L3 non-commercial model {matched_l3!r}")
        for a in brief.assets:
            if a.commercial_use == "allowed" and not a.license_id.strip() and not a.source_url.strip():
                warnings.append(f"UNSUBSTANTIATED_COMMERCIAL_CLAIM: asset {a.asset_id!r} marks commercial_use='allowed' without license_id or source_url")
        if brief.look and brief.look.lut and str(brief.look.lut).lower().endswith(".cube"):
            lut_name = Path(brief.look.lut).name.lower()
            declared = any(
                lut_name in a.source_url.lower() or lut_name in a.asset_id.lower() or "lut" in a.asset_id.lower()
                for a in brief.assets
            )
            if not declared:
                warnings.append(f"UNDECLARED_CUSTOM_LUT_RIGHTS: custom LUT {str(brief.look.lut)!r} is not declared in commercial Brief.assets")

    if brief.voiceover:
        for seg in brief.voiceover.segments:
            if vo_cliches := find_ai_cliches(seg.text):
                warnings.append(f"voiceover[{seg.id}]: AI_CLICHE_PHRASE: replace generic AI opening/filler {vo_cliches}")
    return {"verdict": "FAIL" if fails else "PASS", "fails": fails, "warnings": warnings}


def export_schema(name: str) -> dict[str, Any]:
    """Return the authoritative Pydantic JSON Schema or model license table so agents never guess from prose."""
    key = name.strip().lower()
    if key == "brief":
        from reelforge.pipeline.autopilot import Brief
        return Brief.model_json_schema()
    if key == "timeline":
        from reelforge.post.master_assembler import Timeline
        return Timeline.model_json_schema()
    if key == "job":
        from reelforge.backends.base import JobSpec
        return JobSpec.model_json_schema()
    if key == "words":
        from reelforge.audio.words import Words
        return Words.model_json_schema()
    if key == "licenses":
        from reelforge.backends.registry import MODEL_LICENSES
        tiers: dict[str, list[str]] = {"L1": [], "L2": [], "L3": []}
        models: dict[str, dict[str, str]] = {}
        for k, lic in sorted(MODEL_LICENSES.items()):
            tiers[lic.tier].append(k)
            models[k] = {
                "tier": lic.tier,
                "commercial_use": lic.commercial_use,
                "license_id": lic.license_id,
                "note": lic.note,
            }
        return {"schema_version": 1, "tiers": tiers, "models": models}
    raise ValueError(f"unknown schema {name!r}; choose brief, timeline, job, words or licenses")


def main_schema(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge schema", description="Print authoritative JSON Schema or license registry for ReelForge.")
    ap.add_argument("target", choices=("brief", "timeline", "job", "words", "licenses"))
    ap.add_argument("--out", type=Path, help="optional file to write schema JSON to")
    a = ap.parse_args(argv)
    schema = export_schema(a.target)
    text = json.dumps(schema, ensure_ascii=False, indent=2)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge lint-rules", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt", help="lint a shot prompt string")
    ap.add_argument("--cause", default="", help="physical cause accompanying --prompt")
    ap.add_argument("--brief", type=Path, help="validate and lint a brief.json")
    ap.add_argument("--web-dir", type=Path, help="scan a web_renderer JS/TS folder for non-deterministic APIs")
    ap.add_argument("--repo-root", type=Path, default=None, help="repo root for docs/skills/plugins/presets lint")
    ap.add_argument("--strict-docs", action="store_true", help="treat cross-file doc drift as FAIL")
    ap.add_argument("--all", action="store_true", help="check web_renderer determinism, docs/skills hygiene, plugin templates, and rule presets")
    a = ap.parse_args(argv)
    report: dict[str, Any] = {}
    fails: list[str] = []
    try:
        if a.prompt is not None:
            report["prompt"] = r = lint_prompt(a.prompt, cause=a.cause)
            fails += r["fails"]
        if a.brief:
            report["brief"] = r = lint_brief(a.brief)
            fails += r["fails"]
        if a.web_dir or a.all or not report:
            report["web_renderer"] = r = lint_web_renderer(a.web_dir)
            fails += r["fails"]
        if a.all or a.repo_root is not None:
            root = Path(a.repo_root) if a.repo_root else Path(__file__).resolve().parents[2]
            if (root / "reelforge" / "_skills").is_dir():
                report["docs_and_skills"] = r = lint_docs_and_skills(root, strict_docs=a.strict_docs)
                fails += r["fails"]
            if (root / "examples" / "plugins").is_dir():
                report["plugin_templates"] = r = lint_plugin_templates(root)
                fails += r["fails"]
            if (root / "reelforge" / "qa" / "rules" / "presets").is_dir():
                report["rule_presets"] = r = lint_rule_presets(root)
                fails += r["fails"]
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    report["verdict"] = "FAIL" if fails else "PASS"
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
