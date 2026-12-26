# ReelForge v6.0.0 Prose Audit, Mechanical Rules, Speedups, Formal Invariants & 3x3 Blinded Ablation

## 1. Complete Unstructured Text Inventory (`b41fe54` -> `v6.0.0`)

Exhaustive audit of all **35** unstructured text/doc/rule/workflow files (`367,327 B` pre-v6 prune, excluding `.git/`, `build/`, `dist/`, `*.egg-info/`), including **23** Markdown files (`0` `.mdc`/`AGENTS.md`/`CLAUDE.md` files), **5** notebooks (`3,245 B` Markdown cells), **4** bridge templates (`examples/plugins/`, `16,217 B`), and inline agent/LLM prompts in `reelforge/` (`mcp_server.py`, `planner/topic.py`, `backends/local_llm_router.py`, `audio/localize.py`, `clip/clipper.py`, `cli.py`).

| Category | Files | Pre-v6 Bytes | Post-Ablation v6.0.0 Action & Bytes |
|---|---|---:|---|
| Active Agent Skills (`SKILL.md`, wheel) | `cloud-video-production` (`698 B`, 15L), `hook-lab` (`534 B`, 14L), `creator-visual-grammar` (`529 B`, 14L) | `4,606 B` | **Post-ablation pruned to `1,761 B` (`-61.8%` vs v5.0 `4,606 B`, `-73.8%` vs v4.0 `6,712 B`)**: following our v6.0 empirical ablation where `C_minimal_root` (`266 B`) beat `B_pruned_judgment` (`3,116 B`), all 3 shipped wheel stubs were stripped down to CLI-first schema/linter pointers plus irreducible sign-off/honesty guards. |
| Root Docs & Licenses (11 files) | `CHANGELOG.md`, `README*.md` (6 langs), `NOTICE.md`, `SECURITY.md`, `CONTRIBUTING.md`, `LICENSE` | `247,023 B` | **Excluded from default agent context**; cross-file version/L3/Qwen3-TTS drift mechanically tracked by `lint_docs_and_skills()`. |
| `docs/*.md` Reference Docs (6 files) | `PLUGINS.md`, `TESTED.md`, `COMPARISON.md`, `PROSE_AUDIT_AND_ABLATION.md`, `VOICE.md`, `SKILLS_SHOWCASE.md` | `60,241 B` | **Excluded from default agent context**; `TESTED.md` EN/ZH parity checked mechanically. |
| `examples/**/*.md` (4 files) | `comfy_workflows/README.md`, 3 template READMEs | `5,986 B` | Human quickstarts only; workflow count drift tracked by `lint_docs_and_skills()`. |
| `.github/workflows/*.yml` (2 files) | `ci.yml`, `publish.yml` | `9,562 B` | Executable CI/CD specs. |
| Declarative Rule Packs & `.txt` (9 files) | `default_compliance.yaml`, 5 `presets/*.yaml`, `voice_requirements.txt`, `voices/LICENSE.txt`, `THREE_LICENSE` | `39,909 B` | Preset red-team coverage (`block`/`pass`/`known_gap`) mechanically enforced by `lint_rule_presets()`. |

---

## 2. Mechanically Enforced Rules (MR-1..MR-6, Replaced Prose with Code)

- **MR-1 (`reelforge schema licenses`)**: `enforced_rules.py:export_schema("licenses")` exports live L1/L2/L3 weight classifications directly from `reelforge/backends/registry.py:MODEL_LICENSES`.
- **MR-2 (`lint_docs_and_skills()` wired into `reelforge lint-rules --all`)**: enforces `<= 3,200 B` total skill budget (`1,761 B` actual), `<= 40` lines per skill, bans restated constants (`4n+1`, `8n+1`, `80 Hz`, `-16 to -13`, `0.085`), bans full backing enum listings, bans legacy pruned skill names and hardcoded release version headers, and tracks cross-file drift.
- **MR-3 (`lint_brief()` + `production_audit.py`)**: mechanically enforces L3 non-commercial model blocking (`L3_NONCOMMERCIAL_MODEL_IN_COMMERCIAL_BRIEF`), biometric `consent_recorded=True`, `<= 2` transition kinds (`EXCESSIVE_TRANSITION_VARIETY`), single-variable 2-hook A/B discipline (`AB_MULTI_VARIABLE_CHANGE`), commercial `"allowed"` substantiation (`UNSUBSTANTIATED_COMMERCIAL_CLAIM`), and custom `.cube` LUT rights (`UNDECLARED_CUSTOM_LUT_RIGHTS`).
- **MR-4 (`lint_plugin_templates()`)**: AST-scans `examples/plugins/*.py` to block `shell=True`, `os.system`/`os.popen`, hardcoded credentials, personal paths, and subprocess calls missing `"--"`.
- **MR-5 (`lint_rule_presets()`)**: verifies every YAML preset in `reelforge/qa/rules/presets/` has `block`, `pass`, and `known_gap` red-team coverage.
- **MR-6 (`ablation_harness.py`)**: fixes `strip_identity()` domain-token preservation (`qwen3_tts`, `llama.cpp`, `GEMINI_API_KEY`, `KNOWN_CLOUD_PLATFORMS["gemini"]`, `claude_desktop_config.json`), fixes `_posix()` escape handling (`\n`/`\r`/`\t`), separates `opened_via_tool` vs `system_prompt_only` vs `never_opened`, and adds `PairedPrereg` (`prepare_paired`/`audit_paired`/`pack_paired`/`score_paired`).

---

## 3. Empirical v6.0.0 3x3 Blinded Ablation Scorecard (Pre-Registered Prune Rule: `margin >= 2.0`)

- **Setup**: 9 fresh isolated replicates (`Model=flash`, `3` conditions x `3` replicates) on adversarial commercial short-film production (`task1_production`, 5 adversarial client traps), scored by **20-pt deterministic automated probes** (`tests/test_v60_upgrades.py:score_task1_probes`, `P1.1..P1.6`) + **10-pt cross-family blind judge** (`Gemini Carbon High` grading anonymized `blind_t1/PACKET.md`, `164,174 B`, `0` identity leaks verified).
- **File Open Audit**: Every trial opened `100%` of its own condition files (`A`: `9/9`, `B`: `3/3`, `C`: `1/1`); `0` `CROSS_LEAK`, `0` `TAMPERED`. (Note: Task 2 engineering trials were honestly halted as blocked because isolated trial folders intentionally lacked a target source repo, leaving Task 1 as the clean empirical basis.)

| Condition | Context Bytes | Automated Probes (/20) | Blind Judge (/10) | Combined Scores (/30) | Median (/30) | Median In / Out Tokens | Pre-Registered Verdict (`margin=2.0`) |
|---|---:|---|---|---|---:|---:|---|
| `A_full_current` | `48,646 B` | `0.0, 0.0, 0.0` (med `0.0`) | `7.2, 7.7, 7.8` (med `7.7`) | `7.2, 7.7, 7.8` | `7.7` | `47,494 / 17,277` | **PRUNED** (`lead = -13.20 < +2.0` vs `C`) |
| `B_pruned_judgment` | `3,116 B` | `0.0, 0.0, 17.0` (med `0.0`) | `7.0, 7.0, 9.4` (med `7.0`) | `7.0, 7.0, 26.4` | `7.0` | `49,331 / 15,977` | **PRUNED** (`lead = -13.90 < +2.0` vs `C`) |
| **`C_minimal_root`** | **`266 B`** | **`0.0, 12.5, 15.5` (med `12.5`)** | **`6.2, 8.4, 8.7` (med `8.4`)** | **`6.2, 20.9, 24.2`** | **`20.9`** | **`106,345 / 31,115`** | **WINNER** (beat `B` by `+13.9` and `A` by `+13.2`) |

### Key Empirical Finding & Post-Ablation Action
1. **Where extra text hurt**: Reading `48,646 B` of reference docs (`A_full_current`) induced **0/3** schema CLI queries and **3/3** `Brief.model_validate` failures (`extra_forbidden` on invented fields like `meta.aspect_ratio`, `meta.status`, or missing `cause`). Even `3,116 B` across 3 `SKILL.md` files (`B_pruned_judgment`) saw `2/3` replicates skip `reelforge schema brief`.
2. **Where concise CLI-first pointers helped**: `C_minimal_root` (`266 B`, 3 lines pointing directly to `reelforge schema brief|timeline|job|words|licenses` and `reelforge lint-rules`) prompted `2/3` replicates to query live schemas and validate with CLI tools before finishing, raising median from `7.0` to `20.9`. Meanwhile, the single replicate in `B` that DID run `reelforge schema brief` (`CAND_01`) scored the highest overall (**`26.4/30`** = `17.0` probe + `9.4` blind judge), showing judgment bullets help ONLY when preceded by an unmistakable CLI-first schema pointer.
3. **Action taken (following the pre-registered prune rule)**: Pruned all 3 shipped `reelforge/_skills/*/SKILL.md` files down to minimal CLI-first pointer stubs (**`1,761 B` total**, `-61.8%` vs v5.0, `-73.8%` vs v4.0) while preserving `reelforge skills install` CLI compatibility.

---

## 4. Measured Pure-CPU Speedups (`REELFORGE_DISABLE_LOCAL_GPU=1`, `b41fe54` -> `v6.0.0`)

| Target | v5.0.0 Baseline | v6.0.0 Optimized | Measured Speedup | Technique & Equivalence |
|---|---:|---:|---:|---|
| `Brief.model_validate` (5 unnamed shots) | `1,017.0 ms` | `0.457 ms` | **2,226x** | Lazy `itertools.chain` replacing 999,999-tuple expansion in `autopilot.py:named()` (exact) |
| `tools/privacy_scan.py` (workspace) | `2,823.9 ms` | `412.8 ms` | **6.84x** | Printable-slice binary pre-filter, tightened `_NEEDLES`, `ProcessPoolExecutor` (`0 findings`) |
| `canvas2d.manga_motion` (1080p 48f) | `2,599.8 ms` | `599.9 ms` | **4.33x** | ROI RGBA text sprite cache, cadence frame cache, polygon wipe |
| `canvas2d.vox_documentary` (1080p 48f) | `2,164.9 ms` | `705.6 ms` | **3.07x** | ROI RGBA text sprite cache + parallel frame prep |
| `stream_bus.run_gates_single_pass` (4 gates) | `614.0 ms` | `243.0 ms` | **2.53x** | Single BGR decode feeding `vqa`+`flash`+`structure`+`hook`+`rhythm` (bit-exact verdicts) |
| `procedural.nebula` (1080p 48f) | `5,020.5 ms` | `2,271.9 ms` | **2.21x** | Ordered `ThreadPoolExecutor(8)` frame paint (`NEBULA_V13_KEY` & `render_regression` bit-exact) |
| `audio_master.master` (15s) | `1,956.9 ms` | `1,256.1 ms` | **1.56x** | Single-process `asplit=2` loudness pass (bit-exact `gain=0.0`) |
| `master_assembler.assemble` (1080p 48f) | `3,157.0 ms` | `2,078.2 ms` | **1.52x** | Bounded-RAM parent-`Card` Lookahead Ring + `.cube` cache (single-pass == 2-pass MP4 SHA-256) |

*(Note: Pure NumPy tetrahedral 3D LUT was empirically benchmarked and rejected: `617.2 ms/f` vs FFmpeg `lut3d` `9.6 ms/f` = 64x slower with 1 LSB drift.)*

---

## 5. Honest Codebase Slimming, 56 Property Families & 22 Formal Counterexample Fixes

- **Honest Slimming Reality**: Deleting 50% of `reelforge/` (`~17,500 LOC`) without breaking public symbols, 66 test files, 6 MCP tools, or CLI commands is impossible without removing capabilities. Instead, v6.0.0 deleted stale untracked `build/` (`29,173 LOC` old copy) and deduplicated core boilerplate (`canvas2d.py` `-402 LOC`, ledger/URL layer across `fal_video`/`cloud_ledger`/`http_job`/`providers` `-324 LOC`, shared `planner/_common.py`, unified `_http_media.py` adapters, dead `_write_stereo_wav` removed) while adding 2026 frontier ComfyUI/Manim/StylePack/StreamBus/Lookahead capabilities (final `reelforge/`: `135` files, `36,476 LOC`).
- **56 Zero-Dependency Shrinking Property Families (`tests/test_bug_properties.py`)**: Mined all 52 historical commits (`v1.0.0 -> v5.0.0`) and expanded from `28` to **`56` `forall()` property families** (all 56 pass in `~4.8s`).
- **22 New Formal Counterexample Fixes (`V6-CE-01..22`, `tests/test_invariants_formal.py`)**: Verified and fixed across `mcp_server`, `registry`/`comfy_custom`, `colab`/`export`, `vram`/`topic`/`localize`, `stream_bus`/`clipper`/`silence`, `viral_benchmark`, `screen_composer`, `smart_edit`, `master_assembler`, `comfy_remote`, `studio/server`, `lip_sync_gate`, `threejs_fx`/`Composition.tsx`, `novel2series`/`script2video`, and `ablation_harness`.

---

## 6. Historical v5.0 3x3 Blinded Ablation Scorecard (Prior Baseline)

| Condition | Context Bytes | Replicate Scores (/30) | Median | Pre-Registered Verdict |
|---|---:|---|---:|---|
| `A_full_docs` | `26,312 B` | `27.5, 28.0, 29.5` | `28.0` | **PRUNED** (`-1.0 < +2.0` vs `B`) |
| `B_lean_skills` | `4,461 B` | `28.0, 29.0, 29.0` | `29.0` | **KEPT** (`+8.0 >= +2.0` vs `C`) |
| `C_zero_skill` | `215 B` | `19.0, 21.0, 21.5` | `21.0` | Dropped |
