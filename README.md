**English** | [繁體中文](README.zh-TW.md)

# ReelForge

From a brief to a measured, upload-ready film on CPU or cloud backends, with every output held on `HOLD` until human sign-off:

| Data | Moving words | Spoken clip |
|---|---|---|
| ![The number 144 over a network of light, then what it counts](docs/assets/hero_data_shock.gif) | ![Outlined words pop up one by one, with a Chinese line below](docs/assets/hero_tech_kinetic.gif) | ![A spoken clip with captions in two languages that follow the voice](docs/assets/hero_podcast_clip.gif) |
| [report](docs/assets/hero_data_shock.report.json) | [report](docs/assets/hero_tech_kinetic.report.json) | [report](docs/assets/hero_podcast_clip.report.json) |

```bash
reelforge autopilot examples/templates/data_shock/brief.json --out out/data_shock
reelforge autopilot examples/templates/tech_kinetic/brief.json --out out/tech_kinetic
reelforge autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

![The same clips edited twice. With the gates off: black opening, unreadable text, a strobe. With ReelForge: all three pass](docs/assets/gates_off_vs_on.png)

Install `reelforge` from its tagged release on GitHub (Python 3.11+, `git`):

```bash
pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v8.0.0"
pip install "reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v8.0.0"
```

ReelForge never promises views or reach; every forecast field is marked `UNVERIFIED`. Hardware and CI coverage: [docs/TESTED.md](docs/TESTED.md). Architecture, prose ablation, speedups, and formal proofs: [docs/PROSE_AUDIT_AND_ABLATION.md](docs/PROSE_AUDIT_AND_ABLATION.md). Plugin contracts: [docs/PLUGINS.md](docs/PLUGINS.md).

## Quickstart

```bash
reelforge doctor
reelforge autopilot --demo --out out/demo
reelforge schema brief
reelforge schema licenses
reelforge lint-rules --all
reelforge sota-gate --chyron-preview
reelforge sota-stack --capability i2v
reelforge clean out --preset workspace --quarantine --apply
```

## Measured Quality Gates

![A 3D shape turns under a light shaft; the card on it has a measured contrast above 4.5](docs/assets/demo_3d_card.gif)

![Caption words light up one after the other in English and Chinese, with the measured contrast of both colours](docs/assets/demo_karaoke_wcag.gif)

![Two films side by side: a moving ball on a still picture fails, the same ball on a live background passes](docs/assets/demo_qa_gates.gif)

- **v8.0.0 SOTA Gates (`reelforge sota-gate`)**: 64-bit matrix 2D-DCT `pHash64` + 128-bin HSV cross-film zero-duplicate gate with `(mtime_ns, size)` `SignatureCache`, object permanence continuity (`VANISHED` / `FLICKER` / `TELEPORT`), eyes-open cover selector, non-speaking lip lock, Adaptive Geiru Tail-Trim (`period=17`), zero-duplicate `24->25fps` cadence aligner, D65 packaging/weight contract (`.safetensors`/`.gguf` only, T4 `Int8` guard), `p10` acoustic vacuum & J/L-cut echo probe, 5-platform safe-zone Founder Chyron layout, and pure-NumPy AMD `RCAS`.
- **3-Tier Engine Router (`reelforge sota-stack`)**: Priority 1 `flow` + `colab` (`Active assignments == 0`) -> Priority 2 standby headless `lightx2v` / `diffsynth` / `comfy_remote` (`SeedVR2 Int8/BF16` + `PainterI2VAdvanced`) -> Priority 3 `blender_stage` / declarative `SHOTS`, with strict `--no-local-gpu` (`CUDA_VISIBLE_DEVICES=-1`) isolation.
- **Core Gates & Publishing**: WCAG 4.5 text contrast, WCAG 2.3.1 flash gate, frozen-background VQA, EBU R128 loudness (`-14 LUFS`), and approval-gated 6-platform packages (`--approve-publish` sends only the exact file on `HOLD`).

## MCP

Eight read/prepare-only MCP tools (`reelforge_doctor`, `reelforge_plan_brief`, `reelforge_assemble`, `reelforge_audit_qa`, `reelforge_export_subtitles`, `reelforge_prepare_publish_pack`, `reelforge_produce_bible`, `reelforge_anti_slop`; none can publish):

```json
{"mcpServers": {"reelforge": {"command": "reelforge", "args": ["mcp", "--root", "."]}}}
```
