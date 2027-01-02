[English](README.md) | **繁體中文**

# ReelForge

從企劃一路做到經品質硬閘量測、預設維持 `HOLD` 待人工簽核的成片與六平台發布包（支援純 CPU 離線與雲端後端）：

| 數據 | 動態文字 | 口播片段 |
|---|---|---|
| ![光點網絡上的數字 144，接著說明它在數什麼](docs/assets/hero_data_shock.gif) | ![外框文字逐詞彈出，下方是中文副行](docs/assets/hero_tech_kinetic.gif) | ![雙語字幕跟著人聲的口播片段](docs/assets/hero_podcast_clip.gif) |
| [報告](docs/assets/hero_data_shock.report.json) | [報告](docs/assets/hero_tech_kinetic.report.json) | [報告](docs/assets/hero_podcast_clip.report.json) |

```bash
reelforge autopilot examples/templates/data_shock/brief.json --out out/data_shock
reelforge autopilot examples/templates/tech_kinetic/brief.json --out out/tech_kinetic
reelforge autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

![同一批畫面的兩種剪法。關閉閘門：黑幀開場、看不清的字、頻閃。經 ReelForge：三項全過](docs/assets/gates_off_vs_on.png)

從 GitHub 標記版本直接安裝 `reelforge`（需要 Python 3.11+ 與 `git`）：

```bash
pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v8.0.0"
pip install "reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v8.0.0"
```

ReelForge 不保證觀看數或觸及，所有預估欄位皆標示 `UNVERIFIED`。實測涵蓋清單：[docs/TESTED.md](docs/TESTED.md)。雙盲消融、熱路徑加速與形式化證明報告：[docs/PROSE_AUDIT_AND_ABLATION.md](docs/PROSE_AUDIT_AND_ABLATION.md)。插件安全規範：[docs/PLUGINS.md](docs/PLUGINS.md)。

## 快速開始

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

## 實測品質硬閘

![3D 物件在光束下旋轉，上面的字卡實測對比高於 4.5](docs/assets/demo_3d_card.gif)

![中英字幕逐詞亮起，旁邊是兩種字色的實測對比](docs/assets/demo_karaoke_wcag.gif)

![兩支影片並排：球在靜止圖前移動判定失敗，同一顆球在活動背景前通過](docs/assets/demo_qa_gates.gif)

- **v8.0.0 SOTA 品質與去 AI 感閘門（`reelforge sota-gate`）**：64-bit 矩陣 2D-DCT `pHash64` + 128-bin HSV 跨片零重複閘門（附 `(mtime_ns, size)` `SignatureCache`）、物理物件恆存連續性（`VANISHED` / `FLICKER` / `TELEPORT`）、開眼封面挑選、非說話閉唇鎖定、Geiru `period=17` 自適應尾窗、`24->25fps` 零重複幀對齊、D65 包裝與權重契約（限 `.safetensors`/`.gguf`、攔截 T4 `BF16->FP16` 溢位）、P10 底噪真空與 J/L-Cut 雙重回音探針、5 平台安全區名條排版與純 NumPy AMD `RCAS`。
- **三層多引擎優先路由（`reelforge sota-stack`）**：Priority 1 `flow` + `colab`（`Active assignments == 0`）-> Priority 2 無頭待機 `lightx2v` / `diffsynth` / `comfy_remote`（原生 `SeedVR2 Int8/BF16` + `PainterI2VAdvanced`）-> Priority 3 `blender_stage` / 宣告式 `SHOTS`，嚴格支援 `--no-local-gpu`（`CUDA_VISIBLE_DEVICES=-1`）隔離。
- **核心組裝與簽核發布**：WCAG 4.5 字卡對比、WCAG 2.3.1 頻閃硬閘、凍結背景偵測、EBU R128 響度（`-14 LUFS`）與 `--approve-publish` 逐位元組核對發布包。

## MCP

內建八項唯讀與乾跑準備 MCP 工具（`reelforge_doctor`、`reelforge_plan_brief`、`reelforge_assemble`、`reelforge_audit_qa`、`reelforge_export_subtitles`、`reelforge_prepare_publish_pack`、`reelforge_produce_bible`、`reelforge_anti_slop`；絕不自動發布）：

```json
{"mcpServers": {"reelforge": {"command": "reelforge", "args": ["mcp", "--root", "."]}}}
```
