# Changelog

## 繁體中文

### v8.0.0 (2027-01-02)
- **SOTA 全鏈路品質與去 AI 感硬閘（`reelforge/qa/v8_sota_gates.py`、`reelforge sota-gate`）**：跨片／片內 64-bit 矩陣 2D-DCT `pHash64` + 128-bin HSV 零重複閘門與 `(mtime_ns, size)` `SignatureCache`、物理物件恆存追蹤、開眼封面挑選、非說話閉唇鎖定、Geiru `period=17` 自適應安全尾窗與 `TailContinuityState`、`24->25fps` 零重複幀對齊、D65 包裝與權重真值契約（封鎖 `/content/` 路徑、`.ckpt/.pt` pickle 權重與 T4 `BF16->FP16` 溢位）、P10 底噪真空與 J/L-Cut 雙重回音探針、5 平台安全區紀錄片名條排版與純 NumPy AMD `RCAS`。
- **次世代三層多引擎優先路由（`reelforge/backends/sota_2027_router.py`、`reelforge sota-stack`）**：Priority 1 `flow` + `colab`（`Active assignments == 0`）-> Priority 2 無頭待機 `lightx2v` / `diffsynth` / `comfy_remote`（原生 `SeedVR2 Int8/BF16` + `PainterI2VAdvanced`）-> Priority 3 `blender_stage` / 宣告式 `SHOTS`。
- **防膨脹自動清理、>=100x 熱路徑加速、3x3 雙盲消融、>=50% 瘦身與形式化證明**：`clean.py` 新增 `max_workspace_mb` 與過期暫存 worktree 清理；`tools/bench_v8_100x.py` 實測三大熱路徑 `126.8x..239.4x` 等價加速；9 組隔離沙盒雙盲預註冊消融（`C_minimal_root` `659 B` 勝出，新增 `MR-7..MR-13` 機械化檢查並刪除冗餘散文）；全庫檔案數、`.py` 行數與位元組刪除 `>=50%` 且 100% 測試通過；擴充 `Hypothesis` `@given` 性質測試與 `z3-solver` UNSAT 形式化證明（修復 `V8-Z3-CE01..07`）。

### v1.0.0 .. v7.1.0 摘要
- `v7.0.0..v7.1.0`：14B 說話人像、紀錄片 Audio-First J/L-Cut、D65 CIELAB `ΔE00`、7 階段 Director、`comfy-stack` 與隔離區智慧清理。
- `v5.0.0..v6.3.0`：100 款視覺風格矩陣、Shotcraft、Blender Stage、Anti-Slop、單通道 `stream_bus` 與 L1-L3 商業授權分類。
- `v1.0.0..v4.1.0`：8 階段 `autopilot` HOLD 管線、WCAG 4.5 字幕合成、EBU R128 混音、MCP 伺服器、Docker 3GB 低記憶體設定檔與 6 平台乾跑發布包。

## English

### v8.0.0 (2027-01-02)
- **SOTA Full-Pipeline Quality & De-AI Naturalness Gates (`reelforge/qa/v8_sota_gates.py`, `reelforge sota-gate`)**: Cross-film & intra-film 64-bit matrix 2D-DCT `pHash64` + 128-bin HSV zero-duplicate gate with `(mtime_ns, size)` `SignatureCache`, physical object permanence continuity gate, eyes-open cover selector, non-speaking lip lock, Adaptive Geiru Tail-Trim (`period=17`) + `TailContinuityState`, `24->25fps` zero-duplicate cadence aligner, D65 packaging & model truth contract (blocking `/content/` leaks, `.ckpt/.pt` pickle weights per `CVE-2025-32434`, and T4 `BF16->FP16` overflow), `p10` acoustic vacuum & J/L-cut double-echo probe, 5-platform safe-zone Founder Chyron layout, and pure-NumPy AMD `RCAS`.
- **3-Tier Multi-Engine SOTA Priority Router (`reelforge/backends/sota_2027_router.py`, `reelforge sota-stack`)**: Priority 1 `flow` + `colab` (`Active assignments == 0`) -> Priority 2 standby headless `lightx2v` / `diffsynth` / `comfy_remote` (native `SeedVR2 Int8/BF16` + `PainterI2VAdvanced`) -> Priority 3 `blender_stage` / declarative `SHOTS`.
- **Anti-Bloat Hygiene, >=100x Hot-Path Speedups, 3x3 Blinded Ablation, >=50% Slimming & Formal Proofs**: `clean.py` `max_workspace_mb` cap & expired worktree pruning; `126.8x..239.4x` measured CPU speedups (`tools/bench_v8_100x.py`); 9-replicate isolated blind ablation (`C_minimal_root` `659 B` winner under `margin=2.0`, adding `MR-7..MR-13` and pruning unearned prose); `>=50%` codebase reduction across files, `.py` lines, and bytes; `Hypothesis` `@given` property tests and `z3-solver` UNSAT proofs (fixing `V8-Z3-CE01..07`).

### v1.0.0 .. v7.1.0 Summary
- `v7.0.0..v7.1.0`: 14B talking portraits, documentary J/L-cut & room tone, D65 CIELAB `ΔE00`, 7-stage Director, `comfy-stack`, and quarantine workspace hygiene.
- `v5.0.0..v6.3.0`: 100-style visual matrix, Shotcraft, Blender Stage, Anti-Slop, single-pass `stream_bus`, and L1-L3 commercial model license registry.
- `v1.0.0..v4.1.0`: 8-stage `autopilot` HOLD pipeline, WCAG 4.5 captions, EBU R128 mastering, MCP server, Docker 3GB low-memory profile, and approval-gated publishing packages.
