# Changelog

## v7.1.0 (2026-12-30)

### Smart Workspace Hygiene & Quarantine Auto-Clean
- Extended `reelforge clean` with backward-compatible `--preset workspace`, `backups` (keeps newest N copies, never deletes orphan backups without primary, excludes `.bak.<media/code>`), `scratch` (nested lock recursion & whole-dir fresh-file grace guard), and `redundant` (Referenced-Asset Shield covering manifests, `publish_report_*.json`, `*_report*.json`, and hard protection for `film_A/B.mp4`).
- Added safe quarantine workflow (`--quarantine --apply`, `--restore <run_id>` with strict `run_id` allowlist, Windows reserved-name guard, SHA256 verification, and no-overwrite protection, plus `--purge-quarantine --older-than-days`).
- Added `AutoCleanPolicy` / `auto_clean_workspace()`, `reelforge autopilot --auto-clean` / `REELFORGE_AUTO_CLEAN=1` (skips cleanup on failure), and Studio `POST /api/clean`.

## 繁體中文

### v7.0.0

- **ComfyUI 14B 說話人像後端（`reelforge/backends/talking_portrait.py`, `post/lipsync_adapters.py`, `reelforge talking-portrait`）**：以 `comfy-stack-manifest/v1` `role_id` 全面解耦 InfiniteTalk 與 Wan 2.2 S2V-14B（強制區分互斥之 `draft_4step` 與 `master_20step` 預設），內建 `pad_audio_to_4n_plus_1()` 無損 48 kHz ＋ 16 kHz mono 音訊補齊、節點級 `select_gpu_precision()` 精度／注意力／BlockSwap 直接寫入 ComfyUI JSON、`< 24 GB` Host RAM OOM 硬阻斷，以及光流／幀重採樣 `conform_fps_with_audio_remux()`。
- **紀錄片 Audio-First J/L-Cut 與連續 Room Tone 引擎（`reelforge/post/doc_timeline.py`, `reelforge doc-timeline`）**：提供可覆寫 `documentary_interview` / `shorts_social` / `broadcast_ebu` Profiles、靜音谷底與 `words.json` 切點吸附、短空鏡單側橋接衝突檢查、CJK／拉丁語速配秒檢核與連續帶限粉紅底噪防數位真空。
- **對嘴自然度純 CPU 升級（`reelforge/qa/lip_sync_gate.py --strict-naturalness`）**：100% 向下相容既有 `run_gate()` 鍵值，新增 RANSAC 背景仿射去相機光流上半臉僵硬偵測（`STIFF_UPPER_FACE`）、譜減 8.0 kHz 斷崖空氣感檢核（免疫 `-48 LUFS` 室內底噪與低沉男聲），以及嚴格限定真雙唇音 `b/p/m`（排除唇齒音 `f`）之非對稱閉唇窗驗證。
- **短影音節奏硬閘與零相位動態中頻 EQ 閃避（`reelforge/qa/shorts_rhythm_gate.py`, `post/audio_master.py`, `reelforge shorts-rhythm`）**：複用純 NumPy `beatsync.py` 檢核入拍延遲、對拍中位誤差、漂移與 `1.00x` 速度；新增零相位時變 1131 Hz Peaking Bell EQ（方案 A）與執行期探針 4 階 Linkwitz-Riley `acrossover` 備援（方案 B，`normalize=0` 零塌陷）。
- **精確 float32 D65 CIELAB `ΔE00` 與去運動曝光閃跳偵測（`reelforge/qa/color_truth_gate.py`, `reelforge color-truth`）**：杜絕 8-bit Lab 誤差，實作標準 float32 sRGB -> 線性 D65 XYZ -> CIELAB `CIEDE2000` ＋選配 Bradford 色適應，並結合合法切點遮罩與局部 10 幀滑動 MAD 中位數突刺比精準捕捉單幀曝光閃跳。
- **宣告式無底框雙階字幕與核半徑安全運鏡橋接（`reelforge/post/motion_bridge.py`, `reelforge motion-bridge`）**：閉式求解含 Lanczos4 核半徑 `r_k=4 px` 之整鏡平滑過掃包絡 `K_env`，強制 `BORDER_CONSTANT` 零邊界溢出、LANCZOS4 / `INTER_AREA` 抗混疊插值分流，以及 WCAG >= 7.0 無底框光學陰影字幕與抑制區間。
- **7 階段 Director 狀態機、`comfy-stack` 管理器與 2 份精簡 Skills（`reelforge/director/studio.py`, `backends/comfy_stack.py`, `_skills/`）**：實作 7 階段 SHA256 收據鏈並將排程委派給 `cpm_dag.py`、硬鎖 `auto_publish_allowed=False` / `approve_spend=False`；純標準庫 `urllib` 驗證 HF LFS `oid`/`sha256`、`--commercial-only` 阻斷 L3 與未核實 L2、`hot_ssd` 優先序 `extra_model_paths.yaml` 生成與零自動刪除空間稽核，並新增 `talking-portrait-doc` 與 `comfy-stack-ops` 兩份 Lean Skills（7 份總計維持 `<= 3,150 B`）。

### v6.3.0

- **100 風格正交組合矩陣（`reelforge/styles_matrix.py`, `reelforge styles --matrix` / `styles-matrix`）**：Clean-Room 擴充為 10 大類 × 10 支 = **100 種可組合視覺風格**（涵蓋電影敘事、商業產品、立體紙藝 `papercraft`、空間 `3DGS`、UI `Shotcraft`、動態 2D、動漫插畫、`Manim` 數科、膠片復古與社群鉤子），支援 `+` 正交修飾語組合，每支均映射至既有 22 `StylePack` 與 7 賽道 `STYLE_BENCHMARKS`。
- **Shotcraft 36 鏡頭配方、12 法則彈簧物理與 One-Take 單鏡連續攝影機（`reelforge/motion/physics.py`, `shotcraft.py`, `opencut_remotion.py` v2）**：內建閉式二階阻尼彈簧求解器與 12 動畫法則參數曲線、36 張核心鏡頭配方卡、單一連續空間攝影機軌跡編譯器（反投影片硬切）、決定性 HTML-to-Video 編譯器（零 `rAF`/`Math.random`）、純 CPU 多子幀動態模糊渲染與 `reelforge.remotion.props.v2` 純資料匯出。
- **原生 Blender-in-the-Loop ＋ Blender MCP 雙模四通道（`reelforge/backends/blender_stage.py`, `reelforge blender-stage`）**：整合 `dry_run_bundle`、`colab_gpu`、`local_cpu`（強制鎖定 CPU 遵守 `REELFORGE_DISABLE_LOCAL_GPU=1`）與 `blender_mcp`（僅限 `127.0.0.1`/`localhost` loopback JSON-RPC＋AST 安全白名單），內建 `BLACKMAN_HARRIS filter_width=1.0` 與 `Khronos PBR Neutral` 抗模糊色彩管理預設。
- **五大純 CPU「去 AI 味」審美硬閘（`reelforge/qa/anti_slop.py`, `reelforge anti-slop`, `benchmark-style --with-anti-slop`）**：量化偵測紫藍霓虹平滑漸層、機械對稱幻燈片、AI 套話／型錄腔／Emoji 濫用、藥丸卡片過載與跨片同質化，原生併入 `benchmark-style` 並於 `NOTICE.md` 致謝 Clean-Room 概念靈感。
- **SAM 3（L2 授權鎖）＋ Real-ESRGAN（L1）強化與去背橋接（`reelforge/backends/enhance_stage.py`, `reelforge enhance-stage`）**：登錄 `MODEL_LICENSES["sam3"]`（L2 商業使用須顯式確認，預設 L1 `sam2_birefnet`），提供雲端／Colab／ComfyUI 工作流範本與純 CPU Lanczos＋Unsharp 決定性降級路徑（100% 幀數守恆）。
- **五件套製作聖經生成器與 MCP／Skill 升級（`reelforge/planner/production_bible.py`, `reelforge produce-bible`, `autopilot --bible-dir`, `mcp_server.py`）**：一鍵產出 `01_SCREENPLAY.md`、`02_SCRIPT.md`、`03_STORYBOARD.json/.md`、`04_BLENDER_STAGE.json`、`05_VIRAL_BENCHMARK_AUDIT.json`（支援自訂 `--viral-corpus` 語料對標，`UNVERIFIED` 預測鎖定）與可直接執行之 `brief.json`；MCP 擴充至 8 個不可發布工具，5 份 `SKILL.md` 精簡壓縮至 `<= 3,150 B`（嚴守 `<= 3,200 B`）。

### v6.2.0

- **同賽道 × 多畫風破億爆款對標註冊表（`reelforge/benchmark/style_benchmarks.py`）**：內建 **7 大主流視覺賽道**（`luxury_editorial`、`hyper_asmr_bev_food`、`product_cinema_fooh`、`anime_cinematic_cm`、`hd2d_pixel_diorama`、`kinetic_explainer`、`silent_hook_twist`）與 **30 則**公開查核爆款檔案（純開源零私密品牌），每組皆定義可量化硬門檻（`first_motion_s`、`asl_range_s`、`min_distinct_transitions`、`max_repeat_shot_ratio`、`min_dynamic_range_luma`、`min_micro_contrast`、`min_text_free_ratio`、`min_wcag_contrast`）與攝影／光影／色彩／音訊配置。
- **「反自娛自樂」六軸極致視覺評分閘門（`reelforge/benchmark/visual_excellence.py`, `reelforge benchmark-style`）**：對任意影片或圖像集進行 6 軸 0–100 客觀評分（動態範圍與高光滾降、微對比銳利度與抗降噪塗抹 `SOFT_BLUR_DETAIL`、鏡頭多樣性與反重複、節奏與轉場變化、排版留白美學、首幀衝擊與音畫同步），硬性及格線 **>= 85 分**（`PASS_EXCELLENCE`）；低於 85 分或觸發灰矇／偏糊／重複灌水／廉價框字等缺陷一律判 **`FAIL_TOY_QUALITY`** 並輸出逐項可執行修正參數。
- **Flow ＋ Colab 雲端極致實作橋接器（`reelforge/backends/cloud_recipes.py`, `reelforge cloud-recipe`）**：一鍵依賽道對標參數產出純開源、AST 驗證之 **Colab Blender 4.x Cycles GPU 腳本（預設 `filter_width=1.0` Blackman-Harris、`samples>=128` 與克制 `--sharpen` 銳化後處理）＋ComfyUI/Diffusers Notebook**，或 **Flow 2K Keyframe ＋ Omni/Veo 鏡頭單（JSON＋Markdown）**，全程維持 `HOLD`（`approve_spend: false`）。
- **第 5 份精簡 Skill 與核心操作手冊升級（`reelforge/_skills/`）**：新增 `viral-style-benchmark/SKILL.md` 並強化 `universal-style-mastery/SKILL.md` 與 `hook-lab/SKILL.md`（5 份總計仍嚴守 `<= 3,200 B` 精簡上限），明訂先對標 `>= 3` 同賽道爆款、重視覺優先調度 Flow ＋ Colab GPU、完片必過 `visual_excellence >= 85`。

### v6.1.0

- **22 套 StylePack 與智慧意圖路由（`reelforge/styles.py`）**：由 17 套擴充至 **22 套** StylePack（新增 `hi_bit_pixel`、`live2d_vtuber`、`product_cinema_3d`、`spatial_scan_3d`、`procedural_mocap`）與 14 組別名，並新增 `route_style(intent)` 中英創意意圖路由。
- **純 CPU 3D 與高階像素後端（`reelforge/backends/mini3d.py`）**：零額外依賴純 NumPy 3D 算圖，支援 `product_box`（自訂正面 UV 貼圖）、`primitives`、`city_grid` 摩天城飛越、三點光與接觸陰影、`seamless_loop` 及一鍵 4x4 有序 Bayer 抖動像素著色器。
- **純 CPU 2.5D Live2D、52 表情與 8 方向精靈圖後端（`reelforge/backends/puppet2d.py`）**：分層角色骨架呼吸／眨眼／次級擺動／手勢、PCM WAV RMS 對嘴包絡、52 組 ARKit 混合形狀與插值、以及 8 方向像素精靈圖切片器。
- **純程式碼 AST 驗證無頭 Blender 編譯器（`reelforge/backends/blender_skills.py`）**：支援 `product_cinema`、`cinematic_city`、`spatial_room`、`character_turnaround`（52 形狀鍵）四條管線，內建 AST 語法與安全呼叫硬閘。
- **Editorial Variable Font 排版與第 4 份 Skill（`master_assembler.py`, `_skills/universal-style-mastery/SKILL.md`）**：新增 `editorial_clean` 預設、Thin 預設 Variable Font 自動鎖重 SemiBold（620）、`Card.font_weight` 與 `Card.strip_trailing_punct`（相容 v1.3 `Quiet`），並打包第 4 份精簡 Skill。

### v6.0.0

- **實證純 CPU 位元精確加速**：修復 `autopilot.py:named()` 百萬字串 Tuple 展開熱點使 `Brief.model_validate` 提速 **2,226x**（`1,017.0 ms -> 0.457 ms`）；`tools/privacy_scan.py` 二進位預篩＋多行程提速 **6.84x**；`canvas2d` ROI RGBA 文字貼圖＋拍點快取提速 **3.07x–4.33x**；`qa/stream_bus.run_gates_single_pass()` 單次解碼驅動多閘門提速 **2.53x**；`procedural` 保序 8 執行緒並行提速 **2.21x**；`audio_master` 單行程 `asplit=2` 提速 **1.56x**；`master_assembler` 父 `Card` 有限 RAM 單 Pass 前瞻環＋`.cube` 快取提速 **1.52x**（與 2-Pass MP4 SHA-256 及 `render_regression` 100% 位元一致）。
- **2026 前沿開源全風格能力與規劃器統一**：`comfy_remote.py` 新增 `wan22_ti2v_5b`（16GB Colab T4）、`ltx_2`（原生音畫＋`RetakeParams` 時空遮罩）、`vace`、`framepack` 工作流與 `cinema.py` 運鏡轉譯；`manim_fx` 新增純 CPU `graph` 與 `code_walkthrough`；`styles.py` 擴充至 **17 套 StylePack**（新增 `claymation_stopmo`、`faceless_split`、`saas_demo`、`kinetic_lyric`、`donghua_3d`）；抽共用 `planner/_common.py` 全面接線 `speed_ramp`/`split_stream`/`behind_subject`/`BrandOverlay` 與 0-3s 微切；升級 `hooks.py`、Hormozi `max_words_per_cue`＋`Word.emphasis` 彈跳、`Segment.voice_instruction`、CosyVoice 3 HTTP、遠端 OpenAI ASR 與 Stage 5 V2A 接線。
- **56 組縮減屬性測試、22 項新正式反例修復與安全瘦身**：挖掘 v1.0 至 v5.0 全部歷史缺陷將 `tests/test_bug_properties.py` 擴充至 **56 組** `forall()` 縮減屬性家族；修復 `V6-CE-01..22` 涵蓋 MCP 沙盒、模型鍵正規化、Colab/匯出防穿越、本機 GPU 鎖、O(1)-RAM `SpeedRamp`、`SplitStream` cover-fit、`ScreenComposer`、`smart_edit`、Studio 相對路徑、`lip_sync_gate`、`ThreeJs`/`Remotion` 與 `ablation_harness`；整併重複樣板（`canvas2d` `-402 LOC`、雲端帳本與 URL `-324 LOC`、`planner/_common.py`、`_http_media.py`）。
- **非結構化文本機械化（MR-1..MR-6）與 3x3 盲測消融精簡**：新增 `reelforge schema licenses` 與 `lint_docs_and_skills()`/`lint_plugin_templates()`/`lint_rule_presets()` CI 硬檢；經 9 組獨立試次＋Carbon High 獨立盲評實證 `C_minimal_root`（266 B，20.9/30）勝過 `B_pruned_judgment`（3,116 B，7.0/30）與 `A_full_current`（48,646 B，7.7/30），依預註冊規則將 3 份 `SKILL.md` 精簡至 **1,761 B** CLI 優先最小指引（較 v4.0 縮減 73.8%），詳見 `docs/PROSE_AUDIT_AND_ABLATION.md`。

### v5.0.0

- **2026 前沿開源商用閉環**：新增 L1 商用安全 `Qwen3TTSAdapter`（`voice_design` L1 免真人聲紋、`clone` 強制 `consent_recorded=True`）與 `TalkerT2AVAdapter`（Apache-2.0 商用 V2A），硬鎖 `omni2sound` L3 禁商用與 `ltx_2`/`moss_tts_builtin` L2；新增 `RetakeSpec`、`keep_native_audio=True` 原生音軌混入成片、VACE／FramePack／Wan-Animate-S2V ComfyUI 範本與 `comfy_custom` 嚴格授權繼承＋生物特徵同意檢查；新增 `reelforge novel2series` 多集 `SeriesBible` 編譯器、幀數守恆 `Cut.speed_ramp`（同步遮罩）與 O(1)-RAM `Timeline.split_stream`。
- **Bit-Exact 熱路徑提速與共用安全傳輸**：`structure_gate.text_contrast` 單遍串流提速 **18.8x**（`5,946 ms -> 316 ms`），`tools/privacy_scan.py` 字面預篩＋`.git` 快取提速，`vqa_gate` 單遍 `asplit` 立體聲／單聲道量測，`master_assembler` 字型 LRU＋ROI 形態學運算，`audio_master` 純音訊 `.m4a` 驗證（`render_regression` 位元級一致）；整併 5 支媒體適配器至 `reelforge/backends/_http_media.py`。
- **8 項反例修復、正式不變量與 28 組縮減屬性測試**：全面修復 CE-1..CE-8 並擴充 `tests/test_bug_properties.py` 至 28 組零依賴屬性測試家族。
- **散文審計、CI 規則化與 3x3 預註冊盲測**：將 `SKILL.md` 精簡並納入 `lint_docs_and_skills()` CI 檢查；以 `ablation_harness` 完成 9 組零外洩盲測＋Carbon High 獨立盲評，實證 `B_lean_skills`（4,461 B，29.0/30）勝出 `A_full_docs`（26,312 B，28.0/30）與 `C_zero_skill`（215 B，21.0/30），詳見 `docs/PROSE_AUDIT_AND_ABLATION.md`。

### v4.1.0

- **攝影機語言與跨鏡連戲（`reelforge/cinema.py`, `canvas2d.py`, `threejs_fx.py`, `comfy_remote.py`）**：新增 `CameraGrammar`（9 種景別、5 種機位、10 種運鏡軌跡與 14..135mm 焦段），實際編譯至 2D 推拉微震景深、Three.js 攝影機與 ComfyUI 提示詞；新增 `BriefShot.continuity_from_prev` 於 CPM DAG 循序擷取上鏡切點尾幀鎖定 SHA-256 連戲並納入 `provenance.json`。
- **12 套視覺風格與純 CPU 原生前景遮罩（`styles.py`, `canvas2d.py`）**：新增 `vox_documentary`、`noir_mystery`、`podcast_split` 與 `kinetic_editorial`（每套具備 6 組 `seed` 副色盤與版型變化通過 `visual_rhythm_gate`），並支援 `emit_matte=True` 離線原生輸出 L1 前景遮罩直通 `behind_subject` 雙硬閘。
- **多講者分色、關鍵字動態字幕與 J/L-Cut 音訊工程（`words.py`, `voiceover.py`, `timing.py`, `master_assembler.py`, `structure_gate.py`, `subtitles.py`, `sfx_synth.py`, `audio_master.py`）**：新增 J/L-Cut 跨切點語音預疊、`speaker_colors`/`keywords`/`spring_pop`/`pill_sweep`/`slam`/`stagger`、`_draw_stack()` 多卡保護、3 種幀數守恆 `Cut.enter`（`impact_shake`/`whip_zoom`/`spotlight_focus`）、`hook_grab`/`riser_hit` 與 `ShotFoley.align="end_at_cut"`。
- **劇本引擎、品味設定檔、全管線閉環與單指令成片（`taste.py`, `script2video.py`, `ideation.py`, `viral_blueprint.py`, `enforced_rules.py`, `autopilot.py`, `cli.py`, `api.py`, `studio/server.py`）**：新增 `TasteProfile`、`Script2Video`（雙欄 Markdown/對話/JSON 拆鏡、`Speaker:` 與 `**keyword**` 拆解、動態節奏曲線 `CV >= 0.18`、>=12s 中段 Re-Hook）、5 大中英鉤子原型與 AI 廢話規則；打通 `Brief.music`/`auto_beatsync`/Stage 3.5 `enhance`/`matte`/`lipsync`/`broll_dir`（真實 SHA-256 與 B-Roll 商用溯源閉包），並推出 `reelforge create`、離線 `Studio.make()`/`from_script()` 與沙盒保護之 `/api/styles` + `/api/create`。

### v4.0.0

- **主體後方文字三明治合成與雙重硬閘（`reelforge/post/master_assembler.py`, `qa/structure_gate.py`）**：支援 `Card.layer="behind_subject"` 與 `Cut.matte` 逐幀三明治合成（`F_final = alpha_fg * F_graded + (1 - alpha_fg) * _over(F_graded, card)`），於組裝求解與成片結構閘門同步強制執行雙重硬閘：未遮蔽字形面積 `p10 >= 60%` 且逐行 `>= 50%`（攔截 90% 遮擋與多行腰斬），以及純背景未遮蔽字芯（`alpha_fg < 0.10`）WCAG 對比度 `>= 4.5`；卡拉 OK 字幕鎖死 `layer="top"`。
- **前景去背授權分級適配器（`reelforge/post/matting.py`）**：新增商用安全 L1 預設 `SAM2BiRefNetMatteAdapter`（SAM 2 Apache-2.0 + BiRefNet MIT）與選用 `MatAnyoneMatteAdapter`（NTU S-Lab 1.0 硬鎖 L3 `"forbidden"`），全面受 `net_guard`、`--no-local-gpu` 與原子 `.part` + `verify_matte()` 保護。
- **Stage 3.5 單鏡超分與光流補幀（`reelforge/post/enhance.py`）**：新增 L1 商用安全 `SeedVR2UpscaleAdapter`、`RealESRGANUpscaleAdapter`、`PracticalRIFEAdapter` 與 `enhance_shot_clip()`，嚴格在單鏡切點內且早於向量字卡繪製執行，透過 `conform()` 保證幀數守恆且零跨切點重影。
- **語意 B-Roll 自動對齊與 Remotion Props 互通（`reelforge/post/broll.py`, `Composition.tsx`）**：新增中英文關鍵字／字幕語意評分與 `--auto-conform` 自動轉頻快取（維持 0 幀口型對齊）；Remotion 範本新增 `ReelForgeShort` 元件與 `calculateMetadata`，直接消費 `reelforge.remotion.props.v1`。

### v3.3.0

- **統一冪等雲端續傳帳本與 47 平台直連（`reelforge/backends/cloud_ledger.py`, `http_job.py`）**：抽離共用 `CloudJobLedger`（預寫式 `submitting` + `worker_instance_id` + `request_sha256` 換網址續傳 `/reelforge/receipts/<sha256>`，防 Colab Pro／RunPod 重連重複派工與重複扣款）；`HttpJobBackend` 支援首尾鎖幀／角色參考圖傳送與 `HttpJobBackend.for_platform()` 一鍵對接內建 47 個雲端 API 平台。
- **開源商用配樂、分軌與合規 Suno／Udio 匯入（`reelforge/audio/music_adapters.py`）**：新增 L1 商用安全 `ACEStepMusicAdapter`（MIT）、`DiffRhythmMusicAdapter`（Apache-2.0）、L2 條件式 `DemucsStemAdapter` 與零爬蟲／零 Cookie 竊取的 `ingest_music_export()`（自動 SHA-256 鎖定、`beatsync.find_beats()` 節拍偵測、40 ms 循環淡出，且 `basic_free`/未標示硬鎖 `"forbidden"`）。
- **音訊驅動口型對嘴適配器（`reelforge/post/lipsync_adapters.py`）**：新增 `EchoMimicAdapter`（L1 Apache-2.0）、`InfiniteTalkAdapter`（L1 Apache-2.0）、`LivePortraitAdapter`（鎖 MIT `YuNet`/`MediaPipe` 為 L1，`InsightFace` 硬鎖 L3 `"forbidden"`），強制 `consent_recorded=True` 生物特徵同意鎖並自動跑 `lip_sync_gate` 驗收。
- **Google Colab 免費 T4 批次包 vs 付費 Pro HTTPS Worker 雙軌隔離（`reelforge colab-pack` / `colab-import`）**：新增 `colab_free_t4_batch.ipynb`（經 CI 靜態掃描保證零 Tunnel、零保活、逐鏡原子 `.part` + receipt 斷線續傳、完畢自動 `runtime.unassign()`）與 `colab_pro_https_worker.ipynb`（僅綁 `127.0.0.1` + 256-bit CSPRNG Bearer Token + `hmac.compare_digest`）；`colab-import` 防護 Zip Slip 路徑遍歷並驗簽 SHA-256。
- **Google Flow 閉環修復與 CAPTCHA 即停契約（`reelforge/backends/flow.py`）**：新增 `FlowBackend.resume()` 核銷餘額並釋放專案鎖、支援 `kind="image"`、`StagedFlowTransport` 人工登入安全工作台，以及遇登入牆／CAPTCHA 或點數漂移立即寫入 `FlowHalted` 停機零重試。

### v3.2.0

- **宣告式多模態服務註冊表與 47 平台雲端／網路目錄（`reelforge/providers.py`）**：新增 `~/.reelforge/providers.yaml` 宣告式註冊表與 5 道資安硬鎖（遞迴封鎖明文密鑰與常見前綴、禁止自訂 headers／URL userinfo／query 參數、白名單 `api_key_env`、載入階段即攔截雲端 Metadata／RFC1918／非 loopback 私有 IP、`--no-local-gpu` 強制健康檢查驗證且拒絕偽造 `accelerator: cpu`）；內建涵蓋 47 個主流雲端／網路 AI 平台規格（Kling、Runway、Luma、Hailuo、Seedance、Veo、Flow、Sora、Vidu、PixVerse、Wan DashScope、Hunyuan、HeyGen、Hedra、D-ID、fal.ai、Replicate、RunPod、Modal、HF、ComfyDeploy、RunningHub、Colab Free/Pro、Kaggle、Lightning AI、FLUX、Ideogram、Recraft、Stability、Midjourney、Suno、Udio、Mureka、ElevenLabs、Fish Audio、Cartesia、OpenAI、Anthropic、Gemini、OpenRouter、DeepSeek、Groq、Together、Fireworks、Pexels、Pixabay、Freesound）。
- **開源權重 L1/L2/L3 商用授權三級閘門與生物特徵同意鏈**：於 `registry.py` 納入權重級授權分類（L1 商用安全 / L2 條件式商用 / L3 非商用硬鎖 `"forbidden"`），將 `MMAudio` 與 `F5-TTS` 預設權重鎖定為 `"forbidden"`，`LivePortrait` 鎖定 MIT `YuNet`/`MediaPipe` 並阻斷非商用 `InsightFace`；任何 `lipsync` 鏡頭不論商用或非商用均強制 `consent_recorded=True`；唯 Owner 持 `Commercial-Override:<vendor>`、`https://` 授權憑證與 `--confirm-rights` 旗標方可覆寫 L3 鎖。
- **StylePack 硬體自適應脫鉤與繁中離線企劃**：`StylePack` 區分 `ai_upgrade`（`never`／`auto_i2v`／`hybrid_3d`），無雲端金鑰／無 `--submit` 時誠實降級至 `canvas2d` 不卡死 `Colab WAITING`，開啟 `--submit` 與即時影片通道時自動升級兩階段 T2I->I2V；`ideate` 與 `viral-plan` 補齊 CJK 原生中文離線模板與 ASCII `Brief.id` 安全產生器。
- **Tier 0 3 GB 舊筆電極限離線瘦身**：`breezy_runner.py` 改為 `np.memmap` 與 5 階段逐模載入釋放（並由 `tts.py` 傳遞低記憶體旗標＋自動偵測 cgroup/RAM）；`asr.py` 改為單一常駐 JSONL 子行程（`stderr` 導向暫存檔防死鎖、`stdout` 獨立 FD 隔離、`memory.low()` 自動切 `tiny+int8`）；`audio_master.py` `score()`／`mix_foley()`／`prepare_bed()` 全面改為 10 秒串流分塊。
- **嚴守 5 核心依賴、6 MCP 工具與 `Quiet.NEW` 向後相容**：新增選填強型別 `MusicSpec`、`LipSyncSpec`、`EnhanceSpec`、`Cut.matte`、`Card.layer`（`karaoke` 鎖死 `layer="top"`），強化 `reelforge_doctor`（脫敏輸出硬體檔位與平台就緒表）與 `reelforge_plan_brief`（離線 `target_lane="colab_free_batch"` 預檢清單）。

### v3.1.0

- **7+ 誠實分級 StylePack 與純 CPU `canvas2d` 引擎**：新增 `reelforge/styles.py`（`blockbuster`、`commercial_ad`、`motion_2d`、`cgi_3d`、`anime_cel`、`stick_whiteboard`、`fresh_pastel`、`storybook_25d` 及 4 組賽道別名）與 `reelforge styles`，每組風格明確標註 `native_cpu`／`asset_driven_cpu`／`animatic_preview` 誠實層級；新增純 CPU 確定性 `canvas2d`（火柴人白板／黑板 8 Hz 線條抖動、動態漫速度線／對話框／拍二拍三、2.5D Ken Burns 掃光與扁平 MG／2.39:1 分鏡動態腳本）。
- **兩階段 T2I->I2V、角色／產品一致性與多畫幅**：新增 `BriefShot.keyframe_engine`（DAG 先批次生關鍵幀、釋放顯存並鎖定 SHA-256 後再送 I2V）、`comfy_custom` `ref_image`／`style_image` 去重上傳、`Brief.products` 一致性檢查、智慧封面 `cover_mode="smart"` 與 9:16／16:9／1:1 平台畫幅支援。
- **多語者同鏡配音、微音效與 Foley/BGM 混音**：新增 `Segment.speaker`、`pack_shot_segments()` 同鏡多語者精準排程、5 種通過 `audio_realism_gate` 校準的新微音效（`chalk_write`、`camera_shutter`、`anime_impact`、`cinematic_riser`、`ui_pop`）、5 種 `score()` 情緒底樂、`ShotFoley` 限幅混音與 `prepare_bed()` 40 ms 循環淡出，並於 `export` 自動收錄分軌 `foley.wav`。
- **調色、深色墨水極性安全與五項零漏洞風格感知 QA**：新增 5 款內建 3D LUT（`teal_orange`、`bleach_bypass`、`pastel_airy`、`cel_vivid`、`commercial_clean`）、確定性 `2.39:1`/`1.85:1` 黑邊遮幅、`+-12%` 跨鏡色調匹配、6 款字卡預設、深色墨水卡拉 OK 極性驗證、`CardLayer` 單長詞自動縮字、`BrandOverlay` 安全區浮水印／片尾卡，以及拍二／拍三重複幀與鉤子密度、`camera="2d_plate"`、稀疏畫布動態筆畫偵測（仍 100% 攔截死圖＋滾動字幕）、遮幅有效視窗裁切與低飽和 4x4 亮度＋Sobel 邊緣防重複聚類；`enforced_rules.py` 移出 `photorealistic` 並保留其餘雜訊字封鎖。

### v3.0.0

- **專案更名為 ReelForge（`reelforge`）**：解決既有 PyPI 套件名稱衝突；`state_dir()` 自動一次性遷移 `~/.framecraft` 既有的 `receipts.json` 與 `fal_ledger.json`，並透過 `reelforge/env.py` 保留 `FRAMECRAFT_*` 環境變數向下相容。
- **動態顯存協調（`reelforge/vram.py`）**：於 ComfyUI、本機 GPU LLM、Diffusers 與 Blender 間切換時自動以 `POST /free` 釋放閒置顯存並輪詢 `nvidia-smi` 確認，完整尊重 `--no-local-gpu`、`REELFORGE_DISABLE_LOCAL_GPU=1` 與 `CUDA_VISIBLE_DEVICES`。
- **五大開源精粹自動剪輯引擎升級**：內建 MIT YuNet ONNX 人臉偵測（支援 OpenCV 4/5）與臨界阻尼彈簧／主動講者／雙講者分割重構圖；300 至 3400 Hz 分聲道 FFT 雙峰自適應去靜音（選配 Silero-VAD ONNX）；三層絕不切字精華切分與 `--llm` 第二階段獨立評分；串流 HSV+Luma 閃光濾除切點＋重拍／Drop＋剪內動作峰值對拍；零幀口型同步漂移的時間軸 B-Roll 自動插入（`reelforge broll`）。
- **跨硬體 `init`、安全 `harness setup`、三行 `Studio` SDK 與升級 Studio Web UI**：提供一鍵硬體偵測、五款 AI 代理安全 MCP／Skill 設定、`from reelforge import Studio`、`/api/vram`、`/api/autocut` 與 `/api/workflows`，並新增六國語言 README。

### v2.2.0

- **生態系雲端／分散式後端**：新增 `SwarmUIBackend`（`POST /API/GetNewSession` ＋ `/API/GenerateText2Image`／`/API/GenerateVideo`，全部流量經 `net_guard.py`，本機位址在 `FRAMECRAFT_DISABLE_LOCAL_GPU=1`／`--no-local-gpu` 時鎖定，遠端 HTTPS 仍可用）與 `HttpJobBackend`（通用 Modal／Replicate／fal／RunPod 非同步 Submit+Poll，強制 `--max-usd` 預設 `0.0` 預算鎖、超額拋出 `BudgetLimitError`、支援 `dry_run=True` 估算報告與金鑰全程遮罩），並接入 `registry`、`route` 與 `doctor`。
- **Tella 風格保留音軌錄屏包裝器（`framecraft screen`）**：純 CPU 逐幀串流處理（符合 3 GB 記憶體預算），支援 16:9 與 9:16、柔和漸層／模糊畫布、圓角視窗與陰影、三次緩動且嚴格邊界夾緊的焦點縮放（`zoom_events`）、避開字幕安全區的子母畫面攝影機疊層（`pip`）與 `CardLayer` WCAG >= 4.5 步驟字卡；預設保留原始音軌並以 `-14 LUFS` 正規化（提供 BGM 時自動 sidechain ducking），僅在原片無音軌時明示 `audio_mode: "silent_source"`。
- **安全外掛橋接範本與文件**：於 `examples/plugins/` 新增 Flow、Colab、Blender CLI 與 ComfyUI 四份零密鑰、零本機個人路徑的社群橋接範本，並於 `docs/PLUGINS.md` 補齊 `-- job.json`、`shell=False`、目錄沙盒與 `HOLD` 交付契約。
- **互動 Studio 單鏡重抽與 12 閘門診斷面板**：於本機 Studio 新增 `POST /api/reroll-shot`（嚴格沿用工作區沙盒與 Origin／Token 驗證，僅更新並重跑目標單鏡、不覆蓋其他鏡頭、寫入原子備份與紀錄、強制維持 `HOLD`）與 `GET/POST /api/benchmark`（即時回傳 12 條基準閘門診斷，`forecast.status` 一律為 `UNVERIFIED`），前端採純原生 HTML/JS 零外部 CDN。
- **等時多語配音本地化與口型活動同步閘門**：新增 `framecraft localize`（支援 `words.json`／分段 JSON／SRT，自動計算每句語速倍率並強制將 `atempo` 夾限於 `[0.85, 1.25]`，超長回報 `DURATION_OVERFLOW_WARN` 與縮字建議，支援離線確定性翻譯或經 `net_guard` 呼叫 OpenAI 相容端點，並可重混 BGM ducking 與輸出多語 SRT/ASS）與 `framecraft lip-sync`（純 CPU 口部 ROI 動態能量與人聲 RMS 包絡互相關，偵測 `LIP_SYNC_LAG` > 180 ms 與 `LIP_ACTIVITY_MISMATCH`，無臉或無 OpenCV Haar 偵測器時優雅降級為 `SKIPPED_NO_FACE`／`SKIPPED_NO_DETECTOR`）。

### v2.1.0

- **C1 相容與 `Quiet.NEW` 精確升級**：`SUPPORTED = 1` 不變且全禁用 `default_factory`，新增 `Chapter`、`Timeline.chapters`、`Character(Quiet)`、`SeriesBible(Quiet)`、`Brief.characters`/`chapters`、`BriefShot.characters`、`JobSpec.refs`（保留 v1.3 `cache_key` 與角色 `reference_image` 權利閉包），並新增選用 16:9 長片目標 `youtube_longform`（`in_all = False`，上限 43,200 秒）。
- **C2 3 GB 低記憶體串流與長片管線**：`autopilot.film()` 來源雜湊去重；`grade.grain()` 改用快取 512x512 零均值高通母磚與 AVX2 飽和加減；`CardLayer._band()` 改零拷貝 `broadcast_to`；`assemble()` 改單遍時間軸串流批次求解；新增 `framecraft/qa/stream_bus.py` 1024 幀滑動區塊（8 幀重疊）串流 QA 與前／中／後 30 秒分塊音訊比對；新增 `framecraft longform`（16:9 多章節組裝、`chapters.txt` 與先 `clip` 再 `reframe` 短片重製）。
- **C3 五種安全幀數守恆轉場、`smart_edit` 與統一快取**：新增 `dip_dark`、`slide_cover`、`luma_wipe`、`match_zoom`、`glitch_cut`（單峰平滑包絡、相對亮度變化硬鎖 < 0.08）；新增 `smart_edit.py`（對拍切點與只裁切頭尾靜止廢幀，不動 `camera="locked"` 與配音中段）；新增 `framecraft/cache.py` 原子 `.part` + `os.replace` 寫入、`clean --max-gb` 與 `memory.low()` 單工鎖。
- **C4 資安與本機 GPU 硬隔離**：抽出統一 `net_guard.py` 封鎖 `169.254.169.254`、非公開 IP 與 DNS Rebinding，遠端權杖退回本機預設端點時強制清空；新增 `FRAMECRAFT_DISABLE_LOCAL_GPU=1`、`--no-local-gpu`、`framecraft route` 與 `doctor` GPU 鎖定報告；`tools/privacy_scan.py` 補齊 Modal、Replicate、fal.ai 與私有 Webhook 偵測規則。
- **C5 四角色創意分鏡、誠實參考藍圖與實投校準**：新增 `framecraft ideate`（四角色、6 賽道、直式／橫式、2 組 A/B 鉤子與 3+ 軸 `hook_axes.json`）、`framecraft analyze-ref`（僅讀本機實檔 `-protocol_whitelist file,pipe`，零爬蟲零拷貝）、`framecraft benchmark`（12 條硬閘含 `FACE_CARD_OCCLUSION` 字卡壓臉與前 3 秒寒暄檢查，預估維持 `UNVERIFIED`）與 `framecraft calibrate`（須同賽道 n >= 20 且單支 >= 1000 觀看方擬合目標區間）。

### v2.0.0

- `framecraft viral-plan`、`framecraft sfx`、`framecraft safezone` 與 `framecraft audit-production`：補齊從零到完整短影音的最後四塊拼圖（四種結構化短影音敘事藍圖、帶通微音效與無縫循環檢查、五大短影音平台 UI 遮擋安全區檢查，以及算圖前整合節奏、擬音與 Flow／Colab 排程的一鍵稽核）。
- `framecraft audio-realism`：實體 Foley 擬真與材質分級閘門（`soft_organic` 上限 -26 dBFS RMS、高於背景音樂不超過 +3 dB），攔截錯誤塑膠包裝替身、6 kHz 以上刺耳雜訊與 80 Hz 以下低頻轟鳴。
- `framecraft rhythm`：防重複視覺節奏閘門，於算圖前（`--brief`）與成片上攔截連續超過 2 刀同主體及單一主體逾 45% 片長的單調剪輯；預估維持 `UNVERIFIED`。
- `framecraft schema` 與 `framecraft lint-rules`：直接輸出 `brief`、`timeline`、`job`、`words` 的權威 JSON Schema，並將提示詞雜訊字與 `web_renderer/` 非決定性 API 轉為可執行檢查。
- 盲測消融裁減代理手冊：依預註冊門檻（+2.0 分）裁除 4 份冗餘 `SKILL.md`，由 7 份（21.5 KB）縮減為 3 份核心手冊（6.1 KB，-71.7%），報告見 [docs/PROSE_AUDIT_AND_ABLATION.md](docs/PROSE_AUDIT_AND_ABLATION.md)。
- 開放生態整合：新增 `opencut` 與 `remotion` 匯出器（`--to opencut,remotion`）、`Kokoro-FastAPI`、`Chatterbox`、`F5-TTS`（強制語音克隆同意檢查）與 `MMAudio` 轉接器，以及 `LTX-Video` 與 `MMAudio` 的 ComfyUI 工作流範本。
- 修復 15 項實測反例缺陷（涵蓋 `silence`、`beatsync`、`master_assembler`、`flash_gate`、`fal_video`、`flow`、`mcp_server`、`autopilot`、`voiceover`、`words`、`vqa_gate`、`cpm_dag`、`ablation_harness`），補齊 14 個歷史缺陷家族之零依賴縮減屬性測試，並加速核心熱點（`audio_seconds` WAV 862x、`onsets` 4.75x、`clipper` 4.44x、`probe` 4.18x、`retime` 4.01x）。
- CI 只在 Ubuntu 與 Windows 執行，不再測 macOS。

### v1.6.0

- **行為改變**：`framecraft autopilot --approve-publish` 只送出已停在 HOLD 的成片，不再重做。企劃、成片、`provenance.json` 或規則檔任一與那次執行不符就什麼都不送，新錯誤碼 `APPROVAL_STALE`。以前一個指令可以做完直接送，現在必須先有 HOLD 成片。結果寫在 `publish_report_A.json` 或 `publish_report_B.json`，`report.json` 維持 HOLD。v1.5.0 做的成片要先重跑一次才能核准。
- 核准逐平台判定：試跑時只要還有平台可送就停在 HOLD，並寫明被擋的平台與原因；核准時送往其他平台，都處理完後以 `PUBLISH_BLOCKED` 收尾；失敗、結果不明與處理中優先回報。MCP 的發布預檢判定相同。以前試跑會直接以 FAIL 結束。全部被擋或權利未釐清時仍不能核准。
- 企劃與用到的檔案沒變時，重跑沿用聲音母帶與成片，不再重新編碼，報告以 `reused` 標示。字型、編碼器選項、FFmpeg 或 FrameCraft 版本改變，或檔案被改動，都會重做。閘門每次仍重新檢查。升級後第一次執行會重做一次。
- `framecraft clean DIR`：列出舊執行紀錄、快取與殘檔，加 `--apply` 才刪。可用 `--days` 與 `--category` 限定。成片、HOLD 報告、核准紀錄、收據、企劃與你提供的素材不刪。
- ComfyUI（`comfy_remote`、`comfy_local`、`custom`）：同一份工作只送一次。送出前先寫 `<鏡頭>.comfy.json`，逾時或當機後下次執行會取回結果；無法確認是否送達就停止，重送需 `--force-resend SHOT`。伺服器上失敗或整份被拒絕的執行可以再送；只有部分節點被拒絕時，其餘已在佇列，會報錯並保留紀錄，不再送一次；自訂工作流沒填 `output` 時不猜結果，要先指定節點；回應遺失而工作流有多個輸出節點時也一樣。
- FFmpeg 卡住時連同子行程一起結束，只留一行錯誤，不留半成品。`FRAMECRAFT_STALL_S`（120）為等下一幀的上限，`FRAMECRAFT_TIMEOUT_S`（900）為單一指令的上限。
- `framecraft structure` 與 `framecraft fx` 遇到缺少、空白或格式錯誤的檔案，只印一行錯誤並以 1 結束。
- MCP 伺服器另支援 2026-07-28 版協定，不需交握；舊版行為不變。仍是六個工具，沒有發布工具。
- `framecraft vqa --ref` 另比對亮度、閃爍、小範圍色塊，以及聲音的響度、延遲、長度與內容。以前能過的比對現在可能不過。
- `framecraft voice install`：同意後下載 BreezyVoice，企劃不必設定就有華語與英文旁白，在 CPU 執行。預設音色 `female_tw` 為衍生合成音色，由字錯率（1.4%）與口音分類器（0.925）兩項門檻選出。你的錄音、指令與 kokoro 仍優先。
- `framecraft transcribe`：錄音轉 `words.json` 與 `.srt`，標示 `"text_source": "recognized"`。不覆寫既有檔案。
- `tools/render_regression.py --base REF`：用新舊程式各做一次示範片，逐幀比對畫面、聲音與時間。CI 只作提醒，不擋合併。

誠實限制

- `--encoder auto` 的成片若因閘門不過而改用 `libx264`，下次執行會再試一次硬體編碼，不沿用。
- `clean` 只認得 DIR 內的企劃，別處的企劃若引用這裡的快取檔，它不知道。
- 發布流程仍只以假平台測試，沒有用真實帳號送過。
- 沿用只及聲音母帶與成片，完整的續跑快取尚未完成。
- ComfyUI 只送一次以假伺服器測試。兩個程式同時送同一份工作時看不到彼此。
- `female_tw` 未經真人試聽。口音分類器約十段錯一段，且分類器與調音都用到 Common Voice，並非完全獨立。滿載時合成時間為音長的 6.2 到 7.8 倍，閒置時沒有量過。
- `transcribe` 在 100 段台灣華語上的字錯率為 11.9%（`small`）與 6.6%（`breeze-asr-25`），發布前要校對。
- MCP 2026-07-28 對照官方 schema 檢查，沒有用該版本的實際客戶端測過。
- `--ref` 的亮度、閃爍與聲音門檻未經校準。回歸工具只涵蓋示範片用到的部分，不含 Three.js、Manim、Blender、語音與硬體編碼。

### v1.5.0

- `framecraft studio --root DIR`：本機網頁檢視台，只用標準函式庫，不必建置。可播放成片、A/B 並排、看閘門報告與封面候選、編輯 `brief.json`，並逐一排隊重跑或取消。它是檢視器，沒有時間軸編輯。HOLD 時只顯示要在終端機執行的指令：頁面沒有發布路由，重跑也不帶 `--submit`。企劃在成片後改過就不顯示指令。重跑仍會執行你設定的語音指令與來源插件，可能用到付費服務。
- Studio 只綁 `127.0.0.1`，檢查 `Host`、`Origin` 與每次啟動更換的權杖，CSP 為 `default-src 'self'`，影片支援 HTTP 206。
- `framecraft autopilot --draft`：從原尺寸的已完成鏡頭縮成短邊 540 的 `draft_*.mp4`。不過閘門、不進 `provenance.json`、不能發布，檔案內也有標記，改名無效。
- `--encoder auto`（`autopilot` 與 `assemble`）：最後組裝可用硬體編碼，先以成片尺寸實編 12 幀彩條，檢查幀數、`yuv420p`、BT.709 與顏色。母帶預設仍是 `libx264`，引擎產出的鏡頭一律不用硬編。測試不過或超過 20 秒、編碼器報錯、產出無法讀取，或任一閘門不過，會改以 `libx264` 製作；報告固定寫出 `encoder_used` 與 `fallback_reason`。
- 新引擎 `fal_video`：fal.ai 文生影片。送出前先寫入 `fal_ledger.json`，結果不明就停止，不重送；同一狀態資料夾內，已付費的片段下次執行會接著取回，再送一次需 `--force-resend`。`--max-usd` 是同一份企劃跨次累計的送件前預算閘，只有官方估價為 `complete` 且 `exact` 才自動放行，其餘要用 `--accept-usd` 明示大於 0 的金額。
- 修正：較新的 FFmpeg 會忽略輸出選項中的原色與轉移曲線，成片只標到矩陣。現在三項都標為 BT.709。
- `assemble` 先寫暫存檔再換名，中途停止不會毀掉上一支成片。
- `framecraft doctor` 新增硬體編碼實測與 `FAL_KEY` 檢查。既有片段的快取鍵不變。

誠實限制

- `fal_video` 沒有用真實帳號跑過，只以公開 API 格式的假伺服器測試。預算閘加總的是估價，不保證帳單金額。
- 硬體編碼只在 `docs/TESTED.md` 列出的硬體實測過，其餘以假 FFmpeg 測試。編碼器在成片途中卡住時不會自動退回。
- 硬編檔案通常比 `libx264` 大或畫質略低，所以不是預設。
- Studio 沒有帳號系統，網址含權杖，請勿轉貼；不要用反向代理對外開放。

### v1.4.1

- `framecraft trim-silence`：以能量法（NumPy 與 FFmpeg，無語音模型）剪掉停頓，門檻、最短停頓與保留邊界可調。影片、音軌、`words.json` 與 `timeline.json` 共用同一份幀級保留清單。字絕不切掉，文字與長度不變，只移動時間。變動幀率或旋轉的手機影片會先整理成 `steady.mp4`。
- `framecraft export`：匯出 OpenTimelineIO（`.otio`）與 FCPXML 1.10（`.fcpxml`），只用標準函式庫。內容為切點、素材入點、旁白／音樂／音效分軌 WAV 與 `.srt`；只有混音母帶時拒絕。預設把片段複製進資料夾並寫相對路徑，`--absolute-paths` 才寫完整路徑。
- 每次匯出都寫 `export_report.json`：`lost` 列出帶不過去的項目，`lossless` 固定為 `false`，三套軟體的實機匯入標為 `not recorded`。
- 插件新增 `framecraft.sources` 與 `framecraft.exporters`，共五組。鏡頭可用 `"fetch": {"plugin": "...", "ref": "..."}` 由來源插件取得片段；失敗時代碼為 `SOURCE_UNAVAILABLE`。
- 權利硬邊界：來源插件自報 `allowed` 一律記為 `unknown`，只有你在 `assets` 申報才放行；`forbidden` 永不解除。
- 新文件 `docs/PLUGINS.md`：介面、`yt-dlp` 插件的安全規格、剪映／CapCut 接軌方式。
- 新欄位 `BriefShot.fetch`，未使用時不寫入檔案；已完成片段的快取鍵不變。

誠實限制

- 沒有在 Premiere Pro、DaVinci Resolve 或 Final Cut Pro 實際匯入過。檔案依公開 schema 與 DTD 檢查。
- `trim-silence` 只看響度，分不出人聲與噪音，也不移除呼吸聲與贅字。`words.json` 的時間若是估算的，被字蓋住的停頓會保留，報告會寫出秒數。
- autopilot 的佔位配樂把底樂與切點重音放在同一個檔案，匯出時整軌算音樂。
- 片段會複製一份，長片需要相同的磁碟空間。攝影機寫入時間碼的片段，匯出一律從 0 起算。
- 引擎與人聲插件自報的授權仍照原樣記錄；硬邊界只管來源插件。

### v1.4.0

- 字幕：`backing: "outline"`（不透明的硬邊外框）與 `word_motion: "pop"`（正在唸的字短暫放大，每一級都以真正字級重新光柵化）。兩者合稱 preset `bold_pop`，可寫在 `captions`，或用 `framecraft assemble --caption-style bold_pop`。旁白段落的 `second_line` 加上靜態的第二語言。
- 字母的樣子只由 `CardLayer.mask_at(frame)` 一處決定，求解、繪製與成片量測三處共用；報告新增 `karaoke_pop`，為放大期間各幀的最低對比。
- 鏡頭開頭的選項擴充：原有 `enter`（`cut`、`punch`、`dip`）不變，另可改用 `transition`：`flash`、`zoom`、`whip`、`dissolve`、`slide`，2 至 12 幀。總幀數、切點與聲音不動。`dissolve` 與 `slide` 只加長前一個鏡頭的素材；素材不夠會報錯，不會定格補足。
- `look`：`lut`（`warm_film`、`cool_tech`、`mono` 或 `.cube`）與 `grain`（0 至 3）。順序固定為解碼、轉場、調色、顆粒、字卡、編碼，因此對比是對著有顆粒的畫面求解。顆粒不含局部平均值，靜止圖加上最大顆粒仍會被 `static_runs` 與 `detect_frozen_background()` 抓到。
- `FLASH_LIMIT`：一秒內大面積閃光超過三次即判失敗，依 WCAG 2.3.1，含飽和紅。已納入 `framecraft vqa`、autopilot 與 MCP 稽核。
- `framecraft hook-gate`：`HOOK_BLACK` 判失敗；`HOOK_TEXT_LATE`、`HOOK_VOICE_LATE`、`HOOK_TEXT_DENSE`、`HOOK_SILENT` 只警告，門檻一律 `UNVERIFIED`。
- `framecraft hooks`：每個變體一份企劃，對照組對上單一變因。
- `framecraft compose pip | split`：先把兩個畫面合成一般素材。圖片的緩慢推近在 `provenance.json` 記為 `motion_evidence: "synthetic"`。
- 兩份新 Skill：`hook-lab` 與 `creator-visual-grammar`，共七份。
- 三個離線範本 `examples/templates/`，以及 README 首屏的三支展示片，由 `tools/render_hero_showcase.py` 重現並附各自的 `report.json`。
- 新欄位：`Cut.transition`、`Card.word_motion`、`Card.second_line`、`Timeline.look`、`Captions.word_motion`、`Segment.second_line`、`BriefShot.transition`、`BriefShot.card_size`、`Brief.look`、`Asset.motion_evidence`。未使用時不寫入檔案，v1.3 仍讀得懂，已完成片段的快取鍵不變。

誠實限制

- 新的閃光閘門也會檢查舊企劃：含頻閃的片以前會過，現在不會。它依定義計算，不是醫療認證。
- 顆粒會增加檔案大小；`grain` 或 `lut` 會讓組裝變慢。
- `.cube` 的授權請自行確認，`provenance.json` 不會列出它。
- `bold_pop` 為每個字預留放大後的寬度，因此字距比一般字幕寬。
- 三支展示片與範本都是程式繪製的光影，不是實拍素材。

### v1.3.1

- 安全：`framecraft-studio` 尚未上架 PyPI，文件與 `doctor` 的安裝指令全部改為釘選 tag 的 GitHub 原始碼，移除 `uvx` 寫法。未上架的名稱若被他人搶註，照舊指令安裝就會裝到別人的程式。
- 五份 Skill 隨 wheel 與 Docker 映像檔安裝，移到 `framecraft/_skills/`。`framecraft skills install --dest DIR` 複製到你指定的資料夾，已存在的檔案絕不覆寫。
- 新增 `.github/workflows/publish.yml`：只能手動觸發，先建置並實測 wheel，再以 OIDC 發布同一個檔案。PyPI 開通前不會執行。
- 字卡對比改為兩趟串流求解：記憶體不再隨字卡秒數增加，襯底與對比數值不變。
- 從片段中間取幀時先跳到關鍵幀再精確修剪，與舊做法逐幀相同；開放式 GOP、TS 等無法保證的檔案仍從頭計數。
- 沒有標示色域的 HD 片段轉檔時補標 BT.709，不再偏色；報告的 `assumed_color` 會列出補了什麼。已轉過的這類片段會重轉一次，其餘快取不變。
- FFmpeg 中途結束時，編碼立即停止並回報原因，不再算完剩餘畫面。
- `--memory-profile auto | standard | low`：`auto` 讀取實體記憶體與容器的 cgroup v2 上限，6 GiB 以下改為逐一執行。成片尺寸與品質設定不變。
- 「哪些測過」長表移到 `docs/TESTED.md`。

誠實限制

- `auto` 只認得 cgroup v2，而且只看容器自己的上限；cgroup v1 請手動指定 `low`。
- 直接放進 timeline、沒有經過轉檔的未標示 HD 片段，仍由 FFmpeg 判定色域。
- `low` 模式下 faster-whisper 每段旁白都要重新載入模型。

### v1.3.0

- `framecraft clip`：從長片挑出前 N 段不重疊的片段並切檔，依響度、語速、關鍵字與鏡頭切換評分，完全離線。附 `words.json` 時不會切在字中間。`--copy` 不重新編碼。
- `framecraft reframe`：橫片轉 9:16，跟隨單一人臉（OpenCV 內建 Haar 偵測），沒有人臉時改跟動態與畫面細節；死區加指數移動平均避免晃動，換鏡頭時直接跳位。AAC 音軌原樣保留。
- `framecraft beatsync`：純 NumPy 找節拍與 BPM，並可把企劃的切點移到拍點上，總片長不變。
- `framecraft covers`：五張封面候選 PNG，排除黑幀、空白、模糊與相似畫面，可另存壓上標題的預覽。由人挑選。
- 平台 `postiz`：經自架或雲端的 Postiz 存草稿、排程或發布。同樣受檢核、權利閘門、`--approve-publish` 與收據管制。必須指名，`all` 不包含它，以免同一帳號發兩次。
- `framecraft analytics`：讀取 YouTube Studio、TikTok、Instagram 的 CSV 與 YouTube Analytics JSON，彙整 3 秒留存與完播，並比較 A、B。樣本不足時不下結論，缺少的數字保持空白。
- `doctor` 新增人臉偵測與 Postiz 兩列。
- 相依套件改為 `opencv-python-headless>=4.10,<5`：OpenCV 5 移除了 Haar 偵測。環境若已是 5，其餘功能照常，`reframe` 會改跟動態並在報告註明。
- 發布器允許以 http 連到本機（自架 Postiz）；其他位址仍強制 https。

誠實限制

- Postiz 只以假伺服器測試，從未使用真實伺服器或帳號。YouTube、TikTok、Instagram、X 以外的網路不檢查其限制。
- 評分是在單一影片內排序，不是流量預測；它聽不懂內容，請逐段看過。
- Haar 只認得大致正面的臉，多人對談不會切換說話者。
- 節拍偵測以合成鼓點驗證；速度飄移或沒有鼓的音樂可能不準。
- 匯出檔欄位名稱依常見格式撰寫，平台改名時會列在 `unused_columns`。

### v1.2.0

- 企劃可加 `voiceover`：每段旁白綁鏡頭或時間，A、B 各有獨立音軌。沒有此欄位時，行為、輸出檔與快取鍵不變。
- 人聲來源：你的錄音、你的外部指令、隔離環境中的 Kokoro。FrameCraft 不內含語音引擎，也不新增相依套件。
- `words.json`：以腳本為顯示文字，faster-whisper（選用）只提供時間；未安裝時估算並標明 `script_estimated`。
- `mode: "karaoke"` 字卡：逐詞高亮，兩種字色在編碼後都必須達到 WCAG 4.5。
- 人聲出現時以 `sidechaincompress` 壓低底樂，母帶 -14 LUFS、最高 -2 dBTP，並回報實測壓低量。
- `framecraft subtitles` 匯出 `.srt` 與 `.ass`；`framecraft assemble` 新增 `--voice` 與 `--words`；`doctor` 列出選用的語音程式。
- `framecraft autopilot --topic`：由 OpenAI 相容的語言模型寫出關於主題的完整企劃，經格式與時間軸檢查。未設定模型或回答不能用時，以明確代碼停止，不會改用示範分鏡。
- 鏡頭可寫 `stock_query`：從 Pexels 或 Pixabay 抓取符合方向與長度的影片，快取在本機，並把供應商、頁面、作者、授權與 `caveat` 寫進 `provenance.json`。
- 引擎 `custom`：執行任何從 ComfyUI 匯出的 API 工作流，以 `bind` 指定要填入的欄位，送出前以 `/object_info` 查缺少的節點。`examples/comfy_workflows/` 有兩份範本。
- 插件：套件可用 entry points `framecraft.backends`、`framecraft.tts`、`framecraft.publishers` 加入引擎、人聲與平台，`doctor` 會列出。
- `assets` 的申報改為補充已知的授權資料，不再整筆取代；`nc_restricted` 的工作流不能靠申報放行。
- `framecraft mcp --root DIR`：純標準庫的 MCP 伺服器，六個工具（診斷、企劃、組裝、稽核、字幕、發布包），沒有任何發片工具。路徑限制在一個資料夾內，結果只寫進新資料夾。
- `Dockerfile`（純 CPU、非 root）與一鍵 Colab 筆記本 `notebooks/framecraft_colab.ipynb`。
- `docs/assets/` 三支由真實管線算出的展示 GIF，以 `tools/render_showcase_gifs.py` 重現。
- `framecraft --version`。

誠實限制

- MCP 只支援以 `initialize` 開場的協定版本（到 2025-11-25）；已用行程實測，尚無在 Claude Desktop、Cursor 或 T3 Code 內執行的紀錄。
- `Dockerfile` 由 CI 建置與執行，沒有實機紀錄。Colab 筆記本只檢查格式與指令，沒有在 Colab 執行過。
- `--topic`、Pexels、Pixabay、`custom`、Kokoro 與四個平台的發布 API 只以假伺服器或替身測試，從未使用真實金鑰或帳號。
- 未裝 faster-whisper 時字幕時間是估算值。觀看預估一律 `UNVERIFIED`。

### v1.1.0

新增

- `framecraft autopilot`：從企劃到發布包的八階段管線，含排程與預算、引擎路由、視覺、聲音母帶、品質硬閘、規則與發布。`--demo` 離線、純 CPU，產出一支可播放的 9:16 影片；`--ab` 產出兩支換鉤子的變體，各有自己的母帶音軌。`--template` 只把標題套進示範分鏡，不會冒充該主題的成片，也不能送出。
- `framecraft publish`：六個平台的規格檢查與發布包。YouTube Shorts、TikTok、Instagram Reels、X 可經官方 API 送出；Bilibili 與小紅書／抖音只產出手動上傳包。預設只檢查，不送出。TikTok 要等平台回報完成才算 `published`，逾時回報 `processing`。YouTube 可用 refresh token 換發。
- 收據存在使用者層級並加鎖：換資料夾、重新編碼、同時執行都不會重複發布；當機後可續查。`--force-republish` 才能刻意重發。
- `provenance.json` 與商用權利閘門：商用企劃有任何素材權利為 `forbidden` 或 `unknown` 就不發布。
- `framecraft doctor`：找出混裝的同名套件與多個 OpenCV，檢查 FFmpeg、字型、選用套件、Chromium、ComfyUI 與權杖是否設定（不顯示內容）。
- 凍結背景偵測 `detect_frozen_background`：主體在動、背景卻是靜止圖時判定失敗，並容許 4 幀以內的編碼脈衝。cut 標為 `"camera": "locked"` 時只警告。
- 字卡襯底 `edge_band`（電影漸層）與 `clean_shadow`（貼字光暈）、`rise` 動態、`punch` 與 `dip` 轉場。
- `procedural` 後端：用 NumPy 繪製星雲、水光、光帶、點網絡，不需瀏覽器。
- 聲音母帶（AAC 編碼後量測）、視覺報告 PNG、`docs/demos/` 示範圖與產生腳本。
- `ffmpeg` 選用套件；沒有 `ffprobe` 也能運作。沒有中文字型時，拉丁文字改用 Pillow 內建字型。
- 企劃、timeline、報告、權利紀錄與收據都有 `schema_version`，較新的版本會明確拒讀。後端名稱、幀數與幀率規則集中在單一 registry，外來片段統一轉檔。
- CI 在 Ubuntu、Windows、macOS 建置 wheel，於乾淨環境安裝後實跑 `doctor` 與示範片。

變更

- 發行套件改名為 `framecraft-studio`，因為 PyPI 上的 `framecraft` 是別人的套件。匯入名稱與 `framecraft` 指令不變，另有同義指令 `framecraft-studio`。從舊名稱升級請先執行 `pip uninstall framecraft`。
- `framecraft retention` 改名為 `framecraft structure`，模組 `viral_retention_gate` 改名為 `structure_gate`。舊名稱保留一版並顯示警告。
- 音訊與影片長度差超過 0.1 秒會報錯 `AudioDurationMismatchError`，不再默默補靜音或截斷。純背景音樂請設 `audio_loop`。v1.0.x 能組裝的 timeline 可能因此失敗。
- 凍結背景檢查預設開啟，上限 1 秒。真的固定機位鏡頭請標 `"camera": "locked"`，v1.0.x 能過的影片可能因此失敗。
- README 拆成英文與繁體中文兩份。

修正

- 字卡求解器與成片閘門量測的像素範圍不同，背景有小亮點時可能組裝通過、成片卻不及格。現在共用同一個範圍，並留更大餘裕。

### v1.0.1

- 修正字卡經 H.264 `yuv420p` 壓縮後，對比在部分平台與字型上低於 4.5：編碼前的目標由 4.65 提高到 5.2，襯底會略強；組裝器與成片閘門改為量測同一範圍（含字緣外圈）。
- 襯底全滿仍達不到 5.2 的文字顏色（例如中灰、部分深紅）現在會直接報錯。
- 新增回歸測試：白、金、深色字的上中下三層在編碼後都要有 4.5 以上。

### v1.0.0

首次公開版本。

- 後端：`flow`、`colab`、`comfy_remote`、`comfy_local`、`diffusers_local`、`blender_local`、`threejs`、`manim`，以及 Remotion 範本，共用同一份 `JobSpec`。
- ComfyUI 工作流：Wan 2.2、LTX-Video、CogVideoX 首尾幀，FLUX.1 schnell 靜態圖，並可查佇列。
- Three.js 可載入雜湊鎖定的 GLB。
- 本機 LLM 路由：llama.cpp、Ollama、vLLM；模型只能提出疑慮，不能推翻規則。
- 五組規則預設包與紅隊案例。
- 留存結構閘門與 A/B 鉤子矩陣；觀看預估一律標註 `UNVERIFIED`。
- 逐幀守恆組裝、技術檢查、關鍵路徑排程、盲測消融。
- 五組 Skills、單一指令入口 `framecraft`、涵蓋壓縮包的隱私掃描。

## English

### v7.0.0

- **ComfyUI 14B Talking-Portrait Backend (`reelforge/backends/talking_portrait.py`, `post/lipsync_adapters.py`, `reelforge talking-portrait`)**: Decouples InfiniteTalk and Wan 2.2 S2V-14B (`draft_4step` vs `master_20step` mutually exclusive presets) via `comfy-stack-manifest/v1` `role_id` resolution, adds `pad_audio_to_4n_plus_1()` lossless 48 kHz + 16 kHz mono padding, injects GPU precision/attention/BlockSwap directly into ComfyUI node JSON with `<24 GB` Host RAM OOM protection, and resamples FPS cleanly via `conform_fps_with_audio_remux()`.
- **Documentary Audio-First J/L-Cut & Room Tone Engine (`reelforge/post/doc_timeline.py`, `reelforge doc-timeline`)**: Overridable `documentary_interview`, `shorts_social`, and `broadcast_ebu` profiles, pause-valley snapping, short B-roll single-side bridge collision checks, CJK/Latin pacing bands, and continuous band-limited pink room tone eliminating `-inf dB` digital silences.
- **Strict Naturalness Lip-Sync QA Upgrade (`reelforge/qa/lip_sync_gate.py --strict-naturalness`)**: Preserves 100% backward compatibility with `run_gate()` while adding RANSAC background camera-motion subtraction (`STIFF_UPPER_FACE`), noise-subtracted 8.0 kHz brick-wall air checks (immune to room tone and deep voices), and strict true-bilabial `b/p/m` (excluding `f`) asymmetric closure verification.
- **Shorts Rhythm Gate & Zero-Phase Vocal-Band EQ Ducking (`reelforge/qa/shorts_rhythm_gate.py`, `post/audio_master.py`, `reelforge shorts-rhythm`)**: Reuses pure-NumPy `beatsync.py` for beat entry, cut alignment, drift, and `1.00x` speed verification, plus zero-phase time-varying 1131 Hz Peaking Bell EQ (Method A) and runtime-probed 4th-order Linkwitz-Riley `acrossover` fallback (Method B, `normalize=0`).
- **Float32 D65 CIELAB `ΔE00` & Motion-Immune Exposure Flash Gate (`reelforge/qa/color_truth_gate.py`, `reelforge color-truth`)**: Exact float32 sRGB -> linear D65 XYZ -> IEEE CIELAB `CIEDE2000` with optional Bradford chromatic adaptation, plus cut-masked 10-frame sliding MAD spike ratio catching single-frame flashes without false positives on high-motion shots.
- **Kernel-Radius Safe Camera Envelope & Motion Bridge (`reelforge/post/motion_bridge.py`, `reelforge motion-bridge`)**: Analytical shot-wide overscan `K_env` (`r_k=4 px`), strict `BORDER_CONSTANT` zero-leak resampling, LANCZOS4 vs `INTER_AREA` anti-aliasing split, and frameless WCAG >= 7.0 optical-shadow dual-tier subtitles.
- **7-Stage Director State Machine, `comfy-stack` Manager & 2 Lean Skills (`reelforge/director/studio.py`, `backends/comfy_stack.py`, `_skills/`)**: 7-stage SHA256 receipt chain delegating scheduling to `cpm_dag.py` with hard `auto_publish_allowed=False` / `approve_spend=False` locks, stdlib `urllib` HF LFS `oid`/`sha256` verification, `--commercial-only` L3/L2 license gating, priority `hot_ssd` `extra_model_paths.yaml` emission, non-destructive storage planning, and 7 total `SKILL.md` files kept within `<= 3,150 B`.

### v6.3.0

- **100-Style Composable Cinema & Visual Grammar Matrix (`reelforge/styles_matrix.py`, `reelforge styles --matrix` / `styles-matrix`)**: Clean-Room expansion into 10 categories x 10 styles (**100 orthogonal composable styles** spanning cinema narrative, commercial product, papercraft, 3DGS spatial, product UI Shotcraft, editorial 2D, anime/illustration, Manim math/data, film retro, and social creator hooks) with `+` modifier composition and full mapping to the 22 canonical `StylePack`s and 7-track `STYLE_BENCHMARKS`.
- **Shotcraft 36 Recipes, 12-Principle Spring Physics & One-Take Continuous Camera (`reelforge/motion/physics.py`, `shotcraft.py`, `opencut_remotion.py` v2)**: Analytical 2nd-order damped spring solver, 12 parameterized animation principles, 36 structured Shot Recipes, continuous single-camera spatial choreography (zero slide-deck jumps), deterministic HTML-to-Video compiler (zero `rAF`/`Math.random`), offline pure-CPU multi-subframe renderer, and `reelforge.remotion.props.v2` data export.
- **Native Blender-in-the-Loop + Blender MCP 4-Mode Bridge (`reelforge/backends/blender_stage.py`, `reelforge blender-stage`)**: Unified `dry_run_bundle`, `colab_gpu`, `local_cpu` (strictly locked to CPU under `REELFORGE_DISABLE_LOCAL_GPU=1`), and loopback-only `blender_mcp` JSON-RPC bridge with AST safety whitelist, `BLACKMAN_HARRIS filter_width=1.0`, and `Khronos PBR Neutral` defaults.
- **5-Dimension Pure-CPU Anti-AI-Slop Hard Gate (`reelforge/qa/anti_slop.py`, `reelforge anti-slop`, `benchmark-style --with-anti-slop`)**: Quantitatively catches neon purple-blue smooth slop blobs, rigid mirror-symmetric slideshow stiffness, AI cliches/catalog drone/emoji spam, pill-badge card clutter, and cross-project template monotony; wired into `benchmark-style` with Clean-Room concept attribution in `NOTICE.md`.
- **SAM 3 (L2 Gated) + Real-ESRGAN (L1) Enhance & Matte Stage Bridge (`reelforge/backends/enhance_stage.py`, `reelforge enhance-stage`)**: Registered `MODEL_LICENSES["sam3"]` as L2 (requiring explicit commercial confirmation; L1 default `sam2_birefnet`), bundled ComfyUI workflow template, and deterministic pure-CPU Lanczos+Unsharp fallback with 100% frame conservation.
- **5-Piece Production Bible Generator, MCP Expansion & Lean Skills (`reelforge/planner/production_bible.py`, `reelforge produce-bible`, `autopilot --bible-dir`, `mcp_server.py`)**: Generates `01_SCREENPLAY.md`, `02_SCRIPT.md`, `03_STORYBOARD.json/.md`, `04_BLENDER_STAGE.json`, `05_VIRAL_BENCHMARK_AUDIT.json` (with custom `--viral-corpus` benchmarking and `UNVERIFIED` forecasts), and executable `brief.json`; expanded MCP server to 8 non-publishing tools and tightened all 5 `SKILL.md` files under the `<= 3,200 B` prose hygiene budget.

### v6.2.0

- **Same-Track x Multi-Style Viral Benchmark Registry (`reelforge/benchmark/style_benchmarks.py`)**: Added **7 mainstream visual tracks** (`luxury_editorial`, `hyper_asmr_bev_food`, `product_cinema_fooh`, `anime_cinematic_cm`, `hd2d_pixel_diorama`, `kinetic_explainer`, `silent_hook_twist`) backed by **30 publicly verified references** (100% open-source, zero private brand names) and quantifiable thresholds (`first_motion_s`, `asl_range_s`, `min_distinct_transitions`, `max_repeat_shot_ratio`, `min_dynamic_range_luma`, `min_micro_contrast`, `min_text_free_ratio`, `min_wcag_contrast`).
- **Anti-Toy-Quality 6-Axis Visual Excellence Gate (`reelforge/benchmark/visual_excellence.py`, `reelforge benchmark-style`)**: Objective 0-100 scoring across dynamic range & highlight rolloff, micro-contrast sharpness & anti-denoiser-smear acuity (`SOFT_BLUR_DETAIL`), shot diversity & anti-repetition, pacing & transition variety, typography breathing space, and opening impact / A-V sync with a hard **`>= 85` pass threshold** (`PASS_EXCELLENCE`); scores below 85 or flat/soft-blur/repetitive/cluttered renders fail with **`FAIL_TOY_QUALITY`** and actionable per-axis fixes.
- **Flow + Colab Cloud High-Craft Recipe Bridge (`reelforge/backends/cloud_recipes.py`, `reelforge cloud-recipe`)**: Generates AST-verified **Blender 4.x Cycles GPU (`filter_width=1.0` Blackman-Harris, `samples>=128`, restrained `--sharpen` compositor pass) + ComfyUI/Diffusers Colab notebooks** (`--target colab`) and benchmark-aligned **Flow 2K Keyframe + Omni/Veo shot sheets** (`--target flow`, JSON + Markdown), strictly locked to `HOLD` (`approve_spend: false`) with zero hardcoded secrets or personal paths.
- **5th Bundled Skill & Playbook Upgrades (`reelforge/_skills/`)**: Added `viral-style-benchmark/SKILL.md` and upgraded `universal-style-mastery/SKILL.md` and `hook-lab/SKILL.md` while keeping all 5 skills within the `<= 3,200 B` prose hygiene budget.

### v6.1.0

- **22 StylePacks & Smart Intent Router (`reelforge/styles.py`)**: Expanded from 17 to **22** canonical StylePacks (`hi_bit_pixel`, `live2d_vtuber`, `product_cinema_3d`, `spatial_scan_3d`, `procedural_mocap`) with 14 aliases and bilingual `route_style(intent)` intent routing.
- **Pure-CPU 3D & Hi-Bit Pixel Backend (`reelforge/backends/mini3d.py`)**: Zero-dependency NumPy 3D renderer supporting `product_box` (with UV front texture), `primitives`, `city_grid` skyline flyovers, 3-point lighting, contact shadows, `seamless_loop`, and 1-click 4x4 ordered-Bayer hi-bit pixel shader.
- **Pure-CPU 2.5D Live2D, 52 Blendshapes & 8-Dir Sprite Backend (`reelforge/backends/puppet2d.py`)**: Layered puppet animation (breathing, blinking, secondary hair sway, gestures), PCM WAV RMS lip-sync envelope, 52 ARKit blendshape presets & interpolation, and an 8-direction pixel sprite-sheet slicer.
- **AST-Verified Headless Blender Compiler (`reelforge/backends/blender_skills.py`)**: Pure-code `bpy` script compiler for `product_cinema`, `cinematic_city`, `spatial_room`, and `character_turnaround` (52 shape keys) with AST syntax and unsafe-call guards.
- **Editorial Variable Font Typography & 4th Bundled Skill (`master_assembler.py`, `_skills/universal-style-mastery/SKILL.md`)**: Added `editorial_clean` preset, automatic SemiBold (620) locking for thin-default Variable Fonts, `Card.font_weight` & `Card.strip_trailing_punct` (preserving v1.3 `Quiet` compatibility), plus the 4th lean bundled skill.

### v4.1.0

- **Camera Grammar & Cross-Shot Continuity (`reelforge/cinema.py`, `canvas2d.py`, `threejs_fx.py`, `comfy_remote.py`)**: Added `CameraGrammar` (9 shot sizes, 5 camera angles, 10 motion trajectories, 14..135mm focal lengths) compiled into real 2D camera transforms, Three.js camera params, and ComfyUI prompts; added `BriefShot.continuity_from_prev` locking the exact cut-point tail frame SHA-256 into the following shot via CPM DAG dependencies and provenance.
- **12 StylePacks & Native CPU Foreground Matte (`styles.py`, `canvas2d.py`)**: Added `vox_documentary`, `noir_mystery`, `podcast_split`, and `kinetic_editorial` (6 seed-varied palettes/layouts each passing `visual_rhythm_gate`), plus `emit_matte=True` producing L1 CPU alpha mattes offline for `behind_subject` compositing.
- **Multi-Speaker & Keyword Kinetic Typography + J/L-Cut Audio (`words.py`, `voiceover.py`, `timing.py`, `master_assembler.py`, `structure_gate.py`, `subtitles.py`, `sfx_synth.py`, `audio_master.py`)**: Added non-overlapping J/L-Cut pre-lap/tail-over, `speaker_colors`/`keywords`/`spring_pop`/`pill_sweep`/`slam`/`stagger`, layered `_draw_stack()` contrast protection, 3 frame-conserving `Cut.enter` moves (`impact_shake`/`whip_zoom`/`spotlight_focus`), `hook_grab`/`riser_hit`, and `ShotFoley.align="end_at_cut"`.
- **Script Engine, Creator Taste Profiles, Full Pipeline Wiring & `reelforge create` (`taste.py`, `script2video.py`, `ideation.py`, `viral_blueprint.py`, `enforced_rules.py`, `autopilot.py`, `cli.py`, `api.py`, `studio/server.py`)**: Added `TasteProfile`, `Script2Video` (2-column Markdown/dialogue/JSON parsing with `Speaker:` & `**keyword**` extraction, `CV >= 0.18` pacing curves, >=12s Re-Hook), 5 bilingual hook archetypes, and AI-cliche lint; wired `Brief.music`, `auto_beatsync`, Stage 3.5 `enhance` (real output SHA-256), `matte`, `lipsync`, and `broll_dir` (commercial provenance closure); added `reelforge create`, offline `Studio.make()`/`from_script()`, and sandboxed Studio `/api/styles` + `/api/create`.

### v4.0.0

- **Behind-Subject Sandwich Compositor & Dual Hard Gates (`reelforge/post/master_assembler.py`, `qa/structure_gate.py`)**: Implemented `Card.layer="behind_subject"` with per-frame `Cut.matte` sandwich compositing (`F_final = alpha_fg * F_graded + (1 - alpha_fg) * _over(F_graded, card)`), enforcing dual hard gates in both `assemble()` and `structure_gate.run_gate()`: unoccluded glyph area `p10 >= 60%` overall AND `>= 50%` per line, plus unoccluded pure-background glyph core (`alpha_fg < 0.10`) WCAG contrast `>= 4.5`; karaoke captions remain locked to `layer="top"`.
- **Foreground Matting License Tiers (`reelforge/post/matting.py`)**: Added commercial-safe L1 default `SAM2BiRefNetMatteAdapter` (SAM 2 Apache-2.0 + BiRefNet MIT) and optional `MatAnyoneMatteAdapter` hard-locked L3 `"forbidden"` (NTU S-Lab 1.0), protected by `net_guard`, `--no-local-gpu`, and atomic `.part` + `verify_matte()`.
- **Stage 3.5 Per-Shot Super-Resolution & Optical-Flow VFI (`reelforge/post/enhance.py`)**: Added L1 commercial-safe `SeedVR2UpscaleAdapter`, `RealESRGANUpscaleAdapter`, `PracticalRIFEAdapter`, and `enhance_shot_clip()`, executing strictly per-shot before caption vector drawing with zero cross-cut ghosting and strict frame conservation.
- **Semantic B-Roll Auto-Conform & Remotion Props Alignment (`reelforge/post/broll.py`, `Composition.tsx`)**: Added ASCII/CJK semantic keyword scoring and `--auto-conform` FPS normalization preserving 0-frame lip-sync alignment; added `ReelForgeShort` with `calculateMetadata` directly consuming `reelforge.remotion.props.v1`.

### v3.3.0

- **Unified Idempotent Cloud Ledger & 47-Platform Direct Factory (`reelforge/backends/cloud_ledger.py`, `http_job.py`)**: Extracted shared `CloudJobLedger` (write-ahead `submitting` state + `worker_instance_id` + `request_sha256` URL-rotation receipt resume via `/reelforge/receipts/<sha256>` preventing duplicate billing on Colab Pro / RunPod reconnects); `HttpJobBackend.for_platform()` connects built-in cloud APIs with pinned official origins, start/end keyframe & character reference payloads, and strict positive `--max-usd` budget locks.
- **Commercial-Safe AI Music, Stem Separation & ToS-Safe Suno/Udio Ingest (`reelforge/audio/music_adapters.py`)**: Added L1 commercial-safe `ACEStepMusicAdapter` (MIT), `DiffRhythmMusicAdapter` (Apache-2.0), L2 `DemucsStemAdapter` (`MUSDB18-HQ` caveat recorded in provenance), and zero-scraping local `ingest_music_export()` (SHA-256 locking, `beatsync.find_beats()`, 40 ms loop fade, and `basic_free`/unlabeled hard-locked `"forbidden"`).
- **Audio-Driven Lip-Sync Adapters (`reelforge/post/lipsync_adapters.py`)**: Added `EchoMimicAdapter` (L1), `InfiniteTalkAdapter` (L1), and `LivePortraitAdapter` (L1 MIT `YuNet`/`MediaPipe`, universal L3 `"forbidden"` lock on `InsightFace` across all adapters), mandatory `consent_recorded=True`, and per-shot isolated-voice `lip_sync_gate` checks.
- **Colab Free T4 Offline Batch vs Paid Pro HTTPS Worker Isolation (`reelforge colab-pack` / `colab-import`)**: Added `colab_free_t4_batch.ipynb` (CI-verified zero tunnels, zero keep-alive, atomic `.part` + receipt resume, `runtime.unassign()`) and `colab_pro_https_worker.ipynb` (`127.0.0.1`-only + 256-bit CSPRNG Bearer Token + `hmac.compare_digest` + strict SHA-256 receipt path validation); `colab-import` defends against Zip Slip, symlinks, and Zip Bombs while verifying SHA-256 and media containers.
- **Google Flow Resume Closure & Immediate CAPTCHA Halt (`reelforge/backends/flow.py`)**: Added `FlowBackend.resume()` reconciling credits and releasing busy locks, `kind="image"` support, `StagedFlowTransport` with stale-balance protection (`FlowNotReady`), and immediate `FlowHalted` persistence on CAPTCHA/login walls or credit drift.

### v3.2.0

- **Declarative Multi-Modal Provider Registry & 47-Platform Cloud Catalog (`reelforge/providers.py`)**: Added `~/.reelforge/providers.yaml` with 5 security locks (recursive secret rejection, forbidden custom headers / URL userinfo / query strings, whitelisted `api_key_env`, load-time metadata/RFC1918/private-IP rejection, and mandatory `--no-local-gpu` health probe verification) plus 47 built-in cloud/web AI platform profiles.
- **Weight-Level L1/L2/L3 License Gates & Biometric Consent Chain**: Classified open-source weights into L1 commercial-safe, L2 conditional, and L3 `"forbidden"` (`MMAudio`, `F5-TTS`, `MatAnyone`, `InsightFace`), enforced `consent_recorded=True` on all `lipsync` shots regardless of `intended_use`, and restricted L3 override strictly to Owner `--confirm-rights` + `Commercial-Override:<vendor>` + `https://` URL.
- **Hardware-Adaptive `StylePack` Routing & Tier 0 3 GB Offline Streaming**: Decoupled `StylePack` via `ai_upgrade` (`never` / `auto_i2v` / `hybrid_3d`), added native CJK offline templates & ASCII `Brief.id`, and upgraded `breezy_runner.py` (5-stage ONNX + `memmap`), `asr.py` (single persistent JSONL worker `tiny+int8`), and `audio_master.py` (5s `float64` bit-exact streaming).

### v3.1.0

- **7+ Honest-Tier StylePacks & Pure-CPU `canvas2d` Engine**: Added `reelforge/styles.py` (`blockbuster`, `commercial_ad`, `motion_2d`, `cgi_3d`, `anime_cel`, `stick_whiteboard`, `fresh_pastel`, `storybook_25d` plus 4 track aliases) and `reelforge styles`, each tagged with `native_cpu` / `asset_driven_cpu` / `animatic_preview`; added pure-CPU deterministic `canvas2d` (`stick_figure` with 8 Hz line boil, `manga_motion`, `ken_burns_25d`, and `flat_infographic` including 2.39:1 storyboard animatics).
- **2-Stage T2I->I2V, Character/Product Consistency & Multi-Aspect**: Added `BriefShot.keyframe_engine` DAG batching with SHA-256 keyframe locking, content-addressed `ref_image`/`style_image` binding in `comfy_custom`, `Brief.products` checks, smart cover selection (`cover_mode="smart"`), and 9:16 / 16:9 / 1:1 safe-area & publisher support.
- **Multi-Speaker Same-Shot Dialogue, Micro-SFX & Foley/BGM Mixing**: Added `Segment.speaker`, `pack_shot_segments()` exact same-shot packing, 5 calibrated micro-SFX presets (`chalk_write`, `camera_shutter`, `anime_impact`, `cinematic_riser`, `ui_pop`), 5 `audio_master.score()` moods, `ShotFoley` ceiling-clamped mixing, `prepare_bed()` 40 ms loop crossfade + fade-out, and automatic `foley.wav` stem bundling in `export`.
- **Grading, Dark-Ink Polarity Safety & 5 Zero-Loophole Style-Aware QA Upgrades**: Added 5 built-in 3D LUTs (`teal_orange`, `bleach_bypass`, `pastel_airy`, `cel_vivid`, `commercial_clean`), deterministic `2.39:1`/`1.85:1` letterbox, bounded `+-12%` cross-cut matching, 6 typography presets, dark-ink karaoke polarity validation, `CardLayer` long-word auto-shrink, safe-area `BrandOverlay` watermark/end-card, and style-aware QA (cadence-aware duplicates/hooks, `camera="2d_plate"`, sparse-canvas active-stroke motion that still rejects frozen-video + moving-karaoke, letterbox active-window cropping, and low-saturation 4x4 luma + Sobel edge clustering); removed `"photorealistic"` from `BANNED_PROMPT_WORDS`.

### v2.2.0

- **Ecosystem cloud & distributed backends**: Added `SwarmUIBackend` (`POST /API/GetNewSession` + `/API/GenerateText2Image` / `/API/GenerateVideo`, routed through `net_guard.py`, enforcing `FRAMECRAFT_DISABLE_LOCAL_GPU=1` / `--no-local-gpu` on loopback addresses while keeping remote HTTPS available) and `HttpJobBackend` (generic async Submit+Poll for Modal / Replicate / fal / RunPod with mandatory `--max-usd` default `0.0` budget lock, `BudgetLimitError`, structured `dry_run=True` estimates, and masked tokens), integrated into `registry`, `route`, and `doctor`.
- **Tella-style audio-preserving ScreenComposer (`framecraft screen`)**: Pure CPU frame-by-frame streaming (3 GB low-memory compliant) supporting 16:9 and 9:16, soft gradient or blurred background canvas, rounded screen window with drop shadow, cubic ease-in-out boundary-clamped cursor zoom (`zoom_events`), safe-zone webcam PiP overlay, and WCAG >= 4.5 `CardLayer` step cards; preserves source audio normalized to `-14 LUFS` by default (with automatic BGM sidechain ducking) and explicitly reports `audio_mode: "silent_source"` only when the input has 0 audio channels.
- **Safe plugin bridge templates & docs**: Added four zero-secret, zero-personal-path templates under `examples/plugins/` (Flow, Colab, Blender CLI, ComfyUI) and expanded `docs/PLUGINS.md` with the `-- job.json`, `shell=False`, workspace sandbox, and `HOLD` delivery contract.
- **Interactive Studio single-shot reroll & 12-gate benchmark panel**: Added local-only `POST /api/reroll-shot` (enforces workspace sandbox and Host/Origin/Token checks, updates and reruns only the target shot with atomic backup/audit log, preserves sibling shots, and enforces `HOLD`) and `GET/POST /api/benchmark` (runs `viral_benchmark` 12-gate diagnostics with `forecast.status == "UNVERIFIED"`), in zero-CDN vanilla HTML/JS.
- **Isochronous multilingual localization & lip-activity sync gate**: Added `framecraft localize` (accepts `words.json` / segments JSON / SRT, clamps `atempo` strictly within `[0.85, 1.25]`, emits `DURATION_OVERFLOW_WARN` with trim advice without breaking cut boundaries, supports offline deterministic translations or `net_guard`-protected OpenAI-compatible endpoints, and remixes localized audio with BGM ducking plus localized SRT/ASS) and `framecraft lip-sync` (CPU mouth-ROI optical-energy vs speech-RMS cross-correlation flagging `LIP_SYNC_LAG` > 180 ms and `LIP_ACTIVITY_MISMATCH`, degrading gracefully to `SKIPPED_NO_FACE` / `SKIPPED_NO_DETECTOR`).

### v2.1.0

- **C1 Compatibility & `Quiet.NEW` upgrades**: Keeps `SUPPORTED = 1` with plain defaults only; adds `Chapter`, `Timeline.chapters`, `Character(Quiet)`, `SeriesBible(Quiet)`, `Brief.characters`/`chapters`, `BriefShot.characters`, `JobSpec.refs` (preserving v1.3 `cache_key` and character `reference_image` rights closure), and opt-in 16:9 `youtube_longform` (`in_all = False`, `max_s = 43200`).
- **C2 3 GB low-memory streaming & long-form workflow**: Source SHA256 deduplication in `autopilot.film()`; cached 512x512 zero-mean high-pass `grade.grain()` with AVX2 saturating add/sub; zero-copy `CardLayer._band()`; single-pass streaming card solver in `assemble()`; 1024-frame sliding-chunk `stream_bus.py` across QA gates and 30 s windowed chunked audio comparison; `framecraft longform` (16:9 chapters, `chapters.txt`, and clip-first shorts repurposing).
- **C3 Five safe frame-conserving transitions, `smart_edit` & unified cache**: Added `dip_dark`, `slide_cover`, `luma_wipe`, `match_zoom`, and `glitch_cut` (unimodal smooth envelope, delta-luma hard-locked < 0.08); `smart_edit.py` beat snapping and edge-only dead-frame trimming (never mutates `camera="locked"` or mid-voiceover frames); unified atomic `.part` + `os.replace` cache with `clean --max-gb` and `memory.low()` single-worker lock.
- **C4 Outbound network & local GPU isolation**: Unified `net_guard.py` blocks cloud metadata (`169.254.169.254`), non-global IPs, and DNS rebinding across HTTP clients and clears inherited remote tokens on local fallback; `FRAMECRAFT_DISABLE_LOCAL_GPU=1`, `--no-local-gpu`, `framecraft route`, and `doctor` report GPU isolation; `tools/privacy_scan.py` adds Modal, Replicate, fal.ai, and private webhook detection.
- **C5 Four-role ideation, honest reference blueprints & live calibration**: Added `framecraft ideate` (4 roles, 6 tracks, short/long, 2 A/B hooks, 3+ axis `hook_axes.json`), `framecraft analyze-ref` (local media only with `-protocol_whitelist file,pipe`, zero crawling or copying), `framecraft benchmark` (12 explainable gates including `FACE_CARD_OCCLUSION` and opening greeting checks, `forecast.status == "UNVERIFIED"`), and `framecraft calibrate` (pure NumPy fit requiring n >= 20 posts with >= 1000 views each).

### v2.0.0

- `framecraft viral-plan`, `framecraft sfx`, `framecraft safezone`, and `framecraft audit-production`: complete the zero-to-short-film toolchain with 4 narrative blueprint archetypes, bandpass-filtered procedural micro-SFX + loop-seam checker, 5-platform 9:16 UI safe-zone occlusion gate, and unified pre-spend rhythm/Foley/prompt/Flow+Colab CPM audit.
- `framecraft audio-realism`: physical Foley loudness and material-class gate (`soft_organic` <= -26 dBFS RMS, <= +3 dB over BGM) banning plastic/wrapper wrong-material proxies, >6 kHz harshness, and sub-80 Hz rumble.
- `framecraft rhythm`: anti-repetition visual rhythm gate flagging >2 consecutive same-subject cuts and >45% single-subject runtime monotony on pre-render briefs and finished MP4s; all forecasts stay `UNVERIFIED`.
- `framecraft schema` and `framecraft lint-rules`: export authoritative Pydantic JSON Schemas (`brief`, `timeline`, `job`, `words`) and mechanically enforce prompt and `web_renderer/` determinism rules.
- Blinded 3x3 ablation prune: pruned 4 redundant agent manuals failing the pre-registered +2.0 pt margin (7 skills / 21.5 KB -> 3 core skills / 6.1 KB, -71.7%); full scorecard in [docs/PROSE_AUDIT_AND_ABLATION.md](docs/PROSE_AUDIT_AND_ABLATION.md).
- Open-source ecosystem integrations: added `opencut` and `remotion` exporters (`--to opencut,remotion`), zero-dependency HTTP adapters for `Kokoro-FastAPI`, `Chatterbox`, `F5-TTS` (with mandatory `consent_recorded` cloning check), and `MMAudio` (auto-gated by `audio-realism`), plus ComfyUI LTX-Video and MMAudio recipes.
- Fixed 15 real counterexample bugs across 13 modules, added zero-dependency deterministic shrinking property tests for 14 historical bug families, and sped up hot paths (`audio_seconds` WAV 862x, `onsets` 4.75x, `clipper` 4.44x, `probe` 4.18x, `retime` 4.01x).
- CI runs on Ubuntu and Windows only and no longer tests macOS.

### v1.6.0

- **Changed behaviour**: `framecraft autopilot --approve-publish` only sends the film that is on HOLD and makes nothing again. If the brief, the film, `provenance.json` or the rules are not those of that run, nothing is sent; the new error code is `APPROVAL_STALE`. One command used to make and send a film; now there has to be a film on HOLD first. The result is in `publish_report_A.json` or `publish_report_B.json`, and `report.json` stays on HOLD. A film made by v1.5.0 has to be run once more before it can be approved.
- Approval is decided per platform: a dry run ends with HOLD as long as one platform takes the film, and names the ones that refuse it and why. The approval sends to the others and, once they are done, ends with `PUBLISH_BLOCKED`; a failure, an unknown end and unfinished processing are reported first. The publishing check over MCP decides the same way. Such a dry run used to end with FAIL. When all of them refuse, or rights are unclear, there is still nothing to approve.
- Running again keeps the sound master and the film while the brief and the files in it are the same, without encoding; `reused` in the report says so. Another font, encoder option, FFmpeg or FrameCraft version, or a file that was altered, makes them again. The gates still look every time. The first run after an upgrade makes them once more.
- `framecraft clean DIR`: lists old run records, caches and leftovers, and deletes them only with `--apply`. `--days` and `--category` narrow it down. Films, reports on HOLD, records of approvals, receipts, briefs and your own material are never deleted.
- ComfyUI (`comfy_remote`, `comfy_local`, `custom`): the same job is sent once. `<shot>.comfy.json` is written before it is sent, and after a timeout or a crash the next run fetches the result. When nobody can tell whether it arrived, the run stops; `--force-resend SHOT` sends it again. A run that failed on the server or was refused as a whole may be sent again. When only some nodes are refused, the rest is in the queue: that is an error, the record stays, and nothing is sent twice. A custom workflow without `output` is not guessed at: name the node first. The same holds when the answer was lost and the workflow has several output nodes.
- FFmpeg that hangs is ended together with its child processes, with one line of error and no half-made file. `FRAMECRAFT_STALL_S` (120) limits the wait for the next frame, `FRAMECRAFT_TIMEOUT_S` (900) one whole command.
- `framecraft structure` and `framecraft fx` answer a missing, empty or malformed file with one line and exit code 1.
- The MCP server also speaks protocol revision 2026-07-28, without a handshake; the older revisions work as before. Still six tools, none of which publishes.
- `framecraft vqa --ref` also compares brightness, flicker, small spots, and the level, delay, length and content of the sound. A comparison that used to pass may fail now.
- `framecraft voice install`: downloads BreezyVoice after you agree, and a brief has Mandarin and English narration without settings, on the processor. The default voice, `female_tw`, is a derived synthetic voice, chosen by two limits: wrong characters (1.4%) and an accent classifier (0.925). Your recording, your command and kokoro still come first.
- `framecraft transcribe`: a recording to `words.json` and `.srt`, marked `"text_source": "recognized"`. It overwrites nothing.
- `tools/render_regression.py --base REF` makes the demo film with the old and the new code and compares every frame, the sound and the times. In CI it is a reminder and blocks nothing.

Honest limits

- When a gate fails a film of `--encoder auto` and `libx264` makes it instead, the next run tries the hardware encoder again and does not keep the film.
- `clean` knows the briefs in DIR only, not one somewhere else that names a cached file in there.
- Publishing is still tested with fake platforms only, not with a live account.
- Only the sound master and the film are kept; the complete cache for resuming a run is not finished.
- Sending a ComfyUI job once is tested with a fake server. Two programs that send the same job at the same moment do not see each other.
- Nobody has listened to `female_tw` yet. The accent classifier is wrong about one clip in ten, and it and the tuning of the voice both used Common Voice, so they are not fully independent. On a fully loaded computer speaking took 6.2 to 7.8 times the length of the sound; an idle one was not measured.
- `transcribe` had 11.9% (`small`) and 6.6% (`breeze-asr-25`) wrong characters on 100 clips of Taiwan Mandarin; correct the text before you publish.
- MCP 2026-07-28 is checked against the official schema, not with a client of that revision.
- The limits of `--ref` for brightness, flicker and sound are not calibrated. The regression tool covers what the demo film uses, not Three.js, Manim, Blender, voices or hardware encoders.

### v1.5.0

- `framecraft studio --root DIR`: a local web page, standard library only, nothing to build. Play films, compare A and B, read the gate report and the cover suggestions, edit `brief.json`, and run it again in a queue of one, with a cancel button. It is a viewer without a timeline editor. A film on HOLD only shows the command for your terminal: the page has no route that publishes, and its runs leave out `--submit`. The command is not shown once the brief has changed after the film. Runs still use your voice command and source plugins, which may be paid services.
- Studio serves `127.0.0.1` only, checks `Host`, `Origin` and a token that changes with every start, has the policy `default-src 'self'` and answers video requests with HTTP 206.
- `framecraft autopilot --draft`: `draft_*.mp4` with a short side of 540, from the finished full-size shots. No gates, no entry in `provenance.json`, and no way to publish: the file is marked inside, so a new name does not help.
- `--encoder auto` for `autopilot` and `assemble`: a hardware encoder for the last step, once 12 frames of colour bars at the size of the film came back with the right count, `yuv420p`, BT.709 and colours. The default stays `libx264`, and shots of the engines never use hardware. When the test fails or takes longer than 20 s, the encoder ends with an error or leaves a file that cannot be read, or any gate fails, `libx264` makes the film; the report always has `encoder_used` and `fallback_reason`.
- New engine `fal_video`: text to video at fal.ai. Every request is written to `fal_ledger.json` before it is sent. Without a clear answer the run stops and does not send again; within one state folder, a clip that is paid for is picked up by the next run, and only `--force-resend` sends again. `--max-usd` is a gate before sending that adds up over all runs of a brief. Only an official estimate that is `complete` and `exact` passes by itself; anything else needs `--accept-usd` with more than 0.
- Fixed: newer FFmpeg ignores the output options for primaries and transfer, so films named only their matrix. All three are BT.709 again.
- `assemble` writes to a temporary name first, so a run that is stopped leaves the last film alone.
- `framecraft doctor` tests hardware encoders and looks for `FAL_KEY`. The cache keys of finished clips stay the same.

Known limits

- `fal_video` was never used with a real account, only with stand-ins for the published API. The budget adds up estimates and is no promise about the invoice.
- Hardware encoding ran on the hardware listed in `docs/TESTED.md` only. The rest is tested with a stand-in for FFmpeg. An encoder that hangs in the middle of a film is not replaced by itself.
- Films from hardware encoders are often larger or slightly worse than those of `libx264`, which is why they are not the default.
- Studio has no user accounts. Its address holds the token, so do not pass it on, and do not put it behind a public proxy.

### v1.4.1

- `framecraft trim-silence`: cuts pauses by loudness (NumPy and FFmpeg, no speech model), with an adjustable threshold, shortest pause and padding. Film, sound, `words.json` and `timeline.json` come from one list of kept frames. A word is never cut: text and length stay, only its time moves. Films from phones with a changing frame rate or a rotation flag are straightened into `steady.mp4` first.
- `framecraft export`: OpenTimelineIO (`.otio`) and FCPXML 1.10 (`.fcpxml`), written with the standard library. It hands over cuts, in points, voice-over, music and effects as separate WAV tracks, and an `.srt`; a finished mix is refused. Clips are copied into the folder and named by relative paths; only `--absolute-paths` writes full ones.
- Every export writes `export_report.json`: `lost` lists what does not come along, `lossless` is always `false`, and the import into the three programs is marked `not recorded`.
- Plugins have two new groups, `framecraft.sources` and `framecraft.exporters`, five in all. A shot with `"fetch": {"plugin": "...", "ref": "..."}` gets its clip from a source plugin; a failure has the code `SOURCE_UNAVAILABLE`.
- Hard limit on rights: a source plugin that says `allowed` is recorded as `unknown`, and only your own entry in `assets` clears the clip. `forbidden` is never lifted.
- New document `docs/PLUGINS.md`: interfaces, safety rules for a `yt-dlp` plugin, and how to connect CapCut.
- New field `BriefShot.fetch`, written only when used; the cache keys of finished clips stay the same.

Known limits

- Nothing was imported into Premiere Pro, DaVinci Resolve or Final Cut Pro yet. The files are checked against the published schemas and the DTD.
- `trim-silence` hears loudness only. It cannot tell a voice from noise and removes neither breaths nor filler words. When the times in `words.json` are estimated, pauses under a word stay, and the report says how many seconds.
- The placeholder score of autopilot holds the music and the hits on the cuts in one file; the export counts all of it as music.
- Clips are copied, so a long film needs the same space again. Clips with a camera time code are exported as if they started at 0.
- What engine and voice plugins say about a licence is still recorded as it is; the hard limit is for source plugins.

### v1.4.0

- Captions: `backing: "outline"` (a hard, opaque line around the letters) and `word_motion: "pop"` (the spoken word grows for a moment; every size is rasterised at its real font size). Together they are the preset `bold_pop`, in `captions` or with `framecraft assemble --caption-style bold_pop`. `second_line` of a voice segment adds a second language that stands still.
- What the letters look like is decided in one place, `CardLayer.mask_at(frame)`, for the solver, the drawing and the measurement of the finished film. The report has a new value `karaoke_pop`: the lowest contrast of the frames in which a word is large.
- More ways to begin a shot: `enter` (`cut`, `punch`, `dip`) stays as it was, and `transition` can take its place with `flash`, `zoom`, `whip`, `dissolve` or `slide`, 2 to 12 frames. Length, cuts and sound do not move. `dissolve` and `slide` lengthen only the clip of the shot before; a clip that is too short is an error and never held.
- `look`: `lut` (`warm_film`, `cool_tech`, `mono` or a `.cube`) and `grain` (0 to 3). The order is fixed: decode, transition, colour table, grain, cards, encode, so contrast is solved on the grainy picture. The grain has no local mean, so a still picture under the most grain is still found by `static_runs` and `detect_frozen_background()`.
- `FLASH_LIMIT`: more than three large flashes in one second fail the film, after WCAG 2.3.1, saturated red included. Part of `framecraft vqa`, autopilot and the MCP audit.
- `framecraft hook-gate`: `HOOK_BLACK` fails; `HOOK_TEXT_LATE`, `HOOK_VOICE_LATE`, `HOOK_TEXT_DENSE` and `HOOK_SILENT` only warn, with limits marked `UNVERIFIED`.
- `framecraft hooks`: one brief per variant, the control against one single change.
- `framecraft compose pip | split`: two pictures joined into an ordinary clip before the edit. The slow push-in on a picture is recorded in `provenance.json` as `motion_evidence: "synthetic"`.
- Two new skills, `hook-lab` and `creator-visual-grammar`; seven in all.
- Three offline templates in `examples/templates/`, and the three films at the top of the README, remade by `tools/render_hero_showcase.py` with the `report.json` of each.
- New fields: `Cut.transition`, `Card.word_motion`, `Card.second_line`, `Timeline.look`, `Captions.word_motion`, `Segment.second_line`, `BriefShot.transition`, `BriefShot.card_size`, `Brief.look`, `Asset.motion_evidence`. They are written only when used, so v1.3 still reads such files, and the cache keys of finished clips stay the same.

Known limits

- The flash limit also applies to old briefs: a film with a strobe used to pass and does not any more. It follows the definition and is not a medical certificate.
- Grain makes files larger; `grain` and `lut` make assembly slower.
- Check the licence of a `.cube` yourself; `provenance.json` does not list it.
- `bold_pop` keeps room for the largest size of every word, so words stand further apart than in plain captions.
- The showcase films and templates are light drawn by code, not filmed material.

### v1.3.1

- Security: `framecraft-studio` is not on PyPI yet, so every install command in the documents and in `doctor` now names the tagged source on GitHub, and the `uvx` commands are gone. Had somebody else taken the free name, the old commands would have installed their code.
- The five skills are part of the wheel and of the Docker image; they moved to `framecraft/_skills/`. `framecraft skills install --dest DIR` copies them to a folder you name and never overwrites a file.
- New `.github/workflows/publish.yml`: started by hand only, builds and tries the wheel, then publishes that same file with OIDC. It does not run before the PyPI project is open.
- The contrast of a card is solved in two passes over a stream: memory no longer grows with the length of the card, and backing and contrast stay the same.
- Frames from the middle of a clip are reached by a jump to the key frame before them and an exact trim, frame for frame the same as before. Files that cannot promise this, such as open groups of pictures or TS, are still counted from the beginning.
- An HD clip without colour facts is labelled BT.709 when it is converted, so its colours no longer shift; `assumed_color` in the report lists what was added. Such clips are converted once more, every other cache entry stays valid.
- When FFmpeg ends too early, encoding stops at once with the reason instead of computing the remaining frames.
- `--memory-profile auto | standard | low`: `auto` reads the physical memory and the cgroup v2 limit of the container, and works one step at a time at 6 GiB or less. Size and quality settings of the film stay the same.
- The long table of what was tested moved to `docs/TESTED.md`.

Known limits

- `auto` knows cgroup v2 only, and only the limit of the container itself. With cgroup v1 set `low` by hand.
- An HD clip without colour facts that goes into a timeline directly, without a conversion, is still read the way FFmpeg guesses.
- In the `low` profile faster-whisper loads its model again for every segment of narration.

### v1.3.0

- `framecraft clip`: picks the top N parts of a long film that do not overlap and cuts them out, scored by loudness, rate of speech, keywords and shot changes. Offline. With a `words.json` it never cuts through a word. `--copy` does not encode again.
- `framecraft reframe`: wide to 9:16, following one face (the Haar detector of OpenCV), or motion and detail when there is none. A dead zone and an exponential moving average keep the picture steady; at a shot change it jumps. An AAC track is kept as it is.
- `framecraft beatsync`: beats and BPM in NumPy, and the cuts of a brief moved onto them without changing the length of the film.
- `framecraft covers`: five cover suggestions as PNG, without black, blank, blurred or similar frames, and on request a preview with a title. A person picks.
- Platform `postiz`: drafts, schedules or posts through a self-hosted or cloud Postiz, behind the same checks, rights gate, `--approve-publish` and receipts. It has to be named and is not part of `all`, so no account gets the film twice by accident.
- `framecraft analytics`: reads CSV exports of YouTube Studio, TikTok and Instagram and JSON of YouTube Analytics, sums up retention at 3 s and completion, and compares A with B. It draws no conclusion from a small sample and leaves missing numbers empty.
- `doctor` has two new lines: face detector and Postiz.
- The dependency is now `opencv-python-headless>=4.10,<5`, because OpenCV 5 dropped the Haar detector. With version 5 everything else still works; `reframe` follows motion instead and says so in its report.
- The publisher accepts plain http to this machine, for a Postiz of your own. Every other address still needs https.

Known limits

- Postiz is tested with a fake server only, never with a real one or a real account. Limits of networks other than YouTube, TikTok, Instagram and X are not checked.
- Scores rank the parts of one film. They forecast nothing and do not understand speech; watch every clip.
- Haar finds faces that look roughly at the camera. It does not switch between speakers.
- Beat detection was verified with synthesized drums. Music that drifts in tempo or has no drums can be wrong.
- Column names follow common exports. A column that a platform renamed is listed in `unused_columns`.

### v1.2.0

- A brief can have a `voiceover`: segments tied to a shot or a time, with separate tracks for A and B. Without it, behaviour, output files and cache keys stay the same.
- Voices come from your recording, your own command, or Kokoro in an isolated environment. FrameCraft contains no speech engine and has no new dependency.
- `words.json`: viewers read the script, faster-whisper (optional) only supplies the times. Without it they are estimated and marked `script_estimated`.
- Cards with `mode: "karaoke"` highlight the spoken word. Both text colours have to reach WCAG 4.5 after encoding.
- Music steps back under a voice with `sidechaincompress`; the master is -14 LUFS and at most -2 dBTP, and the measured reduction is reported.
- `framecraft subtitles` writes `.srt` and `.ass`; `framecraft assemble` has `--voice` and `--words`; `doctor` lists the optional speech programs.
- `framecraft autopilot --topic`: an OpenAI-compatible language model writes a complete brief about a subject, checked against the format and the timing. Without a model, or with an answer that cannot be used, it stops with a clear code and never uses the sample storyboard instead.
- Shots can have a `stock_query`: footage from Pexels or Pixabay with the right orientation and length, cached on this machine, with provider, page, creator, licence and `caveat` in `provenance.json`.
- Engine `custom` runs any API workflow exported from ComfyUI. `bind` names the inputs to fill in, and `/object_info` finds missing nodes before anything is sent. Two samples are in `examples/comfy_workflows/`.
- Plugins: packages add engines, voices and platforms through the entry points `framecraft.backends`, `framecraft.tts` and `framecraft.publishers`; `doctor` lists them.
- A declaration in `assets` now adds to what is known about a licence instead of replacing all of it, and cannot clear a workflow marked `nc_restricted`.
- `framecraft mcp --root DIR`: an MCP server in plain standard library Python with six tools (doctor, plan, assemble, audit, subtitles, package) and none that publishes. Paths are limited to one folder, and results go to new folders only.
- A `Dockerfile` (CPU only, not root) and a Colab notebook, `notebooks/framecraft_colab.ipynb`.
- Three GIFs in `docs/assets/` made by the real pipeline; `tools/render_showcase_gifs.py` makes them again.
- `framecraft --version`.

Known limits

- MCP covers the protocol revisions that open with `initialize`, up to 2025-11-25. It was run as a process; there is no record of a run inside Claude Desktop, Cursor or T3 Code.
- The `Dockerfile` is built and run by CI, with no record from a real machine. The Colab notebook is checked for format and commands and has not been executed in Colab.
- `--topic`, Pexels, Pixabay, `custom`, Kokoro and the publishing APIs of four platforms are tested with fake servers or stand-ins only, never with a real key or account.
- Without faster-whisper, caption times are estimates. View forecasts stay `UNVERIFIED`.

### v1.1.0

Added

- `framecraft autopilot`: eight stages from brief to upload package, with schedule and budget, engine routing, look, sound master, quality gates, rules and publishing. `--demo` runs offline on the CPU and makes one playable 9:16 film. `--ab` makes two variants with different hooks, each with its own sound master. `--template` only puts a title on the sample storyboard; it does not pass as a film about that subject and cannot be sent.
- `framecraft publish`: checks and packages for six platforms. YouTube Shorts, TikTok, Instagram Reels and X can be sent through their official APIs; Bilibili and Xiaohongshu / Douyin get a package for upload by hand. The default is a check that sends nothing. TikTok counts as `published` only when the platform says so; after a timeout the status is `processing`. YouTube can renew its token from a refresh token.
- Receipts per user, with locks: no second post from another folder, after a new encode or from two runs at once, and an interrupted upload can be followed up. Only `--force-republish` goes past them.
- `provenance.json` and a rights gate: a commercial film is not published while the rights of any asset are `forbidden` or `unknown`.
- `framecraft doctor`: finds the unrelated package of the same name and several OpenCV packages side by side, and checks FFmpeg, fonts, extras, Chromium, ComfyUI and whether tokens are set, without showing them.
- Frozen background detection, `detect_frozen_background`: fails a film whose subject moves in front of a still picture, and tolerates encoder pulses of up to 4 frames. In a cut marked `"camera": "locked"` it only warns.
- Text backings `edge_band` (film gradient) and `clean_shadow` (glow along the letters), `rise` motion, `punch` and `dip` transitions.
- `procedural` backend: nebula, caustics, ribbons and point networks in NumPy, without a browser.
- Sound master measured after AAC encoding, visual report PNG, and pictures in `docs/demos/` with the script that makes them.
- An `ffmpeg` extra; `ffprobe` is no longer required. Without a CJK font, Latin text uses the font built into Pillow.
- `schema_version` in briefs, timelines, reports, provenance and receipts; a newer version is refused by name. Backend names, frame rules and frame rates live in one registry, and clips from outside are converted to the film.
- CI builds the wheel on Ubuntu, Windows and macOS, installs it in a clean environment and runs `doctor` and the demo.

Changed

- The distribution is now called `framecraft-studio`, because `framecraft` on PyPI belongs to somebody else. The import name and the `framecraft` command stay; `framecraft-studio` is a second name of the command. Coming from the old name, run `pip uninstall framecraft` first.
- `framecraft retention` is now `framecraft structure`, and the module `viral_retention_gate` is `structure_gate`. The old names work for one more version and print a warning.
- Sound that differs from the picture by more than 0.1 s raises `AudioDurationMismatchError` instead of being padded or cut in silence. Set `audio_loop` for plain background music. A timeline that v1.0.x assembled can fail here.
- The frozen background check is on by default with a limit of 1 second. Mark a real locked-off shot with `"camera": "locked"`; a film that passed v1.0.x can fail here.
- The README is now two files, English and 繁體中文.

Fixed

- The text solver and the finished-film gate measured different pixels, so a small bright spot behind text could pass assembly and fail the gate. Both now use the same area, with more margin.

### v1.0.1

- Fixed card text falling below contrast 4.5 after H.264 `yuv420p` encoding with some platforms and fonts. The target before encoding is now 5.2 instead of 4.65, so backings are slightly stronger. The assembler and the finished-film gate now measure the same area, including the rim around the glyphs.
- Text colors that cannot reach 5.2 even on a solid backing, such as mid gray and some dark reds, now raise an error.
- New regression test: top, center and bottom text in white, gold and dark must stay at 4.5 or better after encoding.

### v1.0.0

First public release.

- Backends: `flow`, `colab`, `comfy_remote`, `comfy_local`, `diffusers_local`, `blender_local`, `threejs`, `manim`, and a Remotion template, all on one `JobSpec`.
- ComfyUI workflows: first/last frame with Wan 2.2, LTX-Video and CogVideoX, stills with FLUX.1 schnell, and queue status.
- Three.js loads hash-locked GLB models.
- Local LLM router for llama.cpp, Ollama and vLLM. A model can raise a doubt but cannot overrule a rule.
- Five rule presets with red-team cases.
- Retention structure gate and A/B hook matrix. View forecasts are always marked `UNVERIFIED`.
- Frame-exact assembly, technical checks, critical-path scheduling, blind ablation.
- Five skills, one `framecraft` command, and a privacy scan that also reads release archives.
