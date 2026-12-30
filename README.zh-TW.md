[English](README.md) | **繁體中文** | [简体中文](README.zh-CN.md) | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md)

# ReelForge

從企劃做到量測過、可上傳的成片。以下三支都由程式在 CPU 上離線算出，並通過全部閘門：

| 數據 | 動態文字 | 口播片段 |
|---|---|---|
| ![光點網絡上的數字 144，接著說明它在數什麼](docs/assets/hero_data_shock.gif) | ![外框文字逐詞彈出，下方是中文副行](docs/assets/hero_tech_kinetic.gif) | ![雙語字幕跟著人聲的口播片段](docs/assets/hero_podcast_clip.gif) |
| [報告](docs/assets/hero_data_shock.report.json) | [報告](docs/assets/hero_tech_kinetic.report.json) | [報告](docs/assets/hero_podcast_clip.report.json)，程式合成語音，[CC0](examples/templates/podcast_clip/README.md) |

```bash
reelforge autopilot examples/templates/data_shock/brief.json --out out/data_shock
reelforge autopilot examples/templates/tech_kinetic/brief.json --out out/tech_kinetic
reelforge autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

![同一批畫面的兩種剪法。關閉閘門：黑幀開場、看不清的字、頻閃。經 ReelForge：三項全過](docs/assets/gates_off_vs_on.png)

同一批畫面與文字剪兩次。左邊沒有人檢查，並刻意植入三個瑕疵，閘門會擋下這支片；右邊是 ReelForge 組裝的成片。重做全部素材：`python tools/render_hero_showcase.py`。

從 GitHub 標記版本直接安裝 `reelforge`（需要 `git`）：

```bash
pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v7.1.0"
```

ReelForge v3.2.0（前身為 FrameCraft）採用無衝突的 `reelforge` 套件與指令名稱，自動一次性遷移 `~/.framecraft` 既有的收據與帳本，並保留舊版 `FRAMECRAFT_*` 環境變數向下相容。執行 `reelforge doctor` 可檢查安裝、FFmpeg、人臉偵測器與各引擎狀態。

跨領域影音製作引擎，從企劃一路做到發布包。雲端、本機、程式化後端共用同一份工作規格，再排程、逐幀組裝、經品質硬閘量測，最後打包給六個平台。不強制需要本機顯示卡。

![從企劃到發布包的八個階段，以及第三階段可用的引擎](docs/demos/demo_pipeline_architecture.png)

ReelForge 檢查的是結構：前 2 秒有沒有動、節奏、字看不看得清楚、音量、有沒有凍結畫面，需要時也能產出兩組開場做 A/B 測試。**它不保證觀看數。** 流量取決於內容、帳號與受眾，所以所有預估欄位一律寫 `UNVERIFIED`。

## 先跑一次

需要 Python 3.11 以上。FFmpeg 用系統現有的，或由 `ffmpeg` 選用套件提供；有 `ffprobe` 就用，沒有也能跑。

```bash
pip install "reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v7.1.0"
reelforge doctor
reelforge autopilot --demo --out out/demo
```

下文用到的 `examples/` 在本儲存庫裡，不在套件內。示範完全離線、純 CPU：不用金鑰、不用模型、不用瀏覽器。在桌機上是以秒計，不是以分鐘計。產出：

| `out/demo` 內的檔案 | 內容 |
|---|---|
| `film_A.mp4` | 一支可播放的 9:16 影片。加 `--ab` 另有 `film_B.mp4`：主體相同、鉤子不同 |
| `report_A.png` | 閘門實際量到的數值 |
| `publish/` | 影片、封面、文案與各平台檢核報告 |
| `report.json`、`storyboard.json` | 每個階段與每個數字，附穩定的狀態與錯誤代碼 |
| `provenance.json` | 影片用到的每個檔案、它的來源與已申報的權利 |

示範片的配樂是依自己的切點合成的，所以對拍結果標記為 `sync_evidence: "by_construction"`，不能拿來證明剪輯品質。

哪些測過、怎麼測的：[docs/TESTED.md](docs/TESTED.md)。

## Skill 與實際效果

其餘圖片由 `python tools/make_demos.py` 用本庫程式產生。詳細說明：[docs/SKILLS_SHOWCASE.md](docs/SKILLS_SHOWCASE.md)。

### 真實管線的實際畫面

圖上每個數字都讀自同一次執行的閘門：`python tools/render_showcase_gifs.py`。

![3D 物件在光束下旋轉，上面的字卡實測對比高於 4.5](docs/assets/demo_3d_card.gif)

真的 Three.js 鏡頭，加上 `edge_band` 字卡後組裝。對比是編碼後成片所有幀的最低值。

![中英字幕逐詞亮起，旁邊是兩種字色的實測對比](docs/assets/demo_karaoke_wcag.gif)

由 `CardLayer` 繪製的逐詞字幕。正在唸的字與其他字分開量測，兩者都要達到 WCAG 4.5。

![兩支影片並排：球在靜止圖前移動判定失敗，同一顆球在活動背景前通過](docs/assets/demo_qa_gates.gif)

同一顆球、同一張字卡。左邊背景是一張靜止圖，字也沒有襯底：`detect_frozen_background()` 與對比閘門判定失敗，一般靜止檢查卻什麼都沒發現。

### 著色器與光影特效

![四種動態效果：GLSL 打光環結、星雲、水光、光帶](docs/demos/demo_skill_glsl_shader.gif)

```bash
reelforge fx examples/fx_scene.json --out fx.mp4
```

第一格是 Three.js 的 GLSL，由無介面 Chromium 以 CPU 算圖（先執行 `playwright install chromium`）。其餘三格來自純 NumPy 的 `procedural` 引擎。

### 動態字卡與乾淨的電影漸層

![字卡在流動光影上升起，旁邊是三層字卡的實測對比](docs/demos/demo_skill_kinetic_typography.gif)

```bash
reelforge assemble timeline.json --out master.mp4
```

`edge_band` 從畫面邊緣漸層淡入，`clean_shadow` 沿著字形，`box` 是柔邊底板。引擎會選最淡、但編碼後仍有 WCAG 4.5 的襯底。這個範例每一層的最低值都在 5.0 以上。

### 品質閘門：凍結背景、對比、響度

![閘門報告：第二個鏡頭的背景是靜止圖，因此判定失敗](docs/demos/demo_skill_vqa_frozen_bg.png)

```bash
reelforge vqa master.mp4
reelforge structure master.mp4 --timeline timeline.json
```

主體在動、背景卻是靜止圖時，一般的靜止檢查看不出來。這個閘門改看畫面外框，並容許 4 幀以內的編碼脈衝。腳架或簡報鏡頭請在該 cut 設 `"camera": "locked"`，靜止畫面就只警告、不判失敗。

### 一支影片，六個平台

![同一支影片在六個平台的檢核結果，以及發布包檔案](docs/demos/demo_publish_matrix.png)

```bash
reelforge publish --video film.mp4 --platforms all --meta examples/publish_meta.json
```

### 給 AI 代理的操作手冊

| Skill | 用途 |
|---|---|
| [cloud-video-production](reelforge/_skills/cloud-video-production/SKILL.md) | 從企劃到發布包、選後端、音效擬真、組裝 |
| [hook-lab](reelforge/_skills/hook-lab/SKILL.md) | 設計鉤子、單一變因變體、防重複節奏檢查 |
| [creator-visual-grammar](reelforge/_skills/creator-visual-grammar/SKILL.md) | 字幕風格、轉場、調色、分割畫面、決定性特效 |
| [universal-style-mastery](reelforge/_skills/universal-style-mastery/SKILL.md) | 22 大 StylePack 路由（`route_style`）、同賽道爆款對標、Flow＋Colab GPU 配方、純 CPU `mini3d`／`puppet2d` 與 `editorial_clean` VF 排版 |
| [viral-style-benchmark](reelforge/_skills/viral-style-benchmark/SKILL.md) | 7 大賽道 30 例爆款對標庫（`benchmark-style`）、6 軸 `>= 85` 反玩具畫質硬閘與 Colab GPU／Flow 雲端配方橋接器（`cloud-recipe`） |

其餘 4 份冗餘手冊已依預註冊 3x3 盲測消融裁除（[docs/PROSE_AUDIT_AND_ABLATION.md](docs/PROSE_AUDIT_AND_ABLATION.md)），可機械化規則已轉為 `reelforge schema`、`reelforge lint-rules`、`reelforge audio-realism` 與 `reelforge rhythm`。

這些手冊隨套件安裝。把它們複製到代理會讀取的資料夾；資料夾由你指定，已存在的檔案絕不覆寫：

```bash
reelforge skills install --dest my-project/skills
```

## 從零到發布的 8 個步驟

一個指令跑完八步。以下說明每一步你要做什麼、可以檢查什麼。

```bash
reelforge autopilot examples/brief.json --out out/orbit
reelforge autopilot examples/brief.json --ab --out out/orbit
reelforge autopilot --template "How rivers bend" --out out/rivers
reelforge autopilot --topic "How rivers bend" --out out/rivers-plan
```

`--topic` 會請語言模型寫出關於該主題的分鏡，見[從主題到影片](#從主題到影片)。

`--template` 只是把你的標題套進示範分鏡，讓你有一份 `brief.json` 可以改。**它不會做出關於該主題的影片**，產物也不能送出。

1. **分鏡與鉤子。** 複製 `examples/brief.json`，為每個鏡頭寫 `picture`（畫面）與 `cause`（動作成因）。預設用第一組鉤子做一支片，加 `--ab` 才做兩支。兩組鉤子長度必須相同，之間只改一件事。沒寫 `id` 的鏡頭會自動編號，完整企劃寫到輸出資料夾的 `brief.json`：之後請改用那一份，調換順序時成品片段才會跟著鏡頭走。用 `--template` 時可加 `--llm`，由本機模型草擬文字。產出 `storyboard.json`。
2. **排程與預算。** 計算關鍵路徑、各通道與點數。超過 `budget_credits` 就停在這裡。時間是規劃值，不是實測。
3. **引擎與鏡頭。** `kind` 為 `fx`、`scene3d` 或 `video`；`engine: "auto"` 取第一個能接受這份工作的引擎。CPU 引擎直接算，其他引擎要加 `--submit`。缺片段時以 `WAITING` 結束並列出檔名，補上後重跑同一指令即可接續。外來片段的尺寸與幀率不限，會統一裁切並轉檔成影片規格。
4. **視覺。** 每個鏡頭可設 `card`、`card_position`、`card_style`（`edge_band`、`clean_shadow`、`box`、`outline`）、`card_size`、`card_motion`（`rise`）、`enter`（`cut`、`punch`、`dip`）或 `transition`。整支片可設 `look`。見[創作者風格](#創作者風格)。
5. **聲音。** 在 `audio` 放你的混音；沒有就合成一段佔位配樂，每個切點都有重音。你的混音必須與影片等長，誤差 0.1 秒以內：旁白絕不會被默默截斷。只有背景音樂才設 `audio_loop`。每個變體各有一份 `master_A.wav`、`master_B.wav`。母帶調到 -14 LUFS，並在 AAC 編碼後量測。
6. **品質硬閘。** 每支影片都量：格式、黑幀、重複幀、靜止、凍結背景、閃光、開場、響度、真峰值、單聲道、鉤子動態、節奏、對拍、三層字卡對比。請看 `report_A.png`。
7. **規則與紅隊。** 標題、字卡與各平台文案都過你的 YAML 規則，規則檔本身也要通過規避測試。
8. **打包或發布。** 先寫出 `provenance.json`。商用企劃（`intended_use`，預設值）只要有任何素材的商用權利是 `forbidden` 或 `unknown`，就以 `RIGHTS_BLOCKED` 停在這裡。預設以 `HOLD` 結束：發布包備妥，沒有送出。請先以原尺寸看完影片，確定要發再加 `--approve-publish` 重跑。

**核准的就是送出的那支。** `--approve-publish` 不製作任何東西，只送出停在 HOLD 的 `film_A.mp4`（另一支用 `--variant B`）。它的 SHA-256 必須等於閘門寫進 `report.json` 的值，`provenance.json`、企劃與規則也必須和那次執行相同。任一不符就什麼都不送，以 `APPROVAL_STALE` 結束：請先不帶這個選項重跑，看過影片再核准。結果寫在 `publish_report_A.json`，`report.json` 維持 HOLD。

**重跑時。** 用到的東西都沒變，聲音母帶與成片就沿用（報告中的 `reused`）。檔案、文字、字型、編碼器選項、FFmpeg 或 ReelForge 版本有變才重做。閘門每次都會重新檢查。

**一個平台不收，不影響其他平台。** 例如 75 秒的影片超過 YouTube Shorts 上限：執行仍以 HOLD 結束，並寫明是哪個平台、什麼原因，`--approve-publish` 會送往其他平台。其他平台都處理完後，因為有平台沒收到，會以 `PUBLISH_BLOCKED`、結束代碼 1 收尾；從 `platforms` 移除該平台即可避免。所有平台都不收時沒有東西可核准；權利未釐清一律全部擋下。

結束代碼：HOLD 或 PASS 為 0，WAITING 為 2，FAIL 為 1。任何階段沒過就停。`report.json` 以 `status`（`PASS`、`HOLD`、`WAITING`、`FAIL`）與 `error_code` 指明原因。時間軸解析與引擎路由在第 1 步之前完成，列為階段 0。

範例裡沒列出的鏡頭欄位：`engine`、`start` 與 `end`（關鍵幀）、`source`（現成片段）、`camera`（`moving` 或 `locked`）、`job`（其他工作欄位，例如 `width`、`num_frames`）、`estimate_s`。檔案欄位可以寫路徑，或寫成含 `path`、`sha256`、`in_s`（片段內起點）、`asset_id` 的物件。

你對檔案權利的了解請寫進企劃。代號是你給的 `asset_id`，或鏡頭 id、`<鏡頭 id>-start`、`<鏡頭 id>-end`、`audio`、`voice-<段落 id>`。ReelForge 只記錄你的申報，不查證授權。

```json
"assets": [{"asset_id": "shot-02", "license_id": "CC-BY-4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/", "creator": "...", "source_url": "...", "commercial_use": "allowed", "attribution": "..."}]
```

## 從主題到影片

v1.2.0 新增。`--topic` 需要一個 OpenAI 相容伺服器：OpenAI、OpenRouter、Ollama、LM Studio、llama.cpp 或 vLLM。

| 變數 | 說明 |
|---|---|
| `REELFORGE_LLM_BASE_URL` | 以 `/v1` 結尾的位址，例如 Ollama 為 `http://127.0.0.1:11434/v1`。連到其他機器必須用 https |
| `REELFORGE_LLM_MODEL` | 該伺服器上的模型名稱 |
| `REELFORGE_LLM_API_KEY` | 伺服器在本機時不需要 |
| `PEXELS_API_KEY`、`PIXABAY_API_KEY` | 選用，抓素材庫影片。有一個就夠，先問 Pexels |

- **企劃。** 模型寫標題、鉤子、鏡頭、字卡、旁白與搜尋詞。ReelForge 以固定格式讀取並檢查，再寫成 `brief.json`；檔案、權利、引擎與發布設定都不能由模型決定。不能用的回答會退回重寫一次，之後以 `LLM_BAD_JSON` 或 `LLM_BAD_PLAN` 停止；其他代碼為 `LLM_NOT_CONFIGURED` 與 `LLM_REQUEST_FAILED`。絕不拿示範分鏡充數。
- **畫面。** 有素材庫金鑰時，鏡頭是搜尋到的影片。沒有時是程式畫的特效配上模型寫的文字，不是該主題的實景。該語言有設定人聲時才會用旁白。
- **要檢查。** 模型會寫錯事實。請先讀 `brief.json`、改好再執行那一份。`--topic` 不接受 `--approve-publish`，輸出資料夾已有 `brief.json` 時也會拒絕。

自己寫的企劃也能用素材庫，取代 `source`：

```json
{"picture": "Waves break on rocks", "cause": "Wind drives the swell", "seconds": 3, "stock_query": "ocean waves rocks"}
```

片段會符合影片的直橫方向，長度也夠該鏡頭使用；同一支影片不會重複用同一段。它與你自己的片段走同一套轉檔。環境變數有金鑰即可，不需要 `--submit`。搜尋結果與片段存在狀態資料夾的 `stock`，重跑不必連網；刪除該資料夾就會重新搜尋。遇到流量限制（HTTP 429）會等候後重試。找不到合適片段時以 `STOCK_UNAVAILABLE` 停止。

供應商、頁面、作者、授權與 `caveat`（注意事項）都寫進 `provenance.json`。兩家授權都允許商用，但可辨識的人物、品牌與私人財產並未取得許可，請逐段看過。要排除某段，在 `assets` 為該鏡頭申報 `"commercial_use": "forbidden"`。腳架拍攝的素材可能需要 `"camera": "locked"`。

## 旁白與逐詞字幕

v1.2.0 新增。在 brief 加上 `voiceover`；沒有這個欄位時，成片與過去相同。

```json
"voiceover": {"segments": [
  {"id": "open", "shot_id": "hook-a", "text": "Light bends in water.", "audio_path": "open.wav"},
  {"id": "body", "start_s": 2, "end_s": 5.5, "text": "And it draws a net.", "provider": "kokoro", "voice": "af_heart"}]}
```

- **時間。** 每段旁白在自己的鏡頭內，或在 `start_s` 與 `end_s` 之間說完。掛在 `hook-a` 或 `hook-b` 的段落只屬於那支影片，所以 A、B 各有自己的 `voiceover_A.wav`、`words_A.json`、`master_A.wav`。說不完會在算任何鏡頭之前停下，絕不截斷。
- **人聲。** `provider` 可選 `prerecorded`（`audio_path` 指定的檔案）、`external`（你的指令）、`kokoro`、`silent`（佔位靜音），`breezyvoice`，或 `auto`：依序取你的檔案、你的指令、`kokoro`、`breezyvoice` 中第一個已設定的。套件不內含語音模型。`external` 執行 `REELFORGE_TTS_COMMAND` 的 JSON 清單，例如 `["my-tts", "--text={text}", "--voice={voice}", "--speed={speed}", "{out_wav}"]`，不經過 shell。`kokoro` 在自己的 Python 環境執行，由 `REELFORGE_KOKORO_PYTHON` 指定。兩者也可寫在狀態資料夾的 `voice.json`，欄位為 `tts_command` 與 `kokoro_python`；絕不從 brief 讀取。已設定的人聲不需要 `--submit` 就會執行。
- **免設定的旁白。** v1.6.0 新增。`reelforge voice install` 先列出來源、大小與授權，同意後下載約 570 MB，之後由 BreezyVoice 在 CPU 上唸華語與英文。預設音色 `female_tw` 是合成音色，由字錯率與口音分類器兩項量測選出。**尚未經真人試聽**；分類器與調音都用到 Common Voice，並非完全獨立。在滿載的電腦上，合成時間是音長的 6.2 到 7.8 倍；閒置時沒有量過。數字與樣本見 [docs/VOICE.md](docs/VOICE.md)。
- **沒有腳本？** v1.6.0 新增。`reelforge transcribe talk.mp4 --out talk` 以 faster-whisper 把錄音轉成 `words.json` 與 `.srt`。內容是機器聽到的，發布前請校對。資料夾已有 `words.json` 或 `words.srt` 時會拒絕執行。以 100 段台灣華語實測，字錯率 `small` 為 11.9%，`breeze-asr-25` 為 6.6%。
- **字幕。** 觀眾看到的一律是你的腳本，語音辨識只提供時間：`pip install faster-whisper`（選用、跑 CPU、首次使用會下載模型）。沒安裝就估算時間，`words.json` 會標明 `script_estimated`。要手動校時，改 `words_A.json`、把 `timing_source` 設為 `manual` 再跑一次。
- **外觀。** 正在說的字用 `highlight_color`，其他字用 `color`；兩色在編碼後的成片都必須達到 WCAG 4.5。`"captions": {"position": "center"}` 可移動字幕，例如鏡頭底部已有 `card` 時。`"captions": null` 不燒字幕。`.srt` 與 `.ass` 一律會輸出。
- **聲音。** 你的 `audio` 或佔位配樂會成為人聲下的底樂，有人說話時自動壓低（FFmpeg `sidechaincompress`；`ducking` 可調 `bed_db`、`threshold_db`、`ratio`、`attack_ms`、`release_ms`）。母帶為 -14 LUFS、最高 -2 dBTP。報告的 `ducked_db` 是實測壓低量。
- **權利。** 每段人聲都是素材，名稱為 `voice-<段落 id>` 或它的 `asset_id`。未申報的錄音或 `external` 人聲會擋下商用影片。第 7 步的規則也會檢查旁白文字。

不用 brief 時：

```bash
reelforge assemble timeline.json --out film.mp4 --voice voice.wav --words words.json
reelforge subtitles words.json --out subtitles --size 1080x1920
```

## 創作者風格

v1.4.0 新增。所有欄位都是選填；沒有用到時，成片與已完成的片段都不變。

```bash
reelforge assemble timeline.json --out film.mp4 --voice voice.wav --words words.json --caption-style bold_pop
reelforge hooks examples/brief.json --axes axes.json --out variants
reelforge hook-gate film.mp4 --timeline film.timeline.json
reelforge compose split talk.mp4 chart.png --out half.mp4 --seconds 3
```

- **字幕。** `"captions": {"preset": "bold_pop"}`：硬邊外框（`backing: "outline"`），正在唸的字短暫放大（`word_motion: "pop"`）。旁白段落的 `second_line` 加上靜態的第二語言。編碼後的每一幀都要達到 WCAG 4.5，字放大時也一樣。
- **轉場。** 在開始的那個鏡頭寫 `"transition": {"kind": "flash", "frames": 6}`：`flash`、`zoom`、`whip`、`dissolve`、`slide`，2 至 12 幀。片長、切點與聲音都不動。`dissolve` 與 `slide` 需要前一段素材多出幾幀；不夠就停止，不會定格補足。
- **調色。** `"look": {"lut": "warm_film", "grain": 1.0}`：`warm_film`、`cool_tech`、`mono` 或你的 `.cube`，顆粒最高 3。靜止圖加了顆粒，閘門仍抓得到。
- **兩個畫面合一。** `compose pip` 與 `compose split` 輸出一般素材。其中的圖片會緩慢推近，並在 `provenance.json` 記為 `motion_evidence: "synthetic"`。
- **鉤子。** `hooks` 為每個變體寫一份企劃：對照組對上單一變因。`hook-gate` 擋下黑幀開場，並對太晚或太密的字、太晚的人聲、無聲的第一秒提出警告。警告門檻一律為 `UNVERIFIED`。
- **閃光。** 一秒內超過三次即判失敗（`FLASH_LIMIT`，依 WCAG 2.3.1）。

## 從一支片到多篇貼文

v1.3.0 新增。除了發布以外，全部離線、純 CPU。

```bash
reelforge clip talk.mp4 --out clips --count 3 --seconds 30 --words words.json
reelforge reframe clips/clip_01.mp4 --out vertical.mp4
reelforge beatsync music.mp3 --out beats.json --brief brief.json --brief-out brief-synced.json
reelforge covers vertical.mp4 --out covers --title "How light bends"
reelforge analytics studio.csv --variant A=VIDEO_ID --variant B=VIDEO_ID --out numbers
```

- **`clip`** 每半秒依響度、語速、關鍵字、鏡頭切換評分，切出不重疊的最佳片段。`clips_report.json` 含 `start_s`、`end_s`、`score`、`reason`、`out_path`。沒有 `--words` 時只看聲音與畫面。`--keywords` 取代內建清單。分數只在同一支影片內排序，它不懂內容在說什麼。
- **`reframe`** 跟隨單一人臉，找不到臉時跟隨動態。小幅晃動留在死區內，較大移動以移動平均跟上，換鏡頭則直接跳位。AAC 音軌原樣複製。手機拍攝的變動幀率或旋轉標記會先整理。
- **`beatsync`** 輸出 `bpm`、`confidence` 與拍點。加 `--brief` 時，每個切點移到 `--max-shift`（0.25 秒）內最近的拍點，總片長不變。音樂必須與影片同時開始。
- **`covers`** 輸出五張原尺寸 PNG，排除黑幀、空白、模糊，且彼此不相似。`--faces` 優先選有臉的畫面。把選中的 `at_s` 填進 `meta.json` 的 `cover_s`。
- **`analytics`** 讀取 CSV 匯出檔與 YouTube Analytics JSON。A、B 只檢定觀眾比例類指標；每組低於 1000 次觀看一律判為 `INSUFFICIENT_SAMPLE`。匯出檔沒有的數字保持 `null`。

以上工具都不預測觀看數。

## 剪掉停頓，再到剪輯軟體接手

v1.4.1 新增。離線、純 CPU，不需要其他套件。

```bash
reelforge trim-silence talk.mp4 --out talk --words words.json
reelforge export talk/timeline.json --out for-editor --voice talk/audio.wav --words talk/words.json
reelforge export out/film/film_A.timeline.json --out for-editor
```

- **`trim-silence`** 依響度找出停頓（`--threshold-db`、`--min-silence`、`--pad`）。畫面、聲音與 `words.json` 共用同一份保留幀清單，所以字幕仍對準每個字。字絕不會被切掉，比門檻小聲也一樣，只會移動。`timeline.json` 對原片做出相同的剪接，可交給 `assemble` 與 `export`。它聽的是響度，不是人聲：大聲的雜音算有聲，小聲的人請調低門檻。
- **`export`** 輸出 `.otio`（Premiere Pro、DaVinci Resolve）與 `.fcpxml` 1.10（Final Cut Pro、DaVinci Resolve）：切點、素材入點，旁白、音樂、音效各自一軌 WAV，旁邊附 `.srt`。只有混音母帶時會拒絕。autopilot 影片的分軌與字詞會自動找到。
- **路徑** 一律相對：片段複製進資料夾，整包可以搬走，任何檔案都不含你電腦的路徑。`--absolute-paths` 不複製，改寫完整路徑。
- **不是無損副本。** 字卡、字幕樣式、轉場、調色、顆粒與混音都帶不過去，`export_report.json` 的 `lost` 逐項列出。三套軟體都還沒有實機匯入的紀錄，見 [docs/TESTED.md](docs/TESTED.md)。

## Studio：在瀏覽器看成片

v1.5.0 新增。只在本機的網頁，用標準函式庫寫成，不必建置。

```bash
reelforge studio --root out
```

開啟終端機顯示的網址即可。`--root` 裡每個含 `brief.json` 的資料夾就是一個專案，例如 `autopilot` 的 `--out` 資料夾。

- **看。** 播放成片、A 與 B 並排、草稿、各階段報告，以及五張封面候選。
- **改。** 編輯 `brief.json`，檢查通過才存檔。可重跑成片、草稿或封面；一次只跑一個，其餘排隊，都能取消。沒有時間軸編輯器。
- **不能發布。** HOLD 的影片只顯示指令，由你在終端機輸入。`brief.json` 在成片之後改過，就不再顯示指令，直到你重跑成片。
- **不會送出雲端或 GPU 鏡頭，但重跑不一定免費。** 重跑不帶 `--submit`，所以這些引擎的鏡頭會停在等待。不需要 `--submit` 的部分會照常執行，包括你在 `REELFORGE_TTS_COMMAND` 設定的語音指令與素材來源插件；若它們是付費服務，重跑就可能產生費用。
- **誰連得到。** 只綁 `127.0.0.1`，沒有可更改的選項，並檢查 `Host`、`Origin` 與權杖。權杖每次啟動都不同，而且就在網址裡，請勿轉貼。重新整理頁面後，請再開一次該網址。在容器內執行時連不到。

## 清理舊檔

v1.6.0 新增。

```bash
reelforge clean out                                    # 只列出：類別、大小、路徑
reelforge clean out --days 7 --category cache --apply  # 真的刪除，無法復原
```

`out` 是 `autopilot` 的輸出資料夾，或放了好幾個這種資料夾的上層。沒寫 `--days` 時只列 30 天以上的檔案。

| 類別 | 內容 |
|---|---|
| `runs` | 草稿與草稿報告；沒走到最後階段那次執行的 `report.json` |
| `cache` | 免費 CPU 引擎畫的鏡頭、轉檔後的片段、配樂、混音與母帶。下次執行會重做 |
| `temp` | 被強制中止的執行留下的半成品，一天內的不動 |
| `downloads` | 狀態資料夾裡的素材庫影片與來源插件片段，所有影片共用。指名才清：下次執行需要網路，也可能抓到不同片段 |

其他一律保留：`film_A.mp4` 與 `film_B.mp4` 永遠不刪，閘門沒過的也一樣；另有 HOLD 成片的報告、`publish_report_*.json`、`provenance.json`、`publish/`、收據、企劃、旁白、你放進去的片段、雲端或 GPU 引擎算的片段，以及與該資料夾內任一份企劃所列檔案同名的檔。放在別處的企劃它不知道。舊的 `film_A.timeline.json` 要匯出時需要片段與聲音，請先重跑企劃。Blender 的工作資料夾與系統暫存區的殘檔不在清理範圍。

## 草稿與硬體編碼

v1.5.0 新增。

```bash
reelforge autopilot brief.json --draft --out out/film
reelforge autopilot brief.json --encoder auto --out out/film
```

- **`--draft`** 從原尺寸的已完成鏡頭做出短邊 540 的 `draft_A.mp4`，不會重算或重付任何鏡頭。閘門不檢查它；它有自己的 `draft_report.json`，不進 `provenance.json`，改成任何檔名 `reelforge publish` 都會拒絕。
- **`--encoder auto`** 只在最後一步使用硬體編碼。草稿預設就會用；成片除非你要求，一律 `libx264`。編碼器要先以成片尺寸交回 12 幀彩條：幀數、`yuv420p`、BT.709 與顏色都對才算通過，結果保留七天。會依序嘗試 `h264_nvenc`、`h264_qsv`、`h264_amf`、`h264_videotoolbox`、`h264_vaapi`（`REELFORGE_VAAPI_DEVICE`）。
- **測試不過或超過 20 秒、編碼器報錯、產出的檔案無法讀取，或任一閘門不過**，就改由 `libx264` 製作，並在報告的 `encoder_used` 與 `fallback_reason` 寫明。來源片段無法解碼時，用哪種編碼器都會報錯。未涵蓋：編碼器通過測試後，在成片途中卡住；請取消該次執行並改用 `--encoder libx264`。已測硬體清單：[docs/TESTED.md](docs/TESTED.md#已測硬體清單)。

## 一鍵發佈多平台

```bash
reelforge publish --video film.mp4 --platforms youtube_shorts,tiktok,instagram_reels --meta meta.json --dry-run
reelforge publish --video film.mp4 --platforms youtube_shorts,tiktok,instagram_reels --meta meta.json --approve-publish
```

| 平台 | 規格 | 核准後 | 環境變數 |
|---|---|---|---|
| `youtube_shorts` | 60 秒、9:16 | YouTube Data API v3 | `REELFORGE_YOUTUBE_TOKEN`，或 `YOUTUBE_REFRESH_TOKEN` 加 `YOUTUBE_CLIENT_ID`、`YOUTUBE_CLIENT_SECRET` |
| `tiktok` | 600 秒、9:16 | Content Posting API v2，草稿匣或直發 | `REELFORGE_TIKTOK_TOKEN` |
| `instagram_reels` | 3 至 90 秒、9:16 | Instagram Graph API，一律公開 | `REELFORGE_INSTAGRAM_TOKEN`、`REELFORGE_INSTAGRAM_USER_ID` |
| `x_video` | 140 秒、9:16 | X API v2，一律公開 | `REELFORGE_X_TOKEN` |
| `bilibili` | 600 秒、9:16 | 手動上傳包 | 無 |
| `xiaohongshu_douyin` | 300 秒、9:16 | 手動上傳包 | 無 |

`meta.json` 欄位：

| 欄位 | 預設 | 說明 |
|---|---|---|
| `title`、`description`、`tags` | title 必填 | 貼文文字，tags 會轉成話題標籤 |
| `language`、`localizations` | `en` | 其他語言；YouTube 會收到，每份 `post.md` 都會列出 |
| `overrides` | 無 | 單一平台改用的文字 |
| `chapters` | 無 | 時間戳，含 `at_s` 與 `text` |
| `cover_s` | 0 | 封面取第幾秒 |
| `privacy` | `private` | `private`、`unlisted`、`public`。Instagram 與 X 必須為 `public` |
| `mode` | `draft` | 僅 TikTok：`draft` 草稿或 `direct` 直發 |
| `made_with_ai`、`made_for_kids`、`paid_partnership`、`own_brand` | 第一項 true，其餘 false | 揭露聲明，請依影片實情設定 |

- 沒有 `--approve-publish`、沒有權杖、檢核沒過或權利未釐清，都不會送出。沒有權杖時仍會產出發布包。不是由 `autopilot` 產生的影片沒有 `provenance.json`，送出時要加 `--confirm-rights`，表示你確認有權發布片中一切內容。
- OAuth 權杖由你在各平台自己的應用程式取得。YouTube 可用 refresh token 自動換發；其他平台在這裡不支援自動刷新，`reelforge doctor` 會標明。ReelForge 不登入、不保存權杖，更沒有繞過登入或 CAPTCHA 的方法。
- `published` 代表平台已確認。TikTok 上傳後還要處理影片：ReelForge 最多查詢五分鐘，之後回報 `processing`、結束代碼 2。重跑同一指令只會查詢，不會重送。
- 平台可能限制新應用：TikTok 審核前只能發私人貼文，Google 可能把未驗證專案的上傳鎖為私人。
- `~/.reelforge/receipts.json` 的收據防止重複發布：換資料夾、同一企劃同一變體重新編碼、兩個程序同時啟動都擋得住。`--force-republish` 可刻意重發。一個平台有多個帳號時，用 `REELFORGE_YOUTUBE_ACCOUNT`、`REELFORGE_TIKTOK_ACCOUNT`、`REELFORGE_X_ACCOUNT` 命名。狀態 `unknown` 表示最後一個請求送出後斷線，請先到帳號確認。
- **四個平台的 API 流程是依官方文件、以假伺服器測試，還沒有用真實帳號發布過。** 請先從私人或草稿開始。

### Postiz

`postiz` 把影片交給自架或雲端的 [Postiz](https://github.com/gitroomhq/postiz-app)，由它發到 20 多個網路。設定 `POSTIZ_API_URL`（`https://api.postiz.com/public/v1`，或 `https://你的主機/api/public/v1`）與 `POSTIZ_API_KEY`，並在 `meta.json` 指明頻道：

```json
"mode": "direct", "privacy": "public",
"postiz": {"channels": [{"id": "頻道ID", "type": "youtube"}, {"id": "頻道ID", "type": "linkedin"}], "schedule_at": "2027-01-15T18:00:00+08:00"}
```

```bash
reelforge publish --video film.mp4 --platforms postiz --meta meta.json --approve-publish
```

`"mode": "draft"` 只在 Postiz 留草稿；`direct` 會排程，沒寫 `schedule_at` 就立即發布。Postiz 回報貼出之前狀態為 `processing`，重跑同一指令即可查詢。`--platforms all` 不包含它；已直接發到某帳號的影片，再由 Postiz 發到同一帳號時不會被認出來。目前只以假伺服器測試。

## 給 AI 代理的 MCP

`reelforge mcp` 讓 Claude Desktop、Cursor、T3 Code 等 MCP 客戶端準備並稽核影片。**沒有任何發片工具。** 代理只能做到發布包備妥；由人看過成片，再從終端機送出。

```bash
reelforge mcp --root /path/to/your/films
```

| 工具 | 作用 |
|---|---|
| `reelforge_doctor` | 檢查安裝、FFmpeg 與插件 |
| `reelforge_plan_brief` | 檢查 `brief.json`，或用 `template` 起一份新的。不算圖，結果只有 HOLD 或 FAIL |
| `reelforge_assemble` | 組裝 timeline 的片段，或產出離線示範片 |
| `reelforge_audit_qa` | 凍結背景、三層字卡對比、音畫長度、結構 |
| `reelforge_export_subtitles` | 從 `words.json` 匯出 `.srt` 與 `.ass` |
| `reelforge_prepare_publish_pack` | 發布包與權利稽核，永遠是 dry run |
| `reelforge_produce_bible` | 產出五件套製作聖經＋自訂 `--viral-corpus` 對標＋可執行 `brief.json`（永遠 HOLD） |
| `reelforge_anti_slop` | 執行五大純 CPU 去 AI 味審美硬閘 |

伺服器由客戶端自行啟動。Claude Desktop 讀 `claude_desktop_config.json`，Cursor 讀 `.cursor/mcp.json`：

```json
{"mcpServers": {"reelforge": {"command": "reelforge", "args": ["mcp", "--root", "/path/to/your/films"]}}}
```

在 T3 Code 新增名為 `reelforge` 的 MCP 伺服器，指令填 `reelforge`，參數填 `mcp`、`--root` 與你的資料夾。客戶端找不到 `reelforge` 時請填程式的完整路徑；要用容器時，指令填 `docker`，參數照下方最後一個範例。

- **只限一個資料夾。** 所有路徑都必須在 `--root` 內，包括 timeline 與 brief 裡寫的路徑，並以連結解開後的位置為準。其他一律回錯誤 `-32010`、`PATH_OUTSIDE_ROOT`。結果只寫進新的或空的資料夾，不會覆寫任何檔案。
- **錯誤碼。** `-32700`、`-32600`、`-32601`、`-32602` 依 JSON-RPC。工具做不到時回 `isError` 與 `TOOL_FAILED`。
- **限制。** 支援 2024-11-05 到 2025-11-25、以 `initialize` 開場的協定版本；v1.6.0 起也支援無交握的 2026-07-28，由每個請求自報版本。後者已對照官方 schema，尚未用該版本的實際客戶端測過。呼叫逐一執行，長片要數分鐘。依 brief 算圖仍要在終端機執行。這條界線只涵蓋這些工具：若代理另有執行 shell 的權限，仍能用到命令列。

## Docker 與 Colab

[在 Colab 開啟筆記本](https://colab.research.google.com/github/always7895/reelforge/blob/main/notebooks/reelforge_colab.ipynb)：從 GitHub 安裝 ReelForge、執行 `doctor` 與示範片，並直接播放成片。不需 GPU、金鑰或雲端硬碟。

映像檔只用 CPU，內容是 Python、FFmpeg 與本套件。沒有瀏覽器，所以不能用 `threejs`；也沒有語音引擎。

```bash
docker build -t reelforge .
docker run --rm reelforge doctor
docker run --rm -v "$PWD:/work" --user "$(id -u):$(id -g)" reelforge autopilot --demo --out out/demo
docker run --rm -i -v "$PWD:/work" --user "$(id -u):$(id -g)" reelforge mcp --root /work
```

中日韓文字需要字型：把字型放進掛載的資料夾，並加上 `-e REELFORGE_FONT=/work/your-font.ttc`。

**記憶體不多時。** `autopilot`、`assemble`、`doctor` 可加 `--memory-profile auto`、`standard` 或 `low`。`auto` 會看實體記憶體與容器的 cgroup v2 上限，6 GiB 以下採用 `low`。`low` 讓影片與閘門逐一執行、FFmpeg 只用兩個執行緒與較短的 lookahead、語音辨識放在用完即結束的行程。成片尺寸不變，預設仍是 1080x1920，只是比較久。

```bash
docker run --rm --memory=3g --memory-swap=3g -v "$PWD:/work" --user "$(id -u):$(id -g)" reelforge autopilot brief.json --ab --out out/film
```

## 後端總表

| 後端 | 在哪裡跑 | 本機顯卡 | `submit()` 做什麼 | 你要準備 |
|---|---|---|---|---|
| `flow` | 雲端 | 不需要 | 檢查間隔、互斥、首尾幀雜湊與點數後，經你的 `FlowTransport` 送出一次 | `FlowTransport` 實作；Flow 沒有公開 API |
| `colab` | 雲端 | 不需要 | 寫出填好參數的 `.ipynb`，放上 Drive 後 Run all | Google 帳號 |
| `fal_video` | 雲端 | 不需要 | 先問價、寫入帳本、送出一次、取回片段 | `FAL_KEY` 與預算 `--max-usd` |
| `swarmui` | 雲端或本機 | 視情況 | 取得 SwarmUI session 並經 `net_guard` 呼叫 `/API/GenerateText2Image` 或 `/API/GenerateVideo` | `REELFORGE_SWARMUI_URL` |
| `http_job` | 雲端 | 不需要 | 通用 Modal／Replicate／fal／RunPod 非同步 Submit+Poll，強制 `--max-usd` 預算鎖（預設 `0.0`） | `REELFORGE_HTTP_JOB_SUBMIT_URL`、`--max-usd` |
| `comfy_remote` | 雲端或自有主機 | 不需要 | 上傳首尾幀、送工作流、取回 PNG、編碼 | https 端點 |
| `comfy_local` | 本機 | 需要 | 同上；佇列有別人的工作時拒絕插隊 | 執行中的 ComfyUI 與模型 |
| `custom` | 雲端或本機 | 視情況 | 先查伺服器缺哪些節點，再執行你從 ComfyUI 匯出的任何工作流 | ComfyUI 與 API 匯出檔 |
| `diffusers_local` | 本機 | 建議；`offload: cpu` 可不用但很慢 | 獨立行程執行 Wan 2.1、LTX-Video、HunyuanVideo、CogVideoX | torch、diffusers |
| `blender_local` | 本機 | 選用，預設 CPU | 與 Colab 筆記本同一份場景腳本；中斷可續算 | Blender |
| `threejs` | 本機 CPU | 不需要 | 確定性 Three.js / GLSL，可載入 GLB | Chromium |
| `procedural` | 本機 CPU | 不需要 | 用 NumPy 畫星雲、水光、光帶、點網絡 | 不用另外準備 |
| `manim` | 本機 CPU | 不需要 | 長條、折線、步驟、公式動畫，幀數精確 | manim；公式另需 LaTeX |
| Remotion 範本 | 本機 CPU | 不需要 | 與 Three.js 共用 shader 的 React 專案 | Node.js；授權見 [NOTICE.md](NOTICE.md) |
| `local_llm_router` | 本機 | 選用 | llama.cpp、Ollama、vLLM 的劇本草稿與文案預檢 | 執行中的伺服器 |

```bash
reelforge backends                            # 本機目前可用的後端
reelforge plan blender_local examples/job_scene3d.json
reelforge copy commercial_brand --text "copy to check"
reelforge structure --matrix examples/hook_axes.json
```

- `plan` 完全離線、不花點數，並一次列出所有問題；`submit` 才會真的算圖或花點數。
- 3D 工作可在 `colab` 與 `blender_local` 之間切換，Wan 或 FLUX 工作可在 `colab`、`comfy_remote`、`comfy_local` 之間切換，同一份 job JSON 不必改。
- `params.engine` 選 ComfyUI 影片引擎：`wan`（預設）、`ltx`、`cogvideox`（需另裝 `ComfyUI-CogVideoXWrapper`）。模型檔名不同時用 `params.files`。
- `custom` 可執行任何 ComfyUI 工作流。`params.workflow` 是「Export (API)」匯出的檔案，`params.bind` 以 `"<節點編號>.inputs.<欄位>"` 指定 `prompt`、`seed`、`width`、`height`、`frames`、`image` 等值要填到哪裡。節點、欄位與型別錯誤在 `plan` 就會列出；缺少的節點類型在送出任何東西之前以 `/object_info` 查出。改了工作流或綁定會重新算圖。`params.rights` 設 `"nc_restricted": true` 會擋下商用影片。欄位說明與兩份範本：[examples/comfy_workflows](examples/comfy_workflows/README.md)。
- v1.6.0 新增：`comfy_remote`、`comfy_local` 與 `custom` 送出前先把該次執行記在 `clips/<鏡頭>.comfy.json`。逾時或當機後，下次執行會取回那次的結果，不再送一次。無法確認是否送達時會停止，要重送請用 `--force-resend SHOT`。只以假伺服器測過。
- `fal_video` 的說明見[下方](#falai-文生影片)。
- 規則包：`general_creative`、`commercial_brand`、`short_drama`、`documentary`、`tech_explainer`，在 `reelforge/qa/rules/presets/`。複製一份就能改成自己的。
- Flow 預設值（`FlowPolicy`，可調）來自單一帳號的觀察，不是官方承諾。
- autopilot 依 `reelforge/backends/registry.py` 向各引擎要求它交得出來的長度與幀率，再把結果轉檔。
- 選用套件：`ffmpeg`、`render`、`manim`、`diffusers`，安裝時把上方指令的名稱寫成 `reelforge[render,manim]` 即可；要改 ReelForge 本身，請 clone 後執行 `pip install -e ".[dev,render,ffmpeg]"`。

### fal.ai 文生影片

v1.5.0 新增，只做文生影片。**它會花美元，而且還沒有用真實帳號跑過**，見 [docs/TESTED.md](docs/TESTED.md)。

```json
{"picture": "Waves break on rocks", "cause": "Wind drives the swell", "seconds": 4, "kind": "video", "engine": "fal_video",
 "params": {"model": "fal-ai/wan-25-preview/text-to-video", "input": {"duration": "5", "aspect_ratio": "9:16", "resolution": "720p"}}}
```

```bash
reelforge autopilot brief.json --out out/film --submit --max-usd 3
```

`model` 是 fal.ai 的 text-to-video 端點，`input` 是該模型頁面列出的提示詞以外欄位。模型沒有 `duration` 時，要用 `"seconds"` 寫明片段長度。`engine: "auto"` 永遠不會選它。片段的授權依模型而定，請在 `assets` 申報。

- **除非你要求，同一鏡頭不會再送第二次。** 每次送件前都先寫入狀態資料夾的 `fal_ledger.json`。執行中斷後，下次會取回帳本上那次送件的片段。無法確認是否送達時一律停止；請先看 fal.ai 後台，確定要重送（可能再付一次）再用 `--force-resend SHOT`。這只在同一個狀態資料夾內成立：換機器、刪除帳本，或改了提示詞、模型、輸入，都算新的送件。
- **送件前預算閘，不是帳單上限。** `--max-usd` 以企劃的 `id` 計算，跨次、跨資料夾累計，結果不明的送件也算已花。價格取自 fal.ai 以你帳號價格計算的估價，只有 `complete` 且 `exact` 才自動放行；其餘要用 `--accept-usd` 寫明每段可接受的金額（須大於 0），並以該金額計入。
- **資料去向。** 金鑰只送往 `queue.fal.run` 與 `api.fal.ai`，提示詞也會一併送出。片段只從 `fal.media` 下載，不帶金鑰、不跟隨轉址。

## 插件

其他套件可在自己的 `pyproject.toml` 以 entry points 加入引擎、人聲、平台、素材來源與匯出格式，不必手動登記。

```toml
[project.entry-points."reelforge.backends"]
my-engine = "my_package:ENGINE"      # reelforge.backends.registry 的 Backend("", MyBackend, "cloud", "MY_KEY")
[project.entry-points."reelforge.tts"]
my-voice = "my_package:MyVoice"      # TTSProvider 類別
[project.entry-points."reelforge.publishers"]
my-platform = "my_package:MyPlatform"  # SocialPublisher 類別
[project.entry-points."reelforge.sources"]
my-clips = "my_package:MyClips"      # MediaSource 類別，供有 "fetch" 的鏡頭使用
[project.entry-points."reelforge.exporters"]
my-format = "my_package:MyFormat"    # Exporter 類別，供 reelforge export --to my-format 使用
```

名稱必須等於類別的 `name`。插件不會取代既有項目：名稱已被占用，或有兩個套件搶同名，都不採用。`reelforge doctor` 會列出每個插件、所屬套件，以及未採用的原因。`--platforms all` 會包含插件的平台。插件以你的權限執行，只安裝可信的套件。

**素材來源插件永遠不能替素材放行。** 它自稱可商用時，ReelForge 一律記為 `unknown`，商用影片以 `RIGHTS_BLOCKED` 停下，直到你自己在 `assets` 申報。`forbidden` 永不解除。介面說明，以及 `yt-dlp` 與剪映插件的規則：[docs/PLUGINS.md](docs/PLUGINS.md)。

## 與其他專案比較

這些專案在各自的領域都很強，ReelForge 也會呼叫其中幾個。完整表格與來源：[docs/COMPARISON.md](docs/COMPARISON.md)。

| 專案 | 最擅長 | 什麼時候改用或搭配 ReelForge |
|---|---|---|
| ComfyUI | 模型選擇最廣、視覺化節點圖 | 要把雲端、本機、程式化引擎排進同一計畫，並檢查成片 |
| Remotion | 用 React 元件寫影片、版面精確 | 同片要混用生成畫面，並量測對比與聲音 |
| MoneyPrinterTurbo | 主題直接變成素材庫旁白短片、網頁介面簡單、自帶發佈選項 | 要有權利紀錄、自己的鏡頭與 3D、硬閘與核准步驟 |
| ShortGPT | 腳本化短片與多語配音 | 同上，並需要逐幀精確組裝 |
| Manim | 數學動畫 | 把 Manim 場景當成長片中的鏡頭 |
| Three.js | 瀏覽器即時 3D | 要確定性逐幀輸出、聲音與打包 |

ReelForge 沒有圖形編輯介面（`reelforge studio` 只是檢視台）、套件不含語音模型，社群也小得多。

## v3.2.0：多風格製作、純 CPU `canvas2d`、兩階段 T2I->I2V 與風格感知 QA

![七大 ReelForge 核心風格包純 CPU 確定性算圖展示，含誠實 render_fidelity 層級標記](docs/assets/styles_showcase.png)

```bash
reelforge styles
reelforge autopilot --demo --style stick_whiteboard --out out/stick_demo
reelforge ideate "How batteries age" --style blockbuster --aspect 16:9 --out out/plan
```

- **7+ 誠實分級風格包（`reelforge/styles.py`）**：內建 `blockbuster`（2.39:1 `teal_orange`）、`commercial_ad`（`commercial_clean`）、`motion_2d`、`cgi_3d`（優先 Three.js／Blender，缺省退回 `canvas2d`）、`anime_cel`（`cel_vivid`、拍二）、`stick_whiteboard`、`fresh_pastel`（`pastel_airy`）與 `storybook_25d`，另含 4 組賽道別名；每組風格明示 `render_fidelity`（`native_cpu`／`asset_driven_cpu`／`animatic_preview`），所有觀看預估維持 `UNVERIFIED`。
- **純 CPU 確定性 `canvas2d` 引擎**：零顯卡、零瀏覽器原生繪製 `stick_figure`（6 種姿態、8 Hz 線條抖動、白板／方格紙／黑板）、`manga_motion`（斜向進場、防頻閃速度線、對話框、拍一至拍三）、`ken_burns_25d`（推拉搖移／視差／商品掃光）與 `flat_infographic`（含 2.39:1 分鏡動態腳本）。
- **兩階段 T2I->I2V、參考圖與多畫幅**：`BriefShot.keyframe_engine` 透過 DAG 先批次生關鍵幀、釋放顯存並鎖定實檔 SHA-256 後再送 I2V；`comfy_custom` 支援 `ref_image`／`style_image` 內容定址去重上傳；`Brief.products` 與 `Character.look` 維持角色產品一致；`safe_area_for_aspect()` 與發佈器完整支援 9:16、16:9 與 1:1。
- **多語者同鏡配音與 Foley/BGM 混音**：`Segment.speaker` 搭配 `pack_shot_segments()` 於單一鏡頭精準排程多語者不切字；新增 5 款通過 `audio_realism_gate` 校準的離線微音效（`chalk_write`、`camera_shutter`、`anime_impact`、`cinematic_riser`、`ui_pop`）、5 種 `audio_master.score()` 情緒底樂、`ShotFoley` 限幅混音與 `prepare_bed()` 40 ms 循環淡出。
- **五項零漏洞風格感知 QA 升級與字色極性安全**：新增 5 款內建 LUT、確定性 `2.39:1`/`1.85:1` 黑邊遮幅與有效視窗 QA 裁切、`+-12%` 跨鏡色調匹配、6 款字幕預設與深色墨水極性驗證、安全區 `BrandOverlay`、拍二／拍三重複幀與鉤子密度、`camera="2d_plate"`（僅降級 `frozen_background`）、稀疏畫布動態筆畫偵測（仍 100% 攔截凍結死圖＋滾動字幕）以及低飽和 4x4 亮度＋Sobel 邊緣節奏聚類。重製此展示圖：`python tools/render_styles_demo.py`。

## v3.0.0：動態顯存協調、開源精粹自動剪輯、Studio SDK 與 AI Harness 一鍵接入

```bash
reelforge init --out ~/.reelforge/profile.json
reelforge harness setup --root ./out --targets claude,codex,cursor,antigravity,pi
reelforge trim-silence talk.mp4 --out talk --threshold-db auto
reelforge reframe talk/film.mp4 --out vertical.mp4 --layout auto
reelforge broll talk/timeline.json --broll-dir broll/ --out talk/timeline_broll.json
```

```python
from reelforge import Studio

studio = Studio.auto("out")
report = studio.autocut("talk.mp4", count=3, seconds=30, vertical=True, layout="auto")
```

- **動態本機顯存切換（`reelforge/vram.py`）**：單卡工作站在 ComfyUI、本機 GPU LLM、Diffusers 與 Blender 之間切換時，自動透過 `POST /free` 卸載閒置 ComfyUI 模型並以 `nvidia-smi` 確認顯存釋放，全程尊重 `--no-local-gpu`／`REELFORGE_DISABLE_LOCAL_GPU=1` 與 `CUDA_VISIBLE_DEVICES`，絕不中斷執行中佇列。
- **五大開源精粹自動剪輯升級（全離線純 CPU）**：
  - **內建 MIT YuNet ONNX ＋ 主動講者重構圖**：同時支援 OpenCV 4 與 5 且免額外下載；以解析臨界阻尼二階彈簧平滑運鏡、口部 ROI 主動講者追蹤與鏡次級雙講者自動分割（`--layout single|auto|split`）。
  - **語音頻帶自適應去靜音**：300 至 3400 Hz 分聲道 FFT 雙峰噪音底估算（門檻夾限 `[-50, -28] dBFS`）、非對稱 80/120 ms 爆破音／尾音保護墊，並支援選配本機 Silero-VAD ONNX（`--vad silero`）。
  - **三層絕不切字精華剪輯**：嚴格避免從字中切斷，並可選配本機 LLM（`clip --llm`）作為獨立第二階段評分器。
  - **串流 HSV+Luma 切點與動作峰值對拍**：峰值記憶體低於 50 MB 且濾除單幀閃光，偵測 4 拍重拍與能量 Drop，以剪內 `trim` 滑動將動作峰值對齊節拍（`align_peaks_to_beats`），同時守恆轉場 handle 與同源不重疊。
  - **零幀口型同步時間軸 B-Roll（`reelforge broll`）**：覆蓋長口播段落而不切割 `Timeline.audio`，`resumed_trim` 精準跳過插入幀數，維持零幀口型同步。
- **跨硬體 `init`、安全 `harness setup`、三行 `Studio` SDK 與升級 Studio Web UI**：自動偵測純 CPU、Apple Silicon、單卡或純雲端環境；安全設定五款 AI 代理 MCP 與 Skill（預設 dry-run、強制沙盒 `--root`、`0o600` 備份、JSONC／TOML 1.0 安全寫入）；並為 `reelforge studio` 補齊 `/api/vram`、`/api/autocut` 與 `/api/workflows`。

## v2.2.0：生態系後端、錄屏包裝器、互動 Studio 與多語配音

- **生態系雲端／分散式後端**：新增 `swarmui`（`SwarmUIBackend`，經 `net_guard`，本機位址受 `REELFORGE_DISABLE_LOCAL_GPU=1` 保護，遠端 HTTPS 仍可用）與 `http_job`（`HttpJobBackend`，通用 Modal／Replicate／fal／RunPod 非同步 Submit+Poll，強制 `--max-usd` 預算鎖預設 `0.0`、支援 `dry_run` 估算報告與金鑰全程遮罩）。
- **Tella 風格保留音軌錄屏包裝器**：`reelforge screen` 純 CPU 逐幀串流包裝 16:9／9:16 螢幕錄影，支援柔和漸層／模糊畫布、圓角視窗與陰影、三次緩動邊界夾緊關鍵影格縮放（`zoom_events`）、安全區子母畫面攝影機（`pip`）與 `CardLayer` WCAG >= 4.5 步驟字卡，預設保留原音軌並正規化至 `-14 LUFS`（選配 BGM 自動 ducking）。
- **安全社群橋接範本**：`examples/plugins/` 提供 Flow、Colab、Blender CLI 與 ComfyUI 四份零密鑰範本，安全契約見 [docs/PLUGINS.md](docs/PLUGINS.md)。
- **互動 Studio 單鏡重抽與 12 閘門診斷**：本機專用 `POST /api/reroll-shot`（僅更新並重跑目標單鏡、保留其他鏡頭與原子備份、強制維持 `HOLD`）與 `GET/POST /api/benchmark`（即時 12 條閘門診斷，`forecast.status` 一律為 `UNVERIFIED`），純原生 HTML/JS 零外部 CDN。
- **等時多語配音與口型活動同步閘門**：`reelforge localize` 產出等時配音計畫與多語 SRT/ASS，強制 `atempo` 夾限 `[0.85, 1.25]` 並於超長時回報 `DURATION_OVERFLOW_WARN` 縮字建議；`reelforge lip-sync` 純 CPU 比對口部動態能量與語音 RMS 包絡（`LIP_SYNC_LAG` > 180 ms、`LIP_ACTIVITY_MISMATCH`），無臉或無偵測器時優雅降級為 `SKIPPED_NO_FACE`／`SKIPPED_NO_DETECTOR`。

## v2.1.0：16:9 長片、串流 QA、四角色分鏡與誠實基準

- **16:9 長片與 YouTube 章節**：`reelforge longform assemble` 支援 16:9（1080p／4K）多章節組裝、自動輸出 `chapters.txt`，預設目標為 `youtube_longform`（`in_all = False`，最長 12 小時）；`reelforge longform repurpose` 嚴格先 `clip` 切短片再逐支 `reframe`，避免整支長片中繼檔爆碟。
- **3 GB 低記憶體串流與效能**：`grade.grain()` 改用快取 512x512 零均值高通母磚（4K 單幀 < 4ms），`CardLayer._band()` 改零拷貝 `broadcast_to`，`assemble()` 單遍掃描求解全部字卡，QA 閘門（`vqa_gate`、`flash_gate`、`structure_gate`、`visual_rhythm_gate`）採 1024 幀滑動區塊串流（峰值 < 80 MB）與前／中／後 30 秒分塊音訊比對。
- **五種安全幀數守恆轉場與誠實剪輯**：新增 `dip_dark`、`slide_cover`、`luma_wipe`、`match_zoom`、`glitch_cut`（單峰平滑包絡、相對亮度變化硬鎖 < 0.08），並提供 `smart_edit.snap_cuts_to_beats` 與只裁切頭尾靜止廢幀的 `trim_dead_edges`（絕不動 `camera="locked"` 與配音中段）。
- **資安與本機 GPU 硬隔離**：統一 `net_guard` 封鎖雲端中繼資料（`169.254.169.254`）、非公開 IP 與 DNS Rebinding；`REELFORGE_DISABLE_LOCAL_GPU=1`／`--no-local-gpu` 永久跳過所有 `local_gpu` 後端（`reelforge route --no-local-gpu` 與 `reelforge doctor` 顯示鎖定狀態）。
- **四角色創意分鏡與誠實基準**：`reelforge ideate`（Director／Hook Strategist／Screenwriter／Shot Producer）支援 6 大賽道與直式／橫式，產出合規 `brief.json`（2 組 A/B 鉤子）、3+ 軸 `hook_axes.json` 與多引擎提示詞包。`reelforge analyze-ref` 僅讀本機實檔（`-protocol_whitelist file,pipe`，零爬蟲、零拷貝）輸出純數值結構藍圖；`reelforge benchmark` 執行 12 條硬閘（含 `FACE_CARD_OCCLUSION` 字卡壓臉偵測與前 3 秒寒暄檢查，預估欄位維持 `UNVERIFIED`）；`reelforge calibrate` 僅於同賽道 `n >= 20` 且單支 `>= 1000` 觀看時以純 NumPy 擬合目標區間。
- **MCP 維持 6 個安全工具**：`reelforge mcp` 維持 6 個唯讀／備料工具，不能直接發佈。

## 環境變數

全部可省略：`REELFORGE_FFMPEG`、`REELFORGE_FFPROBE`、`REELFORGE_CHROMIUM`、`REELFORGE_FONT`、`REELFORGE_COMFY_URL`、`REELFORGE_COMFY_TOKEN`、`REELFORGE_COMFY_LOCAL_URL`、`REELFORGE_AUTO_FREE_COMFY`、`REELFORGE_FREE_VRAM_ON_EXIT`、`REELFORGE_SILERO_ONNX`、`REELFORGE_SWARMUI_URL`、`REELFORGE_SWARMUI_TOKEN`、`REELFORGE_HTTP_JOB_SUBMIT_URL`、`REELFORGE_HTTP_JOB_STATUS_URL`、`REELFORGE_HTTP_JOB_API_KEY`、`REELFORGE_HTTP_JOB_API_KEY_ENV`、`REELFORGE_DISABLE_LOCAL_GPU`、`REELFORGE_BLENDER`、`REELFORGE_DIFFUSERS_PYTHON`、`REELFORGE_MANIM_PYTHON`、`REELFORGE_LLM_ROUTES`、`REELFORGE_LLM_BASE_URL`、`REELFORGE_LLM_MODEL`、`REELFORGE_LLM_API_KEY`、`PEXELS_API_KEY`、`PIXABAY_API_KEY`、`REELFORGE_TTS_COMMAND`、`REELFORGE_KOKORO_PYTHON`、`POSTIZ_API_URL`、`POSTIZ_API_KEY`、`FAL_KEY`、`REELFORGE_VAAPI_DEVICE`、`REELFORGE_STATE_DIR`（收據、fal.ai 帳本、編碼器測試結果與素材庫影片的位置），以及上面的發佈變數；舊版 `FRAMECRAFT_*` 變數名維持向下相容。`reelforge doctor` 只顯示有沒有設定，不顯示內容。

FFmpeg 卡住時會被結束：`REELFORGE_STALL_S` 秒沒有新的一幀（預設 120），或單一指令超過 `REELFORGE_TIMEOUT_S` 秒（預設 900）。機器較慢時請調高。

## 測試與安全

```bash
pytest
ruff check .
python tools/privacy_scan.py        # 檔案、檔名、git 歷史、dist 壓縮包
python tools/wheel_smoke.py         # 在乾淨環境裝 wheel，實跑 doctor 與示範片
```

- 測試用假伺服器與假程式驗證外部工具與平台的介面，不會下載模型、不花點數，也不會發布任何東西。
- 遠端端點強制 https，轉址不跟隨，權杖只從環境變數讀取。
- 規則沒命中不等於合法，閘門通過不等於好看。發布前仍要人工審查。
- 自己的客戶或專案名稱寫進不入庫的 `.privacy_terms.local`。

## 限制

- 凍結背景檢查分不出「靜止圖」與「真的固定機位」，要由你用 `"camera": "locked"` 標明。外框沒有紋理時不判定。
- 沒有中文字型時，拉丁文字改用 Pillow 內建的小字型（不含重音字母）；中日韓文字一定要有字型，例如 Noto Sans CJK。
- 對比在字卡停穩後才量，進場動態期間不量。
- Three.js 只支援自含的 GLB，不支援 Draco、KTX2 與模型動畫。
- 切點自動偵測抓不到溶接；請提供 timeline。
- 排程是啟發式，不保證最短。
- 同規格同幀像素相同只在同一台機器上保證；字型或 Chromium 版本不同可能有差異。

## 授權

MIT。第三方條款見 [NOTICE.md](NOTICE.md)，版本紀錄見 [CHANGELOG.md](CHANGELOG.md)。
