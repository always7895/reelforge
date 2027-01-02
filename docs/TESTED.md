# What has been tested, and how / 哪些測過、怎麼測的

## English

| Part | Run in CI | Run on a real machine | Interface or mock tests only |
|---|---|---|---|
| Wheel install, `doctor`, `autopilot --demo` | Ubuntu, Windows | Windows 11 | |
| `procedural`, assembly, sound master, gates | Ubuntu, Windows | Windows 11 | |
| `threejs` | Ubuntu, headless Chromium | Windows 11 | |
| Remotion template | Type check only | not recorded | |
| Voice track, ducking, karaoke captions, `.srt` and `.ass` | Ubuntu, Windows | Windows 11 | |
| Voice from `external`, times from faster-whisper | | Windows 11, short English and Chinese lines | Stand-ins |
| Voice from `kokoro` | | not recorded | Stand-in package |
| `reelforge voice`, BreezyVoice | | Windows 11, on the processor: installed, 40 sentences with `female_tw` measured, one 6 s film through every gate with `female_zh`. Not heard by a person | Stand-ins |
| `reelforge transcribe` | | Windows 11, on the processor: 100 Mandarin clips and 40 to 73 English ones | Stand-ins |
| `manim`, `blender_local`, `diffusers_local` | | not recorded | Stand-in programs |
| `comfy_remote`, `comfy_local`, `custom`, `local_llm_router` | | not recorded | Fake servers |
| ComfyUI: a job is sent once, also after a timeout, a lost answer or a refusal in part | | not recorded: never used with a real ComfyUI | Fake server with a queue and a history; Ubuntu, Windows; new in v1.6.0, see [runs on record](#runs-on-record) |
| `--topic`, Pexels, Pixabay | | not recorded | Fake servers; never used with a real key |
| `reelforge mcp` | Ubuntu, Windows | Windows 11, as a process over stdio; not recorded inside a desktop client | |
| `reelforge mcp`, protocol revision 2026-07-28 | Ubuntu, Windows; new in v1.6.0, see [runs on record](#runs-on-record) | not recorded with a client of that revision | Requests written by the tests, answers checked against a part of the official schema |
| `Dockerfile` | Ubuntu: build, `doctor`, demo | not recorded | |
| `--memory-profile low`, 60 s at 1080x1920 | Ubuntu: container with 3 GB, chosen by `auto` and by hand; new in v1.3.1, passed with v1.5.0 | Windows 11, process tree limited to 3 GiB, by hand | |
| `reelforge skills install` from the wheel | Ubuntu, Windows | Windows 11 | |
| `.github/workflows/publish.yml` | | never run; the PyPI project is not open yet | Structure is checked |
| `notebooks/reelforge_colab.ipynb` | | not recorded | Format and commands are checked, not executed in Colab |
| `colab` | | not recorded | Notebook is written and checked, not executed |
| `flow` | | not recorded | Fake transport; Flow has no public API |
| `youtube_shorts`, `tiktok`, `instagram_reels`, `x_video` | | never used with a live account | 4 official APIs, mock tests pass |
| `bilibili`, `xiaohongshu_douyin` | | upload is your own manual step | 2 offline packages for creators |
| `clip`, `reframe`, `beatsync`, `covers`, `analytics` | Ubuntu, Windows | Windows 11, generated films and sound | |
| `transition`, `look`, `bold_pop`, `FLASH_LIMIT`, `hook-gate`, `hooks`, `compose` | Ubuntu, Windows; new in v1.4.0, passed with v1.5.0 | Windows 11, generated films, FFmpeg 9.0 | |
| `examples/templates/` and the films of the README | Briefs are checked, not rendered | Windows 11: all three pass every gate, reports in `docs/assets/` | |
| `.cube` files of other makers | | not recorded | Tables written by the tests |
| `postiz` | | Never used with a real server | Fake server |
| `trim-silence` | Ubuntu, Windows; new in v1.4.1, passed with v1.5.0 | Windows 11, generated film and tones, 24 and 29.97 fps; no real recording of a voice | |
| `export`: the files | Ubuntu, Windows; new in v1.4.1, passed with v1.5.0 | Windows 11. By hand, once: `.otio` opened by OpenTimelineIO 0.18.1, `.fcpxml` valid under the DTD of version 1.10 | Read back, every cut computed again |
| `export`: import into Premiere Pro | | not recorded | |
| `export`: import into DaVinci Resolve, `.otio` and `.fcpxml` | | not recorded | |
| `export`: import into Final Cut Pro | | not recorded | |
| Source and exporter plugins | Ubuntu, Windows; new in v1.4.1, passed with v1.5.0 | Windows 11 | Small test packages; no `yt-dlp` or CapCut plugin was tried |
| `reelforge studio` | Ubuntu, Windows; the page itself on Ubuntu, headless Chromium; new in v1.5.0, passed with v1.5.0 | Windows 11, headless Chromium: playing, seeking, saving. Safari and Firefox: not recorded | |
| `--draft`, `--encoder auto`, fall back to `libx264` | Ubuntu, Windows; new in v1.5.0, passed with v1.5.0 | See the list below | Stand-in for FFmpeg |
| `fal_video` | | not recorded: never used with a real fal.ai account | Scripted answers in the form of the published API |
| `--approve-publish` sends only the film on HOLD, decided per platform | Ubuntu, Windows; new in v1.6.0, see [runs on record](#runs-on-record) | not recorded: never used with a live account | Fake platforms |
| `reelforge clean` | Ubuntu, Windows; new in v1.6.0, see [runs on record](#runs-on-record) | not recorded | Folders made by the tests |
| FFmpeg that hangs is ended with its child processes | Ubuntu, Windows; new in v1.6.0, see [runs on record](#runs-on-record) | not recorded with an FFmpeg that hangs by itself | A stand-in that hangs |
| `reelforge vqa --ref`: picture, brightness, flicker and sound | Ubuntu, Windows; new in v1.6.0, see [runs on record](#runs-on-record) | not recorded | Films made by the tests; the limits are not calibrated |
| `tools/render_regression.py` | The tool: Ubuntu, Windows. The demo film against the base of a pull request: Ubuntu; new in v1.6.0, see [runs on record](#runs-on-record) | not recorded | |
| `viral-plan`, `sfx`, `safezone`, `audit-production`, `audio-realism`, `rhythm`, `lint-rules`, `schema`, property & formal invariant tests | Ubuntu, Windows; new in v2.0.0 | Windows 11, synthetic stems/briefs/films | |
| `opencut` and `remotion` export, `Kokoro-FastAPI`, `Chatterbox`, `F5-TTS`, `MMAudio` adapters, ComfyUI LTX/MMAudio recipes | Ubuntu, Windows; new in v2.0.0 | not recorded against live external servers | Local fake HTTP servers & schema validation |

### Tested hardware

Hardware encoders that passed the 12 frame test on a real machine. An encoder that is not in this list is not recorded; the test decides on your machine.

| Encoder | Hardware | System | Sizes | Result |
|---|---|---|---|---|
| `h264_amf` | AMD Radeon Graphics (integrated), driver 32.0.21030.2001 | Windows 11, FFmpeg 9.0.2 | 1080x1920, 540x960, 144x144 | Passed, bars off by 1 of 255 |
| `h264_nvenc`, `h264_qsv`, `h264_videotoolbox`, `h264_vaapi` | | | | not recorded |

### Runs on record

"Run in CI" describes what `.github/workflows/ci.yml` does on every pull request and on every push to `main`. See the Actions tab for the current result. By decision of the owner on 2026-12-24, CI no longer runs on macOS after v1.6.0; the last pass on macOS is `1609acf` (run [51518996814](https://github.com/always7895/reelforge/actions/runs/51518996814)). These are the runs that the table refers to:

| Version | Run | Ubuntu | Windows | macOS |
|---|---|---|---|---|
| v1.5.0, commit `d4c3b96` | [51343492185](https://github.com/always7895/reelforge/actions/runs/51343492185), every job passed | 1069 passed | 1048 passed, 21 skipped | 1048 passed, 21 skipped |
| v1.6.0 before its release, commit `20fcdb6` | | | | 1212 passed, 21 skipped; the wheel did not run |
| v1.6.0 before its release, commit `d4989e2` | [51443309585](https://github.com/always7895/reelforge/actions/runs/51443309585) | 1240 passed; the demo film is identical to that of v1.5.0 | 1217 passed, 23 skipped | **Did not run**: GitHub had no machine for the tests and the wheel |
| v1.6.0, commit `1609acf`, the same files as the release | [51518996814](https://github.com/always7895/reelforge/actions/runs/51518996814), every job passed | 1242 passed; the demo film is identical to that of v1.5.0 | 1219 passed, 23 skipped | 1221 passed, 21 skipped; the tests in the second attempt, because GitHub had no machine for the first |

Skipped on Windows and macOS: comparisons with scikit-image and pages in Chromium. Windows also skips two tests for Unix processes.

## 繁體中文

| 項目 | CI 實跑 | 實機驗證 | 僅介面／mock 測試 |
|---|---|---|---|
| wheel 安裝、`doctor`、`autopilot --demo` | Ubuntu、Windows | Windows 11 | |
| `procedural`、組裝、聲音母帶、閘門 | Ubuntu、Windows | Windows 11 | |
| `threejs` | Ubuntu，無介面 Chromium | Windows 11 | |
| Remotion 範本 | 只做型別檢查 | 無紀錄 | |
| 旁白音軌、自動壓低、逐詞字幕、`.srt` 與 `.ass` | Ubuntu、Windows | Windows 11 | |
| `external` 人聲、faster-whisper 時間 | | Windows 11，中英短句 | 替身 |
| `kokoro` 人聲 | | 無紀錄 | 替身套件 |
| `reelforge voice`，BreezyVoice | | Windows 11，CPU：已安裝，`female_tw` 量測 40 句，以 `female_zh` 做過一支 6 秒影片並通過全部閘門。未經真人試聽 | 替身 |
| `reelforge transcribe` | | Windows 11，CPU：華語 100 段，英語 40 至 73 段 | 替身 |
| `manim`、`blender_local`、`diffusers_local` | | 無紀錄 | 替身程式 |
| `comfy_remote`、`comfy_local`、`custom`、`local_llm_router` | | 無紀錄 | 假伺服器 |
| ComfyUI：同一份工作只送一次，含逾時、回應遺失與部分被拒 | | 無紀錄：從未連過真實 ComfyUI | 有佇列與歷史的假伺服器；Ubuntu、Windows；v1.6.0 新增，見[執行紀錄](#執行紀錄) |
| `--topic`、Pexels、Pixabay | | 無紀錄 | 假伺服器；從未用真實金鑰執行 |
| `reelforge mcp` | Ubuntu、Windows | Windows 11，以 stdio 行程實跑；未在桌面客戶端內留下紀錄 | |
| `reelforge mcp`，2026-07-28 版協定 | Ubuntu、Windows；v1.6.0 新增，見[執行紀錄](#執行紀錄) | 無紀錄：沒有用該版本的客戶端試過 | 測試自行送出請求，回應以部分官方 schema 檢查 |
| `Dockerfile` | Ubuntu：建置、`doctor`、示範片 | 無紀錄 | |
| `--memory-profile low`，60 秒 1080x1920 | Ubuntu：3 GB 容器，`auto` 與手動各一次；v1.3.1 新增，v1.5.0 已通過 | Windows 11，行程樹上限 3 GiB，手動指定 | |
| 從 wheel 執行 `reelforge skills install` | Ubuntu、Windows | Windows 11 | |
| `.github/workflows/publish.yml` | | 從未執行；PyPI 專案待開通 | 只檢查結構 |
| `notebooks/reelforge_colab.ipynb` | | 無紀錄 | 只檢查格式與指令，未在 Colab 執行 |
| `colab` | | 無紀錄 | 只產生並檢查筆記本，沒有執行 |
| `flow` | | 無紀錄 | 假傳輸層；Flow 沒有公開 API |
| `youtube_shorts`、`tiktok`、`instagram_reels`、`x_video` | | 從未用真實帳號發布 | 4 個官方 API mock 測試通過 |
| `bilibili`、`xiaohongshu_douyin` | | 上傳由你手動完成 | 2 個創作者離線發布包 |
| `clip`、`reframe`、`beatsync`、`covers`、`analytics` | Ubuntu、Windows | Windows 11，程式產生的影片與聲音 | |
| `transition`、`look`、`bold_pop`、`FLASH_LIMIT`、`hook-gate`、`hooks`、`compose` | Ubuntu、Windows；v1.4.0 新增，v1.5.0 已通過 | Windows 11，程式產生的影片，FFmpeg 9.0 | |
| `examples/templates/` 與 README 展示片 | 只檢查企劃，不算圖 | Windows 11：三支皆通過全部閘門，報告在 `docs/assets/` | |
| 第三方 `.cube` 檔 | | 無紀錄 | 測試自行產生的表格 |
| `postiz` | | 從未連過真實伺服器 | 假伺服器 |
| `trim-silence` | Ubuntu、Windows；v1.4.1 新增，v1.5.0 已通過 | Windows 11，程式產生的影片與純音，24 與 29.97 fps；沒有用過真人錄音 | |
| `export`：檔案本身 | Ubuntu、Windows；v1.4.1 新增，v1.5.0 已通過 | Windows 11。手動一次：`.otio` 由 OpenTimelineIO 0.18.1 開啟，`.fcpxml` 通過 1.10 版 DTD 驗證 | 讀回並重算每個切點 |
| `export`：匯入 Premiere Pro | | 無紀錄（not recorded） | |
| `export`：匯入 DaVinci Resolve，`.otio` 與 `.fcpxml` | | 無紀錄（not recorded） | |
| `export`：匯入 Final Cut Pro | | 無紀錄（not recorded） | |
| 素材來源與匯出格式插件 | Ubuntu、Windows；v1.4.1 新增，v1.5.0 已通過 | Windows 11 | 小型測試套件；沒有試過 `yt-dlp` 或剪映插件 |
| `reelforge studio` | Ubuntu、Windows；頁面本身在 Ubuntu 無介面 Chromium；v1.5.0 新增，v1.5.0 已通過 | Windows 11，無介面 Chromium：播放、拖曳、存檔。Safari 與 Firefox 無紀錄 | |
| `--draft`、`--encoder auto`、退回 `libx264` | Ubuntu、Windows；v1.5.0 新增，v1.5.0 已通過 | 見下方清單 | 假 FFmpeg |
| `fal_video` | | 無紀錄（not recorded）：從未用真實 fal.ai 帳號執行 | 依公開 API 格式編寫的假回應 |
| `--approve-publish` 只送停在 HOLD 的成片，逐平台判定 | Ubuntu、Windows；v1.6.0 新增，見[執行紀錄](#執行紀錄) | 無紀錄：從未用真實帳號執行 | 假平台 |
| `reelforge clean` | Ubuntu、Windows；v1.6.0 新增，見[執行紀錄](#執行紀錄) | 無紀錄 | 測試自行建立的資料夾 |
| FFmpeg 卡住時連同子行程結束 | Ubuntu、Windows；v1.6.0 新增，見[執行紀錄](#執行紀錄) | 無紀錄：沒有遇過 FFmpeg 自己卡住的情況 | 會卡住的替身 |
| `reelforge vqa --ref`：畫面、亮度、閃爍與聲音 | Ubuntu、Windows；v1.6.0 新增，見[執行紀錄](#執行紀錄) | 無紀錄 | 測試自行產生的影片；門檻未校準 |
| `tools/render_regression.py` | 工具本身：Ubuntu、Windows；示範片與 PR 基準比對：Ubuntu；v1.6.0 新增，見[執行紀錄](#執行紀錄) | 無紀錄 | |
| `viral-plan`、`sfx`、`safezone`、`audit-production`、`audio-realism`、`rhythm`、`lint-rules`、`schema`、`sota-gate`、`sota-stack`、Hypothesis 與 Z3 測試 | Ubuntu、Windows | Windows 11，合成音軌／企劃／影片 | |
| `opencut` 與 `remotion` 匯出、TTS/V2A 轉接器、ComfyUI/LightX2V/DiffSynth 路由與配方 | Ubuntu、Windows | 無紀錄：未連真實外部伺服器 | 本機假 HTTP 伺服器與 schema 驗證 |

### 已測硬體清單

以下硬體編碼器曾在實機通過 12 幀探針。不在清單內的都沒有紀錄，能不能用由你機器上的探針決定。

| 編碼器 | 硬體 | 系統 | 尺寸 | 結果 |
|---|---|---|---|---|
| `h264_amf` | AMD Radeon Graphics（內顯），驅動 32.0.21030.2001 | Windows 11，FFmpeg 9.0.2 | 1080x1920、540x960、144x144 | 通過，彩條誤差 1/255 |
| `h264_nvenc`、`h264_qsv`、`h264_videotoolbox`、`h264_vaapi` | | | | 無紀錄（not recorded） |

### 執行紀錄

「CI 實跑」指 `.github/workflows/ci.yml` 在每個 PR 與每次推送到 `main` 時會做的事，目前結果請看 Actions 分頁。依 Owner 2026-12-24 決定，v1.6.0 之後 CI 不再跑 macOS；最後一次 macOS 通過是 `1609acf`（run [51518996814](https://github.com/always7895/reelforge/actions/runs/51518996814)）。上表引用的是這幾次：

| 版本 | 執行 | Ubuntu | Windows | macOS |
|---|---|---|---|---|
| v1.5.0，提交 `d4c3b96` | [51343492185](https://github.com/always7895/reelforge/actions/runs/51343492185)，全部工作通過 | 1069 通過 | 1048 通過、21 略過 | 1048 通過、21 略過 |
| v1.6.0 發布前，提交 `20fcdb6` | | | | 1212 通過、21 略過；wheel 沒有執行 |
| v1.6.0 發布前，提交 `d4989e2` | [51443309585](https://github.com/always7895/reelforge/actions/runs/51443309585) | 1240 通過；示範片與 v1.5.0 完全相同 | 1217 通過、23 略過 | **沒有執行**：GitHub 沒有可用機器，測試與 wheel 都沒跑 |
| v1.6.0，提交 `1609acf`，檔案與發布版相同 | [51518996814](https://github.com/always7895/reelforge/actions/runs/51518996814)，全部工作通過 | 1242 通過；示範片與 v1.5.0 完全相同 | 1219 通過、23 略過 | 1221 通過、21 略過；測試為第 2 次執行，第 1 次 GitHub 沒有可用機器 |

Windows 與 macOS 略過的是與 scikit-image 的比對，以及需要 Chromium 的頁面；Windows 另略過兩項 Unix 行程測試。
