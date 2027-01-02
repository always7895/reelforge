# Security

## 繁體中文

**支援版本**：最新的 8.x 版（目前主線發布系列）。

**回報漏洞**：請用本庫 Security 分頁的「Report a vulnerability」私下回報，不要開公開 issue。請附版本、重現步驟與影響，不要附真實金鑰。

**設計界線**

- 權杖只從環境變數讀取，不寫入計畫、日誌或成品。
- 遠端端點必須是 https，且不跟隨轉址，避免權杖外送。
- `comfy_local` 只連本機，也不會把遠端權杖送給本機伺服器。
- 伺服器回傳的檔名不會當成路徑；工作 id 限制為安全字元。
- Three.js 算圖時封鎖網路。
- 發佈預設只做檢查與打包。要同時有 `--approve-publish`、環境變數中的權杖、全部檢查通過，才會連網。
- 發佈時權杖與影片只送往程式內列出的官方網域；錯誤訊息會遮蔽權杖；使用者層級的 `receipts.json` 防止重複發布，內容只有平台、帳號代號、影片雜湊與貼文編號，沒有權杖。
- `reelforge doctor` 只說權杖有沒有設定，從不顯示內容。YouTube refresh token 只送往 `oauth2.googleapis.com`。
- 沒有任何瀏覽器自動化或繞過登入的發佈方式。
- `--topic` 的模型回答只能填入文字、時間與特效；不能指定檔案、權利、引擎或發布。
- 語言模型與素材庫的金鑰只從環境變數讀取，不從企劃讀取，也不出現在錯誤訊息或快取。素材只從 Pexels 與 Pixabay 的網域下載。
- `reelforge mcp` 沒有發布工具，也不接受 `approve_publish`；發布包一律 dry run。它只讀寫 `--root` 資料夾，不覆寫既有內容。
- 來源插件不能替素材放行：自報的 `allowed` 記為 `unknown`，`forbidden` 永不解除。
- `reelforge export` 預設不寫入本機路徑，名稱以 XML 與 URL 規則跳脫。
- `reelforge studio` 只綁 `127.0.0.1`，檢查 `Host`（防 DNS rebinding）、`Origin` 與每次啟動更換的權杖；CSP 為 `default-src 'self'`，檔案內容一律以純文字顯示。端點只收專案名稱與列舉動作，沒有發布路由，重跑不帶 `--submit`。影片網址用另一個只能讀取的權杖。
- `fal_video` 的金鑰只送往 `queue.fal.run` 與 `api.fal.ai`；片段只從 `fal.media` 下載，不帶金鑰。送件前先寫帳本，結果不明不重送。帳本沒有金鑰也沒有提示詞。
- `reelforge voice install` 只從 huggingface.co 與 pypi.org 下載，`reelforge transcribe` 的具名模型只從 huggingface.co 下載；都要先同意。版本釘死，旁白的模型與套件另核對 SHA-256。聲音與文字不會上傳。
- 模型回答視為不可信資料，必須通過格式檢查，且不能推翻規則。
- `--no-local-gpu`／`REELFORGE_DISABLE_LOCAL_GPU=1` 鎖定所有本機 GPU 後端與本機 loopback GPU 服務，並對宣告 `accelerator: cpu` 之本機端點執行健康檢查防繞過。
- 所有出站連線皆經 `net_guard` 驗證解析後 IP（防 SSRF、DNS rebinding、雲端 metadata IP 與轉址）。
- L3 非商業權重（`matanyone`、`matanyone2`、`mmaudio`、`tangoflux`、`f5_tts`、`flux_dev`、`omni2sound`、`insightface`、`suno_free`/`udio_free`）預設硬鎖 `commercial_use="forbidden"`；人臉唇形／聲音複製一律強制要求 `consent_recorded=True`；禁止未驗證 `.ckpt/.pt/.pth` pickle 權重（防範 `CVE-2025-32434`）。

**你要負責的部分**：插件（entry points）與別人給的 ComfyUI 工作流會以你的權限執行，只用可信來源。ComfyUI 自訂節點、GLB、Blender 檔與模型權重可能含有惡意內容，只用可信來源。不要把 ComfyUI 或本機 LLM 伺服器直接暴露到公開網路。

**外洩處理**：先撤銷金鑰，再清 git 歷史。只刪檔案沒有用。

## English

**Supported version**: the latest 8.x release series.

**Reporting**: use "Report a vulnerability" in the Security tab of this repository. Do not open a public issue. Include the version, steps to reproduce and the impact. Never include a real key.

**Design limits**

- Tokens are read from environment variables only and are never written to plans, logs or output.
- Remote endpoints must use https, and redirects are not followed, so a token cannot be forwarded.
- `comfy_local` talks to this machine only and never sends it the remote token.
- File names from a server are never used as paths, and job ids are limited to safe characters.
- The network is blocked while Three.js renders.
- Publishing checks and packages by default. It contacts a platform only with `--approve-publish`, a token in the environment and all checks passed.
- When publishing, the token and the film go only to official hosts listed in the code, error messages mask the token, and `receipts.json` in the user's state folder stops a second post. It holds platform, account name, film hash and post id, never a token.
- `reelforge doctor` says whether a token is set and never shows it. The YouTube refresh token goes to `oauth2.googleapis.com` only.
- Nothing publishes through browser automation or around a login.
- With `--topic` the model can only fill in texts, times and effects. It cannot name files, rights, engines or publishing settings.
- Keys for the language model and for stock footage come from environment variables, never from a brief, and do not appear in messages or in the cache. Footage is loaded from hosts of Pexels and Pixabay only.
- `reelforge mcp` has no publishing tool and accepts no `approve_publish`; a package is always a dry run. It reads and writes the `--root` folder only and overwrites nothing.
- A source plugin cannot clear a clip: its `allowed` is recorded as `unknown`, and `forbidden` is never lifted.
- `reelforge export` writes no path of your computer unless you ask for it, and escapes names for XML and URLs.
- `reelforge studio` serves `127.0.0.1` only and checks `Host` (against DNS rebinding), `Origin` and a token that changes with every start. Its policy is `default-src 'self'`, and what comes from files is shown as plain text. Its endpoints take the name of a project and an action from a list; there is no route that publishes, and runs leave out `--submit`. Addresses of videos carry another token that can only read.
- The key of `fal_video` goes to `queue.fal.run` and `api.fal.ai` only; clips come from `fal.media`, without the key. The ledger is written before a request is sent, and a request with an unknown end is not repeated. The ledger holds neither key nor prompt.
- `reelforge voice install` downloads from huggingface.co and pypi.org only, and `reelforge transcribe` gets its named models from huggingface.co only, both after you agree. Versions are pinned, and the model and packages of the voice are checked against their SHA-256. Neither sound nor text is uploaded.
- Model answers are untrusted data. They must pass a format check and cannot overrule a rule.
- `--no-local-gpu` / `REELFORGE_DISABLE_LOCAL_GPU=1` locks out all local GPU backends and local loopback GPU workers, verifying CPU-only health responses against hidden GPU/VRAM tokens.
- All outbound HTTP/HTTPS calls route through `net_guard` (DNS resolution + IP validation before dialing, blocking RFC1918/link-local/CGNAT/metadata IPs and redirects).
- L3 non-commercial weights (`matanyone`, `matanyone2`, `mmaudio`, `tangoflux`, `f5_tts`, `flux_dev`, `omni2sound`, `insightface`, `suno_free`/`udio_free`) are hard-locked `commercial_use="forbidden"`; lip-sync and voice cloning always require explicit `consent_recorded=True`; unverified `.ckpt/.pt/.pth` pickle weights are blocked (`CVE-2025-32434`).

**Your part**: plugins (entry points) and ComfyUI workflows from others run with your rights, so use sources you trust. ComfyUI custom nodes, GLB files, Blender files and model weights can be malicious, so use sources you trust. Do not expose ComfyUI or a local LLM server to the public internet.

**After a leak**: revoke the key first, then clean the git history. Deleting the file is not enough.
