[English](README.md) | [繁體中文](README.zh-TW.md) | [简体中文](README.zh-CN.md) | **日本語** | [한국어](README.ko.md) | [Español](README.es.md)

# ReelForge

クロスハードウェア対応 AI 動画制作・自動編集エンジン。企画書（brief）から品質ハードゲート計測済みのアップロード用パッケージまで一貫生成します。以下の 3 本のデモはすべて CPU のみ・オフラインで生成され、全品質ゲートを通過しています：

| データ演出 | キネティック字幕 | トーク切り抜き |
|---|---|---|
| ![光のネットワーク上の数字 144](docs/assets/hero_data_shock.gif) | ![アウトライン字幕とバイリンガル表示](docs/assets/hero_tech_kinetic.gif) | ![音声に同期するバイリンガル字幕](docs/assets/hero_podcast_clip.gif) |
| [レポート](docs/assets/hero_data_shock.report.json) | [レポート](docs/assets/hero_tech_kinetic.report.json) | [レポート](docs/assets/hero_podcast_clip.report.json)、合成音声、[CC0](examples/templates/podcast_clip/README.md) |

```bash
reelforge autopilot examples/templates/data_shock/brief.json --out out/data_shock
reelforge autopilot examples/templates/tech_kinetic/brief.json --out out/tech_kinetic
reelforge autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

![同一素材でゲート無効時と ReelForge 適用時の比較](docs/assets/gates_off_vs_on.png)

## インストール

GitHub のタグ付きリリースから `reelforge` を直接インストールします（Python 3.11+ および `git` が必要）：

```bash
pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v6.0.0"
pip install "reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v6.0.0"
reelforge doctor
reelforge autopilot --demo --out out/demo
```

ReelForge v3.2.0（旧称 FrameCraft）は衝突のない `reelforge` パッケージ名と CLI を採用し、既存の `~/.framecraft` 領収書・台帳を自動移行し、従来の `FRAMECRAFT_*` 環境変数もフォールバックとしてサポートします。すべての成果物はデフォルトで `HOLD` 状態となり、`--approve-publish` を明示するまで投稿されません。再生数の保証は行いません（予測項目は常に `UNVERIFIED`）。

![企画から公開パッケージまでの 8 段階とエンジン構成](docs/demos/demo_pipeline_architecture.png)

## v3.2.0 マルチスタイル制作・純 CPU `canvas2d`・スタイル対応 QA

![7つのコア StylePack を純 CPU で決定論レンダリングしたショーケース](docs/assets/styles_showcase.png)

```bash
reelforge styles
reelforge autopilot --demo --style stick_whiteboard --out out/stick_demo
reelforge ideate "How batteries age" --style blockbuster --aspect 16:9 --out out/plan
```

- **7+ StylePack と純 CPU `canvas2d` エンジン**：`blockbuster`、`commercial_ad`、`motion_2d`、`cgi_3d`、`anime_cel`、`stick_whiteboard`、`fresh_pastel`、`storybook_25d` を内蔵し、`native_cpu` / `asset_driven_cpu` / `animatic_preview` ティアを明示。棒人間ホワイトボード（8 Hz ラインボイル）、動的マンガ（スピード線／2コマ打ち）、2.5D Ken Burns、2.39:1 アニマティックを GPU なしで生成します。
- **2段階 T2I->I2V・参照画像・マルチアスペクト**：`keyframe_engine` によるキーフレーム SHA-256 ロック、`comfy_custom` の `ref_image`/`style_image` バインド、9:16・16:9・1:1 セーフエリアに対応。
- **複数話者同一カット配音・Foley/BGM・5大スタイル対応 QA**：同一カット複数話者パッキング、校正済みマイクロ効果音 5 種、5 種の内蔵 LUT・レターボックス・ダークインク極性検証、2コマ/3コマ打ち・`camera="2d_plate"`・スパースキャンバス動線検出（静止画＋動く字幕は確実に不合格）・レターボックス有効領域クロップ・Sobel エッジクラスタリングを搭載。

## v3.0.0 の主な進化

### 1. 動的ローカル VRAM ハンドオフ（ComfyUI / ローカル LLM / Blender）
- 単一 GPU 環境で ComfyUI とローカル GPU LLM・Diffusers・Blender を切り替える際、アイドル状態の ComfyUI に `POST /free` を送信し、`nvidia-smi` で解放を確認してから次処理へ移ります。
- `--no-local-gpu` / `REELFORGE_DISABLE_LOCAL_GPU=1` および `CUDA_VISIBLE_DEVICES` を厳格に尊重し、実行中キューを強制中断しません。

### 2. オープンソース精鋭アルゴリズム統合による 5 大自動編集（完全オフライン CPU）
- **同梱 MIT YuNet ONNX ＋ アクティブ話者リフレーム**：OpenCV 4 / 5 両対応（メモリバッファ読込で日本語パスにも対応）。解析的臨界減衰スプリング平滑化、口元 ROI によるアクティブ話者追跡、2 人話者の自動分割画面（`reelforge reframe --layout single|auto|split`）を実装。
- **音声帯域アダプティブ無音カット**：300〜3400 Hz チャネル別 FFT による二峰性ノイズフロア推定（`[-50, -28] dBFS` クランプ）、非対称 80/120 ms パディング、任意でローカル Silero-VAD ONNX（`--vad silero`）に対応。
- **3 階層・単語非分割ハイライト抽出**：単語の途中で絶対に切らず、オプションの `--llm` でローカル LLM を独立第 2 段階スコアラーとして利用可能。
- **ストリーミング HSV+Luma シーン検出 ＆ ピーク対ビート同期**：50 MB 未満の低メモリで単フレームフラッシュを除外、4 拍ダウンビート／ドロップを検出し、トランジションハンドルと同一ソース非重複を守ったままカット内アクションピークを拍へ揃えます（`align_peaks_to_beats`）。
- **0 フレーム・リップシンク維持 B-Roll 挿入**：`reelforge broll` は元の音声トラックを一切切らず、`resumed_trim` を挿入フレーム数ぶん厳密に補正してリップシンクを維持します。

### 3. クロスハードウェア初期化・3 行 Python SDK・AI Harness 安全設定

```bash
reelforge init --out ~/.reelforge/profile.json
reelforge harness setup --root ./out --targets claude,codex,cursor,antigravity,pi
reelforge studio --root out
```

```python
from reelforge import Studio

studio = Studio.auto("out")
report = studio.autocut("talk.mp4", count=3, seconds=30, vertical=True, layout="auto")
```

- `reelforge init` が CPU 専用・Apple Silicon・単一/複数 GPU・クラウド構成を自動判別します。
- `reelforge harness setup` はデフォルト dry-run（`--apply` 時のみ適用）、必須サンドボックス `--root`、`0o600` アトミックバックアップを備え、Claude Code / Codex / Cursor / Antigravity / Pi を安全に構成します。
- ローカル Studio Web UI（`127.0.0.1` 限定）に `/api/vram`、`/api/autocut`、`/api/workflows` を追加しました。

## 対応バックエンドと 6 プラットフォーム公開パッケージ

| カテゴリ | バックエンド | 特徴 |
|---|---|---|
| クラウド | Flow, Colab, fal.ai, SwarmUI, HttpJob, ComfyUI Remote | 統一 `JobSpec`、`--max-usd` 予算ロック、台帳による二重課金防止 |
| ローカル GPU | ComfyUI Local, Custom Workflow, Diffusers, Blender GPU, Local LLM | 動的 VRAM 解放、`--no-local-gpu` 完全隔離 |
| ローカル CPU | Procedural, Three.js / GLSL, Manim, ScreenComposer | GPU 不要のオフライン決定論レンダリング |

![1 本の動画に対する 6 プラットフォーム事前検査マトリクス](docs/demos/demo_publish_matrix.png)

詳細な仕様と検証記録は [README.md](README.md) および [docs/TESTED.md](docs/TESTED.md) を参照してください。

## ライセンス

MIT。サードパーティ条項は [NOTICE.md](NOTICE.md)、更新履歴は [CHANGELOG.md](CHANGELOG.md) に記載しています。
