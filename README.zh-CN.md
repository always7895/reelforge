[English](README.md) | [繁體中文](README.zh-TW.md) | **简体中文** | [日本語](README.ja.md) | [한국어](README.ko.md) | [Español](README.es.md)

# ReelForge

跨硬件 AI 视频制作与自动剪辑引擎：从企划到经质量硬闸校验、可发布的成片。以下三支演示视频均在纯 CPU 上离线生成并通过全部质量闸门：

| 数据 | 动态文字 | 口播片段 |
|---|---|---|
| ![光点网络上的数字 144](docs/assets/hero_data_shock.gif) | ![外框文字逐词弹出与双语副行](docs/assets/hero_tech_kinetic.gif) | ![双语字幕跟随人声的口播片段](docs/assets/hero_podcast_clip.gif) |
| [报告](docs/assets/hero_data_shock.report.json) | [报告](docs/assets/hero_tech_kinetic.report.json) | [报告](docs/assets/hero_podcast_clip.report.json)，程序合成语音，[CC0](examples/templates/podcast_clip/README.md) |

```bash
reelforge autopilot examples/templates/data_shock/brief.json --out out/data_shock
reelforge autopilot examples/templates/tech_kinetic/brief.json --out out/tech_kinetic
reelforge autopilot examples/templates/podcast_clip/brief.json --out out/podcast_clip
```

![同一批画面的两种剪法：关闭闸门与经 ReelForge 拦截修复对比](docs/assets/gates_off_vs_on.png)

## 安装

直接从 GitHub 标签版本安装 `reelforge`（需要 Python 3.11+ 与 `git`）：

```bash
pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v6.0.0"
pip install "reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v6.0.0"
reelforge doctor
reelforge autopilot --demo --out out/demo
```

ReelForge v3.2.0（原名 FrameCraft）使用全新的 `reelforge` 包名与命令行入口，首次运行会自动保留并迁移 `~/.framecraft` 历史收据与账本，并继续兼容旧版 `FRAMECRAFT_*` 环境变量。所有成片默认停在 `HOLD`（人工复核后才通过 `--approve-publish` 发布），且不承诺播放量（预测字段一律标记 `UNVERIFIED`）。

![从企划到发布包的八个阶段与多引擎架构](docs/demos/demo_pipeline_architecture.png)

## v3.2.0 多风格制作与纯 CPU 2D 动画升级

![七大 ReelForge 核心风格包纯 CPU 确定性渲染展示](docs/assets/styles_showcase.png)

```bash
reelforge styles
reelforge autopilot --demo --style stick_whiteboard --out out/stick_demo
reelforge ideate "How batteries age" --style blockbuster --aspect 16:9 --out out/plan
```

- **7+ 诚实分级 StylePack 与纯 CPU `canvas2d` 引擎**：内置 `blockbuster`、`commercial_ad`、`motion_2d`、`cgi_3d`、`anime_cel`、`stick_whiteboard`、`fresh_pastel`、`storybook_25d`（明示 `native_cpu`／`asset_driven_cpu`／`animatic_preview` 层级），原生 CPU 渲染火柴人白板（8 Hz 线条抖动）、动态漫（速度线／拍二）、2.5D Ken Burns 扫光与 2.39:1 分镜动态脚本。
- **两阶段 T2I->I2V、参考图与多画幅**：`BriefShot.keyframe_engine` 自动先批次生图锁 SHA-256 再交 I2V，`comfy_custom` 支持 `ref_image`/`style_image`，支持 9:16、16:9 与 1:1 安全区与发布预检。
- **多语者同镜配音、Foley/BGM 混音与五项零漏洞风格感知 QA**：支持同镜多语者排程、5 种校准微音效、5 种情绪配乐、5 款新内置 LUT、确定性遮幅、深色墨水极性校验，以及拍二／拍三、`camera="2d_plate"`、稀疏画布动态笔画（仍 100% 拦截死图加字幕）、遮幅有效视窗与 Sobel 边缘防重复聚类。

## v3.0.0 核心升级

### 1. 动态本地显存协调（ComfyUI + 本地 LLM + Blender）
- 单卡工作站在 ComfyUI、本地 GPU LLM、Diffusers 与 Blender 间切换时，自动向本地空闲 ComfyUI 发送 `POST /free` 卸载模型，并通过 `nvidia-smi` 轮询确认显存释放。
- 全程遵守 `--no-local-gpu`、`REELFORGE_DISABLE_LOCAL_GPU=1` 与 `CUDA_VISIBLE_DEVICES`，绝不中断正在运行的 ComfyUI 队列。

### 2. 五大开源精粹自动剪辑引擎（100% 离线纯 CPU）
- **内置 MIT YuNet ONNX + 主动讲者重构图**：同时支持 OpenCV 4 与 5（内存缓冲加载，兼容中文路径）；采用解析临界阻尼二阶弹簧运镜、口部 ROI 主动讲者追踪与镜次级双讲者自动分屏（`reelforge reframe --layout single|auto|split`）。
- **语音频带自适应去静音**：300–3400 Hz 分声道 FFT 双峰噪声底估算（门限夹限 `[-50, -28] dBFS`），80/120 ms 非对称爆破音与尾音保护垫，可选配本地 Silero-VAD ONNX（`--vad silero`）。
- **三层绝不切字高光切分**：严格避免在词语中间截断，支持 `--llm` 启用独立第二阶段本地 LLM 语义评分。
- **流式 HSV+Luma 切点与动作峰值对拍**：峰值内存低于 50 MB 且过滤单帧闪光，自动检测 4 拍重拍与能量 Drop，通过剪内 `trim` 滑动对齐动作峰值（`align_peaks_to_beats`），严格守恒转场 handle 与同源不重叠。
- **零帧口型同步时间轴 B-Roll**：`reelforge broll` 在长口播片段中自动插入 B-Roll 而不切割原音轨，`resumed_trim` 精确跳过覆盖帧数，保持零帧口型同步。

### 3. 跨硬件一键配置、三行 Python SDK 与 AI Harness 接入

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

- `reelforge init` 自动检测纯 CPU、Apple Silicon、单卡或多卡及云端后端。
- `reelforge harness setup` 默认 dry-run（需加 `--apply` 才写入），强制沙盒 `--root`、`0o600` 原子备份，安全支持 Claude Code、Codex、Cursor、Antigravity 与 Pi。
- 本地 Studio Web UI（仅监听 `127.0.0.1`）新增 `/api/vram` 实时显存监控、`/api/autocut` 一键剪辑与 `/api/workflows` 工作流检测。

## 多引擎与六平台发布包

| 引擎类别 | 包含引擎 | 说明 |
|---|---|---|
| 云端 | Flow、Colab、fal.ai、SwarmUI、HttpJob、ComfyUI Remote | 统一 `JobSpec` 规格，严格 `--max-usd` 预算锁与账本幂等 |
| 本地 GPU | ComfyUI Local、Custom Workflow、Diffusers、Blender GPU、Local LLM | 支持动态显存释放与 `--no-local-gpu` 硬隔离 |
| 纯 CPU 程序化 | Procedural、Three.js / GLSL、Manim、ScreenComposer | 零 GPU 离线逐帧确定性渲染 |

![单支成片六平台发布预检矩阵](docs/demos/demo_publish_matrix.png)

完整技术文档、质量闸门与测试证据请参阅 [README.md](README.md) 与 [docs/TESTED.md](docs/TESTED.md)。

## 许可协议

MIT。第三方许可条款见 [NOTICE.md](NOTICE.md)，变更记录见 [CHANGELOG.md](CHANGELOG.md)。
