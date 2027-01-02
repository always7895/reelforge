# Notices

The code in this repository is MIT licensed. The items below keep their own terms.

## Bundled

| Item | Version | License | Location |
|---|---|---|---|
| three.js | 0.187.0 | MIT | `reelforge/backends/web_renderer/vendor/three.module.min.js` |
| three.js GLTFLoader | 0.187.0 | MIT | `reelforge/backends/web_renderer/vendor/GLTFLoader.min.js` |
| OpenCV Zoo YuNet (`face_detection_yunet_2023mar.onnx`) | 2023mar | MIT | `reelforge/clip/models/face_detection_yunet_2023mar.onnx` |

YuNet ONNX comes from `opencv/opencv_zoo` (`models/face_detection_yunet/face_detection_yunet_2023mar.onnx`, MIT License).
SHA-256: `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`.

The file is the npm package `three@0.187.0` (`build/three.module.js`) minified with
`esbuild@0.25.0 --bundle --minify --format=esm --legal-comments=inline`.
SHA-256: `5c67c718f2a168c43396e4b74de40eca3cc9cf880472eab3c934d4c3b1651cad`

GLTFLoader is `examples/jsm/loaders/GLTFLoader.js` of the same package, bundled the same way with `three` external; the import path was
then changed to `./three.module.min.js`. SHA-256: `7be663bd721b89e8fc0f74e731bcbc7d4d76b8b2a5edd592986fc79600481305`

In the repository only, not in the package: `tests/fixtures/mcp_2026_07_28.schema.json` is a part of the official schema of the Model Context Protocol,
revision 2026-07-28 (`schema/2026-07-28/schema.json` of `modelcontextprotocol/modelcontextprotocol`, commit `2bbace557bbf2cb5d03d6f9b48905415cd7607b0`).
Apache-2.0, with older parts under MIT. Changed: only the definitions that the tests use, without descriptions.

## Remotion: check your license before commercial use

`reelforge/backends/web_renderer/remotion_template/` is our own MIT code, but it runs on Remotion, which is **not** MIT and is not bundled.
Individuals and small teams can use Remotion free of charge; larger companies need a paid company license. The limits can change, so read
https://www.remotion.dev/license before you render commercial work. The Three.js and Manim backends do not use Remotion.

Remotion 不是 MIT 授權，也不隨本庫散布。個人與小型團隊可免費使用，超過規模門檻的公司須購買授權。商用前請先讀上方官方條款。

## Used but not bundled

| Item | Used by | Terms to check |
|---|---|---|
| Kokoro-82M, `kokoro` | optional voice, `reelforge/audio/tts.py` | Apache-2.0 weights and library. Its text tools may use espeak-ng, GPL-3.0. Runs as a separate program in its own environment |
| BreezyVoice, ONNX files of `gnehs/BreezyVoice-ONNX` | optional voice, `reelforge voice install` | See [Voices](#voices-and-speech-models). Downloaded after you agree; runs in its own environment with onnxruntime, MIT |
| Whisper small and Breeze-ASR-25, CTranslate2 files | optional, `reelforge transcribe` | See [Voices](#voices-and-speech-models). Downloaded after you agree |
| faster-whisper | optional word times, `reelforge/audio/asr.py` | MIT; the model you load has its own licence |
| Blender | `blender_3d_studio.ipynb`, `blender_local.py` | GPL. Your renders are yours |
| ComfyUI | `comfyui_cloud_start_end.ipynb`, `comfy_remote.py`, `comfy_local.py`, `comfy_custom.py` | GPL-3.0. Runs as a separate program |
| ComfyUI-CogVideoXWrapper | optional, engine `cogvideox` | Apache-2.0 |
| Manim Community | `manim_fx.py`, `manim_scenes.py` | MIT |
| Diffusers, Transformers | `diffusers_local.py` | Apache-2.0 |
| Wan 2.1 / 2.2 and FLUX.1 schnell weights | ComfyUI, Diffusers | Apache-2.0 at the source; read the model card |
| LTX-Video, HunyuanVideo, CogVideoX-5b weights | ComfyUI, Diffusers | Their own model licenses, some with regional or commercial limits; read the model card |
| llama.cpp, Ollama, vLLM | `local_llm_router.py` | Their own licenses, plus the license of the model you load |
| Pexels, Pixabay | `reelforge/sources/stock.py` | Their API terms and content licences. People, brands and property in the footage are not cleared; credit the creator when you can |
| FFmpeg, Chromium, Playwright | rendering and QA | Their own licenses |
| Flite (CMU), voice `slt` | made the three recordings in `examples/templates/podcast_clip/`; not part of the package | Its own permissive licence. The recordings are CC0-1.0 |
| Debian packages of FFmpeg | an image you build from `Dockerfile` | Their own licences, GPL for FFmpeg builds with libx264. ReelForge starts it as a separate program |
| imageio-ffmpeg | optional extra `ffmpeg` | BSD-2-Clause; its wheel carries an FFmpeg binary under FFmpeg's own licence, GPL for builds with libx264 |
| YouTube, TikTok, Instagram, X, Bilibili, Xiaohongshu, Douyin | `reelforge/publish/` | The terms, API policies and AI disclosure rules of each platform. Some APIs need an app review or are paid |
| Google Flow, Google Colab | adapters | Google's terms of service. Unattended automation may be restricted |

## Voices and speech models

No model and no recording of a person is in this repository. These files are; all are output of a program:

| File | Made from | Licence |
|---|---|---|
| `reelforge/audio/voices/female_tw.npz`, in the package | A derived synthetic voice. BreezyVoice spoke with its supplied voice `female_zh`, a take of that became the new prompt, and the speaker vector was moved by the difference between the means of about 300 Taiwan and 300 Mainland speakers of Common Voice. It is nobody's voice. Steps: `tools/voice_make.py` | Apache-2.0, `LICENSE.txt` next to it |
| `docs/voice/female_tw.ogg`, `female_tw_new_sentences.ogg` | BreezyVoice with `female_tw` | Apache-2.0, like the model and the voice |
| `docs/voice/female_zh.ogg`, `male_zh.ogg` | BreezyVoice with the two voices supplied in `gnehs/BreezyVoice-ONNX` | Apache-2.0, like the model and the voices |
| `examples/templates/podcast_clip/voice_1.flac` to `voice_3.flac` | Flite, see above | CC0-1.0 |

Where the models and data come from. "Licence file" is the text that was read at the source on 2026-12-24; "card only" means that the source names a licence but holds no such file.

| Item | Source and who converted it | Licence | Read at |
|---|---|---|---|
| BreezyVoice | MediaTek Research | Apache-2.0 | Licence file of `mtkresearch/BreezyVoice` |
| BreezyVoice as ONNX, voices `female_zh` and `male_zh` | Converted by `gnehs` (`gnehs/BreezyVoice-ONNX`), changed and quantized. The voices were made with Qwen3-TTS voice design and are no recordings, says the model card | Apache-2.0 | Card only for the conversion; the licence files of BreezyVoice and Qwen3-TTS, which it comes from, were checked |
| Qwen3-TTS | Alibaba Cloud (`QwenLM/Qwen3-TTS`). Optional L1 `qwen3_tts` adapter (clone mode requires `consent_recorded=True`) | Apache-2.0 | Licence file of `QwenLM/Qwen3-TTS` |
| `reelforge/audio/breezy_runner.py` | Follows the example in `gnehs/BreezyVoice-ONNX`, rewritten for numpy | Apache-2.0 for the example | Card only |
| Whisper small | OpenAI, converted to CTranslate2 by SYSTRAN (`Systran/faster-whisper-small`) | MIT | Licence file of `openai/whisper`; conversion: card only |
| Breeze-ASR-25 | MediaTek Research, converted to CTranslate2 int8 by a third party (`phate334/Breeze-ASR-25-int8-CT2`) | Apache-2.0 | Licence files of both |

Used for measuring only; nothing of these is in the repository except numbers in `docs/voice/evaluation.json`:

| Item | Source | Licence | Read at |
|---|---|---|---|
| chinese-hubert-base | `TencentGameMate/chinese-hubert-base` | MIT | Card only |
| Accent Detective | `JacobLinCool/accent-detective` | MIT | Licence file |
| Kokoro 82M v1.1 Chinese | `hexgrad/Kokoro-82M-v1.1-zh` | Apache-2.0 | Licence file of `hexgrad/kokoro`; weights: card only |
| MeloTTS Chinese | MyShell.ai, `myshell-ai/MeloTTS-Chinese` | MIT | Licence file of `myshell-ai/MeloTTS`; weights: card only |
| Common Voice zh-TW 25, zh-CN 22 | Mozilla | CC0-1.0 | Dataset pages of Mozilla Data Collective |
| LibriSpeech dev-clean | OpenSLR 12 | CC BY 4.0 | Page of the data set |

## Ideas

Written from scratch. No code was copied from the projects that inspired the design:

- Remotion and Motion Canvas: a frame is a function of time
- promptfoo and Inspect AI: declarative evaluation with test cases
- ffmpeg-quality-metrics: per-frame quality metrics
- papermill: a tagged parameter cell in a notebook
- Anthropic Agent Skills: the `SKILL.md` layout
- `heydamir/unslop` (CC BY 4.0) and `Nutlope/hallmark` (MIT): conceptual inspiration for systematic anti-AI-slop aesthetic checks and cross-project template diversity (implemented 100% Clean-Room in Python/OpenCV)
- `lemomo-ai/lemo-opuscar` (MIT), `Vincentwei1021/video-shotcraft` (Apache-2.0), `LottieFiles/motion-design-skill` (MIT), `motiondivision/motion` (MIT), `xikhar/papercraft` (MIT), `sparkjsdev/spark` (MIT), `ahujasid/mcp-for-blender` (MIT), `heygen-com/hyperframes` (Apache-2.0), and `digitalsamba/agent-video-toolkit` (MIT): Clean-Room architectural inspiration for composable style grammars, damped-spring motion physics, structured shot recipes, deterministic HTML-to-Video, and loopback Blender MCP workflows (zero GPL, AGPL, or PolyForm-Noncommercial code copied)

Product names belong to their owners. This project is not affiliated with or endorsed by any of them.
