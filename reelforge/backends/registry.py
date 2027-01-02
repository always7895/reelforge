from __future__ import annotations

import importlib
import importlib.util
import os
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from reelforge import plugins
from reelforge.env import env_get
from reelforge.media import find_tool

Use = Literal['allowed', 'forbidden', 'unknown']
@dataclass(frozen=True)
class Model:
    grid: int
    step: int
    license_id: str = ''
    license_url: str = ''
    commercial_use: Use = 'unknown'
@dataclass(frozen=True)
class ModelLicense:
    id: str
    tier: Literal['L1', 'L2', 'L3']
    commercial_use: Use
    license_id: str
    note: str = ''
MODEL_LICENSES: dict[str, ModelLicense] = {'wan_2_1': ModelLicense('wan_2_1', 'L1', 'allowed', 'Apache-2.0', 'Wan 2.1 official weights'), 'wan_2_2': ModelLicense('wan_2_2', 'L1',
  'allowed', 'Apache-2.0', 'Wan 2.2 official weights'), 'wan22_ti2v_5b': ModelLicense('wan22_ti2v_5b', 'L1', 'allowed', 'Apache-2.0',
  'Wan 2.2 TI2V-5B official weights (fits 16GB Colab T4)'), 'flux_schnell': ModelLicense('flux_schnell', 'L1', 'allowed', 'Apache-2.0', 'FLUX.1-schnell weights'), 'sam2':
  ModelLicense('sam2', 'L1', 'allowed', 'Apache-2.0', 'Segment Anything 2 official weights'), 'birefnet': ModelLicense('birefnet', 'L1', 'allowed', 'MIT',
  'BiRefNet segmentation weights'), 'seedvr2': ModelLicense('seedvr2', 'L1', 'allowed', 'Apache-2.0', 'SeedVR2 video upscaler'), 'practical_rife': ModelLicense('practical_rife',
  'L1', 'allowed', 'MIT', 'Practical-RIFE frame interpolation'), 'realesrgan': ModelLicense('realesrgan', 'L1', 'allowed', 'BSD-3-Clause', 'Real-ESRGAN upscaler'), 'echomimic':
  ModelLicense('echomimic', 'L1', 'allowed', 'Apache-2.0', 'EchoMimic talking-head; requires face consent'), 'infinitetalk': ModelLicense('infinitetalk', 'L1', 'allowed',
  'Apache-2.0', 'InfiniteTalk audio-driven lip-sync; requires face consent'), 'liveportrait_yunet': ModelLicense('liveportrait_yunet', 'L1', 'allowed', 'MIT',
  'LivePortrait with MIT YuNet/MediaPipe detector; requires face consent'), 'ace_step_1_5': ModelLicense('ace_step_1_5', 'L1', 'allowed', 'MIT',
  'ACE-Step 1.5 commercial-safe music generation'), 'diffrhythm_2': ModelLicense('diffrhythm_2', 'L1', 'allowed', 'Apache-2.0', 'DiffRhythm 2 music generation'), 'breezyvoice':
  ModelLicense('breezyvoice', 'L1', 'allowed', 'Apache-2.0', 'BreezyVoice-ONNX Mandarin TTS'), 'kokoro_82m': ModelLicense('kokoro_82m', 'L1', 'allowed', 'Apache-2.0',
  'Kokoro-82M TTS weights'), 'qwen3_tts': ModelLicense('qwen3_tts', 'L1', 'allowed', 'Apache-2.0',
  'Qwen3-TTS Apache-2.0; voice_design L1 commercial-safe, clone requires consent_record' 'ed=True'), 'talker_t2av': ModelLicense('talker_t2av', 'L1', 'allowed', 'Apache-2.0',
  'Talker-T2AV Apache-2.0 commercial-safe video-to-audio Foley'), 'vace': ModelLicense('vace', 'L1', 'allowed', 'Apache-2.0',
  'VACE unified video editing framework (Apache-2.0); inherit base weight license via c' 'ombined()'), 'framepack': ModelLicense('framepack', 'L1', 'allowed', 'Apache-2.0',
  'FramePack O(1)-VRAM long-shot framework (Apache-2.0); inherit base weight license vi' 'a combined()'), 'wan_animate': ModelLicense('wan_animate', 'L1', 'allowed', 'Apache-2.0',
  'Wan-Animate character replacement (Apache-2.0); requires explicit face consent_recor' 'ded=True'), 'wan_s2v': ModelLicense('wan_s2v', 'L1', 'allowed', 'Apache-2.0',
  'Wan-S2V speech-to-video (Apache-2.0); requires explicit face/voice consent_recorded=True'), 'lightx2v_wan22_4step': ModelLicense('lightx2v_wan22_4step', 'L1', 'allowed',
  'Apache-2.0', 'LightX2V 4/8-step CFG-free distilled Wan 2.2'), 'qwen_image_2_1': ModelLicense('qwen_image_2_1', 'L1', 'allowed', 'Apache-2.0',
  'Qwen-Image 2.1 commercial-safe T2I keyframe generator'), 'longcat_avatar_1_5': ModelLicense('longcat_avatar_1_5', 'L1', 'allowed', 'Apache-2.0',
  'LongCat-Avatar 1.5 talking-portrait; requires consent_recorded=True'), 'seedvr2_int8': ModelLicense('seedvr2_int8', 'L1', 'allowed', 'Apache-2.0',
  'SeedVR2 Int8 quantized upscaler (T4 SM75 overflow-safe)'), 'seedvr2_bf16': ModelLicense('seedvr2_bf16', 'L1', 'allowed', 'Apache-2.0',
  'SeedVR2 native BF16 upscaler (L4/A100/H100)'), 'diffsynth_studio': ModelLicense('diffsynth_studio', 'L1', 'allowed', 'Apache-2.0',
  'DiffSynth-Studio NF4/INT8/FP8 offload engine'), 'painter_i2v_advanced': ModelLicense('painter_i2v_advanced', 'L1', 'allowed', 'MIT', 'PainterI2VAdvanced conditioning node'),
  'sam3': ModelLicense('sam3', 'L2', 'unknown', 'Meta-SAM-License', 'Meta custom SAM 3 license; verify commercial terms or use L1 sam2 + birefnet'), 'ltx_video': ModelLicense(
  'ltx_video', 'L2', 'unknown', 'LTX-Community', 'Commercial allowed under $10M annual revenue cap'), 'ltx_2': ModelLicense('ltx_2', 'L2', 'unknown', 'LTX-2-Community',
  'LTX-2 / LTX-2.5 synced AV + Retake; commercial allowed under $10M annual revenue cap'), 'ltx_2_5': ModelLicense('ltx_2_5', 'L2', 'unknown', 'LTX-2-Community',
  'LTX-2.5 native 24/25fps AV + Retake; commercial allowed under $10M annual revenue cap'), 'minimax_h3': ModelLicense('minimax_h3', 'L2', 'unknown', 'MiniMax-Commercial-Terms',
  'MiniMax Hailuo H3 API/weights; verify paid commercial subscription tier'), 'magi_2': ModelLicense('magi_2', 'L2', 'unknown', 'SandAI-MAGI-Terms',
  'MAGI-2 autoregressive chunked video; verify commercial tier'), 'moss_tts_builtin': ModelLicense('moss_tts_builtin', 'L2', 'unknown', 'Apache-2.0-code/voice-rights',
  'MOSS-TTS built-in voices require commercial license & consent verification'), 'stable_audio_open_small': ModelLicense('stable_audio_open_small', 'L2', 'unknown',
  'Stability-Community', 'Commercial allowed under $1M annual revenue cap'), 'hunyuan_foley': ModelLicense('hunyuan_foley', 'L2', 'unknown', 'Tencent-Hunyuan-Community',
  'Regional commercial exclusions apply (EU/UK/KR)'), 'demucs_htdemucs': ModelLicense('demucs_htdemucs', 'L2', 'unknown', 'MIT-code/MUSDB18-HQ-weights',
  'Code is MIT; pretrained htdemucs weights trained on non-commercial MUSDB18-HQ'), 'chatterbox': ModelLicense('chatterbox', 'L2', 'unknown', 'MIT',
  'Verify voice reference consent before commercial use'), 'suno_pro': ModelLicense('suno_pro', 'L2', 'unknown', 'Suno-Pro-Premier',
  'Owner must hold active Pro/Premier subscription during generation and declare in Bri' 'ef.assets'), 'udio_pro': ModelLicense('udio_pro', 'L2', 'unknown', 'Udio-Standard-Pro',
  'Owner must hold active Udio paid subscription during generation and declare in Brief' '.assets'), 'matanyone': ModelLicense('matanyone', 'L3', 'forbidden', 'S-Lab-1.0',
  'NTU S-Lab License 1.0 is strictly non-commercial; use sam2 + birefnet for commercial' ' projects'), 'matanyone2': ModelLicense('matanyone2', 'L3', 'forbidden', 'S-Lab-1.0',
  'NTU S-Lab License 1.0 is strictly non-commercial; use sam2 + birefnet for commercial' ' projects'), 'mmaudio': ModelLicense('mmaudio', 'L3', 'forbidden',
  'CC-BY-NC-4.0-weights', 'Code is MIT but official MMAudio weights are CC BY-NC 4.0 (non-commercial)'), 'tangoflux': ModelLicense('tangoflux', 'L3', 'forbidden',
  'CC-BY-NC-SA-4.0', 'Trained on WavCaps non-commercial subset'), 'flux_dev': ModelLicense('flux_dev', 'L3', 'forbidden', 'FLUX.1-dev-NC',
  'Non-commercial weights; use flux_schnell for commercial projects'), 'liveportrait_insightface': ModelLicense('liveportrait_insightface', 'L3', 'forbidden', 'InsightFace-NC',
  'Bundled InsightFace buffalo_l detector is non-commercial; switch detector to yunet o' 'r mediapipe'), 'f5_tts': ModelLicense('f5_tts', 'L3', 'forbidden',
  'CC-BY-NC-4.0-weights', 'Default F5-TTS pretrained weights are CC BY-NC 4.0'), 'suno_free': ModelLicense('suno_free', 'L3', 'forbidden', 'Suno-Basic-Free',
  'Suno Basic/Free outputs are strictly non-commercial'), 'udio_free': ModelLicense('udio_free', 'L3', 'forbidden', 'Udio-Free',
  'Udio Free tier outputs are strictly non-commercial'), 'omni2sound': ModelLicense('omni2sound', 'L3', 'forbidden', 'CC-BY-NC-4.0',
  'Omni2Sound weights are CC BY-NC 4.0 (strictly non-commercial); use talker_t2av for c' 'ommercial V2A')}
_MODEL_SEP_RX = re.compile('[\\s.\\-]+')
_MODEL_LICENSE_COMPACT: dict[str, ModelLicense] = {k.replace('_', ''): v for k, v in MODEL_LICENSES.items()}
def normalize_model_key(name: str) -> str:
    return _MODEL_SEP_RX.sub('_', name.strip().lower()).strip('_')
def model_license(name: str) -> ModelLicense:
    key = normalize_model_key(name)
    if key in MODEL_LICENSES:
        return MODEL_LICENSES[key]
    if (compact := key.replace('_', '')) in _MODEL_LICENSE_COMPACT:
        return _MODEL_LICENSE_COMPACT[compact]
    return ModelLicense(key or 'unknown', 'L2', 'unknown', '', 'Model license not in built-in registry; verify model card')
def liveportrait_license(detector: str='yunet') -> ModelLicense:
    return ((det := detector.strip().lower()), MODEL_LICENSES['liveportrait_yunet'] if det in ('yunet', 'mediapipe') else MODEL_LICENSES['liveportrait_insightface'])[-1]
_WAN, _WAN_5B = (Model(16, 4, 'Apache-2.0', 'https://huggingface.co/Wan-AI', 'allowed'), Model(16, 4, 'Apache-2.0', 'https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B', 'allowed'))
_DIFFUSERS, _COMFY = ({'wan': _WAN, 'ltx': Model(32, 8), 'cogvideox': Model(16, 4), 'hunyuan': Model(16, 4)}, {'wan': _WAN, 'wan22_ti2v_5b': _WAN_5B, 'ltx': Model(32, 8), 'ltx_2':
  Model(32, 8, 'LTX-2-Community', 'https://huggingface.co/Lightricks', 'unknown'), 'vace': Model(16, 4, 'Apache-2.0', 'https://huggingface.co/ali-vilab/VACE', 'allowed'),
  'framepack': Model(16, 4, 'Apache-2.0', 'https://huggingface.co/lllyasviel/FramePackI2V_HY', 'unknown'), 'cogvideox': Model(16, 4)})
@dataclass(frozen=True)
class Backend:
    module: str
    cls: str | type
    runs: str
    needs: str
    lane: str = ''
    estimate_s: int = 60
    free: bool = False
    fps: tuple[int, ...] = ()
    models: dict[str, Model] = field(default_factory=dict)
    commercial_use: Use = 'unknown'
BACKENDS: dict[str, Backend] = {'flow': Backend('flow', 'FlowBackend', 'cloud', 'your own FlowTransport, from Python', estimate_s=180, fps=(24,)), 'colab': Backend('colab',
  'ColabBackend', 'cloud', 'a Google account', estimate_s=1200, models={'wan': _WAN, 'wan22_ti2v_5b': _WAN_5B}, commercial_use='allowed'), 'fal_video': Backend('fal_video',
  'FalVideoBackend', 'cloud', 'FAL_KEY, and --max-usd', estimate_s=240), 'swarmui': Backend('swarmui', 'SwarmUIBackend', 'cloud or local', 'REELFORGE_SWARMUI_URL', estimate_s=300)
  , 'http_job': Backend('http_job', 'HttpJobBackend', 'cloud', 'REELFORGE_HTTP_JOB_SUBMIT_URL, and --max-usd', estimate_s=240), 'comfy_remote': Backend('comfy_remote',
  'ComfyRemoteBackend', 'cloud', 'REELFORGE_COMFY_URL', estimate_s=420, models=_COMFY), 'lightx2v': Backend('sota_2027_router', 'LightX2VBackend', 'cloud',
  'REELFORGE_LIGHTX2V_URL', estimate_s=120, models={'wan': _WAN, 'wan22_ti2v_5b': _WAN_5B}, commercial_use='allowed'), 'diffsynth': Backend('sota_2027_router', 'DiffSynthBackend',
  'cloud', 'REELFORGE_DIFFSYNTH_URL', estimate_s=180, models=_DIFFUSERS, commercial_use='allowed'), 'comfy_local': Backend('comfy_local', 'ComfyLocalBackend', 'local',
  'a running ComfyUI', 'local_gpu', 600, models=_COMFY), 'custom': Backend('comfy_custom', 'ComfyCustomBackend', 'cloud or local',
  'REELFORGE_COMFY_URL or a running ComfyUI, and an exported workflow', 'local_gpu', 600), 'diffusers_local': Backend('diffusers_local', 'DiffusersLocalBackend', 'local',
  'torch and diffusers', 'local_gpu', 900, models=_DIFFUSERS), 'blender_local': Backend('blender_local', 'BlenderLocalBackend', 'local', 'Blender', 'local', 1800,
  commercial_use='allowed'), 'threejs': Backend('threejs_fx', 'ThreeJsBackend', 'local CPU', 'playwright and ffmpeg', free=True, commercial_use='allowed'), 'manim': Backend(
  'manim_fx', 'ManimBackend', 'local CPU', 'manim', 'local', 45, free=True, commercial_use='allowed'), 'procedural': Backend('procedural', 'ProceduralBackend', 'local CPU',
  'nothing beyond ffmpeg', 'local', 5, free=True, commercial_use='allowed'), 'canvas2d': Backend('canvas2d', 'Canvas2DBackend', 'local CPU', 'nothing beyond ffmpeg', 'local', 8,
  free=True, commercial_use='allowed')}
SOURCE, _DISABLE_LOCAL_GPU = ('source', False)
def set_disable_local_gpu(flag: bool) -> None:
    global _DISABLE_LOCAL_GPU
    _DISABLE_LOCAL_GPU = bool(flag)
    if flag:
        os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
def resolve_backend(task_type: str='i2v', **kwargs):
    from reelforge.backends.sota_2027_router import route_sota_2027
    return route_sota_2027(task_type, **kwargs)
def local_gpu_disabled() -> bool:
    return ((env := (env_get('DISABLE_LOCAL_GPU', '') or '').strip().lower()), _DISABLE_LOCAL_GPU or env in ('1', 'true', 'yes', 'on'))[-1]
def uses_local_gpu(name: str) -> bool:
    if name in ('comfy_local', 'diffusers_local'):
        return True
    if name == 'custom':
        from reelforge.net_guard import is_local
        return ((url := (env_get('COMFY_URL') or env_get('COMFY_LOCAL_URL') or 'http://127.0.0.1:8188').strip()), is_local(url))[-1]
    if name in ('swarmui', 'lightx2v', 'diffsynth'):
        from reelforge.net_guard import is_local
        return ((key := {'swarmui': 'SWARMUI_URL', 'lightx2v': 'LIGHTX2V_URL', 'diffsynth': 'DIFFSYNTH_URL'}[name]), (sw := (env_get(key, '') or '').strip()), bool(sw) and
          is_local(sw))[-1]
    return False
def route_candidates(kind: str, *, engines: dict[str, tuple[str, ...]] | None=None, disable_local_gpu: bool | None=None) -> dict:
    _ = ((default_order := {'fx': ('procedural', 'threejs', 'manim'), 'scene3d': ('blender_local', 'colab'), 'video': ('comfy_remote', 'swarmui', 'colab', 'flow',
      'diffusers_local', 'comfy_local')}), (table := (engines or default_order)))
    if kind not in table:
        raise ValueError(f"unknown shot kind {kind!r}; choose {', '.join(table)}")
    locked, (candidates, skipped), chosen = (local_gpu_disabled() if disable_local_gpu is None else bool(disable_local_gpu), ([], {}), None)
    for name in table[kind]:
        info = BACKENDS[name]
        if locked and info.lane == 'local_gpu':
            skipped[name] = 'local GPU disabled (REELFORGE_DISABLE_LOCAL_GPU / --no-local-gpu)'
            continue
        if locked and name == 'swarmui':
            from reelforge.net_guard import is_local
            sw_url = os.environ.get('REELFORGE_SWARMUI_URL', '').strip()
            if sw_url and is_local(sw_url):
                skipped[name] = 'SwarmUI points to local loopback while local GPU is disabled (REELFORGE_DISABLE_LOCAL_GPU / --no-local-gpu)'
                continue
        _ = ((state := ready(name)), candidates.append({'backend': name, 'lane': info.lane or name, 'runs': info.runs, 'ready': state}))
        if chosen is None and state is not False:
            chosen = {'backend': name, 'lane': info.lane or name, 'runs': info.runs, 'ready': state}
    return {'kind': kind, 'local_gpu_locked': locked, 'selected': chosen, 'candidates': candidates, 'skipped': skipped}
def known(name: str, *extra: str) -> str:
    plugins.load()
    if name not in BACKENDS and name not in extra:
        raise ValueError(f"unknown engine {name}; choose {', '.join([*extra, *BACKENDS])}")
    return name
def known_model(backend: str, name: str) -> str:
    if name not in BACKENDS[backend].models:
        raise ValueError(f"unknown engine {name} for {backend}; choose {', '.join(BACKENDS[backend].models)}")
    return name
def model(backend: str, params: dict) -> Model | None:
    return ((models := BACKENDS[backend].models), models.get(params.get('engine', next(iter(models), ''))))[-1]
def native(backend: str, kind: str, params: dict, frames: int, fps: int) -> tuple[int, int]:
    return ((rates := BACKENDS[backend].fps), (rate := (fps if not rates or fps in rates else min(rates, key=lambda r: abs(r - fps)))), (need := (-(-frames * rate // fps))), (
      family := (model(backend, params) if kind == 'video' else None)), (own := (params.get('frame_step') if kind == 'video' else None)), (step := (family.step if family else
      own if type(own) is int and own > 0 else 1)), ((need + step - 2) // step * step + 1 if step > 1 else need, rate))[-1]
def native_size(backend: str, kind: str, params: dict, width: int, height: int) -> tuple[int, int]:
    _ = ((family := (model(backend, params) if kind == 'video' else None)), (own := params.get('grid')))
    return ((grid := (family.grid if family else own if type(own) is int and own > 0 else 16 if kind == 'image' and backend in ('comfy_remote', 'comfy_local', 'diffusers_local')
      else 1)), (width, height) if grid <= 1 else (max(grid, width // grid * grid), max(grid, height // grid * grid)))[-1]
def ready(name: str) -> bool | None:
    if local_gpu_disabled() and uses_local_gpu(name):
        return False
    module = {'threejs': 'playwright', 'manim': 'manim', 'diffusers_local': 'diffusers'}.get(name)
    if module:
        return importlib.util.find_spec(module) is not None
    if name in ('procedural', 'canvas2d'):
        return find_tool('ffmpeg') is not None
    if name == 'blender_local':
        return bool(os.environ.get('REELFORGE_BLENDER') or shutil.which('blender'))
    if name in ('swarmui', 'lightx2v', 'diffsynth'):
        from reelforge.net_guard import is_local
        return ((env_key := {'swarmui': 'REELFORGE_SWARMUI_URL', 'lightx2v': 'REELFORGE_LIGHTX2V_URL', 'diffsynth': 'REELFORGE_DIFFSYNTH_URL'}[name]), (url := os.environ.get(
          env_key, '').strip()), False if not url else not local_gpu_disabled() if is_local(url) else url.startswith('https://'))[-1]
    if name == 'http_job':
        return ((url := os.environ.get('REELFORGE_HTTP_JOB_SUBMIT_URL', '').strip()), bool(url) and url.startswith('https://'))[-1]
    return ((env := {'comfy_remote': 'REELFORGE_COMFY_URL', 'fal_video': 'FAL_KEY'}.get(name)), bool(os.environ.get(env)) if env else None)[-1]
def backend(name: str, out: Path, paid: dict | None=None):
    _ = (known(name), (cls := BACKENDS[name].cls))
    cls = getattr(importlib.import_module(f'reelforge.backends.{BACKENDS[name].module}'), cls) if isinstance(cls, str) else cls
    if name == 'flow':
        from reelforge.backends.flow import FlowGate
        return cls(FlowGate(out / 'flow_state.json'))
    if name == 'fal_video':
        return cls(out, **paid or {})
    if name == 'http_job':
        return cls(out, max_usd=(paid or {}).get('max_usd', 0))
    return cls(out, force_resend=(paid or {}).get('force_resend', ())) if name in ('comfy_remote', 'comfy_local', 'custom') else cls(out)
