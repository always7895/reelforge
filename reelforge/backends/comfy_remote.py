'ComfyUI on this machine (default http://127.0.0.1:8188, or REELFORGE_COMFY_LOCAL_URL). Same jobs and workflows as comfy_remote.'
from __future__ import annotations

import argparse
import base64
import http.client
import json
import math
import os
import re
import socket
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator, model_validator

from reelforge import vram
from reelforge.backends.base import BackendError, JobSpec, RenderBackend, RenderResult, SourceRef, Strict
from reelforge.backends.registry import known_model, local_gpu_disabled, model
from reelforge.cinema import CameraGrammar, compile_camera_prompt
from reelforge.env import env_get
from reelforge.media import Encoder, atomic_write_json, conform, probe, read_image, sha256_file, sha256_json, write_image
from reelforge.net_guard import NoRedirect as _NoRedirect
from reelforge.net_guard import SafeHTTPHandler, SafeHTTPSHandler, build_safe_opener, is_local

_WAN22, _WAN21 = ('Comfy-Org/Wan_2.2_ComfyUI_Repackaged', 'Comfy-Org/Wan_2.1_ComfyUI_repackaged')
_REV = {_WAN22: '5df3a4a3ed0628002308022198249dbbbd045d09', _WAN21: 'ddc3310a3aea914622253a6ef0f14b114ef62f3d', 'Comfy-Org/flux1-schnell':
  'd31e04067066d92c55ece2b01748dcc337725d7a'}
def _model(repo: str, path: str, folder: str, sha256: str) -> dict:
    return {'repo': repo, 'revision': _REV[repo], 'path': path, 'folder': folder, 'sha256': sha256}
VIDEO_MODELS = [_model(_WAN22, 'split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors', 'diffusion_models',
  '6122e79d55e0f235698d11d657f3b196c5273c830da00b2b013c5a048d5e6a42'), _model(_WAN22, 'split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors',
  'diffusion_models', '5471a457b6ac404202a5fbe6c11595a3d5641fc766b00f38763f72303fffc21e'), _model(_WAN21, 'split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors',
  'text_encoders', 'c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68'), _model(_WAN21, 'split_files/vae/wan_2.1_vae.safetensors', 'vae',
  '2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b')]
WAN22_TI2V_5B_MODELS, IMAGE_MODELS, _OPTIONAL_FRAME_ENGINES = ([_model(_WAN22, 'split_files/diffusion_models/wan2.2_ti2v_5B_fp16.safetensors', 'diffusion_models', ''), _model(
  _WAN21, 'split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors', 'text_encoders', 'c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68'), _model(_WAN22,
  'split_files/vae/wan2.2_vae.safetensors', 'vae', '')], [_model('Comfy-Org/flux1-schnell', 'flux1-schnell-fp8.safetensors', 'checkpoints',
  'ead426278b49030e9da5df862994f25ce94ab2ee4df38b556ddddb3db093bf72')], frozenset({'wan22_ti2v_5b', 'ltx_2', 'vace'}))
_TRAJ_VECTORS: dict[str, tuple[float, float, float, float, int]] = {'static': (0.0, 0.0, 0.0, 0.0, 24), 'dolly_in': (0.0, 0.0, 0.6, 0.0, 84), 'dolly_out': (0.0, 0.0, -0.6, 0.0,
  84), 'truck_left': (-0.6, 0.0, 0.0, 0.0, 96), 'truck_right': (0.6, 0.0, 0.0, 0.0, 96), 'orbit': (0.5, 0.0, 0.15, 0.0, 118), 'crane_up': (0.0, 0.6, 0.15, 0.0, 108), 'handheld': (
  0.15, 0.1, 0.1, 3.0, 128), 'rack_focus': (0.0, 0.0, 0.2, 0.0, 64), 'whip_pan': (1.0, 0.0, 0.0, 0.0, 200)}
_ANGLE_OFFSETS: dict[str, tuple[float, float]] = {'eye_level': (0.0, 0.0), 'low_angle': (0.2, 0.0), 'high_angle': (-0.2, 0.0), 'dutch_tilt': (0.0, 12.0), 'top_down': (-0.8, 0.0)}
def compile_comfy_camera_conditioning(spec: CameraGrammar, *, shutter_angle_deg: float | None=None) -> dict[str, Any]:
    (pan, tilt, dolly, roll, bucket), (dtilt, droll), fov_deg = (_TRAJ_VECTORS[spec.trajectory], _ANGLE_OFFSETS[spec.angle], round(max(10.0, min(95.0, 2.0 * math.degrees(
      math.atan(24.0 / (2.0 * max(14, spec.focal_mm)))))), 2))
    return {'prompt_clause': compile_camera_prompt(spec), 'shot_size': spec.shot_size, 'angle': spec.angle, 'trajectory': spec.trajectory, 'focal_mm': spec.focal_mm, 'fov_deg':
      fov_deg, 'pan_speed': round(pan, 3), 'tilt_speed': round(max(-1.0, min(1.0, tilt + dtilt)), 3), 'dolly_speed': round(dolly, 3), 'roll_deg': round(roll + droll, 2),
      'motion_bucket': bucket, 'shutter_angle_deg': 180.0 if shutter_angle_deg is None else round(float(shutter_angle_deg), 2)}
class RetakeParams(Strict):
    source_clip: str = Field(min_length=1)
    source_sha256: str = ''
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    prompt: str = ''
    reseed: bool = True
    @model_validator(mode='after')
    def _window(self):
        if self.end_s <= self.start_s:
            raise ValueError(f'retake end_s ({self.end_s}) must exceed start_s ({self.start_s})')
        return self
class ComfyParams(Strict):
    engine: str = 'wan'
    steps: int | None = Field(default=None, ge=2, le=200)
    cfg: float | None = Field(default=None, ge=0, le=30)
    files: dict[str, str] = {}
    camera_prompt: str = ''
    camera_spec: CameraGrammar | None = None
    shutter_angle_deg: float | None = Field(default=None, ge=15.0, le=360.0)
    keep_native_audio: bool = False
    retake: RetakeParams | None = None
    vace_task: Literal['reference', 'inpaint_replace', 'depth', 'pose', 'extension'] = 'reference'
    control_strength: float = Field(default=1.0, ge=0.0, le=2.0)
    context_window: int = Field(default=9, ge=1, le=33)
    @field_validator('engine')
    @classmethod
    def _engine(cls, v):
        return known_model('comfy_remote', v)
def comfy_errors(job: JobSpec) -> list[str]:
    try:
        p = ComfyParams(**job.params)
    except (ValueError, TypeError) as e:
        return [str(e)]
    family = model('comfy_remote', {'engine': p.engine})
    out, (grid, step) = ([], (family.grid, family.step) if job.kind == 'video' else (16, 1))
    _ = (out.append('prompt is empty') if not job.prompt.strip() else None, out.append(f'size {job.width}x{job.height} must be a multiple of {grid}' +
      f", for example {('704x1280' if grid == 32 else '720x1280')}") if job.width % grid or job.height % grid else None)
    if job.kind == 'video':
        _ = (out.append('video needs a start frame') if not job.frames and p.engine not in _OPTIONAL_FRAME_ENGINES else None, out.append(
          f'num_frames {job.num_frames} must be {step}n+1, for example 81') if job.num_frames % step != 1 else None)
        if p.retake is not None:
            if p.engine != 'ltx_2':
                out.append("params.retake requires engine='ltx_2'")
            elif p.retake.start_s >= job.num_frames / job.fps:
                out.append(f'retake start_s ({p.retake.start_s}) exceeds shot duration ({job.num_frames / job.fps:.2f}s)')
    return (out.append(f'files names unknown loader nodes {sorted(bad)}') if not out and p.files and (job.kind in ('video', 'image')) and (bad := (set(p.files) - {k for k, v in
      build_workflow(job).items() if v['class_type'] in LOADERS})) else None, out)[-1]
def input_name(job: JobSpec, slot: str) -> str:
    path, sha = (job.frames.start, job.frames.start_sha256) if slot == 'start' else (job.frames.end, job.frames.end_sha256)
    return f'reelforge_{sha[:16]}{path.suffix.lower()}'
def _ref_upload_name(ref: SourceRef) -> str:
    return ((sha := (ref.sha256 or (sha256_file(ref.path) if ref.path.is_file() else sha256_json(ref.path.name)))), f"reelforge_ref_{sha[:16]}{ref.path.suffix.lower() or '.png'}"
      )[-1]
def build_workflow(job: JobSpec) -> dict:
    _ = ((p := ComfyParams(**job.params)), (builders := {'wan': _wan, 'wan22_ti2v_5b': _wan22_ti2v_5b, 'ltx': _ltx, 'ltx_2': _ltx_2, 'vace': _vace, 'framepack': _framepack,
      'cogvideox': _cogvideox}), (g := (_flux(job, p) if job.kind == 'image' else builders[p.engine](job, p))))
    for node, name in p.files.items():
        if node in g and (key := LOADERS.get(g[node]['class_type'])):
            g[node]['inputs'][key] = name
    return g
LOADERS = {'CheckpointLoaderSimple': 'ckpt_name', 'UNETLoader': 'unet_name', 'CLIPLoader': 'clip_name', 'VAELoader': 'vae_name', 'DownloadAndLoadCogVideoModel': 'model'}
def n(cls: str, **inputs) -> dict:
    return {'class_type': cls, 'inputs': inputs}
def _positive_prompt(job: JobSpec, p: ComfyParams) -> str:
    cam = p.camera_prompt.strip() or (compile_camera_prompt(p.camera_spec) if p.camera_spec is not None else '')
    if not cam:
        return job.prompt
    base = job.prompt.rstrip()
    if not base:
        return cam
    return ((sep := (' ' if base.endswith((',', '.', ';')) else ', ')), f'{base}{sep}{cam}')[-1]
def _attach_camera_cond(g: dict, p: ComfyParams, pos_ref: list) -> list:
    if p.camera_spec is None:
        return pos_ref
    return ((cond := compile_comfy_camera_conditioning(p.camera_spec, shutter_angle_deg=p.shutter_angle_deg)), g.__setitem__('camera_cond', n('CameraControlConditioning',
      positive=pos_ref, **{k: v for k, v in cond.items() if k != 'prompt_clause'})), ['camera_cond', 0])[-1]
def _flux(job: JobSpec, p: ComfyParams) -> dict:
    return {'ckpt': n('CheckpointLoaderSimple', ckpt_name=IMAGE_MODELS[0]['path']), 'pos': n('CLIPTextEncode', clip=['ckpt', 1], text=_positive_prompt(job, p)), 'neg': n(
      'CLIPTextEncode', clip=['ckpt', 1], text=''), 'latent': n('EmptySD3LatentImage', width=job.width, height=job.height, batch_size=1), 'sample': n('KSampler', model=['ckpt', 0]
      , positive=['pos', 0], negative=['neg', 0], latent_image=['latent', 0], seed=job.seed, steps=p.steps or 4, cfg=1.0 if p.cfg is None else p.cfg, sampler_name='euler',
      scheduler='simple', denoise=1.0), 'decode': n('VAEDecode', samples=['sample', 0], vae=['ckpt', 2]), 'save': n('SaveImage', images=['decode', 0],
      filename_prefix=f'reelforge/{job.id}')}
def _wan(job: JobSpec, p: ComfyParams) -> dict:
    files, (steps, cfg, shift) = ([Path(m['path']).name for m in VIDEO_MODELS], (p.steps or 20, 3.5 if p.cfg is None else p.cfg, 8.0))
    _ = ((split := (steps // 2)), (g := {'high': n('UNETLoader', unet_name=files[0], weight_dtype='default'), 'low': n('UNETLoader', unet_name=files[1], weight_dtype='default'),
      'clip': n('CLIPLoader', clip_name=files[2], type='wan'), 'vae': n('VAELoader', vae_name=files[3]), 'high_s': n('ModelSamplingSD3', model=['high', 0], shift=shift), 'low_s':
      n('ModelSamplingSD3', model=['low', 0], shift=shift), 'pos': n('CLIPTextEncode', clip=['clip', 0], text=_positive_prompt(job, p)), 'neg': n('CLIPTextEncode', clip=['clip',
      0], text=job.negative_prompt), 'start': n('LoadImage', image=input_name(job, 'start'))}), (pos_ref := _attach_camera_cond(g, p, ['pos', 0])), g.__setitem__('flf', n(
      'WanFirstLastFrameToVideo', positive=pos_ref, negative=['neg', 0], vae=['vae', 0], width=job.width, height=job.height, length=job.num_frames, batch_size=1, start_image=[
      'start', 0])))
    if job.frames.end:
        _ = (g.__setitem__('end', n('LoadImage', image=input_name(job, 'end'))), g['flf']['inputs'].__setitem__('end_image', ['end', 0]))
    common = dict(noise_seed=job.seed, steps=steps, cfg=cfg, sampler_name='euler', scheduler='simple', positive=['flf', 0], negative=['flf', 1])
    g |= {'sample_high': n('KSamplerAdvanced', model=['high_s', 0], latent_image=['flf', 2], add_noise='enable', start_at_step=0, end_at_step=split,
      return_with_leftover_noise='enable', **common), 'sample_low': n('KSamplerAdvanced', model=['low_s', 0], latent_image=['sample_high', 0], add_noise='disable',
      start_at_step=split, end_at_step=10000, return_with_leftover_noise='disable', **common), 'decode': n('VAEDecode', samples=['sample_low', 0], vae=['vae', 0]), 'save': n(
      'SaveImage', images=['decode', 0], filename_prefix=f'reelforge/{job.id}')}
    return g
def _wan22_ti2v_5b(job: JobSpec, p: ComfyParams) -> dict:
    files, (steps, cfg) = ([Path(m['path']).name for m in WAN22_TI2V_5B_MODELS], (p.steps or 24, 5.0 if p.cfg is None else p.cfg))
    _ = ((g := {'model': n('UNETLoader', unet_name=files[0], weight_dtype='fp8_e4m3fn'), 'clip': n('CLIPLoader', clip_name=files[1], type='wan'), 'vae': n('VAELoader',
      vae_name=files[2]), 'model_s': n('ModelSamplingSD3', model=['model', 0], shift=8.0), 'pos': n('CLIPTextEncode', clip=['clip', 0], text=_positive_prompt(job, p)), 'neg': n(
      'CLIPTextEncode', clip=['clip', 0], text=job.negative_prompt)}), (pos_ref := _attach_camera_cond(g, p, ['pos', 0])))
    if job.frames:
        g['start'] = n('LoadImage', image=input_name(job, 'start'))
        if job.frames.end:
            _ = (g.__setitem__('end', n('LoadImage', image=input_name(job, 'end'))), g.__setitem__('cond', n('WanFirstLastFrameToVideo', positive=pos_ref, negative=['neg', 0],
              vae=['vae', 0], width=job.width, height=job.height, length=job.num_frames, batch_size=1, start_image=['start', 0], end_image=['end', 0])))
            pos_out, neg_out, lat_out = (['cond', 0], ['cond', 1], ['cond', 2])
        else:
            g['latent'], (pos_out, neg_out, lat_out) = (n('Wan22ImageToVideoLatent', vae=['vae', 0], width=job.width, height=job.height, length=job.num_frames, batch_size=1,
              start_image=['start', 0]), (pos_ref, ['neg', 0], ['latent', 0]))
    else:
        g['latent'], (pos_out, neg_out, lat_out) = (n('EmptyWanLatentVideo', width=job.width, height=job.height, length=job.num_frames, batch_size=1), (pos_ref, ['neg', 0], [
          'latent', 0]))
    return g | {'sample': n('KSampler', model=['model_s', 0], positive=pos_out, negative=neg_out, latent_image=lat_out, seed=job.seed, steps=steps, cfg=cfg, sampler_name='euler',
      scheduler='simple', denoise=1.0), 'decode': n('VAEDecode', samples=['sample', 0], vae=['vae', 0]), 'save': n('SaveImage', images=['decode', 0],
      filename_prefix=f'reelforge/{job.id}')}
def _ltx_2(job: JobSpec, p: ComfyParams) -> dict:
    prompt = _positive_prompt(job, p)
    _ = ((prompt := ((f'{prompt}, {p.retake.prompt.strip()}' if prompt else p.retake.prompt.strip()) if p.retake and p.retake.prompt.strip() else prompt)), (seed := ((
      job.seed ^ 1515870810) & 4294967295 if p.retake and p.retake.reseed else job.seed)), (g := {'ckpt': n('CheckpointLoaderSimple', ckpt_name='ltx-2-19b-dev-fp8.safetensors'),
      'clip': n('CLIPLoader', clip_name='gemma_3_12b_it_fp8.safetensors', type='ltxv'), 'audio_vae': n('VAELoader', vae_name='ltx2_audio_vae.safetensors'), 'pos': n(
      'CLIPTextEncode', clip=['clip', 0], text=prompt), 'neg': n('CLIPTextEncode', clip=['clip', 0], text=job.negative_prompt), 'latent': n('EmptyLTXVLatentVideo',
      width=job.width, height=job.height, length=job.num_frames, batch_size=1), 'audio_latent': n('EmptyLTX2AudioLatent', duration_s=round(job.num_frames / job.fps, 4),
      sample_rate=48000, batch_size=1)}))
    pos_cur, neg_cur, lat_cur, has_guide = (_attach_camera_cond(g, p, ['pos', 0]), ['neg', 0], ['latent', 0], False)
    if job.frames:
        _ = ((has_guide := True), g.__setitem__('start', n('LoadImage', image=input_name(job, 'start'))), g.__setitem__('start_p', n('LTXVPreprocess', image=['start', 0],
          img_compression=35)), g.__setitem__('guide', n('LTXVAddGuide', positive=pos_cur, negative=neg_cur, vae=['ckpt', 2], latent=lat_cur, image=['start_p', 0], frame_idx=0,
          strength=1.0)))
        pos_cur, neg_cur, lat_cur = (['guide', 0], ['guide', 1], ['guide', 2])
        if job.frames.end:
            _ = (g.__setitem__('end', n('LoadImage', image=input_name(job, 'end'))), g.__setitem__('end_p', n('LTXVPreprocess', image=['end', 0], img_compression=35)),
              g.__setitem__('guide_end', n('LTXVAddGuide', positive=pos_cur, negative=neg_cur, vae=['ckpt', 2], latent=lat_cur, image=['end_p', 0], frame_idx=-1, strength=1.0)))
            pos_cur, neg_cur, lat_cur = (['guide_end', 0], ['guide_end', 1], ['guide_end', 2])
    _ = (g.__setitem__('cond', n('LTXVConditioning', positive=pos_cur, negative=neg_cur, frame_rate=float(job.fps))), g.__setitem__('sigmas', n('LTXVScheduler', steps=p.steps or
      28, max_shift=2.05, base_shift=0.95, stretch=True, terminal=0.1, latent=lat_cur)), g.__setitem__('sampler', n('KSamplerSelect', sampler_name='euler')), (sample_inputs := {
      'model': ['ckpt', 0], 'positive': ['cond', 0], 'negative': ['cond', 1], 'sampler': ['sampler', 0], 'sigmas': ['sigmas', 0], 'video_latent': lat_cur, 'audio_latent': [
      'audio_latent', 0], 'noise_seed': seed, 'cfg': 3.5 if p.cfg is None else p.cfg, 'sync_audio': True}))
    if p.retake is not None:
        _ = ((start_f := max(0, min(job.num_frames - 1, round(p.retake.start_s * job.fps)))), (end_f := max(start_f + 1, min(job.num_frames, round(p.retake.end_s * job.fps)))), (
          ext := (Path(p.retake.source_clip).suffix.lower() or '.mp4')), (src_name := (f'reelforge_retake_{p.retake.source_sha256[:16]}{ext}' if p.retake.source_sha256 else Path(
          p.retake.source_clip).name)), g.__setitem__('retake_src', n('LoadVideo', video=src_name)), g.__setitem__('retake_mask', n('LTX2RetakeTemporalMask', video=['retake_src',
          0], start_frame=start_f, end_frame=end_f, total_frames=job.num_frames, fps=float(job.fps), feather_frames=2)))
        sample_inputs |= {'source_video': ['retake_src', 0], 'retake_mask': ['retake_mask', 0]}
    _ = (g.__setitem__('sample', n('LTX2AVSampler', **sample_inputs)), (vid_lat := ['sample', 0]))
    if has_guide:
        _ = (g.__setitem__('crop', n('LTXVCropGuides', positive=['cond', 0], negative=['cond', 1], latent=vid_lat)), (vid_lat := ['crop', 2]))
    return g | {'decode': n('VAEDecode', samples=vid_lat, vae=['ckpt', 2]), 'audio_decode': n('LTX2AudioVAEDecode', samples=['sample', 1], vae=['audio_vae', 0]), 'save': n(
      'SaveImage', images=['decode', 0], filename_prefix=f'reelforge/{job.id}'), 'save_audio': n('SaveAudio', audio=['audio_decode', 0],
      filename_prefix=f'reelforge/{job.id}_audio')}
def _vace(job: JobSpec, p: ComfyParams) -> dict:
    _ = ((g := {'model': n('UNETLoader', unet_name='wan2.1_vace_14B_fp8_scaled.safetensors', weight_dtype='default'), 'clip': n('CLIPLoader',
      clip_name='umt5_xxl_fp8_e4m3fn_scaled.safetensors', type='wan'), 'vae': n('VAELoader', vae_name='wan_2.1_vae.safetensors'), 'model_s': n('ModelSamplingSD3', model=['model',
      0], shift=8.0), 'pos': n('CLIPTextEncode', clip=['clip', 0], text=_positive_prompt(job, p)), 'neg': n('CLIPTextEncode', clip=['clip', 0], text=job.negative_prompt)}), (
      vace_in := {'positive': _attach_camera_cond(g, p, ['pos', 0]), 'negative': ['neg', 0], 'vae': ['vae', 0], 'width': job.width, 'height': job.height, 'length': job.num_frames,
      'batch_size': 1, 'vace_task': p.vace_task, 'control_strength': p.control_strength}))
    if job.frames:
        _ = (g.__setitem__('start', n('LoadImage', image=input_name(job, 'start'))), vace_in.__setitem__('start_image', ['start', 0]))
        if job.frames.end:
            _ = (g.__setitem__('end', n('LoadImage', image=input_name(job, 'end'))), vace_in.__setitem__('end_image', ['end', 0]))
    for i, ref in enumerate(job.refs):
        _ = (g.__setitem__(f'ref_{i}', n('LoadImage', image=_ref_upload_name(ref))), vace_in.__setitem__(f'reference_image_{i}', [f'ref_{i}', 0]))
    return (g.__setitem__('vace_cond', n('WanVaceToVideo', **vace_in)), g | {'sample': n('KSampler', model=['model_s', 0], positive=['vace_cond', 0], negative=['vace_cond', 1],
      latent_image=['vace_cond', 2], seed=job.seed, steps=p.steps or 24, cfg=5.0 if p.cfg is None else p.cfg, sampler_name='euler', scheduler='simple', denoise=1.0), 'decode': n(
      'VAEDecode', samples=['sample', 0], vae=['vae', 0]), 'save': n('SaveImage', images=['decode', 0], filename_prefix=f'reelforge/{job.id}')})[-1]
def _framepack(job: JobSpec, p: ComfyParams) -> dict:
    _ = ((g := {'model': n('UNETLoader', unet_name='framepack_i2v_hy_fp8_scaled.safetensors', weight_dtype='fp8_e4m3fn'), 'clip': n('CLIPLoader',
      clip_name='llava_llama3_fp8_scaled.safetensors', type='hunyuan_video'), 'vae': n('VAELoader', vae_name='hunyuan_video_vae_bf16.safetensors'), 'pos': n('CLIPTextEncode',
      clip=['clip', 0], text=_positive_prompt(job, p)), 'neg': n('CLIPTextEncode', clip=['clip', 0], text=job.negative_prompt), 'start': n('LoadImage', image=input_name(job,
      'start'))}), (fp_in := {'model': ['model', 0], 'positive': _attach_camera_cond(g, p, ['pos', 0]), 'negative': ['neg', 0], 'vae': ['vae', 0], 'start_image': ['start', 0],
      'width': job.width, 'height': job.height, 'length': job.num_frames, 'fps': job.fps, 'seed': job.seed, 'steps': p.steps or 25, 'cfg': 6.0 if p.cfg is None else p.cfg,
      'context_window': p.context_window, 'o1_vram_mode': True}))
    if job.frames and job.frames.end:
        _ = (g.__setitem__('end', n('LoadImage', image=input_name(job, 'end'))), fp_in.__setitem__('end_image', ['end', 0]))
    return g | {'sample': n('FramePackLongShotSampler', **fp_in), 'decode': n('VAEDecode', samples=['sample', 0], vae=['vae', 0]), 'save': n('SaveImage', images=['decode', 0],
      filename_prefix=f'reelforge/{job.id}')}
def _ltx(job: JobSpec, p: ComfyParams) -> dict:
    _ = ((g := {'ckpt': n('CheckpointLoaderSimple', ckpt_name='ltx-video-2b-v0.9.5.safetensors'), 'clip': n('CLIPLoader', clip_name='t5xxl_fp16.safetensors', type='ltxv'), 'pos':
      n('CLIPTextEncode', clip=['clip', 0], text=_positive_prompt(job, p)), 'neg': n('CLIPTextEncode', clip=['clip', 0], text=job.negative_prompt), 'latent': n(
      'EmptyLTXVLatentVideo', width=job.width, height=job.height, length=job.num_frames, batch_size=1), 'start': n('LoadImage', image=input_name(job, 'start')), 'start_p': n(
      'LTXVPreprocess', image=['start', 0], img_compression=35), 'guide': n('LTXVAddGuide', positive=['pos', 0], negative=['neg', 0], vae=['ckpt', 2], latent=['latent', 0],
      image=['start_p', 0], frame_idx=0, strength=1.0)}), (last := 'guide'))
    if job.frames.end:
        _ = (g.__setitem__('end', n('LoadImage', image=input_name(job, 'end'))), g.__setitem__('end_p', n('LTXVPreprocess', image=['end', 0], img_compression=35)), g.__setitem__(
          'guide_end', n('LTXVAddGuide', positive=['guide', 0], negative=['guide', 1], vae=['ckpt', 2], latent=['guide', 2], image=['end_p', 0], frame_idx=-1, strength=1.0)), (
          last := 'guide_end'))
    return g | {'cond': n('LTXVConditioning', positive=[last, 0], negative=[last, 1], frame_rate=float(job.fps)), 'sigmas': n('LTXVScheduler', steps=p.steps or 30, max_shift=2.05,
      base_shift=0.95, stretch=True, terminal=0.1, latent=[last, 2]), 'sampler': n('KSamplerSelect', sampler_name='euler'), 'sample': n('SamplerCustom', model=['ckpt', 0],
      add_noise=True, noise_seed=job.seed, cfg=3.0 if p.cfg is None else p.cfg, positive=['cond', 0], negative=['cond', 1], sampler=['sampler', 0], sigmas=['sigmas', 0],
      latent_image=[last, 2]), 'crop': n('LTXVCropGuides', positive=['cond', 0], negative=['cond', 1], latent=['sample', 0]), 'decode': n('VAEDecode', samples=['crop', 2], vae=[
      'ckpt', 2]), 'save': n('SaveImage', images=['decode', 0], filename_prefix=f'reelforge/{job.id}')}
def _cogvideox(job: JobSpec, p: ComfyParams) -> dict:
    model = 'feizhengcong/CogvideoX-Interpolation' if job.frames.end else 'THUDM/CogVideoX-5b-I2V'
    def scale(src):
        return n('ImageScale', image=[src, 0], upscale_method='lanczos', width=job.width, height=job.height, crop='center')
    g = {'model': n('DownloadAndLoadCogVideoModel', model=model, precision='bf16'), 'clip': n('CLIPLoader', clip_name='t5xxl_fp16.safetensors', type='sd3'), 'pos': n(
      'CogVideoTextEncode', clip=['clip', 0], prompt=_positive_prompt(job, p)), 'neg': n('CogVideoTextEncode', clip=['clip', 0], prompt=job.negative_prompt), 'start': n(
      'LoadImage', image=input_name(job, 'start')), 'start_s': scale('start'), 'encode': n('CogVideoImageEncode', vae=['model', 1], start_image=['start_s', 0], enable_tiling=True)
      }
    if job.frames.end:
        g |= {'end': n('LoadImage', image=input_name(job, 'end')), 'end_s': scale('end')}
        g['encode']['inputs']['end_image'] = ['end_s', 0]
    return g | {'sample': n('CogVideoSampler', model=['model', 0], positive=['pos', 0], negative=['neg', 0], num_frames=job.num_frames, steps=p.steps or 50, cfg=6.0 if p.cfg is
      None else p.cfg, seed=job.seed, scheduler='CogVideoXDDIM', image_cond_latents=['encode', 0]), 'decode': n('CogVideoDecode', vae=['model', 1], samples=['sample', 0],
      enable_vae_tiling=True, tile_sample_min_height=240, tile_sample_min_width=360, tile_overlap_factor_height=0.2, tile_overlap_factor_width=0.2, auto_tile_size=True), 'save':
      n('SaveImage', images=['decode', 0], filename_prefix=f'reelforge/{job.id}')}
class NotAccepted(BackendError):
    pass
class RunFailed(BackendError):
    pass
class ComfyRemoteBackend(RenderBackend):
    name = 'comfy_remote'
    kinds = frozenset({'video', 'image'})
    def __init__(self, out_dir: Path, url: str | None=None, token: str | None=None, *, allow_loopback: bool=False, timeout_s: float=3600, poll_s: float=5, force_resend:
      Collection[str]=()):
        _ = (setattr(self, 'url', (url or os.environ.get('REELFORGE_COMFY_URL', '')).rstrip('/')), setattr(self, '_token', token or os.environ.get('REELFORGE_COMFY_TOKEN')))
        self.out_dir, self.timeout_s, self.poll_s, self.force = (Path(out_dir), timeout_s, poll_s, set(force_resend))
        self._open = urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open
        if self.url:
            local = is_local(self.url)
            if local and (not allow_loopback):
                raise BackendError('the ComfyUI URL points to this machine; use ComfyLocalBackend, or pass allow_loopback=True for a tunnel to a remote GPU')
            if local and token is None:
                self._token = None
            if not local and (not self.url.startswith('https://')):
                raise BackendError('a remote ComfyUI URL must use https')
    def validate(self, job: JobSpec) -> list[str]:
        return super().validate(job) + comfy_errors(job)
    def workflow(self, job: JobSpec) -> dict:
        return build_workflow(job)
    def rights(self, job: JobSpec) -> dict[str, str] | None:
        if job.kind == 'image' and (not job.params.get('files')):
            return {'model': 'FLUX.1-schnell', 'license_id': 'Apache-2.0', 'license_url': 'https://huggingface.co/black-forest-labs/FLUX.1-schnell', 'commercial_use': 'allowed'}
        return None
    def plan(self, job: JobSpec) -> RenderResult:
        return (self.check(job), RenderResult(job_id=job.id, backend=self.name, status='planned', metadata={'workflow': build_workflow(job)}))[-1]
    def _call(self, path: str, data: bytes | None=None, content_type: str='application/json') -> bytes:
        headers = {'Content-Type': content_type} | ({'Authorization': f'Bearer {self._token}'} if self._token else {})
        try:
            with self._open(urllib.request.Request(self.url + path, data, headers), timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            try:
                said = e.read()[:500].decode('utf-8', 'replace')
            except (OSError, http.client.HTTPException):
                said = ''
            kind = NotAccepted if 300 <= e.code < 500 and e.code not in (408, 499) else BackendError
            raise kind(f"ComfyUI {path.split('?')[0]} returned {e.code}: {said}") from None
        except (OSError, http.client.HTTPException) as e:
            _ = ((why := getattr(e, 'reason', e)), (kind := (NotAccepted if isinstance(why, (ConnectionRefusedError, socket.gaierror, ssl.SSLCertVerificationError)) else
              BackendError)))
            raise kind(f"ComfyUI {path.split('?')[0]} unreachable: {why or type(why).__name__}") from None
    def _json(self, path: str, data: bytes | None=None) -> dict:
        try:
            got = json.loads(self._call(path, data))
        except ValueError:
            got = None
        if not isinstance(got, dict):
            raise BackendError(f'ComfyUI {path} gave no JSON object')
        return got
    def queue_status(self) -> dict:
        if not self.url:
            raise BackendError('no ComfyUI URL is set')
        return ((q := self._json('/queue')), {k: [item[1] for item in q.get(f'queue_{k}', [])] for k in ('running', 'pending')})[-1]
    def _upload(self, path: Path, name: str) -> None:
        _ = ((b := uuid.uuid4().hex), (body := ((f'--{b}' + f'\r\nContent-Disposition: form-data; name="overwrite"\r\n\r\ntrue\r\n--{b}' +
          f'\r\nContent-Disposition: form-data; name="image"; filename="{name}' + '"\r\nContent-Type: application/octet-stream\r\n\r\n').encode() + path.read_bytes() +
          f'\r\n--{b}--\r\n'.encode())), self._call('/upload/image', body, f'multipart/form-data; boundary={b}'))
    def _wait(self, prompt_id: str) -> dict:
        end = time.monotonic() + self.timeout_s
        while time.monotonic() < end:
            if (h := self._history(prompt_id)):
                if h.get('status', {}).get('status_str') == 'error':
                    raise RunFailed(f"ComfyUI run {prompt_id} failed: {json.dumps(h['status'].get('messages', []))[-600:]}")
                return ((outputs := h.get('outputs')), outputs if isinstance(outputs, dict) else {})[-1]
            time.sleep(self.poll_s)
        raise BackendError(f'ComfyUI run {prompt_id}' + ' timed out; it may still finish on the server. Run the same command again to fetch it')
    def _history(self, prompt_id: str) -> dict | None:
        return self._json(f"/history/{urllib.parse.quote(prompt_id, safe='')}").get(prompt_id)
    def _graph(self, job: JobSpec) -> dict:
        return build_workflow(job)
    def _output(self, job: JobSpec) -> str:
        return 'save'
    def _outputs(self, job: JobSpec) -> int:
        return 1
    def _rows(self, job: JobSpec) -> list[dict[str, Any]]:
        f = self.out_dir / f'{job.id}.comfy.json'
        if not f.is_file():
            return []
        try:
            rows = json.loads(f.read_text(encoding='utf-8'))['requests']
            if all(isinstance(r[k], str) for r in rows for k in ('server', 'request', 'prompt_id', 'status')):
                return rows
        except (ValueError, KeyError, TypeError):
            pass
        raise BackendError(f'{f.name}' + ' is damaged; it says what was sent. Look at the queue of the server, then delete the file')
    def _note(self, job: JobSpec, row: dict, status: str | None) -> None:
        _ = ((rows := [r for r in self._rows(job) if (r['server'], r['request']) != (row['server'], row['request'])]), row.__setitem__('status', status), self.out_dir.mkdir(
          parents=True, exist_ok=True), atomic_write_json(self.out_dir / f'{job.id}.comfy.json', {'schema_version': 1, 'requests': [*rows, *([row] if status else [])]}))
    def _request(self, graph: dict) -> dict[str, str]:
        return {'server': sha256_json(self.url), 'request': sha256_json(graph)}
    def resume(self, job: JobSpec) -> RenderResult | None:
        if not self.url or job.id in self.force or (not (rows := self._rows(job))):
            return None
        _ = (self.check(job), (same := self._request(self._graph(job))))
        if not (row := next((r for r in rows if same.items() <= r.items()), None)):
            return None
        rid = row['prompt_id']
        if not (known := (self._history(rid) or any(rid in ids for ids in self.queue_status().values()) or self._history(rid))):
            if row['status'] == 'succeeded':
                return None
            sent = 'was accepted by' if row['status'] == 'submitted' else 'may have been sent to'
            raise BackendError(f'{job.id} {sent} this ComfyUI as run {rid}' + ', which is neither in its history nor in its queue. It is not sent again by itself. '
              'Look at the server first; to send it again, use --force-resend ' + f'{job.id}')
        try:
            return self._finish(job, row)
        except RunFailed:
            if known is True:
                raise
            return None
        except BackendError as e:
            raise BackendError(f'{e}. It was not sent again; to do that, use --force-resend {job.id}') from None
    def _send(self, job: JobSpec, graph: dict, slots: list[str]) -> RenderResult:
        _ = ([self._upload(getattr(job.frames, slot), input_name(job, slot)) for slot in slots], (row := {**self._request(graph), 'prompt_id': str(uuid.uuid4())}), self._note(job,
          row, 'submitting'))
        try:
            r = self._json('/prompt', json.dumps({'prompt': graph, 'client_id': uuid.uuid4().hex, 'prompt_id': row['prompt_id']}).encode())
        except NotAccepted:
            self._note(job, row, None)
            raise
        except BackendError as e:
            raise BackendError(f'{e}. {job.id} may have arrived all the same; run the same command again to look for it') from None
        _ = ((refused := (json.dumps(r['node_errors'])[:600] if r.get('node_errors') else '')), (err := (json.dumps(r['error'])[:600] if r.get('error') else '')), (has_pid := (
          isinstance(r.get('prompt_id'), str) and bool(r['prompt_id'].strip()))))
        if (refused or err) and (not has_pid):
            self._note(job, row, None)
            raise BackendError(f'ComfyUI rejected the workflow: {refused or err}')
        if not has_pid:
            raise BackendError(f'ComfyUI answered without a prompt_id; {job.id} may be in its queue all the same')
        row['prompt_id'] = r['prompt_id']
        if refused:
            row['partly'] = True
        self._note(job, row, 'submitted')
        if refused:
            raise BackendError('ComfyUI refused a part of the workflow and runs the rest as ' + f"{row['prompt_id']}: {refused}. Correct the workflow, or " +
              f"{('' if self._output(job) else 'name the node of the result in params.output and ')}" + 'run the same command again to fetch it')
        return self._finish(job, row)
    def _finish(self, job: JobSpec, row: dict) -> RenderResult:
        try:
            outputs = self._wait(row['prompt_id'])
        except RunFailed:
            self._note(job, row, None)
            raise
        if not self._output(job) and (row.get('partly') or (row['status'] == 'submitting' and self._outputs(job) > 1)):
            raise BackendError('ComfyUI ' + f"{('refused' if row.get('partly') else 'may have refused')}" + f" a part of the workflow of run {row['prompt_id']}" +
              ', and nobody said which node gives the result. Set params.output to its node id, suc' 'h as "output": "9", and run again to fetch it')
        return ((r := self._collect(job, row['prompt_id'], outputs)), self._note(job, row, 'succeeded'), r)[-1]
    def _view(self, file: dict) -> bytes:
        return self._call('/view?' + urllib.parse.urlencode({k: file.get(k, '') for k in ('filename', 'subfolder', 'type')}))
    def refuse_busy(self, max_pending: int) -> None:
        q = self.queue_status()
        if (busy := (len(q['running']) + len(q['pending']))) > max_pending:
            raise BackendError(f'ComfyUI already has {busy} jobs, limit {max_pending}; try again later or raise max_pending')
    def submit(self, job: JobSpec) -> RenderResult:
        self.check(job)
        if not self.url:
            raise BackendError('set REELFORGE_COMFY_URL; plan() works offline')
        if (done := self.resume(job)):
            return done
        graph = self._graph(job)
        if job.kind == 'video' and job.refs and (job.params.get('engine') == 'vace'):
            uploaded = set()
            for ref in job.refs:
                if (name := _ref_upload_name(ref)) not in uploaded:
                    _ = (self._upload(ref.path, name), uploaded.add(name))
        return self._send(job, graph, [x for x in ('start', 'end') if job.frames and getattr(job.frames, x)])
    def _collect(self, job: JobSpec, prompt_id: str, outputs: dict) -> RenderResult:
        _ = ((save_node := (outputs.get('save') if isinstance(outputs, dict) else None)), (images := (save_node.get('images') if isinstance(save_node, dict) else None)))
        if not isinstance(images, list):
            raise BackendError(f"ComfyUI run {prompt_id} finished without 'save' images output")
        want = job.num_frames if job.kind == 'video' else 1
        if len(images) != want:
            raise BackendError(f'got {len(images)} frames, expected {want}')
        _ = ((folder := (self.out_dir / job.id)), folder.mkdir(parents=True, exist_ok=True), (files := []))
        for i, im in enumerate(images):
            _ = ((f := (folder / f'{i:05d}.png')), f.write_bytes(self._view(im)), files.append(f))
        (out, meta), native_audio = ((files[0], {'prompt_id': prompt_id}), None)
        if job.kind == 'video':
            _ = ((audio_node := (outputs.get('save_audio') if isinstance(outputs, dict) else None)), (audio_list := (audio_node.get('audio') if isinstance(audio_node, dict) else
              None)))
            if isinstance(audio_list, list) and audio_list and isinstance(audio_list[0], dict):
                _ = ((native_audio := (folder / 'native_audio.wav')), native_audio.write_bytes(self._view(audio_list[0])), meta.__setitem__('native_audio', str(native_audio)))
            _ = ((out := (self.out_dir / f'{job.id}.mp4')), (enc_audio := (native_audio if native_audio and job.params.get('keep_native_audio') else None)))
            with Encoder(out, job.width, job.height, job.fps, audio=enc_audio) as enc:
                for f in files:
                    im = read_image(f)
                    if im.shape[:2] != (job.height, job.width):
                        raise BackendError(f'frame {f.name} is {im.shape[1]}x{im.shape[0]}')
                    enc.write(im.tobytes())
            if (got := probe(out)['frames']) != want:
                raise BackendError(f'encoded {got} frames, expected {want}')
        return RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata=meta)
DEFAULT_URL = 'http://127.0.0.1:8188'
class ComfyLocalBackend(ComfyRemoteBackend):
    name = 'comfy_local'
    def __init__(self, out_dir: Path, url: str | None=None, *, max_pending: int=0, timeout_s: float=7200, poll_s: float=2, force_resend: Collection[str]=()):
        url = url or env_get('COMFY_LOCAL_URL') or DEFAULT_URL
        if not is_local(url):
            raise BackendError('comfy_local only talks to this machine; use comfy_remote for another host')
        _ = (super().__init__(out_dir, url, allow_loopback=True, timeout_s=timeout_s, poll_s=poll_s, force_resend=force_resend), setattr(self, '_token', None), setattr(self,
          'max_pending', max_pending))
    def free_vram(self, *, force: bool=False) -> bool:
        return vram.free_comfy_vram(self.url, force=force)
    def submit(self, job: JobSpec) -> RenderResult:
        if local_gpu_disabled():
            raise BackendError('comfy_local blocked because local GPU is disabled')
        self.check(job)
        if (done := self.resume(job)):
            return done
        return (self.refuse_busy(self.max_pending), super().submit(job))[-1]
def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    try:
        print(json.dumps(ComfyLocalBackend(Path('out')).queue_status(), indent=1))
    except BackendError as e:
        return (print(e, file=sys.stderr), 1)[-1]
    return 0
CACHE_VERSION, TEXT, NUMBER, TARGET, MOVIES = (1, ('prompt', 'negative_prompt', 'image', 'end_image', 'ref_image', 'style_image'), ('seed', 'width', 'height', 'frames', 'fps'),
  re.compile('(.+?)\\.inputs\\.(.+)'), ('.mp4', '.webm', '.mov', '.mkv', '.gif'))
class WorkflowRights(Strict):
    model: str = ''
    license_id: str = ''
    license_url: str = ''
    nc_restricted: bool | None = None
    framework_model: str = ''
    base_weight_model: str = ''
    consent_recorded: bool = False
class CustomParams(Strict):
    workflow: Path
    bind: dict[str, str | list[str]] = {}
    output: str = ''
    frame_step: int = Field(default=1, ge=1)
    rights: WorkflowRights = WorkflowRights()
def load_workflow(path: Path) -> dict[str, dict]:
    try:
        graph = json.loads(path.read_text(encoding='utf-8'))
    except OSError:
        raise ValueError(f'cannot read the workflow {path.name}') from None
    except ValueError:
        raise ValueError(f'the workflow {path.name} is not JSON') from None
    if isinstance(graph, dict) and isinstance(graph.get('nodes'), list):
        raise ValueError(f'{path.name} is a save file of the editor; use "Export (API)" in ComfyUI')
    if not isinstance(graph, dict) or not graph:
        raise ValueError(f'{path.name} holds no nodes')
    if (bad := [k for k, v in graph.items() if not isinstance(v, dict) or not isinstance(v.get('class_type'), str) or (not isinstance(v.get('inputs'), dict))]):
        raise ValueError(f"{path.name}: nodes without class_type or inputs: {', '.join(bad[:10])}")
    return graph
def _ref_input_name(ref: SourceRef) -> str:
    return ((sha := (ref.sha256 or (sha256_file(ref.path) if ref.path.is_file() else ''))), f'reelforge_ref_{sha[:16]}{ref.path.suffix.lower()}')[-1]
def values(job: JobSpec) -> dict[str, Any]:
    return ((f := job.frames), (ref0 := (job.refs[0] if job.refs else None)), (ref1 := (job.refs[1] if len(job.refs) > 1 else ref0)), {'prompt': job.prompt, 'negative_prompt':
      job.negative_prompt or None, 'seed': job.seed, 'width': job.width, 'height': job.height, 'frames': job.num_frames, 'fps': job.fps, 'image': input_name(job, 'start') if
      f else None, 'end_image': input_name(job, 'end') if f and f.end else None, 'ref_image': _ref_input_name(ref0) if ref0 else None, 'style_image': _ref_input_name(ref1) if
      ref1 else None})[-1]
def build(job: JobSpec, p: CustomParams) -> tuple[dict[str, dict], list[str]]:
    try:
        graph = load_workflow(p.workflow)
    except ValueError as e:
        return ({}, [str(e)])
    out, have, used = ([], values(job), {})
    _ = out.append(f'output: the workflow has no node {p.output}') if p.output and p.output not in graph else None
    for key, targets in p.bind.items():
        if key not in have:
            out.append(f"bind: unknown value {key}; choose {', '.join(have)}")
            continue
        for target in [targets] if isinstance(targets, str) else targets:
            m = TARGET.fullmatch(target)
            if not m:
                out.append(f'bind {key}: "{target}" is not "<node id>.inputs.<field>"')
                continue
            node, field = m.groups()
            if node not in graph:
                out.append(f'bind {key}: the workflow has no node {node}')
                continue
            if field not in graph[node]['inputs']:
                out.append(f"bind {key}: node {node} ({graph[node]['class_type']}" + f') has no input {field}; it has ' + f"{', '.join(graph[node]['inputs']) or 'none'}")
                continue
            if target in used:
                out.append(f'bind {key}: {target} is already bound to {used[target]}')
                continue
            used[target], old = (key, graph[node]['inputs'][field])
            if isinstance(old, list):
                out.append(f'bind {key}: {target} is connected to node ' + f"{(old[0] if old else '?')}; bind the input of that node")
            elif not (isinstance(old, str) if key in TEXT else isinstance(old, (int, float)) and (not isinstance(old, bool))):
                out.append(f'bind {key}: {target} holds {type(old).__name__}, expected ' + f"{('text' if key in TEXT else 'a number')}")
            elif have[key] is not None:
                graph[node]['inputs'][field] = have[key]
    _ = out.append('prompt is empty') if 'prompt' in p.bind and (not job.prompt.strip()) else None
    for key, slot in (('image', 'start'), ('end_image', 'end')):
        _ = ((given := (have[key] is not None)), out.append(f'the job has a {slot} frame, but bind has no {key}' if given else f'bind has {key}, but the job has no {slot} frame')
          if given != (key in p.bind) else None)
    for key in ('ref_image', 'style_image'):
        _ = out.append(f'bind has {key}, but the job has no reference image') if key in p.bind and have[key] is None else None
    return (out.append(f'num_frames {job.num_frames} must be {p.frame_step}n+1') if job.kind == 'video' and p.frame_step > 1 and (job.num_frames % p.frame_step != 1) else None,
      out.append('biometric face/voice workflow (wan_animate / wan_s2v) requires explicit rights.conse' 'nt_recorded=True') if _uses_biometric_workflow(p.rights, graph) and (not
      p.rights.consent_recorded) else None, (graph, out))[-1]
_BIOMETRIC_MODELS = frozenset({'wan_animate', 'wan_s2v'})
_BIOMETRIC_COMPACT = frozenset(m.replace('_', '') for m in _BIOMETRIC_MODELS)
def _norm_model_key(name: str) -> str:
    from .registry import normalize_model_key
    return normalize_model_key(name)
def _uses_biometric_workflow(r: WorkflowRights, graph: dict[str, dict] | None=None) -> bool:
    for m in (r.framework_model, r.base_weight_model, r.model):
        mk = _norm_model_key(m)
        if mk in _BIOMETRIC_MODELS or mk.replace('_', '') in _BIOMETRIC_COMPACT:
            return True
    if graph:
        for node in graph.values():
            _ = ((ct_norm := _norm_model_key(str(node.get('class_type', '')))), (ct_compact := ct_norm.replace('_', '')))
            if any(b in ct_compact for b in _BIOMETRIC_COMPACT) or 'wananimates2v' in ct_compact:
                return True
    return False
class ComfyCustomBackend(ComfyRemoteBackend):
    name = 'custom'
    def __init__(
        self,
        out_dir: Path,
        url: str | None = None,
        token: str | None = None,
        *,
        max_pending: int = 0,
        timeout_s: float = 7200,
        poll_s: float = 2,
        force_resend: Collection[str] = (),
    ):
        _ = ((url := (url or os.environ.get('REELFORGE_COMFY_URL') or os.environ.get('REELFORGE_COMFY_LOCAL_URL') or DEFAULT_URL)), super().__init__(out_dir, url, token,
          allow_loopback=True, timeout_s=timeout_s, poll_s=poll_s, force_resend=force_resend))
        self.local, self.max_pending = (is_local(url), max_pending)
        if self.local:
            self._token = None
    def validate(self, job: JobSpec) -> list[str]:
        out = super(ComfyRemoteBackend, self).validate(job)
        try:
            p = CustomParams(**job.params)
        except (ValueError, TypeError) as e:
            return [*out, str(e)]
        return out + build(job, p)[1]
    def workflow(self, job: JobSpec) -> dict:
        return ((p := CustomParams(**job.params)), {'cache_version': CACHE_VERSION, 'workflow_sha256': sha256_file(p.workflow), 'bind': p.bind})[-1]
    def rights(self, job: JobSpec) -> dict[str, str]:
        from .registry import model_license
        _ = ((p := CustomParams(**job.params)), (r := p.rights), (declared := {None: 'unknown', True: 'forbidden', False: 'allowed'}[r.nc_restricted]), (rank := {'allowed': 0,
          'unknown': 1, 'forbidden': 2}), (uses := [declared]), (lic_ids := ([r.license_id] if r.license_id else [])))
        for mk in (r.framework_model, r.base_weight_model):
            if mk.strip():
                _ = ((ml := model_license(mk)), uses.append(ml.commercial_use), lic_ids.append(ml.license_id) if ml.license_id and ml.license_id not in lic_ids else None)
        graph = load_workflow(p.workflow) if p.workflow.is_file() else None
        if _uses_biometric_workflow(r, graph) and (not r.consent_recorded):
            raise BackendError('biometric face/voice workflow (wan_animate / wan_s2v) requires explicit rights.consent_recorded=True')
        return ((eff_use := max(uses, key=lambda u: rank[u])), {'model': r.model or '+'.join(x for x in (r.framework_model, r.base_weight_model) if x), 'license_id': ' + '.join(
          lic_ids), 'license_url': r.license_url, 'commercial_use': eff_use})[-1]
    def plan(self, job: JobSpec) -> RenderResult:
        return (self.check(job), (p := CustomParams(**job.params)), RenderResult(job_id=job.id, backend=self.name, status='planned', metadata={**self.workflow(job), 'workflow':
          build(job, p)[0], 'not_bound': [k for k, v in values(job).items() if v is not None and k not in p.bind]}))[-1]
    def preflight(self, graph: dict[str, dict]) -> None:
        if not (known := self._json('/object_info')):
            raise BackendError('ComfyUI /object_info gave no node list, so the workflow was not sent')
        missing = {}
        for k, node in graph.items():
            _ = missing.setdefault(node['class_type'], []).append(k) if node['class_type'] not in known else None
        if missing:
            raise BackendError(f'this ComfyUI lacks {len(missing)} node types: ' + '; '.join((f"{c} (node {', '.join(ids)})" for c, ids in sorted(missing.items()))) +
              '. Install the custom nodes there and restart it. Nothing was sent')
    def _result(self, outputs: dict, p: CustomParams) -> list[dict]:
        _ = ((files := {k: [f for key in ('images', 'gifs', 'videos') for f in v.get(key) or [] if isinstance(f, dict) and f.get('filename')] for k, v in outputs.items()}), (
          files := {k: v for k, v in files.items() if v and (not p.output or k == p.output)}), (saved := ({k: v for k, v in files.items() if any(f.get('type') == 'output' for
          f in v)} or files)))
        if len(saved) != 1:
            raise BackendError(f"nodes {', '.join(saved)} all saved something; name one in params.output" if saved else 'the workflow finished without a picture or video' + (
              f' from node {p.output}' if p.output else ''))
        return next(iter(saved.values()))
    def free_vram(self, *, force: bool=False) -> bool:
        return vram.free_comfy_vram(self.url, force=force) if self.local else False
    def _send(self, job: JobSpec, graph: dict, slots: list[str]) -> RenderResult:
        uploaded = set()
        for slot in slots:
            if slot in ('start', 'end'):
                path, name = (getattr(job.frames, slot), input_name(job, slot))
            elif slot == 'ref_image':
                ref = job.refs[0]
                path, name = (ref.path, _ref_input_name(ref))
            elif slot == 'style_image':
                ref = job.refs[1] if len(job.refs) > 1 else job.refs[0]
                path, name = (ref.path, _ref_input_name(ref))
            else:
                raise BackendError(f'unknown upload slot {slot!r}')
            if name not in uploaded:
                _ = (self._upload(path, name), uploaded.add(name))
        return super()._send(job, graph, [])
    def submit(self, job: JobSpec) -> RenderResult:
        from .registry import local_gpu_disabled
        if self.local and local_gpu_disabled():
            raise BackendError('local ComfyUI blocked because local GPU is disabled')
        self.check(job)
        if (done := self.resume(job)):
            return done
        return ((p := CustomParams(**job.params)), (graph := build(job, p)[0]), self.refuse_busy(self.max_pending) if self.local else None, self.preflight(graph), (slots := [
          slot for key, slot in (('image', 'start'), ('end_image', 'end'), ('ref_image', 'ref_image'), ('style_image', 'style_image')) if key in p.bind]), self._send(job, graph,
          slots))[-1]
    def _graph(self, job: JobSpec) -> dict[str, dict]:
        return build(job, CustomParams(**job.params))[0]
    def _output(self, job: JobSpec) -> str:
        return CustomParams(**job.params).output
    def _outputs(self, job: JobSpec) -> int:
        return ((known := self._json('/object_info')), sum(bool((known.get(node['class_type']) or {}).get('output_node', True)) for node in self._graph(job).values()))[-1]
    def _collect(self, job: JobSpec, prompt_id: str, outputs: dict) -> RenderResult:
        _ = ((files := self._result(outputs, CustomParams(**job.params))), (folder := (self.out_dir / job.id)), folder.mkdir(parents=True, exist_ok=True))
        (out, assumed), movie = ((self.out_dir / f'{job.id}.mp4', {}), next((f for f in files if Path(f['filename']).suffix.lower() in MOVIES), None))
        if job.kind == 'image':
            _ = ((out := (folder / '00000.png')), self._picture(files[0], out))
        elif movie:
            _ = ((raw := (folder / f"result{Path(movie['filename']).suffix.lower()}")), raw.write_bytes(self._view(movie)), (info := probe(raw)), (assumed := conform(raw, out,
              info['width'] // 2 * 2, info['height'] // 2 * 2, job.fps, job.num_frames)))
        else:
            if len(files) < job.num_frames:
                raise BackendError(f'got {len(files)} frames, expected {job.num_frames}' + '; set frame_step, or job.num_frames to what the model can render')
            _ = ((frames := [folder / f'{i:05d}.png' for i in range(job.num_frames)]), [self._picture(file, f) for file, f in zip(files, frames)])
            height, width = read_image(frames[0]).shape[:2]
            with Encoder(out, width, height, job.fps) as enc:
                for f in frames:
                    im = read_image(f)
                    if im.shape[:2] != (height, width):
                        raise BackendError(f'frame {f.name} is {im.shape[1]}x{im.shape[0]}, the first one {width}x{height}')
                    enc.write(im.tobytes())
            if (got := probe(out)['frames']) != job.num_frames:
                raise BackendError(f'encoded {got} frames, expected {job.num_frames}')
        return RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata={'prompt_id': prompt_id, **self.workflow(job), **({'assumed_color':
          assumed} if assumed else {})})
    def _picture(self, file: dict, out: Path) -> None:
        _ = (out.write_bytes(self._view(file)), write_image(out, read_image(out)))
MAX_RESPONSE_BYTES = 128 * 1024 * 1024
def _mask(text: str, token: str | None) -> str:
    if token:
        text = text.replace(token, '***')
    return ' '.join(text.split())[:500]
class SwarmUIBackend(RenderBackend):
    name = 'swarmui'
    kinds = frozenset({'image', 'video'})
    def __init__(self, out_dir: Path, url: str | None=None, token: str | None=None, *, allow_local_gpu: bool=False, timeout_s: float=1800.0, opener: Callable[..., Any] |
      None=None):
        _ = (setattr(self, 'out_dir', Path(out_dir)), setattr(self, 'url', (url if url is not None else os.environ.get('REELFORGE_SWARMUI_URL', '')).strip().rstrip('/')), setattr(
          self, '_token', token if token is not None else os.environ.get('REELFORGE_SWARMUI_TOKEN') or None), setattr(self, 'allow_local_gpu', bool(allow_local_gpu)), setattr(
          self, 'timeout_s', float(timeout_s)), setattr(self, '_open', opener or build_safe_opener().open))
        if self.url and is_local(self.url) and (token is None):
            self._token = None
    def availability(self) -> tuple[bool, str]:
        if not self.url:
            return (False, 'REELFORGE_SWARMUI_URL is not set; configure a SwarmUI server URL')
        local = is_local(self.url)
        if local and local_gpu_disabled() and (not self.allow_local_gpu):
            return (False, 'SwarmUI points to a local address while local GPU is disabled (REELFORGE_DISABLE_LOCAL_GPU / --no-local-gpu)')
        return (False, 'a remote SwarmUI URL must use https') if not local and (not self.url.startswith('https://')) else (True, 'ready')
    def validate(self, job: JobSpec) -> list[str]:
        return ((out := super().validate(job)), out.append('prompt is empty') if not job.prompt.strip() else None, (p := job.params), out.append(
          'params.steps must be an integer between 1 and 200') if (steps := p.get('steps')) is not None and (not isinstance(steps, int) or not 1 <= steps <= 200) else None,
          out.append('params.cfgscale must be between 0 and 30') if (cfg := p.get('cfgscale')) is not None and (not isinstance(cfg, (int, float)) or not 0 <= float(cfg) <= 30)
          else None, out)[-1]
    def _endpoint(self, job: JobSpec) -> str:
        return '/API/GenerateVideo' if job.kind == 'video' else '/API/GenerateText2Image'
    def workflow(self, job: JobSpec) -> dict[str, Any]:
        _ = ((p := job.params), (payload := {'prompt': job.prompt, 'negativeprompt': job.negative_prompt, 'width': job.width, 'height': job.height, 'seed': job.seed, 'steps':
          p.get('steps', 20), 'cfgscale': p.get('cfgscale', 7.0), 'images': 1}))
        if (model := p.get('model')):
            payload['model'] = str(model)
        if job.kind == 'video':
            _ = (payload.__setitem__('frames', job.num_frames), payload.__setitem__('fps', job.fps))
            if (video_model := p.get('video_model')):
                payload['video_model'] = str(video_model)
        if isinstance((extra := p.get('extra')), dict):
            for k, v in extra.items():
                if k != 'session_id':
                    payload[k] = v
        return payload
    def plan(self, job: JobSpec) -> RenderResult:
        self.check(job)
        ok, reason = self.availability()
        return RenderResult(job_id=job.id, backend=self.name, status='planned', metadata={'endpoint': self._endpoint(job), 'payload': self.workflow(job), 'available': ok,
          'reason': reason})
    def _headers(self, include_auth: bool=True, content_type: str | None=None) -> dict[str, str]:
        h = {'Accept': 'application/json'}
        if content_type:
            h['Content-Type'] = content_type
        if include_auth and self._token:
            h['Authorization'] = f'Bearer {self._token}'
        return h
    def _call(self, path: str, body: dict[str, Any] | None=None) -> bytes:
        _ = ((data := (None if body is None else json.dumps(body, ensure_ascii=False).encode('utf-8'))), (req := urllib.request.Request(self.url + path, data=data,
          headers=self._headers(include_auth=True, content_type='application/json' if data is not None else None), method='POST' if data is not None else 'GET')))
        try:
            with self._open(req, timeout=min(self.timeout_s, 300.0)) as r:
                raw = r.read(MAX_RESPONSE_BYTES + 1)
                if len(raw) > MAX_RESPONSE_BYTES:
                    raise BackendError(f'SwarmUI {path} response exceeded {MAX_RESPONSE_BYTES >> 20} MB limit')
                return raw
        except urllib.error.HTTPError as e:
            try:
                said = e.read(1000).decode('utf-8', 'replace')
            except (OSError, http.client.HTTPException):
                said = ''
            raise BackendError(f'SwarmUI {path} returned HTTP {e.code}: {_mask(said, self._token)}') from None
        except (OSError, http.client.HTTPException) as e:
            raise BackendError(f'SwarmUI {path} unreachable: {_mask(str(e), self._token)}') from None
    def _post_json(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        raw = self._call(path, body)
        try:
            obj = json.loads(raw)
        except ValueError:
            raise BackendError(f'SwarmUI {path} returned invalid JSON') from None
        if not isinstance(obj, dict):
            raise BackendError(f'SwarmUI {path} returned a non-object JSON payload')
        if (err := obj.get('error')):
            raise BackendError(f'SwarmUI {path} error: {_mask(str(err), self._token)}')
        return obj
    def _get_session_id(self) -> str:
        _ = ((res := self._post_json('/API/GetNewSession', {})), (sid := res.get('session_id')))
        if not isinstance(sid, str) or not sid.strip():
            raise BackendError('SwarmUI /API/GetNewSession did not return a valid session_id')
        return sid.strip()
    def _fetch_artifact(self, ref: str) -> bytes:
        if ref.startswith('data:'):
            head, sep, b64 = ref.partition(',')
            if not sep or ';base64' not in head:
                raise BackendError('SwarmUI returned unsupported data URI')
            try:
                return base64.b64decode(b64, validate=True)
            except ValueError:
                raise BackendError('SwarmUI returned invalid base64 artifact') from None
        parsed = urllib.parse.urlsplit(ref)
        if parsed.scheme:
            base = urllib.parse.urlsplit(self.url)
            if (parsed.scheme, parsed.netloc) != (base.scheme, base.netloc):
                raise BackendError('SwarmUI returned an artifact URL on a different host; refused')
            path = parsed.path + (f'?{parsed.query}' if parsed.query else '')
        else:
            path = '/' + ref.lstrip('/')
        return self._call(path, body=None)
    def submit(self, job: JobSpec) -> RenderResult:
        self.check(job)
        ok, reason = self.availability()
        if not ok:
            raise BackendError(reason)
        _ = ((session_id := self._get_session_id()), (endpoint := self._endpoint(job)), (payload := {**self.workflow(job), 'session_id': session_id}), (res := self._post_json(
          endpoint, payload)), (items := (res.get('videos') or res.get('images') or ([res['video']] if isinstance(res.get('video'), str) else None))))
        if not isinstance(items, list) or not items or (not isinstance(items[0], str)):
            raise BackendError(f'SwarmUI {endpoint} returned no output media')
        raw = self._fetch_artifact(items[0])
        if not raw:
            raise BackendError(f'SwarmUI {endpoint} returned an empty media payload')
        _ = (self.out_dir.mkdir(parents=True, exist_ok=True), (ext := ('.mp4' if job.kind == 'video' else '.png')), (out := (self.out_dir / f'{job.id}{ext}')), (
          part := out.with_name(f'{out.name}.part')))
        try:
            _ = (part.write_bytes(raw), os.replace(part, out))
        finally:
            part.unlink(missing_ok=True)
        return RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata={'endpoint': endpoint, 'session_id': session_id})
