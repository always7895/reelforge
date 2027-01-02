'Local text or image to video through Hugging Face Diffusers: Wan 2.1, LTX-Video, HunyuanVideo, CogVideoX.'
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from reelforge.media import Encoder, probe

from .base import BackendError, JobSpec, RenderBackend, RenderResult, Strict
from .registry import known_model, model

ENGINES = {'wan': (50, 5.0, {'text': ('WanPipeline', 'Wan-AI/Wan2.1-T2V-1.3B-Diffusers', '0fad780a534b6463e45facd96134c9f345acfa5b'), 'start': ('WanImageToVideoPipeline',
  'Wan-AI/Wan2.1-I2V-14B-480P-Diffusers', 'b184e23a8a16b20f108f727c902e769e873ffc73'), 'start_end': ('WanImageToVideoPipeline', 'Wan-AI/Wan2.1-FLF2V-14B-720P-diffusers',
  '17c30769b1e0b5dcaa1799b117bf20a9c31f59d7')}), 'ltx': (40, 3.0, dict.fromkeys(('text', 'start', 'start_end'), ('LTXConditionPipeline', 'Lightricks/LTX-Video-0.9.5',
  'e58e28c39631af4d1468ee57a853764e11c1d37e'))), 'hunyuan': (50, 6.0, {'text': ('HunyuanVideoPipeline', 'hunyuanvideo-community/HunyuanVideo',
  'e8c2aaa66fe3742a32c11a6766aecbf07c56e773'), 'start': ('HunyuanVideoImageToVideoPipeline', 'hunyuanvideo-community/HunyuanVideo-I2V', 'fb9d287ef02fe6d39f2e23df6dcec1294e6c28d2')
  }), 'cogvideox': (50, 6.0, {'text': ('CogVideoXPipeline', 'zai-org/CogVideoX-5b', '8fc5b281006c82b82d34fd2543d2f0ebb4e7e321'), 'start': ('CogVideoXImageToVideoPipeline',
  'zai-org/CogVideoX-5b-I2V', 'a6f0f4858a8395e7429d82493864ce92bf73af11')})}
class DiffusersParams(Strict):
    engine: str = 'wan'
    steps: int | None = Field(default=None, ge=1, le=200)
    guidance: float | None = Field(default=None, ge=0, le=30)
    offload: Literal['model', 'sequential', 'none', 'cpu'] = 'model'
    model: str = ''
    @field_validator('engine')
    @classmethod
    def _engine(cls, v):
        return known_model('diffusers_local', v)
def mode(job: JobSpec) -> str:
    return 'text' if not job.frames else 'start_end' if job.frames.end else 'start'
def recipe(job: JobSpec) -> dict:
    p = DiffusersParams(**job.params)
    steps, guidance, modes = ENGINES[p.engine]
    (cls, repo, revision), call = (modes[mode(job)], {'prompt': job.prompt, 'negative_prompt': job.negative_prompt or None, 'width': job.width, 'height': job.height, 'num_frames':
      job.num_frames, 'num_inference_steps': p.steps or steps, 'guidance_scale': guidance if p.guidance is None else p.guidance})
    if p.engine == 'ltx':
        call['frame_rate'] = job.fps
    return {'engine': p.engine, 'mode': mode(job), 'pipeline': cls, 'model': p.model or repo, 'revision': None if p.model else revision, 'offload': p.offload, 'seed': job.seed,
      'call': call}
class DiffusersLocalBackend(RenderBackend):
    name = 'diffusers_local'
    kinds = frozenset({'video'})
    def __init__(self, out_dir: Path, python: str | None=None, timeout_s: float=6 * 3600):
        self.out_dir, self.timeout_s = (Path(out_dir).resolve(), timeout_s)
        self.python = python or os.environ.get('REELFORGE_DIFFUSERS_PYTHON') or sys.executable
    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        try:
            p = DiffusersParams(**job.params)
        except (ValueError, TypeError) as e:
            return [*out, str(e)]
        family, modes = (model('diffusers_local', {'engine': p.engine}), ENGINES[p.engine][-1])
        grid, step = (family.grid, family.step)
        return (out.append('prompt is empty') if not job.prompt.strip() else None, out.append(f'size {job.width}x{job.height} must be a multiple of {grid}') if job.width % grid or
          job.height % grid else None, out.append(f'num_frames {job.num_frames} must be {step}n+1') if job.num_frames % step != 1 else None, out.append(
          f'{p.engine} has no end-frame model; use wan or ltx') if mode(job) not in modes else None, out)[-1]
    def command(self, job: JobSpec) -> list[str]:
        return [self.python, '-m', 'reelforge.backends.diffusers_local', str(self.out_dir / f'{job.id}.job.json'), '--out', str(self.out_dir / f'{job.id}.mp4'), '--run']
    def workflow(self, job: JobSpec) -> dict:
        return recipe(job)
    def plan(self, job: JobSpec) -> RenderResult:
        return (self.check(job), RenderResult(job_id=job.id, backend=self.name, status='planned', metadata={'recipe': recipe(job), 'command': self.command(job)}))[-1]
    def submit(self, job: JobSpec) -> RenderResult:
        from .registry import local_gpu_disabled
        meta = self.plan(job).metadata
        if meta['recipe'].get('offload') != 'cpu' and local_gpu_disabled():
            raise BackendError('diffusers_local blocked because local GPU is disabled')
        self.out_dir.mkdir(parents=True, exist_ok=True)
        out, job_file, log = (self.out_dir / f'{job.id}{x}' for x in ('.mp4', '.job.json', '.log'))
        _ = (job_file.write_text(job.model_dump_json(), encoding='utf-8', newline='\n'), (root := str(Path(__file__).resolve().parents[2])), (env := {**os.environ, 'PYTHONPATH':
          os.pathsep.join(x for x in (root, os.environ.get('PYTHONPATH')) if x)}))
        with open(log, 'wb') as f:
            code = subprocess.run(meta['command'], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, timeout=self.timeout_s).returncode
        if code:
            raise BackendError(f"diffusers run failed with code {code}: {log.read_text('utf-8', 'replace')[-400:].strip()}")
        if (got := probe(out)['frames']) != job.num_frames:
            raise BackendError(f'rendered {got} frames, expected {job.num_frames}')
        return RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata=meta)
def render(job: JobSpec, out: Path) -> None:
    import diffusers
    import numpy as np
    import torch
    from PIL import Image, ImageOps
    r = recipe(job)
    source, parts = ({'revision': r['revision']}, {})
    if r['engine'] == 'wan':
        parts['vae'] = diffusers.AutoencoderKLWan.from_pretrained(r['model'], subfolder='vae', torch_dtype=torch.float32, **source)
    _ = ((pipe := getattr(diffusers, r['pipeline']).from_pretrained(r['model'], torch_dtype=torch.bfloat16, **source, **parts)), pipe.vae.enable_tiling())
    if r['offload'] == 'model':
        pipe.enable_model_cpu_offload()
    else:
        _ = pipe.enable_sequential_cpu_offload() if r['offload'] == 'sequential' else pipe.to('cuda' if r['offload'] == 'none' else 'cpu')
    def picture(path):
        with Image.open(path) as im:
            return ImageOps.fit(im.convert('RGB'), (job.width, job.height), Image.Resampling.LANCZOS)
    call = {k: v for k, v in r['call'].items() if v is not None}
    if job.frames:
        start, end = (picture(job.frames.start), picture(job.frames.end) if job.frames.end else None)
        if r['engine'] == 'ltx':
            from diffusers.pipelines.ltx.pipeline_ltx_condition import LTXVideoCondition
            call['conditions'] = [LTXVideoCondition(image=start, frame_index=0)] + ([LTXVideoCondition(image=end, frame_index=job.num_frames - 1)] if end else [])
        else:
            call['image'] = start
            if end:
                call['last_image'] = end
    frames = pipe(**call, generator=torch.Generator('cpu').manual_seed(r['seed']), output_type='np').frames[0]
    if len(frames) != job.num_frames:
        raise BackendError(f'model returned {len(frames)} frames, expected {job.num_frames}')
    with Encoder(out, job.width, job.height, job.fps) as enc:
        _ = [enc.write(np.rint(np.clip(f, 0, 1) * 255).astype(np.uint8)[..., ::-1].tobytes()) for f in frames]
def main(argv=None) -> int:
    return ((ap := argparse.ArgumentParser(description=__doc__.splitlines()[0])), ap.add_argument('job', type=Path), ap.add_argument('--out', type=Path, required=True),
      ap.add_argument('--run', action='store_true'), (a := ap.parse_args(argv)), (job := JobSpec.model_validate_json(a.job.read_text(encoding='utf-8'))), DiffusersLocalBackend(
      a.out.parent).check(job), render(job, a.out) if a.run else print(json.dumps(recipe(job), ensure_ascii=False, indent=1)), 0)[-1]
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main())
