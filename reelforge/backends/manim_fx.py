'Data, math and infographic animation through Manim Community (CPU). 9:16 and 16:9.'
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from reelforge import requirement
from reelforge.media import probe, sha256_file

from .base import BackendError, JobSpec, RenderBackend, RenderResult, Strict
from .threejs_fx import HEX, SIZES

SCENES = Path(__file__).with_name('manim_scenes.py')
class ManimSpec(Strict):
    kind: Literal['bars', 'line', 'steps', 'formula', 'graph', 'code_walkthrough']
    title: str = Field(min_length=1, max_length=80)
    labels: tuple[str, ...] = Field(min_length=1, max_length=16)
    values: tuple[float, ...] = ()
    edges: tuple[tuple[int, int], ...] = ()
    language: str = Field(default='', max_length=24)
    highlights: tuple[int, ...] = ()
    notes: tuple[str, ...] = ()
    unit: str = Field(default='', max_length=8)
    source: str = ''
    aspect: Literal['9:16', '16:9'] = '9:16'
    fps: int = Field(default=24, ge=1, le=60)
    frames: int = Field(default=96, ge=12, le=20000)
    background: str = Field(default='#101418', pattern=HEX)
    ink: str = Field(default='#F4F6F8', pattern=HEX)
    accent: str = Field(default='#4FC3F7', pattern=HEX)
    font: str = Field(default='', max_length=80)
    @model_validator(mode='after')
    def _data(self):
        n = len(self.labels)
        if self.kind != 'code_walkthrough':
            if n > 12:
                raise ValueError(f'{self.kind} accepts at most 12 labels')
            if any(not x.strip() for x in self.labels):
                raise ValueError('a label is empty')
        elif not any(x.strip() for x in self.labels):
            raise ValueError('code_walkthrough needs at least one non-empty line')
        if self.kind in ('bars', 'line'):
            if len(self.values) != n:
                raise ValueError(f'{n} labels for {len(self.values)} values')
            if not all(abs(v) < float('inf') for v in self.values) or not any(self.values):
                raise ValueError('values must be finite and not all zero')
            if self.kind == 'bars' and min(self.values) < 0:
                raise ValueError('bars start at zero, so values cannot be negative; use line')
            if self.kind == 'line' and len(self.values) < 2:
                raise ValueError('a line needs two values')
        elif self.values:
            raise ValueError(f'{self.kind} does not use values')
        if self.kind == 'graph':
            if n < 2:
                raise ValueError('a graph needs at least two nodes')
            if len(self.edges) > 32:
                raise ValueError('a graph accepts at most 32 edges')
            for u, v in self.edges:
                if not (0 <= u < n and 0 <= v < n) or u == v:
                    raise ValueError(f'invalid graph edge ({u}, {v}) for {n} nodes')
        elif self.edges:
            raise ValueError(f'{self.kind} does not use edges')
        if self.kind == 'code_walkthrough':
            for idx in self.highlights:
                if not 0 <= idx < n:
                    raise ValueError(f'highlight index {idx} out of range for {n} lines')
            step_n = len(self.highlights) if self.highlights else sum(bool(x.strip()) for x in self.labels)
            if self.notes and len(self.notes) != step_n:
                raise ValueError(f'{len(self.notes)} notes for {step_n} spotlight steps')
        elif self.language or self.highlights or self.notes:
            raise ValueError(f'{self.kind} does not use language, highlights, or notes')
        min_steps = (len(self.highlights) if self.highlights else sum(bool(x.strip()) for x in self.labels)) if self.kind == 'code_walkthrough' else n
        if self.frames < 6 + 2 * min_steps:
            raise ValueError('too few frames for this many labels')
        return self
    def resolve(self) -> dict:
        width, height = SIZES[self.aspect]
        data = {**self.model_dump(mode='json'), 'width': width, 'height': height}
        if self.kind == 'graph' and (not self.edges):
            data['edges'] = [[i, i + 1] for i in range(len(self.labels) - 1)]
        if self.kind == 'code_walkthrough' and (not self.highlights):
            data['highlights'] = [i for i, ln in enumerate(self.labels) if ln.strip()]
        return data
def command(spec: ManimSpec, folder, python: str | None=None) -> list[str]:
    (w, h), python = (SIZES[spec.aspect], python or os.environ.get('REELFORGE_MANIM_PYTHON') or sys.executable)
    return [python, '-m', 'manim', 'render', str(Path(folder) / 'scene.py'), 'DataScene', '--resolution', f'{w},{h}', '--fps', str(spec.fps), '--format', 'mp4', '--media_dir',
      str(Path(folder) / 'media'), '--output_file', 'clip', '--disable_caching', '--progress_bar', 'none']
def render(spec: ManimSpec, out, python: str | None=None, timeout_s: float=3600) -> None:
    _ = ((out := Path(out).resolve()), out.parent.mkdir(parents=True, exist_ok=True))
    with tempfile.TemporaryDirectory() as t:
        _ = ((folder := Path(t)), shutil.copyfile(SCENES, folder / 'scene.py'), (folder / 'spec.json').write_text(json.dumps(spec.resolve(), ensure_ascii=False), encoding='utf-8')
          , (p := subprocess.run(command(spec, folder, python), capture_output=True, stdin=subprocess.DEVNULL, cwd=folder, timeout=timeout_s, env={**os.environ, 'PYTHONUTF8': '1'}
          )), (made := [f for f in (folder / 'media').rglob('clip.mp4') if 'partial_movie_files' not in f.parts]))
        if p.returncode or len(made) != 1:
            _ = ((log := (p.stdout + p.stderr).decode('utf-8', 'replace')), (hint := (f"; install it with pip install {requirement('manim')}" if 'No module named manim' in
              log else '; kind formula needs LaTeX on PATH' if spec.kind == 'formula' and (not shutil.which('latex')) else '')))
            raise BackendError(f'Manim exit code {p.returncode}{hint}: {log[-600:].strip()}')
        info = probe(made[0])
        if (info['width'], info['height'], info['frames']) != (*SIZES[spec.aspect], spec.frames):
            raise BackendError(f"Manim made {info['width']}x{info['height']}, {info['frames']} frames; expected {spec.frames}")
        shutil.move(made[0], out)
class ManimBackend(RenderBackend):
    name = 'manim'
    kinds = frozenset({'fx'})
    def __init__(self, out_dir: Path, python: str | None=None):
        self.out_dir, self.python = (Path(out_dir), python)
    def spec(self, job: JobSpec) -> ManimSpec:
        aspect = next((a for a, size in SIZES.items() if size == (job.width, job.height)), None)
        if aspect is None:
            raise ValueError(f'size {job.width}x{job.height} is not one of {list(SIZES.values())}')
        return ManimSpec(**{**job.params, 'aspect': aspect, 'fps': job.fps, 'frames': job.num_frames})
    def validate(self, job: JobSpec) -> list[str]:
        out = super().validate(job)
        try:
            self.spec(job)
        except (ValueError, TypeError) as e:
            out.append(str(e))
        return out
    def workflow(self, job: JobSpec) -> str:
        return sha256_file(SCENES)
    def plan(self, job: JobSpec) -> RenderResult:
        return (self.check(job), (spec := self.spec(job)), RenderResult(job_id=job.id, backend=self.name, status='planned', metadata={'spec': spec.resolve(), 'command': command(
          spec, '<work folder>', self.python)}))[-1]
    def submit(self, job: JobSpec) -> RenderResult:
        meta, out = (self.plan(job).metadata, self.out_dir / f'{job.id}.mp4')
        return (render(self.spec(job), out, self.python), RenderResult(job_id=job.id, backend=self.name, status='succeeded', outputs=(out,), metadata=meta))[-1]
def main(argv=None) -> int:
    return ((ap := argparse.ArgumentParser(description=__doc__.splitlines()[0])), ap.add_argument('chart', type=Path), ap.add_argument('--out', type=Path), (a := ap.parse_args(
      argv)), (spec := ManimSpec.model_validate_json(a.chart.read_text(encoding='utf-8'))), render(spec, a.out) if a.out else print(json.dumps({'spec': spec.resolve(), 'command':
      command(spec, '<work folder>')}, ensure_ascii=False, indent=1)), 0)[-1]
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main())
