from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_serializer, model_validator

from reelforge.media import sha256_file, sha256_json

SHA256, CACHE_VERSION, SAFE_ID = ('^[0-9a-f]{64}$', 1, '^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$')
class BackendError(RuntimeError):
    pass
class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
class Quiet(Strict):
    NEW: ClassVar[frozenset[str]] = frozenset()
    @model_serializer(mode='wrap')
    def _leave_out(self, handler):
        return ((unused := {k for k in self.NEW if getattr(self, k) == type(self).model_fields[k].default}), {k: v for k, v in handler(self).items() if k not in unused})[-1]
class Versioned(Strict):
    SUPPORTED: ClassVar[int] = 1
    schema_version: int = Field(default=1, ge=1)
    @model_validator(mode='before')
    @classmethod
    def _version(cls, d):
        if isinstance(d, dict) and isinstance((v := d.get('schema_version', 1)), int) and (v > cls.SUPPORTED):
            raise ValueError(f'schema_version {v} of this {cls.__name__} is newer than ' + f'{cls.SUPPORTED}' + ', the latest this ReelForge reads; upgrade reelforge')
        return d
class SourceRef(Strict):
    path: Path
    sha256: str | None = Field(default=None, pattern=SHA256)
    in_s: float = Field(default=0, ge=0)
    asset_id: str | None = Field(default=None, pattern=SAFE_ID)
    @model_validator(mode='before')
    @classmethod
    def _path(cls, d):
        return {'path': d} if isinstance(d, (str, Path)) else d
    def errors(self) -> list[str]:
        return [f'missing {self.path.name}'] if not self.path.is_file() else [f'hash mismatch {self.path.name}'] if self.sha256 and sha256_file(self.path) != self.sha256 else []
class StartEndFrameSpec(Strict):
    start: Path
    start_sha256: str = Field(pattern=SHA256)
    end: Path | None = None
    end_sha256: str | None = Field(default=None, pattern=SHA256)
    @model_validator(mode='after')
    def _pair(self):
        if (self.end is None) != (self.end_sha256 is None):
            raise ValueError('end and end_sha256 must be given together')
        if self.end_sha256 == self.start_sha256:
            raise ValueError('start and end frames are identical')
        return self
    @classmethod
    def lock(cls, start, end=None) -> StartEndFrameSpec:
        return cls(start=start, start_sha256=sha256_file(start), end=end, end_sha256=sha256_file(end) if end else None)
    def errors(self) -> list[str]:
        out = []
        for slot, path, want in (('start', self.start, self.start_sha256), ('end', self.end, self.end_sha256)):
            if path is None:
                continue
            if not path.is_file():
                out.append(f'{slot} frame missing: {path.name}')
            else:
                _ = out.append(f'{slot} frame hash mismatch: {path.name}') if sha256_file(path) != want else None
        return out
class JobSpec(Quiet):
    id: str = Field(pattern=SAFE_ID)
    project: str = Field(pattern=SAFE_ID)
    kind: Literal['video', 'image', 'image_edit', 'scene3d', 'fx']
    prompt: str = ''
    negative_prompt: str = ''
    frames: StartEndFrameSpec | None = None
    edit_from: Path | None = None
    edit_from_sha256: str | None = Field(default=None, pattern=SHA256)
    width: int = Field(default=1080, ge=16, le=4096, multiple_of=2)
    height: int = Field(default=1920, ge=16, le=4096, multiple_of=2)
    fps: int = Field(default=24, ge=1, le=60)
    num_frames: int = Field(default=96, ge=1)
    seed: int = Field(default=0, ge=0, le=2 ** 32 - 1)
    params: dict[str, Any] = {}
    refs: tuple[SourceRef, ...] = ()
    NEW: ClassVar[frozenset[str]] = frozenset({'refs'})
    @model_validator(mode='after')
    def _edit(self):
        if (self.kind == 'image_edit') != (self.edit_from is not None) or (self.edit_from is None) != (self.edit_from_sha256 is None):
            raise ValueError('image_edit needs edit_from and edit_from_sha256; other kinds must not set them')
        return self
    def errors(self) -> list[str]:
        _ = ((out := (self.frames.errors() if self.frames else [])), out.append(f'edit_from missing or hash mismatch: {self.edit_from.name}') if self.edit_from and (not
          self.edit_from.is_file() or sha256_file(self.edit_from) != self.edit_from_sha256) else None)
        for ref in self.refs:
            out += ref.errors()
        return out
def cache_key(engine: str, job: JobSpec, workflow: Any) -> str:
    return ((data := job.model_dump(mode='json', exclude_defaults=True, exclude={'params': {'rights'}})), sha256_json({'cache_version': CACHE_VERSION, 'engine': engine, 'job':
      data, 'workflow': sha256_json(workflow)}))[-1]
class RenderResult(Strict):
    job_id: str
    backend: str
    status: Literal['planned', 'submitted', 'succeeded']
    outputs: tuple[Path, ...] = ()
    credits_spent: int = 0
    metadata: dict[str, Any] = {}
class RenderBackend(ABC):
    name: str
    kinds: frozenset[str]
    def validate(self, job: JobSpec) -> list[str]:
        return ([] if job.kind in self.kinds else [f'{self.name} cannot render kind {job.kind}']) + job.errors()
    def check(self, job: JobSpec) -> None:
        if (errors := self.validate(job)):
            raise BackendError(f'{job.id}: ' + '; '.join(errors))
    def workflow(self, job: JobSpec) -> Any:
        return None
    def rights(self, job: JobSpec) -> dict[str, str] | None:
        return None
    def resume(self, job: JobSpec) -> RenderResult | None:
        return None
    @abstractmethod
    def plan(self, job: JobSpec) -> RenderResult:
        pass
    @abstractmethod
    def submit(self, job: JobSpec) -> RenderResult:
        pass
