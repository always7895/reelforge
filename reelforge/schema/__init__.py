from __future__ import annotations

import importlib as _importlib
from collections.abc import Iterable, Iterator
from typing import ClassVar, Literal

from pydantic import Field, field_validator, model_validator

from reelforge.backends.base import SAFE_ID, SHA256, Quiet, SourceRef, Strict, Versioned
from reelforge.backends.registry import SOURCE, known
from reelforge.qa.declarative_eval import Suite

IntendedUse = Literal['commercial', 'noncommercial']
def reported(use: str) -> Literal['forbidden', 'unknown']:
    return 'forbidden' if use == 'forbidden' else 'unknown'
class Rights(Strict):
    asset_id: str = Field(pattern=SAFE_ID)
    source_url: str = ''
    creator: str = ''
    license_id: str = ''
    license_url: str = ''
    commercial_use: Literal['allowed', 'forbidden', 'unknown'] = 'unknown'
    attribution: str = ''
class Asset(Quiet, Rights):
    sha256: str = Field(pattern=SHA256)
    role: Literal['film', 'clip', 'keyframe', 'audio', 'model3d']
    origin: Literal['generated', 'synthesized', 'provided', 'assembled']
    provider: str = ''
    retrieved_at: str = ''
    model: str = ''
    workflow_sha256: str = ''
    caveat: str = ''
    parents: tuple[str, ...] = ()
    motion_evidence: str = ''
    consent_recorded: bool | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({'caveat', 'motion_evidence', 'consent_recorded'})
class Provenance(Versioned):
    brief_id: str = ''
    intended_use: IntendedUse = 'commercial'
    assets: tuple[Asset, ...] = ()
    @model_validator(mode='after')
    def _refs(self):
        ids = [a.asset_id for a in self.assets]
        if len(set(ids)) != len(ids):
            raise ValueError('duplicate asset_id')
        if (bad := ({p for a in self.assets for p in a.parents} - set(ids))):
            raise ValueError(f'unknown parents {sorted(bad)}')
        return self
    def film(self, sha256: str) -> Asset | None:
        return next((a for a in self.assets if a.sha256 == sha256 and a.role == 'film'), None)
    def closure(self, asset_ids: Iterable[str]) -> list[Asset]:
        by_id, todo, seen = ({a.asset_id: a for a in self.assets}, list(asset_ids), {})
        while todo:
            if (k := todo.pop()) not in seen:
                seen[k] = by_id[k]
                todo += by_id[k].parents
        return [seen[k] for k in sorted(seen)]
    def problems(self, sha256: str) -> list[str]:
        film = self.film(sha256)
        if film is None:
            return ['this film is not listed in provenance.json']
        if self.intended_use == 'noncommercial':
            return []
        return [f'{a.asset_id}: commercial use {a.commercial_use}' for a in self.closure([film.asset_id]) if a.commercial_use != 'allowed']
def combined(parts: Iterable[Asset]) -> Literal['allowed', 'forbidden', 'unknown']:
    return ((uses := {a.commercial_use for a in parts}), 'forbidden' if 'forbidden' in uses else 'unknown' if 'unknown' in uses else 'allowed')[-1]
class Character(Quiet):
    id: str = Field(pattern=SAFE_ID)
    name: str = Field(min_length=1)
    look: str = Field(min_length=1)
    voice: str = ''
    reference_image: SourceRef | None = None
    style_anchor: SourceRef | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({'reference_image', 'style_anchor'})
    def asset_ids(self) -> dict[str, str]:
        out = {}
        if self.reference_image:
            out['reference_image'] = self.reference_image.asset_id or f'char-{self.id}-ref'
        if self.style_anchor:
            out['style_anchor'] = self.style_anchor.asset_id or f'char-{self.id}-style'
        return out
class Product(Strict):
    id: str = Field(pattern=SAFE_ID)
    name: str = Field(min_length=1)
    approved_text: tuple[str, ...] = ()
class DialogueLine(Strict):
    character: str
    text: str = Field(min_length=1)
    on_screen: bool = True
class ShotSpec(Strict):
    id: str = Field(pattern=SAFE_ID)
    first: int = Field(ge=0)
    last: int = Field(ge=0)
    backend: str
    scene: str = Field(min_length=1)
    picture: str = Field(min_length=1)
    cause: str = Field(min_length=1)
    characters: tuple[str, ...] = ()
    product: str | None = None
    dialogue: tuple[DialogueLine, ...] = ()
    card: str = ''
    @field_validator('backend')
    @classmethod
    def _backend(cls, v):
        return known(v, SOURCE)
    @property
    def frames(self) -> int:
        return self.last - self.first + 1
    @model_validator(mode='after')
    def _check(self):
        if self.last < self.first:
            raise ValueError(f'{self.id} ends before it starts')
        if (bad := [d.character for d in self.dialogue if d.on_screen and d.character not in self.characters]):
            raise ValueError(f'{self.id}: on-screen speakers {bad} are not in the shot')
        return self
class EpisodeSpec(Strict):
    id: str = Field(pattern=SAFE_ID)
    title: str = Field(min_length=1)
    total_frames: int = Field(ge=1)
    shots: tuple[ShotSpec, ...] = Field(min_length=1)
    description: str = ''
    @model_validator(mode='after')
    def _cover(self):
        at = 0
        for s in self.shots:
            if s.first != at:
                raise ValueError(f'{s.id} starts at {s.first}, expected {at}')
            at = s.last + 1
        if at != self.total_frames:
            raise ValueError(f'shots cover {at} frames, episode declares {self.total_frames}')
        if len({s.id for s in self.shots}) != len(self.shots):
            raise ValueError('duplicate shot id')
        return self
    def copy_texts(self) -> Iterator[tuple[str, str]]:
        yield ('title', self.title)
        if self.description:
            yield ('description', self.description)
        for s in self.shots:
            if s.card:
                yield (f'{s.id} card', s.card)
            for i, d in enumerate(s.dialogue):
                yield (f'{s.id} line {i + 1}', d.text)
class SeriesBible(Quiet):
    title: str = Field(min_length=1)
    fps: int = Field(default=24, ge=1, le=60)
    characters: tuple[Character, ...] = ()
    products: tuple[Product, ...] = ()
    scenes: dict[str, str]
    episodes: tuple[EpisodeSpec, ...] = Field(min_length=1)
    style_anchor: SourceRef | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({'style_anchor'})
    @model_validator(mode='after')
    def _refs(self):
        chars, prods = ({c.id for c in self.characters}, {p.id for p in self.products})
        for what, xs, unique in (('character', self.characters, chars), ('product', self.products, prods), ('episode', self.episodes, {e.id for e in self.episodes})):
            if len(unique) != len(xs):
                raise ValueError(f'duplicate {what} id')
        for e in self.episodes:
            for s in e.shots:
                where = f'{e.id}/{s.id}'
                if s.scene not in self.scenes:
                    raise ValueError(f'{where}: unknown scene {s.scene}')
                if (bad := ({*s.characters, *(d.character for d in s.dialogue)} - chars)):
                    raise ValueError(f'{where}: unknown characters {sorted(bad)}')
                if s.product is not None and s.product not in prods:
                    raise ValueError(f'{where}: unknown product {s.product}')
        return self
    def prompt(self, episode: str, shot: str) -> str:
        return ((s := next((s for e in self.episodes if e.id == episode for s in e.shots if s.id == shot))), (looks := [f'{c.name}: {c.look}' for c in self.characters if c.id in
          s.characters]), ' '.join(x.rstrip('. ') + '.' for x in [s.picture, f'Motion: {s.cause}', f'Setting: {self.scenes[s.scene]}', *looks]))[-1]
class Finding(Strict):
    where: str
    rule: str
    detail: str
    severity: Literal['error', 'warning'] = 'error'
def check_series(series: SeriesBible, suite: Suite) -> list[Finding]:
    (lim, out), severity, approved = ((suite.limits, []), {r.id: r.severity for r in suite.rules}, {p.id: p.approved_text for p in series.products})
    for e in series.episodes:
        for where, text in e.copy_texts():
            out += [Finding(where=f'{e.id} {where}', rule=r, detail=hit, severity=severity[r]) for r, hit in suite.findings(text).items()]
        for s in e.shots:
            _ = ((where := f'{e.id} {s.id}'), out.append(Finding(where=where, rule='MIN_SHOT', detail=f'{s.frames} frames, minimum {lim.min_shot_frames}')) if s.frames <
              lim.min_shot_frames else None, out.append(Finding(where=where, rule='FRAME_GRID', detail=f'starts at {s.first}, grid {lim.frame_grid}')) if
              s.first % lim.frame_grid else None, out.append(Finding(where=where, rule='CARD_TEXT', detail=f'{s.card!r} is not approved wording')) if s.product and s.card and
              approved[s.product] and (s.card not in approved[s.product]) else None)
        _ = ((shots := [s for s in e.shots if s.product]), (share := (sum(s.frames for s in shots) / e.total_frames)), out.append(Finding(where=e.id, rule='PRODUCT_SHARE',
          detail=f'{share:.0%}, maximum {lim.max_product_share:.0%}')) if share > lim.max_product_share else None, out.append(Finding(where=e.id, rule='FIRST_PRODUCT',
          detail=f'no product within {lim.first_product_by_s:g} s')) if lim.first_product_by_s and (not shots or shots[0].first > lim.first_product_by_s * series.fps) else None)
    return out
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
