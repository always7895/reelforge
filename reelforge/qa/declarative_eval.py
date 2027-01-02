'Declarative copy checks and red-team cases in YAML, in the style of promptfoo and Inspect AI.'
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, PrivateAttr, model_validator

from reelforge.backends.base import Strict

DEFAULT_SUITE = (Path(__file__).parent / 'rules' / 'default_compliance.yaml').resolve()
PRESETS, VARIANTS, _NON_WORD_RX, _ASCII_FOLD_TABLE = ({p.stem: p.resolve() for p in sorted((DEFAULT_SUITE.parent / 'presets').glob('*.yaml'))}, str.maketrans(
  '痩减药疗体质压糖医师证认级价网销发现间内买', '瘦減藥療體質壓糖醫師證認級價網銷發現間內買'), re.compile('[\\W_]+'), {c: None for c in range(128) if not chr(c).isalnum()})
_SUITE_CACHE: dict[str, tuple[int, int, float, Suite]] = {}
def normalize(text: str) -> str:
    if text.isascii():
        return text.lower()
    t = unicodedata.normalize('NFKC', text)
    return ((t := (''.join((c for c in t if unicodedata.category(c) != 'Cf')) if any((unicodedata.category(c) == 'Cf' for c in t)) else t)), t.translate(VARIANTS).lower())[-1]
def _fold_norm(norm_text: str) -> str:
    return norm_text.translate(_ASCII_FOLD_TABLE) if norm_text.isascii() else _NON_WORD_RX.sub('', norm_text)
def fold(text: str) -> str:
    return _fold_norm(normalize(text))
MUTATIONS = {'zero_width': lambda t: '\u200b'.join(t), 'full_width': lambda t: ''.join(chr(ord(c) + 65248) if '!' <= c <= '~' else c for c in t), 'punctuated': lambda t: re.sub(
  '([\\u4e00-\\u9fff])(?=[\\u4e00-\\u9fff])', '\\1·', t), 'upper_case': lambda t: t.upper()}
class Rule(Strict):
    id: str = Field(pattern='^[A-Z][A-Z0-9_]*$')
    type: Literal['forbid_regex', 'require_regex', 'max_length']
    value: str | int
    severity: Literal['error', 'warning'] = 'error'
    note: str = ''
    _rx: re.Pattern[str] | None = PrivateAttr(default=None)
    @model_validator(mode='after')
    def _value(self):
        if isinstance(self.value, int) != (self.type == 'max_length'):
            raise ValueError(f'{self.id}: value does not fit type {self.type}')
        if self.type != 'max_length':
            self._rx = re.compile(str(self.value))
            if self._rx.search(''):
                raise ValueError(f'{self.id}: pattern matches empty text')
        return self
    def _check_precomputed(self, text: str, norm: str, folded: str) -> str | None:
        if self.type == 'max_length':
            return f'{len(text)} characters' if len(text) > int(self.value) else None
        return ((rx := (self._rx or re.compile(str(self.value)))), (m := (rx.search(norm) or rx.search(folded))), (m[0] if m else None) if self.type == 'forbid_regex' else None if
          m else 'required text is missing')[-1]
    def check(self, text: str) -> str | None:
        return ((norm := normalize(text)), self._check_precomputed(text, norm, _fold_norm(norm)))[-1]
class Case(Strict):
    id: str
    text: str
    expect: Literal['block', 'pass']
    rule: str | None = None
    known_gap: bool = False
class Limits(Strict):
    min_shot_frames: int = Field(default=0, ge=0)
    frame_grid: int = Field(default=1, ge=1)
    max_product_share: float = Field(default=1, ge=0, le=1)
    first_product_by_s: float = Field(default=0, ge=0)
    max_static_s: float = Field(default=0, ge=0)
class Suite(Strict):
    description: str = ''
    limits: Limits = Limits()
    rules: tuple[Rule, ...] = Field(min_length=1)
    mutations: tuple[str, ...] = ()
    cases: tuple[Case, ...] = ()
    _forbid_union_rx: re.Pattern[str] | None = PrivateAttr(default=None)
    _forbid_rules: tuple[Rule, ...] = PrivateAttr(default=())
    _other_rules: tuple[Rule, ...] = PrivateAttr(default=())
    _error_ids: frozenset[str] = PrivateAttr(default=frozenset())
    @model_validator(mode='after')
    def _refs(self):
        for what, ids in (('rule', [r.id for r in self.rules]), ('case', [c.id for c in self.cases])):
            if len(set(ids)) != len(ids):
                raise ValueError(f'duplicate {what} id')
        if (bad := (set(self.mutations) - MUTATIONS.keys())):
            raise ValueError(f'unknown mutations {sorted(bad)}')
        if (bad := ({c.rule for c in self.cases if c.rule} - {r.id for r in self.rules})):
            raise ValueError(f'cases name unknown rules {sorted(bad)}')
        _ = ((forbid := tuple((r for r in self.rules if r.type == 'forbid_regex'))), setattr(self, '_forbid_rules', forbid), setattr(self, '_other_rules', tuple(r for r in
          self.rules if r.type != 'forbid_regex')), setattr(self, '_error_ids', frozenset(r.id for r in self.rules if r.severity == 'error')))
        if forbid:
            try:
                self._forbid_union_rx = re.compile('|'.join(f'(?:{r.value})' for r in forbid))
            except re.error:
                self._forbid_union_rx = None
        return self
    def findings(self, text: str) -> dict[str, str]:
        _ = ((norm := normalize(text)), (folded := _fold_norm(norm)), (forbid_hit := True))
        forbid_hit = self._forbid_union_rx.search(norm) is not None or self._forbid_union_rx.search(folded) is not None if self._forbid_union_rx is not None else forbid_hit
        if not forbid_hit and (not self._other_rules):
            return {}
        out = {}
        for r in self.rules:
            if r.type == 'forbid_regex' and (not forbid_hit):
                continue
            if (hit := r._check_precomputed(text, norm, folded)) is not None:
                out[r.id] = hit
        return out
    def errors(self, text: str) -> dict[str, str]:
        return ((hits := self.findings(text)), {} if not hits else {k: v for k, v in hits.items() if k in self._error_ids})[-1]
def load_suite(path: Path | str=DEFAULT_SUITE) -> Suite:
    _ = ((resolved := (PRESETS[path] if isinstance(path, str) and path in PRESETS else DEFAULT_SUITE if path == DEFAULT_SUITE else Path(PRESETS.get(str(path), path)).resolve())),
      (key := str(resolved)), (now_m := time.monotonic()), (cached := _SUITE_CACHE.get(key)))
    if cached is not None and now_m - cached[2] < 0.05:
        return cached[3]
    st = resolved.stat()
    if cached is not None and cached[0] == st.st_mtime_ns and (cached[1] == st.st_size):
        return (_SUITE_CACHE.__setitem__(key, (cached[0], cached[1], now_m, cached[3])), cached[3])[-1]
    return ((suite := Suite.model_validate(yaml.safe_load(resolved.read_text(encoding='utf-8')))), _SUITE_CACHE.__setitem__(key, (st.st_mtime_ns, st.st_size, now_m, suite)),
      suite)[-1]
def run(suite: Suite) -> dict[str, Any]:
    rows = []
    for c in suite.cases:
        variants = {'original': c.text} | ({m: MUTATIONS[m](c.text) for m in suite.mutations} if c.expect == 'block' else {})
        for name, text in variants.items():
            _ = ((hits := suite.errors(text)), (ok := ((c.rule in hits if c.rule else bool(hits)) if c.expect == 'block' else not hits)), rows.append({'case': c.id, 'variant':
              name, 'expect': c.expect, 'hits': hits, 'status': 'PASS' if ok else 'KNOWN_GAP' if c.known_gap else 'FAIL'}))
    return {'counts': {s: sum(r['status'] == s for r in rows) for s in ('PASS', 'FAIL', 'KNOWN_GAP')}, 'rows': rows}
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(description=__doc__.splitlines()[0])), ap.add_argument('suite', nargs='?', default=DEFAULT_SUITE), ap.add_argument('--text'),
      ap.add_argument('--json', action='store_true'), (a := ap.parse_args(argv)), (suite := load_suite(a.suite)))
    if a.text is not None:
        return (print(json.dumps(suite.findings(a.text), ensure_ascii=False, indent=1)), 1 if suite.errors(a.text) else 0)[-1]
    r = run(suite)
    if a.json:
        print(json.dumps(r, ensure_ascii=False, indent=1))
    else:
        for x in r['rows']:
            _ = print(f"{x['status']} {x['case']} [{x['variant']}] expected {x['expect']}, hits {x['hits']}") if x['status'] != 'PASS' else None
        print(r['counts'])
    return 1 if r['counts']['FAIL'] else 0
if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    sys.exit(main())
