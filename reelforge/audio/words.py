from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import unicodedata
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from itertools import groupby
from pathlib import Path
from typing import ClassVar, Literal

import numpy as np
from pydantic import Field, model_validator

from reelforge import memory
from reelforge.backends.base import SAFE_ID, BackendError, Quiet, Strict, Versioned
from reelforge.media import run, tool

SINGLE = re.compile('[\\u2e80-\\u2fff\\u3005-\\u3007\\u3040-\\u30ff\\u31f0-\\u31ff\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff\\U00020000-\\U0003ffff]')
STOP, PAUSE = ('。！？!?；;…', '，、,：:')
MIN_WORD_S, HOLD_S, LINE_UNITS, UNIT_S = (0.05, 0.25, 16, 0.22)
class Word(Quiet):
    word: str = Field(pattern='\\S')
    start_s: float = Field(ge=0, allow_inf_nan=False)
    end_s: float = Field(allow_inf_nan=False)
    segment_id: str = Field(pattern=SAFE_ID)
    line_idx: int = Field(default=0, ge=0)
    speaker: str = ''
    emphasis: bool = False
    NEW: ClassVar[frozenset[str]] = frozenset({'speaker', 'emphasis'})
    @model_validator(mode='after')
    def _span(self):
        if self.end_s <= self.start_s:
            raise ValueError(f'word {self.word!r} ends before it starts')
        return self
class Words(Versioned, Quiet):
    timing_source: Literal['faster_whisper', 'remote_asr', 'script_estimated', 'manual']
    words: tuple[Word, ...] = Field(min_length=1)
    text_source: Literal['script', 'recognized'] = 'script'
    NEW: ClassVar[frozenset[str]] = frozenset({'text_source'})
    @model_validator(mode='after')
    def _order(self):
        for a, b in zip(self.words, self.words[1:]):
            if b.start_s < a.end_s - 1e-06:
                raise ValueError(f'word {b.word!r} starts before {a.word!r} ends')
        lines = [k for k, _ in groupby(self.words, key=lambda w: (w.segment_id, w.line_idx))]
        if len(set(lines)) != len(lines):
            raise ValueError('the words of a line must stand together')
        return self
    def cues(self, max_units: int=LINE_UNITS, *, max_words: int | None=None) -> list[Cue]:
        if max_words is not None and max_words < 1:
            raise ValueError('max_words must be >= 1')
        return ((groups := [tuple(g) for _, g in groupby(self.words, key=lambda w: (w.segment_id, w.line_idx))]), (lines := (groups if max_words is None else [g[i:i + max_words]
          for g in groups for i in range(0, len(g), max_words)])), (ends := ([x[0].start_s for x in lines[1:]] + [math.inf])), [Cue(text=join(w.word for w in x), start_s=x[0]
          .start_s, end_s=max(x[-1].end_s, min(x[-1].end_s + HOLD_S, after)), words=x) for x, after in zip(lines, ends)])[-1]
class Cue(Strict):
    text: str
    start_s: float
    end_s: float
    words: tuple[Word, ...]
def glue(words: Iterable[str]) -> list[str]:
    out = []
    for w in words:
        if out and (not out[-1][-1].isspace()) and (not w[0].isspace()) and (not (unicodedata.east_asian_width(out[-1][-1]) in 'WF' or unicodedata.east_asian_width(w[0]) in 'WF')):
            out[-1] += ' '
        out.append(w)
    return out
def join(words: Iterable[str]) -> str:
    return ''.join(glue(words)).strip()
def tokenize(line: str) -> list[str]:
    _ = ((line := re.sub('\\s+', ' ', line).strip()), (out := []))
    prefix, open_word = ('', False)
    for i, c in enumerate(line):
        kind = unicodedata.category(c)
        if c == ' ':
            if prefix:
                prefix += c
            elif out:
                out[-1] += c
            open_word = False
        elif SINGLE.match(c) and kind[0] in 'LN':
            out.append(prefix + c)
            prefix, open_word = ('', False)
        elif kind[0] in 'LN':
            if open_word and (not prefix):
                out[-1] += c
            else:
                out.append(prefix + c)
            prefix, open_word = ('', True)
        elif kind[0] == 'M' and out and (not prefix):
            out[-1] += c
        else:
            follows = i + 1 < len(line) and line[i + 1] != ' '
            if prefix or not out or kind in ('Ps', 'Pi') or (out[-1][-1] == ' ' and follows):
                prefix += c
            else:
                out[-1] += c
            open_word = open_word and ord(c) < 11904
    if prefix:
        if not out:
            raise ValueError(f'{line!r} has no word to speak')
        out[-1] += prefix
    return out
def spoken(text: str) -> str:
    return ''.join(c for c in unicodedata.normalize('NFKC', text).casefold() if c.isalnum())
def match_keywords(words: Sequence[Word], keywords: Sequence[str]=()) -> tuple[bool, ...]:
    flags = [bool(w.emphasis) for w in words]
    if not keywords or not words:
        return tuple(flags)
    _ = ((norms := [spoken(w.word) for w in words]), (kw_norms := [k for kw in keywords if isinstance(kw, str) and (k := spoken(kw))]))
    for kw in kw_norms:
        for i in range(len(words)):
            if not norms[i] or not kw.startswith(norms[i]):
                continue
            acc = ''
            for j in range(i, len(words)):
                if not norms[j]:
                    continue
                acc += norms[j]
                if acc == kw:
                    for idx in range(i, j + 1):
                        flags[idx] = True
                    break
                if not kw.startswith(acc):
                    break
    return tuple(flags)
def _units(token: str) -> float:
    return sum(1 if unicodedata.east_asian_width(c) in 'WF' else 0.5 for c in token.rstrip())
def _ends(token: str, marks: str) -> bool:
    return ((last := token.rstrip().rstrip('」』）)"\'”’')[-1:]), bool(last) and last in marks)[-1]
def script_lines(script: str) -> list[list[str]]:
    out = []
    for para in script.splitlines():
        _ = ((rest := []), (sentences := []))
        for token in tokenize(para) if para.strip() else ():
            rest.append(token)
            if _ends(token, STOP) or (token.endswith(' ') and _ends(token, '.')):
                _ = (sentences.append(rest), (rest := []))
        for s in [*sentences, *([rest] if rest else [])]:
            while s:
                total = sum(map(_units, s))
                share, width, n = (total / math.ceil(total / LINE_UNITS), 0.0, 0)
                while n < len(s) and (n == 0 or (width < share - 0.01 and width + _units(s[n]) <= LINE_UNITS)):
                    width += _units(s[n])
                    n += 1
                    if total > LINE_UNITS and _ends(s[n - 1], PAUSE) and (width >= share / 2):
                        break
                _ = (out.append(s[:n]), (s := s[n:]))
    if not out:
        raise ValueError('the script is empty')
    return out
def weight(token: str) -> float:
    return float(sum(1 for c in token if SINGLE.match(c))) or max(1.0, len(spoken(token)) / 3)
def pause(token: str) -> float:
    return ((marks := token.rstrip()[-2:]), 1.5 if any(c in STOP or c == '.' for c in marks) else 0.7 if any(c in PAUSE for c in marks) else 0.0)[-1]
def speech_seconds(script: str, speed: float=1.0) -> float:
    return sum(weight(t) + pause(t) for line in script_lines(script) for t in line) * UNIT_S / speed
def _place(script: str, spans: Sequence[tuple[float, float]], segment_id: str, start_s: float, end_s: float) -> list[Word]:
    _ = ((lines := script_lines(script)), (n := len(spans)))
    if end_s - start_s < 0.0001 * n:
        raise ValueError(f'segment {segment_id} ({end_s - start_s:.6f} s) is too short for {n} words')
    _ = ((least := min(MIN_WORD_S, (end_s - start_s) / n)), (begin := [a for a, _ in spans]))
    for i in range(n):
        begin[i] = max(begin[i], begin[i - 1] + least if i else start_s)
    for i in reversed(range(n)):
        begin[i] = min(begin[i], begin[i + 1] - least if i + 1 < n else end_s - least)
    _ = ((stop := [min(max(b, begin[i] + least), begin[i + 1] if i + 1 < n else end_s) for i, (_, b) in enumerate(spans)]), (tokens := [(t, k) for k, line in enumerate(lines) for
      t in line]), (out := []), (prev_end := 0.0))
    for idx, ((t, k), a, b) in enumerate(zip(tokens, begin, stop)):
        _ = ((ra := (max(round(a, 4), prev_end) if idx else round(a, 4))), (rb := max(round(b, 4), round(ra + 0.0001, 4))), out.append(Word(word=t, start_s=ra, end_s=rb,
          segment_id=segment_id, line_idx=k)), (prev_end := rb))
    return out
def estimate_words(script: str, segment_id: str, start_s: float, end_s: float) -> list[Word]:
    if end_s <= start_s:
        raise ValueError(f'segment {segment_id} has no length')
    _ = ((tokens := [t for line in script_lines(script) for t in line]), (rests := ([pause(t) for t in tokens[:-1]] + [0.0])), (unit := ((end_s - start_s) / (sum(map(weight,
      tokens)) + sum(rests)))))
    spans, at = ([], start_s)
    for t, rest in zip(tokens, rests):
        spans.append((at, at + weight(t) * unit))
        at += (weight(t) + rest) * unit
    return _place(script, spans, segment_id, start_s, end_s)
def agreement(script: str, heard: Iterable[str]) -> float:
    a, b = (spoken(script), spoken(''.join(heard)))
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / max(1, len(a))
def align_script_to_asr_words(script: str, asr_words: Iterable[tuple[str, float, float]], segment_id: str='voice', start_s: float=0.0, end_s: float | None=None) -> list[Word]:
    heard, at = ([], start_s)
    for text, a, b in asr_words:
        chars, (a, at) = (spoken(text), (max(a, at), max(a, b, at)))
        heard += [(c, a + (at - a) * i / len(chars), a + (at - a) * (i + 1) / len(chars)) for i, c in enumerate(chars)]
    if not heard:
        raise ValueError('speech recognition found no words')
    end_s = max(at, start_s + MIN_WORD_S) if end_s is None else end_s
    if end_s <= start_s:
        raise ValueError(f'segment {segment_id} has no length')
    _ = ((tokens := [t for line in script_lines(script) for t in line]), (owner := [i for i, t in enumerate(tokens) for _ in spoken(t)]), (times := ([None] * len(owner))), (
      match := SequenceMatcher(None, ''.join(map(spoken, tokens)), ''.join((c for c, _, _ in heard)), autojunk=False)))
    for kind, i0, i1, j0, j1 in match.get_opcodes():
        if kind == 'equal':
            times[i0:i1] = [(a, b) for _, a, b in heard[j0:j1]]
        elif kind == 'replace':
            times[i0:i1] = _even(heard[j0][1], heard[j1 - 1][2], i1 - i0)
    i = 0
    while i < len(times):
        if times[i]:
            i += 1
            continue
        _ = ((j := next((k for k in range(i, len(times)) if times[k]), len(times))), (left := (times[i - 1][1] if i else start_s)))
        times[i:j] = _even(left, max(left, times[j][0]) if j < len(times) else max(left, end_s), j - i)
        i = j
    return ((grouped := [[] for _ in range(len(tokens))]), [grouped[o].append(t) for t, o in zip(times, owner)], (spans := []), [spans.append((own[0][0], own[-1][1]) if own else (
      spans[-1][1], spans[-1][1]) if spans else (start_s, start_s)) for own in grouped], _place(script, spans, segment_id, start_s, end_s))[-1]
def _even(a: float, b: float, n: int) -> list[tuple[float, float]]:
    return [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]
RATE, MIN_AGREEMENT = (16000, 0.3)
def language(script: str) -> str | None:
    return 'ja' if re.search('[\u3040-ヿ]', script) else 'ko' if re.search('[가-힣]', script) else 'zh' if re.search('[一-鿿]', script) else None
def samples(audio) -> np.ndarray:
    return ((raw := run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', str(audio), '-map', '0:a:0', '-ac', '1', '-ar', str(RATE), '-f', 'f32le', '-']).stdout), np.frombuffer(
      raw, '<f4'))[-1]
def sounding(x: np.ndarray) -> tuple[float, float]:
    return ((on := np.flatnonzero(np.abs(x) > max(0.003, np.abs(x).max(initial=0) * 0.03))), (float(on[0] / RATE), float((on[-1] + 1) / RATE)) if len(on) > RATE * 0.05 else (0.0,
      len(x) / RATE))[-1]
class ScriptTimingEstimator:
    timing_source = 'script_estimated'
    def words(self, script: str, audio, segment_id: str='voice') -> list[Word]:
        return estimate_words(script, segment_id, *sounding(samples(audio)))
class FasterWhisperAligner:
    timing_source = 'faster_whisper'
    def __init__(self, model: str='small'):
        self.name, self._model = (model, None)
        self._proc: subprocess.Popen | None = None
        self._proc_log = None
        self._proc_model: str = ''
    @staticmethod
    def installed() -> bool:
        return importlib.util.find_spec('faster_whisper') is not None
    def _effective_model(self) -> str:
        return 'tiny' if memory.low() and self.name == 'small' else self.name
    def close(self) -> None:
        p, self._proc = (self._proc, None)
        log, self._proc_log = (self._proc_log, None)
        self._proc_model = ''
        if p is not None:
            try:
                _ = (p.stdin.close() if p.stdin else None, p.wait(timeout=5))
            except Exception:
                _ = (p.kill(), p.wait(timeout=5))
            finally:
                for stream in (p.stdout, p.stderr):
                    if stream is not None and hasattr(stream, 'close'):
                        try:
                            stream.close()
                        except OSError:
                            pass
        if log is not None:
            try:
                log.close()
            except OSError:
                pass
    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
    def words(self, script: str, audio, segment_id: str='voice') -> list[Word]:
        return self._apart(script, audio, segment_id) if memory.low() else self.recognize(script, audio, segment_id)
    def _ensure_child(self, model_name: str) -> subprocess.Popen:
        if self._proc is not None and self._proc.poll() is None and (self._proc_model == model_name):
            return self._proc
        _ = (self.close(), (env := (os.environ | {'PYTHONPATH': os.pathsep.join(x for x in (str(Path(__file__).resolve().parents[2]), os.environ.get('PYTHONPATH')) if x)})), (
          log := tempfile.TemporaryFile()))
        try:
            proc = subprocess.Popen([sys.executable, '-P', '-c', 'from reelforge.audio.asr import child; child()'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
              env=env)
        except Exception:
            log.close()
            raise
        return (setattr(self, '_proc', proc), setattr(self, '_proc_log', log), setattr(self, '_proc_model', model_name), proc)[-1]
    def _apart(self, script: str, audio, segment_id: str) -> list[Word]:
        _ = ((model_name := self._effective_model()), (proc := self._ensure_child(model_name)))
        assert proc.stdin is not None and proc.stdout is not None
        ask = json.dumps({'model': model_name, 'script': script, 'audio': str(Path(audio).resolve()), 'segment_id': segment_id}) + '\n'
        try:
            _ = (proc.stdin.write(ask.encode('utf-8')), proc.stdin.flush(), (line := proc.stdout.readline()))
        except OSError as e:
            self.close()
            raise BackendError(f'speech recognition worker failed: {e}') from None
        if not line:
            err = ''
            if self._proc_log is not None:
                try:
                    _ = (self._proc_log.seek(0), (err := self._proc_log.read().decode('utf-8', 'replace')[-300:]))
                except OSError:
                    err = ''
            _ = ((rc := proc.wait(timeout=5)), self.close())
            raise BackendError(f'speech recognition ended with code {rc}: {err}')
        answer = json.loads(line.decode('utf-8'))
        if 'error' in answer:
            raise BackendError(answer['error'])
        return [Word(**w) for w in answer['words']]
    def recognize(self, script: str, audio, segment_id: str='voice') -> list[Word]:
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise BackendError('faster-whisper is not installed: pip install faster-whisper, or use align: estimated') from e
        _ = ((model_name := self._effective_model()), setattr(self, '_model', self._model or WhisperModel(model_name, device='cpu', compute_type='int8')), (sound := samples(audio)
          ))
        parts, _ = self._model.transcribe(sound, language=language(script), word_timestamps=True)
        heard = [(w.word, w.start, w.end) for p in parts for w in p.words or ()]
        if (share := agreement(script, (w[0] for w in heard))) < MIN_AGREEMENT:
            raise BackendError(f'{segment_id}: only {share:.0%} of the script was recognized; is this the right recording?')
        return align_script_to_asr_words(script, heard, segment_id, 0.0, len(sound) / RATE)
def child() -> None:
    _ = ((sink := os.fdopen(os.dup(1), 'w', encoding='utf-8')), os.dup2(2, 1), setattr(sys, 'stdout', sys.stderr), (aligners := {}))
    try:
        for raw_line in sys.stdin.buffer:
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            try:
                _ = ((q := json.loads(raw_line)), (m := q['model']), (al := aligners.get(m)))
                if al is None:
                    _ = ((al := FasterWhisperAligner(m)), aligners.__setitem__(m, al))
                answer = {'words': [w.model_dump() for w in al.recognize(q['script'], q['audio'], q['segment_id'])]}
            except BackendError as e:
                answer = {'error': str(e)}
            except Exception as e:
                answer = {'error': f'{type(e).__name__}: {e}'[:400]}
            _ = (sink.write(json.dumps(answer) + '\n'), sink.flush())
    finally:
        sink.close()
