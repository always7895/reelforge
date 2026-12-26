"""words.json: when every word of the narration is spoken. The script is what viewers read; speech recognition only supplies the times.
Without a script, reelforge transcribe writes what it heard, and text_source says so.

A word is a run of letters and digits, or one Chinese or Japanese character. It carries its punctuation and the space after it, so the words of a line,
put together, are the line of the script. line_idx numbers the captions of a segment: the words of one line are on screen together.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from itertools import groupby
from typing import ClassVar, Literal

from pydantic import Field, model_validator

from reelforge.backends.base import SAFE_ID, Quiet, Strict, Versioned

SINGLE = re.compile(r"[\u2e80-\u2fff\u3005-\u3007\u3040-\u30ff\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003ffff]")  # written without spaces
STOP, PAUSE = "。！？!?；;…", "，、,：:"
MIN_WORD_S = 0.05   # longer than one frame at 24 fps
HOLD_S = 0.25       # a caption stays this long after its last word, unless the next one starts
LINE_UNITS = 16     # one Chinese character is 1 unit, one Latin letter 0.5
UNIT_S = 0.22       # speaking time of one unit of weight(), a rough average


class Word(Quiet):
    word: str = Field(pattern=r"\S")
    start_s: float = Field(ge=0, allow_inf_nan=False)
    end_s: float = Field(allow_inf_nan=False)
    segment_id: str = Field(pattern=SAFE_ID)
    line_idx: int = Field(default=0, ge=0)
    speaker: str = ""
    emphasis: bool = False
    NEW: ClassVar[frozenset[str]] = frozenset({"speaker", "emphasis"})

    @model_validator(mode="after")
    def _span(self):
        if self.end_s <= self.start_s:
            raise ValueError(f"word {self.word!r} ends before it starts")
        return self


class Words(Versioned, Quiet):
    timing_source: Literal["faster_whisper", "remote_asr", "script_estimated", "manual"]
    words: tuple[Word, ...] = Field(min_length=1)
    text_source: Literal["script", "recognized"] = "script"  # recognized: nobody has read it yet, see transcribe.py
    NEW: ClassVar[frozenset[str]] = frozenset({"text_source"})

    @model_validator(mode="after")
    def _order(self):
        for a, b in zip(self.words, self.words[1:]):
            if b.start_s < a.end_s - 1e-6:
                raise ValueError(f"word {b.word!r} starts before {a.word!r} ends")
        lines = [k for k, _ in groupby(self.words, key=lambda w: (w.segment_id, w.line_idx))]
        if len(set(lines)) != len(lines):
            raise ValueError("the words of a line must stand together")
        return self

    def cues(self, max_units: int = LINE_UNITS, *, max_words: int | None = None) -> list[Cue]:
        """One caption per line, or split into Hormozi burst cues of <= max_words words. Never overlaps the next cue."""
        if max_words is not None and max_words < 1:
            raise ValueError("max_words must be >= 1")
        groups = [tuple(g) for _, g in groupby(self.words, key=lambda w: (w.segment_id, w.line_idx))]
        if max_words is None:
            lines = groups
        else:
            lines = [g[i : i + max_words] for g in groups for i in range(0, len(g), max_words)]
        ends = [x[0].start_s for x in lines[1:]] + [math.inf]
        return [Cue(text=join(w.word for w in x), start_s=x[0].start_s, end_s=max(x[-1].end_s, min(x[-1].end_s + HOLD_S, after)), words=x) for x, after in zip(lines, ends)]


class Cue(Strict):
    text: str
    start_s: float
    end_s: float
    words: tuple[Word, ...]


def glue(words: Iterable[str]) -> list[str]:
    """The words with the space that belongs after each. Files written by hand may leave out the space between two Latin words."""
    out: list[str] = []
    for w in words:
        if out and not out[-1][-1].isspace() and not w[0].isspace() and not (unicodedata.east_asian_width(out[-1][-1]) in "WF" or unicodedata.east_asian_width(w[0]) in "WF"):
            out[-1] += " "
        out.append(w)
    return out


def join(words: Iterable[str]) -> str:
    return "".join(glue(words)).strip()


def tokenize(line: str) -> list[str]:
    """Words of one line. "".join() of the result is the line, with runs of white space made one space."""
    line = re.sub(r"\s+", " ", line).strip()
    out: list[str] = []
    prefix, open_word = "", False  # open_word: the last word is Latin and may go on
    for i, c in enumerate(line):
        kind = unicodedata.category(c)
        if c == " ":
            if prefix:
                prefix += c
            elif out:
                out[-1] += c
            open_word = False
        elif SINGLE.match(c) and kind[0] in "LN":
            out.append(prefix + c)
            prefix, open_word = "", False
        elif kind[0] in "LN":
            if open_word and not prefix:
                out[-1] += c
            else:
                out.append(prefix + c)
            prefix, open_word = "", True
        elif kind[0] == "M" and out and not prefix:
            out[-1] += c
        else:  # punctuation: opening marks belong to the word that follows, all others to the word before
            follows = i + 1 < len(line) and line[i + 1] != " "
            if prefix or not out or kind in ("Ps", "Pi") or out[-1][-1] == " " and follows:
                prefix += c
            else:
                out[-1] += c
            open_word = open_word and ord(c) < 0x2e80
    if prefix:
        if not out:
            raise ValueError(f"{line!r} has no word to speak")
        out[-1] += prefix
    return out


def spoken(text: str) -> str:
    """What two spellings of the same speech have in common: letters and digits, without case or width."""
    return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())


def match_keywords(words: Sequence[Word], keywords: Sequence[str] = ()) -> tuple[bool, ...]:
    """Mark words with Word.emphasis=True or matching any keyword/phrase in keywords (case/width/punctuation insensitive)."""
    flags = [bool(w.emphasis) for w in words]
    if not keywords or not words:
        return tuple(flags)
    norms = [spoken(w.word) for w in words]
    kw_norms = [k for kw in keywords if isinstance(kw, str) and (k := spoken(kw))]
    for kw in kw_norms:
        for i in range(len(words)):
            if not norms[i] or not kw.startswith(norms[i]):
                continue
            acc = ""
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
    return sum(1 if unicodedata.east_asian_width(c) in "WF" else 0.5 for c in token.rstrip())


def _ends(token: str, marks: str) -> bool:
    """The last mark counts, also in front of a closing quote or bracket."""
    last = token.rstrip().rstrip("」』）)\"'”’")[-1:]
    return bool(last) and last in marks


def script_lines(script: str) -> list[list[str]]:
    """Words of every caption: a new line in the script, the end of a sentence, or a line that is full. A long sentence is cut into even parts."""
    out: list[list[str]] = []
    for para in script.splitlines():
        rest: list[str] = []
        sentences = []
        for token in tokenize(para) if para.strip() else ():
            rest.append(token)
            if _ends(token, STOP) or token.endswith(" ") and _ends(token, "."):
                sentences.append(rest)
                rest = []
        for s in [*sentences, *([rest] if rest else [])]:
            while s:
                total = sum(map(_units, s))
                share, width, n = total / math.ceil(total / LINE_UNITS), 0.0, 0
                while n < len(s) and (n == 0 or width < share - 0.01 and width + _units(s[n]) <= LINE_UNITS):
                    width += _units(s[n])
                    n += 1
                    if total > LINE_UNITS and _ends(s[n - 1], PAUSE) and width >= share / 2:
                        break
                out.append(s[:n])
                s = s[n:]
    if not out:
        raise ValueError("the script is empty")
    return out


def weight(token: str) -> float:
    """Speaking time of a word in characters of Chinese. Latin words count by length, a stand-in for syllables."""
    return float(sum(1 for c in token if SINGLE.match(c))) or max(1.0, len(spoken(token)) / 3)


def pause(token: str) -> float:
    marks = token.rstrip()[-2:]
    return 1.5 if any(c in STOP or c == "." for c in marks) else 0.7 if any(c in PAUSE for c in marks) else 0.0


def speech_seconds(script: str, speed: float = 1.0) -> float:
    return sum(weight(t) + pause(t) for line in script_lines(script) for t in line) * UNIT_S / speed


def _place(script: str, spans: Sequence[tuple[float, float]], segment_id: str, start_s: float, end_s: float) -> list[Word]:
    """Words at these times, moved as little as needed: in order, inside start_s..end_s, none shorter than MIN_WORD_S."""
    lines = script_lines(script)
    n = len(spans)
    if end_s - start_s < 1e-4 * n:
        raise ValueError(f"segment {segment_id} ({end_s - start_s:.6f} s) is too short for {n} words")
    least = min(MIN_WORD_S, (end_s - start_s) / n)
    begin = [a for a, _ in spans]
    for i in range(n):
        begin[i] = max(begin[i], begin[i - 1] + least if i else start_s)
    for i in reversed(range(n)):
        begin[i] = min(begin[i], begin[i + 1] - least if i + 1 < n else end_s - least)
    stop = [min(max(b, begin[i] + least), begin[i + 1] if i + 1 < n else end_s) for i, (_, b) in enumerate(spans)]
    tokens = [(t, k) for k, line in enumerate(lines) for t in line]
    out: list[Word] = []
    prev_end = 0.0
    for idx, ((t, k), a, b) in enumerate(zip(tokens, begin, stop)):
        ra = max(round(a, 4), prev_end) if idx else round(a, 4)
        rb = max(round(b, 4), round(ra + 1e-4, 4))
        out.append(Word(word=t, start_s=ra, end_s=rb, segment_id=segment_id, line_idx=k))
        prev_end = rb
    return out


def estimate_words(script: str, segment_id: str, start_s: float, end_s: float) -> list[Word]:
    """Spread the words over the sound by length and punctuation. A guess: it knows nothing about the voice."""
    if end_s <= start_s:
        raise ValueError(f"segment {segment_id} has no length")
    tokens = [t for line in script_lines(script) for t in line]
    rests = [pause(t) for t in tokens[:-1]] + [0.0]
    unit = (end_s - start_s) / (sum(map(weight, tokens)) + sum(rests))
    spans, at = [], start_s
    for t, rest in zip(tokens, rests):
        spans.append((at, at + weight(t) * unit))
        at += (weight(t) + rest) * unit
    return _place(script, spans, segment_id, start_s, end_s)


def agreement(script: str, heard: Iterable[str]) -> float:
    """Share of the script that was recognized as written. Simplified against Traditional characters lowers it; a wrong recording brings it near 0."""
    a, b = spoken(script), spoken("".join(heard))
    return sum(m.size for m in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks()) / max(1, len(a))


def align_script_to_asr_words(script: str, asr_words: Iterable[tuple[str, float, float]], segment_id: str = "voice", start_s: float = 0.0,
                              end_s: float | None = None) -> list[Word]:
    """The script with the times of the recognized words. asr_words: (text, start, end) in seconds. Their text is used to find the place and never shown.

    Words that were recognized differently take the time of what was heard in their place, words that were missed the gap around them,
    and words that are not in the script are dropped."""
    heard, at = [], start_s  # (character, start, end)
    for text, a, b in asr_words:
        chars = spoken(text)
        a, at = max(a, at), max(a, b, at)
        heard += [(c, a + (at - a) * i / len(chars), a + (at - a) * (i + 1) / len(chars)) for i, c in enumerate(chars)]
    if not heard:
        raise ValueError("speech recognition found no words")
    end_s = max(at, start_s + MIN_WORD_S) if end_s is None else end_s
    if end_s <= start_s:
        raise ValueError(f"segment {segment_id} has no length")
    tokens = [t for line in script_lines(script) for t in line]
    owner = [i for i, t in enumerate(tokens) for _ in spoken(t)]
    times: list[tuple[float, float] | None] = [None] * len(owner)
    match = SequenceMatcher(None, "".join(map(spoken, tokens)), "".join(c for c, _, _ in heard), autojunk=False)
    for kind, i0, i1, j0, j1 in match.get_opcodes():
        if kind == "equal":
            times[i0:i1] = [(a, b) for _, a, b in heard[j0:j1]]
        elif kind == "replace":
            times[i0:i1] = _even(heard[j0][1], heard[j1 - 1][2], i1 - i0)
    i = 0
    while i < len(times):
        if times[i]:
            i += 1
            continue
        j = next((k for k in range(i, len(times)) if times[k]), len(times))
        left = times[i - 1][1] if i else start_s
        times[i:j] = _even(left, max(left, times[j][0]) if j < len(times) else max(left, end_s), j - i)
        i = j
    grouped: list[list[tuple[float, float]]] = [[] for _ in range(len(tokens))]
    for t, o in zip(times, owner):
        grouped[o].append(t)
    spans = []
    for own in grouped:
        spans.append((own[0][0], own[-1][1]) if own else (spans[-1][1], spans[-1][1]) if spans else (start_s, start_s))
    return _place(script, spans, segment_id, start_s, end_s)


def _even(a: float, b: float, n: int) -> list[tuple[float, float]]:
    return [(a + (b - a) * i / n, a + (b - a) * (i + 1) / n) for i in range(n)]
