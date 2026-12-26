"""The voiceover of a brief: its fields, the sound of every segment, and the narration track and words of one film."""
from __future__ import annotations

import json
import wave
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal, NamedTuple

import numpy as np
from pydantic import Field, model_validator

from reelforge import plugins
from reelforge.backends.base import SAFE_ID, BackendError, Quiet, SourceRef, Strict
from reelforge.backends.threejs_fx import HEX
from reelforge.media import AudioDurationMismatchError, atomic_write_json, sha256_file, sha256_json
from reelforge.post.master_assembler import Backing, preset

from . import voice_setup
from .asr import FasterWhisperAligner, ScriptTimingEstimator
from .tts import PROVIDERS, RATE, BreezyVoiceTTSProvider, ExternalCLITTSProvider, KokoroSubprocessTTSProvider, PrerecordedAudioProvider, TTSProvider
from .words import Word, tokenize


class Segment(Quiet):
    """One piece of narration. It speaks inside its shot, or inside start_s..end_s of the film."""
    id: str = Field(pattern=SAFE_ID)
    text: str = Field(pattern=r"\S")  # what is spoken and what viewers read
    shot_id: str | None = None       # a hook belongs to one variant, so this is also how A and B get their own narration
    start_s: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    end_s: float | None = Field(default=None, allow_inf_nan=False)
    voice: str = Field(default="", pattern=r"^([^\s-].*)?$")
    speed: float = Field(default=1.0, ge=0.5, le=2)
    provider: str = "auto"  # auto: your file, else your command, else kokoro, else the voice of "reelforge voice install". Others: prerecorded, or a name from PROVIDERS
    audio_path: SourceRef | None = None
    second_line: str = ""  # the same in a second language, shown under the captions while the segment lasts. It is not spoken and not timed by word
    speaker: str = ""  # optional Character.id for multi-speaker dialogue; falls back to Character.voice when segment.voice is empty
    pre_lap_s: float = Field(default=0.0, ge=0.0, le=0.5, allow_inf_nan=False)   # J-Cut: audio pre-lap before visual cut
    tail_over_s: float = Field(default=0.0, ge=0.0, le=0.5, allow_inf_nan=False)  # L-Cut: audio tail-over after visual cut
    voice_instruction: str = ""  # optional per-segment emotion/delivery direction (Qwen3-TTS, CosyVoice3, Chatterbox)
    NEW: ClassVar[frozenset[str]] = frozenset({"second_line", "speaker", "pre_lap_s", "tail_over_s", "voice_instruction"})

    @model_validator(mode="after")
    def _check(self):
        plugins.load()
        if self.provider not in (names := ("auto", "prerecorded", *PROVIDERS)):
            raise ValueError(f"unknown voice provider {self.provider}; choose {', '.join(names)}")
        span = (self.start_s, self.end_s)
        if (self.shot_id is None) == (span == (None, None)) or None in span and span != (None, None):
            raise ValueError(f"segment {self.id} needs either shot_id, or start_s and end_s")
        if self.start_s is not None and self.end_s <= self.start_s:
            raise ValueError(f"segment {self.id} ends before it starts")
        if self.audio_path and (self.provider not in ("auto", "prerecorded") or self.voice or self.speed != 1 or self.audio_path.in_s):
            raise ValueError(f"segment {self.id} has a recording, so provider, voice, speed and in_s do not apply")
        if self.provider == "prerecorded" and not self.audio_path:
            raise ValueError(f"segment {self.id} needs audio_path")
        for line in self.text.splitlines():
            if line.strip():
                tokenize(line)  # raises when there is nothing to speak
        return self

    @property
    def asset_id(self) -> str:
        """Its name in provenance.json."""
        return self.audio_path and self.audio_path.asset_id or f"voice-{self.id}"


class Ducking(Strict):
    """How far the music steps back while somebody speaks. The voice is brought to one level first, so the threshold fits every recording."""
    bed_db: float = Field(default=-6, ge=-40, le=6)            # level of music and effects at all times
    threshold_db: float = Field(default=-38, ge=-60, le=0)
    ratio: float = Field(default=4, ge=1, le=20)
    attack_ms: float = Field(default=20, ge=5, le=2000)        # shorter clicks
    release_ms: float = Field(default=350, ge=20, le=9000)


class Captions(Quiet):
    """{"preset": "bold_pop"} fills in backing, word_motion and size; fields next to it win."""
    position: Literal["top", "center", "bottom"] = "bottom"
    size: float = Field(default=0.06, ge=0.03, le=0.2)
    color: str = Field(default="#FFFFFF", pattern=HEX)
    highlight_color: str = Field(default="#FFC83D", pattern=HEX)  # the word that is spoken
    backing: Backing = "edge_band"
    word_motion: Literal["none", "pop", "spring_pop", "pill_sweep"] = "none"  # pop/spring_pop: spoken word jumps; pill_sweep: rounded highlight pill
    speaker_colors: dict[str, str] | None = None  # optional speaker_id -> #RRGGBB map for multi-speaker captions
    keywords: tuple[str, ...] = ()                # optional power-words highlighted with keyword_color (or highlight_color)
    keyword_color: str | None = Field(default=None, pattern=HEX)
    max_words_per_cue: int | None = Field(default=None, ge=1, le=12)  # Hormozi burst mode (e.g. 2-3 words/cue); None preserves line grouping
    NEW: ClassVar[frozenset[str]] = frozenset({"word_motion", "speaker_colors", "keywords", "keyword_color", "max_words_per_cue"})

    _preset = model_validator(mode="before")(preset)


class Voiceover(Quiet):
    segments: tuple[Segment, ...] = Field(min_length=1)
    align: Literal["auto", "faster_whisper", "estimated"] = "auto"  # auto: faster-whisper when it is installed and works
    asr_model: str = "small"
    ducking: Ducking = Ducking()
    captions: Captions | None = Captions()  # null: only the .srt and .ass files, nothing burned into the picture

    @model_validator(mode="after")
    def _ids(self):
        ids = [s.id for s in self.segments]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate segment id")
        return self


def provider(s: Segment) -> TTSProvider:
    if s.audio_path:
        return PrerecordedAudioProvider(s.audio_path)
    if s.provider != "auto":
        return PROVIDERS[s.provider]()
    if (own := ExternalCLITTSProvider()).command:
        return own
    if (kokoro := KokoroSubprocessTTSProvider()).python:
        return kokoro
    if voice_setup.installed():
        return BreezyVoiceTTSProvider()
    raise BackendError("no voice: run reelforge voice install, give the segment an audio_path, or set REELFORGE_TTS_COMMAND or REELFORGE_KOKORO_PYTHON (see reelforge doctor)")


class PackedSegment(NamedTuple):
    """Packed timing for one segment sharing a shot: audio span plus non-overlapping karaoke card end."""
    audio_start_s: float
    audio_end_s: float
    card_end_s: float


def resolve_segment_voice(segment: Segment, characters: Mapping[str, Any] | Iterable[Any] | None = None) -> str:
    """Resolve effective TTS voice for a segment: explicit segment.voice wins, else matching Character.voice via segment.speaker."""
    if segment.voice:
        return segment.voice
    if not segment.speaker or not characters:
        return ""
    if isinstance(characters, Mapping):
        ch = characters.get(segment.speaker)
        if ch is None:
            return ""
        return str((ch.get("voice", "") if isinstance(ch, Mapping) else getattr(ch, "voice", "")) or "")
    for ch in characters:
        cid = ch.get("id") if isinstance(ch, Mapping) else getattr(ch, "id", None)
        if cid == segment.speaker:
            return str((ch.get("voice", "") if isinstance(ch, Mapping) else getattr(ch, "voice", "")) or "")
    return ""


def pack_shot_segments(
    shot_segments: Sequence[Segment | str],
    wav_durations: Mapping[str, float] | Sequence[float],
    shot_start_s: float,
    shot_end_s: float,
    fps: int,
) -> list[PackedSegment]:
    """Sequentially pack k segments sharing one shot_id with gap = max(0.12, 2 / fps) seconds.

    Raises AudioDurationMismatchError (a ValueError subclass) reporting exact overflow seconds when
    sum(durs) + gap * (k - 1) > (shot_end_s - shot_start_s) + 0.05.
    Returns (audio_start_s, audio_end_s, card_end_s) per segment where card_end_s extends to
    next_start - 1/fps (or shot_end_s for the last segment) to prevent Words.cues() HOLD_S=0.25s overlap.
    """
    if fps <= 0:
        raise ValueError("fps must be positive")
    if shot_end_s <= shot_start_s:
        raise ValueError("shot_end_s must be greater than shot_start_s")
    if not shot_segments:
        return []
    ids = [s.id if hasattr(s, "id") else str(s) for s in shot_segments]
    if isinstance(wav_durations, Mapping):
        durs = [float(wav_durations[sid]) for sid in ids]
    else:
        durs = [float(d) for d in wav_durations]
    if len(durs) != len(ids):
        raise ValueError("wav_durations length must match shot_segments")
    if any(d < 0 for d in durs):
        raise ValueError("wav_durations must be non-negative")

    k = len(durs)
    shot_dur = float(shot_end_s - shot_start_s)
    gap = max(0.12, 2.0 / fps)
    needed = sum(durs) + gap * (k - 1)
    if needed > shot_dur + 0.05:
        overflow = needed - shot_dur
        raise AudioDurationMismatchError(
            f"shot segments ({', '.join(ids)}) last {needed:.2f} s in a {shot_dur:.2f} s shot "
            f"(overflow {overflow:.2f} s); shorten the text, raise speed, or lengthen the shot"
        )

    packed: list[PackedSegment] = []
    cur = float(shot_start_s)
    frame_s = 1.0 / fps
    for i, dur in enumerate(durs):
        if cur >= float(shot_end_s) - 1e-6:
            overflow = max(needed - shot_dur, cur + dur - float(shot_end_s))
            raise AudioDurationMismatchError(
                f"shot segment {ids[i]} starts at {cur:.2f} s, at or past shot end {shot_end_s:.2f} s "
                f"(overflow {overflow:.2f} s); shorten preceding text, raise speed, or lengthen the shot"
            )
        audio_start = cur
        audio_end = min(float(shot_end_s), cur + dur)
        next_start = cur + dur + gap
        card_end = float(shot_end_s) if i == k - 1 else min(float(shot_end_s), next_start - frame_s)
        packed.append(PackedSegment(audio_start_s=audio_start, audio_end_s=audio_end, card_end_s=card_end))
        cur = next_start
    return packed


def synthesize(s: Segment, folder: Path, *, voice: str | None = None) -> Path:
    """The sound of a segment. A finished one is kept until its text, voice, speed, instruction or engine changes."""
    eff_voice = s.voice if voice is None else voice
    p, out, mark = provider(s), folder / f"{s.id}.wav", folder / f"{s.id}.json"
    instr = s.voice_instruction.strip()
    key_payload: dict[str, Any] = {
        "provider": p.name, "engine": p.key(), "text": s.text, "voice": eff_voice, "speed": s.speed,
        "source": sha256_file(s.audio_path.path) if s.audio_path else "",
    }
    if instr:
        key_payload["voice_instruction"] = instr
    key = sha256_json(key_payload)
    old = json.loads(mark.read_text(encoding="utf-8")) if mark.is_file() else {}
    if not out.is_file() or old != {"key": key, "wav": sha256_file(out)}:
        if instr and callable(speak_instruct := getattr(p, "speak_instruct", None)):
            speak_instruct(s.text, out, eff_voice, s.speed, instr)
        else:
            p.speak(s.text, out, eff_voice, s.speed)
        atomic_write_json(mark, {"key": key, "wav": sha256_file(out)})
    return out


class Timer:
    """Word times of a segment, from its start. The recognition model is loaded once."""

    def __init__(self, vo: Voiceover):
        self.vo, self.asr = vo, FasterWhisperAligner(vo.asr_model)

    def close(self) -> None:
        self.asr.close()

    def words(self, s: Segment, wav: Path) -> tuple[list[Word], str, str]:
        """(words, timing source, why the times are only estimated)"""
        why = "asked for"
        if s.provider == "silent":  # recognition invents words in silence
            why = "silent placeholder"
        elif self.vo.align == "faster_whisper" or self.vo.align == "auto" and self.asr.installed():
            try:
                return self.asr.words(s.text, wav, s.id), self.asr.timing_source, ""
            except Exception as e:  # no network for the model, a broken install, a recording it cannot read
                if self.vo.align == "faster_whisper":
                    raise e if isinstance(e, BackendError) else BackendError(f"faster-whisper: {type(e).__name__}: {e}") from e
                why = f"faster-whisper: {type(e).__name__}: {e}"[:300]
        elif self.vo.align == "auto":
            why = "faster-whisper is not installed"
        estimate = ScriptTimingEstimator()
        return estimate.words(s.text, wav, s.id), estimate.timing_source, why


def track(clips: Iterable[tuple[float, Path]], seconds: float, out: Path) -> Path:
    """The narration of one film as a WAV of its length: (start, clip from synthesize()) pairs."""
    mix = np.zeros(round(seconds * RATE), np.int32)
    for start, clip in clips:
        with wave.open(str(clip), "rb") as f:
            x = np.frombuffer(f.readframes(f.getnframes()), "<i2")
        at = round(start * RATE)
        if at < 0:
            x = x[-at:]
            at = 0
        if at >= len(mix) or len(x) == 0:
            continue
        x = x[:len(mix) - at]
        mix[at:at + len(x)] += x
    with wave.open(str(out), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(np.clip(mix, -32768, 32767).astype("<i2").tobytes())
    return out
