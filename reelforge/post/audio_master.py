"""Sound master: a synthesized score with a hit on every cut, music that steps back under a voice, gain and limiting to a loudness target, measured
after AAC encoding."""
from __future__ import annotations

import re
import subprocess
import tempfile
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar, Literal

import numpy as np
from pydantic import Field, model_validator

from reelforge.audio.sfx_synth import KIND_MATERIAL, SfxKind, synthesize_sfx
from reelforge.audio.voiceover import Ducking
from reelforge.backends.base import Quiet, SourceRef
from reelforge.media import AudioDurationMismatchError, Encoder, audio_seconds, run, tool
from reelforge.qa.audio_realism_gate import CEILINGS, analyze_waveform, check_foley, resolve_material

RATE = 48000
CHUNK_FRAMES = 5 * RATE  # 5-second fixed streaming window (~1.9 MB float32 / ~3.8 MB float64 stereo) to prevent long-form OOM
VOICE_DB = -20.0  # RMS of the voice while it speaks, before the master gain
ScoreMood = Literal["neutral", "epic_brass_pad", "upbeat_pulse", "airy_acoustic", "playful_pluck"]
SCORE_MOODS: tuple[str, ...] = ("neutral", "epic_brass_pad", "upbeat_pulse", "airy_acoustic", "playful_pluck")


class ShotFoley(Quiet):
    """One Foley cue attached to a shot or time offset: either an sfx_synth preset or a provided audio stem."""
    kind: SfxKind | None = None
    source: SourceRef | None = None
    material: str = ""
    at_s: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)
    seconds: float = Field(default=0.5, ge=0.1, le=10.0, allow_inf_nan=False)
    gain_dbfs: float | None = Field(default=None, ge=-60.0, le=0.0, allow_inf_nan=False)
    seed: int = Field(default=42, ge=0, le=2**32 - 1)
    shot_id: str | None = None
    source_name: str = ""
    align: Literal["start", "end_at_cut"] = "start"  # end_at_cut: cue ends right at at_s (cut frame)
    NEW: ClassVar[frozenset[str]] = frozenset({"shot_id", "source_name", "align"})

    @model_validator(mode="after")
    def _check(self):
        if (self.kind is None) == (self.source is None):
            raise ValueError("ShotFoley needs either kind or source, not both")
        if self.material:
            resolve_material(self.material)
        return self


def _load_stereo_f32(path: Path) -> np.ndarray:
    """Load an audio file as 48 kHz stereo float32 samples of shape (n, 2)."""
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                if w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() in (1, 2):
                    raw = w.readframes(w.getnframes())
                    x = np.frombuffer(raw, "<i2").reshape(-1, w.getnchannels()).astype(np.float32) / 32768.0
                    return np.repeat(x, 2, axis=1) if w.getnchannels() == 1 else x
        except (wave.Error, EOFError):
            pass
    raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(p), "-map", "0:a:0", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "-"]).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, 2).copy()


def _load_mono_f32(path: Path) -> np.ndarray:
    """Load an audio file as 48 kHz mono float32 samples."""
    return _load_stereo_f32(path).mean(axis=1)


def _score_chunk(
    mood: ScoreMood,
    start: int,
    end: int,
    total_n: int,
    cut_samples: list[tuple[int, np.ndarray]],
) -> np.ndarray:
    """Render one streaming window [start, end) of shape (end - start, 2) float32 with O(CHUNK_FRAMES) RAM."""
    m = end - start
    t = np.arange(start, end, dtype=np.float64) / RATE
    if mood == "neutral":
        pad = sum(np.sin(2 * np.pi * f * t + p) * a for f, p, a in ((110, 0, 0.5), (164.81, 1, 0.3), (220, 2, 0.25), (277.18, 3, 0.15)))
        pad *= 0.10 * (0.8 + 0.2 * np.sin(2 * np.pi * 0.25 * t))
        wide = 0.02 * np.sin(2 * np.pi * 329.63 * t + np.sin(2 * np.pi * 0.4 * t))
        left, right = pad + wide, pad - wide
    elif mood == "epic_brass_pad":
        swell = 0.72 + 0.28 * np.sin(2 * np.pi * 0.18 * t)
        brass = sum(
            (np.sin(2 * np.pi * f * t + p) + 0.35 * np.sin(4 * np.pi * f * t + p) + 0.15 * np.sin(6 * np.pi * f * t)) * a
            for f, p, a in ((73.42, 0.0, 0.42), (110.0, 0.7, 0.30), (146.83, 1.4, 0.28), (174.61, 2.1, 0.20), (220.0, 2.8, 0.16))
        ) * 0.12 * swell
        wide = 0.03 * np.sin(2 * np.pi * 293.66 * t + 0.6 * np.sin(2 * np.pi * 0.3 * t))
        left, right = brass + wide, brass - wide
    elif mood == "upbeat_pulse":
        pulse = 0.45 + 0.55 * (0.5 - 0.5 * np.cos(2 * np.pi * 2.0 * t)) ** 1.4
        chord = sum(
            np.sin(2 * np.pi * f * t + p) * a
            for f, p, a in ((130.81, 0.0, 0.45), (196.0, 0.6, 0.32), (246.94, 1.2, 0.24), (329.63, 1.8, 0.20))
        ) * 0.14 * pulse
        eighth = (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t - np.pi / 2)) ** 2
        bass = 0.11 * np.sin(2 * np.pi * 65.41 * t) * eighth
        sparkle = 0.03 * np.sin(2 * np.pi * 523.25 * t) * eighth
        left, right = chord + bass + sparkle, chord + bass - sparkle
    elif mood == "airy_acoustic":
        bed = sum(
            np.sin(2 * np.pi * f * t + p) * a
            for f, p, a in ((98.0, 0.0, 0.36), (146.83, 0.9, 0.30), (220.0, 1.7, 0.24), (246.94, 2.5, 0.18))
        ) * 0.11 * (0.85 + 0.15 * np.sin(2 * np.pi * 0.22 * t))
        left, right = bed.copy(), bed.copy()
        notes = (196.0, 246.94, 293.66, 369.99, 440.0, 369.99, 293.66, 246.94)
        step_s, note_len = 0.375, round(0.45 * RATE)
        first_idx = max(0, int((start / RATE - 0.45) / step_s))
        idx = first_idx
        while True:
            at = round(idx * step_s * RATE)
            if at >= end or at >= total_n:
                break
            seg_end = min(at + note_len, total_n)
            ov0, ov1 = max(start, at), min(end, seg_end)
            if ov1 > ov0:
                s = np.arange(ov0 - at, ov1 - at, dtype=np.float64) / RATE
                f0 = notes[idx % len(notes)]
                pluck = (np.sin(2 * np.pi * f0 * s) + 0.28 * np.sin(4 * np.pi * f0 * s) * np.exp(-s * 12)) * np.exp(-s * 6.5) * np.minimum(1, s * 350)
                pan = 0.65 if idx % 2 == 0 else 0.35
                left[ov0 - start:ov1 - start] += 0.11 * pan * pluck
                right[ov0 - start:ov1 - start] += 0.11 * (1.0 - pan) * pluck
            idx += 1
    else:
        pad = sum(
            np.sin(2 * np.pi * f * t + p) * a
            for f, p, a in ((130.81, 0.0, 0.42), (196.0, 0.8, 0.28), (261.63, 1.6, 0.22), (329.63, 2.4, 0.16))
        ) * 0.12 * (0.85 + 0.15 * np.sin(2 * np.pi * 0.5 * t))
        left, right = pad.copy(), pad.copy()
        melody = (261.63, 329.63, 392.0, 440.0, 523.25, 440.0, 392.0, 293.66)
        step_s, note_len = 0.5, round(0.42 * RATE)
        first_idx = max(0, int((start / RATE - 0.42) / step_s))
        idx = first_idx
        while True:
            at = round(idx * step_s * RATE)
            if at >= end or at >= total_n:
                break
            seg_end = min(at + note_len, total_n)
            ov0, ov1 = max(start, at), min(end, seg_end)
            if ov1 > ov0:
                s = np.arange(ov0 - at, ov1 - at, dtype=np.float64) / RATE
                fm = melody[idx % len(melody)]
                pluck = (np.sin(2 * np.pi * fm * s) + 0.18 * np.sin(4 * np.pi * fm * s) * np.exp(-s * 14)) * np.exp(-s * 7.5) * np.minimum(1.0, s / 0.025)
                pan = 0.60 if idx % 2 == 0 else 0.40
                left[ov0 - start:ov1 - start] += 0.075 * pan * pluck
                right[ov0 - start:ov1 - start] += 0.075 * (1.0 - pan) * pluck
            idx += 1

    for at, hit in cut_samples:
        ov0, ov1 = max(start, at), min(end, at + len(hit))
        if ov1 > ov0:
            seg = hit[ov0 - at:ov1 - at]
            left[ov0 - start:ov1 - start] += seg
            right[ov0 - start:ov1 - start] += seg

    idx_arr = np.arange(start, end, dtype=np.float64)
    env = np.minimum(1.0, (total_n - idx_arr) / (0.15 * RATE))
    if mood != "neutral":
        env *= np.minimum(1.0, idx_arr / (0.02 * RATE))
    out = np.empty((m, 2), dtype=np.float64)
    out[:, 0] = left * env
    out[:, 1] = right * env
    return out


def _build_cut_hits(mood: ScoreMood, cuts: Sequence[int], total_n: int, fps: int, rng: np.random.Generator) -> list[tuple[int, np.ndarray]]:
    hits: list[tuple[int, np.ndarray]] = []
    for c in cuts:
        at = round(c / fps * RATE)
        if at >= total_n or at < 0:
            continue
        if mood == "neutral":
            s = np.arange(min(RATE, total_n - at), dtype=np.float64) / RATE
            hit = 0.55 * np.sin(2 * np.pi * (48 * s + 6 * (1 - np.exp(-s * 18)))) * np.exp(-s * 5)
            click = 0.12 * rng.standard_normal(len(s)) * np.exp(-s * 45)
            bell = 0.12 * np.sin(2 * np.pi * 880 * s) * np.exp(-s * 7)
            wave_hit = (hit + click + bell) * np.minimum(1, s * 1500)
        elif mood == "epic_brass_pad":
            s = np.arange(min(RATE, total_n - at), dtype=np.float64) / RATE
            boom = 0.55 * np.sin(2 * np.pi * (40 * s + 14 * (1 - np.exp(-s * 12)))) * np.exp(-s * 3.8)
            warm = 0.16 * np.sin(2 * np.pi * 146.83 * s) * np.exp(-s * 4.5)
            wave_hit = (boom + warm) * np.minimum(1, s * 600)
        elif mood == "upbeat_pulse":
            s = np.arange(min(RATE // 2, total_n - at), dtype=np.float64) / RATE
            kick = 0.42 * np.sin(2 * np.pi * (55 * s + 12 * (1 - np.exp(-s * 24)))) * np.exp(-s * 9)
            snap = 0.10 * rng.standard_normal(len(s)) * np.exp(-s * 55)
            wave_hit = (kick + snap) * np.minimum(1, s * 1400)
        elif mood == "airy_acoustic":
            s = np.arange(min(RATE // 2, total_n - at), dtype=np.float64) / RATE
            wave_hit = 0.10 * np.sin(2 * np.pi * 587.33 * s) * np.exp(-s * 8) * np.minimum(1, s * 500)
        else:
            s = np.arange(min(RATE // 2, total_n - at), dtype=np.float64) / RATE
            pop = 0.48 * np.sin(2 * np.pi * (62 * s + 18 * (1 - np.exp(-s * 22)))) * np.exp(-s * 7)
            wood = 0.16 * np.sin(2 * np.pi * (380 * s + 140 * (1 - np.exp(-s * 30)))) * np.exp(-s * 14)
            snap = 0.10 * rng.standard_normal(len(s)) * np.exp(-s * 50)
            wave_hit = (pop + wood + snap) * np.minimum(1, s * 1400)
        hits.append((at, wave_hit))
    return hits


def score(cuts: Sequence[int], total: int, fps: int, out, seed: int = 0, mood: ScoreMood = "neutral") -> Path:
    """Original placeholder score as a stereo WAV streamed in 10s chunks: soft chord, pulse and one hit per cut."""
    if mood not in SCORE_MOODS:
        raise ValueError(f"unknown score mood {mood!r}; choose {', '.join(SCORE_MOODS)}")
    n = round(total / fps * RATE)
    rng = np.random.default_rng(seed)
    cut_hits = _build_cut_hits(mood, cuts, n, fps, rng)
    out_p = Path(out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(out_p), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(RATE)
        for pos in range(0, n, CHUNK_FRAMES):
            chunk = _score_chunk(mood, pos, min(pos + CHUNK_FRAMES, n), n, cut_hits)
            f.writeframes((np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return out_p


def _stream_stereo_wav_chunks(path: Path | None, total_n: int):
    """Yield stereo float32 chunks of length <= CHUNK_FRAMES totaling exact total_n frames from a WAV or FFmpeg input."""
    if path is None:
        for pos in range(0, total_n, CHUNK_FRAMES):
            yield pos, np.zeros((min(CHUNK_FRAMES, total_n - pos), 2), dtype=np.float32)
        return
    p = Path(path)
    if p.suffix.lower() == ".wav":
        try:
            with wave.open(str(p), "rb") as w:
                if w.getframerate() == RATE and w.getsampwidth() == 2 and w.getnchannels() in (1, 2):
                    ch = w.getnchannels()
                    for pos in range(0, total_n, CHUNK_FRAMES):
                        want = min(CHUNK_FRAMES, total_n - pos)
                        raw = w.readframes(want)
                        buf = np.zeros((want, 2), dtype=np.float32)
                        if raw:
                            x = np.frombuffer(raw, "<i2").reshape(-1, ch).astype(np.float32) / 32768.0
                            got = len(x)
                            if ch == 1:
                                buf[:got, 0] = x[:, 0]
                                buf[:got, 1] = x[:, 0]
                            else:
                                buf[:got] = x
                        yield pos, buf
                    return
        except (wave.Error, EOFError):
            pass
    # Streaming FFmpeg decode for MP3/FLAC/24-bit/non-48kHz inputs in O(CHUNK_FRAMES) RAM
    proc = subprocess.Popen(
        [tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(p), "-map", "0:a:0", "-ac", "2", "-ar", str(RATE), "-f", "f32le", "-"],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert proc.stdout is not None
        for pos in range(0, total_n, CHUNK_FRAMES):
            want = min(CHUNK_FRAMES, total_n - pos)
            want_bytes = want * 2 * 4
            raw_parts: list[bytes] = []
            got_bytes = 0
            while got_bytes < want_bytes:
                piece = proc.stdout.read(want_bytes - got_bytes)
                if not piece:
                    break
                raw_parts.append(piece)
                got_bytes += len(piece)
            buf = np.zeros((want, 2), dtype=np.float32)
            if got_bytes >= 8:
                full = b"".join(raw_parts)
                n_frames = len(full) // 8
                arr = np.frombuffer(full[:n_frames * 8], "<f4").reshape(n_frames, 2)
                buf[:n_frames] = arr
            yield pos, buf
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def mix_foley(
    bed_wav: Path | str | None,
    cues: Sequence[ShotFoley | dict[str, Any]],
    out_wav: Path | str,
    *,
    total_s: float,
    fps: int = 24,
    foley_out: Path | str | None = None,
) -> dict[str, Any]:
    """Synthesize (via sfx_synth) or load declared Foley stems, clamp gain below audio_realism_gate ceilings, and stream-mix into bed_wav."""
    if total_s <= 0:
        raise ValueError("total_s must be positive")
    if fps <= 0:
        raise ValueError("fps must be positive")
    n = max(1, round(total_s * RATE))
    cue_meta: list[dict[str, Any]] = []
    placed: list[tuple[int, np.ndarray]] = []
    for raw_cue in cues:
        cue = raw_cue if isinstance(raw_cue, ShotFoley) else ShotFoley.model_validate(raw_cue)
        material = resolve_material(cue.material) if cue.material else (KIND_MATERIAL[cue.kind] if cue.kind else "crisp_contact")
        limits = CEILINGS[material]
        max_rms_db = limits["max_rms_dbfs"] - 0.5
        max_peak_db = limits["max_peak_dbfs"] - 0.5
        clamped = False

        if cue.gain_dbfs is not None and cue.gain_dbfs > max_rms_db:
            clamped = True
        target_db = min(cue.gain_dbfs, max_rms_db) if cue.gain_dbfs is not None else None

        if cue.kind is not None:
            samples = synthesize_sfx(cue.kind, seconds=cue.seconds, seed=cue.seed, target_dbfs=target_db)
            src_name = cue.source_name or f"{cue.kind}.wav"
        else:
            assert cue.source is not None
            if errors := cue.source.errors():
                raise ValueError("; ".join(errors))
            samples = _load_mono_f32(cue.source.path)
            src_name = cue.source_name or cue.source.path.name
            if target_db is not None and len(samples) > 0:
                cur_rms = analyze_waveform(samples, RATE)["active_rms_dbfs"]
                if cur_rms > -110.0:
                    samples = samples * np.float32(10.0 ** ((target_db - cur_rms) / 20.0))

        if len(samples) > 0:
            metrics = analyze_waveform(samples, RATE)
            if metrics["active_rms_dbfs"] > max_rms_db:
                samples = samples * np.float32(10.0 ** ((max_rms_db - metrics["active_rms_dbfs"]) / 20.0))
                clamped = True
            peak_cap = float(10.0 ** (max_peak_db / 20.0))
            peak = float(np.max(np.abs(samples)))
            if peak > peak_cap:
                samples = samples * np.float32(peak_cap / peak)
                clamped = True

        gate = check_foley(material, samples=samples, sr=RATE, source_name=src_name)
        at = round(cue.at_s * RATE) - len(samples) if cue.align == "end_at_cut" else round(cue.at_s * RATE)
        placed_samples = samples
        head_trimmed = False
        dropped = False
        if cue.align == "end_at_cut" and round(cue.at_s * RATE) <= 0:
            placed_samples = samples[:0]
            at = 0
            dropped = True
        elif at < 0:
            placed_samples = samples[-at:].copy()
            at = 0
            if len(placed_samples) > 0:
                fade_n = min(max(2, round(0.005 * RATE)), len(placed_samples))
                placed_samples[:fade_n] *= np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
                head_trimmed = True
            else:
                dropped = True
        if not dropped and 0 <= at < n and len(placed_samples) > 0:
            placed.append((at, placed_samples[:min(len(placed_samples), n - at)].astype(np.float32, copy=False)))
            resolved_end = min(n, at + len(placed_samples))
            is_placed = True
        else:
            dropped = True
            is_placed = False
            resolved_end = at

        cue_meta.append({
            "kind": cue.kind,
            "source": cue.source.path.name if cue.source else None,
            "shot_id": cue.shot_id,
            "material": material,
            "at_s": cue.at_s,
            "align": cue.align,
            "placed": is_placed,
            "dropped": dropped,
            "head_trimmed": head_trimmed,
            "resolved_start_s": round(at / RATE, 6),
            "resolved_end_s": round(resolved_end / RATE, 6),
            "ceiling_rms_dbfs": limits["max_rms_dbfs"],
            "clamped": clamped,
            "realism_gate": gate,
        })

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    foley_stem_path = Path(foley_out) if foley_out is not None else None
    if foley_stem_path is not None:
        foley_stem_path.parent.mkdir(parents=True, exist_ok=True)

    bed_path = Path(bed_wav) if bed_wav is not None else None
    wf_foley = wave.open(str(foley_stem_path), "wb") if foley_stem_path is not None else None
    try:
        if wf_foley is not None:
            wf_foley.setnchannels(2)
            wf_foley.setsampwidth(2)
            wf_foley.setframerate(RATE)
        with wave.open(str(out_path), "wb") as wf_out:
            wf_out.setnchannels(2)
            wf_out.setsampwidth(2)
            wf_out.setframerate(RATE)
            for pos, bed_chunk in _stream_stereo_wav_chunks(bed_path, n):
                end = pos + len(bed_chunk)
                f_chunk = np.zeros_like(bed_chunk)
                for at, samps in placed:
                    ov0, ov1 = max(pos, at), min(end, at + len(samps))
                    if ov1 > ov0:
                        seg = samps[ov0 - at:ov1 - at]
                        f_chunk[ov0 - pos:ov1 - pos, 0] += seg
                        f_chunk[ov0 - pos:ov1 - pos, 1] += seg
                if wf_foley is not None:
                    wf_foley.writeframes((np.clip(f_chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
                wf_out.writeframes((np.clip(bed_chunk + f_chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    finally:
        if wf_foley is not None:
            wf_foley.close()

    return {
        "out": str(out_path),
        "foley_stem": str(foley_stem_path) if foley_stem_path else None,
        "total_s": total_s,
        "fps": fps,
        "cue_count": sum(1 for c in cue_meta if c["placed"]),
        "cues": cue_meta,
    }


def prepare_bed(
    source_wav: Path | str,
    out_wav: Path | str,
    *,
    total_s: float,
    loop: bool = False,
    fade_out_s: float = 0.6,
    seamless_loop: bool = False,
) -> Path:
    """Prepare a BGM bed of exact duration total_s streamed in 10s chunks with 40ms loop crossfade and smooth fade-out."""
    src_path = Path(source_wav)
    if not src_path.is_file():
        raise FileNotFoundError(f"missing audio bed {src_path.name}")
    if total_s <= 0:
        raise ValueError("total_s must be positive")
    if fade_out_s < 0:
        raise ValueError("fade_out_s must be non-negative")

    target_n = max(1, round(total_s * RATE))
    xfade_n = round(0.040 * RATE)  # 40ms crossfade / de-click window
    eff_fade_s = 0.040 if seamless_loop else float(fade_out_s)
    fade_n = min(round(eff_fade_s * RATE), target_n)
    declick_in = min(xfade_n, target_n // 2) if seamless_loop else 0

    def _apply_fades(chunk: np.ndarray, pos: int) -> None:
        end = pos + len(chunk)
        if declick_in > 1 and pos < declick_in:
            ov1 = min(end, declick_in)
            u = np.arange(pos, ov1, dtype=np.float32) / float(declick_in - 1)
            chunk[:ov1 - pos] *= (0.5 * (1.0 - np.cos(np.pi * u)))[:, None]
        fade_start = target_n - fade_n
        if fade_n > 1 and end > fade_start:
            ov0 = max(pos, fade_start)
            u = np.arange(ov0 - fade_start, end - fade_start, dtype=np.float32) / float(fade_n - 1)
            chunk[ov0 - pos:end - pos] *= (0.5 * (1.0 + np.cos(np.pi * u)))[:, None]

    out_path = Path(out_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Streaming path whenever looping is not needed (works for WAV, MP3, FLAC, 24-bit in O(CHUNK_FRAMES) RAM)
    if not loop:
        wrote_any = False
        with wave.open(str(out_path), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(RATE)
            for pos, chunk in _stream_stereo_wav_chunks(src_path, target_n):
                if not wrote_any and np.any(chunk):
                    wrote_any = True
                _apply_fades(chunk, pos)
                wf.writeframes((np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
        return out_path

    src = _load_stereo_f32(src_path)
    src_n = len(src)
    if src_n == 0:
        raise ValueError("audio bed is empty")
    raw_xf = min(xfade_n, src_n // 3) if (loop and src_n < target_n) else 0
    xf = raw_xf if raw_xf >= 2 else 0
    stride = src_n - xf if xf > 0 else src_n
    if xf > 0:
        u_xf = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        w_in = (0.5 * (1.0 - np.cos(np.pi * u_xf)))[:, None]
        w_out = 1.0 - w_in
        overlap_seg = src[-xf:] * w_out + src[:xf] * w_in
    else:
        overlap_seg = None

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(RATE)
        for pos in range(0, target_n, CHUNK_FRAMES):
            want = min(CHUNK_FRAMES, target_n - pos)
            chunk = np.zeros((want, 2), dtype=np.float32)
            if not loop:
                if pos < src_n:
                    take = min(want, src_n - pos)
                    chunk[:take] = src[pos:pos + take]
            elif overlap_seg is not None:
                cur, written = pos, 0
                while written < want:
                    if cur < stride:
                        take = min(want - written, stride - cur)
                        chunk[written:written + take] = src[cur:cur + take]
                    else:
                        cyc = (cur - stride) % stride
                        if cyc < xf:
                            take = min(want - written, xf - cyc)
                            chunk[written:written + take] = overlap_seg[cyc:cyc + take]
                        else:
                            take = min(want - written, stride - cyc)
                            chunk[written:written + take] = src[cyc:cyc + take]
                    cur += take
                    written += take
            else:
                cur, written = pos, 0
                while written < want:
                    cyc = cur % src_n
                    take = min(want - written, src_n - cyc)
                    chunk[written:written + take] = src[cyc:cyc + take]
                    cur += take
                    written += take
            _apply_fades(chunk, pos)
            wf.writeframes((np.clip(chunk, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return out_path


def _level(x: np.ndarray, rate: int) -> tuple[float, np.ndarray]:
    """(RMS in dBFS while there is sound, which samples those are), judged in blocks of 50 ms. A silent signal gives -inf."""
    size = rate // 20
    power = np.array([np.mean(x[i:i + size] ** 2) for i in range(0, len(x), size)])
    on = power > max(1e-5, power.max(initial=0) * 1e-3)
    return (float(10 * np.log10(power[on].mean())) if on.any() else -np.inf), np.repeat(on, size)[:len(x)]


def duck(bed, voice, out, seconds: float, d: Ducking | None = None, loop: bool = False) -> dict:
    """Voice over music: a compressor on the music that listens to the voice (FFmpeg sidechaincompress). Writes a stereo WAV of exactly `seconds`,
    in floating point, so peaks above 0 dB reach the limiter of master() unharmed.

    bed: music and effects, or None for a voice alone. loop: repeat the bed. ducked_db in the answer is measured on this very mix: how much quieter
    the bed is while somebody speaks."""
    d, rate = d or Ducking(), 16000
    if (got := audio_seconds(voice)) > seconds + Encoder.AUDIO_TOLERANCE_S:
        raise AudioDurationMismatchError(f"the voice lasts {got:.2f} s, the film {seconds:.2f} s; shorten the text or lengthen the film")

    def samples(path, *fmt) -> np.ndarray:
        raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", *fmt, "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]).stdout
        return np.frombuffer(raw, "<f4").astype(np.float64)

    speech = samples(voice)
    level, on = _level(speech, rate)
    gain = min(VOICE_DB - level, -1 - 20 * np.log10(np.abs(speech).max())) if np.isfinite(level) else 0.0
    source = [*(["-stream_loop", "-1"] if loop else []), "-i", str(bed)] if bed else ["-f", "lavfi", "-i", f"anullsrc=r={RATE}:cl=stereo"]
    fit, cut = f"apad,atrim=end={seconds + 1:.6f}", f"atrim=end={seconds:.6f}"  # the compressor drops its last buffers, so that has to be padding
    graph = (f"[0:a:0]aresample={RATE},aformat=channel_layouts=stereo,volume={d.bed_db}dB,{fit},asplit[bed][full];[full]{cut}[before];"
             f"[1:a:0]aresample={RATE},aformat=channel_layouts=mono,volume={gain:.3f}dB,pan=stereo|c0=c0|c1=c0,{fit},asplit[key][voice];"
             f"[bed][key]sidechaincompress=threshold={10 ** (d.threshold_db / 20):.6f}:ratio={d.ratio}:attack={d.attack_ms}:release={d.release_ms}[low];"
             f"[low]{cut},asplit[under][after];[voice]{cut}[speech];[under][speech]amix=inputs=2:normalize=0:duration=first[mix]")
    with tempfile.TemporaryDirectory() as t:
        a, b = Path(t) / "before.wav", Path(t) / "after.wav"
        side = ["-c:a", "pcm_f32le", "-ac", "1", "-ar", str(rate)]
        run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", *source, "-i", str(voice), "-filter_complex", graph,
             "-map", "[mix]", "-c:a", "pcm_f32le", str(out), "-map", "[before]", *side, str(a), "-map", "[after]", *side, str(b)], out=out)
        before, after = samples(a), samples(b)
    if abs((got := audio_seconds(out)) - seconds) > 0.01:
        raise RuntimeError(f"the mix lasts {got:.2f} s instead of {seconds:.2f} s")
    n = min(len(on), len(before), len(after))
    was, now = (float(np.sum(x[:n][on[:n]] ** 2)) for x in (before, after))
    return {"voice_gain_db": round(gain, 2), "voiced_s": round(float(on.sum()) / rate, 2), "ducked_db": round(10 * np.log10(was / now), 2) if was > 0 and now > 0 else None}


def _loudness_audio_only(path: Path) -> dict[str, float]:
    """EBU R128 loudness on an audio-only container (no dummy video stream or ffprobe overhead)."""
    log = run([
        tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(path),
        "-map", "0:a:0", "-af", "ebur128=peak=true:framelog=quiet", "-f", "null", "-",
    ]).stderr.decode("utf-8", "replace")
    s = log[log.rfind("Summary:"):]
    return {
        "lufs": float(re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", s)[1]),
        "true_peak": float(re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", s)[1]),
    }


def master(source, out, lufs: float = -14.0, max_peak: float = -1.0) -> dict:
    """Bring a mix to the target. The limiter works at 4x rate, so peaks between samples are caught. Measured on an AAC copy, like the film."""
    gain, limit = 0.0, max_peak - 1
    with tempfile.TemporaryDirectory() as t:
        copy = Path(t) / "check.m4a"
        for _ in range(8):
            chain = f"volume={gain:.3f}dB,aresample={4 * RATE},alimiter=limit={10 ** (limit / 20):.5f}:attack=2:release=60:level=disabled,aresample={RATE}"
            graph = f"[0:a:0]{chain},asplit=2[wav][aac]"
            run([
                tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(source),
                "-filter_complex", graph,
                "-map", "[wav]", "-c:a", "pcm_s24le", "-ac", "2", str(out),
                "-map", "[aac]", "-vn", "-c:a", "aac", "-b:a", "192k", "-ac", "2", str(copy),
            ], out=out)
            got = _loudness_audio_only(copy)
            if got["lufs"] < -60:
                raise ValueError("the mix is silent")
            if abs(got["lufs"] - lufs) <= 0.5 and got["true_peak"] <= max_peak - 0.2:
                return {**got, "gain_db": round(gain, 2), "target_lufs": lufs}
            gain += lufs - got["lufs"]
            limit -= max(0.0, got["true_peak"] - (max_peak - 0.4))  # AAC adds peaks of its own
    raise ValueError(f"cannot reach {lufs} LUFS below {max_peak} dBTP: last try {got}; reduce the dynamics of the mix")


VOCAL_EQ_PROFILES: dict[str, dict[str, float]] = {
    "shorts_social": {"target_lufs": -14.0, "max_peak_dbtp": -1.5},
    "broadcast_ebu": {"target_lufs": -23.0, "max_peak_dbtp": -1.0},
    "documentary_interview": {"target_lufs": -16.0, "max_peak_dbtp": -1.5},
}
_ACROSSOVER_CACHE: bool | None = None


def has_ffmpeg_acrossover(*, force_refresh: bool = False) -> bool:
    """Runtime probe checking whether local FFmpeg exposes the `acrossover` Linkwitz-Riley filter (>= 5.0)."""
    global _ACROSSOVER_CACHE
    if _ACROSSOVER_CACHE is not None and not force_refresh:
        return _ACROSSOVER_CACHE
    try:
        out = run([tool("ffmpeg"), "-hide_banner", "-filters"]).stdout.decode("utf-8", "replace")
        _ACROSSOVER_CACHE = bool(re.search(r"\bacrossover\b", out))
    except Exception:
        _ACROSSOVER_CACHE = False
    return _ACROSSOVER_CACHE


def _peaking_biquad_coeffs(f0_hz: float, q: float, gain_db: float, sr: int = RATE) -> tuple[float, float, float, float, float]:
    """Robert Bristow-Johnson Audio EQ Cookbook Peaking EQ biquad coefficients (normalized a0=1)."""
    if abs(gain_db) < 1e-4:
        return 1.0, 0.0, 0.0, 0.0, 0.0
    a_amp = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * np.pi * f0_hz / float(sr)
    cos_w0 = float(np.cos(w0))
    alpha = float(np.sin(w0)) / (2.0 * float(q))
    b0 = 1.0 + alpha * a_amp
    b1 = -2.0 * cos_w0
    b2 = 1.0 - alpha * a_amp
    a0 = 1.0 + alpha / a_amp
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha / a_amp
    return b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0


def _apply_zero_phase_biquad_block(block: np.ndarray, b0: float, b1: float, b2: float, a1: float, a2: float) -> np.ndarray:
    """Zero-phase (exact frequency-domain) application of biquad response on one Hann-windowed stereo block."""
    if abs(b0 - 1.0) < 1e-6 and abs(b1) < 1e-6 and abs(b2) < 1e-6:
        return block.copy()
    n = len(block)
    n_fft = 1 << int(np.ceil(np.log2(max(16, n * 2))))
    w = 2.0 * np.pi * np.fft.rfftfreq(n_fft)
    z1 = np.exp(-1j * w)
    z2 = z1 * z1
    h = (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
    mag = np.abs(h).astype(np.float64)[:, None]  # exact zero-phase (0 comb filtering)
    spec = np.fft.rfft(block.astype(np.float64), n=n_fft, axis=0)
    return np.fft.irfft(spec * mag, n=n_fft, axis=0)[:n].astype(np.float32)


def peaking_eq_duck_samples(
    bed_stereo: np.ndarray,
    voice_mono: np.ndarray,
    *,
    sr: int = RATE,
    f0_hz: float = 1131.37085,
    q: float = 0.75,
    duck_db: float = -3.0,
    attack_ms: float = 15.0,
    release_ms: float = 400.0,
    threshold_dbfs: float = -30.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Method A: Zero-phase time-varying 400 Hz-3.2 kHz Peaking Bell EQ ducking over 16 ms Hann OLA windows."""
    n = min(len(bed_stereo), len(voice_mono))
    if n == 0:
        return bed_stereo.copy(), {"mean_gain_db": 0.0, "min_gain_db": 0.0, "active_ratio": 0.0}
    bed = bed_stereo[:n].astype(np.float32, copy=False)
    vox = voice_mono[:n].astype(np.float64, copy=False)

    win = max(64, int(round(0.016 * sr)))
    if win % 2 == 1:
        win += 1
    hop = win // 2
    hop_s = hop / float(sr)
    a_att = float(np.exp(-hop_s / max(attack_ms / 1000.0, 1e-4)))
    a_rel = float(np.exp(-hop_s / max(release_ms / 1000.0, 1e-4)))
    thresh_lin = 10.0 ** (threshold_dbfs / 20.0)
    full_lin = 10.0 ** ((threshold_dbfs + 14.0) / 20.0)

    hann = np.hanning(win).astype(np.float32)
    out = np.zeros((n, 2), dtype=np.float32)
    norm = np.zeros(n, dtype=np.float32)
    env = 0.0
    gains: list[float] = []

    for pos in range(0, n, hop):
        end = min(n, pos + win)
        seg_len = end - pos
        v_seg = vox[pos:end]
        rms = float(np.sqrt(np.mean(v_seg * v_seg) + 1e-18))
        env = a_att * env + (1.0 - a_att) * rms if rms > env else a_rel * env + (1.0 - a_rel) * rms
        if env <= thresh_lin:
            g_db = 0.0
        elif env >= full_lin:
            g_db = float(duck_db)
        else:
            frac = (env - thresh_lin) / max(full_lin - thresh_lin, 1e-9)
            g_db = float(duck_db) * frac
        gains.append(g_db)

        blk = np.zeros((win, 2), dtype=np.float32)
        blk[:seg_len] = bed[pos:end]
        b0, b1, b2, a1, a2 = _peaking_biquad_coeffs(f0_hz, q, g_db, sr=sr)
        filt = _apply_zero_phase_biquad_block(blk, b0, b1, b2, a1, a2)
        w_seg = hann[:seg_len]
        out[pos:end] += filt[:seg_len] * w_seg[:, None]
        norm[pos:end] += w_seg

    safe_norm = np.maximum(norm, 1e-6)[:, None]
    out /= safe_norm
    g_arr = np.asarray(gains, dtype=np.float64)
    return out, {
        "mean_gain_db": round(float(g_arr.mean()), 3),
        "min_gain_db": round(float(g_arr.min()), 3),
        "active_ratio": round(float((g_arr < -0.25).mean()), 3),
    }


def duck_vocal_band_eq(
    bed: Path | str | None,
    voice: Path | str,
    out: Path | str,
    seconds: float,
    *,
    profile: str = "shorts_social",
    method: Literal["auto", "peaking_eq", "ffmpeg_lr4"] = "auto",
    duck_db: float = -3.0,
    attack_ms: float = 15.0,
    release_ms: float = 400.0,
    bed_db: float = -12.0,
    loop: bool = False,
    apply_loudnorm: bool = True,
) -> dict[str, Any]:
    """Zero-phase 400 Hz-3.2 kHz vocal-band dynamic EQ ducking with LR4 acrossover fallback and profile loudnorm."""
    if profile not in VOCAL_EQ_PROFILES:
        raise ValueError(f"unknown audio profile {profile!r}; choose {', '.join(VOCAL_EQ_PROFILES)}")
    if seconds <= 0:
        raise ValueError("seconds must be positive")
    if duck_db > 0.0 or duck_db < -12.0:
        raise ValueError("duck_db must be in [-12.0, 0.0]")
    prof = VOCAL_EQ_PROFILES[profile]
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fallback_reason = ""
    chosen = method
    if chosen == "auto":
        chosen = "peaking_eq"
    elif chosen == "ffmpeg_lr4" and not has_ffmpeg_acrossover():
        chosen = "peaking_eq"
        fallback_reason = "ffmpeg acrossover filter unavailable; fell back to Method A (peaking_eq)"

    if chosen == "ffmpeg_lr4" and bed is not None:
        src_bed = [*(["-stream_loop", "-1"] if loop else []), "-i", str(bed)]
        fit, cut = f"apad,atrim=end={seconds + 0.5:.6f}", f"atrim=end={seconds:.6f}"
        graph = (
            f"[0:a:0]aresample={RATE},aformat=channel_layouts=stereo,volume={bed_db:.2f}dB,{fit},"
            f"acrossover=split='400 3200':order=4th[lo][mid][hi];"
            f"[1:a:0]aresample={RATE},aformat=channel_layouts=stereo,{fit},asplit[key][vox];"
            f"[mid][key]sidechaincompress=threshold=0.031:ratio=2.2:attack={attack_ms:g}:release={release_ms:g}:makeup=1[mid_d];"
            f"[lo][mid_d][hi]amix=inputs=3:weights='1 1 1':normalize=0,{cut}[bed_eq];"
            f"[vox]{cut}[speech];"
            f"[bed_eq][speech]amix=inputs=2:weights='1 1':normalize=0:duration=first[mix]"
        )
        with tempfile.TemporaryDirectory() as td:
            raw_mix = Path(td) / "lr4_mix.wav"
            run([
                tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
                *src_bed, "-i", str(voice),
                "-filter_complex", graph, "-map", "[mix]", "-c:a", "pcm_f32le", str(raw_mix),
            ], out=raw_mix)
            loud = master(raw_mix, out_path, lufs=prof["target_lufs"], max_peak=prof["max_peak_dbtp"]) if apply_loudnorm else None
            if not apply_loudnorm:
                out_path.write_bytes(raw_mix.read_bytes())
        return {
            "out": str(out_path),
            "method_used": "ffmpeg_lr4",
            "fallback_reason": fallback_reason,
            "profile": profile,
            "acrossover_available": True,
            "loudnorm": loud,
        }

    # Method A (default): pure NumPy zero-phase time-varying Peaking Bell EQ (f0=1131 Hz, Q=0.75)
    n = max(1, int(round(seconds * RATE)))
    vox_stereo = _load_stereo_f32(Path(voice))
    vox_pad = np.zeros((n, 2), dtype=np.float32)
    take_v = min(n, len(vox_stereo))
    vox_pad[:take_v] = vox_stereo[:take_v]
    vox_mono = vox_pad.mean(axis=1)

    if bed is not None and Path(bed).is_file():
        bed_raw = _load_stereo_f32(Path(bed))
        if loop and len(bed_raw) > 0 and len(bed_raw) < n:
            reps = (n + len(bed_raw) - 1) // len(bed_raw)
            bed_raw = np.tile(bed_raw, (reps, 1))
        bed_pad = np.zeros((n, 2), dtype=np.float32)
        take_b = min(n, len(bed_raw))
        bed_pad[:take_b] = bed_raw[:take_b] * np.float32(10.0 ** (bed_db / 20.0))
        bed_eq, eq_stats = peaking_eq_duck_samples(
            bed_pad, vox_mono, sr=RATE, duck_db=duck_db, attack_ms=attack_ms, release_ms=release_ms,
        )
    else:
        bed_eq = np.zeros((n, 2), dtype=np.float32)
        eq_stats = {"mean_gain_db": 0.0, "min_gain_db": 0.0, "active_ratio": 0.0}

    mix = np.clip(bed_eq + vox_pad, -1.0, 1.0)
    with tempfile.TemporaryDirectory() as td:
        raw_mix = Path(td) / "peaking_mix.wav"
        with wave.open(str(raw_mix), "wb") as wf:
            wf.setnchannels(2)
            wf.setsampwidth(2)
            wf.setframerate(RATE)
            wf.writeframes((mix * 32767.0).astype("<i2").tobytes())
        if apply_loudnorm:
            loud = master(raw_mix, out_path, lufs=prof["target_lufs"], max_peak=prof["max_peak_dbtp"])
        else:
            out_path.write_bytes(raw_mix.read_bytes())
            loud = None

    return {
        "out": str(out_path),
        "method_used": "peaking_eq",
        "fallback_reason": fallback_reason,
        "profile": profile,
        "eq_center_hz": 1131.37,
        "eq_q": 0.75,
        "eq_stats": eq_stats,
        "acrossover_available": has_ffmpeg_acrossover(),
        "loudnorm": loud,
    }
