'Documentary Audio-First J-Cut / L-Cut timeline validator, pause-valley aligner, and Room Tone mixer.'
from __future__ import annotations

import argparse
import json
import re
import sys
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from reelforge.backends.base import Strict
from reelforge.media import atomic_write_json, run, sha256_file, tool

RATE, _CJK_RX, _LATIN_WORD_RX = (48000, re.compile('[\\u3400-\\u9fff\\uf900-\\ufaff]'), re.compile("[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?"))
class DocProfile(Strict):
    name: str
    single_side_broll_max_s: float = Field(default=3.6, gt=0.0)
    min_breath_gap_s: float = Field(default=0.8, ge=0.0)
    room_tone_lufs: float = Field(default=-48.0, ge=-70.0, le=-24.0)
    align_tolerance_s: float = Field(default=0.2, ge=0.0, le=1.0)
    silence_dbfs: float = Field(default=-42.0, ge=-80.0, le=-12.0)
    cjk_min_s_per_char: float = Field(default=0.2, gt=0.0)
    cjk_max_s_per_char: float = Field(default=0.32, gt=0.0)
    latin_min_s_per_word: float = Field(default=0.15, gt=0.0)
    latin_max_s_per_word: float = Field(default=0.35, gt=0.0)
    @model_validator(mode='after')
    def _check_bounds(self) -> DocProfile:
        if self.cjk_min_s_per_char > self.cjk_max_s_per_char:
            raise ValueError('cjk_min_s_per_char cannot exceed cjk_max_s_per_char')
        if self.latin_min_s_per_word > self.latin_max_s_per_word:
            raise ValueError('latin_min_s_per_word cannot exceed latin_max_s_per_word')
        return self
DOC_PROFILES: dict[str, DocProfile] = {'documentary_interview': DocProfile(name='documentary_interview', single_side_broll_max_s=3.6, min_breath_gap_s=0.8, room_tone_lufs=-48.0),
  'shorts_social': DocProfile(name='shorts_social', single_side_broll_max_s=2.4, min_breath_gap_s=0.5, room_tone_lufs=-48.0, cjk_min_s_per_char=0.18, cjk_max_s_per_char=0.32),
  'broadcast_ebu': DocProfile(name='broadcast_ebu', single_side_broll_max_s=4.0, min_breath_gap_s=0.8, room_tone_lufs=-52.0, cjk_min_s_per_char=0.2, cjk_max_s_per_char=0.35)}
def resolve_doc_profile(name: str='documentary_interview', overrides: dict[str, Any] | None=None) -> DocProfile:
    if name not in DOC_PROFILES:
        raise ValueError(f"unknown doc profile {name!r}; choose {', '.join(DOC_PROFILES)}")
    return ((base := DOC_PROFILES[name]), base if not overrides else base.model_copy(update=overrides))[-1]
class DocShot(Strict):
    id: str = Field(min_length=1)
    kind: Literal['talking', 'broll', 'title'] = 'talking'
    source: Path | None = None
    duration_s: float = Field(gt=0.0)
    l_cut_s: float = Field(default=0.0, ge=0.0)
    j_cut_s: float = Field(default=0.0, ge=0.0)
    text: str = ''
    language: Literal['auto', 'cjk', 'latin'] = 'auto'
    speech_duration_s: float | None = Field(default=None, gt=0.0)
    breath_after_s: float | None = Field(default=None, ge=0.0)
class DocTimelineSpec(Strict):
    fps: int = Field(default=24, ge=12, le=60)
    profile: str = 'documentary_interview'
    profile_overrides: dict[str, Any] = {}
    shots: tuple[DocShot, ...] = Field(min_length=1)
    voice_wav: Path | None = None
    words_json: Path | None = None
    room_tone_wav: Path | None = None
    @model_validator(mode='after')
    def _check_profile(self) -> DocTimelineSpec:
        return (resolve_doc_profile(self.profile, self.profile_overrides), self)[-1]
def _load_stereo_48k(path: Path) -> np.ndarray:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'missing audio file {p}')
    if p.suffix.lower() == '.wav':
        try:
            with wave.open(str(p), 'rb') as w:
                if w.getframerate() == RATE and w.getsampwidth() == 2 and (w.getnchannels() in (1, 2)):
                    return (
                        (raw := w.readframes(w.getnframes())),
                        (x := (np.frombuffer(raw, "<i2").reshape(-1, w.getnchannels()).astype(np.float32) / 32768.0)),
                        np.repeat(x, 2, axis=1) if w.getnchannels() == 1 else x,
                    )[-1]
        except (wave.Error, EOFError):
            pass
    return ((raw := run([tool('ffmpeg'), '-v', 'error', '-nostdin', '-i', str(p), '-map', '0:a:0', '-ac', '2', '-ar', str(RATE), '-f', 'f32le', '-']).stdout), np.frombuffer(raw,
      '<f4').reshape(-1, 2).copy())[-1]
def _detect_silence_valleys(audio_wav: Path, silence_dbfs: float=-42.0, frame_ms: float=20.0) -> list[float]:
    stereo = _load_stereo_48k(audio_wav)
    if len(stereo) == 0:
        return []
    _ = ((mono := stereo.mean(axis=1).astype(np.float64)), (hop := max(1, int(round(RATE * frame_ms / 1000.0)))), (n_win := (len(mono) // hop)))
    if n_win == 0:
        return []
    _ = ((blocks := mono[:n_win * hop].reshape(n_win, hop)), (rms := np.sqrt(np.mean(blocks * blocks, axis=1) + 1e-12)), (db := (20.0 * np.log10(rms))), (silent := (db <
      silence_dbfs)), (valleys := []), (start := None))
    for i, is_sil in enumerate(silent):
        if is_sil and start is None:
            start = i
        elif not is_sil and start is not None:
            if i - start >= 2:
                _ = ((mid := (0.5 * (start + i) * hop / RATE)), valleys.append(round(mid, 4)))
            start = None
    return (valleys.append(round(0.5 * (start + n_win) * hop / RATE, 4)) if start is not None and n_win - start >= 2 else None, valleys)[-1]
def _extract_word_pause_anchors(words_json: Path) -> list[float]:
    _ = ((raw := json.loads(Path(words_json).read_text(encoding='utf-8'))), (words := (raw.get('words', raw) if isinstance(raw, dict) else raw)))
    if not isinstance(words, list):
        return []
    _ = ((anchors := []), (punct := ('。', '，', '、', '？', '！', '.', ',', '?', '!', ';', ':')))
    for idx, w in enumerate(words):
        if not isinstance(w, dict):
            continue
        end_s = w.get('end_s') if w.get('end_s') is not None else w.get('end')
        if end_s is None:
            continue
        _ = ((text := str(w.get('word') or w.get('text') or '').strip()), (nxt_dict := (words[idx + 1] if idx + 1 < len(words) and isinstance(words[idx + 1], dict) else None)), (
          nxt_start := ((nxt_dict.get('start_s') if nxt_dict.get('start_s') is not None else nxt_dict.get('start')) if nxt_dict is not None else None)), (gap := (float(nxt_start)
          - float(end_s) if nxt_start is not None else 0.25)), anchors.append(round(max(0.0, float(end_s) + 0.5 * max(0.0, min(gap, 0.2))), 4)) if text.endswith(punct) or gap >=
          0.08 else None)
    return sorted(set(anchors))
def _snap_to_frame(t_s: float, fps: int) -> float:
    return round(round(t_s * fps) / float(fps), 6)
def align_lj_cuts(shots: Sequence[DocShot], *, fps: int=24, words_json: Path | str | None=None, audio_wav: Path | str | None=None, tolerance_s: float=0.2, silence_dbfs: float=-
  42.0) -> tuple[list[DocShot], list[dict[str, Any]]]:
    if not shots:
        raise ValueError('shots cannot be empty')
    _ = ((anchors := []), anchors.extend(_extract_word_pause_anchors(Path(words_json))) if words_json is not None and Path(words_json).is_file() else None, anchors.extend(
      _detect_silence_valleys(Path(audio_wav), silence_dbfs=silence_dbfs)) if audio_wav is not None and Path(audio_wav).is_file() else None, (anchors := sorted(set(anchors))), (
      aligned := []), (edits := []), (cursor := 0.0))
    for shot in shots:
        _ = ((end_orig := (cursor + shot.duration_s)), (end_new := _snap_to_frame(end_orig, fps)), (snapped_to := None))
        if anchors:
            candidates = [a for a in anchors if abs(a - end_orig) <= tolerance_s]
            if candidates:
                _ = ((best := min(candidates, key=lambda a: abs(a - end_orig))), (cand_frame := _snap_to_frame(best, fps)))
                if cand_frame - cursor >= 1.0 / fps:
                    _ = ((end_new := cand_frame), (snapped_to := round(best, 4)))
        _ = ((new_dur := max(1.0 / fps, round(end_new - cursor, 6))), (new_l := (_snap_to_frame(shot.l_cut_s, fps) if shot.l_cut_s > 0 else 0.0)), (new_j := (_snap_to_frame(
          shot.j_cut_s, fps) if shot.j_cut_s > 0 else 0.0)), aligned.append(shot.model_copy(update={'duration_s': new_dur, 'l_cut_s': new_l, 'j_cut_s': new_j})), edits.append({
          'shot_id': shot.id, 'orig_end_s': round(end_orig, 4), 'aligned_end_s': round(cursor + new_dur, 4), 'snapped_anchor_s': snapped_to, 'delta_ms': round((cursor + new_dur -
          end_orig) * 1000.0, 1)}))
        cursor += new_dur
    return (aligned, edits)
def _count_speech_units(text: str, language: Literal['auto', 'cjk', 'latin']) -> tuple[str, int]:
    return ((cjk_n := len(_CJK_RX.findall(text))), (latin_n := len(_LATIN_WORD_RX.findall(text))), ('cjk', cjk_n) if language == 'cjk' or (language == 'auto' and cjk_n >=
      latin_n and (cjk_n > 0)) else ('latin', latin_n))[-1]
def validate_doc_timeline(spec: DocTimelineSpec, *, profile_override: str | None=None) -> dict[str, Any]:
    _ = ((prof := resolve_doc_profile(profile_override or spec.profile, spec.profile_overrides)), (fails := []), (warnings := []), (shot_reports := []), (shots := spec.shots))
    for i, s in enumerate(shots):
        _ = ((prev_l := (shots[i - 1].l_cut_s if i > 0 else 0.0)), (next_j := (shots[i + 1].j_cut_s if i + 1 < len(shots) else 0.0)))
        if s.kind == 'broll' and s.duration_s <= prof.single_side_broll_max_s + 1e-06:
            if prev_l > 0.0 and next_j > 0.0:
                fails.append(f'DOUBLE_SIDED_SHORT_BROLL_COLLISION: shot {s.id!r} (' + f'{s.duration_s:.2f}s <= {prof.single_side_broll_max_s:.2f}' +
                f's) has both incoming L-cut ({prev_l:.2f}s) and outgoing J-cut (' + f'{next_j:.2f}s)')
        _ = (fails.append(f'BRIDGE_OVERFLOW: shot {s.id!r} duration {s.duration_s:.2f}' + f's < prev_l ({prev_l:.2f}s) + next_j ({next_j:.2f}s)') if prev_l + next_j >
          s.duration_s + 1e-06 else None, (pacing_rate := None), (pacing_unit := None))
        if s.text.strip():
            lang, units = _count_speech_units(s.text, s.language)
            if units > 0:
                _ = ((spoken_s := (s.speech_duration_s if s.speech_duration_s is not None else s.duration_s + s.l_cut_s + s.j_cut_s)), (pacing_rate := round(spoken_s / units, 4)),
                (pacing_unit := ('s/char' if lang == 'cjk' else 's/word')))
                lo, hi = (prof.cjk_min_s_per_char, prof.cjk_max_s_per_char) if lang == 'cjk' else (prof.latin_min_s_per_word, prof.latin_max_s_per_word)
                if pacing_rate < lo - 1e-06 or pacing_rate > hi + 1e-06:
                    fails.append(
                        f"SPEECH_PACING_OUT_OF_BAND: shot {s.id!r} {pacing_rate:.3f} "
                        + f"{pacing_unit} outside [{lo:.2f}, {hi:.2f}] ({units} units over "
                        + f"{spoken_s:.2f}s)"
                    )
        _ = (fails.append(f'BREATH_GAP_TOO_SHORT: shot {s.id!r} breath_after_s=' + f'{s.breath_after_s:.2f}s < {prof.min_breath_gap_s:.2f}s') if s.breath_after_s is not None and
          s.breath_after_s < prof.min_breath_gap_s - 1e-06 else None, shot_reports.append({'id': s.id, 'kind': s.kind, 'duration_s': s.duration_s, 'incoming_l_cut_s': prev_l,
          'outgoing_j_cut_s': next_j, 'pacing_rate': pacing_rate, 'pacing_unit': pacing_unit, 'breath_after_s': s.breath_after_s}))
    return {'profile': prof.name, 'total_duration_s': round(sum(s.duration_s for s in shots), 4), 'shots_checked': len(shots), 'shots': shot_reports, 'fails': fails, 'warnings':
      warnings, 'verdict': 'FAIL' if fails else 'PASS'}
def _synth_bandlimited_pink_room_tone(n_samples: int, target_dbfs: float, seed: int=42) -> np.ndarray:
    _ = ((rng := np.random.default_rng(seed)), (n := max(64, int(n_samples))), (n_fft := (1 << int(np.ceil(np.log2(n))))), (freqs := np.fft.rfftfreq(n_fft, d=1.0 / RATE)), (
      mask := ((freqs >= 60.0) & (freqs <= 4500.0))), (shaping := np.zeros_like(freqs, dtype=np.float64)), shaping.__setitem__(mask, 1.0 / np.sqrt(np.maximum(freqs[mask], 60.0))),
      (hi := (freqs > 2500.0)))
    shaping[hi] *= np.exp(-((freqs[hi] - 2500.0) / 1400.0) ** 2)
    _ = ((stereo := np.empty((n, 2), dtype=np.float32)), (target_rms := (10.0 ** (target_dbfs / 20.0))))
    for ch in range(2):
        _ = ((white := rng.standard_normal(n_fft)), (spec := (np.fft.rfft(white) * shaping)), (tone := np.fft.irfft(spec, n=n_fft)[:n]), (rms := float(np.sqrt(np.mean(tone * tone)
          + 1e-18))))
        tone = tone * (target_rms / rms) if rms > 0 else tone
        stereo[:, ch] = np.clip(tone, -0.5, 0.5).astype(np.float32)
    return stereo
def mix_room_tone(voice_wav: Path | str, out_wav: Path | str, *, total_s: float | None=None, room_tone_wav: Path | str | None=None, room_tone_lufs: float=-48.0, seed:
  int=42) -> dict[str, Any]:
    _ = ((voice := _load_stereo_48k(Path(voice_wav))), (n := (max(len(voice), int(round(total_s * RATE))) if total_s is not None else len(voice))))
    if n <= 0:
        raise ValueError('audio length must be positive')
    padded_voice = np.zeros((n, 2), dtype=np.float32)
    padded_voice[:min(n, len(voice))] = voice[:min(n, len(voice))]
    if room_tone_wav is not None and Path(room_tone_wav).is_file():
        rt_src = _load_stereo_48k(Path(room_tone_wav))
        if len(rt_src) == 0:
            rt = _synth_bandlimited_pink_room_tone(n, room_tone_lufs, seed=seed)
        else:
            _ = ((reps := ((n + len(rt_src) - 1) // len(rt_src))), (rt := np.tile(rt_src, (reps, 1))[:n].copy()), (cur_rms := float(np.sqrt(np.mean(rt.astype(np.float64) ** 2) +
              1e-18))), (target_rms := (10.0 ** (room_tone_lufs / 20.0))), (rt := np.clip(rt * (target_rms / cur_rms), -0.5, 0.5).astype(np.float32)))
        rt_source = Path(room_tone_wav).name
    else:
        _ = ((rt := _synth_bandlimited_pink_room_tone(n, room_tone_lufs, seed=seed)), (rt_source := 'synthetic_pink_room_tone'))
    fade = min(int(round(0.015 * RATE)), n // 4)
    if fade > 1:
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)[:, None]
        rt[:fade] *= ramp
        rt[-fade:] *= ramp[::-1]
    _ = ((mixed := np.clip(padded_voice + rt, -1.0, 1.0)), (out := Path(out_wav)), out.parent.mkdir(parents=True, exist_ok=True))
    with wave.open(str(out), 'wb') as wf:
        _ = (wf.setnchannels(2), wf.setsampwidth(2), wf.setframerate(RATE), wf.writeframes((mixed * 32767.0).astype('<i2').tobytes()))
    return ((win := int(round(0.1 * RATE))), (interior := mixed[fade:max(fade + win, n - fade)].mean(axis=1).astype(np.float64)), (n_blocks := max(1, len(interior) // win)), (
      block_rms := np.sqrt(np.mean(interior[:n_blocks * win].reshape(n_blocks, win) ** 2, axis=1) + 1e-18)), (min_floor_dbfs := round(float(20.0 * np.log10(block_rms.min())), 2)),
      (rt_rms_dbfs := round(float(20.0 * np.log10(np.sqrt(np.mean(rt.astype(np.float64) ** 2) + 1e-18))), 2)), {'out': str(out), 'sha256': sha256_file(out), 'duration_s': round(
      n / RATE, 4), 'room_tone_source': rt_source, 'target_room_tone_lufs': room_tone_lufs, 'measured_room_tone_dbfs': rt_rms_dbfs, 'min_window_floor_dbfs': min_floor_dbfs,
      'digital_vacuum_free': min_floor_dbfs > -68.0})[-1]
def assemble_doc_timeline(spec: DocTimelineSpec, out_mp4: Path | str, *, profile_override: str | None=None) -> dict[str, Any]:
    prof = resolve_doc_profile(profile_override or spec.profile, spec.profile_overrides)
    aligned_shots, align_report = align_lj_cuts(spec.shots, fps=spec.fps, words_json=spec.words_json, audio_wav=spec.voice_wav, tolerance_s=prof.align_tolerance_s,
      silence_dbfs=prof.silence_dbfs)
    _ = ((aligned_spec := spec.model_copy(update={'shots': tuple(aligned_shots)})), (validation := validate_doc_timeline(aligned_spec, profile_override=prof.name)))
    if validation['fails']:
        raise ValueError('doc_timeline validation failed: ' + '; '.join(validation['fails']))
    _ = ((out := Path(out_mp4)), out.parent.mkdir(parents=True, exist_ok=True), (rt_report := None), (mixed_audio := None), (total_s := validation['total_duration_s']))
    if spec.voice_wav is not None and spec.voice_wav.is_file():
        _ = ((mixed_audio := out.with_suffix('.roomtone.wav')), (rt_report := mix_room_tone(spec.voice_wav, mixed_audio, total_s=total_s, room_tone_wav=spec.room_tone_wav,
          room_tone_lufs=prof.room_tone_lufs)))
    if all(s.source is not None and s.source.is_file() for s in aligned_shots):
        _ = ((concat_list := out.with_suffix('.concat.txt')), (lines := []))
        for s in aligned_shots:
            assert s.source is not None
            _ = (lines.append(f"file '{s.source.resolve().as_posix()}'"), lines.append(f'outpoint {s.duration_s:.6f}'))
        _ = (concat_list.write_text('\n'.join(lines) + '\n', encoding='utf-8'), (cmd := [tool('ffmpeg'), '-v', 'error', '-y', '-nostdin', '-f', 'concat', '-safe', '0', '-i', str(
          concat_list)]), cmd.extend(['-i', str(mixed_audio), '-map', '0:v:0', '-map', '1:a:0', '-c:a', 'aac', '-b:a', '192k', '-ar', str(RATE)]) if mixed_audio is not None else
          cmd.extend(['-map', '0:v:0', '-an']), cmd.extend(['-vf', f'fps={spec.fps},format=yuv420p', '-c:v', 'libx264', '-preset', 'fast', '-crf', '18', '-shortest', str(out)]),
          run(cmd, out=out), concat_list.unlink(missing_ok=True), (status := 'HOLD_ASSEMBLED'))
    else:
        status = 'HOLD_PLANNED'
    return ((report_path := out.with_suffix('.doc_timeline.json')), (result := {'status': status, 'profile': prof.name, 'out': str(out), 'validation': validation, 'alignment':
      align_report, 'room_tone': rt_report}), atomic_write_json(report_path, result), result)[-1]
def main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge doc-timeline', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), (sub := ap.add_subparsers(
      dest='cmd', required=True)), (p_val := sub.add_parser('validate')), p_val.add_argument('spec', type=Path), p_val.add_argument('--profile', default=None, choices=tuple(
      DOC_PROFILES)), (p_asm := sub.add_parser('assemble')), p_asm.add_argument('spec', type=Path), p_asm.add_argument('--profile', default=None, choices=tuple(DOC_PROFILES)),
      p_asm.add_argument('--out', type=Path, required=True), (a := ap.parse_args(argv)))
    try:
        spec = DocTimelineSpec.model_validate_json(a.spec.read_bytes())
        if a.cmd == 'validate':
            return ((r := validate_doc_timeline(spec, profile_override=a.profile)), print(json.dumps(r, ensure_ascii=False, indent=1)), 1 if r['fails'] else 0)[-1]
        return ((r := assemble_doc_timeline(spec, a.out, profile_override=a.profile)), print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
if __name__ == '__main__':
    sys.exit(main())
