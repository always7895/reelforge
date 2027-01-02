'Isochronous multilingual dubbing & subtitle localization planner with speaking-rate guardrails.'
from __future__ import annotations

import argparse
import base64
import http.client
import json
import os
import re
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple

import numpy as np

from reelforge import memory, net_guard
from reelforge.audio.asr import RATE, FasterWhisperAligner, samples
from reelforge.audio.words import Word, Words, align_script_to_asr_words, estimate_words, speech_seconds, spoken
from reelforge.backends._http_media import atomic_write_verified_media, post_media_json, validate_service_url
from reelforge.backends.base import BackendError
from reelforge.backends.http_job import mask_secret
from reelforge.backends.registry import local_gpu_disabled, model_license
from reelforge.clip.beatsync import find_beats
from reelforge.media import atomic_write_json, audio_seconds, is_media, probe, run, sha256_file, tool
from reelforge.net_guard import build_safe_opener, is_local
from reelforge.post import audio_master, subtitles
from reelforge.post.audio_master import prepare_bed
from reelforge.post.subtitles import srt

ATEMPO_MIN, ATEMPO_MAX = (0.85, 1.25)
LOCALE_PACE: dict[str, float] = {'en': 1.0, 'es': 1.08, 'ja': 0.96, 'zh-tw': 1.0, 'zh-cn': 1.0, 'zh': 1.0, 'ko': 1.0, 'fr': 1.05, 'de': 1.06}
def _parse_srt_time(ts: str) -> float:
    m = re.fullmatch('(\\d{2}):(\\d{2}):(\\d{2})[,.](\\d{3})', ts.strip())
    if not m:
        raise ValueError(f'invalid SRT timestamp: {ts!r}')
    h, mi, s, ms = map(int, m.groups())
    return h * 3600.0 + mi * 60.0 + s + ms / 1000.0
def parse_srt(text: str) -> list[dict[str, Any]]:
    _ = ((blocks := re.split('\\r?\\n\\r?\\n+', text.strip())), (out := []))
    for idx, block in enumerate(blocks, 1):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        time_line_idx = 1 if '-->' in lines[1] else 0 if '-->' in lines[0] else -1
        if time_line_idx < 0:
            continue
        (a, b), body = (lines[time_line_idx].split('-->', 1), ' '.join(lines[time_line_idx + 1:]).strip())
        if not body:
            continue
        start_s, end_s = (_parse_srt_time(a), _parse_srt_time(b))
        if end_s <= start_s:
            raise ValueError(f'SRT cue {idx} ends before it starts')
        out.append({'id': f'seg_{idx:03d}', 'start_s': round(start_s, 4), 'end_s': round(end_s, 4), 'text': body})
    if not out:
        raise ValueError('SRT input contains no subtitle cues')
    return out
def load_source_segments(source_path: Path | str) -> list[dict[str, Any]]:
    p = Path(source_path)
    if not p.is_file():
        raise FileNotFoundError(f'source file not found: {p}')
    text = p.read_text(encoding='utf-8')
    if p.suffix.lower() == '.srt':
        return parse_srt(text)
    data = json.loads(text)
    if isinstance(data, dict) and 'words' in data:
        return ((w := Words.model_validate(data)), [{'id': f'cue_{i:03d}', 'start_s': round(c.start_s, 4), 'end_s': round(c.end_s, 4), 'text': c.text} for i, c in enumerate(
          w.cues(), 1)])[-1]
    rows = data.get('segments') if isinstance(data, dict) else data
    if not isinstance(rows, list) or not rows:
        raise ValueError("JSON input must be words.json, a non-empty list of segments, or {'segments': [...]}")
    out = []
    for i, item in enumerate(rows, 1):
        if not isinstance(item, dict) or not str(item.get('text', '')).strip():
            raise ValueError(f'segment {i} is missing non-empty text')
        _ = ((start_s := float(item['start_s'])), (end_s := float(item['end_s'])))
        if start_s < 0 or end_s <= start_s:
            raise ValueError(f'segment {i} has invalid time range {start_s}..{end_s}')
        out.append({'id': str(item.get('id') or f'seg_{i:03d}'), 'start_s': round(start_s, 4), 'end_s': round(end_s, 4), 'text': str(item['text']).strip(), **({'dub_wav': str(
          item['dub_wav'])} if item.get('dub_wav') else {})})
    return out
def clamp_atempo(raw_tempo: float) -> float:
    return round(min(ATEMPO_MAX, max(ATEMPO_MIN, raw_tempo)), 4)
def estimate_target_seconds(text: str, target_lang: str, dub_wav: Path | None=None) -> float:
    if dub_wav is not None and dub_wav.is_file():
        return round(audio_seconds(dub_wav), 4)
    return ((pace := LOCALE_PACE.get(target_lang.strip().lower(), 1.0)), round(speech_seconds(text, speed=pace), 4))[-1]
def _normalize_segment_order(segments: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    _ = ((ordered := sorted(segments, key=lambda s: (float(s['start_s']), float(s['end_s'])))), (out := []), (warns := []), (prev_end := 0.0))
    for seg in ordered:
        s0, e0 = (float(seg['start_s']), float(seg['end_s']))
        if s0 < prev_end:
            _ = (warns.append({'segment_id': seg['id'], 'code': 'OVERLAP_CLAMPED', 'advice': f'Clamped overlapping cue start {s0:.4f}s -> {prev_end:.4f}' +
              's to preserve monotonic Words order.'}), (s0 := prev_end))
            if e0 <= s0 + 0.0001:
                e0 = round(s0 + 0.05, 4)
        _ = (out.append({**seg, 'start_s': round(s0, 4), 'end_s': round(e0, 4)}), (prev_end := round(e0, 4)))
    return (out, warns)
def _translate_via_openai_compat(segments: list[dict[str, Any]], target_lang: str, *, base_url: str, model: str, api_key: str='', opener: Callable[..., Any] | None=None) -> list[
  str]:
    url = base_url.strip().rstrip('/')
    if not url:
        raise ValueError('translation base_url is required for online mode')
    if is_local(url) and local_gpu_disabled():
        raise BackendError('local translation endpoint blocked while local GPU is disabled (--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)')
    if not is_local(url) and (not url.startswith('https://')):
        raise ValueError('remote translation endpoint must use https')
    _ = ((endpoint := (url if url.endswith('/chat/completions') else f'{url}/chat/completions')), (prompt := {'task': 'isochronous_subtitle_translation', 'target_lang':
      target_lang, 'instructions': 'Translate each item naturally to match the allowed slot_s duration. Return ONLY JSON' ' {"translations": ["..."]} with the exact same length.',
      'segments': [{'id': s['id'], 'slot_s': round(s['end_s'] - s['start_s'], 3), 'text': s['text']} for s in segments]}), (body := json.dumps({'model': model, 'temperature': 0.2,
      'messages': [{'role': 'system', 'content': 'You are a precise subtitle localizer. Output valid JSON only.'}, {'role': 'user', 'content': json.dumps(prompt,
      ensure_ascii=False)}]}, ensure_ascii=False).encode('utf-8')), (headers := {'Content-Type': 'application/json', 'Accept': 'application/json'}))
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    _ = ((req := urllib.request.Request(endpoint, data=body, headers=headers, method='POST')), (open_fn := (opener or build_safe_opener().open)))
    try:
        with open_fn(req, timeout=60) as r:
            res = json.loads(r.read(2 * 1024 * 1024))
    except urllib.error.HTTPError as e:
        msg = f'HTTP {e.code}'
        raise RuntimeError(f"translation endpoint error: {(msg.replace(api_key, '***') if api_key else msg)}") from None
    except (OSError, http.client.HTTPException, ValueError) as e:
        txt = str(e).replace(api_key, '***') if api_key else str(e)
        raise RuntimeError(f'translation endpoint failed: {txt}') from None
    content = (((res.get('choices') or [{}])[0].get('message') or {}).get('content') or '').strip()
    _ = ((content := (re.sub('^```(?:json)?\\s*|\\s*```$', '', content) if content.startswith('```') else content)), (parsed := json.loads(content)), (items := (parsed.get(
      'translations') if isinstance(parsed, dict) else parsed)))
    if not isinstance(items, list) or len(items) != len(segments) or (not all(isinstance(x, str) and x.strip() for x in items)):
        raise ValueError('translation endpoint did not return matching translations list')
    return [x.strip() for x in items]
def _resolve_translations(segments: list[dict[str, Any]], target_lang: str, *, translations: dict[str, str] | list[str] | None=None, use_llm: bool=False, base_url: str |
  None=None, model: str | None=None, api_key: str | None=None, opener: Callable[..., Any] | None=None) -> tuple[list[str], str]:
    if translations is not None:
        if isinstance(translations, list):
            if len(translations) != len(segments):
                raise ValueError(f'translations list length ({len(translations)}) must match segments ({len(segments)})')
            return ([str(t).strip() for t in translations], 'provided')
        if isinstance(translations, dict):
            out = []
            for s in segments:
                val = translations.get(s['id']) or translations.get(s['text'])
                if not isinstance(val, str) or not val.strip():
                    raise ValueError(f"missing translation for segment {s['id']!r}")
                out.append(val.strip())
            return (out, 'provided')
        raise ValueError('translations must be a dict or list')
    if use_llm:
        _ = ((url := (base_url or os.environ.get('REELFORGE_LLM_BASE_URL', ''))), (mdl := (model or os.environ.get('REELFORGE_LLM_MODEL', ''))), (key := (api_key if api_key is not
          None else os.environ.get('REELFORGE_LLM_API_KEY', ''))))
        if not url or not mdl:
            raise ValueError('online translation requires REELFORGE_LLM_BASE_URL and REELFORGE_LLM_MODEL')
        return (_translate_via_openai_compat(segments, target_lang, base_url=url, model=mdl, api_key=key, opener=opener), 'openai_compat')
    return ([f"[{target_lang}] {s['text']}" for s in segments], 'offline_stub')
def _remix_localized_video(video_path: Path, dub_wav: Path, out_video: Path, *, bgm_path: Path | None=None, overall_atempo: float=1.0) -> dict[str, Any]:
    if not video_path.is_file() or not is_media(video_path):
        raise ValueError(f'video not found or invalid media: {video_path}')
    if not dub_wav.is_file() or not is_media(dub_wav):
        raise ValueError(f'dub audio not found or invalid media: {dub_wav}')
    info = probe(video_path)
    num, den = map(int, info['fps'].split('/'))
    _ = ((duration_s := (info['frames'] / (num / den))), (tempo := clamp_atempo(overall_atempo)))
    with tempfile.TemporaryDirectory() as td:
        _ = ((tmp := Path(td)), (timed_dub := (tmp / 'dub_timed.wav')), (af := f'atempo={tempo:.4f},aresample=48000,apad,atrim=end={duration_s:.6f}'), run([tool('ffmpeg'), '-v',
          'error', '-y', '-nostdin', '-i', str(dub_wav), '-af', af, '-ac', '2', '-c:a', 'pcm_f32le', str(timed_dub)], out=timed_dub), (master_wav := (tmp / 'localized_master.wav')
          ), (duck_info := {}))
        if bgm_path is not None:
            if not bgm_path.is_file() or not is_media(bgm_path):
                raise ValueError(f'bgm not found or invalid media: {bgm_path}')
            _ = ((mix_wav := (tmp / 'mix.wav')), (duck_info := audio_master.duck(bgm_path, timed_dub, mix_wav, duration_s, loop=True)), (master_info := audio_master.master(
              mix_wav, master_wav, lufs=-14.0, max_peak=-2.0)))
        else:
            master_info = audio_master.master(timed_dub, master_wav, lufs=-14.0, max_peak=-1.5)
        _ = (out_video.parent.mkdir(parents=True, exist_ok=True), run([tool('ffmpeg'), '-v', 'error', '-y', '-nostdin', '-i', str(video_path), '-i', str(master_wav), '-map',
          '0:v:0', '-map', '1:a:0', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-t', f'{duration_s:.6f}', '-movflags', '+faststart', str(out_video)], out=out_video))
    return {'video': str(out_video), 'applied_atempo': tempo, 'duration_s': round(duration_s, 3), 'ducking': duck_info, 'master': master_info}
def localize(source_path: Path | str, target_lang: str, out_dir: Path | str, *, translations: dict[str, str] | list[str] | None=None, use_llm: bool=False, base_url: str |
  None=None, model: str | None=None, api_key: str | None=None, opener: Callable[..., Any] | None=None, video_path: Path | str | None=None, dub_wav: Path | str | None=None,
  bgm_path: Path | str | None=None, width: int=1080, height: int=1920) -> dict[str, Any]:
    lang = target_lang.strip()
    if not lang or not re.fullmatch('[A-Za-z0-9_-]{2,16}', lang):
        raise ValueError(f'invalid target_lang: {target_lang!r}')
    raw_segments = load_source_segments(source_path)
    segments, overlap_warnings = _normalize_segment_order(raw_segments)
    (translated_texts, mode), out = (_resolve_translations(segments, lang, translations=translations, use_llm=use_llm, base_url=base_url, model=model, api_key=api_key,
      opener=opener), Path(out_dir))
    _ = (out.mkdir(parents=True, exist_ok=True), (plan_rows := []), (all_words := []), (warnings := list(overlap_warnings)))
    for seg, tr_text in zip(segments, translated_texts):
        _ = ((start_s := float(seg['start_s'])), (end_s := float(seg['end_s'])), (slot_s := round(end_s - start_s, 4)), (seg_wav := (Path(seg['dub_wav']) if seg.get('dub_wav')
          else None)), (est_s := estimate_target_seconds(tr_text, lang, seg_wav)), (raw_tempo := round(est_s / max(slot_s, 0.0001), 4)), (clamped := clamp_atempo(raw_tempo)), (
          seg_warnings := []), (trim_advice := ''), (status := 'OK'))
        if raw_tempo > ATEMPO_MAX:
            _ = ((status := 'DURATION_OVERFLOW_WARN'), seg_warnings.append('DURATION_OVERFLOW_WARN'), (trim_pct := round((1.0 - ATEMPO_MAX / raw_tempo) * 100.0, 1)), (
              target_chars := max(1, round(len(tr_text) * (ATEMPO_MAX / raw_tempo)))), (trim_advice := (f'Translated text needs ~{est_s:.2f}s for {slot_s:.2f}s slot (raw ' +
              f'{raw_tempo:.2f}x > {ATEMPO_MAX}x). Shorten by ~{trim_pct}' + f'% (to <= {target_chars} chars) so atempo stays within [' +
              f'{ATEMPO_MIN}, {ATEMPO_MAX}] without breaking cut points.')), warnings.append({'segment_id': seg['id'], 'code': 'DURATION_OVERFLOW_WARN', 'raw_tempo': raw_tempo,
              'advice': trim_advice}))
        elif raw_tempo < ATEMPO_MIN:
            status = 'UNDERFLOW_PADDED'
        seg_id = re.sub('[^A-Za-z0-9_-]', '_', seg['id'])[:64] or 'seg'
        _ = ((seg_id := ('s' + seg_id if not seg_id[0].isalnum() else seg_id)), (prev_word_end := (all_words[-1].end_s if all_words else 0.0)), (w_start := max(start_s,
          prev_word_end)), (w_end := max(end_s, round(w_start + 0.0001, 4))))
        try:
            seg_words = estimate_words(tr_text, seg_id, w_start, w_end)
        except ValueError:
            _ = ((seg_words := [Word(word=tr_text.strip(), start_s=round(w_start, 4), end_s=round(max(w_end, w_start + 0.0001), 4), segment_id=seg_id, line_idx=0)]),
              seg_warnings.append('SHORT_SLOT_COLLAPSED'), warnings.append({'segment_id': seg['id'], 'code': 'SHORT_SLOT_COLLAPSED', 'advice':
              f'Slot {slot_s:.4f}s too short for per-word timing; collapsed to single cue word.'}))
        _ = (all_words.extend(seg_words), plan_rows.append({'id': seg['id'], 'start_s': start_s, 'end_s': end_s, 'slot_s': slot_s, 'source_text': seg['text'], 'translated_text':
          tr_text, 'estimated_s': est_s, 'raw_tempo': raw_tempo, 'clamped_atempo': clamped, 'status': status, 'warnings': seg_warnings, 'trim_advice': trim_advice}))
    _ = ((words_obj := Words(timing_source='script_estimated', words=tuple(all_words))), (words_file := (out / f'words_{lang}.json')), atomic_write_json(words_file,
      words_obj.model_dump(mode='json')), (sub_files := subtitles.write(words_obj, out, f'subtitles_{lang}', width=width, height=height)), (remix_info := None))
    if video_path is not None and dub_wav is not None:
        v_p, d_p = (Path(video_path), Path(dub_wav))
        v_info = probe(v_p)
        v_num, v_den = map(int, v_info['fps'].split('/'))
        _ = ((v_dur := (v_info['frames'] / (v_num / v_den))), (d_dur := audio_seconds(d_p)), (overall_raw := (d_dur / max(v_dur, 0.0001))))
        if overall_raw > ATEMPO_MAX:
            _ = ((clipped_tail_s := round(max(0.0, d_dur / ATEMPO_MAX - v_dur), 3)), warnings.append({'segment_id': '__dub__', 'code': 'DURATION_OVERFLOW_WARN', 'raw_tempo':
              round(overall_raw, 4), 'clipped_tail_s': clipped_tail_s, 'advice': f'Dub WAV ({d_dur:.2f}s) exceeds {ATEMPO_MAX}x of video (' +
              f'{v_dur:.2f}s); clamped to {ATEMPO_MAX}x (~{clipped_tail_s:.2f}' + 's tail trimmed).'}))
        remix_info = _remix_localized_video(v_p, d_p, out / f'localized_{lang}.mp4', bgm_path=Path(bgm_path) if bgm_path else None, overall_atempo=overall_raw)
    return ((manifest := {'schema_version': 1, 'target_lang': lang, 'translation_mode': mode, 'atempo_bounds': [ATEMPO_MIN, ATEMPO_MAX], 'segment_count': len(plan_rows),
      'overflow_count': sum((1 for r in plan_rows if r['status'] == 'DURATION_OVERFLOW_WARN')), 'segments': plan_rows, 'warnings': warnings, 'files': {'words': words_file.name,
      'subtitles': sub_files, **({'video': Path(remix_info['video']).name} if remix_info else {})}, 'remix': remix_info}), (manifest_file := (out / f'localize_{lang}.json')),
      atomic_write_json(manifest_file, manifest), manifest)[-1]
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge localize', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('source',
      type=Path, help='source words.json, segments JSON, or .srt'), ap.add_argument('--target-lang', required=True, help='target locale(s), comma-separated (e.g. en,ja,es,zh-TW)')
      , ap.add_argument('--out', type=Path, required=True, help='output directory'), ap.add_argument('--translations', type=Path,
      help='optional JSON mapping {id_or_text: translated} or list'), ap.add_argument('--llm', action='store_true', help='translate via OpenAI-compatible REELFORGE_LLM_BASE_URL'),
      ap.add_argument('--video', type=Path, help='optional original video to remix with localized dub'), ap.add_argument('--dub', type=Path,
      help='optional localized dub WAV to remix onto --video'), ap.add_argument('--bgm', type=Path, help='optional BGM WAV for sidechain ducking during remix'), ap.add_argument(
      '--size', default='1080x1920', help='WIDTHxHEIGHT for ASS subtitles'), (a := ap.parse_args(argv)))
    try:
        (width, height), tr_data, langs, results = (map(int, a.size.lower().split('x')), json.loads(a.translations.read_text(encoding='utf-8')) if a.translations else None, [
          x.strip() for x in a.target_lang.split(',') if x.strip()], {})
        for lang in langs:
            _ = ((per_lang_tr := (tr_data.get(lang) if isinstance(tr_data, dict) and lang in tr_data and isinstance(tr_data[lang], (dict, list)) else tr_data)),
              results.__setitem__(lang, localize(a.source, lang, a.out, translations=per_lang_tr, use_llm=a.llm, video_path=a.video, dub_wav=a.dub, bgm_path=a.bgm, width=width,
              height=height)))
        out_obj = results[langs[0]] if len(langs) == 1 else {'languages': results}
    except (ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(out_obj, ensure_ascii=False, indent=1)), 0)[-1]
if __name__ == '__main__':
    sys.exit(main())
MAX_MUSIC_BYTES, LicenseTier = (256 * 1024 * 1024, Literal['unknown', 'basic_free', 'pro', 'premier'])
def _safe_music_url(base_url: str, path: str, *, allow_local_gpu: bool=False) -> str:
    url, _ = validate_service_url(base_url, path, label='music adapter', allow_local_gpu=allow_local_gpu)
    return url
def _post_music(url: str, payload: dict[str, Any], *, token_env: str='', timeout: float=300.0) -> bytes:
    return post_media_json(url, payload, label='music service', accept='audio/wav, application/octet-stream', token_env=token_env, timeout=timeout, max_bytes=MAX_MUSIC_BYTES)
def _write_verified_audio(out: Path, raw: bytes) -> Path:
    dest, _ = atomic_write_verified_media(raw, out, label='music service', max_bytes=MAX_MUSIC_BYTES, default_suffix='.wav')
    return dest
class _HTTPMusicGenAdapter:
    name: str = ''
    model_id: str = ''
    prompt_field: str = 'prompt'
    env_url: str = ''
    env_key: str = ''
    max_seconds: float = 600.0
    rights: dict[str, str] = {}
    def __init__(self, base_url: str | None=None, *, allow_local_gpu: bool=False):
        _ = (setattr(self, 'base_url', (base_url or os.environ.get(self.env_url, '')).strip()), setattr(self, 'allow_local_gpu', bool(allow_local_gpu)))
    def generate(self, prompt: str, out: Path, *, seconds: float=24.0, lyrics: str='', instrumental: bool=True, seed: int=42) -> dict[str, Any]:
        if not self.base_url:
            raise BackendError(f'set {self.env_url} for {self.name}')
        if not prompt.strip():
            raise ValueError('music prompt cannot be empty')
        if not 4.0 <= seconds <= self.max_seconds:
            raise ValueError(f'seconds must be between 4 and {int(self.max_seconds)}')
        return ((url := _safe_music_url(self.base_url, '/v1/music/generate', allow_local_gpu=self.allow_local_gpu)), (raw := _post_music(url, {'model': self.model_id,
          self.prompt_field: prompt.strip(), 'lyrics': '' if instrumental else lyrics, 'instrumental': bool(instrumental), 'duration_s': float(seconds), 'seed': int(seed),
          'format': 'wav'}, token_env=self.env_key)), (dest := _write_verified_audio(Path(out), raw)), {'provider': self.name, 'path': str(dest), 'sha256': sha256_file(dest),
          'seconds': round(audio_seconds(dest), 3), 'rights': dict(self.rights)})[-1]
class ACEStepMusicAdapter(_HTTPMusicGenAdapter):
    name, model_id, prompt_field = ('ace_step_1_5', 'ace-step-1.5', 'prompt')
    env_url, env_key, max_seconds = ('REELFORGE_ACESTEP_URL', 'REELFORGE_ACESTEP_KEY', 600.0)
    rights = {'commercial_use': model_license('ace_step_1_5').commercial_use, 'license_id': model_license('ace_step_1_5').license_id, 'caveat':
      'ACE-Step 1.5 MIT open-source weights'}
class DiffRhythmMusicAdapter(_HTTPMusicGenAdapter):
    name, model_id, prompt_field = ('diffrhythm_2', 'diffrhythm-2', 'style_prompt')
    env_url, env_key, max_seconds = ('REELFORGE_DIFFRHYTHM_URL', 'REELFORGE_DIFFRHYTHM_KEY', 285.0)
    rights = {'commercial_use': model_license('diffrhythm_2').commercial_use, 'license_id': model_license('diffrhythm_2').license_id, 'caveat':
      'DiffRhythm 2 Apache-2.0 open-source weights'}
class DemucsStemAdapter:
    name = 'demucs_htdemucs'
    rights = {'commercial_use': model_license('demucs_htdemucs').commercial_use, 'license_id': model_license('demucs_htdemucs').license_id, 'caveat': model_license(
      'demucs_htdemucs').note}
    def __init__(self, base_url: str | None=None, *, allow_local_gpu: bool=False):
        _ = (setattr(self, 'base_url', (base_url or os.environ.get('REELFORGE_DEMUCS_URL', '')).strip()), setattr(self, 'allow_local_gpu', bool(allow_local_gpu)))
    def separate(self, source_audio: Path, out_dir: Path, *, stem: Literal['no_vocals', 'vocals']='no_vocals') -> dict[str, Any]:
        if not self.base_url:
            raise BackendError('set REELFORGE_DEMUCS_URL for demucs_htdemucs')
        src = Path(source_audio)
        if not src.is_file():
            raise FileNotFoundError(f'missing source audio {src.name}')
        return ((url := _safe_music_url(self.base_url, '/v1/stems/separate', allow_local_gpu=self.allow_local_gpu)), (raw := _post_music(url, {'model': 'htdemucs', 'stem': stem,
          'filename': src.name, 'audio_b64': base64.b64encode(src.read_bytes()).decode('ascii')}, token_env='REELFORGE_DEMUCS_KEY')), (out_path := _write_verified_audio(Path(
          out_dir) / f'{src.stem}.{stem}.wav', raw)), {'provider': self.name, 'stem': stem, 'path': str(out_path), 'sha256': sha256_file(out_path), 'rights': dict(self.rights)})[-
          1]
def ingest_music_export(source_path: Path | str, out_wav: Path | str, *, platform: Literal['suno_ingest', 'udio_ingest']='suno_ingest', license_tier: LicenseTier='unknown',
  total_s: float | None=None, loop: bool=False, seamless_loop: bool=False, fade_out_s: float=0.6) -> dict[str, Any]:
    src = Path(source_path)
    if not src.is_file():
        raise FileNotFoundError(f'missing exported music file: {src.name}')
    if not is_media(src):
        raise ValueError(f'{src.name} is not a recognized audio/media file')
    return ((src_sha := sha256_file(src)), (target_s := (float(total_s) if total_s is not None else max(0.5, audio_seconds(src)))), (bed_path := prepare_bed(src, out_wav,
      total_s=target_s, loop=loop, fade_out_s=fade_out_s, seamless_loop=seamless_loop)), (beats_info := find_beats(bed_path)), (tier_tag := ('pro' if license_tier in ('pro',
      'premier') else 'free')), (lic := model_license(f"{('udio' if platform == 'udio_ingest' else 'suno')}_{tier_tag}")), {'provider': platform, 'source_name': src.name,
      'source_sha256': src_sha, 'bed_path': str(bed_path), 'bed_sha256': sha256_file(bed_path), 'duration_s': round(target_s, 3), 'license_tier': license_tier, 'rights': {
      'commercial_use': lic.commercial_use, 'license_id': lic.license_id, 'caveat': lic.note}, 'beats': beats_info})[-1]
QUIET, MAX_REMOTE_UPLOAD_BYTES = (0.003, 128 * 1024 * 1024)
class Model(NamedTuple):
    repo: str
    revision: str
    megabytes: int
    licence: str
    note: str
MODELS = {'small': Model('Systran/faster-whisper-small', '536b0662742c02347bc0e980a01041f333bce120', 486, 'MIT', 'OpenAI Whisper small, converted by Systran'), 'breeze-asr-25':
  Model('phate334/Breeze-ASR-25-int8-CT2', '94e2fbe7140d7b8094e47352ad0e8a338c4317c6', 1564, 'Apache-2.0', 'MediaTek Research Breeze-ASR-25, converted by a third party, phate334')
  }
def folder(name: str, agreed: bool) -> str:
    if name not in MODELS:
        if not (Path(name) / 'model.bin').is_file():
            raise ValueError(f"--model is {', '.join(MODELS)} or a folder with a CTranslate2 model")
        return name
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    _ = ((m := MODELS[name]), (files := {'repo_id': m.repo, 'revision': m.revision, 'allow_patterns': ['config.json', 'preprocessor_config.json', 'model.bin', 'tokenizer.json',
      'vocabulary.*']}))
    try:
        found = snapshot_download(**files, local_files_only=True)
        if (Path(found) / 'model.bin').is_file():
            return found
    except LocalEntryNotFoundError:
        pass
    print(f'{name}: {m.note}. {m.megabytes} MB from https://huggingface.co/{m.repo}, licence {m.licence}', file=sys.stderr)
    if not agreed and (not sys.stdin.isatty() or input('Download? [y/N] ').strip().lower() not in ('y', 'yes')):
        raise BackendError('nothing was downloaded; agree with --yes')
    return snapshot_download(**files)
def load(name: str, agreed: bool):
    if not FasterWhisperAligner.installed():
        raise BackendError(f'faster-whisper is not installed: "{sys.executable}" -m pip install faster-whisper')
    from faster_whisper import WhisperModel
    try:
        return WhisperModel(folder(name, agreed), device='cpu', compute_type='int8')
    except (BackendError, ValueError):
        raise
    except Exception as e:
        raise BackendError(f'the speech model {name} does not load: {type(e).__name__}: {e}'[:400]) from e
def recognize(model, sound: np.ndarray, language: str | None=None) -> Words:
    if np.abs(sound).max(initial=0) < QUIET:
        raise ValueError('the recording is silent')
    (seconds, out, at), (parts, _) = ((len(sound) / RATE, [], 0.0), model.transcribe(sound, language=language, word_timestamps=True, vad_filter=True,
      condition_on_previous_text=False))
    for n, p in enumerate(parts):
        heard = [(w.word, float(w.start), float(w.end)) for w in p.words or () if spoken(w.word)]
        if not heard:
            continue
        begin, end = (max(at, min((a for _, a, _ in heard))), min(seconds, max((b for _, _, b in heard))))
        if end - begin < 0.05:
            continue
        words = align_script_to_asr_words(' '.join(p.text.split()), heard, f's{n:04d}', begin, end)
        out += words
        at = words[-1].end_s
    if not out:
        raise ValueError('no speech was found in the recording')
    return Words(timing_source='faster_whisper', text_source='recognized', words=tuple(out))
def recognize_remote(media_path: Path | str, *, base_url: str | None=None, model: str='whisper-1', language: str | None=None, api_key: str | None=None, allow_local_gpu:
  bool=False, opener: Callable[..., Any] | None=None) -> Words:
    src = Path(media_path)
    if not src.is_file() or not is_media(src):
        raise ValueError(f'invalid or missing media file: {src.name}')
    if src.stat().st_size > MAX_REMOTE_UPLOAD_BYTES:
        raise ValueError(f'media file exceeds {MAX_REMOTE_UPLOAD_BYTES} byte upload limit')
    _ = ((raw_url := (base_url or os.environ.get('REELFORGE_ASR_BASE_URL', '') or os.environ.get('REELFORGE_LLM_BASE_URL', '')).strip()), (path := ('' if raw_url.rstrip('/')
      .endswith('/audio/transcriptions') else '/audio/transcriptions' if raw_url.rstrip('/').endswith('/v1') else '/v1/audio/transcriptions')))
    (url, _), tok, boundary, fields = (validate_service_url(raw_url, path, label='remote asr', allow_local_gpu=allow_local_gpu), (api_key if api_key is not None else
      os.environ.get('REELFORGE_ASR_API_KEY', '') or os.environ.get('REELFORGE_LLM_API_KEY', '')).strip(), f'----reelforge-{uuid.uuid4().hex}', [('model', model), (
      'response_format', 'verbose_json'), ('timestamp_granularities[]', 'word'), ('timestamp_granularities[]', 'segment')])
    _ = (fields.append(('language', language)) if language else None, (chunks := []), [chunks.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
      .encode()) for k, v in fields], chunks.append((f'--{boundary}' + '\r\nContent-Disposition: form-data; name="file"; filename="' +
      f'{src.name}"\r\nContent-Type: application/octet-stream\r\n\r\n').encode() + src.read_bytes() + f'\r\n--{boundary}--\r\n'.encode()), (headers := {'Content-Type':
      f'multipart/form-data; boundary={boundary}', 'Accept': 'application/json'}))
    if tok and url.startswith('https://'):
        headers['Authorization'] = f'Bearer {tok}'
    _ = ((req := urllib.request.Request(url, data=b''.join(chunks), headers=headers, method='POST')), (do_open := (opener or net_guard.urlopen_safe)))
    try:
        with do_open(req, timeout=180) as r:
            res = json.loads(r.read(16 * 1024 * 1024).decode('utf-8'))
    except urllib.error.HTTPError as e:
        raise BackendError(f'remote asr HTTP {e.code}') from None
    except (urllib.error.URLError, http.client.HTTPException, OSError, ValueError) as e:
        raise BackendError(f'remote asr failed: {mask_secret(str(e), tok)}') from None
    if not isinstance(res, dict):
        raise BackendError('remote asr returned invalid JSON')
    _ = ((out := []), (at := 0.0), (raw_words := (res.get('words') if isinstance(res.get('words'), list) else [])), (raw_segs := (res.get('segments') if isinstance(res.get(
      'segments'), list) else [])))
    if raw_segs and any(isinstance(s, dict) and s.get('words') for s in raw_segs):
        for n, seg in enumerate(raw_segs):
            heard = [(str(w.get('word', '')), float(w.get('start', 0.0)), float(w.get('end', 0.0))) for w in seg.get('words') or () if spoken(str(w.get('word', '')))]
            if not heard:
                continue
            begin, end = (max(at, min((a for _, a, _ in heard))), max((b for _, _, b in heard)))
            if end - begin < 0.05:
                continue
            _ = ((txt := ' '.join(str(seg.get('text') or ' '.join((t for t, _, _ in heard))).split())), (aligned := align_script_to_asr_words(txt, heard, f's{n:04d}', begin, end))
              , out.extend(aligned), (at := aligned[-1].end_s))
    elif raw_words:
        heard = [(str(w.get('word', '')), float(w.get('start', 0.0)), float(w.get('end', 0.0))) for w in raw_words if spoken(str(w.get('word', '')))]
        if heard:
            _ = ((txt := ' '.join(str(res.get('text') or ' '.join((t for t, _, _ in heard))).split())), (out := align_script_to_asr_words(txt, heard, 's0000', max(0.0, heard[0][1]
              ), max((b for _, _, b in heard)))))
    elif raw_segs:
        for n, seg in enumerate(raw_segs):
            txt = ' '.join(str(seg.get('text', '')).split())
            if not spoken(txt):
                continue
            begin, end = (max(at, float(seg.get('start', at))), float(seg.get('end', at)))
            if end - begin < 0.05:
                continue
            _ = ((aligned := align_script_to_asr_words(txt, [(txt, begin, end)], f's{n:04d}', begin, end)), out.extend(aligned), (at := aligned[-1].end_s))
    if not out:
        raise ValueError('no speech was found in the remote transcription')
    return Words(timing_source='remote_asr', text_source='recognized', words=tuple(out))
def _transcribe_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge transcribe', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('media',
      type=Path), ap.add_argument('--out', type=Path, required=True), ap.add_argument('--language', help='such as zh or en; default: the model decides from the first 30 seconds'),
      ap.add_argument('--model', default='small', help=f"{', '.join(MODELS)}, or a folder with a CTranslate2 model"), ap.add_argument('--remote-url', default='',
      help='optional OpenAI-compatible /v1/audio/transcriptions base URL'), ap.add_argument('--remote-model', default='whisper-1', help='model name for --remote-url'),
      ap.add_argument('--yes', action='store_true', help='agree to the download of the model'), memory.add_option(ap), (a := ap.parse_args(argv)))
    try:
        memory.use(a.memory_profile)
        if not a.media.is_file():
            raise ValueError(f'missing {a.media.name}')
        if (there := [f for f in ('words.json', 'words.srt') if (a.out / f).exists()]):
            raise ValueError(f"{a.out} already holds {' and '.join(there)}" + ', perhaps with your corrections; choose another folder')
        if a.remote_url.strip():
            _ = ((words := recognize_remote(a.media, base_url=a.remote_url, model=a.remote_model, language=a.language)), (used_model := a.remote_model))
        else:
            _ = ((sound := samples(a.media)), (words := recognize(load(a.model, a.yes), sound, a.language)), (used_model := a.model))
        _ = (a.out.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out / 'words.json', words.model_dump(mode='json')), (a.out / 'words.srt').write_text(srt(words),
          encoding='utf-8', newline='\n'))
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps({'files': ['words.json', 'words.srt'], 'words': len(words.words), 'model': used_model, 'text_source': 'recognized', 'note':
      'recognized by a machine; read and correct the text before you publish it'}, ensure_ascii=False, indent=1)), 0)[-1]
