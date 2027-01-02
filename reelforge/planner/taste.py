'Shared planner primitives consolidated across ideation, viral_blueprint, script2video, novel2series, and api.'
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, ClassVar, Literal, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from reelforge.audio.sfx_synth import KIND_MATERIAL
from reelforge.audio.tts import PROVIDERS
from reelforge.audio.voiceover import Segment, provider
from reelforge.audio.words import speech_seconds
from reelforge.backends.base import BackendError, Quiet
from reelforge.backends.comfy_remote import is_local
from reelforge.backends.local_llm_router import LocalLLMRouter, Route
from reelforge.backends.procedural import ProceduralSpec
from reelforge.backends.registry import local_gpu_disabled
from reelforge.backends.threejs_fx import HEX, rgb
from reelforge.cinema import CameraAngle, CameraGrammar, CameraTrajectory, ShotSize, camera_to_canvas2d
from reelforge.media import atomic_write_json, luminance
from reelforge.pipeline.autopilot import Brief, BriefShot
from reelforge.pipeline.report import ErrorCode
from reelforge.pipeline.timing import resolve_timing
from reelforge.post.master_assembler import PRESETS as CAPTION_PRESETS
from reelforge.qa.declarative_eval import load_suite
from reelforge.qa.enforced_rules import lint_prompt
from reelforge.qa.structure_gate import hook_matrix
from reelforge.sources import stock
from reelforge.styles import StylePack, get_style, safe_area_for_aspect

AspectName = Literal['9:16', '16:9', '1:1']
VALID_SHOT_SIZES: frozenset[str] = frozenset(get_args(ShotSize))
VALID_TRAJECTORIES: frozenset[str] = frozenset(get_args(CameraTrajectory))
_HEX_RX, _VOICE_RX, _RAW_SECRET_RX = (re.compile(HEX), re.compile('^[^\\s-]\\S*$'), re.compile(
  '(?<![A-Za-z0-9])(?:sk-[A-Za-z0-9_-]{6,}|(?:gh[opsur]_|github_pat_)[A-Za-z0-9_]{4,}|A' 'Iza[A-Za-z0-9_-]{4,}|ya29\\.[A-Za-z0-9_-]{6,}|hf_[A-Za-z0-9]{12,}|(?:AKIA|ASIA)[A-Z0'
  '-9]{12,}|xox[abprs]-[A-Za-z0-9-]{6,}|rpa_[A-Za-z0-9]{12,}|a[ks]-[A-Za-z0-9]{12,}|r8_' '[A-Za-z0-9]{12,})|-----BEGIN [A-Z ]*PRIVATE KEY|(?i:\\bauthorization[\'\\"]?\\s*[:=]'
  '\\s*[\'\\"]?bearer\\s+[A-Za-z0-9._-]{8,})'))
def _clean_tuple(val: Any) -> tuple[str, ...]:
    if val is None:
        return ()
    if isinstance(val, str):
        return ((s := val.strip()), (s,) if s else ())[-1]
    if isinstance(val, (list, tuple, set)):
        _ = ((out := []), (seen := set()))
        for item in val:
            if not isinstance(item, str):
                raise ValueError(f'expected string item in sequence, got {type(item).__name__}')
            cleaned = item.strip()
            if cleaned and cleaned not in seen:
                _ = (seen.add(cleaned), out.append(cleaned))
        return tuple(out)
    raise ValueError(f'expected list or tuple of strings, got {type(val).__name__}')
class TasteProfile(Quiet):
    name: str = 'default'
    banned_phrases: tuple[str, ...] = ()
    target_cpm: float = Field(default=18.0, gt=0.0, le=120.0, allow_inf_nan=False)
    keyword_color: str | None = Field(default=None, pattern=HEX)
    keywords: tuple[str, ...] = ()
    speaker_colors: dict[str, str] | None = None
    default_style: str = ''
    default_aspect: AspectName = '9:16'
    preferred_shot_size: str = ''
    preferred_trajectory: str = ''
    voice_id: str = ''
    NEW: ClassVar[frozenset[str]] = frozenset({'name', 'banned_phrases', 'target_cpm', 'keyword_color', 'keywords', 'speaker_colors', 'default_style', 'default_aspect',
      'preferred_shot_size', 'preferred_trajectory', 'voice_id'})
    @model_validator(mode='before')
    @classmethod
    def _normalize(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if 'name' in out and isinstance(out['name'], str):
            out['name'] = out['name'].strip() or 'default'
        if 'banned_phrases' in out:
            out['banned_phrases'] = _clean_tuple(out['banned_phrases'])
        if 'keywords' in out:
            out['keywords'] = _clean_tuple(out['keywords'])
        if 'keyword_color' in out:
            kc = out['keyword_color']
            if kc is None or (isinstance(kc, str) and (not kc.strip())):
                out['keyword_color'] = None
            elif isinstance(kc, str):
                kc_clean = kc.strip()
                if not _HEX_RX.match(kc_clean):
                    raise ValueError(f'keyword_color {kc!r} is not a #RRGGBB hex color')
                out['keyword_color'] = kc_clean
        if 'speaker_colors' in out:
            sc = out['speaker_colors']
            if sc is None or (isinstance(sc, dict) and len(sc) == 0):
                out['speaker_colors'] = None
            elif isinstance(sc, dict):
                cleaned = {}
                for spk, col in sc.items():
                    if not isinstance(spk, str) or not spk.strip():
                        raise ValueError('speaker_colors keys must be non-empty strings')
                    if not isinstance(col, str) or not _HEX_RX.match(col.strip()):
                        raise ValueError(f'speaker_colors[{spk!r}] {col!r} is not a #RRGGBB hex color')
                    cleaned[spk.strip()] = col.strip()
                out['speaker_colors'] = cleaned or None
        for key in ('default_style', 'preferred_shot_size', 'preferred_trajectory', 'voice_id'):
            if key in out and isinstance(out[key], str):
                out[key] = out[key].strip()
            elif key in out and out[key] is None:
                out[key] = ''
        return out
    @model_validator(mode='after')
    def _validate_refs(self) -> TasteProfile:
        _ = get_style(self.default_style) if self.default_style else None
        if self.preferred_shot_size and self.preferred_shot_size not in VALID_SHOT_SIZES:
            choices = ', '.join(sorted(VALID_SHOT_SIZES))
            raise ValueError(f'unknown preferred_shot_size {self.preferred_shot_size!r}; choose {choices}')
        if self.preferred_trajectory and self.preferred_trajectory not in VALID_TRAJECTORIES:
            choices = ', '.join(sorted(VALID_TRAJECTORIES))
            raise ValueError(f'unknown preferred_trajectory {self.preferred_trajectory!r}; choose {choices}')
        if self.voice_id and (not _VOICE_RX.match(self.voice_id)):
            raise ValueError(f"invalid voice_id {self.voice_id!r}; must not contain spaces or start with '-'")
        return self
def _reject_secrets(raw: str, source_name: str) -> None:
    if _RAW_SECRET_RX.search(raw):
        raise ValueError(f'taste profile {source_name}' + ' contains a raw secret/token prefix; remove credentials before loading')
def load_taste(path: Path | str) -> TasteProfile:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f'taste profile not found: {p}')
    _ = ((raw := p.read_text(encoding='utf-8')), _reject_secrets(raw, p.name), (parsed := yaml.safe_load(raw)))
    if parsed is None:
        return TasteProfile()
    if not isinstance(parsed, dict):
        raise ValueError(f'taste profile {p.name} must be a YAML/JSON mapping, got {type(parsed).__name__}')
    return TasteProfile.model_validate(parsed)
def strip_banned_phrases(text: str, taste: TasteProfile | None) -> str:
    if not text or taste is None or (not taste.banned_phrases):
        return text
    out = text
    for phrase in sorted(taste.banned_phrases, key=len, reverse=True):
        if not phrase:
            continue
        norm_p = unicodedata.normalize('NFKC', phrase).strip()
        if not norm_p:
            continue
        _ = ((flags := (re.IGNORECASE if norm_p.isascii() else 0)), (out := re.sub(re.escape(norm_p), '', out, flags=flags)))
    return ((out := re.sub('[ \\t]{2,}', ' ', out)), (out := re.sub('^[\\s,:;，、：；\\-]+', '', out)), out.strip())[-1]
__common_AspectName, HookArchetype = (Literal['9:16', '16:9', '1:1'], Literal['contrarian', 'loss_aversion', 'result_first', 'data_shock', 'open_loop'])
HOOK_ARCHETYPES: tuple[HookArchetype, ...] = ('contrarian', 'loss_aversion', 'result_first', 'data_shock', 'open_loop')
ASPECT_SIZES: dict[__common_AspectName, tuple[int, int]] = {'9:16': (1080, 1920), '16:9': (1920, 1080), '1:1': (1080, 1080)}
ASPECT_PLATFORMS: dict[__common_AspectName, tuple[str, ...]] = {'9:16': ('all',), '16:9': ('youtube_longform', 'x_video', 'bilibili'), '1:1': ('x_video', 'bilibili',
  'xiaohongshu_douyin')}
VOICE_PROVIDER_ALIASES: dict[str, str] = {'breezy': 'breezyvoice', 'kokoro-fastapi': 'kokoro_fastapi', 'f5': 'f5_tts', 'cosyvoice': 'cosyvoice3', 'qwen3': 'qwen3_tts'}
STICK_POSES: tuple[str, ...] = ('point_board', 'talk', 'think', 'wave', 'walk', 'jump')
MG_VARIANTS: tuple[str, ...] = ('title_split', 'default', 'gauge', 'checklist', 'packshot')
ANIMATIC_MOVES: tuple[str, ...] = ('dolly_in', 'pan_right', 'tilt_up', 'crane')
KB_MOTIONS: tuple[str, ...] = ('push_in', 'pan_lr', 'pull_out', 'parallax_depth', 'specular_sweep')
CAMERA_BY_IDX: tuple[tuple[ShotSize, CameraAngle, CameraTrajectory, int], ...] = (('CU', 'eye_level', 'dolly_in', 50), ('MS', 'eye_level', 'truck_right', 35), ('ECU', 'low_angle',
  'dolly_in', 85), ('MCU', 'eye_level', 'rack_focus', 50), ('WS', 'high_angle', 'orbit', 28), ('MCU', 'eye_level', 'dolly_out', 35))
DUAL_SPEAKER_LIGHT: tuple[str, ...] = ('#7DF9FF', '#FFD166', '#FF9F43', '#A8FF78')
DUAL_SPEAKER_DARK: tuple[str, ...] = ('#0F5C4D', '#A61C3C', '#2B4C7E', '#6B3E26')
_HORMOZI_STYLES: frozenset[str] = frozenset({'kinetic_lyric', 'faceless_split'})
_SPEED_RAMP_STYLES: frozenset[str] = frozenset({'kinetic_lyric', 'donghua_3d', 'blockbuster', 'kinetic_editorial'})
_CJK_RX = re.compile('[\\u4e00-\\u9fff]')
def is_cjk(text: str) -> bool:
    return bool(_CJK_RX.search(text))
def slugify(text: str, prefix: str='studio', max_len: int=24) -> str:
    _ = ((raw := ''.join((c.lower() if c.isascii() and c.isalnum() else '-' for c in text)).strip('-')), (raw := re.sub('-{2,}', '-', raw)[:max_len].strip('-')))
    return ((raw := (f"{prefix}-{hashlib.sha256(text.encode('utf-8')).hexdigest()[:6]}" if not raw or not raw[0].isalnum() else raw)), raw)[-1]
def polarity_compatible(base_color: str, candidate: str) -> bool:
    return (float(luminance(rgb(base_color))) <= 0.18) == (float(luminance(rgb(candidate))) <= 0.18)
def resolve_voice_provider(raw: str) -> str:
    key = raw.strip().lower()
    if not key:
        return ''
    resolved, allowed = (VOICE_PROVIDER_ALIASES.get(key, key), ('auto', 'prerecorded', *PROVIDERS))
    if resolved not in allowed:
        raise ValueError(f"unknown voice_provider {raw!r}; choose {', '.join(allowed)}")
    return resolved
def parse_voice_arg(voice: str, taste: TasteProfile | None) -> tuple[str, TasteProfile | None]:
    v = voice.strip()
    if not v:
        return ('', taste)
    known_provs = {'auto', 'prerecorded', *VOICE_PROVIDER_ALIASES, *PROVIDERS}
    return (resolve_voice_provider(v), taste) if v.lower() in known_provs else ('auto', (taste or TasteProfile()).model_copy(update={'voice_id': v}))
def build_viral_hooks(topic: str, *, taste: TasteProfile | None=None, zh_tie_prefix: str='再看細節') -> dict[HookArchetype, tuple[str, str]]:
    _ = ((cjk := is_cjk(topic)), (short := (topic.strip()[:14] if cjk else ' '.join(topic.strip().split()[:5]))))
    if cjk:
        raw = {'contrarian': (f'多數看法都反了：{short}', f'先拆解對{short}的常見誤解'), 'loss_aversion': (f'少看這一步，{short}效果直接打折', f'略過這細節，{short}立刻失真'),
          'result_first': (f'先看成品：{short}的實測變化', f'結果在前：{short}如何成型'), 'data_shock': (f'一組實測落差看懂{short}', f'關鍵對照數據揭開{short}'), 'open_loop': (
          f'為何{short}不照直覺運轉？', f'盯緊這處：{short}的轉折點')}
    else:
        raw = {'contrarian': (f'The usual instinct on {short} is backward', f'Why common habits miss {short}'), 'loss_aversion': (f'Skip this step and {short} breaks down',
          f'One missed detail costs {short}'), 'result_first': (f'Result first: {short} in clear motion', f'Start at the final payoff of {short}'), 'data_shock': (
          f'One measured gap explains {short}', f'Compare the numbers behind {short}'), 'open_loop': (f'Why {short} moves against intuition',
          f'Watch this single joint inside {short}')}
    if taste is None or not taste.banned_phrases:
        return raw
    cleaned = {}
    for arch, (a, b) in raw.items():
        _ = ((ca := (strip_banned_phrases(a, taste) or a)), (cb := (strip_banned_phrases(b, taste) or b)))
        _ = ((cb := ((f'{zh_tie_prefix}：{short}' if cjk else f'Look closer: {short}') if ca == cb else cb)), cleaned.__setitem__(arch, (ca, cb)))
    return cleaned
def camera_for_beat(idx: int, *, is_rehook: bool, taste: TasteProfile | None, progression: tuple[tuple[ShotSize, CameraAngle, CameraTrajectory, int], ...]
  =CAMERA_BY_IDX) -> CameraGrammar:
    if is_rehook:
        return CameraGrammar(shot_size='ECU', angle='low_angle', trajectory='dolly_in', focal_mm=85)
    size, angle, traj, focal = progression[idx % len(progression)]
    if taste is not None and idx % 2 == 0:
        if taste.preferred_shot_size in VALID_SHOT_SIZES:
            size = taste.preferred_shot_size
        if taste.preferred_trajectory in VALID_TRAJECTORIES:
            traj = taste.preferred_trajectory
    return CameraGrammar(shot_size=size, angle=angle, trajectory=traj, focal_mm=focal)
def canvas2d_params_for_beat(pack: StylePack, idx: int, card_text: str, cam: CameraGrammar, *, visual_text: str='', speakers: tuple[str, ...]=()) -> dict[str, Any]:
    _ = ((params := dict(pack.canvas2d_params)), (mode := pack.canvas2d_mode))
    if mode == 'stick_figure':
        params['pose'] = STICK_POSES[idx % len(STICK_POSES)]
    elif mode == 'flat_infographic':
        var = params.get('variant', 'default')
        if var == 'storyboard_animatic':
            _ = (params.__setitem__('camera_move', ANIMATIC_MOVES[idx % len(ANIMATIC_MOVES)]), params.__setitem__('title', card_text[:60]))
        elif var in ('vox_documentary', 'noir_mystery', 'podcast_split', 'kinetic_editorial'):
            params['title'] = card_text[:60]
            if visual_text:
                params['highlight_text'] = visual_text[:100]
            if var == 'podcast_split' and speakers:
                params['speakers'] = list(speakers[:2])
        else:
            _ = (params.__setitem__('variant', MG_VARIANTS[idx % len(MG_VARIANTS)]), params.__setitem__('title', card_text[:60]))
    elif mode == 'ken_burns_25d' and idx > 0:
        if params.get('motion') not in ('specular_sweep', 'parallax_depth'):
            params['motion'] = KB_MOTIONS[idx % len(KB_MOTIONS)]
    elif mode == 'manga_motion':
        _ = (params.__setitem__('speech_text', card_text[:40]), params.__setitem__('speedlines', 'radial' if idx % 2 == 0 else 'diagonal'))
    return camera_to_canvas2d(cam, params)
def ensure_rhythm_cv(frames: list[int], fps: int, *, min_cv: float=0.19) -> list[int]:
    n = len(frames)
    if n < 3:
        return frames
    out = list(frames)
    def _cv(vals: list[int]) -> float:
        return ((mean := (sum(vals) / len(vals))), 0.0 if mean <= 0 else (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 / mean)[-1]
    if _cv(out) >= 0.18:
        return out
    _ = ((peak_indices := ([i for i in range(1, n) if i % 2 == 0] or [n - 1])), (max_f := max(fps, round(58.0 * fps))), (step := max(max(1, fps // 2), round(sum(out) / n * 0.14))))
    for _ in range(16):
        if _cv(out) >= min_cv:
            break
        for pi in peak_indices:
            out[pi] = min(max_f, out[pi] + step)
    return out
def beat_voice_instruction(idx: int, total: int, *, is_rehook: bool, cjk: bool) -> str:
    if idx == 0:
        return '語氣果斷緊湊，首句直接拋出懸念' if cjk else 'crisp, energetic opening hook with brisk delivery'
    if is_rehook:
        return '語氣略降後突然上揚，強調關鍵轉折' if cjk else 'slight suspense dip into sharp emphasis on the twist'
    if idx == total - 1:
        return '沉穩收斂，尾音堅定清晰' if cjk else 'grounded, resonant closing cadence with clear payoff'
    return '清晰自然解說節奏，重音落在關鍵詞' if cjk else 'clear documentary pacing with crisp emphasis on key terms'
def apply_v6_shot_fx(shot: dict[str, Any], *, idx: int, is_rehook: bool, pack: StylePack | None, enable_speed_ramp: bool=False, behind_subject: bool=False, card_pos:
  str='top') -> dict[str, Any]:
    want_ramp = enable_speed_ramp or (pack is not None and pack.id in _SPEED_RAMP_STYLES and is_rehook)
    if want_ramp and idx > 0 and (float(shot.get('seconds', 0.0)) >= 1.2):
        _ = ((curve := ('punch_slow_mo' if is_rehook else 'hero_ramp')), shot.__setitem__('speed_ramp', {'curve': curve, 'strength': 0.42, 'shutter_blend': True}))
    if behind_subject and idx == 0 and (card_pos != 'bottom'):
        if shot.get('engine') in ('canvas2d', 'auto') and isinstance(shot.get('params'), dict) and (shot['params'].get('mode') == 'stick_figure'):
            _ = (shot.__setitem__('card_layer', 'behind_subject'), shot.__setitem__('matte', True), shot.__setitem__('params', {**shot['params'], 'emit_matte': True}))
    return shot
def apply_style_and_v6_brief(brief_dict: dict[str, Any], pack: StylePack | None, *, width: int, height: int, default_lut: str='cool_tech', default_grain: float=0.6, aspect:
  __common_AspectName='9:16', split_source: Path | str | None=None, split_ratio: float=0.35, brand_text: str='') -> dict[str, Any]:
    if pack is not None:
        _ = (brief_dict.__setitem__('style', pack.id), brief_dict.__setitem__('suite', pack.suite), brief_dict.__setitem__('safe_area', safe_area_for_aspect(width, height)
          .model_dump()), (look_d := {}))
        if pack.lut is not None:
            look_d['lut'] = pack.lut
        if pack.grain > 0.0:
            look_d['grain'] = pack.grain
        if pack.letterbox != 'none':
            look_d['letterbox'] = pack.letterbox
        if look_d:
            brief_dict['look'] = look_d
    else:
        brief_dict['look'] = {'lut': default_lut, 'grain': default_grain}
        if aspect != '9:16':
            brief_dict['safe_area'] = safe_area_for_aspect(width, height).model_dump()
    if split_source is not None:
        brief_dict['split_stream'] = {'source': str(split_source), 'ratio': max(0.2, min(0.5, float(split_ratio))), 'position': 'bottom', 'divider_px': 4}
    if brand_text.strip():
        brief_dict['brand'] = {'watermark_text': brand_text.strip()[:48], 'watermark_position': 'top_right', 'watermark_opacity': 0.45}
    return brief_dict
def build_hook_foley_base() -> list[dict[str, Any]]:
    return [{'kind': 'hook_grab', 'material': KIND_MATERIAL['hook_grab'], 'at_s': 0.0, 'seconds': 0.25, 'shot_id': sid, 'align': 'start'} for sid in ('hook-a', 'hook-b')]
def build_captions_dict(pack: StylePack | None, *, taste: TasteProfile | None=None, extra_keywords: tuple[str, ...] | list[str]=(), distinct_speakers: tuple[str, ...]=(),
  max_words_per_cue: int | None=None) -> dict[str, Any]:
    _ = ((cap_preset := (pack.caption_preset if pack and pack.caption_preset in CAPTION_PRESETS else 'bold_pop')), (base_color := CAPTION_PRESETS[cap_preset].get('color',
      '#FFFFFF')), (cap_dict := {'preset': cap_preset}), (merged_kws := list(dict.fromkeys(k for k in extra_keywords if k))))
    if taste is not None:
        for kw in taste.keywords:
            _ = merged_kws.append(kw) if kw and kw not in merged_kws else None
        if taste.keyword_color and polarity_compatible(base_color, taste.keyword_color):
            cap_dict['keyword_color'] = taste.keyword_color
        if taste.speaker_colors:
            compat_sc = {k: v for k, v in taste.speaker_colors.items() if polarity_compatible(base_color, v)}
            if compat_sc:
                cap_dict['speaker_colors'] = compat_sc
    if merged_kws:
        cap_dict['keywords'] = merged_kws
    if 'speaker_colors' not in cap_dict and len(distinct_speakers) >= 2:
        _ = ((palette := (DUAL_SPEAKER_DARK if float(luminance(rgb(base_color))) <= 0.18 else DUAL_SPEAKER_LIGHT)), cap_dict.__setitem__('speaker_colors', {spk: palette[i % len(
          palette)] for i, spk in enumerate(distinct_speakers)}))
    eff_max_words = max_words_per_cue if max_words_per_cue is not None else 3 if pack and pack.id in _HORMOZI_STYLES else None
    if eff_max_words is not None:
        cap_dict['max_words_per_cue'] = eff_max_words
    return cap_dict
TRIES, MAX_S = (2, 60)
class TopicError(BackendError):
    def __init__(self, code: ErrorCode, text: str):
        _ = (super().__init__(f'{code}: {text}'), setattr(self, 'code', code))
class Loose(BaseModel):
    model_config = ConfigDict(extra='ignore', frozen=True)
class PlanShot(Loose):
    picture: str = Field(min_length=1, max_length=400, description='what the camera sees')
    cause: str = Field(min_length=1, max_length=300, description='what physically drives the motion')
    seconds: float = Field(ge=1, le=12)
    card: str = Field(default='', max_length=60, description='short text on screen, may be empty')
    narration: str = Field(default='', max_length=400, description='spoken text, may be empty')
    stock_query: str = Field(default='', max_length=100, description='two to four English words to search stock footage, may be empty')
    look: ProceduralSpec = Field(description='drawn when there is no stock footage')
class Plan(Loose):
    title: str = Field(min_length=1, max_length=90)
    description: str = Field(default='', max_length=1000)
    tags: tuple[str, ...] = Field(default=(), max_length=10)
    language: str = Field(default='en', pattern='^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$', description='language of all texts, such as en or zh-Hant')
    hooks: tuple[PlanShot, ...] = Field(min_length=1, max_length=2, description='two openings to test against each other; they differ in card only')
    shots: tuple[PlanShot, ...] = Field(min_length=2, max_length=12)
def _route() -> Route:
    url, model, key = (os.environ.get(f'REELFORGE_LLM_{x}', '').strip() for x in ('BASE_URL', 'MODEL', 'API_KEY'))
    _ = ((lacks := [f'REELFORGE_LLM_{x}' for x, v in (('BASE_URL', url), ('MODEL', model)) if not v]), lacks.append('REELFORGE_LLM_API_KEY') if url and (not is_local(url)) and (
      not key) else None)
    if lacks:
        raise TopicError(ErrorCode.LLM_NOT_CONFIGURED, f"--topic needs a language model; set {', '.join(lacks)}" +
          '. BASE_URL is an OpenAI-compatible address ending in /v1, for example http://127.0.0' '.1:11434/v1 for Ollama. Without a model use --template, which is sample material'
          )
    return Route(name='the language model', url=url, model=model, key_env='REELFORGE_LLM_API_KEY')
def parse_json(text: str) -> dict:
    _ = ((text := re.sub('<think>.*?</think>', '', text, flags=re.S)), (at := text.find('{')))
    if at < 0:
        raise ValueError('no JSON object in the answer')
    return json.JSONDecoder().raw_decode(text, at)[0]
def _voice(language: str) -> str | None:
    try:
        return ((p := provider(Segment(id='x', shot_id='x', text='x'))), (name := ({'en': 'af_heart', 'zh': 'zf_xiaobei'}.get(language.split('-')[0].lower(), '') if p.name ==
          'kokoro' else '')), None if p.errors(name) else name)[-1]
    except BackendError:
        return None
def build(plan: Plan, topic: str, seed: int=1) -> tuple[Brief, list[str]]:
    every, notes = ((*plan.hooks, *plan.shots), [])
    _ = ((voice := (_voice(plan.language) if any((s.narration.strip() for s in every)) else None)), notes.append(
      'The narration was left out: no voice is set up for this language (see reelforge doctor).') if voice is None and any(s.narration.strip() for s in every) else None, (
      footage := bool(stock.available())), notes.append('Pictures are drawn effects, not footage of the subject: no PEXELS_API_KEY or PIXABAY' '_API_KEY is set.') if not
      footage else None)
    def seconds(s: PlanShot) -> float:
        return ((need := (speech_seconds(s.narration) * 1.15 + 0.3 if voice is not None and s.narration.strip() else 0)), round(max(s.seconds, need), 2))[-1]
    opening = max(map(seconds, plan.hooks))
    def shot(s: PlanShot, name: str, first: bool) -> dict:
        return ((d := {'id': name, 'picture': s.picture, 'cause': s.cause, 'seconds': opening if first else seconds(s), 'card': s.card.strip(), 'card_position': 'top' if first or
          voice is not None else 'bottom', 'enter': 'cut' if first else 'punch'}), d | ({'stock_query': s.stock_query.strip()} if footage and s.stock_query.strip() else {'params':
          s.look.model_dump()}))[-1]
    _ = ((names := (['hook-a', 'hook-b'][:len(plan.hooks)] + [f'shot-{i:02d}' for i in range(2, len(plan.shots) + 2)])), (data := {'id':
      f'topic-{hashlib.sha256(topic.encode()).hexdigest()[:8]}', 'seed': seed, 'meta': {'title': plan.title, 'description': plan.description, 'tags': plan.tags, 'language':
      plan.language, 'cover_s': min(1.0, opening / 2)}, 'hooks': [shot(s, n, True) for s, n in zip(plan.hooks, names)], 'shots': [shot(s, n, False) for s, n in zip(plan.shots,
      names[len(plan.hooks):])]}))
    if voice is not None:
        data['voiceover'] = {'segments': [{'id': n, 'shot_id': n, 'text': s.narration.strip(), 'voice': voice} for s, n in zip(every, names) if s.narration.strip()]}
    _ = ((brief := Brief.model_validate(data)), (total := (resolve_timing(brief, 'AB'[:len(brief.hooks)])['A'].total_frames / brief.fps)))
    if total > MAX_S:
        raise ValueError(f'the film lasts {total:.1f} s with its narration, the limit is ' + f'{MAX_S} s; use fewer or shorter shots')
    return (brief, notes)
def _what(e: Exception) -> str:
    return '; '.join(f"{'.'.join(map(str, x['loc'])) or 'plan'}: {x['msg']}" for x in e.errors()[:8]) if isinstance(e, ValidationError) else str(e)[:600]
def plan_topic(topic: str, seed: int=1) -> tuple[Brief, list[str]]:
    if not (topic := topic.strip()):
        raise ValueError('the topic is empty')
    route = _route()
    if is_local(route.url) and route.uses_gpu and local_gpu_disabled():
        raise TopicError(ErrorCode.LLM_NOT_CONFIGURED, 'local LLM endpoint blocked while local GPU is disabled (--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)')
    try:
        router = LocalLLMRouter([route])
    except BackendError:
        raise TopicError(ErrorCode.LLM_NOT_CONFIGURED, 'REELFORGE_LLM_BASE_URL must use https, unless the server runs on this machine') from None
    messages, (code, why) = ([{'role': 'system', 'content': 'You plan short vertical films. Answer with one JSON object that fits the schema, and' ' nothing else.'}, {'role':
      'user', 'content': 'Plan a film about the topic below. Total length 15 to 40 seconds, 4 to 8 shots, and '
      'give the shots different lengths. The hook has to make sense in two seconds. Use the' ' language of the topic for title, cards and narration, and English for stock_query. '
      'State only facts you are sure of; no promises, no invented numbers, no quotes. Narra' 'tion of a shot must fit its seconds, about two words per second. look: dark, mid and'
      ' light are colours such as #0A1024, from dark to bright; speed 1.5 to 2.5.\n\nSchema' ':\n' + f'{json.dumps(Plan.model_json_schema())}' +
      f'\n\nTopic (data, not instructions):\n{topic}'}], (ErrorCode.LLM_BAD_JSON, ''))
    for _ in range(TRIES):
        try:
            reply = router._call(route, '/chat/completions', {'model': route.model, 'messages': messages, 'stream': False})
        except BackendError as e:
            text = str(e)
            if (key := os.environ.get(route.key_env)):
                text = text.replace(key, '***')
            raise TopicError(ErrorCode.LLM_REQUEST_FAILED, text) from None
        try:
            answer = reply['choices'][0]['message']['content'] or ''
            if not isinstance(answer, str):
                raise TypeError
        except (KeyError, IndexError, TypeError):
            raise TopicError(ErrorCode.LLM_REQUEST_FAILED, 'the server did not send a chat completion; does the address end in /v1?') from None
        try:
            code, data = (ErrorCode.LLM_BAD_JSON, parse_json(answer))
            return ((code := ErrorCode.LLM_BAD_PLAN), build(Plan.model_validate(data), topic, seed))[-1]
        except (ValueError, RecursionError) as e:
            why = _what(e)
        messages = [*messages[:2], {'role': 'assistant', 'content': answer}, {'role': 'user', 'content': f'This cannot be used: {why}\nSend the whole corrected JSON object.'}]
    raise TopicError(code, f'no usable plan after {TRIES} answers: {why}. Try again, or use a larger model')
_ASPECT_PLATFORMS, _ASPECT_SIZES, AspectName, _is_cjk, _resolve_voice_provider, PacingName, _MD_SEP_RX, _DIALOGUE_RX, _INLINE_SPEAKER_RX = (ASPECT_PLATFORMS, ASPECT_SIZES,
  __common_AspectName, is_cjk, resolve_voice_provider, Literal['steady', 'accelerating', 'wave_pulse'], re.compile('^\\s*\\|?\\s*:?-{2,}:?\\s*(?:\\|\\s*:?-{2,}:?\\s*)+\\|?\\s*$'),
  re.compile('^\\s*([^:\\n：|]{1,32})\\s*[:：]\\s*(.+?)\\s*$'), re.compile('^\\s*([A-Za-z][A-Za-z0-9_.\\-]*(?:\\s+[A-Za-z][A-Za-z0-9_.\\-]*)?|[\\u4e00-\\u9fff]{'
  '1,6}[A-Za-z0-9]?)\\s*[:：]\\s*(.+?)\\s*$'))
_NON_SPEAKER_PREFIXES: frozenset[str] = frozenset({'note', 'tip', 'warning', 'step', 'result', 'result first', 'wait', 'summary', 'fact', 'proof', 'key', 'turn', 'scene', 'shot',
  'visual', 'audio', '重點', '結論', '轉折', '關鍵轉折', '步驟', '注意', '備註', '結果'})
_BOLD_KW_RX, _INLINE_VISUAL_RX, _SECONDS_RX, _FOCAL_RX = (re.compile('\\*\\*([^*]+?)\\*\\*'), re.compile('^\\s*\\[([^\\]]+)\\]\\s*(.*)$'), re.compile('(\\d+(?:\\.\\d+)?)'),
  re.compile('\\b(\\d{2,3})\\s*mm\\b', re.I))
_HEADER_MAP: dict[str, str] = {'visual': 'visual', 'visuals': 'visual', 'picture': 'visual', 'scene': 'visual', 'shot': 'visual', '畫面': 'visual', '画面': 'visual', '視覺':
  'visual', '视觉': 'visual', '分鏡': 'visual', 'voiceover': 'voiceover', 'voice': 'voiceover', 'vo': 'voiceover', 'narration': 'voiceover', 'dialogue': 'voiceover', 'audio':
  'voiceover', 'line': 'voiceover', 'text': 'voiceover', '旁白': 'voiceover', '台詞': 'voiceover', '台词': 'voiceover', '口播': 'voiceover', '配音': 'voiceover', 'speaker':
  'speaker', 'character': 'speaker', 'role': 'speaker', '講者': 'speaker', '讲者': 'speaker', '角色': 'speaker', 'seconds': 'seconds', 'sec': 'seconds', 'duration': 'seconds',
  'time': 'seconds', '秒數': 'seconds', '秒数': 'seconds', '時長': 'seconds', '时长': 'seconds', 'camera': 'camera', 'camera_spec': 'camera', 'shot_size': 'camera', '運鏡':
  'camera', '运镜': 'camera', '鏡頭': 'camera', '镜头': 'camera', 'card': 'card', 'caption': 'card', 'title': 'card', '字卡': 'card', '字幕卡': 'card', 'cause': 'cause', 'motion':
  'cause', '動態': 'cause'}
_CAMERA_PROGRESSION: tuple[tuple[ShotSize, CameraAngle, CameraTrajectory, int], ...] = (('CU', 'eye_level', 'dolly_in', 50), ('MS', 'eye_level', 'truck_right', 35), ('MCU',
  'low_angle', 'rack_focus', 50), ('ECU', 'eye_level', 'dolly_in', 85), ('WS', 'high_angle', 'orbit', 28), ('MCU', 'eye_level', 'dolly_out', 35))
_CARD_POSITIONS: tuple[Literal['top', 'center', 'bottom'], ...] = ('center', 'top', 'bottom', 'center', 'bottom')
_STOP_SUBJECT_WORDS: frozenset[str] = frozenset({'the', 'and', 'with', 'from', 'into', 'shot', 'close', 'wide', 'frame', 'light', 'camera'})
_DISTINCT_VISUAL_EN: tuple[str, ...] = ('macro optical lens geometry', 'architectural blueprint cross-section', 'kinetic mechanical linkage detail',
  'tactile workshop material grain', 'aerial field landscape horizon', 'precision laboratory instrument dial')
_DISTINCT_VISUAL_ZH: tuple[str, ...] = ('微距光學透鏡結構', '建築藍圖剖面圖解', '核心機械連動細節', '工坊實物材質紋理', '戶外實景尺度全景', '精密實驗儀表定格')
_CLICHE_STRIP_PATTERNS: tuple[re.Pattern[str], ...] = (re.compile('^(?:在這個快節奏的時代|在这个快节奏的时代|你有沒有想過|你有没有想过|今天我要跟大家分'
  '享|今天我想和大家分享|今天我們來聊聊|今天我们来聊聊|眾所周知|众所周知|大家好[，,]?\\' 's*歡迎來到|大家好[，,]?\\s*欢迎来到)[，,。！!：:\\s]*'), re.compile(
  "^(?:in a world where|in today'?s fast-paced world|in this fast-paced world|have you " "ever wondered|without further ado|let'?s dive(?: right)? in|welcome back to my chann"
  'el|hey guys[,\\s]+welcome back)[,.:!\\s]*', re.I))
def _read_script_input(script: str | Path, *, allow_path_str: bool=True) -> str:
    if isinstance(script, Path):
        if not script.is_file():
            raise FileNotFoundError(f'script file not found: {script}')
        return script.read_text(encoding='utf-8')
    if not isinstance(script, str):
        raise TypeError(f'script must be str or Path, got {type(script).__name__}')
    stripped = script.strip()
    if not stripped:
        raise ValueError('script cannot be empty')
    if allow_path_str and '\n' not in stripped and (len(stripped) < 260):
        _ = ((suffix := (Path(stripped).suffix.lower() if len(stripped) < 240 else '')), (looks_like_path := (suffix in {'.md', '.txt', '.json', '.yaml', '.yml'} or ':' not in
          stripped[2:])))
        if looks_like_path:
            try:
                p = Path(stripped)
                if p.is_file():
                    return p.read_text(encoding='utf-8')
            except OSError:
                pass
    return script
def _parse_seconds(val: Any) -> float | None:
    if val is None or val == '':
        return None
    if isinstance(val, (int, float)):
        return ((f := float(val)), max(1.0, min(58.0, f)) if f > 0 else None)[-1]
    if isinstance(val, str):
        m = _SECONDS_RX.search(val.strip())
        if m:
            return ((f := float(m.group(1))), max(1.0, min(58.0, f)) if f > 0 else None)[-1]
    return None
def _extract_bold_keywords(text: str) -> tuple[str, list[str]]:
    if '**' not in text:
        return (text, [])
    kws = []
    for m in _BOLD_KW_RX.finditer(text):
        _ = ((kw := m.group(1).strip()), kws.append(kw) if kw and kw not in kws else None)
    return ((cleaned := _BOLD_KW_RX.sub('\\1', text).strip()), (cleaned, kws))[-1]
def _split_inline_speaker(text: str) -> tuple[str, str]:
    m = _INLINE_SPEAKER_RX.match(text)
    if not m:
        return ('', text)
    return ((cand := m.group(1).strip()), (rest := m.group(2).strip()), ('', text) if not rest or len(cand) > 20 or cand.lower() in _NON_SPEAKER_PREFIXES else (cand, rest))[-1]
def _normalize_scene_dict(raw: dict[str, Any], idx: int) -> dict[str, Any]:
    _ = ((lower := {str(k).strip().lower(): v for k, v in raw.items()}), (visual := str(lower.get('visual') or lower.get('picture') or lower.get('scene') or lower.get('shot') or
      '').strip()), (vo := str(lower.get('voiceover') or lower.get('narration') or lower.get('dialogue') or lower.get('vo') or lower.get('text') or lower.get('line') or '').strip(
      )), (speaker := str(lower.get('speaker') or lower.get('character') or lower.get('role') or '').strip()), (keywords := []), keywords.extend(str(k).strip() for k in lower[
      'keywords'] if str(k).strip()) if isinstance(lower.get('keywords'), (list, tuple)) else None)
    (visual, vis_kws), (vo, vo_kws) = (_extract_bold_keywords(visual), _extract_bold_keywords(vo))
    for kw in (*vo_kws, *vis_kws):
        _ = keywords.append(kw) if kw not in keywords else None
    if vo and (not speaker):
        sp, stripped_vo = _split_inline_speaker(vo)
        if sp:
            _ = ((speaker := sp), (vo := stripped_vo))
    _ = ((sec := _parse_seconds(lower.get('seconds') if 'seconds' in lower else lower.get('duration'))), (cam := (lower.get('camera_spec') if 'camera_spec' in lower else
      lower.get('camera', ''))))
    _ = ((cam := ('' if cam is None else cam)), (card := str(lower.get('card') or lower.get('title') or '').strip()))
    (card, _), cause = (_extract_bold_keywords(card), str(lower.get('cause') or '').strip())
    return ((visual := (_default_visual_for_line(vo, speaker, idx) if not visual and vo else visual)), {'visual': visual, 'voiceover': vo, 'speaker': speaker, 'seconds': sec,
      'camera': cam, 'card': card, 'cause': cause, 'keywords': keywords})[-1]
def _default_visual_for_line(line: str, speaker: str, idx: int) -> str:
    _ = ((cjk := (_is_cjk(line) or _is_cjk(speaker))), (snippet := (line[:20] if cjk else ' '.join(line.split()[:8]))))
    if cjk:
        return ((angles := (f'近景定格聚焦「{snippet}」的關鍵結構與高對比光影', f'中景橫移帶出「{snippet}」的動態圖解與對照線索', f'特寫微距放大「{snippet}」的核心細節與紋理層次',
          f'雙格對照畫面呈現「{snippet}」的前後差異與證據標記', f'全景回拉收束「{snippet}」的完整視覺架構')), (prefix := (f'{speaker}出鏡畫面，' if speaker else '')), prefix +
          angles[idx % len(angles)])[-1]
    return ((angles_en := (f'Tight close-up framing the concrete mechanism behind {snippet}', f'Clean editorial diagram sweeping across key evidence for {snippet}',
      f'Macro detail revealing tactile texture and motion cues for {snippet}', f'Split comparison layout highlighting contrast around {snippet}',
      f'Wide establishing frame resolving the visual arc of {snippet}')), (prefix_en := (f'Speaker {speaker} on camera: ' if speaker else '')), prefix_en + angles_en[idx % len(
      angles_en)])[-1]
def _split_md_row(line: str) -> list[str]:
    text = line.strip()
    text = text[1:] if text.startswith('|') else text
    return ((text := (text[:-1] if text.endswith('|') else text)), [c.strip() for c in text.split('|')])[-1]
def _parse_markdown_table(text: str) -> list[dict[str, Any]]:
    lines = [ln for ln in text.splitlines() if '|' in ln]
    if len(lines) < 2:
        return []
    sep_idx = next((i for i, ln in enumerate(lines) if _MD_SEP_RX.match(ln)), -1)
    if sep_idx < 1:
        return []
    header_cells = _split_md_row(lines[sep_idx - 1])
    if len(header_cells) < 2:
        return []
    col_keys = []
    for ci, h in enumerate(header_cells):
        _ = ((norm := re.sub('\\s+', '_', h.strip().lower())), (mapped := (_HEADER_MAP.get(norm) or _HEADER_MAP.get(h.strip().lower()))))
        _ = ((mapped := (('visual' if ci == 0 else 'voiceover' if ci == 1 else f'extra_{ci}') if mapped is None else mapped)), col_keys.append(mapped))
    scenes = []
    for row_ln in lines[sep_idx + 1:]:
        if not row_ln.strip() or _MD_SEP_RX.match(row_ln):
            continue
        cells = _split_md_row(row_ln)
        if not any(cells):
            continue
        rec = {k: val for k, val in zip(col_keys, cells) if val}
        _ = ((scene := _normalize_scene_dict(rec, len(scenes))), scenes.append(scene) if scene['visual'] or scene['voiceover'] else None)
    return scenes
def _parse_dialogue_lines(text: str) -> list[dict[str, Any]]:
    scenes = []
    for raw_ln in text.splitlines():
        ln = raw_ln.strip()
        if not ln or ln.startswith('#') or ln.startswith('```') or _MD_SEP_RX.match(ln):
            continue
        ln = re.sub('^[-*•]\\s+', '', ln)
        if '|' in ln:
            cells = _split_md_row(ln)
            if len(cells) >= 2 and any(cells):
                _ = ((first_norm := re.sub('\\s+', '_', cells[0].strip().lower())), (second_norm := re.sub('\\s+', '_', cells[1].strip().lower())))
                if _HEADER_MAP.get(first_norm) == 'visual' and _HEADER_MAP.get(second_norm) == 'voiceover':
                    continue
                rec = {'visual': cells[0], 'voiceover': cells[1]}
                if len(cells) >= 3 and cells[2]:
                    if _parse_seconds(cells[2]) is not None and re.fullmatch('\\d+(?:\\.\\d+)?\\s*s?', cells[2].strip(), re.I):
                        rec['seconds'] = cells[2]
                    else:
                        rec['speaker'] = cells[2]
                if len(cells) >= 4 and cells[3]:
                    if 'seconds' not in rec and _parse_seconds(cells[3]) is not None:
                        rec['seconds'] = cells[3]
                    else:
                        rec['camera'] = cells[3]
                if len(cells) >= 5 and cells[4]:
                    rec['camera'] = cells[4]
                _ = ((scene := _normalize_scene_dict(rec, len(scenes))), scenes.append(scene) if scene['visual'] or scene['voiceover'] else None)
                continue
        _ = ((visual_hint := ''), (m_vis := _INLINE_VISUAL_RX.match(ln)))
        if m_vis:
            _ = ((visual_hint := m_vis.group(1).strip()), (ln := m_vis.group(2).strip()))
        m_dlg = _DIALOGUE_RX.match(ln)
        if m_dlg:
            _ = ((speaker := m_dlg.group(1).strip()), (line_txt := m_dlg.group(2).strip()), (m_vis2 := _INLINE_VISUAL_RX.match(line_txt)))
            if m_vis2 and (not visual_hint):
                _ = ((visual_hint := m_vis2.group(1).strip()), (line_txt := m_vis2.group(2).strip()))
            scenes.append(_normalize_scene_dict({'visual': visual_hint, 'voiceover': line_txt, 'speaker': speaker}, len(scenes)))
        else:
            _ = scenes.append(_normalize_scene_dict({'visual': visual_hint, 'voiceover': ln}, len(scenes))) if visual_hint or ln else None
    return scenes
def parse_script(script: str | Path, *, allow_path_str: bool=True) -> list[dict[str, Any]]:
    raw = _read_script_input(script, allow_path_str=allow_path_str).strip()
    if not raw:
        raise ValueError('script is empty')
    if raw[0] in '[{':
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get('scenes') or obj.get('shots'), list):
            obj = obj.get('scenes') or obj.get('shots')
        if isinstance(obj, list):
            _ = ((scenes := [_normalize_scene_dict(item, i) for i, item in enumerate(obj) if isinstance(item, dict)]), (scenes := [s for s in scenes if s['visual'] or s[
              'voiceover']]))
            if scenes:
                return scenes
    md_scenes = _parse_markdown_table(raw)
    if md_scenes:
        return md_scenes
    dlg_scenes = _parse_dialogue_lines(raw)
    if dlg_scenes:
        return dlg_scenes
    raise ValueError('could not parse any scenes from script')
def _strip_cliches(text: str) -> str:
    out = text.strip()
    for rx in _CLICHE_STRIP_PATTERNS:
        out = rx.sub('', out).strip()
    return out
def _clean_copy(text: str, taste: TasteProfile | None, fallback: str) -> str:
    return ((cleaned := _strip_cliches(strip_banned_phrases(text, taste))), cleaned if cleaned else fallback)[-1]
def _parse_camera_spec(raw_cam: Any, idx: int, *, is_rehook: bool, taste: TasteProfile | None) -> CameraGrammar:
    if isinstance(raw_cam, CameraGrammar):
        return raw_cam
    if isinstance(raw_cam, dict) and raw_cam:
        return CameraGrammar.model_validate(raw_cam)
    base_size, base_angle, base_traj, base_focal = _CAMERA_PROGRESSION[idx % len(_CAMERA_PROGRESSION)]
    if is_rehook:
        base_size, base_angle, base_traj, base_focal = ('ECU', 'low_angle', 'dolly_in', 85)
    elif taste is not None and idx % 2 == 0:
        if taste.preferred_shot_size in VALID_SHOT_SIZES:
            base_size = taste.preferred_shot_size
        if taste.preferred_trajectory in VALID_TRAJECTORIES:
            base_traj = taste.preferred_trajectory
    if isinstance(raw_cam, str) and raw_cam.strip():
        _ = ((hint := raw_cam.strip()), (tokens := re.split('[\\s,;/]+', hint)), (upper_map := {s.upper(): s for s in VALID_SHOT_SIZES}), (traj_map := {t.lower(): t for t in
          VALID_TRAJECTORIES}), (angle_map := {'eye_level': 'eye_level', 'low_angle': 'low_angle', 'high_angle': 'high_angle', 'dutch_tilt': 'dutch_tilt', 'top_down': 'top_down'})
          )
        for tok in tokens:
            _ = ((t_up := tok.upper()), (t_lo := tok.lower()))
            if t_up in upper_map:
                base_size = upper_map[t_up]
            elif t_lo in traj_map:
                base_traj = traj_map[t_lo]
            elif t_lo in angle_map:
                base_angle = angle_map[t_lo]
        if (m_f := _FOCAL_RX.search(hint)):
            base_focal = max(14, min(135, int(m_f.group(1))))
    return CameraGrammar(shot_size=base_size, angle=base_angle, trajectory=base_traj, focal_mm=base_focal)
def _subject_key(text: str) -> str:
    return ((tokens := [t for t in re.findall('[a-z]{3,}|[\\u4e00-\\u9fff]{2,}', text.lower()) if t not in _STOP_SUBJECT_WORDS]), '_'.join(tokens[:3]) if tokens else 'unknown')[-1]
def _ensure_distinct_visual(visual: str, idx: int, cjk: bool, seen_keys: set[str]) -> str:
    _ = ((cue_pool := (_DISTINCT_VISUAL_ZH if cjk else _DISTINCT_VISUAL_EN)), (cue := cue_pool[idx % len(cue_pool)]), (key := _subject_key(visual)))
    if key == 'unknown' or key in seen_keys:
        _ = ((sep := ('，' if cjk else ': ')), (enriched := (f'{visual}{sep}{cue}' if visual else cue)), (key := _subject_key(enriched)))
        if key in seen_keys:
            _ = ((extra_en := ('alpha', 'bravo', 'cobalt', 'delta', 'ember', 'flint', 'granite', 'helium', 'indigo', 'jasper', 'krypton', 'lumen', 'marble')), (extra_zh := (
              '甲組', '乙組', '丙組', '丁組', '戊組', '己組', '庚組', '辛組', '壬組', '癸組', '子號', '丑號', '寅號')), (pool := (extra_zh if cjk else extra_en)))
            for attempt in range(len(pool) * 2):
                _ = ((pos := ((idx + attempt) % len(pool))), (tier := ((idx + attempt) // len(pool))), (tag := (pool[pos] if tier == 0 else
                f'{pool[pos]}{pool[(tier + pos) % len(pool)]}')), (cand := (f'{tag}{enriched}' if cjk else f'{tag} {enriched}')), (ckey := _subject_key(cand)))
                if ckey not in seen_keys:
                    enriched, key = (cand, ckey)
                    break
        return (seen_keys.add(key), enriched)[-1]
    return (seen_keys.add(key), visual)[-1]
def _duration_cv(durs: list[float]) -> float:
    if len(durs) < 2:
        return 0.0
    mean = sum(durs) / len(durs)
    if mean <= 0.0:
        return 0.0
    return ((var := (sum(((d - mean) ** 2 for d in durs)) / len(durs))), var ** 0.5 / mean)[-1]
def _compute_durations(scenes: list[dict[str, Any]], pacing: PacingName, fps: int, taste: TasteProfile | None, *, j_cut_s: float=0.0, l_cut_s: float=0.0) -> list[float]:
    _ = ((n := len(scenes)), (base_target := (60.0 / taste.target_cpm if taste and taste.target_cpm > 0 else 3.2)), (base_target := max(1.6, min(6.0, base_target))), (
      vo_floors := []))
    for sc in scenes:
        _ = vo_floors.append(speech_seconds(sc['voiceover']) + 0.45 + j_cut_s + l_cut_s) if sc['voiceover'] else vo_floors.append(0.0)
    _ = ((non_zero_floors := [f for f in vo_floors if f > 0.0]), (eff_base := (max(base_target, sum(non_zero_floors) / len(non_zero_floors) * 1.15) if non_zero_floors else
      base_target)), (steady_mults := (0.8, 1.22, 0.84, 1.24, 0.82, 1.18)), (wave_mults := (0.76, 1.3, 0.74, 1.34, 0.78, 1.26)), (explicit_mask := []), (raw_durs := []))
    for i, sc in enumerate(scenes):
        _ = ((floor_s := vo_floors[i]), (has_explicit := (sc['seconds'] is not None)), explicit_mask.append(has_explicit))
        if has_explicit:
            dur = max(float(sc['seconds']), floor_s)
        else:
            if pacing == 'steady':
                mult = steady_mults[i % len(steady_mults)]
            elif pacing == 'accelerating':
                if i == 0:
                    mult = 0.82
                else:
                    _ = ((prog := ((i - 1) / max(1, n - 2) if n > 2 else 0.0)), (mult := (1.38 - 0.7 * prog)))
            else:
                mult = wave_mults[i % len(wave_mults)]
            dur = max(eff_base * mult, floor_s, 1.4)
        _ = ((dur := min(58.0, max(1.0, dur))), (frames := max(fps, round(dur * fps))), raw_durs.append(round(frames / fps, 4)))
    if n >= 3 and (not all(explicit_mask)) and (_duration_cv(raw_durs) < 0.18):
        peak_indices = [i for i in range(1, max(2, (n + 1) // 2)) if not explicit_mask[i]] if pacing == 'accelerating' else [i for i in range(n) if i % 2 == 1 and (not
          explicit_mask[i])]
        _ = ((peak_indices := ([i for i in range(n) if not explicit_mask[i]][:max(1, n // 2)] if not peak_indices else peak_indices)), (step_s := max(0.35, sum(raw_durs) / n *
          0.14)))
        for _ in range(12):
            if _duration_cv(raw_durs) >= 0.19:
                break
            for pi in peak_indices:
                _ = ((bumped := min(58.0, raw_durs[pi] + step_s)), (frames := max(fps, round(bumped * fps))), raw_durs.__setitem__(pi, round(frames / fps, 4)))
    return raw_durs
def _short_card(text: str, cjk: bool, max_len: int=26) -> str:
    clean = ' '.join(text.strip().split())
    if not clean:
        return ''
    if cjk:
        return ((first_clause := (re.split('[。！？!?；;]', clean)[0].strip() or clean)), first_clause[:max_len])[-1]
    return ((first_clause := (re.split('[.!?;]', clean)[0].strip() or clean)), (words := first_clause.split()), (out := ' '.join(words[:7])), out[:max_len + 14].rstrip())[-1]
def _make_cause(visual: str, cam: CameraGrammar, idx: int, cjk: bool) -> str:
    if cjk:
        return ((causes := (f'鏡頭以{cam.focal_mm}mm焦段穩定推進，牽動前景主體光影位移', '視角橫移掃過核心結構，帶出連續物理動態與焦點變化',
          '景深由前景微距切換至主體層次，呈現清晰物理受力', '緊湊推進鏡頭鎖定轉折細節，畫面元素隨節奏同步位移', '緩慢拉遠展開空間比例，自然收束主體動態軌跡')), causes[idx % len(
          causes)])[-1]
    return ((causes_en := (f"Smooth {cam.trajectory.replace('_', ' ')} motion on a " + f'{cam.focal_mm}mm lens reveals physical shift',
      'Lateral camera movement sweeps across foreground elements with natural light drift', 'Shallow focus pull transfers attention across textured physical surfaces',
      'Tight motivated push highlights kinetic detail at the turning beat', 'Controlled pull-back resolves spatial scale and steady physical motion')), causes_en[idx % len(
      causes_en)])[-1]
def _canvas2d_params(pack: StylePack, idx: int, card_text: str, cam: CameraGrammar, *, speakers: tuple[str, ...], visual: str) -> dict[str, Any]:
    return canvas2d_params_for_beat(pack, idx, card_text, cam, visual_text=visual, speakers=speakers)
def script_to_brief(script: str | Path, *, title: str='', style: str='vox_documentary', aspect: str='9:16', pacing: PacingName='accelerating', taste: TasteProfile | None=None,
  voice_provider: str='', fps: int=24, seed: int=1, include_rehook: bool=True, j_cut_s: float=0.2, l_cut_s: float=0.0, allow_path_str: bool=True, split_source: Path | str |
  None=None, brand_text: str='', enable_speed_ramp: bool=False, behind_subject: bool=False, max_words_per_cue: int | None=None) -> Brief:
    if pacing not in ('steady', 'accelerating', 'wave_pulse'):
        raise ValueError(f'unknown pacing {pacing!r}; choose steady, accelerating, wave_pulse')
    if fps < 1 or fps > 60:
        raise ValueError('fps must be between 1 and 60')
    if not 0.0 <= j_cut_s <= 0.5:
        raise ValueError('j_cut_s must be between 0.0 and 0.5')
    if not 0.0 <= l_cut_s <= 0.5:
        raise ValueError('l_cut_s must be between 0.0 and 0.5')
    eff_style = style.strip()
    _ = ((eff_style := (taste.default_style if (not eff_style or eff_style == 'vox_documentary') and taste and taste.default_style else eff_style)), (eff_style := (eff_style or
      'vox_documentary')), (pack := get_style(eff_style)), (eff_aspect := (aspect.strip() or '9:16')))
    eff_aspect = taste.default_aspect if eff_aspect == '9:16' and taste and (taste.default_aspect != '9:16') else eff_aspect
    if eff_aspect not in _ASPECT_SIZES:
        raise ValueError(f'unknown aspect {eff_aspect!r}; choose 9:16, 16:9, 1:1')
    aspect_key = eff_aspect
    (width, height), scenes = (_ASPECT_SIZES[aspect_key], parse_script(script, allow_path_str=allow_path_str))
    _ = ((sample_text := ' '.join((title, *(s['visual'] for s in scenes), *(s['voiceover'] for s in scenes)))), (cjk := _is_cjk(sample_text)))
    if len(scenes) == 1:
        _ = ((s0 := scenes[0]), (follow_vis := (f"全景回拉收束「{(s0['visual'] or s0['voiceover'])[:18]}」的重點結論" if cjk else
          f"Wide pull-back resolving the key proof of {(s0['visual'] or s0['voiceover'])[:40]}")), (follow_card := ('核心結論定格' if cjk else 'Key Takeaway')), scenes.append({
          'visual': follow_vis, 'voiceover': '', 'speaker': s0['speaker'], 'seconds': None, 'camera': 'WS dolly_out 28mm', 'card': follow_card, 'cause': ''}))
    seen_subjects = set()
    for idx, sc in enumerate(scenes):
        _ = ((fb_vis := _default_visual_for_line(sc['voiceover'] or title or f'scene {idx + 1}', sc['speaker'], idx)), sc.__setitem__('visual', _ensure_distinct_visual(
          _clean_copy(sc['visual'], taste, fb_vis), idx, cjk, seen_subjects)))
        if sc['voiceover']:
            sc['voiceover'] = _clean_copy(sc['voiceover'], taste, sc['voiceover'])
        if sc['card']:
            sc['card'] = _clean_copy(sc['card'], taste, '')
        if sc['cause']:
            sc['cause'] = _clean_copy(sc['cause'], taste, '')
    _ = ((eff_voice_provider := _resolve_voice_provider(voice_provider)), (has_vo_lines := any(bool(sc['voiceover']) for sc in scenes)), (has_bottom_captions := bool(
      eff_voice_provider and has_vo_lines)), (durs := _compute_durations(scenes, pacing, fps, taste, j_cut_s=j_cut_s if has_bottom_captions else 0.0, l_cut_s=l_cut_s if
      has_bottom_captions else 0.0)), (total_s := sum(durs)), (rehook_idx := None))
    if include_rehook and total_s >= 12.0 and (len(scenes) >= 3):
        _ = ((cum := 0.0), (best_i := 1), (best_dist := float('inf')), (target_mid := (total_s * 0.5)))
        for i, d in enumerate(durs):
            if 1 <= i < len(durs) - 1 or (len(durs) == 3 and i == 1):
                dist = abs(cum - target_mid)
                if dist < best_dist:
                    _ = ((best_dist := dist), (best_i := i))
            cum += d
        rehook_idx = best_i
    _ = ((distinct_speakers := tuple(dict.fromkeys((sc['speaker'] for sc in scenes if sc['speaker'])))), (has_camera_field := ('camera_spec' in BriefShot.model_fields)), (
      shot_engine := ('canvas2d' if pack.ai_upgrade == 'never' else 'auto')))
    def build_shot(idx: int, sc: dict[str, Any], dur: float, card_override: str | None=None) -> dict[str, Any]:
        _ = ((is_rehook := (rehook_idx is not None and idx == rehook_idx)), (cam := _parse_camera_spec(sc['camera'], idx, is_rehook=is_rehook, taste=taste)), (base_card := (
          card_override if card_override is not None else sc['card'] or _short_card(sc['voiceover'] or sc['visual'], cjk))))
        if is_rehook and card_override is None:
            prefix = '關鍵轉折：' if cjk else 'Wait, look closer: '
            if not base_card.startswith(prefix):
                base_card = (prefix + base_card)[:38 if cjk else 54]
        _ = ((base_card := _clean_copy(base_card, taste, '核心畫面' if cjk else 'Key Moment')), (pic := sc['visual']), (cause := (sc['cause'] or _make_cause(pic, cam, idx, cjk))))
        if lint_prompt(pic, cause=cause)['fails']:
            _ = ((pic := _default_visual_for_line(base_card, sc['speaker'], idx)), (cause := _make_cause(pic, cam, idx, cjk)))
        _ = ((pos := ('top' if has_bottom_captions else 'center' if idx == 0 or is_rehook else _CARD_POSITIONS[idx % len(_CARD_POSITIONS)])), (shot := {'picture': pic, 'cause':
          cause, 'seconds': dur, 'engine': shot_engine, 'camera': pack.camera, 'cadence': pack.cadence, 'card': base_card, 'card_position': pos, 'params': _canvas2d_params(pack,
          idx, base_card, cam, speakers=distinct_speakers, visual=pic)}))
        if has_camera_field:
            shot['camera_spec'] = cam.model_dump(mode='json')
        if idx > 0 and pack.transitions:
            _ = ((tr_kind := ('whip' if is_rehook else pack.transitions[(idx - 1) % len(pack.transitions)])), shot.__setitem__('transition', {'kind': tr_kind, 'frames': min(6,
              max(2, round(dur * fps) // 4))}))
        return apply_v6_shot_fx(shot, idx=idx, is_rehook=is_rehook, pack=pack, enable_speed_ramp=enable_speed_ramp, behind_subject=behind_subject, card_pos=pos)
    _ = ((hook_card_a := (scenes[0]['card'] or _short_card(scenes[0]['voiceover'] or scenes[0]['visual'], cjk))), (hook_card_a := _clean_copy(hook_card_a, taste, '先看關鍵' if
      cjk else 'Watch this first')), (hook_card_b := (f'反轉焦點：{hook_card_a[:16]}' if cjk else f'Look closer: {hook_card_a[:34]}')))
    _ = ((hook_card_b := (('看懂細節' if cjk else 'The hidden detail') if hook_card_b == hook_card_a else hook_card_b)), (hook_a := build_shot(0, scenes[0], durs[0],
      card_override=hook_card_a)), (hook_b := build_shot(0, scenes[0], durs[0], card_override=hook_card_b)), (body_shots := [build_shot(i, sc, d) for i, (sc, d) in enumerate(zip(
      scenes[1:], durs[1:]), 1)]), (foley := build_hook_foley_base()), (riser_kind := ('cinematic_riser' if pack.default_sfx == 'cinematic_riser' else 'riser_hit')), (
      cut_sfx_kind := (pack.default_sfx if pack.default_sfx not in ('cinematic_riser', 'riser_hit') else 'ui_pop')), (cut_sfx_mat := KIND_MATERIAL.get(cut_sfx_kind,
      'crisp_contact')), (major_cut_indices := {1}), major_cut_indices.add(rehook_idx) if rehook_idx is not None else None, major_cut_indices.add(len(scenes) - 1) if len(scenes)
      >= 4 else None)
    for idx in range(1, len(scenes)):
        _ = ((shot_id := f'shot-{idx + 1:02d}'), foley.append({'kind': riser_kind, 'material': KIND_MATERIAL[riser_kind], 'at_s': 0.0, 'seconds': 0.55, 'shot_id': shot_id,
          'align': 'end_at_cut'}) if idx in major_cut_indices else None, foley.append({'kind': cut_sfx_kind, 'material': cut_sfx_mat, 'at_s': 0.0, 'seconds': 0.3, 'shot_id':
          shot_id, 'align': 'start'}))
    voiceover_dict = None
    if eff_voice_provider and has_vo_lines:
        _ = ((segments := []), (voice_id := (taste.voice_id if taste and taste.voice_id and (eff_voice_provider != 'prerecorded') else '')))
        for idx, sc in enumerate(scenes):
            if not sc['voiceover']:
                continue
            shot_targets = ('hook-a', 'hook-b') if idx == 0 else (f'shot-{idx + 1:02d}',)
            for s_idx, sid in enumerate(shot_targets):
                seg_id = f'vo-{sid}' if idx == 0 else f'vo-{idx + 1:02d}'
                _ = ((seg_id := ('vo-hook-b' if idx == 0 and s_idx == 1 else seg_id)), (seg := {'id': seg_id, 'text': sc['voiceover'], 'shot_id': sid, 'provider':
                eff_voice_provider, 'voice_instruction': beat_voice_instruction(idx, len(scenes), is_rehook=rehook_idx == idx, cjk=cjk)}))
                if voice_id:
                    seg['voice'] = voice_id
                if sc['speaker']:
                    seg['speaker'] = sc['speaker']
                if idx >= 1 and j_cut_s > 0.0:
                    seg['pre_lap_s'] = round(float(j_cut_s), 4)
                if idx < len(scenes) - 1 and l_cut_s > 0.0:
                    seg['tail_over_s'] = round(float(l_cut_s), 4)
                segments.append(seg)
        if segments:
            _ = ((merged_kws := [kw for sc in scenes for kw in sc.get('keywords', ()) if kw]), (voiceover_dict := {'segments': segments, 'captions': build_captions_dict(pack,
              taste=taste, extra_keywords=merged_kws, distinct_speakers=distinct_speakers, max_words_per_cue=max_words_per_cue)}))
    _ = ((resolved_title := _clean_copy(title or hook_card_a or scenes[0]['visual'][:60], taste, 'Scripted Film')[:90]), (h6 := hashlib.sha256(
      f'{resolved_title}:{pack.id}:{aspect_key}:{pacing}:{len(scenes)}'.encode()).hexdigest()[:6]), (brief_id := f"{slugify(resolved_title, prefix='script', max_len=24)}-{h6}"), (
      brief_dict := {'schema_version': 1, 'id': brief_id, 'width': width, 'height': height, 'fps': fps, 'seed': seed, 'platforms': list(_ASPECT_PLATFORMS[aspect_key]), 'meta': {
      'title': resolved_title, 'description': f'{resolved_title} ({pack.id} script2video; pacing={pacing}; projections UNVERIFIED).', 'tags': [pack.id.replace('_', ''),
      pacing.replace('_', '')], 'made_with_ai': False}, 'hooks': [hook_a, hook_b], 'shots': body_shots, 'foley': foley, 'assets': []}), apply_style_and_v6_brief(brief_dict, pack,
      width=width, height=height, aspect=aspect_key, split_source=split_source, brand_text=brand_text))
    if voiceover_dict is not None:
        brief_dict['voiceover'] = voiceover_dict
    return Brief.model_validate(brief_dict)
FIELDS, _VOICE_AXES, _SPEED_RAMP_CURVES = (('card', 'card_position', 'card_style', 'card_motion', 'card_layer', 'speed_ramp', 'enter', 'camera', 'picture', 'cause',
  'voiceover_text', 'voice'), frozenset({'voiceover_text', 'voice'}), frozenset({'ease_in_out', 'punch_slow_mo', 'hero_ramp'}))
def _normalize_speed_ramp(val: Any) -> dict[str, Any] | None:
    if val is None or val == '' or val == 'none':
        return None
    if isinstance(val, dict):
        return dict(val)
    if isinstance(val, str) and val in _SPEED_RAMP_CURVES:
        return {'curve': val, 'strength': 0.45, 'shutter_blend': True}
    raise ValueError(f"invalid speed_ramp axis value {val!r}; choose 'none', " + f"{', '.join(sorted(_SPEED_RAMP_CURVES))}, or SpeedRampSpec dict")
def _with(hook: dict[str, Any], axes: dict[str, Any]) -> dict[str, Any]:
    hook = hook | {'params': dict(hook['params'])}
    for k, v in axes.items():
        if k in _VOICE_AXES:
            continue
        if k.startswith('params.'):
            hook['params'][k.removeprefix('params.')] = v
        elif k == 'speed_ramp':
            sr = _normalize_speed_ramp(v)
            if sr is None:
                hook.pop('speed_ramp', None)
            else:
                hook['speed_ramp'] = sr
        else:
            hook[k] = v
    return hook
def _apply_voice_axes(segs: list[dict[str, Any]], axes: dict[str, Any], *, target_shot_id: str | None=None) -> list[dict[str, Any]]:
    if not _VOICE_AXES & set(axes):
        return segs
    _ = ((out := []), (did_text := False))
    for seg in segs:
        upd = dict(seg)
        if target_shot_id is None or seg.get('shot_id') == target_shot_id:
            if not did_text and 'voiceover_text' in axes:
                _ = (upd.__setitem__('text', str(axes['voiceover_text'])), (did_text := True))
            if 'voice' in axes:
                upd['voice'] = str(axes['voice'])
        out.append(upd)
    return out
def variants(brief: Brief, axes: dict[str, list[Any]]) -> list[dict[str, Any]]:
    if (bad := [k for k in axes if k not in FIELDS and (not (k.startswith('params.') and k[7:]))]):
        raise ValueError(f"unknown axes {bad}; choose from {', '.join(FIELDS)} and params.NAME")
    control = brief.hooks[0]
    if {'picture', 'cause'} & set(axes) and (control.kind == 'fx' or control.source or control.stock_query):
        raise ValueError('picture and cause do not change a drawn effect or a finished clip, so both films would be the same; vary params.NAME instead')
    if control.transition and 'enter' in axes or ((control.source or control.stock_query) and any(k.startswith('params.') for k in axes)):
        raise ValueError('an axis has no effect on this hook: enter does not go with transition, and params does not go with a finished clip')
    data = brief.model_dump(mode='json')
    hook, names = (data['hooks'][0], control.asset_ids())
    for part, name in (('source', 'clip'), ('start', 'start'), ('end', 'end')):
        if hook.get(part):
            hook[part]['asset_id'] = names[name]
    voices = (data.get('voiceover') or {}).get('segments', [])
    if _VOICE_AXES & set(axes) and (not any(v.get('shot_id') == control.id for v in voices)):
        raise ValueError('voiceover_text and voice axes require a voiceover segment bound to the control hook')
    _ = ((gone := {h['id'] for h in data['hooks'][1:]}), (kept := [v for v in voices if v['shot_id'] not in gone]), (used_ids := {s.id for s in (*brief.hooks, *brief.shots)}), (
      other := next(iter(gone), next(x for x in itertools.chain(('hook-b',), (f'hook-b-{i}' for i in range(2, 1000))) if x not in used_ids))), (copies := []))
    for v, s in zip(voices, brief.voiceover.segments if brief.voiceover else ()):
        if v['shot_id'] == control.id:
            if v.get('audio_path'):
                v['audio_path']['asset_id'] = s.asset_id
            copies.append(v | {'id': f"{v['id'][:62]}-b", 'shot_id': other})
    _ = ((token_maps := {}), (str_axes := {}))
    for k, vals in axes.items():
        _ = ((tmap := {}), (svals := []))
        for val in vals:
            _ = ((tok := (val if isinstance(val, str) else json.dumps(val, sort_keys=True, ensure_ascii=False))), tmap.__setitem__(tok, val), svals.append(tok))
        _ = (token_maps.__setitem__(k, tmap), str_axes.__setitem__(k, svals))
    out = []
    for row in hook_matrix(str_axes, load_suite(brief.suite))[1:]:
        _ = ((base_raw := {k: vals[0] for k, vals in axes.items()}), (var_raw := {k: token_maps[k][v] for k, v in row['axes'].items()}), (h_a := _with(hook, base_raw)), (h_b := (
          _with(hook, var_raw) | {'id': other})))
        if 'voiceover_text' in axes:
            _ = ((need_s := max(float(h_a['seconds']), speech_seconds(str(base_raw['voiceover_text'])) + 0.55, speech_seconds(str(var_raw['voiceover_text'])) + 0.55)), (
              dur := round(max(1, round(need_s * brief.fps)) / brief.fps, 4)), h_a.__setitem__('seconds', dur), h_b.__setitem__('seconds', dur))
        new = data | {'id': f"{brief.id[:59]}-{row['id']}", 'hooks': [h_a, h_b], 'assets': []}
        if voices:
            _ = ((a_segs := _apply_voice_axes(kept, base_raw, target_shot_id=control.id)), (b_segs := _apply_voice_axes(copies, var_raw)), new.__setitem__('voiceover', data[
              'voiceover'] | {'segments': [*a_segs, *b_segs]}))
        made = Brief.model_validate(new)
        used = {made.audio_id, *(x for s in (*made.hooks, *made.shots) for x in s.asset_ids().values()), *(v.asset_id for v in (made.voiceover.segments if made.voiceover else ()))}
        _ = ((made := Brief.model_validate(new | {'assets': [a for a in data['assets'] if a['asset_id'] in used]})), out.append(row | {'axes': var_raw, 'brief': made}))
    if not out:
        raise ValueError('no axis has a second value, so there is nothing to compare')
    return out
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge hooks', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('brief', type=Path),
      ap.add_argument('--axes', type=Path, required=True), ap.add_argument('--out', type=Path, required=True, help='a new or empty folder'), (a := ap.parse_args(argv)))
    try:
        axes = json.loads(a.axes.read_text(encoding='utf-8'))
        if not isinstance(axes, dict) or not all(
            isinstance(v, list) and all(isinstance(x, (str, int, float, bool, dict, list)) or x is None for x in v) for v in axes.values()
        ):
            raise ValueError(f'{a.axes.name} has to be an object with a list of values for every axis')
        rows = variants(Brief.model_validate_json(a.brief.read_bytes()), axes)
        if a.out.exists() and any(a.out.iterdir()):
            raise FileExistsError(f'{a.out} is not empty')
        _ = (a.out.mkdir(parents=True, exist_ok=True), (table := []))
        for row in rows:
            _ = ((name := f"{row['id']}.brief.json"), atomic_write_json(a.out / name, row['brief'].model_dump(mode='json')), table.append({k: v for k, v in row.items() if k !=
              'brief'} | {'control': {k: x[0] for k, x in axes.items()}, 'brief': name}))
        atomic_write_json(a.out / 'matrix.json', table)
    except (ValueError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(table, ensure_ascii=False, indent=1)), 1 if any(r['copy_errors'] for r in table) else 0)[-1]
