'Zero-to-viral short-video blueprint generator (narrative archetypes, pacing curves, A/B hooks, Foley cue sheets).'
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from reelforge.audio.sfx_synth import KIND_MATERIAL
from reelforge.audio.words import speech_seconds
from reelforge.backends.base import Strict
from reelforge.backends.blender_stage import BlenderRenderPolicy, BlenderStageSpec
from reelforge.benchmark.style_benchmarks import get_style_benchmark
from reelforge.media import atomic_write_json
from reelforge.pipeline.autopilot import Brief
from reelforge.planner._common import ASPECT_PLATFORMS as _ASPECT_PLATFORMS
from reelforge.planner._common import (
    HOOK_ARCHETYPES,
    AspectName,
    HookArchetype,
    apply_style_and_v6_brief,
    apply_v6_shot_fx,
    beat_voice_instruction,
    build_captions_dict,
    build_viral_hooks,
    canvas2d_params_for_beat,
    is_cjk,
    slugify,
)
from reelforge.planner._common import camera_for_beat as _camera_for_beat
from reelforge.planner._common import ensure_rhythm_cv as _ensure_rhythm_cv
from reelforge.planner._common import is_cjk as _is_cjk
from reelforge.planner._common import resolve_voice_provider as _resolve_voice_provider
from reelforge.planner.script2video import _INLINE_SPEAKER_RX, _NON_SPEAKER_PREFIXES, script_to_brief
from reelforge.planner.taste import TasteProfile, load_taste, strip_banned_phrases
from reelforge.qa.audio_realism_gate import CEILINGS, resolve_material
from reelforge.qa.structure_gate import FORECAST
from reelforge.qa.visual_rhythm_gate import PRESETS, analyze_sequence
from reelforge.schema.drama_bible import Character, EpisodeSpec, SeriesBible, ShotSpec
from reelforge.styles import get_style
from reelforge.styles_matrix import STYLE_MATRIX_100, resolve_style_matrix

Archetype = Literal['problem_twist_proof', 'myth_bust', 'before_after_science', 'cinematic_sensory']
_MATERIAL_TO_SFX: dict[str, str] = {'ambience': 'air_swell', 'soft_organic': 'organic_rustle', 'liquid': 'soft_whoosh', 'crisp_contact': 'ui_pop', 'impact': 'warm_sub_pulse'}
_ARCHETYPE_DEFAULT_HOOK: dict[Archetype, HookArchetype] = {'problem_twist_proof': 'loss_aversion', 'myth_bust': 'contrarian', 'before_after_science': 'result_first',
  'cinematic_sensory': 'open_loop'}
_REHOOK_ROLES: frozenset[str] = frozenset({'twist_reveal', 'evidence_flip', 'reaction_3d', 'kinetic_pour'})
ARCHETYPES: dict[Archetype, list[dict[str, Any]]] = {'problem_twist_proof': [{'role': 'hook_interrupt', 'subject': 'hook_macro', 'weight': 0.11, 'effect': 'caustics', 'material':
  'crisp_contact', 'card_pos': 'center'}, {'role': 'pain_tension', 'subject': 'problem_context', 'weight': 0.15, 'effect': 'ribbons', 'material': 'ambience', 'card_pos': 'top'}, {
  'role': 'twist_reveal', 'subject': 'mechanism_closeup', 'weight': 0.22, 'effect': 'network', 'material': 'liquid', 'card_pos': 'center'}, {'role': 'rapid_proof_1', 'subject':
  'proof_texture', 'weight': 0.13, 'effect': 'nebula', 'material': 'soft_organic', 'card_pos': 'bottom'}, {'role': 'rapid_proof_2', 'subject': 'proof_action', 'weight': 0.19,
  'effect': 'caustics', 'material': 'crisp_contact', 'card_pos': 'bottom'}, {'role': 'payoff_loop', 'subject': 'product_hero', 'weight': 0.2, 'effect': 'ribbons', 'material':
  'ambience', 'card_pos': 'center'}], 'myth_bust': [{'role': 'contrarian_hook', 'subject': 'myth_visual', 'weight': 0.12, 'effect': 'network', 'material': 'crisp_contact',
  'card_pos': 'center'}, {'role': 'false_belief', 'subject': 'common_mistake', 'weight': 0.18, 'effect': 'ribbons', 'material': 'soft_organic', 'card_pos': 'top'}, {'role':
  'evidence_flip', 'subject': 'mechanism_macro', 'weight': 0.25, 'effect': 'caustics', 'material': 'liquid', 'card_pos': 'center'}, {'role': 'side_by_side', 'subject':
  'comparison_split', 'weight': 0.21, 'effect': 'nebula', 'material': 'crisp_contact', 'card_pos': 'bottom'}, {'role': 'takeaway_loop', 'subject': 'hero_resolution', 'weight':
  0.24, 'effect': 'network', 'material': 'ambience', 'card_pos': 'center'}], 'before_after_science': [{'role': 'contrast_hook', 'subject': 'before_state', 'weight': 0.12,
  'effect': 'nebula', 'material': 'ambience', 'card_pos': 'center'}, {'role': 'micro_trigger', 'subject': 'active_ingredient', 'weight': 0.17, 'effect': 'caustics', 'material':
  'soft_organic', 'card_pos': 'top'}, {'role': 'reaction_3d', 'subject': 'mechanism_3d', 'weight': 0.24, 'effect': 'network', 'material': 'liquid', 'card_pos': 'center'}, {'role':
  'sensory_craft', 'subject': 'craft_detail', 'weight': 0.18, 'effect': 'ribbons', 'material': 'crisp_contact', 'card_pos': 'bottom'}, {'role': 'after_payoff', 'subject':
  'final_hero', 'weight': 0.29, 'effect': 'caustics', 'material': 'ambience', 'card_pos': 'center'}], 'cinematic_sensory': [{'role': 'asmr_hook', 'subject': 'origin_wide',
  'weight': 0.11, 'effect': 'caustics', 'material': 'ambience', 'card_pos': 'top'}, {'role': 'texture_macro', 'subject': 'raw_botanical', 'weight': 0.16, 'effect': 'ribbons',
  'material': 'soft_organic', 'card_pos': 'bottom'}, {'role': 'kinetic_pour', 'subject': 'liquid_motion', 'weight': 0.22, 'effect': 'nebula', 'material': 'liquid', 'card_pos':
  'center'}, {'role': 'precision_science', 'subject': 'crystal_3d', 'weight': 0.17, 'effect': 'network', 'material': 'crisp_contact', 'card_pos': 'top'}, {'role': 'ritual_serve',
  'subject': 'daily_moment', 'weight': 0.14, 'effect': 'ribbons', 'material': 'liquid', 'card_pos': 'bottom'}, {'role': 'pack_hero', 'subject': 'hero_packshot', 'weight': 0.2,
  'effect': 'caustics', 'material': 'ambience', 'card_pos': 'center'}]}
_ROLE_COPY: dict[str, tuple[str, str, str, str, str, str]] = {'hook_interrupt': ('{s}首幀微距定格，高對比側光直擊異常現象邊緣', '快速推近鎖定接觸點，前景光影立即打破視覺靜止',
  '破題視覺定格', 'Macro opening frame of {s} sculpted by crisp sidelight on frame one', 'Immediate push-in locks onto the physical focal point and breaks stillness',
  'Interrupt Frame'), 'pain_tension': ('{s}常見失效現場中景，對照日常操作中容易忽略的瓶頸', '鏡頭橫移掃過阻塞處，陰影與阻力方向清楚標出痛點', '痛點瓶頸顯影',
  'Medium field view showing where standard setups around {s} stall out', 'Lateral camera glide exposes friction and misalignment across the contact zone', 'Hidden Bottleneck'),
  'twist_reveal': ('關鍵轉折極近距剖面，揭開{s}內部真正的連動機關', '景深猛然聚焦核心接面，結構位移逆轉原本走向', '關鍵轉折：機制翻轉',
  'Tight cutaway reveal exposing the hidden physical pivot inside {s}', 'Sharp rack focus locks onto the inner joint as motion reverses direction', 'Wait: The Mechanism Flips'),
  'rapid_proof_1': ('{s}表層紋理與受力痕跡微距特寫，呈現可驗證的實測證據', '柔和斜光滑過細部結構，微幅形變直觀印證原理', '實測紋理證據',
  'Macro texture proof capturing measurable surface response on {s}', 'Raking light travels along the contour as fine physical change settles in', 'First Proof'), 'rapid_proof_2':
  ('手部實作測試{s}的近景連拍，操作回饋俐落明確', '直接施加真實物理負荷，機構同步回彈完成驗證', '上手負荷驗證',
  'Hands-on action test driving {s} through a real physical load cycle', 'Direct manual pressure triggers crisp mechanical recovery in real time', 'Live Action Proof'),
  'payoff_loop': ('{s}完整主體中景定格，構圖與光影自然回扣首幀焦點', '平穩拉遠展開全貌並微幅回正，無縫銜接循環起點', '核心成果回扣',
  'Clean hero frame resolving {s} back to the opening visual silhouette', 'Balanced dolly-out settles framing smoothly into a clean loop anchor', 'Full Payoff'),
  'contrarian_hook': ('{s}反直覺實景特寫，第一眼即呈現與常識相反的物理現象', '鏡頭緊貼邊界推近，光線折射立即展現反差動態', '反直覺開場',
  'Counterintuitive close-up of {s} defying standard expectation at frame one', 'Tight forward push tracks physical motion moving opposite to common intuition', 'Contrarian Open')
  , 'false_belief': ('舊有錯誤做法實景中景，清楚呈現{s}常見誤區如何發生', '平移鏡頭標示偏移軌跡，物理失衡過程完整現形', '常見誤區對照',
  'Clear demonstration of the common misconception around {s} under neutral light', 'Lateral tracking follows the misguided motion path as efficiency drops', 'The False Habit'),
  'evidence_flip': ('微距剖面翻轉鏡頭，實證揭開{s}真正起作用的關鍵節點', '焦點由表層切入內部核心，受力傳導路徑一次看清', '關鍵轉折：實證翻轉',
  'Macro evidence flip uncovering the actual physical force behind {s}', 'Focal pull plunges past surface clutter to trace real energy transfer', 'Turn: Real Evidence'),
  'side_by_side': ('左右分屏對照實拍，將{s}的舊法與正解並列檢驗', '雙側動作同步推進，位移幅度與穩定度高下立判', '左右實景對照',
  'Split-frame comparison placing flawed and corrected {s} behavior side by side', 'Synchronized movement reveals immediate divergence in stability and alignment',
  'Side-by-Side Test'), 'takeaway_loop': ('{s}定格總結中景，乾淨光線聚焦唯一該記住的物理原則', '緩慢後拉收斂視線，將核心要點自然銜接回開場', '重點回扣定格',
  'Resolved hero frame distilling {s} down to one clear takeaway rule', 'Calm pullback settles geometry back into the opening framing cue', 'Takeaway Rule'), 'contrast_hook': (
  '{s}轉變前原始狀態近景，靜謐暗調為前後反差蓄力', '極緩推近突顯表面粗糙層次，預告下一秒的劇烈變化', '前後反差開場',
  'Opening before-state close-up of {s} setting up a clear visual baseline', 'Controlled push-in highlights untouched surface texture before activation', 'Before State'),
  'micro_trigger': ('關鍵觸發因子接觸{s}的極近距特寫，微觀邊界開始起反應', '滴落與接觸瞬間引發局部擴散，光影紋理隨之重組', '微觀觸發細節',
  'Macro detail capturing the active trigger contacting {s} at the boundary', 'Initial contact sparks localized physical dispersion across the surface', 'Micro Trigger'),
  'reaction_3d': ('{s}立體結構轉化中景，清楚呈現由內而外的狀態重塑', '環繞鏡頭沿反應界面推進，紋理與光澤同步演化', '關鍵轉折：結構轉化',
  'Three-dimensional structural view tracing {s} through its core transformation', 'Orbital camera arc follows evolving geometry and light reflection in motion',
  'Turn: Core Reaction'), 'sensory_craft': ('工藝細節近景掃描，呈現{s}成形後的細膩邊緣與質地', '斜射柔光沿輪廓游移，突顯細緻手感與物理密度', '工藝質感特寫',
  'Sensory craft close-up highlighting refined edges and finish on {s}', 'Soft directional light sweeps over the form to accent material density', 'Craft Finish'), 'after_payoff':
  ('{s}完整蛻變後主視覺定格，前後差異於明亮光影中徹底展開', '穩健拉遠展現全景成果，收束清晰對比張力', '最終成果定格',
  'Bright after-state showcase presenting the transformed result of {s}', 'Measured dolly-out reveals the full contrast against the opening baseline', 'After Payoff'),
  'asmr_hook': ('{s}原生地景寬景開場，晨霧與自然光建立沉浸感官場域', '緩慢水平滑軌帶入微風搖曳，開啟細膩聲音與畫面節奏', '沉浸環境開場',
  'Atmospheric wide establishing shot situating {s} in natural morning light', 'Slow horizontal glide follows gentle ambient drift and crisp rim shadows', 'Sensory Open'),
  'texture_macro': ('{s}天然原料極近距特寫，纖維與露珠紋理纖毫畢現', '微距鏡頭貼近表面滑行，光線穿透邊緣帶出自然層次', '原料質感微距',
  'Extreme macro frame of raw botanical textures tied to {s}', 'Low grazing light moves across fibers as subtle organic vibration breathes', 'Raw Texture'), 'kinetic_pour': (
  '{s}流體傾注中近景，清透液面與折射波紋瞬間點燃動感', '重力牽引液柱落入器皿，漣漪與氣泡隨節拍向外擴散', '關鍵轉折：流體動感',
  'Kinetic pour frame of {s} catching sharp liquid caustics in mid-motion', 'Gravity pulls a clean arc into the vessel, sending luminous ripples outward', 'Turn: Kinetic Pour'),
  'precision_science': ('{s}結晶與微觀幾何精準構圖，冷暖對比光凸顯純粹結構', '焦點逐層穿透透明介質，折射光斑隨角度微調', '精準結構呈現',
  'Precision geometric view of {s} under controlled studio key lighting', 'Shallow focal sweep travels through translucent planes and crisp facets', 'Precision Structure'),
  'ritual_serve': ('日常手感取用{s}的溫暖中景，自然窗光映照從容節奏', '雙手平穩端舉並輕放桌面，水霧與光斑緩慢流動', '日常使用時刻',
  'Warm everyday ritual frame showing hands serving {s} beside window light', 'Unhurried hand motion places the vessel down as soft light settles', 'Daily Ritual'), 'pack_hero': (
  '{s}主體視覺居中收尾，乾淨留白與溫潤邊光定格質感印象', '鏡頭輕緩推停於黃金比例，平穩收斂整段感官弧線', '主體視覺收尾',
  'Composed hero packshot framing {s} with clean balance and warm edge light', 'Gentle final push-in settles cleanly on the signature silhouette', 'Signature Close')}
def _build_viral_hooks(topic: str, *, taste: TasteProfile | None=None) -> dict[HookArchetype, tuple[str, str]]:
    return build_viral_hooks(topic, taste=taste, zh_tie_prefix='再看一次')
def build_viral_blueprint(topic: str, *, archetype: Archetype='problem_twist_proof', seconds: float=24.0, fps: int=24, width: int | None=None, height: int | None=None, lut:
  str='cool_tech', hook_a_card: str='', hook_b_card: str='', style: str='', aspect: AspectName='9:16', hook_archetype: HookArchetype | None=None, voice_provider: str='', taste:
  TasteProfile | None=None, split_source: Path | str | None=None, brand_text: str='', enable_speed_ramp: bool=False, behind_subject: bool=False, max_words_per_cue: int |
  None=None) -> dict[str, Any]:
    if not topic.strip():
        raise ValueError('topic cannot be empty')
    if not 10.0 <= seconds <= 60.0:
        raise ValueError('seconds must be between 10 and 60')
    if archetype not in ARCHETYPES:
        raise ValueError(f"unknown archetype {archetype!r}; choose {', '.join(ARCHETYPES)}")
    eff_aspect = aspect
    eff_aspect = taste.default_aspect if eff_aspect == '9:16' and taste is not None and (taste.default_aspect != '9:16') else eff_aspect
    if eff_aspect not in _ASPECT_PLATFORMS:
        raise ValueError(f"unknown aspect {eff_aspect!r}; choose {', '.join(_ASPECT_PLATFORMS)}")
    _ = ((eff_style := (style.strip() or (taste.default_style if taste and taste.default_style else ''))), (style_pack := (get_style(eff_style) if eff_style else None)), (
      default_sizes := {'9:16': (720, 1280), '16:9': (1920, 1080), '1:1': (1080, 1080)}), (w := (width if width is not None else default_sizes[eff_aspect][0])), (h := (height if
      height is not None else default_sizes[eff_aspect][1])), (beats := ARCHETYPES[archetype]), (total_frames := round(seconds * fps)), (raw_frames := [max(fps, round(b['weight']
      * total_frames)) for b in beats]), (diff := (total_frames - sum(raw_frames))), raw_frames.__setitem__(-1, max(fps, raw_frames[-1] + diff)), (durs := [round(f / fps, 4) for
      f in raw_frames]), (cjk := _is_cjk(topic)), (short_topic := (topic.strip()[:16] if cjk else ' '.join(topic.strip().split()[:6]))), (chosen_hook := (hook_archetype or
      _ARCHETYPE_DEFAULT_HOOK[archetype])))
    if chosen_hook not in HOOK_ARCHETYPES:
        raise ValueError(f"unknown hook_archetype {chosen_hook!r}; choose {', '.join(HOOK_ARCHETYPES)}")
    hooks_by_arch = _build_viral_hooks(topic, taste=taste)
    def_a, def_b = hooks_by_arch[chosen_hook]
    _ = ((card_a := (strip_banned_phrases(hook_a_card.strip(), taste) if hook_a_card.strip() else def_a)), (card_b := (strip_banned_phrases(hook_b_card.strip(), taste) if
      hook_b_card.strip() else def_b)), (card_a := (card_a or def_a)), (card_b := (card_b or def_b)))
    card_b = (f'再看一次：{short_topic}' if cjk else f'Look closer: {short_topic}') if card_a == card_b else card_b
    from reelforge.pipeline.autopilot import BriefShot
    _ = ((has_camera_field := ('camera_spec' in BriefShot.model_fields)), (eff_voice := _resolve_voice_provider(voice_provider)), (beat_cards := []), (beat_vos := []))
    for idx, b in enumerate(beats):
        _ = ((tpl := _ROLE_COPY.get(b['role'])), (is_rehook := (seconds >= 12.0 and b['role'] in _REHOOK_ROLES)), (c_txt := (card_a if idx == 0 else (tpl[2] if cjk else tpl[5]) if
          tpl is not None else b['role'].replace('_', ' ').title())))
        c_txt = c_txt.removeprefix('關鍵轉折：') if not is_rehook and c_txt.startswith('關鍵轉折：') else c_txt
        _ = ((c_txt := (strip_banned_phrases(c_txt, taste) or c_txt if taste is not None else c_txt)), beat_cards.append(c_txt), (vo_txt := (c_txt if idx == 0 else
          f'{c_txt}，觀察{short_topic}的物理變化。' if cjk else f'{c_txt}: watch how {short_topic} responds.')))
        _ = ((vo_txt := (strip_banned_phrases(vo_txt, taste) or vo_txt if taste is not None else vo_txt)), beat_vos.append(vo_txt))
        if eff_voice:
            need_s = speech_seconds(vo_txt) + 0.7
            if durs[idx] < need_s:
                _ = ((nf := max(fps, round(need_s * fps))), raw_frames.__setitem__(idx, nf), durs.__setitem__(idx, round(nf / fps, 4)))
    if eff_voice:
        _ = ((raw_frames := _ensure_rhythm_cv(raw_frames, fps)), (durs := [round(f / fps, 4) for f in raw_frames]))
    def make_shot(idx: int, beat: dict[str, Any], dur: float, card_text: str) -> dict[str, Any]:
        _ = ((is_rehook := (seconds >= 12.0 and beat['role'] in _REHOOK_ROLES)), (cam := _camera_for_beat(idx, is_rehook=is_rehook, taste=taste)), (tpl := _ROLE_COPY.get(beat[
          'role'])))
        if tpl is not None:
            _ = ((pic := (tpl[0] if cjk else tpl[3]).format(s=short_topic)), (cause := (tpl[1] if cjk else tpl[4]).format(s=short_topic)))
        else:
            _ = ((role_txt := beat['role'].replace('_', ' ')), (pic := (f"{short_topic}在{beat['subject']}的實景分鏡，聚焦物理結構細節" if cjk else
              f"{role_txt.title()} frame of {short_topic} ({beat['subject']})")), (cause := (f"鏡頭依{beat['subject']}物理動線推進並呈現自然變化" if cjk else
              f"Physical motion driven by {role_txt} progression across {beat['subject']}")))
        if taste is not None:
            _ = ((pic := (strip_banned_phrases(pic, taste) or pic)), (cause := (strip_banned_phrases(cause, taste) or cause)))
        card_pos = 'top' if eff_voice else beat['card_pos']
        if style_pack is not None:
            _ = ((tr_kind := (style_pack.transitions[(idx - 1) % len(style_pack.transitions)] if idx in (1, 2, 3) and style_pack.transitions else None)), (
              params := canvas2d_params_for_beat(style_pack, idx, card_text, cam, visual_text=pic)), (shot_engine := ('canvas2d' if style_pack.ai_upgrade == 'never' else 'auto')),
              (shot := {'picture': pic, 'cause': cause, 'seconds': dur, 'engine': shot_engine, 'camera': style_pack.camera, 'cadence': style_pack.cadence, 'card': card_text,
              'card_position': card_pos, 'params': params, **({'transition': {'kind': tr_kind, 'frames': 6}} if tr_kind else {})}))
        else:
            shot = {'picture': pic, 'cause': cause, 'seconds': dur, 'engine': 'procedural', 'card': card_text, 'card_position': card_pos, 'params': {'effect': beat['effect'],
              'subject_tag': beat['subject']}, **({'transition': {'kind': 'whip', 'frames': 6}} if idx in (1, 3) else {})}
        if has_camera_field:
            shot['camera_spec'] = cam.model_dump(mode='json')
        return apply_v6_shot_fx(shot, idx=idx, is_rehook=is_rehook, pack=style_pack, enable_speed_ramp=enable_speed_ramp, behind_subject=behind_subject, card_pos=card_pos)
    _ = ((hook_beat := beats[0]), (hooks := [make_shot(0, hook_beat, durs[0], card_a), make_shot(0, hook_beat, durs[0], card_b)]), (body_shots := [make_shot(i, b, d, beat_cards[i]
      ) for i, (b, d) in enumerate(zip(beats[1:], durs[1:]), 1)]), (foley_cues := []), (brief_foley := []), (at_f := 0), (is_riser_style := (style_pack is not None and
      style_pack.default_sfx in ('cinematic_riser', 'riser_hit'))))
    for idx, (b, nf) in enumerate(zip(beats, raw_frames), 1):
        is_rehook_beat = idx >= 2 and b['role'] in _REHOOK_ROLES
        if style_pack is not None:
            _ = ((sfx_kind := (('hook_grab' if idx == 1 else style_pack.default_sfx) if is_riser_style else style_pack.default_sfx)), (mat := KIND_MATERIAL.get(sfx_kind,
              resolve_material(b['material']))))
        elif idx == 1:
            _ = ((sfx_kind := 'hook_grab'), (mat := KIND_MATERIAL['hook_grab']))
        elif is_rehook_beat:
            _ = ((sfx_kind := 'riser_hit'), (mat := KIND_MATERIAL['riser_hit']))
        else:
            _ = ((mat := resolve_material(b['material'])), (sfx_kind := _MATERIAL_TO_SFX.get(mat, 'air_swell')))
        _ = ((align := ('end_at_cut' if sfx_kind in ('cinematic_riser', 'riser_hit') else 'start')), (cue_sec := (0.25 if sfx_kind == 'hook_grab' else 0.55 if align ==
          'end_at_cut' else 0.45)), (ceil := CEILINGS[mat]), (rec_db := round(ceil['max_rms_dbfs'] - 2.0, 1)), (shot_ids := (('hook-a', 'hook-b') if idx == 1 else (
          f'shot-{idx:02d}',))), foley_cues.append({'id': f"cue_{idx:02d}_{b['role']}", 'start_frame': at_f, 'end_frame': at_f + nf - 1, 'kind': sfx_kind, 'material': mat,
          'align': align, 'recommended_gain_dbfs': rec_db, 'max_rms_dbfs': ceil['max_rms_dbfs'], 'max_over_bgm_db': ceil['max_over_bgm_db'], 'highpass_hz': 80 if mat !=
          'impact' else 30}), [brief_foley.append({'kind': sfx_kind, 'material': mat, 'at_s': 0.0, 'seconds': cue_sec, 'gain_dbfs': rec_db, 'shot_id': shot_id, 'align': align})
          for shot_id in shot_ids])
        at_f += nf
    _ = ((slug := slugify(topic, prefix='viral', max_len=24)), (brief_dict := {'schema_version': 1, 'id': slug, 'width': w, 'height': h, 'fps': fps, 'platforms': list(
      _ASPECT_PLATFORMS[eff_aspect]), 'meta': {'title': topic.strip()[:90], 'description': f'{topic.strip()} ({archetype} blueprint; metrics UNVERIFIED until live audience test).'
      , 'tags': [archetype.replace('_', ''), 'shorts' if eff_aspect == '9:16' else eff_aspect.replace(':', 'x')], 'made_with_ai': True}, 'hooks': hooks, 'shots': body_shots,
      'foley': brief_foley, 'assets': []}), apply_style_and_v6_brief(brief_dict, style_pack, width=w, height=h, default_lut=lut, aspect=eff_aspect, split_source=split_source,
      brand_text=brand_text))
    if eff_voice:
        _ = ((vo_segments := []), (voice_id := (taste.voice_id if taste and taste.voice_id and (eff_voice != 'prerecorded') else '')))
        for idx, vo_txt in enumerate(beat_vos):
            _ = ((is_rh := (seconds >= 12.0 and beats[idx]['role'] in _REHOOK_ROLES)), (instr := beat_voice_instruction(idx, len(beat_vos), is_rehook=is_rh, cjk=cjk)), (
              targets := ((('hook-a', card_a), ('hook-b', card_b)) if idx == 0 else ((f'shot-{idx + 1:02d}', vo_txt),))))
            for sid, txt in targets:
                _ = ((seg_id := (f'vo-{sid}' if idx == 0 else f'vo-{idx + 1:02d}')), (seg := {'id': seg_id, 'text': txt, 'shot_id': sid, 'provider': eff_voice,
                'voice_instruction': instr}))
                if voice_id:
                    seg['voice'] = voice_id
                if idx >= 1:
                    seg['pre_lap_s'] = 0.2
                vo_segments.append(seg)
        brief_dict['voiceover'] = {'segments': vo_segments, 'captions': build_captions_dict(style_pack, taste=taste, max_words_per_cue=max_words_per_cue)}
    return (Brief.model_validate(brief_dict), (rhythm_check := analyze_sequence([b['subject'] for b in beats], durs, PRESETS['viral_short'])), (hook_axes := {'card': [card_a,
      card_b]}), {'archetype': archetype, 'hook_archetype': chosen_hook, 'hook_archetypes': {k: list(v) for k, v in hooks_by_arch.items()}, 'style': style_pack.id if
      style_pack else '', 'aspect': eff_aspect, 'brief': brief_dict, 'hook_axes': hook_axes, 'foley_cues': foley_cues, 'rhythm_audit': rhythm_check, 'loop_target': {
      'match_first_last_subject': True, 'audio_crossfade_ms': 40}, 'forecast': FORECAST})[-1]
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge viral-plan', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('--topic',
      required=True, help='video subject or product angle'), ap.add_argument('--archetype', choices=tuple(ARCHETYPES), default='problem_twist_proof'), ap.add_argument(
      '--hook-archetype', choices=HOOK_ARCHETYPES, default=None, help='viral hook psychological archetype'), ap.add_argument('--style', default='',
      help='optional StylePack id or alias'), ap.add_argument('--aspect', choices=tuple(_ASPECT_PLATFORMS), default='9:16'), ap.add_argument('--voice', dest='voice_provider',
      default='', help='optional voice provider (e.g. silent, breezyvoice)'), ap.add_argument('--taste', type=Path, default=None, help='optional TasteProfile YAML/JSON path'),
      ap.add_argument('--seconds', type=float, default=24.0), ap.add_argument('--fps', type=int, default=24), ap.add_argument('--lut', default='cool_tech'), ap.add_argument(
      '--hook-a', default='', help='control opening card text'), ap.add_argument('--hook-b', default='', help='variant opening card text (1-axis A/B change)'), ap.add_argument(
      '--out', type=Path, required=True, help='output folder for brief.json, hook_axes.json, foley_cues.json'), (a := ap.parse_args(argv)))
    try:
        _ = ((taste_obj := (load_taste(a.taste) if a.taste else None)), (plan := build_viral_blueprint(a.topic, archetype=a.archetype, seconds=a.seconds, fps=a.fps, lut=a.lut,
          hook_a_card=a.hook_a, hook_b_card=a.hook_b, style=a.style, aspect=a.aspect, hook_archetype=a.hook_archetype, voice_provider=a.voice_provider, taste=taste_obj)),
          a.out.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out / 'brief.json', plan['brief']), atomic_write_json(a.out / 'hook_axes.json', plan['hook_axes']),
          atomic_write_json(a.out / 'foley_cues.json', plan['foley_cues']), atomic_write_json(a.out / 'blueprint_report.json', {k: v for k, v in plan.items() if k != 'brief'}))
    except (ValueError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps({'out': str(a.out), 'archetype': plan['archetype'], 'style': plan['style'], 'aspect': plan['aspect'], 'shots': len(plan['brief']['shots']) + 1,
      'rhythm_verdict': plan['rhythm_audit']['verdict'], 'rhythm_cv': plan['rhythm_audit']['rhythm_cv'], 'dominant_share': plan['rhythm_audit']['dominant_share'], 'forecast':
      FORECAST}, ensure_ascii=False, indent=1)), 0)[-1]
if __name__ == '__main__':
    sys.exit(main())
_CHAPTER_RX, _SENTENCE_SPLIT_RX, _CLIFFHANGER_EN, _CLIFFHANGER_ZH, _MAX_BEAT_SPEECH_S = (re.compile(
  '(?m)^(?:#{1,3}[ \\t]+(?:(?:Chapter|Episode|Part)[ \\t]*\\d+|第[ \\t]*[0-9一二三四五' '六七八九十百]+[ \\t]*[章回集節])(?:[ \\t]*[:：.-][ \\t]*|[ \\t]+)?([^\\n]*)|#{1,3}[ '
  '\\t]+([^\\n]+)|(?:(?:Chapter|Episode|Part)[ \\t]*\\d+|第[ \\t]*[0-9一二三四五六七八' '九十百]+[ \\t]*[章回集節])(?:[ \\t]*[:：.-][ \\t]*|[ \\t]+)?([^\\n]*))$'), re.compile(
  '(?<=[。！？!?\\.])\\s+'), 'Next episode reveals what happened behind the closed door.', '下一集揭曉門後真正的關鍵轉折。', 11.5)
def _split_chapters(manuscript: str, max_episodes: int=6) -> list[tuple[str, str]]:
    text = manuscript.strip()
    if not text:
        raise ValueError('novel manuscript cannot be empty')
    _ = ((matches := list(_CHAPTER_RX.finditer(text))), (chapters := []))
    if matches:
        _ = ((prologue := text[:matches[0].start()].strip()), chapters.append(('序章' if is_cjk(prologue) else 'Prologue', prologue)) if prologue else None)
        for i, m in enumerate(matches):
            _ = ((raw_title := next((g.strip() for g in m.groups() if g and g.strip()), '')), (title := (raw_title or m.group(0).lstrip('#').strip() or f'Episode {i + 1}')), (
              body_start := m.end()), (body_end := (matches[i + 1].start() if i + 1 < len(matches) else len(text))), (body := text[body_start:body_end].strip()), chapters.append((
              title, body)) if body else None)
    if not chapters:
        _ = ((paras := [p.strip() for p in re.split('\\n\\s*\\n+', text) if p.strip()]), (chunk := max(1, (len(paras) + max_episodes - 1) // max_episodes)))
        for idx in range(0, len(paras), chunk):
            _ = ((ep_n := (len(chapters) + 1)), chapters.append((f'Episode {ep_n:02d}', '\n\n'.join(paras[idx:idx + chunk]))))
    return chapters[:max(1, max_episodes)]
def _split_long_lines(body: str) -> str:
    out_lines = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            out_lines.append('')
            continue
        _ = ((spk_prefix := ''), (text_part := line))
        if (m := _INLINE_SPEAKER_RX.match(line)):
            cand = m.group(1).strip()
            if cand.lower() not in _NON_SPEAKER_PREFIXES and cand not in _NON_SPEAKER_PREFIXES:
                _ = ((spk_prefix := f'{cand}: '), (text_part := m.group(2).strip()))
        if speech_seconds(text_part) <= _MAX_BEAT_SPEECH_S:
            out_lines.append(line)
            continue
        parts = [p.strip() for p in _SENTENCE_SPLIT_RX.split(text_part) if p.strip()]
        if len(parts) <= 1:
            _ = ((words := text_part.split()), (parts := ([' '.join(words[i:i + 18]) for i in range(0, len(words), 18)] if len(words) > 12 else [text_part[i:i + 36] for i in
              range(0, len(text_part), 36)])))
        buf = ''
        for p in parts:
            cand_buf = f'{buf} {p}'.strip() if buf else p
            if buf and speech_seconds(cand_buf) > _MAX_BEAT_SPEECH_S:
                _ = (out_lines.append(f'{spk_prefix}{buf}'), (buf := p))
            else:
                buf = cand_buf
        _ = out_lines.append(f'{spk_prefix}{buf}') if buf else None
    return '\n'.join(out_lines)
def _extract_characters(chapters: list[tuple[str, str]], *, cjk: bool) -> tuple[Character, ...]:
    _ = ((counts := {}), (canonical_name := {}))
    for _, body in chapters:
        for line in body.splitlines():
            if (m := _INLINE_SPEAKER_RX.match(line)):
                _ = ((name := m.group(1).strip()), (norm := name.lower()))
                if not norm or norm in _NON_SPEAKER_PREFIXES or name in _NON_SPEAKER_PREFIXES:
                    continue
                _ = (counts.__setitem__(norm, counts.get(norm, 0) + 1), (prev := canonical_name.get(norm)))
                if prev is None or (prev.isupper() and (not name.isupper())):
                    canonical_name[norm] = name
    _ = ((voices := (('zh_narrator_warm', 'zh_lead_crisp', 'zh_support_deep') if cjk else ('af_heart', 'am_adam', 'bf_emma'))), (looks := ((
      'warm matte jacket, consistent natural studio key light, expressive eyes', 'structured dark coat, crisp rim light, composed posture',
      'minimalist linen shirt, soft window light, steady gaze') if not cjk else ('暖色霧面外套、穩定自然主光、眼神專注', '深色俐落大衣、清晰輪廓邊光、沉穩神態',
      '簡約淺色襯衫、柔和窗光、自然神情'))), (ordered := [canonical_name[k] for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))][:4]), (out := []), (
      seen_ids := set()))
    for idx, name in enumerate(ordered):
        cid = slugify(name, prefix=f'c{idx + 1}')
        _ = ((cid := (f'{cid}-{idx + 1}' if cid in seen_ids else cid)), seen_ids.add(cid), out.append(Character(id=cid, name=name, look=looks[idx % len(looks)], voice=voices[
          idx % len(voices)])))
    return tuple(out)
def compile_novel_to_series(manuscript: str | Path, out_dir: Path, *, title: str='', style: str='anime_cel', aspect: str='9:16', max_episodes: int=5, fps: int=24, seed: int=1,
  voice_provider: str='') -> dict[str, Any]:
    _ = ((raw := (Path(manuscript).read_text(encoding='utf-8') if isinstance(manuscript, Path) else str(manuscript))), (chapters := _split_chapters(raw, max_episodes=max_episodes)
      ), (cjk := is_cjk(raw)), (series_title := (title.strip() or (chapters[0][0] if chapters else 'Untitled Series'))), (characters := _extract_characters(chapters, cjk=cjk)), (
      char_ids := tuple(c.id for c in characters)), (scene_anchor := ('統一全季電影光影、穩定色調與跨集角色一致性' if cjk else
      'Consistent series cinema lighting, unified color palette, locked cross-episode chara' 'cter appearance')), (out_root := Path(out_dir)), out_root.mkdir(parents=True,
      exist_ok=True), (episodes := []), (ep_files := []))
    for idx, (ep_title, ep_body) in enumerate(chapters, 1):
        _ = ((cliff := (_CLIFFHANGER_ZH if cjk else _CLIFFHANGER_EN)), (norm_body := _split_long_lines(ep_body)), (ep_script := (norm_body if idx == len(chapters) else
          f'{norm_body}\n\nNarrator: {cliff}')), (brief := script_to_brief(ep_script, title=f'{series_title} EP{idx:02d}: {ep_title}', style=style, aspect=aspect, fps=fps,
          seed=seed + idx * 100, voice_provider=voice_provider, allow_path_str=False)), (name_to_id := {c.name.lower(): c.id for c in characters}), (ep_vo := brief.voiceover), (
          shot_speakers := {}), (shot_has_unmapped_speaker := set()))
        if ep_vo is not None:
            new_segs = []
            for seg in ep_vo.segments:
                _ = ((raw_spk := seg.speaker.strip()), (cid_match := name_to_id.get(raw_spk.lower(), '')))
                if cid_match:
                    if seg.shot_id:
                        _ = (shot_speakers.setdefault(seg.shot_id, []), shot_speakers[seg.shot_id].append(cid_match) if cid_match not in shot_speakers[seg.shot_id] else None)
                    new_segs.append(seg.model_copy(update={'speaker': cid_match}))
                else:
                    _ = (shot_has_unmapped_speaker.add(seg.shot_id) if raw_spk and seg.shot_id else None, new_segs.append(seg))
            new_caps = ep_vo.captions
            if new_caps is not None and new_caps.speaker_colors:
                _ = ((mapped_sc := {name_to_id.get(k.strip().lower(), k): v for k, v in new_caps.speaker_colors.items()}), (new_caps := new_caps.model_copy(update={
                'speaker_colors': mapped_sc})))
            ep_vo = ep_vo.model_copy(update={'segments': tuple(new_segs), 'captions': new_caps})
        def _chars_for(sid: str | None, spk_map: dict[str, list[str]]=shot_speakers, unmapped: set[str]=shot_has_unmapped_speaker) -> tuple[str, ...]:
            return tuple(spk_map[sid]) if sid and sid in spk_map else () if sid and sid in unmapped else char_ids[:1] if char_ids else ()
        _ = ((updated_hooks := tuple((h.model_copy(update={'characters': _chars_for(h.id)}) for h in brief.hooks))), (updated_shots := tuple((s.model_copy(update={'characters':
          _chars_for(s.id), 'continuity_from_prev': i > 0 and s.start is None}) for i, s in enumerate(brief.shots)))), (ep_id := f'ep-{idx:02d}'), (ep_brief := brief.model_copy(
          update={'id': ep_id, 'scene': scene_anchor, 'characters': characters, 'hooks': updated_hooks, 'shots': updated_shots, 'voiceover': ep_vo})), (ep_dir := (
          out_root / f'ep_{idx:02d}')), ep_dir.mkdir(parents=True, exist_ok=True), (brief_path := (ep_dir / 'brief.json')), atomic_write_json(brief_path, ep_brief.model_dump(
          mode='json')), ep_files.append(str(brief_path)), (at := 0), (ep_shots := []))
        for s in (ep_brief.hooks[0], *ep_brief.shots):
            _ = ((n := max(1, round(s.seconds * fps))), ep_shots.append(ShotSpec(id=s.id or f'shot-{len(ep_shots) + 1:02d}', first=at, last=at + n - 1, backend='canvas2d' if
              s.engine == 'auto' else s.engine, scene='series_main', picture=s.picture, cause=s.cause, characters=s.characters, card=s.card)))
            at += n
        episodes.append(EpisodeSpec(id=ep_id, title=f'{series_title} EP{idx:02d}: {ep_title}', description=ep_brief.meta.description, total_frames=at, shots=tuple(ep_shots)))
    return ((bible := SeriesBible(title=series_title, fps=fps, characters=characters, scenes={'series_main': scene_anchor}, episodes=tuple(episodes))), (bible_path := (
      out_root / 'series_bible.json')), atomic_write_json(bible_path, bible.model_dump(mode='json')), {'status': 'HOLD', 'title': series_title, 'episodes': len(episodes),
      'characters': [c.id for c in characters], 'series_bible': str(bible_path), 'briefs': ep_files})[-1]
def _novel2series_main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge novel2series', description='Compile a long-form Markdown/novel manuscript into a multi-episode SeriesBible + HOL'
      'D briefs.')), ap.add_argument('manuscript', type=Path, help='Path to Markdown/text novel manuscript'), ap.add_argument('--out', type=Path, required=True,
      help='Output directory for series_bible.json and ep_01..ep_N/brief.json'), ap.add_argument('--title', default='', help='Series title'), ap.add_argument('--style',
      default='anime_cel', help='StylePack id'), ap.add_argument('--aspect', default='9:16', choices=('9:16', '16:9', '1:1')), ap.add_argument('--max-episodes', type=int,
      default=5), ap.add_argument('--fps', type=int, default=24), ap.add_argument('--seed', type=int, default=1), ap.add_argument('--voice-provider', default=''), (
      a := ap.parse_args(argv)))
    try:
        res = compile_novel_to_series(a.manuscript, a.out, title=a.title, style=a.style, aspect=a.aspect, max_episodes=a.max_episodes, fps=a.fps, seed=a.seed,
          voice_provider=a.voice_provider)
    except (OSError, ValueError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(f"HOLD: compiled {res['episodes']} episodes (" + f"{len(res['characters'])} characters) -> {res['series_bible']}"), 0)[-1]
_ASPECT_DIMS: dict[str, tuple[int, int]] = {'9:16': (1080, 1920), '16:9': (1920, 1080), '1:1': (1080, 1080)}
class ViralCorpusEntry(Strict):
    ref_id: str = Field(min_length=1)
    track: str = Field(min_length=1)
    asl_s: float = Field(gt=0.0, le=30.0)
    hook_motion_s: float = Field(ge=0.0, le=3.0)
    text_free_ratio: float = Field(ge=0.0, le=1.0)
    distinct_transitions: int = Field(ge=0, le=12)
    notes: str = ''
def load_viral_corpus(path: Path) -> list[ViralCorpusEntry]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f'viral corpus path not found: {p}')
    raw_items = []
    if p.is_file():
        data = json.loads(p.read_text(encoding='utf-8'))
        if isinstance(data, list):
            raw_items.extend(data)
        elif isinstance(data, dict) and isinstance(data.get('entries'), list):
            raw_items.extend(data['entries'])
        else:
            raise ValueError("viral corpus JSON must be a list of entries or {'entries': [...]}")
    elif p.is_dir():
        for jf in sorted(p.glob('*.json')):
            data = json.loads(jf.read_text(encoding='utf-8'))
            if isinstance(data, list):
                raw_items.extend(data)
            elif isinstance(data, dict) and isinstance(data.get('entries'), list):
                raw_items.extend(data['entries'])
            else:
                _ = raw_items.append(data) if isinstance(data, dict) else None
    if not raw_items:
        raise ValueError(f'viral corpus contains zero entries: {p}')
    return [ViralCorpusEntry.model_validate(item) for item in raw_items]
def _safe_ascii_id(topic: str, fallback: str='reelforge_bible') -> str:
    slug = re.sub('[^a-zA-Z0-9_]+', '_', topic.strip().lower()).strip('_')[:36]
    if not slug or not slug[0].isalpha():
        return ((digest := hashlib.sha256(topic.encode('utf-8')).hexdigest()[:8]), f'{fallback}_{digest}')[-1]
    return slug
def _resolve_style_bundle(style: str) -> tuple[str, str, str]:
    key = style.strip().lower().replace('-', '_')
    if '+' in key or key in STYLE_MATRIX_100:
        return ((ms := resolve_style_matrix(key)), (ms.id, ms.base_pack_id, ms.benchmark_style_id))[-1]
    try:
        return ((b := get_style_benchmark(key)), (pack_map := {'luxury_editorial': 'commercial_ad', 'hyper_asmr_bev_food': 'commercial_ad', 'product_cinema_fooh':
          'product_cinema_3d', 'anime_cinematic_cm': 'anime_cel', 'hd2d_pixel_diorama': 'hi_bit_pixel', 'kinetic_explainer': 'vox_documentary', 'silent_hook_twist': 'blockbuster'}
          ), (b.style_id, pack_map.get(b.style_id, 'commercial_ad'), b.style_id))[-1]
    except ValueError:
        return ((pack := get_style(key)), (bench_map := {'commercial_ad': 'luxury_editorial', 'product_cinema_3d': 'product_cinema_fooh', 'anime_cel': 'anime_cinematic_cm',
          'hi_bit_pixel': 'hd2d_pixel_diorama', 'vox_documentary': 'kinetic_explainer', 'motion_2d': 'kinetic_explainer', 'blockbuster': 'silent_hook_twist'}), (pack.id, pack.id,
          bench_map.get(pack.id, 'luxury_editorial')))[-1]
def produce_bible(*, topic: str, style: str='luxury_editorial', seconds: float=24.0, aspect: Literal['9:16', '16:9', '1:1']='9:16', out_dir: Path, taste: Path | None=None,
  viral_corpus: Path | None=None, silent_luxury: bool=False) -> dict[str, Any]:
    if not topic or not topic.strip():
        raise ValueError('topic must be non-empty')
    if aspect not in _ASPECT_DIMS:
        raise ValueError(f'unsupported aspect {aspect!r}; choose 9:16, 16:9, or 1:1')
    _ = ((total_s := max(12.0, min(60.0, float(seconds)))), (fps := 24))
    (w, h), (resolved_id, pack_id, bench_id) = (_ASPECT_DIMS[aspect], _resolve_style_bundle(style))
    _ = ((bench := get_style_benchmark(bench_id)), (out := Path(out_dir)), out.mkdir(parents=True, exist_ok=True), (clean_topic := topic.strip()), (project_id := _safe_ascii_id(
      clean_topic)), (corpus_entries := []), (target_asl := round(sum(bench.thresholds.asl_range_s) * 0.5, 2)), (target_hook_s := bench.thresholds.first_motion_s), (
      target_text_free := max(0.55 if silent_luxury else bench.thresholds.min_text_free_ratio, 0.45)), (target_transitions := bench.thresholds.min_distinct_transitions))
    if viral_corpus is not None:
        _ = ((corpus_entries := load_viral_corpus(viral_corpus)), (target_asl := round(sum(e.asl_s for e in corpus_entries) / len(corpus_entries), 2)), (target_hook_s := round(
          min(e.hook_motion_s for e in corpus_entries), 3)), (target_text_free := round(sum(e.text_free_ratio for e in corpus_entries) / len(corpus_entries), 3)), (
          target_transitions := max(1, int(round(sum(e.distinct_transitions for e in corpus_entries) / len(corpus_entries))))))
    _ = ((beat_defs := [('S01', 'Act 1: Sensory Hook', 'macro_impact', 'direct physical fluid or light motion at t=0.05s', 'cut', 'canvas2d',
      f'Macro liquid splash with crisp specular droplets and directional key light for {clean_topic}', 'gravity and surface tension drive immediate opening splash', True), ('S02',
      'Act 1: Contrast Escalation', 'environment_wide', 'relatable real-world context contrast in natural daylight', 'whip', 'canvas2d',
      f'Sunlit architectural desk environment with natural shadows framing {clean_topic}', 'camera glides smoothly across tabletop depth', False), ('S03',
      'Act 2: Tactile Craft Proof', 'pov_tactile', 'close-up physical interaction proving real texture and detail', 'luma_wipe', 'canvas2d',
      'Tactile glass vessel close-up showing crisp surface geometry and refraction for ' + f'{clean_topic}', 'hand motion triggers crisp physical contact', True), ('S04',
      'Act 2: Reaction & Breathing', 'human_lifestyle', 'unhurried natural reaction shot with generous negative space', 'cut', 'canvas2d',
      f'Calm sunlit lifestyle portrait with generous breathing headroom inspired by {clean_topic}', 'natural gentle camera drift and light flare', False), ('S05',
      'Act 3: Hero 3D Reveal', 'blender_hero_3d', 'dark studio 3D reveal anchored by Khronos PBR Neutral lighting', 'dip_dark', 'blender_stage',
      f'Obsidian studio pedestal with sculpted rim lighting revealing {clean_topic}', 'precision orbital camera push on hero silhouette', False), ('S06', 'Act 3: Resolve & Loop',
      'brand_resolve', 'clean brand signature hold looping seamlessly to frame 0', 'match_zoom', 'canvas2d',
      f'Minimalist silhouette centerpiece in clean breathing vignette closing {clean_topic}', 'subtle orbital settle aligned with opening frame', True)]), (weights := [0.1, 0.15,
      0.24, 0.13, 0.14, 0.24]), (raw_durs := [round(total_s * wt, 2) for wt in weights]), raw_durs.__setitem__(-1, round(total_s - sum(raw_durs[:-1]), 2)), (enter_map := {'cut':
      'cut', 'whip': 'whip_zoom', 'luma_wipe': 'spotlight_focus', 'dip_dark': 'dip', 'match_zoom': 'punch'}), (shots_sb := []), (cursor_f := 0))
    for idx, (sid, act, cluster, intent, trans, route, picture, cause, has_card) in enumerate(beat_defs):
        _ = ((dur_s := max(1.5, raw_durs[idx])), (n_f := int(round(dur_s * fps))), (card_text := ''))
        if has_card:
            if idx == 0:
                card_text = clean_topic[:18]
            elif idx == 2:
                card_text = 'Craft in every detail'
            elif idx == 5:
                card_text = clean_topic[:18]
        shots_sb.append({'shot_id': sid, 'act': act, 'subject_cluster': cluster, 'start_frame': cursor_f, 'end_frame': cursor_f + n_f - 1, 'duration_s': round(n_f / float(fps), 3)
          , 'frames': n_f, 'transition_in': trans, 'route': route, 'intent': intent, 'picture': picture, 'cause': cause, 'card': card_text, 'camera': 'moving'})
        cursor_f += n_f
    _ = ((blender_spec := BlenderStageSpec(stage_id=f'{project_id}_hero3d', pipeline='product_cinema', mode='dry_run_bundle', width=w, height=h, fps=fps, frames=shots_sb[4][
      'frames'], render_policy=BlenderRenderPolicy(engine='CYCLES', samples=128, pixel_filter_type='BLACKMAN_HARRIS', filter_width=1.0, view_transform='Khronos PBR Neutral'))), (
      screenplay_md := '\n'.join([f'# 01 Screenplay: {clean_topic} (HOLD)', '', f'- **Project ID**: `{project_id}`',
      f'- **Style**: `{resolved_id}` (base StylePack: `{pack_id}`, benchmark track: `{bench_id}`)', f'- **Format**: `{aspect}` (`{w}x{h}` @ `{fps}fps`, target `{total_s:.1f}s`)',
      '- **Mode**: `' + f"{('Silent Editorial Luxury (0 TTS)' if silent_luxury else 'Minimal Kinetic Visual Storytelling')}" + '`', '', '## Narrative Arc (Zero AI Cliches)',
      '- **Act 1 (Hook & Contrast)**: Open at `t=0.05s` on physical motion with zero logo p' 'reamble; establish crisp real-world contrast.',
      '- **Act 2 (Tactile Proof & Breathing)**: Prove real material craft up close, then ho' 'ld a text-free breathing beat for trust.',
      '- **Act 3 (3D Hero Reveal & Loop)**: Dip briefly into obsidian dark lighting, reveal' ' the crisp hero subject, and loop cleanly to frame 0.', ''])), (script_lines := [
      f'# 02 Script & Audio Sheet: {clean_topic} (HOLD)', '', '- **Audio Mastering Target**: `' + f"{bench.audio_profile['lufs_target']} LUFS` / `<= " +
      f"{bench.audio_profile['true_peak_max_dbtp']} dBTP`", f"- **Opening Hit**: Sub-bass transient at `t={bench.audio_profile['sub_bass_hook_s']}s`",
      f"- **Foley Focus**: {bench.audio_profile['foley_focus']}", f'- **Text-Free Breathing Target**: `>= {target_text_free * 100:.0f}%`', '',
      '| Shot | Time (s) | Card (<=7 words) | Audio / Foley Cue |', '|---|---:|---|---|']))
    for s in shots_sb:
        _ = ((cue := ('Sub-bass + crisp physical impact' if s['shot_id'] == 'S01' else 'Restrained real-material foley' if s['shot_id'] == 'S03' else 'Beat-locked subtle BGM bed')
          ), script_lines.append(f"| `{s['shot_id']}` | {s['duration_s']} | {s['card'] or '(text-free breathing)'} | {cue} |"))
    _ = ((script_md := ('\n'.join(script_lines) + '\n')), (sb_json := {'schema': 'reelforge.production_bible.storyboard.v1', 'status': 'HOLD', 'project_id': project_id, 'topic':
      clean_topic, 'style': resolved_id, 'aspect': aspect, 'width': w, 'height': h, 'fps': fps, 'total_frames': cursor_f, 'blender_3d_ratio': round(shots_sb[4]['frames'] / float(
      max(1, cursor_f)), 3), 'shots': shots_sb}), (sb_md_lines := [f'# 03 Storyboard: {clean_topic} (HOLD)', '', f'- **Total Frames**: `{cursor_f}` ({cursor_f / fps:.2f}s @ {fps}'
      + 'fps) | **Blender 3D Share**: `' + f"{sb_json['blender_3d_ratio'] * 100:.1f}% (<= 30%)`", '',
      '| Shot | Act | Frames | Dur(s) | Route | Trans In | Subject Cluster | Picture | Phys' 'ical Cause |', '|---|---|---:|---:|---|---|---|---|---|']), [sb_md_lines.append(
      f"| `{s['shot_id']}` | {s['act']} | {s['frames']} | " + f"{s['duration_s']} | `{s['route']}` | `{s['transition_in']}` | `" +
      f"{s['subject_cluster']}` | {s['picture']} | {s['cause']} |") for s in shots_sb], (sb_md := ('\n'.join(sb_md_lines) + '\n')), (blender_obj := {'schema':
      'reelforge.production_bible.blender_stage.v1', 'status': 'HOLD', 'approve_spend': False, 'shot_id': 'S05', 'blender_3d_ratio_max': 0.3, 'stage_spec':
      blender_spec.model_dump(mode='json')}), (audit_obj := {'schema': 'reelforge.production_bible.viral_audit.v1', 'status': 'HOLD', 'benchmark_style_id': bench_id,
      'corpus_source': str(viral_corpus) if viral_corpus else 'builtin_7_track_30_refs', 'custom_corpus_count': len(corpus_entries), 'reference_ids': [e.ref_id for e in
      corpus_entries] if corpus_entries else [r.ref_id for r in bench.references], 'targets': {'target_asl_s': target_asl, 'target_first_motion_s': target_hook_s,
      'target_min_text_free_ratio': target_text_free, 'target_min_distinct_transitions': target_transitions, 'min_excellence_score': bench.thresholds.min_excellence_score},
      'planned_metrics': {'planned_median_asl_s': round(sorted(s['duration_s'] for s in shots_sb)[len(shots_sb) // 2], 2), 'planned_text_free_ratio': round(sum(s['frames'] for
      s in shots_sb if not s['card']) / float(max(1, cursor_f)), 3), 'planned_blender_3d_ratio': sb_json['blender_3d_ratio'], 'unique_subject_clusters': len({s['subject_cluster']
      for s in shots_sb})}, 'forecast': {'status': 'UNVERIFIED', 'note': 'Production Bible targets structural excellence >= 85; actual views and conversion re'
      'quire live A/B testing.'}}), (hook_a := shots_sb[0]))
    brief_obj = {'id': project_id, 'intended_use': 'noncommercial', 'width': w, 'height': h, 'fps': fps, 'style': pack_id, 'hooks': [{'id': 'hook_a', 'kind': 'fx', 'engine':
      'canvas2d', 'seconds': hook_a['duration_s'], 'picture': hook_a['picture'], 'cause': hook_a['cause'], 'card': hook_a['card'], 'card_style': 'clean_shadow' if
      silent_luxury else 'edge_band', 'enter': enter_map.get(hook_a['transition_in'], 'cut'), 'camera': 'moving', 'params': {'mode': 'flat_infographic'}}], 'shots': [{'id': s[
      'shot_id'].lower(), 'kind': 'fx', 'engine': 'canvas2d', 'seconds': s['duration_s'], 'picture': s['picture'], 'cause': s['cause'], 'card': s['card'], 'card_style':
      'clean_shadow' if silent_luxury else 'edge_band', 'enter': enter_map.get(s['transition_in'], 'cut'), 'camera': 'moving', 'params': {'mode': 'flat_infographic'}} for idx,
      s in enumerate(shots_sb[1:])], 'meta': {'title': clean_topic, 'description': f'{clean_topic} visual showcase (HOLD).', 'tags': ['reelforge', resolved_id], 'cover_s': 0.5,
      'made_with_ai': False}, 'suite': 'general_creative', 'budget_credits': 0, 'platforms': ['youtube_shorts', 'tiktok']}
    if taste is not None and Path(taste).is_file():
        brief_obj['taste_profile'] = str(taste)
    _ = ((files_written := {}), (payloads := [('01_SCREENPLAY.md', screenplay_md.encode('utf-8')), ('02_SCRIPT.md', script_md.encode('utf-8')), ('03_STORYBOARD.json', (json.dumps(
      sb_json, ensure_ascii=False, indent=2) + '\n').encode('utf-8')), ('03_STORYBOARD.md', sb_md.encode('utf-8')), ('04_BLENDER_STAGE.json', (json.dumps(blender_obj,
      ensure_ascii=False, indent=2) + '\n').encode('utf-8')), ('05_VIRAL_BENCHMARK_AUDIT.json', (json.dumps(audit_obj, ensure_ascii=False, indent=2) + '\n').encode('utf-8')), (
      'brief.json', (json.dumps(brief_obj, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))]))
    for fname, raw in payloads:
        _ = ((fp := (out / fname)), fp.write_bytes(raw), files_written.__setitem__(fname, hashlib.sha256(raw).hexdigest()))
    return {'schema': 'reelforge.production_bible.manifest.v1', 'status': 'HOLD', 'project_id': project_id, 'topic': clean_topic, 'style': resolved_id, 'base_pack_id': pack_id,
      'benchmark_style_id': bench_id, 'out_dir': str(out), 'files': files_written, 'forecast': audit_obj['forecast']}
def _production_bible_main(argv: list[str] | None=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge produce-bible', description='Generate a complete 5-piece Production Bible + autopilot-ready brief.json (HOLD).')),
      ap.add_argument('--topic', required=True, help='film subject or product concept'), ap.add_argument('--style', default='luxury_editorial',
      help='100-style matrix id, benchmark id, or StylePack id'), ap.add_argument('--seconds', type=float, default=24.0, help='target runtime in seconds'), ap.add_argument(
      '--aspect', choices=('9:16', '16:9', '1:1'), default='9:16'), ap.add_argument('--out', type=Path, required=True, help='output directory'), ap.add_argument('--taste',
      type=Path, default=None, help='optional TasteProfile YAML/JSON'), ap.add_argument('--viral-corpus', type=Path, default=None,
      help='optional local JSON/dir of ViralCorpusEntry references'), ap.add_argument('--silent-luxury', action='store_true', help='enforce silent editorial luxury cadence'),
      ap.add_argument('--json', action='store_true', dest='as_json'), (args := ap.parse_args(argv)))
    try:
        return ((res := produce_bible(topic=args.topic, style=args.style, seconds=args.seconds, aspect=args.aspect, out_dir=args.out, taste=args.taste,
          viral_corpus=args.viral_corpus, silent_luxury=args.silent_luxury)), print(json.dumps(res, ensure_ascii=False, indent=2)), 0)[-1]
    except (ValueError, OSError, json.JSONDecodeError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
