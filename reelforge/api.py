from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from reelforge import profile as hw_profile
from reelforge import vram as vram_mod
from reelforge.backends import fal_video
from reelforge.backends.base import BackendError, JobSpec
from reelforge.backends.comfy_custom import ComfyCustomBackend, CustomParams, WorkflowRights
from reelforge.backends.comfy_local import ComfyLocalBackend
from reelforge.backends.local_llm_router import LocalLLMRouter, Route
from reelforge.backends.registry import local_gpu_disabled
from reelforge.net_guard import is_local


class Studio:
    def __init__(self, root: Path | str='out', *, hw: dict[str, Any] | None=None, routes: Sequence[Route] | None=None):
        _ = (setattr(self, 'root', Path(root).resolve()), setattr(self, 'profile', hw if hw is not None else hw_profile.detect()), setattr(self, '_routes', tuple(routes) if
          routes is not None else None))
    @classmethod
    def auto(cls, root: Path | str='out', *, probe_services: bool=True) -> Studio:
        return cls(root=root, hw=hw_profile.detect(probe_services=probe_services))
    def vram(self) -> dict[str, Any]:
        return {'local_gpu_locked': local_gpu_disabled(), 'effective_local_tier': self.profile['effective_local_tier'], 'free_mib': vram_mod.free_vram_mib(), 'comfy_busy': None if
          local_gpu_disabled() else vram_mod.comfy_queue_busy()}
    def llm(self) -> LocalLLMRouter:
        return LocalLLMRouter(self._routes)
    def comfy(self, workflow: Path | str | None=None, *, out_dir: Path | str | None=None, url: str | None=None) -> ComfyCustomBackend | ComfyLocalBackend:
        dest = Path(out_dir) if out_dir else self.root / 'comfy'
        if workflow is not None:
            b = ComfyCustomBackend(dest, url=url)
            if b.local and local_gpu_disabled():
                raise BackendError('local ComfyUI blocked because local GPU is disabled (REELFORGE_DISABLE_LOCAL_GPU)')
            return b
        if local_gpu_disabled():
            raise BackendError('comfy_local blocked because local GPU is disabled (REELFORGE_DISABLE_LOCAL_GPU)')
        return ComfyLocalBackend(dest, url=url)
    def run_workflow(self, workflow: Path | str, prompt: str, *, bind: dict[str, str | list[str]], job_id: str='shot_01', kind: Literal['fx', 'scene3d', 'video']='video', width:
      int=1080, height: int=1920, fps: int=24, num_frames: int=49, seed: int=42, submit: bool=False, rights: WorkflowRights | None=None, out_dir: Path | str | None=None) -> dict[
      str, Any]:
        backend = self.comfy(workflow=workflow, out_dir=out_dir)
        assert isinstance(backend, ComfyCustomBackend)
        return ((params := CustomParams(workflow=Path(workflow), bind=bind, rights=rights or WorkflowRights()).model_dump(mode='json')), (job := JobSpec(id=job_id,
          project=self.root.name or 'studio', kind=kind, prompt=prompt, width=width, height=height, fps=fps, num_frames=num_frames, seed=seed, params=params)), (res := (
          backend.submit(job) if submit else backend.plan(job))), res.model_dump(mode='json'))[-1]
    def styles(self) -> list[Any]:
        from reelforge import styles as styles_mod
        return styles_mod.list_styles()
    def ideate(self, topic: str, *, style: str='explainer_edu', aspect: Literal['9:16', '16:9', '1:1']='9:16', track: str='explainer_edu', seconds: float=24.0, out: Path | str |
      None=None) -> dict[str, Any]:
        from reelforge.crew.ideation import TRACK_SPECS
        from reelforge.crew.ideation import ideate as run_ideate
        from reelforge.media import atomic_write_json
        from reelforge.styles import STYLE_ALIASES, STYLE_PACKS
        _ = ((resolved_track := track), (resolved_style := style.strip()))
        if resolved_style in TRACK_SPECS and resolved_style not in STYLE_PACKS and (resolved_style not in STYLE_ALIASES):
            _ = ((resolved_track := resolved_style), (resolved_style := ''))
        pack = run_ideate(topic, track=resolved_track, seconds=seconds, style=resolved_style, aspect=aspect)
        if out is not None:
            _ = ((dest := Path(out).resolve()), dest.mkdir(parents=True, exist_ok=True), atomic_write_json(dest / 'brief.json', pack['brief']), atomic_write_json(
              dest / 'hook_axes.json', pack['hook_axes']), atomic_write_json(dest / 'storyboard_pack.json', {k: v for k, v in pack.items() if k != 'brief'}))
        return {'status': 'HOLD', **pack}
    def make(self, brief_or_topic: Path | str, *, out: Path | str | None=None, style: str='', aspect: Literal['9:16', '16:9', '1:1']='9:16', taste: Any=None, voice: str='',
      seconds: float=24.0, ab: bool=False, submit: bool=False, draft: bool=False, max_usd: Decimal | float | int=0) -> dict[str, Any]:
        import inspect

        from reelforge.crew.ideation import ideate as run_ideate
        from reelforge.pipeline.autopilot import Autopilot, Brief
        from reelforge.pipeline.report import ErrorCode
        from reelforge.planner.taste import TasteProfile, load_taste
        from reelforge.planner.topic import TopicError, plan_topic
        from reelforge.styles import get_style
        _ = ((target_out := (Path(out).resolve() if out else self.root / 'film')), target_out.mkdir(parents=True, exist_ok=True), (paid := {'max_usd': fal_video.usd(max_usd),
          'accept_usd': None, 'force_resend': ()}), (taste_obj := (load_taste(taste) if isinstance(taste, (str, Path)) else taste if isinstance(taste, TasteProfile) else None)), (
          eff_style_name := (style.strip() or (taste_obj.default_style if taste_obj and taste_obj.default_style else ''))), (pack := (get_style(eff_style_name) if
          eff_style_name else None)), (cand := Path(brief_or_topic)))
        if cand.is_file():
            brief = Brief.model_validate_json(cand.read_bytes())
            brief = brief.model_copy(update={'style': pack.id}) if pack is not None else brief
        else:
            brief_path = target_out / 'brief.json'
            if brief_path.is_file():
                raise FileExistsError(f'{brief_path} already exists; pass that file path or a fresh out folder')
            try:
                brief, _ = plan_topic(str(brief_or_topic))
                brief = brief.model_copy(update={'style': pack.id}) if pack is not None else brief
            except TopicError as e:
                if e.code != ErrorCode.LLM_NOT_CONFIGURED:
                    raise
                _ = ((offline_style := (pack.id if pack is not None else 'vox_documentary')), (eff_aspect := (aspect if aspect != '9:16' or not taste_obj else
                taste_obj.default_aspect)), (ideate_kw := {'style': offline_style, 'aspect': eff_aspect, 'seconds': float(seconds)}), (sig_params := inspect.signature(run_ideate)
                .parameters))
                from reelforge.planner._common import parse_voice_arg
                voice_prov, eff_taste = parse_voice_arg(voice, taste_obj)
                if voice_prov and 'voice_provider' in sig_params:
                    ideate_kw['voice_provider'] = voice_prov
                if 'taste' in sig_params and eff_taste is not None:
                    ideate_kw['taste'] = eff_taste
                _ = ((planned := run_ideate(str(brief_or_topic), **ideate_kw)), (brief := Brief.model_validate(planned['brief'])))
        return Autopilot(brief, target_out, ab=ab, submit=submit, draft=draft, approve_publish=False, paid=paid).run()
    def from_script(self, script: str | Path, *, out: Path | str, title: str='', style: str='vox_documentary', aspect: Literal['9:16', '16:9', '1:1']='9:16', pacing: Literal[
      'steady', 'accelerating', 'wave_pulse']='accelerating', taste: Any=None, voice: str='', ab: bool=False, submit: bool=False, draft: bool=False, max_usd: Decimal | float |
      int=0, run: bool=True) -> dict[str, Any]:
        from reelforge.media import atomic_write_json
        from reelforge.pipeline.autopilot import Autopilot
        from reelforge.planner._common import parse_voice_arg
        from reelforge.planner.script2video import script_to_brief
        from reelforge.planner.taste import TasteProfile, load_taste
        _ = ((target_out := Path(out).resolve()), target_out.mkdir(parents=True, exist_ok=True), (taste_obj := (load_taste(taste) if isinstance(taste, (str, Path)) else taste if
          isinstance(taste, TasteProfile) else None)))
        voice_prov, taste_obj = parse_voice_arg(voice, taste_obj)
        brief = script_to_brief(script, title=title, style=style, aspect=aspect, pacing=pacing, taste=taste_obj, voice_provider=voice_prov)
        if not run:
            return ((brief_path := (target_out / 'brief.json')), atomic_write_json(brief_path, brief.model_dump(mode='json')), {'status': 'HOLD', 'out': str(target_out),
              'brief_path': str(brief_path), 'brief': brief.model_dump(mode='json')})[-1]
        return ((paid := {'max_usd': fal_video.usd(max_usd), 'accept_usd': None, 'force_resend': ()}), Autopilot(brief, target_out, ab=ab, submit=submit, draft=draft,
          approve_publish=False, paid=paid).run())[-1]
    def autocut(self, video: Path | str, *, out: Path | str | None=None, count: int=3, seconds: float=30.0, vertical: bool=True, trim_silence: bool=True, threshold_db: float |
      Literal['auto']='auto', layout: Literal['single', 'auto', 'split']='auto', use_llm: bool=False, words_path: Path | str | None=None, broll_dir: Path | str |
      None=None) -> dict[str, Any]:
        from reelforge.audio.words import Words
        from reelforge.clip import clipper, reframe, silence
        from reelforge.post import broll
        _ = ((src := Path(video).resolve()), (dest := (Path(out).resolve() if out else self.root / f'autocut_{src.stem}')), dest.mkdir(parents=True, exist_ok=True), (words := (
          Words.model_validate_json(Path(words_path).read_bytes()) if words_path else None)))
        _ = ((router := (LocalLLMRouter([r for r in self.llm().routes if not (r.uses_gpu and is_local(r.url))]) if use_llm and local_gpu_disabled() else self.llm() if use_llm else
          None)), (clipped := clipper.clip(src, dest / 'clips', count=count, seconds=seconds, words=words, use_llm=use_llm, router=router)), (outputs := []), (broll_pool := (
          sorted(p for p in Path(broll_dir).iterdir() if p.is_file() and p.suffix.lower() in broll.VIDEO_EXT) if broll_dir else [])))
        for row in clipped['clips']:
            _ = ((cur := (dest / 'clips' / row['out_path'])), (item := {'rank': row['rank'], 'clip': str(cur)}))
            if trim_silence:
                _ = ((t_dir := (dest / f"trimmed_{row['rank']:02d}")), (tr := silence.trim(cur, t_dir, threshold_db=threshold_db, pad_start_s=silence.DEFAULT_PAD_START_S,
                pad_end_s=silence.DEFAULT_PAD_END_S)), (cur := (t_dir / 'film.mp4')), item.__setitem__('trimmed', str(cur)), item.__setitem__('removed_s', tr['removed_s']))
                if broll_pool and (t_dir / 'timeline.json').is_file():
                    from reelforge.post.master_assembler import Timeline, assemble
                    tl = Timeline.model_validate_json((t_dir / 'timeline.json').read_bytes())
                    b_tl, b_rep = broll.insert_broll(tl, broll_pool)
                    item['broll_inserted'] = len(b_rep)
                    if b_rep:
                        _ = (
                            (t_dir / "timeline_broll.json").write_text(b_tl.model_dump_json(indent=1), encoding="utf-8"),
                            (b_film := (t_dir / "film_broll.mp4")),
                            assemble(b_tl, b_film),
                            (cur := b_film),
                            item.__setitem__("broll_film", str(b_film)),
                        )
            if vertical:
                _ = ((v_out := (dest / f"vertical_{row['rank']:02d}.mp4")), (rf := reframe.reframe(cur, v_out, layout=layout)), item.__setitem__('vertical', str(v_out)),
                item.__setitem__('face_detector', rf['face_detector']), item.__setitem__('split_shots', rf['split_shots']))
            outputs.append(item)
        return {'status': 'HOLD', 'source': src.name, 'out': str(dest), 'clips': outputs}
