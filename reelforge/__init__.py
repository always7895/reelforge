from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
import types

__version__ = "8.0.0"
def requirement(extra: str='') -> str:
    return ((suffix := (f'[{extra}]' if extra else '')), f'"reelforge{suffix} @ git+https://github.com/always7895/reelforge.git@v{__version__}"')[-1]
_ALIASES: dict[str, tuple[str, dict[str, str]]] = {'reelforge.analytics.ingest': ('reelforge.analytics', {}), 'reelforge.crew.ideation': ('reelforge.crew', {}),
  'reelforge.director.studio': ('reelforge.director', {}), 'reelforge.orchestration.cpm_dag': ('reelforge.orchestration', {}), 'reelforge.motion.physics': ('reelforge.motion', {})
  , 'reelforge.motion.shotcraft': ('reelforge.motion', {}), 'reelforge.benchmark.style_benchmarks': ('reelforge.benchmark', {}), 'reelforge.benchmark.visual_excellence': (
  'reelforge.benchmark', {}), 'reelforge.schema.provenance': ('reelforge.schema', {}), 'reelforge.schema.drama_bible': ('reelforge.schema', {}), 'reelforge.sources.base': (
  'reelforge.sources', {'fetch': '_base_fetch'}), 'reelforge.sources.stock': ('reelforge.sources', {'fetch': '_stock_fetch'}), 'reelforge.studio.tree': ('reelforge.studio.server',
  {}), 'reelforge.export.base': ('reelforge.export', {}), 'reelforge.export.otio': ('reelforge.export', {}), 'reelforge.export.fcpxml': ('reelforge.export', {}),
  'reelforge.export.opencut_remotion': ('reelforge.export', {}), 'reelforge.export.bundle': ('reelforge.export', {}), 'reelforge.pipeline.report': ('reelforge.pipeline', {}),
  'reelforge.pipeline.timing': ('reelforge.pipeline', {}), 'reelforge.clip.faces': ('reelforge.clip', {}), 'reelforge.clip.scenes': ('reelforge.clip', {}),
  'reelforge.clip.reframe': ('reelforge.clip.clipper', {'main': '_reframe_main'}), 'reelforge.clip.silence': ('reelforge.clip.clipper', {'RATE': '_silence_RATE', 'main':
  '_silence_main'}), 'reelforge.publish.receipts': ('reelforge.publish.base', {}), 'reelforge.publish.postiz': ('reelforge.publish.base', {}), 'reelforge.publish.platforms': (
  'reelforge.publish.base', {}), 'reelforge.publish.package': ('reelforge.publish.base', {}), 'reelforge.audio.asr': ('reelforge.audio.words', {}), 'reelforge.audio.voice_setup':
  ('reelforge.audio.tts', {}), 'reelforge.audio.tts_adapters': ('reelforge.audio.tts', {}), 'reelforge.audio.voiceover': ('reelforge.audio.tts', {}),
  'reelforge.audio.music_adapters': ('reelforge.audio.localize', {}), 'reelforge.audio.transcribe': ('reelforge.audio.localize', {'main': '_transcribe_main'}),
  'reelforge.planner._common': ('reelforge.planner.taste', {'AspectName': '__common_AspectName'}), 'reelforge.planner.topic': ('reelforge.planner.taste', {}),
  'reelforge.planner.script2video': ('reelforge.planner.taste', {}), 'reelforge.planner.hooks': ('reelforge.planner.taste', {}), 'reelforge.planner.novel2series': (
  'reelforge.planner.viral_blueprint', {'main': '_novel2series_main'}), 'reelforge.planner.production_bible': ('reelforge.planner.viral_blueprint', {'main':
  '_production_bible_main'}), 'reelforge.post.grade': ('reelforge.post.transitions', {}), 'reelforge.post.enhance': ('reelforge.post.transitions', {'_validate_safe_url':
  '_enhance__validate_safe_url'}), 'reelforge.post.matting': ('reelforge.post.transitions', {'_validate_safe_url': '_matting__validate_safe_url'}),
  'reelforge.post.lipsync_adapters': ('reelforge.post.transitions', {}), 'reelforge.post.cover_picker': ('reelforge.post.compose', {'main': '_cover_picker_main'}),
  'reelforge.post.subtitles': ('reelforge.post.compose', {'main': '_subtitles_main'}), 'reelforge.post.smart_edit': ('reelforge.post.compose', {}), 'reelforge.post.broll': (
  'reelforge.post.compose', {'main': '_broll_main'}), 'reelforge.post.longform': ('reelforge.post.compose', {'main': '_longform_main'}), 'reelforge.post.motion_bridge': (
  'reelforge.post.compose', {'main': '_motion_bridge_main'}), 'reelforge.backends.mini3d': ('reelforge.backends.procedural', {}), 'reelforge.backends.puppet2d': (
  'reelforge.backends.procedural', {}), 'reelforge.backends.blender_skills': ('reelforge.backends.procedural', {}), 'reelforge.backends.blender_local': (
  'reelforge.backends.procedural', {}), 'reelforge.backends.comfy_local': ('reelforge.backends.comfy_remote', {}), 'reelforge.backends.comfy_custom': (
  'reelforge.backends.comfy_remote', {}), 'reelforge.backends.swarmui': ('reelforge.backends.comfy_remote', {}), 'reelforge.backends.cloud_ledger': ('reelforge.backends.flow', {
  '_to_usd': '_cloud_ledger__to_usd'}), 'reelforge.backends.http_job': ('reelforge.backends.flow', {'_to_usd': '_http_job__to_usd'}), 'reelforge.backends._http_media': (
  'reelforge.backends.flow', {}), 'reelforge.backends.fal_video': ('reelforge.backends.flow', {}), 'reelforge.backends.comfy_stack': ('reelforge.backends.sota_2027_router', {
  'main': '_comfy_stack_main'}), 'reelforge.backends.talking_portrait': ('reelforge.backends.sota_2027_router', {'main': '_talking_portrait_main'}),
  'reelforge.backends.blender_stage': ('reelforge.backends.sota_2027_router', {'main': '_blender_stage_main'}), 'reelforge.backends.cloud_recipes': (
  'reelforge.backends.sota_2027_router', {'main': '_cloud_recipes_main'}), 'reelforge.qa.flash_gate': ('reelforge.qa.stream_bus', {}), 'reelforge.qa.audio_realism_gate': (
  'reelforge.qa.stream_bus', {}), 'reelforge.qa.visual_report': ('reelforge.qa.structure_gate', {}), 'reelforge.qa.ablation_harness': ('reelforge.qa.structure_gate', {}),
  'reelforge.qa.hook_gate': ('reelforge.qa.safezone_gate', {'run_gate': '_hook_gate_run_gate', 'main': '_hook_gate_main'}), 'reelforge.qa.production_audit': (
  'reelforge.qa.safezone_gate', {'main': '_production_audit_main'}), 'reelforge.qa.shorts_rhythm_gate': ('reelforge.qa.safezone_gate', {'run_gate': '_shorts_rhythm_gate_run_gate',
  'main': '_shorts_rhythm_gate_main'}), 'reelforge.qa.color_truth_gate': ('reelforge.qa.safezone_gate', {'run_gate': '_color_truth_gate_run_gate', 'main':
  '_color_truth_gate_main'}), 'reelforge.qa.visual_rhythm_gate': ('reelforge.qa.safezone_gate', {'main': '_visual_rhythm_gate_main'}), 'reelforge.memory': ('reelforge.env', {}),
  'reelforge.processes': ('reelforge.env', {}), 'reelforge.net_guard': ('reelforge.env', {}), 'reelforge.cache': ('reelforge.hardware', {}), 'reelforge.vram': (
  'reelforge.hardware', {}), 'reelforge.plugins': ('reelforge.hardware', {}), 'reelforge.cinema': ('reelforge.hardware', {})}
_OWN = frozenset({'__dict__', '__class__', '__name__', '__loader__', '__package__', '__spec__', '__path__', '__file__', '__cached__', '__doc__', '_host', '_ov'})
class _ModView(types.ModuleType):
    def __init__(self, name: str, host: types.ModuleType, ov: dict[str, str]) -> None:
        _ = (super().__init__(name), object.__setattr__(self, '_host', host), object.__setattr__(self, '_ov', ov), (d := object.__getattribute__(self, '__dict__')),
          [d.__setitem__(k, v) for k, v in host.__dict__.items() if k not in _OWN and (not k.startswith('__'))],
          [d.__setitem__(pk, getattr(host, hk)) for pk, hk in ov.items() if hasattr(host, hk)])
    def __getattribute__(self, k: str):
        if k in _OWN:
            return object.__getattribute__(self, k)
        host, ov = (object.__getattribute__(self, '_host'), object.__getattribute__(self, '_ov'))
        return [x for x in (*dir(host), *ov) if not x.startswith('_')] if k == '__all__' else getattr(host, ov.get(k, k))
    def __setattr__(self, k: str, v) -> None:
        _ = object.__setattr__(self, k, v) if k in _OWN else (object.__setattr__(self, k, v),
          setattr(object.__getattribute__(self, '_host'), object.__getattribute__(self, '_ov').get(k, k), v))
    def __delattr__(self, k: str) -> None:
        _ = (object.__getattribute__(self, '__dict__').pop(k, None), delattr(object.__getattribute__(self, '_host'), object.__getattribute__(self, '_ov').get(k, k)))
    def __dir__(self) -> list[str]:
        return sorted({*dir(object.__getattribute__(self, '_host')), *object.__getattribute__(self, '_ov')})
class _AliasLoader(importlib.abc.Loader):
    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        host_name, ov = _ALIASES[spec.name]
        return ((host := importlib.import_module(host_name)), _ModView(spec.name, host, ov))[-1]
    def exec_module(self, module: types.ModuleType) -> None:
        pkg_name, _, leaf = module.__name__.rpartition('.')
        _ = object.__setattr__(sys.modules[pkg_name], leaf, module) if pkg_name in sys.modules else None
class _AliasFinder(importlib.abc.MetaPathFinder):
    _loader = _AliasLoader()
    def find_spec(self, fullname: str, path=None, target=None):
        return importlib.machinery.ModuleSpec(fullname, self._loader) if fullname in _ALIASES else None
if not any(type(f).__name__ == '_AliasFinder' for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())
def __getattr__(name: str):
    full = f'reelforge.{name}'
    if full in _ALIASES:
        return importlib.import_module(full)
    raise AttributeError(f"module 'reelforge' has no attribute {name!r}")
