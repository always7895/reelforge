"""From a brief to an upload package in eight stages, with hard gates in between.

  reelforge autopilot --demo --out out/demo                     offline sample on the CPU: one playable 9:16 film, report, package
  reelforge autopilot --template "How rivers bend" --out DIR    your title on the sample storyboard; only the title is yours
  reelforge autopilot --topic "How rivers bend" --out DIR       a storyboard about your subject, planned by the language model you set up
  reelforge autopilot BRIEF.json --out DIR                      your storyboard; add --submit to allow cloud or GPU rendering
  reelforge autopilot BRIEF.json --ab --out DIR                 both hooks: film_A.mp4 and film_B.mp4
  reelforge autopilot BRIEF.json --draft --out DIR              a small, fast draft_A.mp4 of the same shots; not checked, never published

1 storyboard and hooks           2 schedule and budget   3 engines and shots   4 look: text, backings, transitions
5 sound master   6 picture, sound and structure gates    7 rules and red team   8 package, or publishing when approved
Timing, narration and engine routing are settled before stage 1 and appear in the report as stage 0.

A shot that a cloud engine has to deliver stops the run with status WAITING and says which file is missing. Put it in place and run the
same command again; finished shots are kept, and so are the sound master and the film while nothing that goes into them has changed.
The last stage is a dry run (HOLD). Watch the film, then give the same command with --approve-publish: it makes nothing, it only sends that very file.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import Field, model_validator

from reelforge import __version__, hardware, memory, vram
from reelforge.audio.tts import close_engine
from reelforge.audio.voiceover import Timer, Voiceover, pack_shot_segments, provider, resolve_segment_voice, synthesize, track
from reelforge.audio.words import Words
from reelforge.backends import fal_video
from reelforge.backends.base import SAFE_ID, BackendError, JobSpec, Quiet, SourceRef, StartEndFrameSpec, Versioned, cache_key
from reelforge.backends.flow import FlowPolicy
from reelforge.backends.registry import (
    BACKENDS,
    SOURCE,
    backend,
    known,
    liveportrait_license,
    local_gpu_disabled,
    model,
    model_license,
    native,
    native_size,
    ready,
    uses_local_gpu,
)
from reelforge.backends.threejs_fx import SafeArea
from reelforge.cache import atomic_cache_write, ffmpeg_version, parallel_preprocess
from reelforge.cinema import CameraGrammar, camera_to_canvas2d, camera_to_threejs, compile_camera_prompt
from reelforge.media import (
    AudioDurationMismatchError,
    Encoder,
    atomic_write_json,
    audio_seconds,
    conform,
    missing_colors,
    probe,
    sha256_file,
    sha256_json,
    tool,
)
from reelforge.media import run as run_media
from reelforge.orchestration.cpm_dag import Task, critical_path, index, schedule, verify_schedule
from reelforge.post import audio_master, compose, subtitles
from reelforge.post.audio_master import ShotFoley
from reelforge.post.grade import Look
from reelforge.post.master_assembler import (
    Backing,
    BrandOverlay,
    Card,
    Chapter,
    Cut,
    SpeedRampSpec,
    SplitStreamSpec,
    Timeline,
    assemble,
    find_font,
)
from reelforge.post.transitions import Transition
from reelforge.publish import Meta, publish_all
from reelforge.publish.package import FilmChangedError
from reelforge.publish.platforms import pick
from reelforge.qa import declarative_eval, hook_gate, structure_gate, visual_report, vqa_gate
from reelforge.schema.drama_bible import Character, EpisodeSpec, Product, SeriesBible, ShotSpec, check_series
from reelforge.schema.provenance import Asset, IntendedUse, Provenance, Rights, combined
from reelforge.sources import stock
from reelforge.sources.base import Fetch, SourceError, fetch
from reelforge.styles import get_style, safe_area_for_aspect

from .report import ErrorCode, Report, Stage, Status
from .timing import VoiceTime, resolve_timing

DRAFT_SIDE = 540  # short side of a draft
DEMO = Path(__file__).with_name("demo_brief.json")
# Which engine "auto" tries first for each kind of shot
ENGINES = {"fx": ("procedural", "canvas2d", "threejs", "manim"), "scene3d": ("blender_local", "colab"),
           "video": ("comfy_remote", "swarmui", "colab", "flow", "diffusers_local", "comfy_local")}
# Live instant video engines eligible for StylePack auto-upgrade (excludes offline-only colab when ready() is None)
LIVE_VIDEO_ENGINES: tuple[str, ...] = ("comfy_remote", "swarmui", "fal_video", "http_job", "diffusers_local", "comfy_local")
LIVE_T2I_ENGINES: tuple[str, ...] = ("comfy_remote", "swarmui", "comfy_local", "diffusers_local")


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def _broll_asset_id(path: Path) -> str:
    raw_stem = path.stem
    stem = "".join(c if (c.isascii() and (c.isalnum() or c in "_-")) else "-" for c in raw_stem).strip("-")[:50] or "clip"
    if stem != raw_stem[:50]:
        h = hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:8]
        return f"broll-{stem[:41]}-{h}"
    return f"broll-{stem}"


class MusicSpec(Quiet):
    """Optional AI music generation or legal local ingest specification (Quiet.NEW; defaults to None on Brief)."""
    provider: Literal["auto", "ace_step", "diffrhythm", "suno_ingest", "udio_ingest", "http", "synth"] = "auto"
    prompt: str = ""
    mood: str = ""
    lyrics: str = ""
    instrumental: bool = True
    source: SourceRef | None = None
    stem_split: bool = False
    license_tier: Literal["unknown", "basic_free", "pro", "premier"] = "unknown"

    @model_validator(mode="after")
    def _check(self):
        if self.source and self.source.in_s:
            raise ValueError("music.source: in_s is for clips, not for background music")
        if self.provider in ("suno_ingest", "udio_ingest") and self.source is None:
            raise ValueError(f"music.provider={self.provider!r} requires music.source so rights and license_tier can be audited")
        return self


class LipSyncSpec(Quiet):
    """Optional audio-driven talking-head / lip-sync specification with mandatory biometric consent."""
    enabled: bool = False
    provider: Literal["auto", "echomimic", "infinitetalk", "liveportrait", "cloud"] = "auto"
    audio_source: SourceRef | None = None
    face_ref: SourceRef | None = None
    detector: Literal["yunet", "mediapipe", "insightface"] = "yunet"
    consent_recorded: bool = False

    @model_validator(mode="after")
    def _check(self):
        if self.face_ref and self.face_ref.in_s:
            raise ValueError("lipsync.face_ref: in_s is for clips, not for reference faces")
        return self


class RetakeSpec(Quiet):
    """Single-shot localized temporal retake (e.g. LTX-2 / LTX-2.5 Retake) without re-rolling the whole clip."""
    source_clip: SourceRef
    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    prompt: str = ""
    reseed: int | None = None

    @model_validator(mode="after")
    def _check(self):
        if self.end_s <= self.start_s:
            raise ValueError(f"retake: end_s ({self.end_s}) must exceed start_s ({self.start_s})")
        return self


class EnhanceSpec(Quiet):
    """Optional Stage 3.5 per-shot super-resolution and optical-flow VFI specification (runs before caption drawing)."""
    upscale_provider: Literal["none", "seedvr2", "realesrgan", "cloud"] = "none"
    target_scale: Literal[1, 2, 4] = 1
    vfi_provider: Literal["none", "practical_rife", "cloud"] = "none"
    target_fps: int | None = Field(default=None, ge=24, le=60)


class BriefShot(Quiet):
    id: str | None = Field(default=None, pattern=SAFE_ID)  # filled in when empty and written to brief.json; keep it when you reorder shots
    picture: str = Field(min_length=1)
    cause: str = Field(min_length=1)  # what drives the motion
    seconds: float = Field(gt=0, le=60)
    kind: Literal["fx", "scene3d", "video"] = "fx"
    engine: str = "auto"            # auto, or a name from reelforge.backends.registry
    params: dict[str, Any] = {}     # parameters of the engine
    job: dict[str, Any] = {}        # other JobSpec fields, such as width, height, num_frames or negative_prompt
    start: SourceRef | None = None  # keyframes, hashed on use
    end: SourceRef | None = None
    source: SourceRef | None = None  # a finished clip; nothing is rendered
    stock_query: str = Field(default="", max_length=100)  # search Pexels and Pixabay for the clip instead of giving a source
    fetch: Fetch | None = None      # or let a source plugin deliver it: {"plugin": NAME, "ref": what the plugin wants to know}
    camera: Literal["moving", "locked", "2d_plate"] = "moving"  # locked: tripod or slide; 2d_plate: 2D foreground over static painted plate
    card: str = ""
    card_position: Literal["top", "center", "bottom"] = "bottom"
    card_style: Backing = "edge_band"
    card_motion: Literal["none", "rise", "slam", "stagger"] = "rise"
    card_size: float | None = Field(default=None, ge=0.03, le=0.2)  # share of the short side; 0.085 for a hook and 0.07 for the others when left out
    enter: Literal["cut", "punch", "dip", "impact_shake", "whip_zoom", "spotlight_focus"] = "cut"
    transition: Transition | None = None  # instead of enter. dissolve and slide ask the shot before for a longer clip
    estimate_s: float | None = Field(default=None, gt=0)
    characters: tuple[str, ...] = ()
    product: str | None = None
    cadence: Literal[1, 2, 3] = 1
    keyframe_engine: str = ""
    lipsync: LipSyncSpec | None = None
    matte: bool | None = None
    card_layer: Literal["top", "behind_subject"] = "top"
    camera_spec: CameraGrammar | None = None
    continuity_from_prev: bool = False
    keep_native_audio: bool = False
    retake: RetakeSpec | None = None
    speed_ramp: SpeedRampSpec | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({
        "stock_query", "transition", "card_size", "fetch", "characters", "product", "cadence", "keyframe_engine",
        "lipsync", "matte", "card_layer", "camera_spec", "continuity_from_prev", "keep_native_audio", "retake", "speed_ramp",
    })

    @model_validator(mode="after")
    def _engine(self):
        known(self.engine, "auto", SOURCE)
        if self.keyframe_engine:
            known(self.keyframe_engine)
        if self.engine == SOURCE and not (self.source or self.stock_query or self.fetch):
            raise ValueError("engine source needs a source file, a stock_query or fetch")
        if self.stock_query and (self.source or self.engine not in ("auto", SOURCE)):
            raise ValueError("stock_query finds the clip, so source and another engine do not apply")
        if self.fetch and (self.source or self.stock_query or self.engine not in ("auto", SOURCE)):
            raise ValueError("fetch delivers the clip, so source, stock_query and another engine do not apply")
        if any(x and x.in_s for x in (self.start, self.end)):
            raise ValueError("in_s is for clips, not for keyframes")
        if self.transition and self.enter != "cut":
            raise ValueError("give enter or transition, not both")
        if self.continuity_from_prev and self.start:
            raise ValueError("give start or continuity_from_prev, not both")
        return self

    def asset_ids(self) -> dict[str, str]:
        """Names of the assets of this shot in provenance.json."""
        out = {"clip": self.source and self.source.asset_id or self.id, "start": self.start and self.start.asset_id or f"{self.id}-start",
               "end": self.end and self.end.asset_id or f"{self.id}-end", "keyframe": f"{self.id}-keyframe", "model": f"{self.id}-model"}
        if self.continuity_from_prev:
            out["prev_last"] = f"{self.id}-prev-last"
        if self.matte or self.card_layer == "behind_subject":
            out["matte"] = f"{self.id}-matte"
        if self.lipsync:
            out["lipsync"] = f"{self.id}-lipsync"
            if self.lipsync.face_ref:
                out["lipsync_face"] = self.lipsync.face_ref.asset_id or f"{self.id}-face"
            if self.lipsync.audio_source:
                out["lipsync_audio"] = self.lipsync.audio_source.asset_id or f"{self.id}-lipsync-audio"
        if self.retake is not None:
            out["retake_source"] = self.retake.source_clip.asset_id or f"{self.id}-retake-source"
        return out


class Brief(Quiet, Versioned):
    id: str = Field(pattern=SAFE_ID)
    meta: Meta
    width: int = Field(default=1080, ge=16, multiple_of=2)
    height: int = Field(default=1920, ge=16, multiple_of=2)
    fps: int = Field(default=24, ge=1, le=60)
    seed: int = Field(default=1, ge=0, le=2**32 - 100)
    scene: str = "One continuous look: same light, same palette"
    hooks: tuple[BriefShot, ...] = Field(min_length=1, max_length=2)  # ways to open the film: A, and B for a test
    shots: tuple[BriefShot, ...] = Field(min_length=1)
    audio: SourceRef | None = None  # a finished mix as long as the film; without it a placeholder score is synthesized
    audio_loop: bool = False        # background music only: repeat it and cut it at the end
    suite: str = "general_creative"  # preset or YAML path
    budget_credits: int = Field(default=0, ge=0)
    platforms: tuple[str, ...] = ("all",)
    intended_use: IntendedUse = "commercial"  # commercial films are not published while the rights of any asset are unknown
    assets: tuple[Rights, ...] = ()  # what you declare about clips, keyframes and sound
    voiceover: Voiceover | None = None  # narration; audio, or the placeholder score, then becomes the music under it
    look: Look | None = None  # colour table and grain of the whole film
    characters: tuple[Character, ...] = ()
    chapters: tuple[Chapter, ...] = ()
    style: str = ""
    safe_area: SafeArea = SafeArea()
    products: tuple[Product, ...] = ()
    foley: tuple[ShotFoley, ...] = ()
    brand: BrandOverlay | None = None
    music: MusicSpec | None = None
    enhance: EnhanceSpec | None = None
    broll_dir: Path | None = None
    auto_beatsync: bool = False
    split_stream: SplitStreamSpec | None = None
    NEW: ClassVar[frozenset[str]] = frozenset({
        "voiceover", "look", "characters", "chapters", "style", "safe_area", "products", "foley", "brand",
        "music", "enhance", "broll_dir", "auto_beatsync", "split_stream",
    })

    @model_validator(mode="after")
    def _check(self):
        if self.style:
            get_style(self.style)
        lengths = {round(h.seconds * self.fps) for h in self.hooks}
        if len(lengths) != 1:
            raise ValueError("both hooks need the same length, or the A/B test compares two things at once")
        for s in (*self.hooks, *self.shots):
            if s.transition and s.transition.frames > max(1, round(s.seconds * self.fps)):
                raise ValueError(f"the {s.transition.kind} into {s.picture!r} is longer than the shot")
        if any(h.transition and h.transition.handle for h in self.hooks):
            raise ValueError("a hook opens the film, so there is nothing to dissolve or slide from")
        if any(h.continuity_from_prev for h in self.hooks):
            raise ValueError("a hook opens the film, so continuity_from_prev does not apply")
        pick(list(self.platforms))
        if self.audio and self.audio.in_s:
            raise ValueError("in_s is for clips, not for the mix")
        char_ids = [c.id for c in self.characters]
        if len(set(char_ids)) != len(char_ids):
            raise ValueError("duplicate character id")
        for c in self.characters:
            if any(x and x.in_s for x in (c.reference_image, c.style_anchor)):
                raise ValueError(f"character {c.id}: in_s is for clips, not for reference images")
        char_set = set(char_ids)
        prod_ids = [p.id for p in self.products]
        if len(set(prod_ids)) != len(prod_ids):
            raise ValueError("duplicate product id")
        prod_set = set(prod_ids)
        used = {s.id for s in (*self.hooks, *self.shots) if s.id}

        def named(shot: BriefShot, name: str) -> BriefShot:
            if shot.id:
                return shot
            free = next(x for x in itertools.chain((name,), (f"{name}-{i}" for i in range(2, 10**6))) if x not in used)
            used.add(free)
            return shot.model_copy(update={"id": free})

        object.__setattr__(self, "hooks", tuple(named(h, f"hook-{x}") for h, x in zip(self.hooks, "ab")))
        object.__setattr__(self, "shots", tuple(named(s, f"shot-{i:02d}") for i, s in enumerate(self.shots, 2)))
        shots = (*self.hooks, *self.shots)
        shot_ids = {s.id for s in shots}
        if len(shot_ids) != len(shots):
            raise ValueError("duplicate shot id")
        for s in shots:
            if bad := set(s.characters) - char_set:
                raise ValueError(f"{s.id}: unknown characters {sorted(bad)}")
            if s.product is not None and s.product not in prod_set:
                raise ValueError(f"{s.id}: unknown product {s.product}")
        if bad := {f.shot_id for f in self.foley if f.shot_id} - shot_ids:
            raise ValueError(f"foley names unknown shots {sorted(bad)}")
        total_s = sum(max(1, round(s.seconds * self.fps)) for s in (self.hooks[0], *self.shots)) / self.fps
        prev_start, prev_end = -1.0, -1.0
        for ch in self.chapters:
            if ch.start_s <= prev_start:
                raise ValueError(f"chapter {ch.title!r} start_s {ch.start_s} must strictly increase")
            if ch.start_s >= total_s:
                raise ValueError(f"chapter {ch.title!r} start_s {ch.start_s} is outside the film ({total_s:.3f} s)")
            if ch.end_s is not None and ch.end_s > total_s + 1e-6:
                raise ValueError(f"chapter {ch.title!r} end_s {ch.end_s} exceeds film duration ({total_s:.3f} s)")
            if prev_end >= 0 and ch.start_s < prev_end - 1e-6:
                raise ValueError(f"chapter {ch.title!r} overlaps previous chapter")
            prev_start = ch.start_s
            prev_end = ch.end_s if ch.end_s is not None else -1.0
        voices = self.voiceover.segments if self.voiceover else ()
        if bad := {v.shot_id for v in voices if v.shot_id} - shot_ids:
            raise ValueError(f"voiceover names unknown shots {sorted(bad)}")
        char_assets = {aid for c in self.characters for aid in c.asset_ids().values()}
        foley_assets = {f.source.asset_id or f"foley-{i}" for i, f in enumerate(self.foley) if f.source}
        music_assets = {self.music.source.asset_id or "music"} if (self.music and self.music.source) else ({"music"} if self.music else set())
        enhance_assets = (
            ({f"enhance-{self.enhance.upscale_provider}"} if self.enhance.upscale_provider != "none" else set())
            | ({f"enhance-{self.enhance.vfi_provider}"} if self.enhance.vfi_provider != "none" else set())
            | {f"{s.id}-enhance" for s in shots}
            | {"enhance-upscale", "enhance-vfi"}
        ) if self.enhance else set()
        broll_assets: set[str] = set()
        if self.broll_dir is not None and self.broll_dir.is_dir():
            for p in self.broll_dir.iterdir():
                if p.is_file():
                    base_aid = _broll_asset_id(p)
                    broll_assets.add(base_aid)
                    broll_assets.add(f"{base_aid[:55]}-{sha256_file(p)[:8]}")
        split_assets = {"split-stream"} if self.split_stream is not None else set()
        names = [a.asset_id for a in self.assets]
        known_assets = (
            {x for s in shots for x in s.asset_ids().values()}
            | {self.audio_id}
            | {v.asset_id for v in voices}
            | char_assets | foley_assets | music_assets | enhance_assets | broll_assets | split_assets
        )
        if bad := set(names) - known_assets:
            raise ValueError(f"assets describes {sorted(bad)}, but nothing in the brief has that id")
        if len(set(names)) != len(names):
            raise ValueError("duplicate asset_id")
        return self

    @property
    def audio_id(self) -> str:
        return self.audio and self.audio.asset_id or "audio"


def from_demo(style: str = "") -> Brief:
    """The offline demo brief, optionally styled with a StylePack (native/asset-driven/animatic CPU preview)."""
    if not style:
        return Brief.model_validate_json(DEMO.read_bytes())
    pack = get_style(style)
    base = json.loads(DEMO.read_text(encoding="utf-8"))
    base["id"] = f"demo-{pack.id}"
    base["style"] = pack.id
    base["suite"] = pack.suite
    base["safe_area"] = safe_area_for_aspect(base["width"], base["height"]).model_dump()
    base["foley"] = [{"kind": pack.default_sfx, "at_s": 0.2, "seconds": 0.45}]

    poses = ("point_board", "wave", "think", "jump")
    speedlines = ("radial", "diagonal", "radial", "diagonal")
    kb_motions = (pack.canvas2d_params.get("motion", "push_in"), "pan_lr", "pull_out", "specular_sweep")
    cam_moves = ("dolly_in", "pan_right", "tilt_up", "crane")
    mg_variants = (pack.canvas2d_params.get("variant", "title_split"), "gauge", "checklist", "packshot")

    def styled_shot(shot: dict[str, Any], idx: int) -> dict[str, Any]:
        params = dict(pack.canvas2d_params)
        mode = params.get("mode", pack.canvas2d_mode)
        if mode == "stick_figure":
            params["pose"] = poses[idx % len(poses)]
        elif mode == "manga_motion":
            params["speedlines"] = speedlines[idx % len(speedlines)]
        elif mode == "ken_burns_25d":
            params["motion"] = kb_motions[idx % len(kb_motions)]
        elif mode == "flat_infographic":
            if params.get("variant") == "storyboard_animatic":
                params["camera_move"] = cam_moves[idx % len(cam_moves)]
            else:
                params["variant"] = mg_variants[idx % len(mg_variants)]
            if shot.get("card"):
                params["title"] = shot["card"]
        return shot | {"engine": "canvas2d", "params": params, "camera": pack.camera, "cadence": pack.cadence}

    base["hooks"] = [styled_shot(h, 0) for h in base["hooks"]]
    base["shots"] = [styled_shot(s, i) for i, s in enumerate(base["shots"], 1)]
    return Brief.model_validate(base)


def from_template(title: str, seed: int = 1) -> Brief:
    """The sample storyboard with your title. It does not know your subject: pictures and body cards are fixed sample material."""
    base = json.loads(DEMO.read_text(encoding="utf-8"))
    base |= {"id": f"template-{hashlib.sha256(title.encode()).hexdigest()[:8]}", "seed": seed, "width": 1080, "height": 1920,
             "meta": {"title": title, "description": "", "tags": ["motiongraphics"], "cover_s": 1.0, "made_with_ai": False}}
    base["hooks"][0]["card"], base["hooks"][1]["card"] = title, f"{title}?"
    for shot, card in zip(base["shots"], ("Look at the pattern", "Follow the movement", "Now see it again")):
        shot["card"] = card
    return Brief.model_validate(base)


def from_llm(title: str) -> Brief:
    """Same, but a local model drafts the picture and cause texts of brief.json for you to work on. The film still shows the sample effects."""
    from reelforge.backends.local_llm_router import LocalLLMRouter
    brief = from_template(title)
    drafts, _ = LocalLLMRouter().draft_shots(title, len(brief.shots))
    return brief.model_copy(update={"shots": tuple(s.model_copy(update={"picture": d.picture, "cause": d.cause}) for s, d in zip(brief.shots, drafts))})


class Autopilot:
    def __init__(self, brief: Brief, out, *, ab: bool = False, submit: bool = False, approve_publish: bool = False, variant: Literal["A", "B"] = "A",
                 force_republish: bool = False, draft: bool = False, encoder: str | None = None, paid: dict[str, Any] | None = None,
                 prefer_ai: bool = False, confirm_rights: bool = False):
        """ab: make both films. variant: the film that is made when ab is off, and the one that goes into the package.
        draft: stop after small films without gates. encoder: of assemble(); libx264, or auto for a draft. paid: limits for engines that cost dollars."""
        if draft and approve_publish:
            raise ValueError("a draft is never published")
        if (ab or variant == "B") and len(brief.hooks) < 2:
            raise ValueError("this needs two hooks in the brief")
        self.b, self.out, self.submit, self.approve, self.variant, self.force = brief, Path(out), submit, approve_publish, variant, force_republish
        self.draft, self.encoder, self.paid = draft, encoder or ("auto" if draft else hardware.SOFTWARE), paid or {}
        self.prefer_ai, self.confirm_rights = bool(prefer_ai), bool(confirm_rights)
        self.variants = "AB" if ab else variant
        self.hooks = {v: brief.hooks["AB".index(v)] for v in self.variants}
        self.shots = {s.id: s for s in (*self.hooks.values(), *brief.shots)}
        self.characters = {c.id: c for c in brief.characters}
        self.products = {p.id: p for p in brief.products}
        self.style_pack = get_style(brief.style) if brief.style else None
        self.effective_look: Look | None = brief.look
        self.effective_safe_area: SafeArea = brief.safe_area
        self.audio_mood: str = "neutral"
        self.render_fidelity: str = ""
        if self.style_pack is not None:
            if brief.look is None and (self.style_pack.lut is not None or self.style_pack.grain > 0 or self.style_pack.letterbox != "none"):
                self.effective_look = Look(lut=self.style_pack.lut, grain=self.style_pack.grain, letterbox=self.style_pack.letterbox)
            if brief.safe_area == SafeArea():
                self.effective_safe_area = safe_area_for_aspect(brief.width, brief.height)
            self.audio_mood = self.style_pack.audio_mood
            self.render_fidelity = self.style_pack.honesty_tier
        self.suite = declarative_eval.load_suite(brief.suite)
        self.stages: list[Stage] = []
        self.engine: dict[str, str] = {}
        self.jobs: dict[str, JobSpec] = {}
        self.keyframe_jobs: dict[str, tuple[str, JobSpec]] = {}  # shot_id -> (kf_engine, T2I JobSpec)
        self.pending_keyframes: set[str] = set()
        self.continuity_prev: dict[str, str] = {}  # shot_id -> immediate predecessor shot_id
        self.variant_shot_key: dict[tuple[str, str], str] = {}  # (variant, shot_id) -> render slot key
        self.pending_continuity: set[str] = set()
        self.effective_starts: dict[str, list[int]] = {}  # variant -> post-broll cut starts
        self._input_brief_sha256: str = self.brief_sha256()
        self.enhanced_media: dict[str, Path] = {}
        self.enhance_receipts: dict[str, dict[str, Any]] = {}
        self.lipsync_media: dict[str, Path] = {}
        self.lipsync_receipts: dict[str, dict[str, Any]] = {}
        self.music_beats: Any = None
        self.music_bed_path: Path | None = None
        self.music_receipt: dict[str, Any] | None = None
        self.stem_receipt: dict[str, Any] | None = None
        self.broll_used: dict[str, list[dict[str, Any]]] = {}
        self.handles: dict[str, int] = {}  # frames that a clip needs behind its cut, for the dissolve or slide of the next shot
        self.twin: dict[str, str] = {}   # hook B when it shows the same picture as hook A: rendered and paid for once
        self.media: dict[str, Path] = {}  # shot: the clip that goes into the film
        self.sources = {k: s.source for k, s in self.shots.items() if s.source}  # finished clips; route() adds the stock footage
        self.stock: dict[str, stock.Clip] = {}
        self.voices = {s.id: s for s in brief.voiceover.segments} if brief.voiceover else {}
        self.card_ends: dict[str, dict[str, float]] = {}  # variant -> {segment_id: card_end_s}
        if bad := set(self.paid.get("force_resend", ())) - self.shots.keys():
            raise ValueError(f"--force-resend names unknown shots {sorted(bad)}")

    def _shot_key(self, variant: str, shot_id: str) -> str:
        return self.variant_shot_key.get((variant, shot_id), shot_id)

    def _build_series(self, engines: dict[str, str] | None = None) -> SeriesBible:
        def chosen_backend(shot_id: str, variant: str = "") -> str:
            rk = self._shot_key(variant, shot_id) if variant else shot_id
            if engines and rk in engines:
                return engines[rk]
            s = self.shots[rk]
            if s.engine != "auto":
                return s.engine
            if s.source or s.stock_query or s.fetch:
                return SOURCE
            return ENGINES[s.kind][0] if ENGINES[s.kind] else "procedural"

        def episode(v: str) -> EpisodeSpec:
            shots = [
                ShotSpec(
                    id=t.id,
                    first=t.first,
                    last=t.last,
                    backend=chosen_backend(t.id, v),
                    scene="main",
                    picture=self.shots[t.id].picture,
                    cause=self.shots[t.id].cause,
                    characters=self.shots[t.id].characters,
                    product=self.shots[t.id].product,
                    card=self.shots[t.id].card,
                )
                for t in self.timing[v].shots
            ]
            return EpisodeSpec(id=f"film-{v.lower()}", title=self.b.meta.title, description=self.b.meta.description, total_frames=self.total, shots=tuple(shots))

        return SeriesBible(
            title=self.b.meta.title,
            fps=self.b.fps,
            characters=self.b.characters,
            products=self.b.products,
            scenes={"main": self.b.scene},
            episodes=tuple(episode(v) for v in self.variants),
        )

    def _prompt(self, k: str) -> str:
        s = self.shots[k]
        parts = [f"{s.picture}. Motion: {s.cause}. {self.b.scene}"]
        if s.camera_spec is not None:
            parts.append(f"Camera: {compile_camera_prompt(s.camera_spec)}.")
        for cid in s.characters:
            if ch := self.characters.get(cid):
                parts.append(f"{ch.name}: {ch.look}.")
        if s.product and (prod := self.products.get(s.product)):
            parts.append(f"Product: {prod.name}.")
        return " ".join(parts)

    # ---------- 0 ----------
    def resolve(self) -> dict:
        beatsync_row: dict[str, Any] | None = None
        if self.b.auto_beatsync:
            beat_src: Path | None = None
            if self.b.audio and self.b.audio.path.is_file():
                beat_src = self.b.audio.path
            elif self.b.music and self.b.music.source and self.b.music.source.path.is_file():
                beat_src = self.b.music.source.path
            if beat_src is not None:
                from reelforge.clip import beatsync
                try:
                    found = beatsync.find_beats(beat_src)
                    snapped, cut_changes = beatsync.snap_brief(self.b.model_dump(mode="json"), found.beats)
                    self.b = Brief.model_validate(snapped)
                    self.hooks = {v: self.b.hooks["AB".index(v)] for v in self.variants}
                    self.shots = {s.id: s for s in (*self.hooks.values(), *self.b.shots)}
                    self.sources = {k: s.source for k, s in self.shots.items() if s.source}
                    self.music_beats = found
                    if not self.approve and (self.out / "brief.json").is_file():
                        atomic_write_json(self.out / "brief.json", self.b.model_dump(mode="json"))
                    beatsync_row = {
                        "applied": True,
                        "source": beat_src.name,
                        "bpm": found.bpm,
                        "beats": len(found.beats),
                        "confidence": found.confidence,
                        "cuts": cut_changes,
                        "input_brief_sha256": self._input_brief_sha256,
                    }
                except (ValueError, RuntimeError) as e:
                    beatsync_row = {"applied": False, "source": beat_src.name, "reason": str(e)}
        self.timing = resolve_timing(self.b, self.variants)
        self.frames = {s.id: s.frames for t in self.timing.values() for s in t.shots}
        self.total = next(iter(self.timing.values())).total_frames  # hooks have the same length, so all variants do
        primary_v = self.variant if self.variant in self.timing else self.variants[0]
        ordered = [st.id for st in self.timing[primary_v].shots]
        self.continuity_prev = {
            ordered[i]: ordered[i - 1]
            for i in range(1, len(ordered))
            if self.shots[ordered[i]].continuity_from_prev and self.shots[ordered[i]].start is None
        }
        self.variant_shot_key = {}
        decl_map = {a.asset_id: a.model_dump(mode="json") for a in self.b.assets}
        hook_p = self.hooks[primary_v]
        hook_p_sig = (
            hook_p.model_dump(mode="json", exclude={"id", "estimate_s", "card", "card_position", "card_style", "card_motion", "card_size", "card_layer"}),
            {k: decl_map.get(v) for k, v in hook_p.asset_ids().items()},
        )
        for v in self.variants:
            if v == primary_v:
                continue
            hook_v = self.hooks[v]
            hook_v_sig = (
                hook_v.model_dump(mode="json", exclude={"id", "estimate_s", "card", "card_position", "card_style", "card_motion", "card_size", "card_layer"}),
                {k: decl_map.get(val) for k, val in hook_v.asset_ids().items()},
            )
            if hook_v_sig == hook_p_sig:
                continue
            ord_v = [st.id for st in self.timing[v].shots]
            diverged = True
            prev_k = ord_v[0]
            for sid in ord_v[1:]:
                s_orig = self.shots[sid]
                if s_orig.continuity_from_prev and s_orig.start is None and diverged:
                    vk = f"{sid}__v{v}"
                    self.shots[vk] = s_orig.model_copy(update={"id": vk})
                    self.frames[vk] = self.frames[sid]
                    if sid in self.sources:
                        self.sources[vk] = self.sources[sid]
                    self.variant_shot_key[(v, sid)] = vk
                    self.continuity_prev[vk] = prev_k
                    prev_k = vk
                else:
                    diverged = False
                    prev_k = sid
        # a dissolve or slide shows the shot before for longer; only those shots get a longer clip
        after = {
            self._shot_key(v, a.id): self.shots[self._shot_key(v, b.id)].transition
            for v, t in self.timing.items()
            for a, b in zip(t.shots, t.shots[1:])
        }
        self.handles = {k: t.handle for k, t in after.items() if t and t.handle}
        self.series = self._build_series()
        row = {"status": Status.PASS, "fps": self.b.fps, "frames": self.total, "variants": {v: {s.id: [s.first, s.last] for s in t.shots} for v, t in self.timing.items()}}
        if beatsync_row is not None:
            row["beatsync"] = beatsync_row
        if self.style_pack is not None:
            row |= {"style": self.style_pack.id, "render_fidelity": self.render_fidelity}
        if any(t.voice for t in self.timing.values()):
            try:
                row |= {"voice": self.speak()}
            except BackendError as e:
                return row | {"status": Status.FAIL, "error_code": ErrorCode.ENGINE_UNAVAILABLE, "detail": str(e)}
        return row

    def need(self, k: str) -> int:
        """Length of the clip of a shot."""
        return self.frames[k] + self.handles.get(k, 0)

    def speak(self) -> dict:
        """Narration, its words and subtitle files for every film. Done first: a text that is too long shows before a shot is rendered or paid for."""
        rooms = {x.id: x for t in self.timing.values() for x in t.voice}
        eff_voices = {k: resolve_segment_voice(self.voices[k], self.characters) for k in rooms}
        bad = []
        for k in rooms:
            s = self.voices[k]
            try:
                bad += [f"{k}: {e}" for e in provider(s).errors(eff_voices[k], s.speed)]
            except BackendError as e:
                bad.append(f"{k}: {e}")
        if bad:
            raise BackendError("; ".join(bad))
        # shortcut: one after the other, and kokoro loads its model for each; batch them if films get dozens of segments
        try:
            clips = {k: synthesize(self.voices[k], self.out / "voice", voice=eff_voices[k]) for k in rooms}
        finally:
            close_engine()  # its memory is free again before anything is rendered
        durs = {k: audio_seconds(clip) for k, clip in clips.items()}
        for v, t in self.timing.items():
            if not t.voice:
                continue
            shot_spans = {st.id: (st.first / self.b.fps, (st.last + 1) / self.b.fps) for st in t.shots}
            by_shot: dict[str, list[VoiceTime]] = {}
            explicit: list[VoiceTime] = []
            for x in t.voice:
                s = self.voices[x.id]
                if s.shot_id is not None and s.shot_id in shot_spans:
                    by_shot.setdefault(s.shot_id, []).append(x)
                else:
                    explicit.append(x)
            updated: list[VoiceTime] = []
            c_ends: dict[str, float] = {}
            for x in explicit:
                got, room = durs[x.id], x.end_s - x.start_s
                if got > room + Encoder.AUDIO_TOLERANCE_S:
                    raise AudioDurationMismatchError(f"narration {x.id} lasts {got:.2f} s and has {room:.2f} s; shorten the text, raise speed, or give it more time")
                updated.append(x)
                c_ends[x.id] = x.end_s
            for shot_id, group in by_shot.items():
                shot_a, shot_b = shot_spans[shot_id]
                if len(group) == 1:
                    x = group[0]
                    got, room = durs[x.id], x.end_s - x.start_s
                    if got > room + Encoder.AUDIO_TOLERANCE_S:
                        raise AudioDurationMismatchError(f"narration {x.id} lasts {got:.2f} s and has {room:.2f} s; shorten the text, raise speed, or give it more time")
                    updated.append(x)
                    c_ends[x.id] = x.end_s
                else:
                    segs = [self.voices[x.id] for x in group]
                    win_a = min(x.start_s for x in group)
                    win_b = max(x.end_s for x in group)
                    packed = pack_shot_segments(segs, {seg.id: durs[seg.id] for seg in segs}, win_a, win_b, self.b.fps)
                    for seg, p in zip(segs, packed):
                        updated.append(VoiceTime(id=seg.id, start_s=p.audio_start_s, end_s=p.audio_end_s))
                        c_ends[seg.id] = p.card_end_s
            updated.sort(key=lambda x: x.start_s)
            self.timing[v] = t.model_copy(update={"voice": tuple(updated)})
            self.card_ends[v] = c_ends
        timer = Timer(self.b.voiceover)
        try:
            timed = {k: timer.words(self.voices[k], clip) for k, clip in clips.items()}
        finally:
            timer.close()
        for v, t in self.timing.items():
            if t.voice:
                track([(x.start_s, clips[x.id]) for x in t.voice], self.total / self.b.fps, self.out / f"voiceover_{v}.wav")
                self.write_words(v, timed)
        return {k: {"provider": provider(self.voices[k]).name, "timing_source": source, **({"note": why} if why else {})} for k, (_, source, why) in timed.items()}

    def words(self, variant: str) -> Path:
        return self.out / f"words_{variant}.json"

    def write_words(self, v: str, timed: dict) -> None:
        moved = []
        for x in self.timing[v].voice:
            speaker = self.voices[x.id].speaker
            for w in timed[x.id][0]:
                a, b = x.start_s + w.start_s, min(x.start_s + w.end_s, x.end_s)
                if a < b:  # else inside the tolerance behind the end of its room
                    upd: dict[str, Any] = {"start_s": round(a, 4), "end_s": round(b, 4)}
                    if speaker and not w.speaker:
                        upd["speaker"] = speaker
                    moved.append(w.model_copy(update=upd))
        sources = {timed[x.id][1] for x in self.timing[v].voice}
        new = Words(timing_source=sources.pop() if len(sources) == 1 else "script_estimated", words=tuple(moved))  # the weaker claim for a mixed film
        if self.words(v).is_file():
            old = Words.model_validate_json(self.words(v).read_bytes())
            if old.timing_source == "manual":  # somebody corrected the times
                if [(w.word.strip(), w.segment_id) for w in old.words] != [(w.word.strip(), w.segment_id) for w in new.words]:
                    raise ValueError(f"{self.words(v).name} is marked manual and does not fit the script any more; correct it or delete it")
                new = old
        atomic_write_json(self.words(v), new.model_dump(mode="json"))
        look = self.b.voiceover.captions
        subtitles.write(
            new, self.out, f"subtitles_{v}", self.b.width, self.b.height, safe_area=self.effective_safe_area,
            **(look.model_dump(include={"color", "highlight_color", "size", "position", "speaker_colors", "keywords", "keyword_color", "max_words_per_cue"}) if look else {}),
        )

    def keyframe_path(self, k: str) -> Path:
        """Rendered or delivered T2I keyframe PNG for a 2-stage keyframe_engine shot."""
        return self.out / "clips" / f"{self.twin.get(k, k)}-keyframe.png"

    def keyframe_mark(self, k: str) -> dict:
        return _read_json(self.out / "clips" / f"{self.twin.get(k, k)}-keyframe.done.json")

    def keyframe_job(self, k: str) -> JobSpec:
        """Build the Stage 3a T2I keyframe JobSpec for a shot with keyframe_engine."""
        s = self.shots[k]
        kf_eng = s.keyframe_engine
        kf_params = dict(s.params.get("keyframe_params", {})) if isinstance(s.params.get("keyframe_params"), dict) else {}
        char_refs = tuple(ref for cid in s.characters if (ch := self.characters.get(cid)) for ref in (ch.reference_image, ch.style_anchor) if ref)
        refs = {"refs": char_refs} if char_refs else {}
        nat_w, nat_h = native_size(kf_eng, "image", kf_params, self.b.width, self.b.height)
        orig_k = k.split("__v", 1)[0]
        place = next((i for i, x in enumerate(self.b.shots, 1) if x.id == orig_k), 0)
        size_overrides = {key: s.job[key] for key in ("width", "height") if key in s.job}
        return JobSpec(**{
            "id": f"{k}-keyframe",
            "project": self.b.id,
            "kind": "image",
            "prompt": self._prompt(k),
            "width": nat_w,
            "height": nat_h,
            "fps": self.b.fps,
            "num_frames": 1,
            "seed": self.b.seed + place,
            "params": kf_params,
            **refs,
            **size_overrides,
        })

    def job(self, k: str, engine: str) -> JobSpec:
        """The job of a shot as this engine can deliver it. Its clip is cut and converted to the film afterwards."""
        s = self.shots[k]
        end_p = s.end.path if s.end else None
        start_p = s.start.path if s.start else (
            self.out / "clips" / f"{k}-keyframe.png" if s.keyframe_engine else (
                self.out / "clips" / f"{k}-prev-last.png" if k in self.continuity_prev else None
            )
        )
        if start_p is None:
            frames = {}
        elif start_p.is_file():
            frames = {"frames": StartEndFrameSpec.lock(start_p, end_p)}
        else:
            frames = {"frames": StartEndFrameSpec(start=start_p, start_sha256="0" * 64, end=end_p, end_sha256=sha256_file(end_p) if end_p else None)}
        char_refs = tuple(ref for cid in s.characters if (ch := self.characters.get(cid)) for ref in (ch.reference_image, ch.style_anchor) if ref)
        refs = {"refs": char_refs} if char_refs else {}
        count, fps = native(engine, s.kind, s.params, self.need(k), self.b.fps)
        nat_w, nat_h = native_size(engine, s.kind, s.params, self.b.width, self.b.height)
        orig_k = k.split("__v", 1)[0]
        place = next((i for i, x in enumerate(self.b.shots, 1) if x.id == orig_k), 0)  # all hooks share one seed
        i2v_params: dict[str, Any] = {pk: pv for pk, pv in s.params.items() if pk != "keyframe_params"} if s.keyframe_engine else dict(s.params)
        if s.camera_spec is not None:
            if engine == "canvas2d":
                i2v_params = camera_to_canvas2d(s.camera_spec, i2v_params)
            elif engine == "threejs":
                i2v_params = camera_to_threejs(s.camera_spec, i2v_params)
            elif engine == "comfy_remote" and not i2v_params.get("camera_prompt"):
                i2v_params = {**i2v_params, "camera_prompt": compile_camera_prompt(s.camera_spec)}
        if engine == "canvas2d" and (s.matte or s.card_layer == "behind_subject"):
            i2v_params = {**i2v_params, "emit_matte": True}
        if engine not in ("procedural", "canvas2d", "threejs", "manim"):
            if s.keep_native_audio:
                i2v_params = {**i2v_params, "keep_native_audio": True}
            if s.retake is not None:
                i2v_params = {
                    **i2v_params,
                    "retake": {
                        "source_clip": s.retake.source_clip.path.name,
                        "source_sha256": sha256_file(s.retake.source_clip.path) if s.retake.source_clip.path.is_file() else "",
                        "start_s": s.retake.start_s,
                        "end_s": s.retake.end_s,
                        "prompt": s.retake.prompt,
                        "reseed": s.retake.reseed,
                    },
                }
        return JobSpec(**{"id": k, "project": self.b.id, "kind": s.kind, "prompt": self._prompt(k), "width": nat_w,
                          "height": nat_h, "fps": fps, "num_frames": count, "seed": self.b.seed + place, "params": i2v_params, **frames, **refs, **s.job})

    def find_stock(self) -> None:
        """Clips for the shots with a stock_query, none of them twice in a film, and those of source plugins. Both hooks share one when they ask for the same."""
        for k, s in self.shots.items():
            if not (s.stock_query or s.fetch):
                continue
            a = self.hooks.get("A")
            if a and a.id in self.stock and s is self.hooks.get("B") and (s.stock_query, s.fetch) == (a.stock_query, a.fetch):
                self.stock[k] = self.stock[a.id]
            elif s.fetch:
                self.stock[k] = fetch(s.fetch)
            else:
                self.stock[k] = stock.fetch(s.stock_query, self.need(k) / self.b.fps, self.b.width, self.b.height,
                                            used={c.rights.get("source_url", "") for c in self.stock.values()})
            self.sources[k] = self.stock[k].source

    def _live_video_engine(self) -> str | None:
        """First immediately executable video backend (excludes offline Colab when ready() is None and respects --no-local-gpu)."""
        for name in LIVE_VIDEO_ENGINES:
            if local_gpu_disabled() and uses_local_gpu(name):
                continue
            if ready(name) is True:
                return name
        return None

    def _live_t2i_engine(self, video_engine: str) -> str | None:
        if video_engine in LIVE_T2I_ENGINES and not (local_gpu_disabled() and uses_local_gpu(video_engine)) and ready(video_engine) is True:
            return video_engine
        for name in LIVE_T2I_ENGINES:
            if local_gpu_disabled() and uses_local_gpu(name):
                continue
            if ready(name) is True:
                return name
        return None

    def _resolve_style_shot(self, k: str, s: BriefShot) -> BriefShot:
        """Apply hardware-aware StylePack routing for engine='auto' without trapping offline CPU runs in Colab WAITING."""
        pack = self.style_pack
        if pack is None or s.engine != "auto" or s.source or s.stock_query or s.fetch:
            return s
        live_vid = self._live_video_engine() if self.submit else None
        fallback_params = s.params if ("mode" in s.params) else dict(pack.canvas2d_params)
        if pack.ai_upgrade == "hybrid_3d":
            has_glb = bool(s.params.get("model_glb") or (isinstance(s.params.get("subject"), dict) and s.params["subject"].get("glb")))
            if (has_glb or s.kind == "scene3d") and ready("blender_local") is True:
                return s.model_copy(update={"kind": "scene3d", "engine": "blender_local"})
            threejs_ok = (self.b.width, self.b.height) in ((1080, 1920), (1920, 1080), (1080, 1080))
            if not memory.low() and threejs_ok and ready("threejs") is True:
                return s.model_copy(update={"kind": "fx", "engine": "threejs"})
            if live_vid is not None:
                kf = self._live_t2i_engine(live_vid) or ""
                self.render_fidelity = "native_ai_i2v"
                return s.model_copy(update={"kind": "video", "engine": live_vid, "keyframe_engine": s.keyframe_engine or kf})
            self.render_fidelity = "animatic_preview"
            return s.model_copy(update={"kind": "fx", "engine": pack.preview_fallback, "params": fallback_params})
        should_upgrade = (pack.ai_upgrade == "auto_i2v") or (pack.ai_upgrade == "never" and self.prefer_ai)
        if should_upgrade and live_vid is not None:
            kf = "" if (s.start is not None or s.continuity_from_prev) else (self._live_t2i_engine(live_vid) or "")
            self.render_fidelity = "native_ai_i2v"
            return s.model_copy(update={"kind": "video", "engine": live_vid, "keyframe_engine": s.keyframe_engine or kf})
        if s.kind == "video" and not self.submit:
            return s.model_copy(update={"kind": "fx", "engine": pack.preview_fallback, "params": fallback_params})
        if s.kind == "fx":
            return s.model_copy(update={"engine": pack.preview_fallback, "params": fallback_params})
        return s

    def route(self) -> dict:
        """First engine of the list for this kind of shot that accepts the job and is not known to be missing here."""
        try:
            self.find_stock()
        except stock.StockError as e:
            return {"status": Status.FAIL, "error_code": ErrorCode.STOCK_UNAVAILABLE, "detail": str(e)}
        except SourceError as e:
            return {"status": Status.FAIL, "error_code": ErrorCode.SOURCE_UNAVAILABLE, "detail": str(e)}
        for ch in self.b.characters:
            if errors := [e for x in (ch.reference_image, ch.style_anchor) if x for e in x.errors()]:
                raise BackendError(f"character {ch.id}: {'; '.join(errors)}")
        if self.b.music and self.b.music.source:
            if errors := self.b.music.source.errors():
                raise BackendError(f"music: {'; '.join(errors)}")
        for k, raw_s in list(self.shots.items()):
            s = self._resolve_style_shot(k, raw_s)
            self.shots[k] = s
            # Biometric Consent Hard Gate: applies equally to commercial AND noncommercial runs for ALL face sources
            if s.lipsync and s.lipsync.enabled:
                if not s.lipsync.consent_recorded:
                    raise BackendError(
                        f"{k}: lipsync requires explicit consent_recorded=True (applies to commercial and noncommercial)"
                    )
                if errors := [e for x in (s.lipsync.face_ref, s.lipsync.audio_source) if x for e in x.errors()]:
                    raise BackendError(f"{k}-lipsync: {'; '.join(errors)}")
            if errors := [e for x in (self.sources.get(k), s.start, s.end, s.retake.source_clip if s.retake else None) if x for e in x.errors()]:
                raise BackendError(f"{k}: {'; '.join(errors)}")
            if k in self.sources:
                self.engine[k] = SOURCE
                continue
            pending_kf_err = ""
            if s.keyframe_engine and s.start is None:
                if local_gpu_disabled() and uses_local_gpu(s.keyframe_engine):
                    raise BackendError(f"{k}-keyframe: engine {s.keyframe_engine} blocked because local GPU is disabled (--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)")
                kf_job = self.keyframe_job(k)
                if kf_errors := backend(s.keyframe_engine, self.out / "clips").validate(kf_job):
                    raise BackendError(f"{k}-keyframe: {s.keyframe_engine}: {'; '.join(kf_errors)}")
                self.keyframe_jobs[k] = (s.keyframe_engine, kf_job)
                kf_png = self.out / "clips" / f"{k}-keyframe.png"
                if not kf_png.is_file():
                    self.pending_keyframes.add(k)
                    pending_kf_err = f"start frame missing: {kf_png.name}"
            pending_cont_err = ""
            if k in self.continuity_prev and s.start is None and not s.keyframe_engine:
                prev_png = self.out / "clips" / f"{k}-prev-last.png"
                if not prev_png.is_file():
                    self.pending_continuity.add(k)
                    pending_cont_err = f"start frame missing: {prev_png.name}"
            if s.engine != "auto" and local_gpu_disabled() and uses_local_gpu(s.engine):
                raise BackendError(f"{k}: engine {s.engine} blocked because local GPU is disabled (--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)")
            tried = {}
            for name in ENGINES[s.kind] if s.engine == "auto" else (s.engine,):
                if s.engine == "auto" and ready(name) is False:
                    tried[name] = "local GPU disabled" if local_gpu_disabled() and uses_local_gpu(name) else "not installed or not configured"
                    continue
                job = self.job(k, name)
                raw_errors = backend(name, self.out / "clips").validate(job)
                pending_errs = {e for e in (pending_kf_err, pending_cont_err) if e}
                errors = [e for e in raw_errors if e not in pending_errs]
                if not errors:
                    break
                tried[name] = "; ".join(errors)
            else:
                raise BackendError(f"{k}: no engine can render this shot: {tried}")
            self.engine[k] = name
            a, b = self.hooks.get("A"), self.hooks.get("B")
            if a and b and k == b.id and self.engine[a.id] == name and self.jobs.get(a.id) == job.model_copy(update={"id": a.id}) and k not in self.keyframe_jobs:
                self.twin[k] = a.id
            else:
                self.jobs[k] = job
        found = {k: c.rights.get("source_url") or c.provider for k, c in self.stock.items()}
        row = {"status": Status.PASS, "engines": dict(self.engine), **({"stock": found} if found else {})}
        if self.keyframe_jobs:
            row["keyframe_engines"] = {k: eng for k, (eng, _) in self.keyframe_jobs.items()}
        if self.style_pack is not None:
            row |= {"style": self.style_pack.id, "render_fidelity": self.render_fidelity}
        return row

    # ---------- 1 ----------
    def storyboard(self) -> dict:
        self.series = self._build_series(self.engine)
        atomic_write_json(self.out / "storyboard.json", self.series.model_dump(mode="json"))
        row = {"status": Status.PASS, "shots": len(self.b.shots) + 1, "frames": self.total, "hooks": {v: h.card or h.picture for v, h in self.hooks.items()}}
        if len(self.hooks) == 2:
            a, b = self.hooks.values()
            changed = [k for k in BriefShot.model_fields if k not in ("id", "estimate_s") and getattr(a, k) != getattr(b, k)]
            row |= {"hook_differs_in": changed, "note": "" if len(changed) == 1 else "The hooks differ in more than one way, so a test shows which film wins, not why."}
        return row

    # ---------- 2 ----------
    def plan(self) -> dict:
        tasks = [
            Task(
                id=f"{k}-keyframe",
                lane=BACKENDS[kf_eng].lane or kf_eng,
                duration_s=BACKENDS[kf_eng].estimate_s,
                project=k,
                credits=FlowPolicy().cost("image") if kf_eng == "flow" else 0,
            )
            for k, (kf_eng, _) in self.keyframe_jobs.items()
        ]
        def _shot_deps(k: str) -> tuple[str, ...]:
            deps: list[str] = []
            if k in self.keyframe_jobs:
                deps.append(f"{k}-keyframe")
            if prev_id := self.continuity_prev.get(k):
                eff_prev = self.twin.get(prev_id, prev_id)
                if eff_prev in self.jobs:
                    deps.append(eff_prev)
            return tuple(deps)

        tasks += [
            Task(
                id=k,
                lane=BACKENDS[e].lane or e,
                duration_s=self.shots[k].estimate_s or BACKENDS[e].estimate_s,
                project=k,
                deps=_shot_deps(k),
                credits=FlowPolicy().cost(self.shots[k].kind) if e == "flow" else 0,
            )
            for k, e in self.engine.items()
            if k in self.jobs
        ]
        made = tuple(t.id for t in tasks)
        # names with a dot cannot collide with a shot id
        tasks += [Task(id="film.sound", lane="local", duration_s=5), Task(id="film.assembly", lane="local", duration_s=15, deps=(*made, "film.sound")),
                  Task(id="film.gates", lane="local", duration_s=20, deps=("film.assembly",)), Task(id="film.package", lane="local", duration_s=5, deps=("film.gates",))]
        dag = index(tasks)
        cost = sum(t.credits for t in tasks)
        if cost > self.b.budget_credits:
            return {"status": Status.FAIL, "error_code": ErrorCode.BUDGET_EXCEEDED, "detail": f"the plan costs {cost} Flow credits, the budget is {self.b.budget_credits}"}
        slots = schedule(dag, budget=self.b.budget_credits)
        if errors := verify_schedule(dag, slots, budget=self.b.budget_credits):
            return {"status": Status.FAIL, "error_code": ErrorCode.SCHEDULE_INVALID, "detail": "; ".join(errors)}
        cpm = critical_path(dag)
        self.start = {s.id: s.start for s in slots}
        return {"status": Status.PASS, "credits": cost, "budget": self.b.budget_credits, "estimated_s": max(s.end for s in slots),
                "critical_path_s": cpm["makespan_s"], "critical_path": cpm["path"],
                "note": "Durations are planning values, not measurements."}

    # ---------- 3 ----------
    def clip(self, k: str) -> Path:
        """The clip as it was rendered or delivered."""
        k = self.twin.get(k, k)
        return self.sources[k].path if k in self.sources else self.out / "clips" / f"{k}.mp4"

    def mark(self, k: str) -> dict:
        """What this pipeline noted when it rendered the shot. Empty for a clip that was put there by hand."""
        return _read_json(self.out / "clips" / f"{self.twin.get(k, k)}.done.json")

    def _extract_last_frame(self, video_path: Path, out_png: Path, *, target_time_s: float | None = None, target_frame: int | None = None) -> Path:
        """Deterministically extract the cut-boundary last visible frame PNG of video_path via FFmpeg with SHA-256 cache."""
        src_sha = sha256_file(video_path)
        info = probe(video_path)
        src_frames = max(1, int(info.get("frames", 1)))
        if target_frame is not None:
            frame_idx = min(src_frames - 1, max(0, int(target_frame)))
        elif target_time_s is not None:
            fps_str = str(info.get("fps", f"{self.b.fps}/1"))
            num, den = map(int, fps_str.split("/")) if "/" in fps_str else (int(float(fps_str)), 1)
            src_fps = max(1e-6, num / max(1, den))
            frame_idx = min(src_frames - 1, max(0, round(float(target_time_s) * src_fps)))
        else:
            frame_idx = src_frames - 1
        mark_p = out_png.with_suffix(".done.json")
        old = _read_json(mark_p)
        if out_png.is_file() and old.get("source_sha256") == src_sha and old.get("frame_idx") == frame_idx and old.get("png_sha256") == sha256_file(out_png):
            return out_png
        out_png.parent.mkdir(parents=True, exist_ok=True)
        part = out_png.with_name(f"{out_png.stem}.part.png")
        try:
            run_media([
                tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(video_path),
                "-vf", f"select=eq(n\\,{frame_idx})", "-frames:v", "1", "-update", "1", str(part),
            ], out=part)
            if not part.is_file() or part.stat().st_size == 0:
                run_media([
                    tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-sseof", "-0.5", "-i", str(video_path),
                    "-frames:v", "1", "-update", "1", str(part),
                ], out=part)
            os.replace(part, out_png)
        finally:
            part.unlink(missing_ok=True)
        atomic_write_json(mark_p, {"source_sha256": src_sha, "frame_idx": frame_idx, "png_sha256": sha256_file(out_png)})
        return out_png

    def _run_enhance_stage(self, clips: Path, unique_shots: list[str], waiting: dict[str, str]) -> None:
        """Stage 3.5 per-shot super-resolution and optical-flow VFI before fit() / caption drawing."""
        enh = self.b.enhance
        if enh is None or (enh.upscale_provider == "none" and enh.vfi_provider == "none"):
            return
        from reelforge.post import enhance as enh_mod

        need_up, need_vfi = enh.upscale_provider != "none", enh.vfi_provider != "none"
        shared_url = os.environ.get("REELFORGE_ENHANCE_URL", "").strip()
        up_url = os.environ.get("REELFORGE_UPSCALE_URL", "").strip() or shared_url
        vfi_url = os.environ.get("REELFORGE_VFI_URL", "").strip() or shared_url
        key_env = "REELFORGE_ENHANCE_KEY" if os.environ.get("REELFORGE_ENHANCE_KEY", "").strip() else ""

        class _CloudUpscaleAdapter(enh_mod.SeedVR2UpscaleAdapter):
            provider_id, model_key, route_path = "cloud", "cloud", "/v1/upscale/cloud"

        class _CloudVFIAdapter(enh_mod.PracticalRIFEAdapter):
            provider_id, model_key, route_path = "cloud", "cloud", "/v1/vfi/cloud"

        up_map = {"seedvr2": enh_mod.SeedVR2UpscaleAdapter, "realesrgan": enh_mod.RealESRGANUpscaleAdapter, "cloud": _CloudUpscaleAdapter}
        vfi_map = {"practical_rife": enh_mod.PracticalRIFEAdapter, "cloud": _CloudVFIAdapter}

        for k in unique_shots:
            base_src = self.lipsync_media.get(k, self.clip(k))
            enh_clip, enh_mark = clips / f"{k}.enhance.mp4", clips / f"{k}.enhance.json"
            rec = _read_json(enh_mark)
            if (
                enh_clip.is_file() and rec.get("sha256") == sha256_file(enh_clip)
                and rec.get("upscale_provider") == enh.upscale_provider and rec.get("vfi_provider") == enh.vfi_provider
                and (not rec.get("source_sha256") or rec.get("source_sha256") == sha256_file(base_src))
            ):
                self.enhanced_media[k], self.enhance_receipts[k] = enh_clip, rec
                continue
            if not self.submit or (need_up and not up_url) or (need_vfi and not vfi_url):
                waiting[f"{k}-enhance"] = (
                    f"enhance: run again with --submit and REELFORGE_ENHANCE_URL, "
                    f"or put enhanced clip + receipt at clips/{k}.enhance.mp4 and clips/{k}.enhance.json"
                )
                continue
            try:
                res = enh_mod.enhance_shot_clip(
                    base_src, enh_clip, target_width=self.b.width, target_height=self.b.height,
                    target_fps=self.b.fps, target_frames=self.need(k),
                    scale=enh.target_scale if need_up else 1, vfi_fps=(enh.target_fps or self.b.fps) if need_vfi else None,
                    upscale_adapter=up_map[enh.upscale_provider](up_url, api_key_env=key_env) if need_up else None,
                    vfi_adapter=vfi_map[enh.vfi_provider](vfi_url, api_key_env=key_env) if need_vfi else None,
                )
            except (BackendError, ValueError, OSError) as e:
                waiting[f"{k}-enhance"] = f"enhance: {e}"
                continue
            receipt = {
                "shot_id": k, "source_sha256": sha256_file(base_src), "sha256": res["sha256"],
                "upscale_provider": enh.upscale_provider, "target_scale": enh.target_scale,
                "vfi_provider": enh.vfi_provider, "target_fps": enh.target_fps, "steps": res["steps"], "status": "HOLD",
            }
            atomic_write_json(enh_mark, receipt)
            self.enhanced_media[k], self.enhance_receipts[k] = enh_clip, receipt

    def _resolve_lipsync_audio(self, clips: Path, k: str, s: BriefShot) -> Path | None:
        if s.lipsync and s.lipsync.audio_source is not None and s.lipsync.audio_source.path.is_file():
            return s.lipsync.audio_source.path
        orig_sid, owner_v = (k.split("__v", 1) if "__v" in k else (k, ""))
        if owner_v not in self.timing:
            owner_v = next((v for v in self.variants if any(st.id == orig_sid for st in self.timing[v].shots)), self.variant)
        matched = [p for seg in self.voices.values() if seg.shot_id == orig_sid and (p := self.out / "voice" / f"{seg.id}.wav").is_file()]
        vo_wav = self.out / f"voiceover_{owner_v}.wav"
        if len(matched) > 1 and vo_wav.is_file():
            shot_t = next((st for st in self.timing[owner_v].shots if st.id == orig_sid), None)
            if shot_t is not None:
                sliced = clips / f"{k}.lipsync_audio.wav"
                run_media([
                    tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-ss", f"{shot_t.first / self.b.fps:.6f}",
                    "-t", f"{shot_t.frames / self.b.fps:.6f}", "-i", str(vo_wav), "-c:a", "pcm_s16le", str(sliced),
                ], out=sliced)
                return sliced
        return matched[0] if len(matched) == 1 else (vo_wav if vo_wav.is_file() else None)

    def _run_lipsync_stage(self, clips: Path, unique_shots: list[str], waiting: dict[str, str]) -> None:
        """Run optional audio-driven lip-sync adapters when --submit and endpoint URL are configured."""
        from reelforge.post import lipsync_adapters as ls_mod

        providers = (
            ("echomimic", "REELFORGE_ECHOMIMIC_URL", ls_mod.EchoMimicAdapter),
            ("infinitetalk", "REELFORGE_INFINITETALK_URL", ls_mod.InfiniteTalkAdapter),
            ("liveportrait", "REELFORGE_LIVEPORTRAIT_URL", ls_mod.LivePortraitAdapter),
        )
        generic_url = os.environ.get("REELFORGE_LIPSYNC_URL", "").strip()
        for k in unique_shots:
            s = self.shots[k]
            if not (s.lipsync and s.lipsync.enabled):
                continue
            ls_clip, ls_mark = clips / f"{k}.lipsync.mp4", clips / f"{k}.lipsync.json"
            if ls_clip.is_file():
                self.lipsync_media[k] = ls_clip
                if rec := _read_json(ls_mark):
                    self.lipsync_receipts[k] = rec
                continue
            if not self.submit:
                continue
            prov = s.lipsync.provider
            if match := next(((env, cls) for name, env, cls in providers if name == prov), None):
                url, adapter_cls = os.environ.get(match[0], "").strip() or generic_url, match[1]
            else:
                url, adapter_cls = next(((u, cls) for _, env, cls in providers if (u := os.environ.get(env, "").strip())), (generic_url, ls_mod.EchoMimicAdapter))
            if not url:
                waiting[f"{k}-lipsync"] = f"lipsync: set REELFORGE_LIPSYNC_URL with --submit, or put clips/{k}.lipsync.mp4"
                continue
            if (audio_p := self._resolve_lipsync_audio(clips, k, s)) is None:
                waiting[f"{k}-lipsync"] = f"lipsync: provide lipsync.audio_source or narration for {k}, or put clips/{k}.lipsync.mp4"
                continue
            face_or_video = s.lipsync.face_ref.path if (s.lipsync.face_ref is not None and s.lipsync.face_ref.path.is_file()) else self.clip(k)
            try:
                res = adapter_cls(base_url=url).animate(
                    face_or_video, audio_p, ls_clip, consent_recorded=s.lipsync.consent_recorded,
                    detector=s.lipsync.detector, fps=self.b.fps, run_qa=False,
                )
            except (BackendError, ValueError, OSError) as e:
                waiting[f"{k}-lipsync"] = f"lipsync: {e}"
                continue
            atomic_write_json(ls_mark, res)
            self.lipsync_media[k], self.lipsync_receipts[k] = ls_clip, res

    def render(self) -> dict:
        clips = self.out / "clips"
        clips.mkdir(parents=True, exist_ok=True)
        waiting: dict[str, str] = {}

        def _uses_local_gpu(eng: str) -> bool:
            return uses_local_gpu(eng)

        def _is_local_comfy(eng: str) -> bool:
            return eng in ("comfy_local", "custom") and _uses_local_gpu(eng)

        # Phase 3a: batch all T2I keyframes before Phase 3b I2V
        kf_todo: list[tuple[str, str, JobSpec, str]] = []
        kf_rendered: list[str] = []
        kf_gpu_engines: set[str] = set()
        for k, (kf_eng, kf_job) in self.keyframe_jobs.items():
            kf_free = BACKENDS[kf_eng].free
            kf_path = self.keyframe_path(k)
            atomic_write_json(clips / f"{k}-keyframe.job.json", {"engine": kf_eng, "job": kf_job.model_dump(mode="json")})
            kf_key, kf_old = cache_key(kf_eng, kf_job, backend(kf_eng, clips).workflow(kf_job)), self.keyframe_mark(k)
            if kf_path.is_file():
                ours = kf_old.get("clip") == sha256_file(kf_path)
                if ours and kf_old.get("job") == kf_key or not ours and not kf_free:
                    continue
            if not kf_free and not self.submit:
                waiting[f"{k}-keyframe"] = f"{kf_eng}: run again with --submit, or put the finished keyframe at clips/{k}-keyframe.png"
            else:
                kf_todo.append((k, kf_eng, kf_job, kf_key))

        for k, kf_eng, kf_job, kf_key in kf_todo:
            if local_gpu_disabled() and _uses_local_gpu(kf_eng):
                waiting[f"{k}-keyframe"] = f"{kf_eng}: blocked because local GPU is disabled (--no-local-gpu / REELFORGE_DISABLE_LOCAL_GPU=1)"
                continue
            try:
                engine = backend(kf_eng, clips, self.paid)
                r = engine.resume(kf_job) or engine.submit(kf_job)
            except (BackendError, OSError) as e:
                waiting[f"{k}-keyframe"] = f"{kf_eng}: {e}"
                continue
            if r.status != "succeeded":
                waiting[f"{k}-keyframe"] = f"{kf_eng}: {r.metadata.get('next', 'handed over')}; then put the keyframe at clips/{k}-keyframe.png"
                continue
            kf_path = self.keyframe_path(k)
            if r.outputs[0].resolve() != kf_path.resolve():
                r.outputs[0].replace(kf_path)
            atomic_write_json(clips / f"{k}-keyframe.done.json", {"job": kf_key, "clip": sha256_file(kf_path)})
            kf_rendered.append(f"{k}-keyframe")
            if _uses_local_gpu(kf_eng):
                kf_gpu_engines.add(kf_eng)

        if waiting:
            return {"engines": self.engine, "rendered": kf_rendered, "waiting": waiting, "status": Status.WAITING, "error_code": ErrorCode.CLIP_MISSING}

        # Re-lock real PNG SHA-256 on all 2-stage I2V jobs before computing cache_key / submitting Phase 3b
        for k in self.keyframe_jobs:
            if k in self.jobs:
                kf_path = self.keyframe_path(k)
                s = self.shots[k]
                locked = StartEndFrameSpec.lock(kf_path, s.end.path if s.end else None)
                self.jobs[k] = self.jobs[k].model_copy(update={"frames": locked})
                self.pending_keyframes.discard(k)

        def one(item):
            k, job, key = item
            try:
                engine = backend(self.engine[k], clips, self.paid)
                r = engine.resume(job) or engine.submit(job)  # what was paid for before comes first
            except (BackendError, OSError) as e:
                return k, f"{self.engine[k]}: {e}"
            if r.status != "succeeded":
                return k, f"{self.engine[k]}: {r.metadata.get('next', 'handed over')}; then put the clip at clips/{k}.mp4"
            if r.outputs[0].resolve() != self.clip(k).resolve():
                r.outputs[0].replace(self.clip(k))
            atomic_write_json(clips / f"{k}.done.json", {"job": key, "clip": sha256_file(self.clip(k))})
            return k, ""

        # Phase 3b: execute shots in topological waves so continuity_from_prev chains last-frame PNGs strictly in order
        remaining = list(self.jobs.keys())
        all_done: list[tuple[str, str]] = []
        prev_gpu_eng: str | None = None
        any_gpu_heavy = False
        released_kf_vram = False
        while remaining:
            ready_now: list[str] = []
            deferred: list[str] = []
            for k in remaining:
                prev_id = self.continuity_prev.get(k)
                if prev_id is None:
                    ready_now.append(k)
                else:
                    eff_prev = self.twin.get(prev_id, prev_id)
                    if eff_prev in waiting or eff_prev in remaining:
                        deferred.append(k)
                    elif self.clip(prev_id).is_file():
                        ready_now.append(k)
                    else:
                        deferred.append(k)
            if not ready_now:
                for k in deferred:
                    prev_id = self.continuity_prev[k]
                    waiting[k] = f"continuity_from_prev: waiting for {prev_id} before extracting clips/{k}-prev-last.png"
                break

            todo: list[tuple[str, JobSpec, str]] = []
            for k in ready_now:
                if prev_id := self.continuity_prev.get(k):
                    eff_prev = self.twin.get(prev_id, prev_id)
                    in_s = self.sources[eff_prev].in_s if eff_prev in self.sources else 0.0
                    cut_t = in_s + max(0.0, (self.frames[prev_id] - 1) / self.b.fps)
                    prev_png = self._extract_last_frame(self.clip(prev_id), clips / f"{k}-prev-last.png", target_time_s=cut_t)
                    s = self.shots[k]
                    locked = StartEndFrameSpec.lock(prev_png, s.end.path if s.end else None)
                    self.jobs[k] = self.jobs[k].model_copy(update={"frames": locked})
                    self.pending_continuity.discard(k)
                job = self.jobs[k]
                free = BACKENDS[self.engine[k]].free
                atomic_write_json(clips / f"{k}.job.json", {"engine": self.engine[k], "job": job.model_dump(mode="json")})
                key, old = cache_key(self.engine[k], job, backend(self.engine[k], clips).workflow(job)), self.mark(k)
                s_k = self.shots[k]
                needs_c2d_matte = self.engine[k] == "canvas2d" and bool(s_k.matte or s_k.card_layer == "behind_subject")
                matte_ok = (not needs_c2d_matte) or (clips / f"{k}.matte.mp4").is_file()
                if self.clip(k).is_file() and matte_ok:
                    ours = old.get("clip") == sha256_file(self.clip(k))
                    if ours and old.get("job") == key or not ours and not free:
                        continue  # rendered from this very job, or delivered by hand
                if not free and not self.submit:
                    waiting[k] = f"{self.engine[k]}: run again with --submit, or put the finished clip at clips/{k}.mp4"
                else:
                    todo.append((k, job, key))

            todo.sort(key=lambda x: self.start[x[0]])
            light = [x for x in todo if self.engine[x[0]] in ("procedural", "canvas2d")]
            with ThreadPoolExecutor(1 if memory.low() else 4) as pool:
                light_done = list(pool.map(one, light))
            heavy = [x for x in todo if x not in light]
            cpu_heavy = [x for x in heavy if not _uses_local_gpu(self.engine[x[0]])]
            gpu_heavy = sorted(
                (x for x in heavy if _uses_local_gpu(self.engine[x[0]])),
                key=lambda x: (self.engine[x[0]], self.start[x[0]]),
            )
            if not released_kf_vram and kf_gpu_engines and gpu_heavy and (set(self.engine[x[0]] for x in gpu_heavy) != kf_gpu_engines):
                vram.release_local_gpu()
                released_kf_vram = True
            heavy_done = [one(x) for x in cpu_heavy]
            for item in gpu_heavy:
                any_gpu_heavy = True
                cur_eng = self.engine[item[0]]
                if (not _is_local_comfy(cur_eng) and prev_gpu_eng != cur_eng) or (prev_gpu_eng == "diffusers_local" and cur_eng != prev_gpu_eng):
                    vram.release_local_gpu()
                heavy_done.append(one(item))
                prev_gpu_eng = cur_eng
            wave_done = light_done + heavy_done
            all_done.extend(wave_done)
            waiting |= {k: why for k, why in wave_done if why}
            remaining = deferred

        if any_gpu_heavy and os.environ.get("REELFORGE_FREE_VRAM_ON_EXIT", "").strip().lower() in ("1", "true", "yes", "on"):
            vram.release_local_gpu()

        # Phase 3c: foreground alpha-matting (canvas2d already emitted native CPU matte; non-canvas2d uses cloud matting adapter or WAITING)
        matte_url = os.environ.get("REELFORGE_MATTING_URL", "").strip()
        matte_provider = os.environ.get("REELFORGE_MATTING_PROVIDER", "").strip().lower()
        for k, s in self.shots.items():
            if s.matte or s.card_layer == "behind_subject":
                eff_k = self.twin.get(k, k)
                matte_p = clips / f"{eff_k}.matte.mp4"
                if matte_p.is_file() or eff_k in waiting:
                    continue
                if self.submit and matte_url and self.clip(k).is_file():
                    from reelforge.post import matting as matte_mod
                    key_env = "REELFORGE_MATTING_KEY" if os.environ.get("REELFORGE_MATTING_KEY", "").strip() else ""
                    use_matanyone = matte_provider == "matanyone" or s.params.get("matte_provider") == "matanyone"
                    adapter_cls = matte_mod.MatAnyoneMatteAdapter if use_matanyone else matte_mod.SAM2BiRefNetMatteAdapter
                    try:
                        adapter_cls(matte_url, api_key_env=key_env).extract_matte(
                            self.clip(k), matte_p, fps=self.b.fps, subject_prompt=s.picture,
                        )
                    except (BackendError, OSError) as e:
                        waiting[f"{k}-matte"] = f"matting: {e}"
                else:
                    waiting[f"{k}-matte"] = f"matting: run with --submit and REELFORGE_MATTING_URL, or put foreground alpha matte at clips/{matte_p.name}"

        unique_shots = list(dict.fromkeys(self.twin.get(k, k) for k in self.shots))
        if not waiting:
            self._run_lipsync_stage(clips, unique_shots, waiting)
        if not waiting:
            self._run_enhance_stage(clips, unique_shots, waiting)

        row = {"engines": self.engine, "rendered": [*kf_rendered, *(k for k, why in all_done if not why)], "waiting": waiting}
        if waiting:
            return row | {"status": Status.WAITING, "error_code": ErrorCode.CLIP_MISSING}
        fitted = dict(zip(unique_shots, parallel_preprocess(unique_shots, self.fit, max_workers=4)))
        for k in self.shots:
            self.media[k] = fitted[self.twin.get(k, k)]
        marks = {
            k: f
            for k, p in self.media.items()
            if p != self.clip(k) and (f := self.out / "clips" / f"{self.twin.get(k, k)}.fit.json").is_file()
        }
        guessed = {k: c for k, f in marks.items() if (c := json.loads(f.read_text(encoding="utf-8")).get("assumed_color"))}
        return row | {"status": Status.PASS, "converted": list(marks), **({"assumed_color": guessed} if guessed else {})}

    def fit(self, k: str) -> Path:
        """Clips from outside come in any size and frame rate, so they all go through one conversion. CPU engines already render to measure."""
        if k in self.enhanced_media:
            return self.enhanced_media[k]
        base_clip = self.clip(k)
        src = self.lipsync_media.get(k, base_clip)
        start = self.sources[k].in_s if (k in self.sources and src == base_clip) else 0
        if src == base_clip and self.engine[k] != SOURCE and BACKENDS[self.engine[k]].free:
            return src
        out, mark = (self.out / "clips" / f"{k}.fit{x}" for x in (".mp4", ".json"))
        keep_aud = bool(self.shots[k].keep_native_audio)
        want = {"source": sha256_file(src), "in_s": start, "size": [self.b.width, self.b.height], "fps": self.b.fps, "frames": self.need(k),
                **({"keep_audio": True} if keep_aud else {})}
        if color := missing_colors(src):  # only then a key of its own: conversions of labelled clips are kept
            want["assumed_color"] = color
        old = json.loads(mark.read_text(encoding="utf-8")) if mark.is_file() else {}
        if not out.is_file() or old != want | {"clip": sha256_file(out)}:
            atomic_cache_write(out, lambda p: conform(src, p, self.b.width, self.b.height, self.b.fps, self.need(k), want["in_s"], hold=k not in self.handles, keep_audio=keep_aud))
            atomic_write_json(mark, want | {"clip": sha256_file(out)})
        return out

    # ---------- 4 ----------
    def timeline(self, variant: str, audio: Path | None) -> Timeline:
        cuts, cards = [], []
        for t in self.timing[variant].shots:
            rk = self._shot_key(variant, t.id)
            s, n = self.shots[rk], t.frames
            matte_p = self.out / "clips" / f"{self.twin.get(rk, rk)}.matte.mp4"
            use_matte = matte_p if ((s.matte or s.card_layer == "behind_subject") and matte_p.is_file()) else None
            cuts.append(Cut(id=t.id, first=t.first, last=t.last, source=self.media.get(rk, self.clip(rk)),
                            enter=s.enter, transition=s.transition, camera=s.camera, cadence=s.cadence,
                            matte=use_matte, matte_sha256=sha256_file(use_matte) if use_matte else None,
                            speed_ramp=s.speed_ramp))
            if s.card:
                inset = min(2, n // 8)
                cards.append(Card(text=s.card, first=t.first + inset, last=t.last - inset, position=s.card_position, backing=s.card_style,
                                  motion=s.card_motion, motion_frames=max(2, min(8, n // 4)), size=s.card_size or (0.085 if t.id == self.hooks[variant].id else 0.07),
                                  layer=s.card_layer))
        voice = self.timing[variant].voice
        if voice and (look := self.b.voiceover.captions):
            c_ends = self.card_ends.get(variant, {})
            cap_kw = look.model_dump()
            if "max_words_per_cue" not in Card.model_fields:
                cap_kw.pop("max_words_per_cue", None)
            cards += [Card(mode="karaoke", words=self.words(variant), first=round(x.start_s * self.b.fps),
                           last=max(round(x.start_s * self.b.fps), round(c_ends.get(x.id, x.end_s) * self.b.fps) - 1),
                           second_line=self.voices[x.id].second_line, **cap_kw) for x in voice]
        tl = Timeline(
            width=self.b.width, height=self.b.height, fps=self.b.fps, total_frames=self.total,
            cuts=tuple(cuts), cards=tuple(cards), safe_area=self.effective_safe_area,
            audio=audio, look=self.effective_look, chapters=self.b.chapters, brand=self.b.brand,
            split_stream=self.b.split_stream,
            audio_loop=bool(self.b.audio and self.b.audio_loop and not voice),
            sync_evidence="measured" if self.b.audio else "by_construction",
        )
        if self.b.broll_dir is not None and self.b.broll_dir.is_dir():
            from reelforge.post import broll
            broll_clips = sorted(p for p in self.b.broll_dir.iterdir() if p.is_file() and p.suffix.lower() in broll.VIDEO_EXT)
            if broll_clips:
                tl, rep = broll.insert_broll(
                    tl,
                    broll_clips,
                    keywords=self.b.meta.tags,
                    transcript_text=" ".join(self.voices[x.id].text for x in voice),
                    auto_conform=True,
                    work_dir=self.out / "broll_conformed",
                )
                self.broll_used[variant] = rep
        self.effective_starts[variant] = [c.first for c in tl.cuts]
        return tl

    def look(self) -> dict:
        used = list(self.shots.values())
        if self.effective_look and (errors := self.effective_look.errors()):
            raise ValueError("; ".join(errors))
        for v in self.variants:
            self.timeline(v, None)  # raises when a card does not fit its shot
        return {"status": Status.PASS, "backings": sorted({s.card_style for s in used if s.card}),
                "text_motion": sorted({s.card_motion for s in used if s.card}), "transitions": sorted({s.transition.kind if s.transition else s.enter for s in used})}

    # ---------- 5 ----------
    def kept(self, out: Path, inputs: dict, make: Callable[[], dict]) -> dict:
        """What make() reported about the file out. It only runs when its inputs, ReelForge or FFmpeg are not those of last time, or the file is not its own."""
        mark = self.out / f"{out.stem}.made.json"
        key = sha256_json(inputs | {"reelforge": __version__, "ffmpeg": ffmpeg_version(), "memory_low": memory.low()})
        try:
            old = json.loads(mark.read_text(encoding="utf-8"))
            if old["key"] == key and old["sha256"] == sha256_file(out):
                return old["result"] | {"reused": True}
        except (OSError, ValueError, KeyError, TypeError):
            pass  # not there, or damaged
        result = make()
        atomic_write_json(mark, {"key": key, "sha256": sha256_file(out), "result": result})
        return result | {"reused": False}

    def wav(self, variant: str) -> Path:
        return self.out / f"master_{variant}.wav"

    def _prepare_music_bed(self, total_s: float) -> tuple[Path | None, dict[str, str]]:
        """Resolve Brief.music into a real local WAV bed (or return honest WAITING reasons when cloud music/stems are missing)."""
        music = self.b.music
        if music is None or self.b.audio is not None:
            return None, {}
        from reelforge.audio import music_adapters as ma

        clips = self.out / "clips"
        clips.mkdir(parents=True, exist_ok=True)
        bed_out = clips / "music_bed.wav"
        bed_mark = clips / "music_bed.json"
        waiting: dict[str, str] = {}
        resolved_bed: Path | None = None

        if music.provider in ("suno_ingest", "udio_ingest") and music.source is not None:
            if errors := music.source.errors():
                raise ValueError(f"music: {'; '.join(errors)}")
            try:
                res = ma.ingest_music_export(
                    music.source.path,
                    bed_out,
                    platform=music.provider,
                    license_tier=music.license_tier,
                    total_s=total_s,
                    loop=True,
                )
                self.music_beats = res["beats"]
                receipt = {k: v for k, v in res.items() if k != "beats"}
                receipt["bpm"] = res["beats"].bpm
                receipt["beats_count"] = len(res["beats"].beats)
            except ValueError as e:
                msg = str(e).lower()
                if not any(tok in msg for tok in ("beat", "shorter than 2", "silent")):
                    raise
                audio_master.prepare_bed(music.source.path, bed_out, total_s=total_s, loop=True)
                lic_key = ("udio_pro" if music.license_tier in ("pro", "premier") else "udio_free") if music.provider == "udio_ingest" else (
                    "suno_pro" if music.license_tier in ("pro", "premier") else "suno_free"
                )
                lic = model_license(lic_key)
                receipt = {
                    "provider": music.provider,
                    "source_name": music.source.path.name,
                    "source_sha256": sha256_file(music.source.path),
                    "bed_path": str(bed_out),
                    "bed_sha256": sha256_file(bed_out),
                    "duration_s": round(total_s, 3),
                    "license_tier": music.license_tier,
                    "rights": {"commercial_use": lic.commercial_use, "license_id": lic.license_id, "caveat": lic.note},
                    "beats_note": str(e),
                }
            atomic_write_json(bed_mark, receipt)
            self.music_bed_path = bed_out
            self.music_receipt = receipt
            resolved_bed = bed_out
        elif music.provider in ("ace_step", "diffrhythm", "http"):
            if bed_out.is_file():
                rec = _read_json(bed_mark)
                if not rec or rec.get("sha256") != sha256_file(bed_out):
                    rec = {"provider": music.provider, "path": str(bed_out), "sha256": sha256_file(bed_out), "origin": "provided"}
                self.music_bed_path, self.music_receipt, resolved_bed = bed_out, rec, bed_out
            elif self.submit:
                prompt = music.prompt.strip() or f"{self.b.meta.title} {music.mood or self.audio_mood} instrumental".strip()
                url_map = {
                    "ace_step": (os.environ.get("REELFORGE_ACESTEP_URL", "").strip(), ma.ACEStepMusicAdapter),
                    "diffrhythm": (os.environ.get("REELFORGE_DIFFRHYTHM_URL", "").strip(), ma.DiffRhythmMusicAdapter),
                    "http": (
                        os.environ.get("REELFORGE_MUSIC_URL", "").strip()
                        or os.environ.get("REELFORGE_ACESTEP_URL", "").strip()
                        or os.environ.get("REELFORGE_DIFFRHYTHM_URL", "").strip(),
                        ma.ACEStepMusicAdapter,
                    ),
                }
                m_url, m_cls = url_map[music.provider]
                if not m_url:
                    waiting["music"] = f"{music.provider}: set music endpoint URL with --submit, or put the music bed at clips/music_bed.wav"
                    return None, waiting
                try:
                    rec = m_cls(m_url).generate(prompt, bed_out, seconds=max(4.0, total_s), lyrics=music.lyrics, instrumental=music.instrumental, seed=self.b.seed)
                except (BackendError, ValueError, OSError) as e:
                    waiting["music"] = f"{music.provider}: {e}"
                    return None, waiting
                atomic_write_json(bed_mark, rec)
                self.music_bed_path, self.music_receipt, resolved_bed = bed_out, rec, bed_out
            else:
                waiting["music"] = f"{music.provider}: run again with --submit and endpoint configured, or put the music bed at clips/music_bed.wav"
                return None, waiting
        elif music.source is not None:
            if errors := music.source.errors():
                raise ValueError(f"music: {'; '.join(errors)}")
            audio_master.prepare_bed(music.source.path, bed_out, total_s=total_s, loop=True)
            self.music_bed_path, resolved_bed = bed_out, bed_out
            self.music_receipt = {"provider": music.provider, "source_sha256": sha256_file(music.source.path), "bed_sha256": sha256_file(bed_out), "origin": "provided"}

        if music.stem_split:
            stem_out, stem_mark = clips / "music_stem.no_vocals.wav", clips / "music_stem.json"
            if stem_out.is_file():
                srec = _read_json(stem_mark)
                if not srec or srec.get("sha256") != sha256_file(stem_out):
                    dm_lic = model_license("demucs_htdemucs")
                    srec = {
                        "provider": "demucs_htdemucs", "stem": "no_vocals", "path": str(stem_out), "sha256": sha256_file(stem_out),
                        "rights": {"commercial_use": dm_lic.commercial_use, "license_id": dm_lic.license_id, "caveat": dm_lic.note},
                    }
                self.stem_receipt, self.music_bed_path, resolved_bed = srec, stem_out, stem_out
            elif self.submit and (dm_url := os.environ.get("REELFORGE_DEMUCS_URL", "").strip()):
                src_for_stem = resolved_bed or (music.source.path if music.source is not None else None)
                if src_for_stem is None or not src_for_stem.is_file():
                    waiting["music-stem"] = "demucs_htdemucs: provide a music source or clips/music_bed.wav before stem separation"
                    return None, waiting
                try:
                    srec = ma.DemucsStemAdapter(dm_url).separate(src_for_stem, clips, stem="no_vocals")
                    if (got_p := Path(srec["path"])).resolve() != stem_out.resolve():
                        os.replace(got_p, stem_out)
                        srec |= {"path": str(stem_out), "sha256": sha256_file(stem_out)}
                except (BackendError, OSError) as e:
                    waiting["music-stem"] = f"demucs_htdemucs: {e}"
                    return None, waiting
                atomic_write_json(stem_mark, srec)
                self.stem_receipt, self.music_bed_path, resolved_bed = srec, stem_out, stem_out
            else:
                waiting["music-stem"] = "demucs_htdemucs: run again with --submit and REELFORGE_DEMUCS_URL, or put the separated stem at clips/music_stem.no_vocals.wav"
                return None, waiting
        return resolved_bed, waiting

    def _resolve_v2a_foley(self, cue: ShotFoley, v: str, shot_id: str) -> ShotFoley:
        """Optionally synthesize shot-aligned V2A Foley via Talker-T2AV (L1) or HunyuanVideo-Foley when --submit & endpoint are set."""
        if cue.source is not None or not self.submit:
            return cue
        pref = os.environ.get("REELFORGE_V2A_FOLEY_PROVIDER", "").strip().lower()
        t_url = os.environ.get("REELFORGE_TALKER_T2AV_URL", "").strip()
        h_url = os.environ.get("REELFORGE_HUNYUAN_FOLEY_URL", "").strip()
        if pref == "hunyuan_foley" and h_url:
            prov, url = "hunyuan_foley", h_url
        elif t_url:
            prov, url = "talker_t2av", t_url
        elif h_url:
            prov, url = "hunyuan_foley", h_url
        else:
            return cue
        rk = self._shot_key(v, shot_id)
        vid = self.media.get(rk, self.clip(rk))
        if not vid.is_file():
            return cue
        clips = self.out / "clips"
        stem_p = clips / f"{rk}.{cue.kind}.v2a.wav"
        mark_p = clips / f"{rk}.{cue.kind}.v2a.json"
        vid_sha = sha256_file(vid)
        old = _read_json(mark_p)
        if not (stem_p.is_file() and old.get("video_sha256") == vid_sha and old.get("sha256") == sha256_file(stem_p)):
            from reelforge.audio.tts_adapters import HunyuanVideoFoleyAdapter, TalkerT2AVAdapter
            adapter = HunyuanVideoFoleyAdapter(url) if prov == "hunyuan_foley" else TalkerT2AVAdapter(url)
            try:
                rec = adapter.synthesize_foley(vid, f"{self.shots[rk].picture}; {cue.kind}", cue.material or "ambience", stem_p)
            except (BackendError, ValueError, OSError):
                return cue
            atomic_write_json(mark_p, rec | {"video_sha256": vid_sha})
        return cue.model_copy(update={"source": SourceRef(path=stem_p, sha256=sha256_file(stem_p))})

    def sound(self) -> dict:
        if self.b.audio:
            if errors := self.b.audio.errors():
                raise ValueError("; ".join(errors))
            got, want = audio_seconds(self.b.audio.path), self.total / self.b.fps
            if not self.b.audio_loop and abs(got - want) > Encoder.AUDIO_TOLERANCE_S:
                raise AudioDurationMismatchError(f"the mix lasts {got:.2f} s, the film {want:.2f} s; fix the length, or set audio_loop for background music")

        total_s = self.total / self.b.fps
        music_bed, music_waiting = self._prepare_music_bed(total_s)
        if music_waiting:
            return {"status": Status.WAITING, "error_code": ErrorCode.CLIP_MISSING, "waiting": music_waiting}

        eff_mood = (self.b.music.mood if (self.b.music and self.b.music.mood) else self.audio_mood)

        def one(v):
            t = self.timing[v]
            cut_starts = self.effective_starts.get(v) or t.starts
            if self.b.audio:
                mix = audio_master.prepare_bed(self.b.audio.path, self.out / f"bed_{v}.wav", total_s=total_s, loop=bool(self.b.audio_loop))
            elif music_bed is not None:
                mix = audio_master.prepare_bed(music_bed, self.out / f"bed_{v}.wav", total_s=total_s, loop=True)
                if not self.b.auto_beatsync and not self.b.foley and len(cut_starts) > 1:
                    cut_accents = [
                        ShotFoley(kind="anime_impact", at_s=c / self.b.fps, seconds=0.22, seed=self.b.seed + i)
                        for i, c in enumerate(cut_starts[1:])
                    ]
                    accented = self.out / f"bed_accent_{v}.wav"
                    audio_master.mix_foley(mix, cut_accents, accented, total_s=total_s, fps=self.b.fps)
                    mix = accented
            else:
                mix = audio_master.score(cut_starts, t.total_frames, self.b.fps, self.out / f"score_{v}.wav", self.b.seed, mood=eff_mood)
            foley_meta: dict[str, Any] | None = None
            if self.b.foley:
                shot_starts = {st.id: st.first / self.b.fps for st in t.shots}
                variant_cues = []
                for cue in self.b.foley:
                    if cue.shot_id is None:
                        variant_cues.append(cue)
                    elif cue.shot_id in shot_starts:
                        cut_t = shot_starts[cue.shot_id] if (cue.align == "end_at_cut" and cue.at_s == 0.0) else (shot_starts[cue.shot_id] + cue.at_s)
                        resolved_cue = self._resolve_v2a_foley(cue, v, cue.shot_id)
                        variant_cues.append(resolved_cue.model_copy(update={"at_s": cut_t}))
                if variant_cues:
                    bed_foley = self.out / f"bed_foley_{v}.wav"
                    foley_meta = audio_master.mix_foley(mix, variant_cues, bed_foley, total_s=total_s, fps=self.b.fps, foley_out=self.out / f"foley_{v}.wav")
                    mix = bed_foley
            # Mix native synced audio tracks from any shots with keep_native_audio=True
            native_inputs: list[tuple[float, Path]] = []
            for st in t.shots:
                rk = self._shot_key(v, st.id)
                if self.shots[rk].keep_native_audio:
                    src_clip = self.media.get(rk, self.clip(rk))
                    if src_clip.is_file() and probe(src_clip).get("channels", 0) > 0:
                        nat_wav = self.out / "clips" / f"{rk}.native_audio.wav"
                        run_media([
                            tool("ffmpeg"), "-v", "error", "-y", "-nostdin",
                            "-i", str(src_clip), "-map", "0:a:0",
                            "-t", f"{st.frames / self.b.fps:.6f}",
                            "-ar", str(audio_master.RATE), "-ac", "2", "-c:a", "pcm_s16le", str(nat_wav),
                        ], out=nat_wav)
                        native_inputs.append((st.first / self.b.fps, nat_wav))
            if native_inputs:
                bed_native = self.out / f"bed_native_{v}.wav"
                ff_cmd = [tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(mix)]
                flt_parts = ["[0:a:0]aresample=48000,aformat=channel_layouts=stereo[b0]"]
                mix_labels = ["[b0]"]
                for idx_n, (at_s, np_wav) in enumerate(native_inputs, 1):
                    ff_cmd += ["-i", str(np_wav)]
                    ms = max(0, round(at_s * 1000.0))
                    flt_parts.append(f"[{idx_n}:a:0]aresample=48000,aformat=channel_layouts=stereo,adelay={ms}|{ms}[n{idx_n}]")
                    mix_labels.append(f"[n{idx_n}]")
                flt_parts.append(f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:normalize=0:duration=first,atrim=end={total_s:.6f}[outa]")
                ff_cmd += ["-filter_complex", ";".join(flt_parts), "-map", "[outa]", "-c:a", "pcm_s16le", str(bed_native)]
                run_media(ff_cmd, out=bed_native)
                mix = bed_native
            if not t.voice:
                res = {"file": self.wav(v).name, **self.kept(self.wav(v), {"mix": sha256_file(mix)}, lambda: audio_master.master(mix, self.wav(v)))}
                if foley_meta is not None:
                    res["foley"] = {"cues": foley_meta["cue_count"], "stem": f"foley_{v}.wav"}
                return v, res
            both, voice = self.out / f"mix_{v}.wav", self.out / f"voiceover_{v}.wav"

            def make():
                ducked = audio_master.duck(mix, voice, both, total_s, self.b.voiceover.ducking, loop=False)
                return {**audio_master.master(both, self.wav(v), max_peak=-2.0), "voice": voice.name, **ducked}

            inputs = {"mix": sha256_file(mix), "voice": sha256_file(voice), "seconds": total_s, "loop": bool((self.b.audio and self.b.audio_loop) or music_bed is not None),
                      "ducking": self.b.voiceover.ducking.model_dump(mode="json")}
            res = {"file": self.wav(v).name, **self.kept(self.wav(v), inputs, make)}
            if foley_meta is not None:
                res["foley"] = {"cues": foley_meta["cue_count"], "stem": f"foley_{v}.wav"}
            return v, res

        with ThreadPoolExecutor(1 if memory.low() else 2) as pool:
            films = dict(pool.map(one, self.variants))
        src_label = (
            "your mix" if self.b.audio
            else (f"music:{self.b.music.provider}" if music_bed is not None and self.b.music else "synthesized placeholder score")
        )
        row: dict[str, Any] = {
            "status": Status.PASS,
            "source": src_label,
            "sync_evidence": "measured" if (self.b.audio or music_bed is not None) else "by_construction",
            "films": films,
        }
        if self.music_beats is not None:
            row["music_beats"] = {"bpm": self.music_beats.bpm, "beats": len(self.music_beats.beats), "confidence": self.music_beats.confidence}
        return row

    # ---------- 6 ----------
    def drafts(self) -> dict:
        """Small films from the full-size shots: the brief and so every cache key stay as they are."""
        scale = min(1.0, DRAFT_SIDE / min(self.b.width, self.b.height))
        size = {k: max(16, round(getattr(self.b, k) * scale / 2) * 2) for k in ("width", "height")}
        films = {}
        for v in self.variants:
            film = self.out / f"draft_{v}.mp4"
            made = assemble(self.timeline(v, self.wav(v)).model_copy(update=size), film, encoder=self.encoder, draft=True)
            films[v] = {"film": film.name, **size, **{k: made[k] for k in ("sha256", "encoder_used", "fallback_reason")}}
        return {"status": Status.HOLD, "films": films, "note": "Drafts only: no gate has looked at them, and they cannot be published. Run again without --draft for the film."}

    def film(self, v: str, tl: Timeline, encoder: str) -> dict:
        """assemble(), unless the film of last time was made from the same files, timeline, font and encoder. The gates look at it again either way."""
        try:
            font = sha256_file(find_font())
        except FileNotFoundError:
            font = ""  # the one built into Pillow
        lut = tl.look and tl.look.lut
        used = list(dict.fromkeys([
            *(c.source for c in tl.cuts),
            *(c.matte for c in tl.cuts if c.matte),
            *([tl.split_stream.source] if tl.split_stream else []),
            *([tl.audio] if tl.audio else []),
            *(c.words for c in tl.cards if c.words),
            *([lut] if isinstance(lut, Path) else []),
        ]))
        timeline = json.dumps(tl.model_dump(mode="json"))
        for p in used:  # what is in a file counts, not where it lies
            timeline = timeline.replace(json.dumps(str(p)), json.dumps(sha256_file(p) if p.is_file() else ""))
        inputs = {"timeline": timeline, "font": font, "encoder": encoder}
        out = self.out / f"film_{v}.mp4"
        return self.kept(out, inputs, lambda: assemble(tl, out, encoder=encoder))

    def gates(self) -> dict:
        limits = vqa_gate.Thresholds(width=self.b.width, height=self.b.height, fps=self.b.fps, total_frames=self.total)
        at_once = 1 if memory.low() else 2
        policy = structure_gate.StructurePolicy(max_static_s=self.suite.limits.max_static_s or 1.0, min_shots=min(3, len(self.b.shots) + 1))

        def one(v):
            row = check(v, self.encoder)
            if row["fails"] and row.get("encoder_used", hardware.SOFTWARE) != hardware.SOFTWARE:  # is it the film, or the encoder? libx264 decides
                why = f"{row['encoder_used']}: a gate failed: {'; '.join(row['fails'])}"
                row = check(v, hardware.SOFTWARE) | {"fallback_reason": why}
            return v, row

        def check(v, encoder):
            film, tl = self.out / f"film_{v}.mp4", self.timeline(v, self.wav(v))
            try:
                made = self.film(v, tl, encoder)
            except ValueError as e:
                return {"film": "", "fails": [str(e)]}
            atomic_write_json(self.out / f"film_{v}.timeline.json", tl.model_dump(mode="json"))
            words_p = self.words(v) if self.timing[v].voice else None
            from reelforge.qa import stream_bus as _sb
            _single_pass = getattr(_sb, "run_gates_single_pass", None)
            if callable(_single_pass):
                res = _single_pass(
                    film, vqa_t=limits, struct_p=policy, timeline=tl, words=words_p,
                    need_vqa=True, need_structure=True, need_hook=True, need_rhythm=False,
                )
                tech, kept, opening = res["vqa"], res["structure"], res["hook"]
            else:
                with ThreadPoolExecutor(at_once) as both:
                    first, second = both.submit(vqa_gate.run_gate, film, limits, None, tl), both.submit(structure_gate.run_gate, film, policy, tl)
                    tech, kept = first.result(), second.result()
                opening = hook_gate.run_gate(film, tl, words_p)
            ls_report = None
            ls_shots = [t for t in self.timing[v].shots if self.shots[t.id].lipsync and self.shots[t.id].lipsync.enabled]
            if ls_shots:
                from reelforge.qa import lip_sync_gate
                voice_wav = self.out / f"voiceover_{v}.wav"
                per_shot: dict[str, dict] = {}
                agg_fails: list[str] = []
                agg_warns: list[str] = []
                for t in ls_shots:
                    rk = self._shot_key(v, t.id)
                    sh = self.shots[rk]
                    start_s = t.first / self.b.fps
                    dur_s = t.frames / self.b.fps
                    if self.timing[v].voice and voice_wav.is_file():
                        sr = lip_sync_gate.run_gate(film, audio_path=voice_wav, start_s=start_s, duration_s=dur_s)
                    elif sh.lipsync and sh.lipsync.audio_source is not None and sh.lipsync.audio_source.path.is_file():
                        ls_target = self.lipsync_media.get(self.twin.get(rk, rk), self.clip(rk))
                        sr = lip_sync_gate.run_gate(ls_target, audio_path=sh.lipsync.audio_source.path)
                    else:
                        sr = lip_sync_gate.run_gate(film, start_s=start_s, duration_s=dur_s)
                    per_shot[t.id] = sr
                    agg_fails.extend(f"shot {t.id}: {x}" for x in sr.get("fails", ()))
                    if sr.get("status") == "SKIPPED_NO_FACE":
                        agg_warns.append(f"shot {t.id}: lip-sync enabled but SKIPPED_NO_FACE (no talking face detected in shot span)")
                ls_report = {
                    "verdict": "FAIL" if agg_fails else "PASS",
                    "shots": per_shot,
                    "fails": agg_fails,
                    "warnings": agg_warns,
                }
            visual_report.draw(film, tech, kept, self.out / f"report_{v}.png", title=f"{self.b.meta.title} [{v}]", limits=limits)
            ls_fails = list(ls_report.get("fails", ())) if ls_report else []
            ls_warns = list(ls_report.get("warnings", ())) if ls_report else []
            return {"film": film.name, **{k: made[k] for k in ("sha256", "cards", "encoder_used", "fallback_reason", "reused")},
                    "technical": tech, "structure": kept, "opening": opening,
                    **({"lip_sync": ls_report} if ls_report is not None else {}),
                    "fails": [*tech["fails"], *kept["fails"], *opening["fails"], *ls_fails],
                    "warnings": [*tech["warnings"], *kept["warnings"], *opening["warnings"], *ls_warns]}

        with ThreadPoolExecutor(at_once) as pool:
            films = dict(pool.map(one, self.variants))
        if fails := [f"{v}: {x}" for v, r in films.items() for x in r["fails"]]:
            return {"status": Status.FAIL, "error_code": ErrorCode.QUALITY_GATE, "detail": "; ".join(fails), "films": films}
        return {"status": Status.PASS, "films": films}

    # ---------- 7 ----------
    def rules(self) -> dict:
        found = [f.model_dump() for f in check_series(self.series, self.suite)]
        for name in pick(list(self.b.platforms)):
            m = self.b.meta.on(name)
            texts = {name: m.caption()} | {f"{name} {k}": m.model_copy(update=x.model_dump(exclude_none=True)).caption() for k, x in m.localizations.items()}
            found += [{"where": w, "rule": r, "detail": hit, "severity": "error"} for w, t in texts.items() for r, hit in self.suite.errors(t).items()]
        texts = {f"narration {x.id}": f"{self.voices[x.id].text}\n{self.voices[x.id].second_line}".strip() for t in self.timing.values() for x in t.voice}
        found += [{"where": w, "rule": r, "detail": hit, "severity": "error"} for w, t in texts.items() for r, hit in self.suite.errors(t).items()]
        team = declarative_eval.run(self.suite)["counts"]
        errors = [f for f in found if f["severity"] == "error"]
        bad = [f"{f['where']}: {f['rule']} ({f['detail']})" for f in errors] + ([f"{team['FAIL']} red-team cases of the rule file fail"] if team["FAIL"] else [])
        return {"status": Status.FAIL if bad else Status.PASS, "error_code": ErrorCode.RULES if bad else ErrorCode.NONE, "detail": "; ".join(bad), "suite": self.b.suite,
                "findings": found, "red_team": team, "note": "No match is not legal approval."}

    # ---------- 8 ----------
    def provenance(self) -> Provenance:
        """Every file in the films, what it was made from and what is known about its rights. Nothing is assumed about files from outside."""
        declared, assets = {r.asset_id: r for r in self.b.assets}, {}

        def add(asset_id: str, path: Path | None, role: str, origin: str, *, sha256: str = "", rights: dict | None = None, **facts) -> str:
            rights = dict(rights or {})
            if "license_note" in rights:
                note = rights.pop("license_note")
                if note and not rights.get("caveat") and not facts.get("caveat"):
                    rights["caveat"] = str(note)
            base_asset_id = re.sub(r"__v[A-Za-z0-9]+(?=-|$)", "", asset_id) if "__v" in asset_id else asset_id
            decl = declared.get(asset_id) or (declared.get(base_asset_id) if base_asset_id != asset_id else None)
            d = {"asset_id": asset_id, **rights} | ({k: x for k, x in decl.model_dump().items() if x and k != "asset_id"} if decl else {})
            if rights.get("commercial_use") == "forbidden":
                # L3 Non-Commercial hard lock: ordinary Brief.assets cannot lift 'forbidden'.
                # Only Owner explicit --confirm-rights + written Commercial-Override:<vendor> & https:// license_url lifts it.
                override_ok = (
                    self.confirm_rights
                    and decl is not None
                    and decl.commercial_use == "allowed"
                    and decl.license_id.startswith("Commercial-Override:")
                    and bool(decl.license_id.removeprefix("Commercial-Override:").strip())
                    and decl.license_url.strip().startswith("https://")
                )
                if not override_ok:
                    d["commercial_use"] = "forbidden"
            new = Asset(**d, sha256=sha256 or sha256_file(path), role=role, origin=origin,
                        retrieved_at=datetime.fromtimestamp(path.stat().st_mtime, UTC).isoformat(timespec="seconds") if path else "", **facts)
            if asset_id in assets and assets[asset_id].sha256 != new.sha256:
                raise ValueError(f"asset_id {asset_id} is used for two different files")
            rank = {"allowed": 0, "unknown": 1, "forbidden": 2}
            if asset_id not in assets or rank.get(new.commercial_use, 1) > rank.get(assets[asset_id].commercial_use, 1):
                assets[asset_id] = new
            return asset_id

        def char_refs_for(k: str) -> list[str]:
            out_ids: list[str] = []
            for cid in self.shots[k].characters:
                ch = self.characters.get(cid)
                if not ch:
                    continue
                aids = ch.asset_ids()
                if ch.reference_image:
                    out_ids.append(add(aids["reference_image"], ch.reference_image.path, "keyframe", "provided"))
                if ch.style_anchor:
                    out_ids.append(add(aids["style_anchor"], ch.style_anchor.path, "keyframe", "provided"))
            return out_ids

        def clip(k: str) -> str:
            k = self.twin.get(k, k)
            s, names, engine, path = self.shots[k], self.shots[k].asset_ids(), self.engine[k], self.clip(k)
            c_parents = char_refs_for(k)
            if c := self.stock.get(k):
                return add(names["clip"], path, "clip", "provided", rights=c.rights, provider=c.provider, caveat=c.caveat, parents=tuple(c_parents))
            if engine == SOURCE:
                return add(names["clip"], path, "clip", "provided", motion_evidence=compose.evidence(path), parents=tuple(c_parents))
            parents = [*c_parents, *(add(names[x], ref.path, "keyframe", "provided") for x, ref in (("start", s.start), ("end", s.end)) if ref)]
            if s.retake is not None:
                parents.append(add(names["retake_source"], s.retake.source_clip.path, "clip", "provided"))
            if k in self.continuity_prev and (prev_png := self.out / "clips" / f"{k}-prev-last.png").is_file():
                prev_asset = clip(self.continuity_prev[k])
                prev_use = assets[prev_asset].commercial_use if prev_asset in assets else "unknown"
                parents.append(add(
                    names.get("prev_last", f"{k}-prev-last"),
                    prev_png,
                    "keyframe",
                    "generated",
                    rights={"commercial_use": prev_use},
                    provider="reelforge",
                    parents=(prev_asset,),
                ))
            if k in self.keyframe_jobs and (kf_path := self.keyframe_path(k)).is_file():
                kf_eng, kf_job = self.keyframe_jobs[k]
                if self.keyframe_mark(k).get("clip") == sha256_file(kf_path):
                    kf_own = backend(kf_eng, self.out / "clips")
                    kf_rights = kf_own.rights(kf_job) or {"commercial_use": BACKENDS[kf_eng].commercial_use}
                    kf_model = kf_rights.pop("model", "")
                    parents.append(add(names["keyframe"], kf_path, "keyframe", "generated", rights=kf_rights, provider=kf_eng,
                                       parents=tuple(c_parents), model=kf_model, workflow_sha256=sha256_json(kf_own.workflow(kf_job))))
                else:
                    parents.append(add(names["keyframe"], kf_path, "keyframe", "provided", parents=tuple(c_parents)))
            job = self.jobs[k]
            glb = job.params.get("subject", {}).get("glb") if engine == "threejs" else job.params.get("model_glb") and self.out / "clips" / k / job.params["model_glb"]
            if glb and Path(glb).is_file():
                parents.append(add(names["model"], Path(glb), "model3d", "provided"))
            if self.mark(k).get("clip") != sha256_file(path):  # put there by hand: the engine is a plan, not a fact
                return add(names["clip"], path, "clip", "provided", parents=tuple(parents))
            family = model(engine, job.params) if job.kind == "video" else None
            default = not (job.params.get("files") or job.params.get("model"))  # other weights have other licences
            own = backend(engine, self.out / "clips")
            rights = {"license_id": family.license_id, "license_url": family.license_url, "commercial_use": family.commercial_use} if family and default else \
                {"commercial_use": "unknown" if job.kind == "video" else BACKENDS[engine].commercial_use}
            rights = own.rights(job) or rights
            name = rights.pop("model", "") or (job.params.get("engine", next(iter(BACKENDS[engine].models), "")) if job.kind == "video" else "")
            return add(names["clip"], path, "clip", "generated", rights=rights, provider=engine, parents=tuple(parents),
                       model=name, workflow_sha256=sha256_json(own.workflow(job)))

        all_enh_pairs: list[tuple[str, Path, dict[str, Any]]] = []
        if self.b.enhance is not None:
            for eff_k in dict.fromkeys(self.twin.get(k, k) for k in self.shots):
                enh_p = self.enhanced_media.get(eff_k) or (self.out / "clips" / f"{eff_k}.enhance.mp4")
                rec = self.enhance_receipts.get(eff_k) or _read_json(self.out / "clips" / f"{eff_k}.enhance.json")
                if enh_p.is_file() and rec.get("sha256") == sha256_file(enh_p):
                    all_enh_pairs.append((eff_k, enh_p, rec))

        for v in self.variants:
            parents = list(dict.fromkeys(clip(self._shot_key(v, t.id)) for t in self.timing[v].shots))
            if self.b.split_stream is not None and self.b.split_stream.source.is_file():
                parents.append(add("split-stream", self.b.split_stream.source, "clip", "provided"))
            for ch in self.b.characters:
                aids = ch.asset_ids()
                for field, key in ((ch.reference_image, "reference_image"), (ch.style_anchor, "style_anchor")):
                    if field:
                        parents.append(add(aids[key], field.path, "keyframe", "provided"))
            parents = list(dict.fromkeys(parents))
            for t in self.timing[v].shots:
                rk = self._shot_key(v, t.id)
                sh, eff_k = self.shots[rk], self.twin.get(rk, rk)
                matte_p = self.out / "clips" / f"{eff_k}.matte.mp4"
                if (sh.matte or sh.card_layer == "behind_subject") and matte_p.is_file():
                    matte_sha = sha256_file(matte_p)
                    sc = _read_json(matte_p.with_suffix(".matte.json")) or _read_json(self.out / "clips" / f"{eff_k}.matte.json")
                    m_rights: dict[str, Any] = {"commercial_use": "unknown"}
                    m_origin = m_provider = "provided"
                    if sc.get("sha256") == matte_sha and isinstance(sc.get("rights"), dict):
                        sc_r = sc["rights"]
                        m_provider = str(sc.get("provider") or "matting")
                        reg_lic = model_license(m_provider)
                        is_nc = sc_r.get("commercial_use") == "forbidden" or reg_lic.commercial_use == "forbidden"
                        m_rights = {
                            "commercial_use": "forbidden" if is_nc else str(sc_r.get("commercial_use") or reg_lic.commercial_use),
                            "license_id": str(sc_r.get("license_id") or reg_lic.license_id),
                            "caveat": str(sc_r.get("caveat") or reg_lic.note),
                        }
                        m_origin = "generated"
                    parents.append(add(sh.asset_ids().get("matte", f"{sh.id}-matte"), matte_p, "clip", m_origin, sha256=matte_sha, rights=m_rights, provider=m_provider))
                if sh.lipsync and sh.lipsync.enabled:
                    use_lp = sh.lipsync.detector == "insightface" or sh.lipsync.provider == "liveportrait"
                    lic = liveportrait_license(sh.lipsync.detector) if use_lp else model_license(sh.lipsync.provider)
                    aids = sh.asset_ids()
                    ls_parents = [
                        *([] if sh.lipsync.face_ref is None else [add(aids["lipsync_face"], sh.lipsync.face_ref.path, "keyframe", "provided")]),
                        *([] if sh.lipsync.audio_source is None else [add(aids["lipsync_audio"], sh.lipsync.audio_source.path, "audio", "provided")]),
                    ]
                    parents.extend(ls_parents)
                    parents.append(add(
                        aids["lipsync"], self.lipsync_media.get(eff_k, self.clip(rk)), "clip", "generated",
                        rights={"commercial_use": lic.commercial_use, "license_id": lic.license_id}, provider=sh.lipsync.provider,
                        parents=tuple(ls_parents), caveat="likeness_and_voice_consent_recorded" if sh.lipsync.consent_recorded else "",
                        consent_recorded=sh.lipsync.consent_recorded,
                    ))
            if self.b.enhance is not None and all_enh_pairs:
                enh_file_hashes = [{"shot": eff_k, "sha256": sha256_file(ep)} for eff_k, ep, _ in all_enh_pairs]
                enh_shot_ids = tuple(
                    add(f"{eff_k}-enhance", ep, "clip", "generated", sha256=fh["sha256"], rights={"commercial_use": "allowed"}, provider="reelforge")
                    for (eff_k, ep, _), fh in zip(all_enh_pairs, enh_file_hashes)
                )
                agg_path = all_enh_pairs[0][1] if len(all_enh_pairs) == 1 else None
                agg_sha = enh_file_hashes[0]["sha256"] if len(all_enh_pairs) == 1 else sha256_json(enh_file_hashes)
                for aid, prov_name in (("enhance-upscale", self.b.enhance.upscale_provider), ("enhance-vfi", self.b.enhance.vfi_provider)):
                    if prov_name != "none":
                        elic = model_license(prov_name)
                        parents.append(add(
                            aid, agg_path, "clip", "generated", sha256=agg_sha,
                            rights={"commercial_use": elic.commercial_use, "license_id": elic.license_id, "caveat": elic.note},
                            provider=prov_name, parents=enh_shot_ids,
                        ))
            music_covered_bed = False
            if self.b.music is not None and self.b.music.source is not None:
                m_aid = self.b.music.source.asset_id or "music"
                if self.b.music.provider == "suno_ingest":
                    m_lic = model_license("suno_pro" if self.b.music.license_tier in ("pro", "premier") else "suno_free")
                    m_rights = {"commercial_use": m_lic.commercial_use, "license_id": m_lic.license_id}
                elif self.b.music.provider == "udio_ingest":
                    m_lic = model_license("udio_pro" if self.b.music.license_tier in ("pro", "premier") else "udio_free")
                    m_rights = {"commercial_use": m_lic.commercial_use, "license_id": m_lic.license_id}
                else:
                    m_rights = {"commercial_use": "unknown"}
                parents.append(add(m_aid, self.b.music.source.path, "audio", "provided", rights=m_rights, provider=self.b.music.provider))
                music_covered_bed = True
            elif self.b.music is not None and self.music_bed_path is not None and self.music_bed_path.is_file():
                rec = self.music_receipt or {}
                m_rights = rec.get("rights") if isinstance(rec.get("rights"), dict) else {"commercial_use": "unknown"}
                m_origin = "provided" if rec.get("origin") == "provided" else "generated"
                parents.append(add(
                    "music",
                    self.music_bed_path,
                    "audio",
                    m_origin,
                    sha256=sha256_file(self.music_bed_path),
                    rights=m_rights,
                    provider=str(rec.get("provider") or self.b.music.provider),
                ))
                music_covered_bed = True
            if self.b.music is not None and self.b.music.stem_split:
                stem_p = Path(self.stem_receipt["path"]) if (self.stem_receipt and self.stem_receipt.get("path")) else (self.out / "clips" / "music_stem.no_vocals.wav")
                if stem_p.is_file():
                    dm_lic = model_license("demucs_htdemucs")
                    parents.append(add(
                        f"music-stem-split-{v}",
                        stem_p,
                        "audio",
                        "generated",
                        sha256=sha256_file(stem_p),
                        rights={"commercial_use": dm_lic.commercial_use, "license_id": dm_lic.license_id, "caveat": dm_lic.note},
                        provider="demucs_htdemucs",
                    ))
                    music_covered_bed = True
            if self.b.audio:
                parents.append(add(self.b.audio_id, self.b.audio.path, "audio", "provided"))
            elif (score_p := self.out / f"score_{v}.wav").is_file():
                parents.append(add(f"score-{v}", score_p, "audio", "synthesized", rights={"commercial_use": "allowed"}, provider="reelforge"))
            elif not music_covered_bed and (bed_p := self.out / f"bed_{v}.wav").is_file():
                parents.append(add(f"music-bed-{v}", bed_p, "audio", "generated", rights={"commercial_use": "unknown"}, provider="reelforge"))
            if (foley_stem := self.out / f"foley_{v}.wav").is_file():
                foley_parents = [add(f.source.asset_id or f"foley-{i}", f.source.path, "audio", "provided") for i, f in enumerate(self.b.foley) if f.source]
                foley_use = combined(Provenance(assets=tuple(assets.values())).closure(foley_parents)) if foley_parents else "allowed"
                parents.append(add(f"foley-{v}", foley_stem, "audio", "synthesized", rights={"commercial_use": foley_use}, provider="reelforge", parents=tuple(foley_parents)))
            for x in self.timing[v].voice:
                s, p = self.voices[x.id], provider(self.voices[x.id])
                if s.audio_path:
                    parents.append(add(s.asset_id, s.audio_path.path, "audio", "provided"))
                else:
                    origin = "synthesized" if p.name == "silent" else "generated"
                    parents.append(add(s.asset_id, self.out / "voice" / f"{s.id}.wav", "audio", origin, rights=p.rights, provider=p.name))
            if self.b.broll_dir is not None and v not in self.broll_used:
                self.timeline(v, None)
            for item in self.broll_used.get(v, ()):
                src_raw = item.get("source_path")
                if not src_raw:
                    continue
                src_p = Path(src_raw)
                if not src_p.is_file():
                    continue
                b_sha = str(item.get("source_sha256") or sha256_file(src_p))
                b_aid = _broll_asset_id(src_p)
                if b_aid in assets and assets[b_aid].sha256 != b_sha:
                    b_aid = f"{b_aid[:55]}-{b_sha[:8]}"
                parents.append(add(b_aid, src_p, "clip", "provided", sha256=b_sha))
            film = self.out / f"film_{v}.mp4"
            use = combined(Provenance(assets=tuple(assets.values())).closure(parents))
            add(f"film-{v}", film, "film", "assembled", rights={"commercial_use": use}, provider="reelforge", parents=tuple(parents))
        return Provenance(brief_id=self.b.id, intended_use=self.b.intended_use, assets=tuple(assets.values()))

    def publish(self) -> dict:
        record = self.provenance()
        atomic_write_json(self.out / "provenance.json", record.model_dump(mode="json"))
        return self.package(record) | {"provenance_sha256": sha256_file(self.out / "provenance.json"), "rules_sha256": self.rules_sha256()}

    def rules_sha256(self) -> str:
        """Of the rules themselves: the brief only names their file."""
        return sha256_json(self.suite.model_dump(mode="json"))

    def brief_sha256(self) -> str:
        """Of brief.json as run() writes it."""
        return hashlib.sha256(json.dumps(self.b.model_dump(mode="json"), ensure_ascii=False, indent=1).encode()).hexdigest()

    def approved(self) -> dict:
        """Sends the film that is on HOLD, byte for byte, and makes nothing: what a person approves is the file they could watch."""
        def stale(why: str) -> dict:
            return {"status": Status.FAIL, "error_code": ErrorCode.APPROVAL_STALE,
                    "detail": f"{why}. Nothing was sent. Run again without --approve-publish, watch the film, then approve it"}

        film = self.out / f"film_{self.variant}.mp4"
        try:
            report = Report.model_validate_json((self.out / "report.json").read_bytes())
            rights = (self.out / "provenance.json").read_bytes()
            record = Provenance.model_validate_json(rights)
        except (OSError, ValueError):
            return stale("there is no finished film on HOLD here: report.json or provenance.json is missing or damaged")
        if report.status != Status.HOLD:
            why = report.stages[-1].detail if report.stages else ""
            return stale(f"the last run ended with {report.status}, not with HOLD{f': {why}. Correct that first' if why else ''}")
        bs_extra = next((s.model_extra.get("beatsync", {}) for s in report.stages if s.name == "timing"), {})
        brief_ok = self.brief_sha256() == report.brief_sha256 or (
            isinstance(bs_extra, dict)
            and bs_extra.get("applied") is True
            and self.brief_sha256() == bs_extra.get("input_brief_sha256")
        )
        if not brief_ok:
            return stale("the brief is not the one this film was made from")
        films = next((s.model_extra.get("films", {}) for s in report.stages if s.name == "quality gates"), {})
        watched = films.get(self.variant, {}).get("sha256")
        if not watched:
            return stale(f"the run on HOLD made no film {self.variant}")
        if not film.is_file() or sha256_file(film) != watched or not record.film(watched):
            return stale(f"{film.name} is not the file that passed the gates")
        then = report.stages[-1].model_extra
        if "provenance_sha256" not in then:
            return stale("an older version of ReelForge made this film, and its report does not say enough")
        if then.get("provenance_sha256") != hashlib.sha256(rights).hexdigest():
            return stale("provenance.json is not the one of that run")
        if then.get("rules_sha256") != self.rules_sha256():
            return stale(f"the rules of {self.b.suite} are not the ones this film was checked with")
        try:
            return self.package(record, watched) | {"film": film.name, "sha256": watched}
        except FilmChangedError as e:
            return stale(str(e))

    def package(self, record: Provenance, watched: str = "") -> dict:
        film = self.out / f"film_{self.variant}.mp4"
        meta = self.b.meta
        if getattr(meta, "cover_mode", "fixed") == "smart":
            try:
                from reelforge.post import cover_picker
                chosen, _ = cover_picker.pick(film, probe(film), count=1)
                if chosen:
                    meta = meta.model_copy(update={"cover_s": chosen[0]["at_s"], "cover_mode": "fixed"})
                else:
                    meta = meta.model_copy(update={"cover_mode": "fixed"})
            except (ValueError, OSError, RuntimeError):
                meta = meta.model_copy(update={"cover_mode": "fixed"})
        rows = publish_all(film, meta, self.out / "publish", list(self.b.platforms), approve_publish=self.approve, provenance=record, variant=self.variant,
                           force_republish=self.force, expected_sha256=watched)
        states = {r.status for r in rows}
        rights = record.problems(sha256_file(film))
        # what somebody has to look at or ask about again comes before a refusal, which is known since the run on HOLD
        code = ErrorCode.RIGHTS_BLOCKED if rights and "blocked" in states else ErrorCode.PUBLISH_FAILED if "failed" in states else \
            ErrorCode.PUBLISH_UNKNOWN if "unknown" in states else ErrorCode.PUBLISH_PROCESSING if "processing" in states else \
            ErrorCode.PUBLISH_BLOCKED if "blocked" in states else ErrorCode.NONE
        ready = {"dry_run", "package_only"}
        partly = code == ErrorCode.PUBLISH_BLOCKED and not self.approve and bool(states & ready)  # one platform that refuses the film does not speak for the others
        if partly:
            code = ErrorCode.NONE
        status = Status.WAITING if code == ErrorCode.PUBLISH_PROCESSING else Status.FAIL if code else Status.HOLD if partly or states <= ready else Status.PASS
        why = "; ".join(rights) + '. Declare what you know in "assets" of the brief' if code == ErrorCode.RIGHTS_BLOCKED else \
            "; ".join(f"{r.platform}: {'; '.join(r.errors) or r.detail}" for r in rows if r.status in ("blocked", "failed", "unknown", "processing"))
        if partly:
            why = f"These platforms refuse the film and will get nothing: {why}. The others can be approved"
        after = f"See the reason of each platform in publish_report_{self.variant}.json." if self.approve else "Watch the film, then run again with --approve-publish."
        return {"status": status, "error_code": code, "detail": why, "variant": self.variant, "platforms": [r.model_dump() for r in rows],
                "note": f"Nothing was sent. {after}" if status == Status.HOLD else ""}

    def run(self) -> dict:
        """Stops at the first stage that does not pass, so a film that failed a gate is never packaged or sent. An error inside a stage
        ends up in report.json too, with the code of that stage. An approval is that last stage alone; it leaves report.json as it is, on HOLD."""
        if not self.approve:
            self.out.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self.out / "brief.json", self.b.model_dump(mode="json"))
        # the report of the film stays with the film
        report_file = self.out / (f"publish_report_{self.variant}.json" if self.approve else "draft_report.json" if self.draft else "report.json")
        begin = time.monotonic()
        E = ErrorCode
        six = (6, "draft", self.drafts, E.QUALITY_GATE) if self.draft else (6, "quality gates", self.gates, E.QUALITY_GATE)
        stages = [(0, "timing", self.resolve, E.TIMING_INVALID), (0, "routing", self.route, E.ENGINE_UNAVAILABLE),
                  (1, "storyboard", self.storyboard, E.STORYBOARD_INVALID), (2, "schedule", self.plan, E.SCHEDULE_INVALID),
                  (3, "shots", self.render, E.CLIP_INVALID), (4, "look", self.look, E.LOOK_INVALID), (5, "sound", self.sound, E.AUDIO_INVALID),
                  six, (7, "rules", self.rules, E.RULES), (8, "publish", self.publish, E.PUBLISH_FAILED)]
        if self.approve:
            stages = [(8, "publish", self.approved, E.PUBLISH_FAILED)]
        for n, name, fn, code in stages:
            at = time.monotonic()
            try:
                r = fn()
            except AudioDurationMismatchError as e:
                r = {"status": Status.FAIL, "error_code": E.AUDIO_LENGTH, "detail": str(e)}
            except (BackendError, ValueError, OSError, RuntimeError, subprocess.SubprocessError) as e:
                r = {"status": Status.FAIL, "error_code": code, "detail": str(e)}
            self.stages.append(Stage(**{"stage": n, "name": name, **r, "took_s": round(time.monotonic() - at, 2)}))
            if self.stages[-1].status != Status.PASS:
                break
        last = self.stages[-1]
        report = Report(brief=self.b.id, brief_sha256=self.brief_sha256(), status=last.status, error_code=last.error_code, variants=self.variants,
                        took_s=round(time.monotonic() - begin, 2),
                        stages=tuple(self.stages), forecast=structure_gate.FORECAST).model_dump(mode="json")
        if last.error_code != E.APPROVAL_STALE:  # the record of an approval that did send stays
            atomic_write_json(report_file, report)
        return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge autopilot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("brief", nargs="?", type=Path)
    ap.add_argument("--bible-dir", type=Path, default=None, help="directory generated by `reelforge produce-bible` containing brief.json + 5-piece bible")
    ap.add_argument("--demo", action="store_true", help="offline sample, no key, no GPU, no model")
    ap.add_argument("--style", default="", help="with --demo: apply a StylePack (see reelforge styles)")
    ap.add_argument("--template", metavar="TITLE", help="the sample storyboard with your title, as a start for your own brief.json")
    ap.add_argument("--topic", metavar="SUBJECT", help="a storyboard about this subject from the model in REELFORGE_LLM_BASE_URL, _MODEL and _API_KEY")
    ap.add_argument("--llm", action="store_true", help="with --template: a local model drafts the picture and cause texts in brief.json")
    ap.add_argument("--out", type=Path, default=Path("out/autopilot"))
    ap.add_argument("--ab", action="store_true", help="make both films, one per hook")
    ap.add_argument("--submit", action="store_true", help="allow engines that use a cloud account, credits or a GPU")
    ap.add_argument("--prefer-ai", action="store_true", help="allow AI video upgrade even on native 2D StylePacks when --submit and a live video engine are active")
    ap.add_argument("--confirm-rights", action="store_true", help="Owner-only explicit confirmation to honour Commercial-Override declarations for L3 models")
    ap.add_argument("--variant", choices=("A", "B"), default="A", help="the film to make, or with --ab the one that goes into the package")
    ap.add_argument("--approve-publish", action="store_true", help="after a run that ended with HOLD: send that very film to every platform whose token is set")
    ap.add_argument("--force-republish", action="store_true", help="send again although a receipt says this film was sent")
    ap.add_argument("--draft", action="store_true", help="draft_A.mp4 with a short side of 540, from the finished shots; no gates, no package")
    ap.add_argument("--encoder", choices=(hardware.SOFTWARE, "auto"), help="auto: a hardware encoder that passes its test. Default: libx264 for the film, auto for a draft")
    ap.add_argument("--auto-clean", action="store_true", help="quarantine safe scratch/temp/excess backups in --out after a successful run")
    fal_video.add_options(ap)
    memory.add_option(ap)
    a = ap.parse_args(argv)
    if sum(map(bool, (a.brief, a.bible_dir, a.demo, a.template, a.topic))) != 1:
        ap.error("give a brief, --bible-dir, --demo, --template or --topic")
    if a.approve_publish and (a.demo or a.template):
        ap.error("sample material is never published; edit brief.json and run it as your own brief")
    if a.approve_publish and a.draft:
        ap.error("a draft is never published")
    if a.approve_publish and a.topic:
        ap.error("a model wrote these texts; read brief.json and run it as your own brief before you publish")
    if a.topic and (a.out / "brief.json").exists():
        ap.error(f"{a.out} already holds a brief; go on with {a.out / 'brief.json'}, or choose another --out for a new plan")
    if a.llm and not a.template:
        ap.error("--llm needs --template")
    if a.style and not a.demo:
        ap.error("--style needs --demo")
    notes = []
    if memory.use(a.memory_profile):
        print(f"memory profile {memory.describe()}")
    try:
        if a.topic:
            from reelforge.planner.topic import plan_topic
            brief, notes = plan_topic(a.topic)
        elif a.bible_dir:
            bdir = Path(a.bible_dir)
            req_files = ("01_SCREENPLAY.md", "02_SCRIPT.md", "03_STORYBOARD.json", "04_BLENDER_STAGE.json", "05_VIRAL_BENCHMARK_AUDIT.json", "brief.json")
            missing = [f for f in req_files if not (bdir / f).is_file()]
            if missing:
                raise ValueError(f"--bible-dir missing required production bible files: {missing}")
            brief = Brief.model_validate_json((bdir / "brief.json").read_bytes())
        else:
            brief = (from_llm if a.llm else from_template)(a.template) if a.template else from_demo(a.style) if a.demo else Brief.model_validate_json(a.brief.read_bytes())
        r = Autopilot(brief, a.out, ab=a.ab, submit=a.submit, approve_publish=a.approve_publish, variant=a.variant, force_republish=a.force_republish,
                      draft=a.draft, encoder=a.encoder, paid=fal_video.options(a), prefer_ai=a.prefer_ai, confirm_rights=a.confirm_rights).run()
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    for s in r["stages"]:
        text = s.get("detail") or "; ".join(f"{k}: {v}" for k, v in s.get("waiting", {}).items()) or s.get("note", "")
        print(f"{s['stage']} {s['name']:<14}{s['status']:<8}{s['took_s']:>6.2f} s  {' '.join(x for x in (s['error_code'], text) if x)}".rstrip())
    if a.topic:
        print("\n".join([*notes, f"A language model wrote this plan. Check its facts and texts in {a.out / 'brief.json'}, then run that file."]))
    if a.template:
        print(f"This is sample material with your title. Write your own shots in {a.out / 'brief.json'}, then run that file.")
    report = f"publish_report_{a.variant}.json" if a.approve_publish else "draft_report.json" if a.draft else "report.json"
    print(f"{r['status']} in {r['took_s']} s{'' if r['error_code'] == ErrorCode.APPROVAL_STALE else f', see {a.out / report}'}")
    ok = r["status"] in ("PASS", "HOLD")
    if ok or a.auto_clean or os.environ.get("REELFORGE_AUTO_CLEAN"):
        from reelforge.clean import AutoCleanPolicy, auto_clean_workspace
        ac_enabled = bool(a.auto_clean or os.environ.get("REELFORGE_AUTO_CLEAN", "").strip().lower() in ("1", "true", "yes", "on"))
        ac = auto_clean_workspace(a.out, AutoCleanPolicy(enabled=ac_enabled), succeeded=ok)
        if not ac.get("skipped") and ac.get("moved"):
            print(f"Auto-clean quarantined {len(ac['moved'])} files -> {ac['run_id']}")
    return 0 if ok else 2 if r["status"] == "WAITING" else 1


if __name__ == "__main__":
    sys.exit(main())
