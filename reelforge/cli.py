"""reelforge: one entry point for every tool.

  reelforge backends                               list backends, what they render and whether they can run here
  reelforge styles [--json] [--style NAME]         list declarative visual/audio StylePacks and honesty tiers
  reelforge lock START [END]                       print the "frames" object of a job, with hashes
  reelforge plan BACKEND JOB.json                  validate offline; prints workflow, spec or command
  reelforge submit BACKEND JOB.json --out DIR      render, or write the Colab bundle
  reelforge assemble TIMELINE.json --out FILM.mp4  frame-exact master with measured text contrast
      --voice VOICE.wav --words words.json          narration over the timeline's audio, and karaoke captions
      --caption-style bold_pop                      outlined captions whose spoken word pops up
  reelforge subtitles words.json --out DIR         .srt and .ass files
  reelforge autopilot BRIEF.json --out DIR         brief to publishing package, all gates; --demo runs offline
  reelforge autopilot --topic "SUBJECT" --out DIR  the same from a subject, planned by the language model you set up
  reelforge create --topic "T" | --script S --out DIR  one-command HOLD film from topic or script (offline or cloud)
  reelforge novel2series NOVEL.md --out DIR        compile long-form manuscript into SeriesBible + ep_01..ep_N HOLD briefs
  reelforge publish --video FILM.mp4 --platforms A,B --meta META.json   checks and package; sends only with --approve-publish
  reelforge hooks BRIEF.json --axes AXES.json --out DIR   one brief per hook variant, each against the same control
  reelforge hook-gate FILM.mp4 --timeline T.json   what the first 3 seconds show and say
  reelforge compose pip | split A B --out CLIP.mp4   two pictures in one, as a clip for a timeline
  reelforge clip FILM.mp4 --out DIR                the most promising parts of a long film, as files
  reelforge trim-silence FILM.mp4 --out DIR        cut the pauses out of picture, sound and words.json at once
  reelforge reframe FILM.mp4 --out VERTICAL.mp4    wide to 9:16, following one face
  reelforge beatsync MUSIC [--brief B --brief-out C]  find beats and move cuts onto them
  reelforge covers FILM.mp4 --out DIR              five cover suggestions to choose from
  reelforge analytics EXPORT.csv ... --out DIR     summary of platform exports, and A against B
  reelforge export TIMELINE.json --out DIR         cuts, separate sound tracks and subtitles for Premiere Pro, DaVinci Resolve, Final Cut Pro
  reelforge clean DIR                              list old run records, caches and leftovers; --apply deletes them
  reelforge voice install                          a Mandarin and English voice on this machine, no account; then: voice say "TEXT" --out V.wav
  reelforge transcribe FILM.mp4 --out DIR          words.json and .srt from a recording
  reelforge skills install --dest DIR              copy the manuals for AI agents to a folder; overwrites nothing
  reelforge viral-plan --topic "T" --out DIR       zero-to-viral blueprint (brief, A/B hooks, Foley cue sheet)
  reelforge sfx --kind K --out CUE.wav             procedural bandpass micro-SFX & seamless loop checker
  reelforge safezone --timeline T.json             5-platform 9:16 UI safe-zone occlusion gate
  reelforge audit-production PLAN.json             pre-spend rhythm, Foley realism, prompt & Flow/Colab CPM audit
  reelforge audio-realism --stem S.wav --material M  check physical Foley loudness, wrong proxies & 80Hz HPF
  reelforge rhythm VIDEO.mp4 | --brief BRIEF.json  anti-repetition monotony & scroll-stop pacing gate
  reelforge lint-rules [--prompt T] [--brief B]    enforceable prompt, cause & web_renderer determinism checks
  reelforge schema brief | timeline | job | words  print authoritative JSON Schema so agents never guess fields
  reelforge longform assemble|chapters|repurpose ...  16:9 multi-chapter long-form assembly & clip-first shorts repurpose
  reelforge ideate --topic "T" --out DIR           4-role creative studio (short/long, 6 tracks, A/B hooks, prompt packs)
  reelforge analyze-ref VIDEO.mp4                  local-only numeric reference structure blueprint (zero crawling/copying)
  reelforge benchmark VIDEO.mp4 [--timeline T.json] 12-gate track alignment & face-card occlusion check (UNVERIFIED forecast)
  reelforge benchmark-style --style ID [--video V]  7-track viral style benchmarks & 6-axis >= 85 anti-toy visual excellence gate
  reelforge cloud-recipe --style ID --target colab|flow --out DIR  generate Colab Cycles GPU / ComfyUI & Flow 2K+Omni/Veo recipes
  reelforge styles-matrix [--category C] [--compose E]  100-style composable cinema, papercraft, 3DGS & Shotcraft visual matrix
  reelforge shotcraft [PLAN.json --out CLIP.mp4]    36 Shot Recipes, One-Take continuous camera & deterministic HTML-to-Video
  reelforge blender-stage SPEC.json --out DIR       Blender-in-the-Loop + Blender MCP 4-mode bridge (BLACKMAN_HARRIS + PBR Neutral)
  reelforge anti-slop --video FILM.mp4 [--strict]   5-dimension pure-CPU anti-AI-slop aesthetic hard gate
  reelforge enhance-stage CLIP.mp4 --out DIR        SAM 3 (L2 gated) + Real-ESRGAN (L1) enhance/matte cloud & CPU fallback bridge
  reelforge produce-bible --topic "T" --out DIR     5-piece Production Bible + custom --viral-corpus audit & autopilot brief.json
  reelforge calibrate --reports DIR --analytics A  fit channel structural targets from real exports (requires n >= 20)
  reelforge route [--kind video] [--no-local-gpu]  inspect engine routing and local GPU isolation lock
  reelforge screen IN.mp4 -o OUT.mp4               Tella-style audio-preserving screen composer (zoom, PiP, -14 LUFS)
  reelforge localize SRC --target-lang ja --out D  isochronous dubbing & subtitle localization (atempo clamped [0.85, 1.25])
  reelforge lip-sync VIDEO.mp4 [--strict-naturalness]  CPU mouth-activity, RANSAC liveliness, 8 kHz air & b/p/m sync check
  reelforge talking-portrait plan|submit SPEC.json --manifest M.json  ComfyUI 14B InfiniteTalk / Wan2.2-S2V planner & runner
  reelforge doc-timeline validate|assemble DOC.json --out FILM.mp4    Audio-first J/L-cut validator & Room Tone mixer
  reelforge shorts-rhythm VIDEO.mp4 [--timeline T.json]               Short-form groove, beat-snap & 1.00x speed QA gate
  reelforge color-truth VIDEO.mp4 [--timeline T.json]                 Float32 D65 CIELAB dE00 & motion-immune flash jump gate
  reelforge motion-bridge render SPEC.json --out CLIP.mp4             Declarative frameless subtitles & clamped camera envelope
  reelforge director run|status|verify PROJECT.json --out DIR         7-stage SHA256-chained Director state machine (HOLD lock)
  reelforge comfy-stack plan|verify|mount-yaml|audit --manifest M.json  comfy-stack-manifest/v1 rights, space & mount manager
  reelforge broll TIMELINE.json --broll-dir DIR --out OUT.json  insert B-Roll over long talking cuts (0-frame lip-sync)
  reelforge init [--out FILE]                      detect cross-hardware tier and configured cloud lanes
  reelforge harness setup --root DIR [--apply]     register MCP + skills safely across AI harnesses (dry-run default)
  reelforge doctor [--json]                        find a broken install, missing tools and missing tokens
  reelforge studio --root DIR                      look at films and reports in the browser and run a brief again; this machine only, cannot publish
  reelforge mcp --root DIR                         six tools for AI agents over MCP; they prepare and check, and cannot publish
  reelforge --version
  reelforge fx | manim | diffusers | comfy-queue | llm | copy | vqa | structure ...   the tool's own options; add --help
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

from reelforge import __version__

TOOLS = {"fx": "backends.threejs_fx", "manim": "backends.manim_fx", "diffusers": "backends.diffusers_local", "comfy-queue": "backends.comfy_local",
         "llm": "backends.local_llm_router", "copy": "qa.declarative_eval", "vqa": "qa.vqa_gate", "structure": "qa.structure_gate",
         "retention": "qa.viral_retention_gate", "doctor": "doctor", "publish": "publish.cli", "autopilot": "pipeline.autopilot",
         "subtitles": "post.subtitles", "mcp": "mcp_server", "clip": "clip.clipper", "reframe": "clip.reframe",
         "beatsync": "clip.beatsync", "covers": "post.cover_picker", "analytics": "analytics.ingest", "skills": "skills",
         "hooks": "planner.hooks", "hook-gate": "qa.hook_gate", "compose": "post.compose",
         "trim-silence": "clip.silence", "export": "export.bundle", "studio": "studio.server",
         "clean": "clean", "voice": "audio.voice_setup", "transcribe": "audio.transcribe",
         "audio-realism": "qa.audio_realism_gate", "rhythm": "qa.visual_rhythm_gate",
         "lint-rules": "qa.enforced_rules", "viral-plan": "planner.viral_blueprint",
         "sfx": "audio.sfx_synth", "safezone": "qa.safezone_gate",
         "audit-production": "qa.production_audit",
         "longform": "post.longform", "ideate": "crew.ideation",
         "screen": "post.screen_composer", "localize": "audio.localize",
         "lip-sync": "qa.lip_sync_gate", "broll": "post.broll",
         "init": "profile", "harness": "harness", "styles": "styles",
         "novel2series": "planner.novel2series",
         "benchmark-style": "benchmark.visual_excellence",
         "cloud-recipe": "backends.cloud_recipes",
         "styles-matrix": "styles_matrix",
         "shotcraft": "motion.shotcraft",
         "blender-stage": "backends.blender_stage",
         "anti-slop": "qa.anti_slop",
         "enhance-stage": "backends.enhance_stage",
         "produce-bible": "planner.production_bible",
         "talking-portrait": "backends.talking_portrait",
         "doc-timeline": "post.doc_timeline",
         "shorts-rhythm": "qa.shorts_rhythm_gate",
         "color-truth": "qa.color_truth_gate",
         "motion-bridge": "post.motion_bridge",
         "director": "director.studio",
         "comfy-stack": "backends.comfy_stack",
         "sota-gate": "qa.v8_sota_gates",
         "sota-stack": "backends.sota_2027_router"}


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    if argv == ["--version"]:
        print(__version__)
        return 0
    prev_gpu_env = None
    prev_cuda_env = None
    prev_gpu_flag = None
    no_gpu_flag = "--no-local-gpu" in argv and (not argv or argv[0] != "route")
    if no_gpu_flag:
        prev_gpu_env = os.environ.get("REELFORGE_DISABLE_LOCAL_GPU")
        prev_cuda_env = os.environ.get("CUDA_VISIBLE_DEVICES")
        os.environ["REELFORGE_DISABLE_LOCAL_GPU"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        try:
            from reelforge.backends.registry import local_gpu_disabled as _lgd
            from reelforge.backends.registry import set_disable_local_gpu as _set_lgd
            prev_gpu_flag = _lgd()
            _set_lgd(True)
        except Exception:
            prev_gpu_flag = None
        argv = [x for x in argv if x != "--no-local-gpu"]
    try:
        return _dispatch(argv)
    finally:
        if no_gpu_flag:
            if prev_gpu_env is None:
                os.environ.pop("REELFORGE_DISABLE_LOCAL_GPU", None)
            else:
                os.environ["REELFORGE_DISABLE_LOCAL_GPU"] = prev_gpu_env
            if prev_cuda_env is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cuda_env
            if prev_gpu_flag is not None:
                try:
                    from reelforge.backends.registry import set_disable_local_gpu as _set_lgd
                    _set_lgd(bool(prev_gpu_flag))
                except Exception:
                    pass


def _dispatch(argv: list[str]) -> int:
    if argv and argv[0] == "schema":
        from reelforge.qa.enforced_rules import main_schema
        return main_schema(argv[1:])
    if argv and argv[0] == "analyze-ref":
        from reelforge.qa.viral_benchmark import main_analyze_ref
        return main_analyze_ref(argv[1:])
    if argv and argv[0] == "benchmark":
        from reelforge.qa.viral_benchmark import main_benchmark
        return main_benchmark(argv[1:])
    if argv and argv[0] == "calibrate":
        from reelforge.qa.viral_benchmark import main_calibrate
        return main_calibrate(argv[1:])
    if argv and argv[0] == "colab-pack":
        from reelforge.backends.colab import main_pack
        return main_pack(argv[1:])
    if argv and argv[0] == "colab-import":
        from reelforge.backends.colab import main_import
        return main_import(argv[1:])
    if argv and argv[0] in TOOLS:
        return importlib.import_module(f"reelforge.{TOOLS[argv[0]]}").main(argv[1:])
    # imported here, so that "reelforge doctor" still runs when OpenCV or another dependency is broken
    from reelforge import hardware, memory, plugins
    from reelforge.backends import fal_video
    from reelforge.backends.base import BackendError, JobSpec, StartEndFrameSpec
    from reelforge.backends.registry import BACKENDS, backend, local_gpu_disabled, ready, route_candidates
    from reelforge.post.master_assembler import PRESETS as CAPTION_PRESETS
    plugins.load()
    ap = argparse.ArgumentParser(prog="reelforge", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    sub.add_parser("backends")
    p_route = sub.add_parser("route", help="show backend routing and local GPU isolation status")
    p_route.add_argument("--kind", choices=("video", "fx", "scene3d", "all"), default="all")
    p_route.add_argument("--no-local-gpu", action="store_true", help="skip all lane=='local_gpu' backends")
    p = sub.add_parser("lock")
    p.add_argument("start", type=Path)
    p.add_argument("end", type=Path, nargs="?")
    for cmd in ("plan", "submit"):
        p = sub.add_parser(cmd)
        p.add_argument("backend", choices=BACKENDS)
        p.add_argument("job", type=Path)
        p.add_argument("--out", type=Path, default=Path("out"))
        fal_video.add_options(p)
    p = sub.add_parser("create", help="create a full HOLD film from a topic or script in one command")
    src_group = p.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--topic", help="topic string to ideate and render offline or via configured LLM")
    src_group.add_argument("--script", help="Markdown/dialogue/JSON script text or path to a script file")
    p.add_argument("--title", default="", help="optional film title override (with --script)")
    p.add_argument("--style", default="vox_documentary", help="StylePack id or alias (default: vox_documentary)")
    p.add_argument("--aspect", choices=("9:16", "16:9", "1:1"), default="9:16", help="output aspect ratio")
    p.add_argument("--pacing", choices=("steady", "accelerating", "wave_pulse"), default="accelerating", help="shot pacing curve (with --script)")
    p.add_argument("--taste", type=Path, default=None, help="optional YAML/JSON TasteProfile path")
    p.add_argument("--voice", default="", help="optional voice provider (e.g. silent, kokoro, auto) or voice id")
    p.add_argument("--seconds", type=float, default=24.0, help="target runtime in seconds (with --topic)")
    p.add_argument("--out", type=Path, default=Path("out/create"), help="output folder")
    p.add_argument("--ab", action="store_true", help="render both A and B hook variants")
    p.add_argument("--submit", action="store_true", help="allow configured cloud or GPU engines")
    p.add_argument("--draft", action="store_true", help="render fast 540p draft without QA gates")
    p.add_argument("--no-local-gpu", action="store_true", help="disable all local GPU lanes")
    p = sub.add_parser("assemble")
    p.add_argument("timeline", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--voice", type=Path, help="narration, at most as long as the film; the audio of the timeline becomes the music under it")
    p.add_argument("--words", type=Path, help="words.json: burn karaoke captions into the bottom of the picture")
    p.add_argument("--caption-style", choices=tuple(CAPTION_PRESETS), help="look of the captions from --words")
    p.add_argument("--encoder", choices=(hardware.SOFTWARE, "auto"), default=hardware.SOFTWARE, help="auto: a hardware encoder that passes its test, else libx264")
    memory.add_option(p)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "backends":
            r = {k: {"runs": b.runs, "needs": b.needs, "lane": b.lane or k, "ready": ready(k)} for k, b in BACKENDS.items()}
        elif a.cmd == "route":
            locked = local_gpu_disabled() or a.no_local_gpu
            kinds = ("video", "fx", "scene3d") if a.kind == "all" else (a.kind,)
            r = {
                "local_gpu_locked": locked,
                "routes": {k: route_candidates(k, disable_local_gpu=locked) for k in kinds},
            }
        elif a.cmd == "lock":
            r = StartEndFrameSpec.lock(a.start, a.end).model_dump(mode="json")
        elif a.cmd == "create":
            from reelforge.api import Studio as StudioSDK
            studio_sdk = StudioSDK(a.out.parent, hw={"effective_local_tier": "cpu"})
            if a.script is not None:
                cand_script = Path(a.script)
                script_in: str | Path = cand_script if ("\n" not in a.script and cand_script.is_file()) else a.script
                r = studio_sdk.from_script(
                    script_in,
                    out=a.out,
                    title=a.title,
                    style=a.style,
                    aspect=a.aspect,
                    pacing=a.pacing,
                    taste=a.taste,
                    voice=a.voice,
                    ab=a.ab,
                    submit=a.submit,
                    draft=a.draft,
                )
            else:
                r = studio_sdk.make(
                    a.topic,
                    out=a.out,
                    style=a.style,
                    aspect=a.aspect,
                    taste=a.taste,
                    voice=a.voice,
                    seconds=a.seconds,
                    ab=a.ab,
                    submit=a.submit,
                    draft=a.draft,
                )
            print(json.dumps(r, ensure_ascii=False, indent=1))
            status = r.get("status", "")
            return 0 if status in ("PASS", "HOLD") else 2 if status == "WAITING" else 1
        elif a.cmd == "assemble":
            from reelforge.post.master_assembler import Timeline, assemble, narrated
            memory.use(a.memory_profile)
            if a.caption_style and not a.words:
                raise ValueError("--caption-style needs --words")
            tl = Timeline.model_validate_json(a.timeline.read_bytes())
            tl, sound = narrated(tl, a.out, a.voice, a.words, a.caption_style and {"preset": a.caption_style}) if a.voice or a.words else (tl, {})
            r = assemble(tl, a.out, encoder=a.encoder) | sound
        else:
            r = getattr(backend(a.backend, a.out, fal_video.options(a)), a.cmd)(JobSpec.model_validate_json(a.job.read_bytes())).model_dump(mode="json")
    except (BackendError, ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
