"""Export ReelForge timelines to OpenCut project JSON and Remotion composition inputProps JSON.

Complements OTIO / FCPXML 1.10 (`reelforge/export/bundle.py`) with modern web-native OSS editors:
  - OpenCut (open-source browser NLE track/element project schema)
  - Remotion (React frame-accurate video composition inputProps JSON)

Both exporters enforce split audio stems (voice, bed, foley) and emit an explicit `lost` list for features not represented natively.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from reelforge.export.base import Edit, Exporter
from reelforge.media import atomic_write_json
from reelforge.post.master_assembler import Timeline


class OpencutExporter(Exporter):
    name = "opencut"

    def write(self, edit: Edit, folder: Path) -> str:
        fps = edit.fps
        tracks: list[dict[str, Any]] = [
            {
                "id": "track_video_1",
                "name": "Video",
                "type": "video",
                "elements": [
                    {
                        "id": f"el_{s.id}",
                        "type": "video",
                        "name": s.id,
                        "mediaSource": s.media.url,
                        "startTime": round(s.first / fps, 6),
                        "duration": round(s.frames / fps, 6),
                        "trimStart": round(s.trim / fps, 6),
                    }
                    for s in edit.shots
                ],
            }
        ]
        total_s = round(edit.total_frames / fps, 6)
        for st in edit.stems:
            tracks.append({
                "id": f"audio_{st.role}",
                "name": st.role,
                "type": "audio",
                "elements": [{"id": f"el_{st.role}", "type": "audio", "name": st.role, "mediaSource": st.media.url, "startTime": 0.0, "duration": total_s}],
            })
        if edit.subtitles:
            tracks.append({"id": "track_subtitles", "name": "Subtitles", "type": "subtitles", "source": edit.subtitles})
        filename = f"{edit.name}.opencut.json"
        atomic_write_json(folder / filename, {
            "schema": "opencut.project.v1",
            "generator": "reelforge",
            "name": edit.name,
            "canvas": {"width": edit.width, "height": edit.height, "fps": fps},
            "duration": total_s,
            "tracks": tracks,
        })
        return filename


class RemotionExporter(Exporter):
    name = "remotion"

    def write(self, edit: Edit, folder: Path) -> str:
        filename = f"{edit.name}.remotion.json"
        atomic_write_json(folder / filename, {
            "schema": "reelforge.remotion.props.v1",
            "compositionId": edit.name,
            "width": edit.width,
            "height": edit.height,
            "fps": edit.fps,
            "durationInFrames": edit.total_frames,
            "sequences": [
                {"id": s.id, "from": s.first, "durationInFrames": s.frames, "src": s.media.url, "startFrom": s.trim}
                for s in edit.shots
            ],
            "stems": {st.role: st.media.url for st in edit.stems},
            "subtitles": edit.subtitles or None,
        })
        return filename


def to_opencut(tl: Timeline, *, voice: Path | None = None, bed: Path | None = None, foley: Path | None = None,
               project_name: str = "ReelForge Export") -> tuple[dict[str, Any], list[str]]:
    """Convert a ReelForge Timeline into an OpenCut-compatible multi-track JSON project."""
    fps = tl.fps
    lost: list[str] = []
    if tl.look:
        lost.append("timeline.look (LUT and grain are not imported by OpenCut JSON; apply in NLE grade track)")
    video_elements = []
    for c in tl.cuts:
        if c.transition:
            lost.append(f"cut {c.id}: transition {c.transition.kind} ({c.transition.frames}f) exported as hard cut")
        if getattr(c, "speed_ramp", None) is not None:
            lost.append(f"cut {c.id}: speed_ramp {c.speed_ramp.curve} exported at 1x speed")
        if c.matte is not None:
            lost.append(f"cut {c.id}: foreground matte {c.matte.name} is flattened in OpenCut JSON")
        video_elements.append({
            "id": f"el_{c.id}",
            "type": "video",
            "name": c.id,
            "mediaSource": Path(c.source).as_posix(),
            "startTime": round(c.first / fps, 6),
            "duration": round((c.last - c.first + 1) / fps, 6),
            "trimStart": round(c.trim / fps, 6),
            "camera": c.camera,
        })
    if getattr(tl, "split_stream", None) is not None:
        lost.append(f"timeline.split_stream ({tl.split_stream.position}, {tl.split_stream.ratio:.0%}) is not represented in OpenCut JSON")
    if getattr(tl, "brand", None) is not None:
        lost.append("timeline.brand (watermark/end card) is not represented in OpenCut JSON")
    if getattr(tl, "chapters", ()):
        lost.append(f"timeline.chapters ({len(tl.chapters)} markers) are not represented in OpenCut JSON")

    text_elements = []
    for i, card in enumerate(tl.cards, 1):
        if card.layer == "behind_subject":
            lost.append(f"card_{i}: behind_subject matte compositing is flattened to top text track in OpenCut JSON")
        text_elements.append({
            "id": f"card_{i}",
            "type": "text",
            "content": card.text or "(karaoke_words)",
            "startTime": round(card.first / fps, 6),
            "duration": round((card.last - card.first + 1) / fps, 6),
            "position": card.position,
            "color": card.color,
            "backing": card.backing,
            "mode": card.mode,
        })

    tracks: list[dict[str, Any]] = [
        {"id": "track_video_1", "name": "Video", "type": "video", "elements": video_elements},
    ]
    if text_elements:
        tracks.append({"id": "track_text_1", "name": "Captions", "type": "text", "elements": text_elements})
    total_s = round(tl.total_frames / fps, 6)
    for stem_id, stem_name, stem_path in (("audio_voice", "Voice", voice), ("audio_bed", "Music Bed", bed), ("audio_foley", "Foley", foley)):
        if stem_path is not None:
            tracks.append({
                "id": stem_id,
                "name": stem_name,
                "type": "audio",
                "elements": [{"id": f"el_{stem_id}", "type": "audio", "name": stem_name, "mediaSource": Path(stem_path).as_posix(), "startTime": 0.0, "duration": total_s}],
            })

    project = {
        "schema": "opencut.project.v1",
        "generator": "reelforge",
        "name": project_name,
        "canvas": {"width": tl.width, "height": tl.height, "fps": fps},
        "duration": total_s,
        "tracks": tracks,
    }
    return project, lost


def to_remotion_props(tl: Timeline, *, voice: Path | None = None, bed: Path | None = None, foley: Path | None = None,
                      composition_id: str = "ReelForgeShort") -> tuple[dict[str, Any], list[str]]:
    """Convert a ReelForge Timeline into Remotion composition inputProps JSON (frame-exact)."""
    lost: list[str] = []
    sequences = [
        {
            "id": c.id,
            "from": c.first,
            "durationInFrames": c.last - c.first + 1,
            "src": Path(c.source).as_posix(),
            "startFrom": c.trim,
            "transition": c.transition.model_dump(mode="json") if c.transition else None,
            "camera": c.camera,
        }
        for c in tl.cuts
    ]
    overlays = [
        {
            "from": card.first,
            "durationInFrames": card.last - card.first + 1,
            "text": card.text,
            "position": card.position,
            "size": card.size,
            "color": card.color,
            "backing": card.backing,
            "wordMotion": card.word_motion,
            "mode": card.mode,
            "layer": card.layer,
        }
        for card in tl.cards
    ]
    props = {
        "schema": "reelforge.remotion.props.v1",
        "compositionId": composition_id,
        "width": tl.width,
        "height": tl.height,
        "fps": tl.fps,
        "durationInFrames": tl.total_frames,
        "look": tl.look.model_dump(mode="json") if tl.look else None,
        "sequences": sequences,
        "overlays": overlays,
        "stems": {
            "voice": Path(voice).as_posix() if voice else None,
            "bed": Path(bed).as_posix() if bed else None,
            "foley": Path(foley).as_posix() if foley else None,
        },
    }
    if tl.look and tl.look.grain > 0:
        lost.append("look.grain requires a Remotion noise overlay component to match FFmpeg film grain")
    if tl.look and tl.look.lut:
        lost.append("look.lut is passed as metadata; apply LUT shader/filter in Remotion")
    if any(c.transition for c in tl.cuts):
        lost.append("cut transitions are exported as metadata and render as hard cuts in default ReelForgeShort")
    if any(card.layer == "behind_subject" for card in tl.cards):
        lost.append("behind_subject matte sandwich compositing is flattened to top overlay in default ReelForgeShort")
    if any(card.mode == "karaoke" for card in tl.cards):
        lost.append("karaoke word-level pop/highlight timings require separate words.json rendering in Remotion")
    if any(getattr(c, "speed_ramp", None) is not None for c in tl.cuts):
        lost.append("cut speed_ramp time-warping is exported at 1x speed in default ReelForgeShort")
    if getattr(tl, "split_stream", None) is not None:
        lost.append("timeline.split_stream secondary video track is not composited in default ReelForgeShort")
    if getattr(tl, "brand", None) is not None:
        lost.append("timeline.brand watermark/end card is not rendered in default ReelForgeShort")
    if getattr(tl, "chapters", ()):
        lost.append(f"timeline.chapters ({len(tl.chapters)} markers) are not represented in Remotion inputProps")
    return props, lost


def to_remotion_props_v2(
    *,
    width: int,
    height: int,
    fps: int,
    duration_frames: int,
    camera_keyframes: list[dict[str, float]],
    shot_recipes: list[dict[str, Any]] | None = None,
    spring_curves: dict[str, dict[str, Any]] | None = None,
    composition_id: str = "ReelForgeShotcraft",
) -> dict[str, Any]:
    """Build pure-data Remotion v2 inputProps JSON (cameraKeyframes, springCurves, shotRecipes; zero runtime bundled)."""
    return {
        "schema": "reelforge.remotion.props.v2",
        "compositionId": composition_id,
        "width": int(width),
        "height": int(height),
        "fps": int(fps),
        "durationInFrames": int(duration_frames),
        "cameraKeyframes": list(camera_keyframes),
        "springCurves": dict(spring_curves or {}),
        "shotRecipes": list(shot_recipes or []),
    }


def write_web_exports(tl: Timeline, out_dir: Path, *, voice: Path | None = None, bed: Path | None = None, foley: Path | None = None) -> dict[str, Any]:
    """Write both opencut_project.json and remotion_props.json into out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    oc, oc_lost = to_opencut(tl, voice=voice, bed=bed, foley=foley)
    rm, rm_lost = to_remotion_props(tl, voice=voice, bed=bed, foley=foley)
    atomic_write_json(out_dir / "opencut_project.json", oc)
    atomic_write_json(out_dir / "remotion_props.json", rm)
    return {"files": ["opencut_project.json", "remotion_props.json"], "lost": {"opencut": oc_lost, "remotion": rm_lost}}
