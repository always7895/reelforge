"""Hand a timeline over to an editing program: cuts, in points, separate sound tracks and an .srt file. One way, and not everything.

  reelforge export TIMELINE.json --out DIR [--to otio,fcpxml] [--voice V.wav] [--bed MUSIC.wav] [--foley FX.wav] [--words words.json] [--absolute-paths]

Premiere Pro and DaVinci Resolve read .otio, Final Cut Pro and DaVinci Resolve read .fcpxml. Every sound track becomes a WAV of its own in DIR/audio, as
long as the film. A finished mix is refused, because nobody can take it apart again. For film_A.timeline.json of autopilot the tracks and the words are found
by themselves. The clips are copied to DIR/media and named by relative paths, so the folder can move and no path of this computer is written anywhere;
--absolute-paths leaves them where they are and names them in full.

export_report.json lists under "lost" what does not come along, such as text cards, colour, grain and transitions.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import wave
from collections.abc import Sequence
from pathlib import Path
from urllib.parse import quote

from reelforge import plugins
from reelforge.audio.words import Words
from reelforge.media import AudioDurationMismatchError, Encoder, atomic_write_json, atomic_write_text, audio_seconds, probe, run, tool
from reelforge.post.master_assembler import PRESETS, Timeline
from reelforge.post.subtitles import srt

from .base import Edit, Exporter, Media, Shot, Stem
from .fcpxml import FcpxmlExporter
from .opencut_remotion import OpencutExporter, RemotionExporter
from .otio import OtioExporter

EXPORTERS: dict[str, type[Exporter]] = {"otio": OtioExporter, "fcpxml": FcpxmlExporter, "opencut": OpencutExporter, "remotion": RemotionExporter}
STEMS = ("voiceover", "bed", "foley")
REPORT = "export_report.json"
NOTE = "A one-way hand-over of cuts, sound tracks and subtitles, not a lossless copy. The film that ReelForge assembles looks different; see lost."


def lost(tl: Timeline, stems: Sequence[Stem]) -> list[dict[str, str]]:
    """What no format gets, because an Edit does not hold it. Files are named without their folder."""
    out = []
    for c in tl.cards:
        where = f"frames {c.first} to {c.last}"
        if c.mode == "karaoke":
            look = {"backing": c.backing, "word_motion": c.word_motion}
            style = next((name for name, p in PRESETS.items() if look.items() <= p.items()), c.backing)
            out.append({"feature": f"captions {style}", "detail": f"{where}: word highlight, word motion, backing and measured contrast. The .srt has plain text and times"})
            if c.second_line:
                out.append({"feature": "second caption line", "detail": f"{where}: {c.second_line}"})
        else:
            out.append({"feature": "text card", "detail": f"{where}: {c.text}"})
            if c.layer == "behind_subject":
                out.append({"feature": "behind_subject matte compositing", "detail": f"{where}: sandwich foreground alpha matte cannot be exported"})
    for c in tl.cuts:
        if kind := c.transition.kind if c.transition else c.enter if c.enter != "cut" else "":
            out.append({"feature": f"transition {kind}", "detail": f"into {c.id}: exported as a hard cut"})
        if getattr(c, "speed_ramp", None) is not None:
            out.append({"feature": f"speed_ramp {c.speed_ramp.curve}", "detail": f"on {c.id}: analytical speed ramp exported at 1x speed"})
        if c.matte is not None:
            out.append({"feature": "foreground matte", "detail": f"on {c.id}: {c.matte.name} is not linked in NLE timeline"})
    if getattr(tl, "split_stream", None) is not None:
        out.append({"feature": "split_stream", "detail": f"{tl.split_stream.position} ({tl.split_stream.ratio:.0%}) secondary stream is not exported"})
    if getattr(tl, "brand", None) is not None:
        out.append({"feature": "brand overlay", "detail": "watermark and end card are not exported"})
    if getattr(tl, "chapters", ()):
        out.append({"feature": "chapters", "detail": f"{len(tl.chapters)} chapter markers are not exported"})
    if tl.look and tl.look.lut:
        out.append({"feature": "colour table", "detail": tl.look.lut.name if isinstance(tl.look.lut, Path) else tl.look.lut})
    if tl.look and tl.look.grain:
        out.append({"feature": "grain", "detail": f"{tl.look.grain:g}"})
    if stems:
        out.append({"feature": "sound mix", "detail": "ducking of the bed, limiter and loudness master. The tracks have the levels of their files"})
    return out


def found(timeline: Path) -> dict:
    """Tracks and words that autopilot left next to its timeline, as arguments of export(). Empty for any other timeline."""
    m, brief = re.fullmatch(r"film_([AB])\.timeline\.json", timeline.name), timeline.with_name("brief.json")
    if not m or not brief.is_file():
        foley = timeline.with_name("foley.wav")
        return {"stems": {"foley": foley}} if foley.is_file() else {}
    from reelforge.pipeline.autopilot import Brief
    from reelforge.pipeline.timing import resolve_timing
    b, v = Brief.model_validate_json(brief.read_bytes()), m[1]
    if b.audio:
        bed_path = b.audio.path
    elif getattr(b, "music", None) is not None and timeline.with_name(f"bed_{v}.wav").is_file():
        bed_path = timeline.with_name(f"bed_{v}.wav")
    elif not timeline.with_name(f"score_{v}.wav").is_file() and timeline.with_name(f"bed_{v}.wav").is_file():
        bed_path = timeline.with_name(f"bed_{v}.wav")
    else:
        bed_path = timeline.with_name(f"score_{v}.wav")
    out = {"stems": {"bed": bed_path}, "loop": bool((b.audio and b.audio_loop) or getattr(b, "music", None) is not None)}
    if resolve_timing(b, v)[v].voice:
        out["stems"]["voiceover"] = timeline.with_name(f"voiceover_{v}.wav")
        out["words"] = timeline.with_name(f"words_{v}.json")
    for foley_name in (f"foley_{v}.wav", "foley.wav"):
        foley = timeline.with_name(foley_name)
        if foley.is_file():
            out["stems"]["foley"] = foley
            break
    return out


def _track(role: str, source: Path, seconds: float, loop: bool, folder: Path) -> tuple[Path, int]:
    """One sound track as a WAV of exactly the length of the film. (file, channels)"""
    if not source.is_file():
        raise FileNotFoundError(f"missing {role} {source.name}")
    if not loop and (got := audio_seconds(source)) > seconds + Encoder.AUDIO_TOLERANCE_S:
        raise AudioDurationMismatchError(f"{role} {source.name} lasts {got:.2f} s, the film {seconds:.2f} s; it would be cut off")
    folder.mkdir(exist_ok=True)
    out, part = folder / f"{role}.wav", folder / f"{role}.part.wav"
    try:
        run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", *(["-stream_loop", "-1"] if loop else []), "-i", str(source), "-map", "0:a:0", "-af",
             f"aresample=48000,aformat=channel_layouts=mono|stereo,apad,atrim=end_sample={round(seconds * 48000)}", "-c:a", "pcm_s16le", "-map_metadata", "-1", str(part)])
        with wave.open(str(part), "rb") as f:
            channels = f.getnchannels()
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return out, channels


def _collect(sources: list[Path], folder: Path) -> dict[Path, Path]:
    """Copies of the clips under names that are free. A clip that lies there already stays, and is never overwritten by another one."""
    here = folder.resolve()
    out, taken = {}, set()
    for s in sorted(dict.fromkeys(sources), key=lambda s: s.resolve().parent != here):
        name = next(n for n in (s.name, *(f"{s.stem}-{i}{s.suffix}" for i in range(2, 10**6))) if n.casefold() not in taken)
        taken.add(name.casefold())
        out[s] = folder / name
        if s.resolve() != out[s].resolve():
            folder.mkdir(exist_ok=True)
            shutil.copyfile(s, out[s])
    return out


def export(tl: Timeline, out, *, name: str = "film", to: Sequence[str] = ("otio", "fcpxml"), stems: dict[str, Path] | None = None, words: Path | None = None,
           loop: bool | None = None, absolute: bool = False) -> dict:
    """Write the exports, their files and export_report.json into the folder out. stems: file per role of STEMS. loop: repeat a bed that is too short;
    None does what audio_loop of the timeline says."""
    out, stems, loop = Path(out), stems or {}, tl.audio_loop if loop is None else loop
    if not isinstance(name, str) or not name.strip() or "/" in name or "\\" in name or ".." in name or "\0" in name or Path(name).name != name:
        raise ValueError(f"unsafe export name {name!r}: must be a plain filename without path separators")
    if bad := [t for t in to if t not in EXPORTERS]:
        raise ValueError(f"unknown export format {', '.join(bad)}; choose {', '.join(EXPORTERS)}")
    if not to or set(stems) - set(STEMS):
        raise ValueError(f"give at least one format, and tracks named {', '.join(STEMS)}")
    if errors := tl.source_errors():
        raise ValueError("; ".join(errors))
    if tl.audio and not stems:
        raise ValueError(f"the timeline has only {tl.audio.name}, and an editing program needs separate tracks: name what you have with --voice, --bed and --foley")
    words = words or next((c.words for c in tl.cards if c.words), None)
    text = srt(Words.model_validate_json(words.read_bytes())) if words else ""
    out.mkdir(parents=True, exist_ok=True)

    def url(p: Path) -> str:
        return p.resolve().as_uri() if absolute else quote(p.relative_to(out).as_posix())

    files = {c.source: c.source for c in tl.cuts} if absolute else _collect([c.source for c in tl.cuts], out / "media")
    media = {s: Media(name=p.name, url=url(p), **{k: v for k, v in probe(p).items() if k in ("frames", "width", "height")}) for s, p in files.items()}
    shots = tuple(Shot(id=c.id, first=c.first, frames=c.frames, trim=c.trim, media=media[c.source]) for c in tl.cuts)
    tracks = []
    for role in STEMS:
        if role in stems:
            p, channels = _track(role, stems[role], tl.total_frames / tl.fps, loop and role == "bed", out / "audio")
            tracks.append(Stem(role=role, media=Media(name=p.name, url=url(p), frames=tl.total_frames, channels=channels)))
    if text:
        atomic_write_text(out / f"{name}.srt", text)
    edit = Edit(name=name, fps=tl.fps, width=tl.width, height=tl.height, total_frames=tl.total_frames, shots=shots, stems=tuple(tracks), subtitles=f"{name}.srt" if text else "")
    gone, made = [{"formats": "all", **x} for x in lost(tl, tracks)], {}
    for t in to:
        exporter = EXPORTERS[t]()
        made[t] = exporter.write(edit, out)
        if not (p := (out / made[t]).resolve()).exists() or not p.is_relative_to(out.resolve()):
            raise RuntimeError(f"the exporter {t} did not write into the folder")
        gone += [{"formats": t, **x} for x in exporter.lost(edit)]
    r = {"name": name, "files": made, "paths": "absolute" if absolute else "relative", "fps": tl.fps, "frames": tl.total_frames,
         "cuts": [{"id": s.id, "film": [s.first, s.first + s.frames - 1], "source": [s.trim, s.trim + s.frames - 1], "media": s.media.name} for s in shots],
         "tracks": {s.role: f"audio/{s.media.name}" for s in tracks}, "subtitles": edit.subtitles, "lost": gone, "lossless": False, "note": NOTE,
         "opened_in": {"Premiere Pro": "not recorded", "DaVinci Resolve": "not recorded", "Final Cut Pro": "not recorded"}}
    atomic_write_json(out / REPORT, r)
    return r


def main(argv=None) -> int:
    plugins.load()
    ap = argparse.ArgumentParser(prog="reelforge export", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("timeline", type=Path)
    ap.add_argument("--out", type=Path, required=True, help="folder for the exports, their media and export_report.json")
    ap.add_argument("--to", default="otio,fcpxml", help=f"comma list of {', '.join(EXPORTERS)}")
    ap.add_argument("--voice", type=Path, help="narration track")
    ap.add_argument("--bed", type=Path, help="music track; repeated when the timeline has audio_loop")
    ap.add_argument("--foley", type=Path, help="track of sound effects")
    ap.add_argument("--words", type=Path, help="words.json for the .srt; default: the one of the captions in the timeline")
    ap.add_argument("--absolute-paths", action="store_true", help="copy no clip and write full paths of this computer, user name included")
    a = ap.parse_args(argv)
    try:
        auto = found(a.timeline)
        auto["stems"] = auto.get("stems", {}) | {k: p for k, p in zip(STEMS, (a.voice, a.bed, a.foley)) if p}
        if a.bed:
            auto.pop("loop", None)
        if a.words:
            auto["words"] = a.words
        r = export(Timeline.model_validate_json(a.timeline.read_bytes()), a.out, name=re.sub(r"(\.timeline)?\.json$", "", a.timeline.name), absolute=a.absolute_paths,
                   to=list(dict.fromkeys(x.strip() for x in a.to.split(",") if x.strip())), **auto)
    except (ValueError, OSError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(json.dumps(r, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
