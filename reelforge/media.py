"""Shared media helpers: FFmpeg processes, Unicode-safe image I/O, hashing and WCAG contrast."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import uuid
import wave
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np

from reelforge import memory, processes, requirement

BT709 = "setparams=color_primaries=bt709:color_trc=bt709"  # newer FFmpeg takes these two from the frames and ignores the output options
EXACT = "accurate_rnd+full_chroma_int"  # swscale's fast path darkens every generation by about 2/255


class AudioDurationMismatchError(ValueError):
    """The sound is longer or shorter than the picture. Cutting it silently would drop narration."""


class EncodeError(RuntimeError):
    """FFmpeg could not write the film. Another encoder may still be able to."""


DRAFT = "reelforge draft, not for publishing"  # written into the file, so that a new name does not make a film of it


class Codec(NamedTuple):
    """How FFmpeg encodes H.264. device: options before the inputs. upload: what the filter chain ends with."""
    name: str
    options: tuple[str, ...]
    device: tuple[str, ...] = ()
    upload: str = "format=yuv420p"


def find_tool(name: str) -> str | None:
    """Locate ffmpeg/ffprobe: REELFORGE_FFMPEG / REELFORGE_FFPROBE first, then PATH, then the ffmpeg of the "ffmpeg" extra."""
    path = os.environ.get(f"REELFORGE_{name.upper()}") or shutil.which(name)
    if not path and name == "ffmpeg":
        try:
            import imageio_ffmpeg
            path = imageio_ffmpeg.get_ffmpeg_exe()
        except (ImportError, RuntimeError):
            return None
    return path


def tool(name: str) -> str:
    if path := find_tool(name):
        return path
    hint = f", or pip install {requirement('ffmpeg')}" if name == "ffmpeg" else ""
    raise FileNotFoundError(f"{name} not found; install it or set REELFORGE_{name.upper()}{hint}")


def _seconds(name: str, default: float) -> float:
    try:
        x = float(os.environ.get(name) or default)
    except ValueError:
        x = 0
    if not 0 < x <= 7 * 86400:
        raise ValueError(f"{name} has to be a number of seconds above 0, at most a week")
    return x


def total_s() -> float:
    """REELFORGE_TIMEOUT_S: how long one FFmpeg command may take that gives its result in one piece, and how long an encoder may take to finish its file."""
    return _seconds("REELFORGE_TIMEOUT_S", 900)


def stall_s() -> float:
    """REELFORGE_STALL_S: how long we wait for FFmpeg to take or give the next frame. A film may take as long as it needs while frames move."""
    return _seconds("REELFORGE_STALL_S", 120)


def _remove(path) -> None:
    """For a file nobody will miss. On Windows a program that was just ended can hold it for a moment longer."""
    for _ in range(50):
        with suppress(PermissionError):
            return Path(path).unlink(missing_ok=True)
        time.sleep(0.1)


def run(cmd: list[str], timeout: float | None = None, *, check: bool = True, out=None) -> subprocess.CompletedProcess:
    """No shell and byte output, so CJK paths do not depend on the console code page. After timeout, default total_s(), everything the program
    started is ended, and out, the file it was writing, is removed. check=False: any exit code is fine."""
    seconds = total_s() if timeout is None else timeout
    p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        said, log = p.communicate(timeout=seconds)
    except BaseException as e:  # Ctrl+C as well
        kill_tree(p)
        with suppress(subprocess.TimeoutExpired):
            p.communicate(timeout=10)  # ends when the last one that holds the pipes is gone
        if out:
            _remove(out)
        if isinstance(e, subprocess.TimeoutExpired):
            raise RuntimeError(f"{Path(cmd[0]).name}: no result after {seconds:g} s") from e
        raise
    if check and p.returncode:
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {_line(log)}")
    return subprocess.CompletedProcess(cmd, p.returncode, said, log)


def _line(log: bytes) -> str:
    return " ".join(log.decode("utf-8", "replace")[-600:].split())


def kill_tree(p: subprocess.Popen) -> None:
    """ffmpeg may be a small starter of a package manager, and killing that one alone leaves the real ffmpeg running.
    Its children are looked for instead of giving ffmpeg a process group of its own: that would hide it from Ctrl+C and from the cancel button of Studio."""
    children: list[int] = []
    if p.poll() is None:
        with suppress(OSError, ValueError, subprocess.SubprocessError):
            children = processes.below(p.pid)
    with suppress(OSError):
        p.kill()
    for pid in children:
        with suppress(OSError):
            os.kill(pid, signal.SIGTERM if os.name == "nt" else signal.SIGKILL)  # Windows has no SIGKILL, and ends a program just as hard for the other


class _Limit:
    """Ends a program that takes too long, which also frees a read or write that waits for it. total: seconds from now on. None: no limit."""

    def __init__(self, p: subprocess.Popen, total: float | None = None):
        self.hit: float | None = None  # the limit it was ended for
        self._p, self._over = p, threading.Event()
        self._total, self._step = self._from_now(total), self._from_now(None)
        threading.Thread(target=self._watch, daemon=True).start()

    @staticmethod
    def _from_now(seconds: float | None) -> tuple[float, float]:
        return (math.inf, 0) if seconds is None else (time.monotonic() + seconds, seconds)

    def _watch(self) -> None:
        while not self._over.wait(0.2):
            at, seconds = min(self._total, self._step)
            if time.monotonic() >= at:
                self.hit = seconds
                return kill_tree(self._p)

    @contextmanager
    def within(self, seconds: float):
        """For one wait. What the caller does between two of them does not count."""
        self._step = self._from_now(seconds)
        try:
            yield
        finally:
            self._step = self._from_now(None)

    def cause(self) -> subprocess.TimeoutExpired | None:
        return None if self.hit is None else subprocess.TimeoutExpired("ffmpeg", self.hit)

    def cancel(self) -> None:
        self._over.set()


def sha256_file(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    """On the disk when it returns, so a ledger or receipt written before a request also survives a power cut."""
    tmp = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    if os.name != "nt":  # the new name is an entry of the folder, which has a cache of its own
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        except OSError:
            pass  # some network drives cannot do this
        finally:
            os.close(fd)


def atomic_write_json(path: Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=1))


def read_image(path) -> np.ndarray:
    """BGR uint8. cv2.imread fails on CJK paths on Windows, so decode from bytes."""
    data = np.fromfile(str(path), np.uint8)
    im = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if im is None:
        raise ValueError(f"cannot decode image {path}")
    return im


def write_image(path, bgr: np.ndarray) -> None:
    ok, buf = cv2.imencode(Path(path).suffix, bgr)
    if not ok:
        raise ValueError(f"cannot encode image {path}")
    buf.tofile(str(path))


def is_media(path) -> bool:
    """A real video or sound file, by its first bytes. Playlists and scripts, which FFmpeg also opens, can name files anywhere on the disk."""
    with open(path, "rb") as f:
        b = f.read(12)
    return (b[4:8] in (b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide") or b[:4] in (b"\x1aE\xdf\xa3", b"RIFF", b"RF64", b"fLaC", b"OggS") or b[:3] == b"ID3"
            or b[:1] == b"\xff" and b[1:2] >= b"\xe0")


@lru_cache(maxsize=256)
def _probe_cached(resolved: str, size: int, mtime_ns: int, ffprobe_path: str, timeout: float | None) -> tuple[tuple[str, object], ...]:
    if not ffprobe_path:
        d = _probe_with_ffmpeg(resolved, timeout)
    else:
        out = run([ffprobe_path, "-v", "error", "-count_frames", "-show_entries",
                   "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,channels,sample_rate", "-of", "json", resolved], timeout).stdout
        streams = json.loads(out)["streams"]
        v = next((s for s in streams if s["codec_type"] == "video"), None)
        if not v:
            raise ValueError(f"no video stream in {resolved}")
        a = next((s for s in streams if s["codec_type"] == "audio"), None)
        d = {"width": v["width"], "height": v["height"], "fps": v["avg_frame_rate"], "cfr": v["avg_frame_rate"] == v["r_frame_rate"],
             "frames": int(v["nb_read_frames"]), "channels": a["channels"] if a else 0,
             "codec": v["codec_name"], "pix_fmt": v.get("pix_fmt", ""), "audio_codec": a["codec_name"] if a else "", "sample_rate": int(a["sample_rate"]) if a else 0}
    return tuple(d.items())


_ORIG_RUN = run
_ORIG_FIND_TOOL = find_tool


def probe(video, timeout: float | None = None) -> dict:
    """Stream facts. Frame count comes from decoding, never from container metadata. Works with ffmpeg alone when there is no ffprobe."""
    ffprobe = find_tool("ffprobe")
    p = Path(video)
    if run is _ORIG_RUN and find_tool is _ORIG_FIND_TOOL and p.is_file():
        st = p.stat()
        return dict(_probe_cached(str(p.resolve()), st.st_size, st.st_mtime_ns, ffprobe or "", timeout))
    if not ffprobe:
        return _probe_with_ffmpeg(video, timeout)
    out = run([ffprobe, "-v", "error", "-count_frames", "-show_entries",
               "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,r_frame_rate,nb_read_frames,channels,sample_rate", "-of", "json", str(video)], timeout).stdout
    streams = json.loads(out)["streams"]
    v = next((s for s in streams if s["codec_type"] == "video"), None)
    if not v:
        raise ValueError(f"no video stream in {video}")
    a = next((s for s in streams if s["codec_type"] == "audio"), None)
    return {"width": v["width"], "height": v["height"], "fps": v["avg_frame_rate"], "cfr": v["avg_frame_rate"] == v["r_frame_rate"],
            "frames": int(v["nb_read_frames"]), "channels": a["channels"] if a else 0,
            "codec": v["codec_name"], "pix_fmt": v.get("pix_fmt", ""), "audio_codec": a["codec_name"] if a else "", "sample_rate": int(a["sample_rate"]) if a else 0}


def _probe_with_ffmpeg(video, timeout: float | None) -> dict:
    """probe() from the log of a full decode. The log rounds frame rates to two decimals, so the NTSC rates are restored by name."""
    log = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video), "-map", "0:v:0?", "-map", "0:a:0?", "-fps_mode:v", "passthrough",
               "-f", "null", "-"], timeout).stderr.decode("utf-8", "replace")
    head = log.split("Output #0")[0]

    def stream(kind: str) -> list[str]:
        m = re.search(rf"^\s*Stream #\d+:\d+.*?: {kind}: (.+)$", head, re.M)
        return [x.strip() for x in re.sub(r"\([^()]*\)|\[[^\[\]]*\]", "", m[1]).split(",")] if m else []

    def rate(unit: str) -> str:
        value = next((x.split()[0] for x in v if re.fullmatch(rf"[\d.]+k? {unit}", x)), "0")
        f = {"23.98": Fraction(24000, 1001), "29.97": Fraction(30000, 1001), "59.94": Fraction(60000, 1001)}.get(value) or \
            Fraction(value.removesuffix("k")) * (1000 if value.endswith("k") else 1)
        return f"{f.numerator}/{f.denominator}"

    v, a = stream("Video"), stream("Audio")
    size = next((m for x in v if (m := re.match(r"(\d+)x(\d+)\b", x))), None)
    count = re.findall(r"frame=\s*(\d+)", log)
    if not v or not size or not count:
        raise ValueError(f"no video stream in {video}")
    layout = a[2] if len(a) > 2 else ""
    channels = {"mono": 1, "stereo": 2, "quad": 4}.get(layout) or (int(m[1]) if (m := re.match(r"(\d+) channels", layout)) else sum(map(int, re.findall(r"\d+", layout))))
    return {"width": int(size[1]), "height": int(size[2]), "fps": rate("fps"), "cfr": rate("fps") == rate("tbr"), "frames": int(count[-1]), "channels": channels,
            "codec": v[0].split()[0], "pix_fmt": v[1], "audio_codec": a[0].split()[0] if a else "", "sample_rate": int(a[1].split()[0]) if a else 0}


def audio_seconds(path) -> float:
    """Length of the first audio stream. O(1) header read for standard PCM WAV; decoded via FFmpeg otherwise."""
    p = Path(path)
    if run is _ORIG_RUN and p.suffix.lower() == ".wav" and p.is_file():
        try:
            with wave.open(str(p), "rb") as w:
                rate = w.getframerate()
                if rate > 0:
                    return w.getnframes() / rate
        except (wave.Error, EOFError, OSError):
            pass
    raw = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", "8000", "-f", "s16le", "-"]).stdout
    return len(raw) / 2 / 8000


def missing_colors(video) -> dict[str, str]:
    """BT.709 for the colour facts that an HD film in YUV leaves open; players assume the same. Empty when it names its matrix, is smaller or is RGB.
    Without the label FFmpeg reads it as BT.601, which shifts greens and reds."""
    p = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video)], 60, check=False)
    log = p.stderr.decode("utf-8", "replace")  # the exit code is 1: there is no output file
    m = re.search(r"^\s*Stream #\d+:\d+.*?: Video: .*?\b(?:yuv|nv|p0)\w+(?:\(([^)]*)\))?, (\d+)x(\d+)", log, re.M)
    if not m or (max(int(m[2]), int(m[3])) < 1280 and min(int(m[2]), int(m[3])) < 720):
        return {}
    # "tv, matrix/primaries/transfer, progressive"; one word when all three have the same name, nothing when all three are open
    named = next((x for x in (m[1] or "").split(", ") if "/" in x or x in ("bt709", "bt470bg", "smpte170m", "smpte240m")), "unknown")
    facts = (named.split("/") * 3)[:3]
    return {k: "bt709" for k, x in zip(("colorspace", "color_primaries", "color_trc"), facts) if x == "unknown"} if facts[0] == "unknown" else {}


def lean() -> list[str]:
    """libx264 keeps dozens of frames per thread and for its lookahead. In the low memory profile it gets few of both; size and quality stay."""
    return ["-threads", "2", "-rc-lookahead", "10"] if memory.low() else []


def software() -> Codec:
    return Codec("libx264", ("-crf", "16", "-preset", "medium", *lean()))


def is_draft(video) -> bool:
    p = run([tool("ffmpeg"), "-hide_banner", "-nostdin", "-i", str(video)], 60, check=False)
    return DRAFT.encode() in p.stderr


def conform(source, out, width: int, height: int, fps: int, frames: int, in_s: float = 0, hold: bool = True, *, keep_audio: bool = False) -> dict[str, str]:
    """Make a clip from elsewhere fit the film: constant frame rate, size, H.264 yuv420p, exactly `frames` frames from in_s on.

    By default drops audio (-an). Pass keep_audio=True (e.g. LTX-2/2.5 native synced AV) to preserve exact frame-locked AAC audio when present.
    Going up in frame rate blends neighbours, because repeated frames would be a defect of their own. Returns the colour facts that were assumed.
    hold=False: a clip that is too short by a single frame is refused as well."""
    assumed = missing_colors(source)
    src_info = probe(source)
    num, den = map(int, src_info["fps"].split("/"))
    change = f"framerate=fps={fps}" if den and num / den < fps else f"fps={fps}"
    # the last picture is held for one frame at most, the rounding of the rate change
    label = f"setparams={':'.join(f'{k}={v}' for k, v in assumed.items())}," if assumed else ""
    look = (f"{label}trim=start={in_s:.6f},setpts=PTS-STARTPTS,{change},{'tpad=stop=1:stop_mode=clone,' if hold else ''}"
            f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos+{EXACT},"
            f"crop={width}:{height},setsar=1,format=yuv420p")
    has_audio = bool(keep_audio and src_info.get("channels", 0) > 0)
    if has_audio:
        dur_s = frames / fps
        audio_args = [
            "-map", "0:a:0",
            "-af", f"atrim=start={in_s:.6f},asetpts=PTS-STARTPTS,apad,atrim=end={dur_s:.6f}",
            "-c:a", "aac", "-b:a", "192k",
        ]
    else:
        audio_args = ["-an"]
    run([tool("ffmpeg"), "-v", "error", "-y", "-nostdin", "-i", str(source), "-map", "0:v:0", "-vf", look, "-frames:v", str(frames),
         *audio_args, "-map_metadata", "-1",
         "-c:v", "libx264", "-crf", "12", "-preset", "fast", *lean(), *(x for k, v in assumed.items() for x in (f"-{k}", v)), "-r", str(fps), str(out)], out=out)
    if (got := probe(out)["frames"]) != frames:
        Path(out).unlink()
        raise ValueError(f"{Path(source).name} gives {got} frames at {fps} fps from {in_s:g} s on, the shot needs {frames}")
    return assumed


@lru_cache(maxsize=64)
def _times(video: str, size: int, changed: int) -> list[float] | None:
    """When every frame is shown, in seconds, from the packets and without decoding. size and changed belong to the cache key.
    None where packets do not map to frames one to one, or where the file has no exact index to seek with."""
    if Path(video).suffix.lower() not in (".mp4", ".mov", ".m4v", ".mkv"):
        return None
    log = run([tool("ffmpeg"), "-v", "error", "-nostdin", "-i", video, "-map", "0:v:0", "-c", "copy", "-copyinkf", "-copyts", "-f", "framecrc", "-"]).stdout.decode()
    base = re.search(r"^#tb 0: (\d+)/(\d+)", log, re.M)
    rows = [[x.strip() for x in r.split(",")] for r in log.splitlines() if not r.startswith("#")]
    if not base or not re.search(r"^#codec_id 0: (h264|hevc|prores)$", log, re.M) or not rows or any(not re.fullmatch(r"-?\d+", r[2]) for r in rows):
        return None
    pts, flags = [int(r[2]) for r in rows], [int(r[6][2:], 16) if len(r) > 6 and r[6].startswith("F=") else 1 for r in rows]  # 1: key frame, 4: cut away by an edit list
    # fields that come apart, or an open group: frames that are shown before their key frame need the group before it, and FFmpeg does not go back that far
    soonest = np.minimum.accumulate(pts[::-1])[::-1]
    if len(set(pts)) != len(pts) or not flags[0] & 1 or any(f & 1 and s < t for f, s, t in zip(flags, soonest, pts)):
        return None
    return [t * int(base[1]) / int(base[2]) for t in sorted(t for t, f in zip(pts, flags) if not f & 4)]


def _seek(video, start: int) -> list[str]:
    """Input options that make `start` the first frame: FFmpeg jumps to the key frame before it and drops what lies between. Empty: count from the beginning."""
    if not start or not Path(video).is_file():
        return []
    s = os.stat(video)
    at = _times(str(video), s.st_size, s.st_mtime_ns)
    if not at or start >= len(at) or (middle := (at[start - 1] + at[start]) / 2) <= 0:  # half a frame away from both, so rounding cannot pick a neighbour
        return []
    return ["-seek_timestamp", "1", "-ss", f"{middle:.6f}"]


def decode(video, width: int, height: int, *, gray: bool = False, start: int = 0, count: int | None = None,
           fit: str = "stretch", timeout: float | None = None, every: int = 1, cfr_fps: int | Fraction | None = None) -> Iterator[np.ndarray]:
    """Yield decoded frames as uint8 arrays (BGR or gray). fit="cover" center-crops instead of distorting.
    every>1 drops non-selected frames inside FFmpeg before scaling. cfr_fps converts VFR inputs to constant frame rate.
    Ends with an error when ffmpeg gives no frame for stall_s()."""
    step = stall_s()
    seek = [] if cfr_fps is not None else _seek(video, start)
    if seek:
        start = 0
    vf = [f"fps={cfr_fps}"] if cfr_fps is not None else []
    vf.append(f"trim=start_frame={start}" + (f":end_frame={start + count}" if count is not None else ""))
    if every > 1:
        vf.append(f"select=not(mod(n\\,{every}))")
    vf.append(f"scale={width}:{height}:flags=area+{EXACT}" if fit == "stretch"
              else f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos+{EXACT},crop={width}:{height}")
    few = ["-threads", "2"] if memory.low() else []
    fps_mode = "cfr" if cfr_fps is not None else "passthrough"
    p = subprocess.Popen([tool("ffmpeg"), "-v", "error", "-nostdin", *few, *seek, "-i", str(video), "-map", "0:v:0", "-vf", ",".join(vf), "-fps_mode", fps_mode,
                          "-f", "rawvideo", "-pix_fmt", "gray" if gray else "bgr24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
    shape = (height, width) if gray else (height, width, 3)
    size = int(np.prod(shape))
    done, limit = False, _Limit(p, timeout)
    wait = total_s() if start else step  # without an index all frames before the first one are decoded, and nothing shows that it goes on
    try:
        while True:
            with limit.within(wait):
                buf = p.stdout.read(size)
            wait = step
            if not buf:
                break
            if len(buf) != size and not limit.hit:
                raise RuntimeError(f"truncated frame while decoding {video}")
            if len(buf) != size:
                break
            yield np.frombuffer(buf, np.uint8).reshape(shape)
        done = True
    finally:
        p.stdout.close()
        if not done:
            kill_tree(p)
        with limit.within(step):
            code = p.wait()
        limit.cancel()
    if code and limit.hit:
        raise RuntimeError(f"ffmpeg gave no more frames of {video} for {limit.hit:g} s") from limit.cause()
    if code:
        raise RuntimeError(f"ffmpeg could not decode {video} (exit {code})")


class Encoder:
    """Pipe frames into an H.264 MP4. Use as a context manager; write() takes raw or image bytes.

    audio must be as long as `frames`, within 0.1 s. loop_audio=True is for plain background music: it repeats and is cut at the end.
    codec: only assemble() may give one, see reelforge/hardware.py. Engines leave it out, so a kept shot always has the quality of libx264.
    ffmpeg is ended when it takes no frame for stall_s(), or needs more than total_s() to finish the file.
    timeout: also a limit for all of it, for the test of an encoder; a film has none."""
    AUDIO_TOLERANCE_S = 0.1

    def __init__(self, out, width: int, height: int, fps: int | Fraction, *, images: bool = False, audio=None, frames: int | None = None, loop_audio: bool = False,
                 codec: Codec | None = None, timeout: float | None = None):
        self.out, self._step, self._finish = Path(out), stall_s(), total_s()
        if audio:
            if frames is None:
                raise ValueError("audio needs the number of frames")
            if not loop_audio and abs((sound := audio_seconds(audio)) - frames / fps) > self.AUDIO_TOLERANCE_S:
                raise AudioDurationMismatchError(f"the sound lasts {sound:.2f} s, the picture {float(frames / fps):.2f} s; fix the length, or set audio_loop for background music")
        src = ["-f", "image2pipe", "-framerate", str(fps)] if images else \
            ["-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-framerate", str(fps)]
        codec = codec or software()
        cmd = [tool("ffmpeg"), "-v", "error", "-y", *codec.device, *src, "-i", "-"]
        if audio:  # what is left inside the tolerance is padded or cut, never the picture
            cmd += [*(["-stream_loop", "-1"] if loop_audio else []), "-i", str(audio), "-map", "0:v:0", "-map", "1:a:0", "-af", "apad",
                    "-c:a", "aac", "-b:a", "192k", "-t", f"{float(frames / fps):.6f}"]
        cmd += ["-c:v", codec.name, *codec.options, "-vf", f"scale=out_color_matrix=bt709:out_range=tv:flags=bicubic+{EXACT},{BT709},{codec.upload}",
                "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(out)]
        self._log = open(self.out.with_name(self.out.name + ".log"), "w+b")
        self._p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log)
        self._limit = _Limit(self._p, timeout)

    def write(self, data) -> None:
        """Raises as soon as ffmpeg has ended, so nobody computes frames for a film that cannot be finished."""
        try:
            if self._p.poll() is None:
                with self._limit.within(self._step):
                    self._p.stdin.write(data)
                return
        except OSError:
            pass
        code = self._p.wait()
        raise self._error(code)

    def _error(self, code: int) -> EncodeError:
        """What ffmpeg said comes first. Only when it said nothing, the time limit is the whole reason, and then also the cause."""
        self._log.seek(0)
        said, late = _line(self._log.read()), self._limit.hit and f"it did not go on for {self._limit.hit:g} s"
        e = EncodeError(f"ffmpeg encode failed: {f'{said} ({late})' if said and late else said or late or f'it ended early with code {code}'}")
        e.__cause__ = None if said else self._limit.cause()
        return e

    def __enter__(self):
        return self

    def __exit__(self, exc, *_):
        if exc:
            kill_tree(self._p)
        with self._limit.within(self._finish):
            with suppress(OSError):
                self._p.stdin.close()
            code = self._p.wait()
        self._limit.cancel()
        err = self._error(code)
        self._log.close()
        _remove(self._log.name)
        if exc or code:
            _remove(self.out)  # never leave a half-written video that looks finished
        if code and not exc:
            raise err


def _linear(c) -> np.ndarray:
    c = np.asarray(c, np.float64) / 255
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


_WEIGHTS = np.array([0.2126, 0.7152, 0.0722])
_TABLE = _linear(np.arange(256))[:, None] * _WEIGHTS


def luminance(rgb) -> np.ndarray:
    """WCAG 2.x relative luminance of sRGB values in 0..255, last axis is RGB. Images (uint8) use a table with the same values."""
    rgb = np.asarray(rgb)
    if rgb.dtype == np.uint8:
        return _TABLE[rgb[..., 0], 0] + _TABLE[rgb[..., 1], 1] + _TABLE[rgb[..., 2], 2]
    return _linear(rgb) @ _WEIGHTS


def contrast(l1, l2):
    return (np.maximum(l1, l2) + 0.05) / (np.minimum(l1, l2) + 0.05)
