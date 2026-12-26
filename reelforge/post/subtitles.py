"""Subtitle files from words.json, for the subtitle upload of a platform and for editing programs. The text in the picture is drawn by CardLayer.

  reelforge subtitles words.json --out DIR [--size 1080x1920]     writes words.srt and words.ass

SRT has one entry per caption. ASS adds karaoke timing in the usual \\k form: a word changes from the second to the first colour when it is reached and
keeps it, while the burned captions highlight only the word that is spoken.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from reelforge.audio.words import Cue, Words, glue, match_keywords
from reelforge.backends.threejs_fx import SafeArea, rgb
from reelforge.media import luminance

ALIGN = {"bottom": 2, "center": 5, "top": 8}


def srt(words: Words, *, max_words: int | None = None) -> str:
    def clock(s: float) -> str:
        ms = round(s * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    return "\n".join(f"{i}\n{clock(c.start_s)} --> {clock(c.end_s)}\n{c.text.replace('-->', '->')}\n" for i, c in enumerate(words.cues(max_words=max_words), 1))


def ass(words: Words, width: int = 1080, height: int = 1920, *, color: str = "#FFFFFF", highlight_color: str = "#FFC83D", size: float = 0.06,
        position: str = "bottom", font: str = "Noto Sans CJK TC", safe_area: SafeArea | dict | None = None,
        speaker_colors: Mapping[str, str] | None = None, keywords: Sequence[str] = (),
        keyword_color: str | None = None, max_words: int | None = None) -> str:
    def paint(c: str) -> str:
        return f"&H00{c[5:7]}{c[3:5]}{c[1:3]}".upper()

    def tag_paint(c: str) -> str:
        return f"&H{c[5:7]}{c[3:5]}{c[1:3]}&".upper()

    def clock(cs: int) -> str:
        return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"

    def safe(text: str) -> str:  # a backslash starts a command unless something invisible stands behind it
        cleaned = re.sub(r"[\r\n\x00-\x1f]+", " ", text)
        return cleaned.replace("\\", "\\\u2060").replace("{", "\\{").replace("}", "\\}")

    eff_speaker_colors = {k: v for k, v in speaker_colors.items() if k and v} if speaker_colors else {}
    eff_kw_color = keyword_color or highlight_color

    def event(c: Cue) -> str:
        begin, out = round(c.start_s * 100), ""
        at = begin
        kw_flags = match_keywords(c.words, keywords)
        cur_2c = color
        speakers = {re.sub(r"[\r\n,\x00-\x1f]+", " ", w.speaker).strip() for w in c.words if w.speaker}
        speakers.discard("")
        actor = next(iter(speakers)) if len(speakers) == 1 else ""
        for idx, (w, text) in enumerate(zip(c.words, glue(w.word for w in c.words))):
            a, b = round(w.start_s * 100), round(w.end_s * 100)  # rounded on the clock of the film, so errors do not add up
            if kw_flags[idx]:
                want_2c = eff_kw_color
            elif eff_speaker_colors and w.speaker in eff_speaker_colors:
                want_2c = eff_speaker_colors[w.speaker]
            else:
                want_2c = color
            color_tag = f"\\2c{tag_paint(want_2c)}" if want_2c != cur_2c else ""
            cur_2c = want_2c
            out += (f"{{\\k{a - at}}}" if a > at else "") + f"{{{color_tag}\\k{b - a}}}{safe(text)}"
            at = b
        return f"Dialogue: 0,{clock(begin)},{clock(max(round(c.end_s * 100), begin + 1))},Karaoke,{actor},0,0,0,,{out.rstrip()}"

    if safe_area is None:
        margin_l = margin_r = round(width * 0.1)
        margin_v = round(height * (0.12 if position == "top" else 0.2))
    else:
        sa = safe_area if isinstance(safe_area, SafeArea) else SafeArea.model_validate(safe_area)
        margin_l = round(width * sa.left)
        margin_r = round(width * sa.right)
        margin_v = round(height * (sa.top if position == "top" else sa.bottom if position == "bottom" else 0.0))
    dark_ink = float(luminance(rgb(color))) <= 0.18
    outline_colour = "&H00FFFFFF" if dark_ink else "&H00000000"
    back_colour = "&H80FFFFFF" if dark_ink else "&H80000000"
    px = round(size * min(width, height))
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {width}", f"PlayResY: {height}", "WrapStyle: 0", "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, "
        "Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding",
        f"Style: Karaoke,{font},{px},{paint(highlight_color)},{paint(color)},{outline_colour},{back_colour},-1,0,0,0,100,100,0,0,1,{max(1, px // 14)},0,"
        f"{ALIGN[position]},{margin_l},{margin_r},{margin_v},1", "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
        *map(event, words.cues(max_words=max_words))]) + "\n"


def write(words: Words, folder: Path, name: str, width: int = 1080, height: int = 1920, **style) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    max_words = style.pop("max_words_per_cue", None) or style.pop("max_words", None)
    for ext, text in (("srt", srt(words, max_words=max_words)), ("ass", ass(words, width, height, max_words=max_words, **style))):
        (folder / f"{name}.{ext}").write_text(text, encoding="utf-8", newline="\n")
    return [f"{name}.srt", f"{name}.ass"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="reelforge subtitles", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("words", type=Path)
    ap.add_argument("--out", type=Path, help="folder; default: next to words.json")
    ap.add_argument("--size", default="1080x1920", help="picture size of the film, for the ASS file")
    a = ap.parse_args(argv)
    try:
        width, height = map(int, a.size.lower().split("x"))
        files = write(Words.model_validate_json(a.words.read_bytes()), a.out or a.words.parent, a.words.stem, width, height)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print("\n".join(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
