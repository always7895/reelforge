"""Wave 1 (Author B: typography-audio) pure-CPU verification suite for ReelForge v4.1.0."""
from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest
from conftest import moving, needs_ffmpeg
from pydantic import ValidationError
from test_assembler import FONT, needs_font
from test_autopilot import brief
from test_schema_versions import unknown_to_v1_3

import reelforge
from reelforge.audio import sfx_synth
from reelforge.audio.sfx_synth import synthesize_sfx, write_sfx_wav
from reelforge.audio.voiceover import Captions, Segment
from reelforge.audio.words import Word, Words, estimate_words, match_keywords
from reelforge.backends.base import Quiet, Versioned
from reelforge.media import decode, luminance
from reelforge.pipeline.timing import resolve_timing
from reelforge.post import subtitles
from reelforge.post.audio_master import ShotFoley, master, mix_foley, score
from reelforge.post.master_assembler import (
    PRESETS,
    SPRING_POP,
    TARGET_CONTRAST,
    Card,
    CardLayer,
    Cut,
    Timeline,
    assemble,
)
from reelforge.qa import flash_gate, structure_gate, vqa_gate
from reelforge.qa.audio_realism_gate import CEILINGS, analyze_waveform, check_foley

W, H, FPS = 360, 640, 24


def _tl(cuts, total, **kw) -> Timeline:
    return Timeline(width=W, height=H, fps=FPS, total_frames=total, cuts=cuts, **kw)


def _cut(cid, a, b, src="x.mp4", **kw) -> Cut:
    return Cut(id=cid, first=a, last=b, source=src, **kw)


def _write_words(path: Path, words: list[Word]) -> Path:
    path.write_text(Words(timing_source="manual", words=tuple(words)).model_dump_json(), encoding="utf-8")
    return path


# ---------- 1. Schema, Quiet.NEW v1.3 compatibility & presets ----------
def test_schema_quiet_v13_compat_and_normalization():
    # Hard architectural locks
    assert reelforge.__version__ == "6.0.0"
    assert Versioned.SUPPORTED == 1

    # Word inherits Quiet with zero default_factory and omits defaults
    assert issubclass(Word, Quiet)
    assert Word.NEW == frozenset({"speaker", "emphasis"})
    assert all(Word.model_fields[k].default_factory is None and not Word.model_fields[k].is_required() for k in Word.NEW)
    plain_w = Word(word="hello ", start_s=0.0, end_s=0.4, segment_id="s1")
    assert "speaker" not in plain_w.model_dump() and "emphasis" not in plain_w.model_dump()
    rich_w = Word(word="POWER", start_s=0.4, end_s=0.8, segment_id="s1", speaker="alice", emphasis=True)
    dumped = rich_w.model_dump()
    assert dumped["speaker"] == "alice" and dumped["emphasis"] is True
    assert Word.model_validate_json(rich_w.model_dump_json()) == rich_w

    # Segment.NEW J/L-Cut fields have plain defaults and range [0.0, 0.5]
    assert {"pre_lap_s", "tail_over_s"} <= Segment.NEW
    for k in Segment.NEW:
        assert Segment.model_fields[k].default_factory is None and not Segment.model_fields[k].is_required()
    plain_seg = Segment(id="s1", text="Hello", shot_id="hook-a", provider="silent")
    assert unknown_to_v1_3(plain_seg) == set()
    with pytest.raises(ValidationError):
        Segment(id="s2", text="Hello", shot_id="hook-a", provider="silent", pre_lap_s=0.6)
    with pytest.raises(ValidationError):
        Segment(id="s3", text="Hello", shot_id="hook-a", provider="silent", tail_over_s=-0.1)

    # Captions & Card empty {} / "" normalize to None -> omitted for v1.3 compat
    for cls in (Captions, Card):
        assert {"speaker_colors", "keywords", "keyword_color"} <= cls.NEW
        for k in cls.NEW:
            assert cls.model_fields[k].default_factory is None and not cls.model_fields[k].is_required()

    cap_empty = Captions(speaker_colors={}, keywords=[], keyword_color="")
    assert cap_empty.speaker_colors is None and cap_empty.keywords == () and cap_empty.keyword_color is None
    assert unknown_to_v1_3(cap_empty) == set()

    card_empty = Card(mode="karaoke", words="w.json", first=0, last=10, speaker_colors={}, keywords=[], keyword_color="   ")
    assert card_empty.speaker_colors is None and card_empty.keywords == () and card_empty.keyword_color is None
    assert unknown_to_v1_3(card_empty) == set()

    # Invalid hex & cross-polarity rejected on both Captions and Card
    with pytest.raises(ValidationError, match="hex"):
        Captions(speaker_colors={"alice": "not-a-color"})
    with pytest.raises(ValidationError, match="hex"):
        Captions(keyword_color="#XYZ123")
    with pytest.raises(ValidationError, match="polarity"):
        Captions(color="#FFFFFF", speaker_colors={"alice": "#1A1C1E"})
    with pytest.raises(ValidationError, match="polarity"):
        Captions(color="#FFFFFF", keyword_color="#1A1C1E")
    with pytest.raises(ValidationError, match="polarity"):
        Card(mode="karaoke", words="w.json", first=0, last=10, color="#1A1C1E", keyword_color="#FFE03D")

    # Existing 6 PRESETS unchanged + 4 new viral presets added
    assert PRESETS["bold_pop"] == {"backing": "outline", "word_motion": "pop", "size": 0.085}
    for old_name in ("bold_pop", "cinema_minimal", "pastel_ink", "handwritten_note", "anime_outline", "ad_packshot"):
        assert old_name in PRESETS
    for new_name in ("vox_highlight", "podcast_dual", "noir_type", "kinetic_bold"):
        assert new_name in PRESETS
        cap = Captions(preset=new_name)
        card = Card(preset=new_name, mode="karaoke", words="w.json", first=0, last=10)
        assert (cap.color, cap.highlight_color, cap.backing, cap.word_motion) == (
            card.color, card.highlight_color, card.backing, card.word_motion
        )

    # ShotFoley.NEW align
    assert "align" in ShotFoley.NEW and ShotFoley.model_fields["align"].default_factory is None
    sf_default = ShotFoley(kind="hook_grab", at_s=0.0, seconds=0.25)
    assert "align" not in sf_default.model_dump()
    sf_cut = ShotFoley(kind="riser_hit", at_s=2.0, seconds=0.8, align="end_at_cut")
    assert sf_cut.model_dump()["align"] == "end_at_cut"


# ---------- 2. J-Cut / L-Cut non-overlapping timing ----------
def test_jcut_lcut_timing_clamps_without_overlap_and_preserves_words_order():
    # Back-to-back shots in demo brief: hook-a [0..2.0], shot-02 [2.0..3.0], shot-03 [3.0..4.75], shot-04 [4.75..6.0]
    # J-Cut on shot-02 (pre_lap_s=0.35), L-Cut on shot-02 (tail_over_s=0.25), boundary clamp on hook-a & shot-04
    b = brief(voiceover={
        "segments": [
            {"id": "v1", "text": "Opening hook line.", "shot_id": "hook-a", "provider": "silent", "pre_lap_s": 0.4},
            {"id": "v2", "text": "Middle punch.", "shot_id": "shot-02", "provider": "silent", "pre_lap_s": 0.35, "tail_over_s": 0.25},
            {"id": "v3", "text": "Third beat.", "shot_id": "shot-03", "provider": "silent"},
            {"id": "v4", "text": "Closing call.", "shot_id": "shot-04", "provider": "silent", "tail_over_s": 0.5},
        ]
    })
    t = resolve_timing(b, "A")["A"]
    total_s = t.total_frames / t.fps
    v1, v2, v3, v4 = t.voice
    # Boundary clamping at [0, total_s]
    assert v1.start_s == pytest.approx(0.0)
    assert v4.end_s == pytest.approx(total_s)
    # J-Cut pulled v2 earlier across cut at 2.0 -> 1.65, shrinking v1 end to 1.65 (zero overlap)
    assert v2.start_s == pytest.approx(1.65)
    assert v1.end_s == pytest.approx(1.65)
    # L-Cut extended v2 past cut at 3.0 -> 3.25, pushing v3 start to 3.25 (zero overlap)
    assert v2.end_s == pytest.approx(3.25)
    assert v3.start_s == pytest.approx(3.25)
    assert all(0.0 <= x.start_s < x.end_s <= total_s for x in t.voice)
    assert all(a.end_s <= b_seg.start_s + 1e-9 for a, b_seg in zip(t.voice, t.voice[1:]))

    # Words placed inside VoiceTime spans satisfy Words._order()
    all_words = []
    for seg, vt in zip(b.voiceover.segments, t.voice):
        all_words.extend(estimate_words(seg.text, seg.id, vt.start_s, vt.end_s))
    w_obj = Words(timing_source="script_estimated", words=tuple(all_words))
    assert len(w_obj.words) == len(all_words)

    # Simultaneous L-Cut + J-Cut collision between two adjacent segments resolves cleanly with zero overlap
    b_both = brief(voiceover={
        "segments": [
            {"id": "v1", "text": "First line.", "shot_id": "hook-a", "provider": "silent", "tail_over_s": 0.4},
            {"id": "v2", "text": "Second line.", "shot_id": "shot-02", "provider": "silent", "pre_lap_s": 0.2},
        ]
    })
    t_both = resolve_timing(b_both, "A")["A"]
    assert t_both.voice[0].end_s <= t_both.voice[1].start_s
    assert t_both.voice[0].end_s == pytest.approx(2.1) and t_both.voice[1].start_s == pytest.approx(2.1)


# ---------- 3. Multi-speaker colors + keyword power-word highlighting ----------
def test_match_keywords_english_and_cjk():
    words = [
        Word(word="This ", start_s=0.0, end_s=0.2, segment_id="s1"),
        Word(word="VIRAL!", start_s=0.2, end_s=0.4, segment_id="s1"),
        Word(word="關", start_s=0.4, end_s=0.6, segment_id="s1"),
        Word(word="鍵", start_s=0.6, end_s=0.8, segment_id="s1"),
        Word(word="詞", start_s=0.8, end_s=1.0, segment_id="s1"),
        Word(word="ok", start_s=1.0, end_s=1.2, segment_id="s1", emphasis=True),
    ]
    assert match_keywords(words, ("viral", "關鍵詞")) == (False, True, True, True, True, True)


@needs_ffmpeg
@needs_font
def test_multi_speaker_and_keyword_karaoke_passes_assemble_and_structure_gate(make_video, tmp_path):
    bright = [np.clip(f.astype(int) + 65, 0, 255).astype(np.uint8) for f in moving(48, W, H)]
    src = make_video(bright)
    wf = _write_words(tmp_path / "words.json", [
        Word(word="Host ", start_s=0.0, end_s=0.35, segment_id="s1", line_idx=0, speaker="alice"),
        Word(word="VIRAL ", start_s=0.35, end_s=0.70, segment_id="s1", line_idx=0, speaker="alice"),
        Word(word="reply", start_s=0.70, end_s=1.05, segment_id="s1", line_idx=0, speaker="bob"),
        Word(word="Bonus ", start_s=1.10, end_s=1.50, segment_id="s2", line_idx=0, speaker="bob"),
        Word(word="BOOST", start_s=1.50, end_s=1.90, segment_id="s2", line_idx=0, speaker="bob", emphasis=True),
    ])
    card = Card(
        mode="karaoke",
        words=wf,
        first=0,
        last=47,
        position="bottom",
        size=0.075,
        backing="box",
        color="#FFFFFF",
        highlight_color="#FFE03D",
        speaker_colors={"alice": "#7DF9FF", "bob": "#FFB3C1"},
        keywords=("viral",),
        keyword_color="#98FF98",
    )
    tl = _tl([_cut("c1", 0, 47, src)], 48, cards=[card])
    out = tmp_path / "multi_speaker.mp4"
    rep = assemble(tl, out, FONT)
    assert rep["cards"][0]["contrast"] >= TARGET_CONTRAST

    tc = structure_gate.text_contrast(out, tl, FONT)
    assert tc["bottom"] is not None and tc["bottom"] >= 4.5
    assert tc["karaoke_text"] >= 4.5 and tc["karaoke_highlight"] >= 4.5 and tc["karaoke_keyword"] >= 4.5

    # Full structure_gate (with min_shots=1 for single-clip fixture) passes with zero fails
    pol = structure_gate.StructurePolicy(min_shots=1)
    gate = structure_gate.run_gate(out, policy=pol, timeline=tl, font=FONT)
    assert gate["fails"] == [], gate

    # Low-contrast mid-gray speaker color MUST be refused by assemble()
    bad_card = card.model_copy(update={"speaker_colors": {"alice": "#767676", "bob": "#FFB3C1"}})
    with pytest.raises(ValueError, match="cannot reach contrast"):
        assemble(_tl([_cut("c1", 0, 47, src)], 48, cards=[bad_card]), tmp_path / "bad_spk.mp4", FONT)


# ---------- 4. spring_pop, pill_sweep, slam, stagger & all 4 new presets ----------
@needs_ffmpeg
@needs_font
def test_spring_pop_and_pill_sweep_and_new_presets(make_video, tmp_path):
    assert SPRING_POP == (1.06, 1.22, 1.18, 1.09, 1.03, 1.01)
    bright = [np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in moving(36, W, H)]
    src = make_video(bright)
    wf = _write_words(tmp_path / "w.json", [
        Word(word="Stop ", start_s=0.0, end_s=0.45, segment_id="s1", line_idx=0, speaker="alice"),
        Word(word="SCROLLING ", start_s=0.45, end_s=0.95, segment_id="s1", line_idx=0, speaker="alice", emphasis=True),
        Word(word="now", start_s=0.95, end_s=1.40, segment_id="s1", line_idx=0, speaker="bob"),
    ])

    # Verify all 4 new presets assemble cleanly and pass structure_gate.text_contrast >= 4.5
    for name in ("vox_highlight", "podcast_dual", "noir_type", "kinetic_bold"):
        card = Card(preset=name, mode="karaoke", words=wf, first=0, last=35, position="bottom")
        tl = _tl([_cut("c1", 0, 35, src)], 36, cards=[card])
        out = tmp_path / f"{name}.mp4"
        rep = assemble(tl, out, FONT)
        assert rep["cards"][0]["contrast"] >= TARGET_CONTRAST, (name, rep)
        tc = structure_gate.text_contrast(out, tl, FONT)
        assert tc["bottom"] >= 4.5 and tc["karaoke_highlight"] >= 4.5, (name, tc)
        if card.word_motion == "spring_pop":
            assert tc["karaoke_pop"] >= 4.5, (name, tc)

    # Verify pill_sweep works across edge_band, clean_shadow, outline, AND dark-ink polarity
    for backing, sz, color, hi in (
        ("edge_band", 0.072, "#FFFFFF", "#FFE03D"),
        ("clean_shadow", 0.072, "#FFFFFF", "#FFE03D"),
        ("outline", 0.088, "#FFFFFF", "#FFE03D"),
        ("box", 0.072, "#1F2421", "#A61C3C"),
    ):
        card = Card(mode="karaoke", words=wf, first=0, last=35, backing=backing, word_motion="pill_sweep", size=sz, color=color, highlight_color=hi)
        tl = _tl([_cut("c1", 0, 35, src)], 36, cards=[card])
        out = tmp_path / f"pill_{backing}_{color[1:]}.mp4"
        rep = assemble(tl, out, FONT)
        assert rep["cards"][0]["contrast"] >= TARGET_CONTRAST
        tc = structure_gate.text_contrast(out, tl, FONT)
        assert tc["bottom"] >= 4.5 and tc["karaoke_highlight"] >= 4.5 and tc["karaoke_text"] >= 4.5, (backing, color, tc)

    # Verify spring_pop caches O(1) sprites across repeated frames
    layer = CardLayer(
        Card(mode="karaoke", words=wf, first=0, last=35, word_motion="spring_pop", backing="outline"),
        _tl([_cut("c1", 0, 35, src)], 36),
        FONT,
        Words.model_validate_json(wf.read_bytes()).words,
    )
    frame = np.zeros((H, W, 3), np.uint8)
    for idx in range(10):
        layer.draw(frame.copy(), idx)
    assert len(layer._sprites) <= len(layer.words) * (len(SPRING_POP) + 1)


@needs_ffmpeg
@needs_font
@pytest.mark.parametrize("motion_kind", ["slam", "stagger"])
def test_card_motion_slam_and_stagger_settle_and_pass_contrast(motion_kind, make_video, tmp_path):
    card = Card(text="FIRST LINE\nSECOND LINE", first=0, last=23, position="center", motion=motion_kind, motion_frames=8, backing="box")
    assert card.settled == 8
    with pytest.raises(ValidationError, match="before its motion"):
        _tl([_cut("c1", 0, 7)], 8, cards=[Card(text="SHORT", first=0, last=5, motion=motion_kind, motion_frames=8)])

    src = make_video([np.clip(f.astype(int) + 55, 0, 255).astype(np.uint8) for f in moving(24, W, H)])
    tl = _tl([_cut("c1", 0, 23, src)], 24, cards=[card])
    layer = CardLayer(card, tl, FONT)
    f_early = np.zeros((H, W, 3), np.uint8)
    f_settled = np.zeros((H, W, 3), np.uint8)
    f_rest = np.zeros((H, W, 3), np.uint8)
    layer.draw(f_early, 1)
    layer.draw(f_settled, card.settled)
    layer.draw(f_rest, None)
    assert not np.array_equal(f_early, f_settled)
    assert np.array_equal(f_settled, f_rest)

    out = tmp_path / f"motion_{motion_kind}.mp4"
    rep = assemble(tl, out, FONT)
    assert rep["cards"][0]["contrast"] >= TARGET_CONTRAST
    tc = structure_gate.text_contrast(out, tl, FONT)
    assert tc["center"] >= 4.5, tc


@needs_ffmpeg
@needs_font
def test_center_card_with_bottom_karaoke_edge_band_keeps_wcag_contrast(make_video, tmp_path):
    """QA-E2E-3 regression: bottom edge_band ramp reaching center card's lower lines MUST NOT dim center glyphs."""
    bright = [np.clip(f.astype(int) + 65, 0, 255).astype(np.uint8) for f in moving(36, W, H)]
    src = make_video(bright)
    wf = _write_words(tmp_path / "edge_overlap.json", [
        Word(word="First ", start_s=0.0, end_s=0.45, segment_id="s1", line_idx=0, speaker="alice"),
        Word(word="SECOND ", start_s=0.45, end_s=0.90, segment_id="s1", line_idx=0, speaker="alice", emphasis=True),
        Word(word="third", start_s=0.90, end_s=1.40, segment_id="s1", line_idx=0, speaker="bob"),
    ])
    # Tall 3-line center card whose bottom line reaches into the bottom edge_band ramp (exact Smoke 2 geometry!)
    center_card = Card(
        text="LINE ONE TITLE\nLINE TWO DETAIL\nLINE THREE PROOF",
        first=0,
        last=35,
        position="center",
        size=0.085,
        color="#FFFFFF",
        backing="box",
    )
    bottom_karaoke = Card(
        preset="podcast_dual",
        mode="karaoke",
        words=wf,
        first=0,
        last=35,
        position="bottom",
        size=0.08,
        backing="edge_band",
    )
    tl = _tl([_cut("c1", 0, 35, src)], 36, cards=[center_card, bottom_karaoke])
    out = tmp_path / "center_plus_bottom_edge_band.mp4"
    rep = assemble(tl, out, FONT)
    assert all(c["contrast"] >= TARGET_CONTRAST for c in rep["cards"])
    tc = structure_gate.text_contrast(out, tl, FONT)
    assert tc["center"] is not None and tc["center"] >= 4.5, tc
    assert tc["bottom"] is not None and tc["bottom"] >= 4.5, tc
    assert tc["karaoke_text"] >= 4.5 and tc["karaoke_highlight"] >= 4.5, tc

    # Also verify opposite polarity: dark-ink center card + light-ink bottom karaoke edge_band
    dark_center = Card(
        text="DARK LINE ONE\nDARK LINE TWO\nDARK LINE THREE",
        first=0,
        last=35,
        position="center",
        size=0.085,
        color="#1A1C1E",
        backing="box",
    )
    tl_opp = _tl([_cut("c1", 0, 35, src)], 36, cards=[dark_center, bottom_karaoke])
    out_opp = tmp_path / "dark_center_plus_bottom_edge_band.mp4"
    assemble(tl_opp, out_opp, FONT)
    tc_opp = structure_gate.text_contrast(out_opp, tl_opp, FONT)
    assert tc_opp["center"] is not None and tc_opp["center"] >= 4.5, tc_opp
    assert tc_opp["bottom"] is not None and tc_opp["bottom"] >= 4.5, tc_opp


# ---------- 5. Cut.enter: impact_shake, whip_zoom, spotlight_focus ----------
@needs_ffmpeg
@pytest.mark.parametrize("enter_kind", ["impact_shake", "whip_zoom", "spotlight_focus"])
def test_new_cut_enter_modes_conserve_frames_and_pass_vqa_and_flash_gate(enter_kind, make_video, tmp_path):
    a = make_video(moving(16, W, H))
    b = make_video(moving(20, W, H, start=35))
    raw_wav = score([0, 16], 36, FPS, tmp_path / f"{enter_kind}_raw.wav", seed=0)
    snd_wav = tmp_path / f"{enter_kind}_snd.wav"
    master(raw_wav, snd_wav)
    out_cut = tmp_path / f"{enter_kind}_ref.mp4"
    out_new = tmp_path / f"{enter_kind}_new.mp4"
    tl_ref = _tl([_cut("a", 0, 15, a), _cut("b", 16, 35, b, enter="cut")], 36, audio=snd_wav)
    tl_new = _tl([_cut("a", 0, 15, a), _cut("b", 16, 35, b, enter=enter_kind)], 36, audio=snd_wav)
    assemble(tl_ref, out_cut)
    assemble(tl_new, out_new)

    f_ref = list(decode(out_cut, W, H))
    f_new = list(decode(out_new, W, H))
    assert len(f_new) == 36
    gap = [float(np.abs(x.astype(int) - y).mean()) for x, y in zip(f_ref, f_new)]
    # Previous shot completely untouched; entry frames change smoothly; tail settles back to identical source
    assert max(gap[:16]) < 3.0
    assert max(gap[16:20]) > 2.0
    assert max(gap[26:]) < 3.0

    # Verify linear luma delta < 0.08 on every frame of the enter transition (even on bright white picture)
    white_clip = make_video([np.full((H, W, 3), 245, np.uint8) for _ in range(16)])
    out_w = tmp_path / f"{enter_kind}_white.mp4"
    assemble(_tl([_cut("w", 0, 15, white_clip, enter=enter_kind)], 16), out_w)
    w_frames = list(decode(out_w, W, H))
    lumas = [float(luminance(fr[:, :, ::-1]).mean()) for fr in w_frames]
    assert max(abs(x - y) for x, y in zip(lumas, lumas[1:])) < 0.08

    # Both flash_gate and vqa_gate MUST pass
    fg = flash_gate.run_gate(out_new)
    assert fg["fails"] == [] and fg["most_in_one_second"] <= 3, fg
    vg = vqa_gate.run_gate(out_new, t=vqa_gate.Thresholds(width=W, height=H, fps=FPS), timeline=tl_new)
    assert vg["fails"] == [], vg


# ---------- 6. Subtitles ASS speaker & keyword tags ----------
def test_subtitles_ass_speaker_and_keyword_tags_and_backward_compat():
    plain_words = Words(
        timing_source="manual",
        words=(
            Word(word="Hello ", start_s=0.0, end_s=0.5, segment_id="s1"),
            Word(word="world", start_s=0.5, end_s=1.0, segment_id="s1"),
        ),
    )
    ass_plain = subtitles.ass(plain_words)
    assert "\\2c" not in ass_plain
    assert ",Karaoke,,0,0,0,," in ass_plain
    assert "Hello world" in subtitles.srt(plain_words)

    rich_words = Words(
        timing_source="manual",
        words=(
            Word(word="Host ", start_s=0.0, end_s=0.4, segment_id="s1", speaker="alice"),
            Word(word="POWER ", start_s=0.4, end_s=0.8, segment_id="s1", speaker="alice"),
            Word(word="normal", start_s=0.8, end_s=1.2, segment_id="s1", speaker="alice"),
        ),
    )
    ass_rich = subtitles.ass(
        rich_words,
        color="#FFFFFF",
        highlight_color="#FFE03D",
        speaker_colors={"alice": "#7DF9FF"},
        keywords=("power",),
        keyword_color="#98FF98",
    )
    # Actor name populated, alice color (#7DF9FF -> &HFFF97D&), keyword color (#98FF98 -> &H98FF98&), then back to alice
    assert ",Karaoke,alice,0,0,0,," in ass_rich
    assert "\\2c&HFFF97D&" in ass_rich
    assert "\\2c&H98FF98&" in ass_rich

    # POLISH-1 regression: \r / \n / control chars / commas in Word.speaker MUST NOT inject extra ASS Dialogue events
    injected = Words(
        timing_source="manual",
        words=(
            Word(word="Safe", start_s=0.0, end_s=0.5, segment_id="s1", speaker="alice\rDialogue: 0,0:00:00.00,0:00:01.00,Karaoke,,0,0,0,,PWNED\x00"),
        ),
    )
    ass_inj = subtitles.ass(injected)
    dialogue_lines = [ln for ln in ass_inj.splitlines() if ln.startswith("Dialogue:")]
    assert len(dialogue_lines) == 1
    assert "\r" not in ass_inj and "\x00" not in ass_inj


# ---------- 7. SFX synth (hook_grab, riser_hit) & ShotFoley.align="end_at_cut" ----------
@pytest.mark.parametrize("kind,seconds", [("hook_grab", 0.25), ("riser_hit", 0.8), ("riser_hit", 1.2)])
def test_hook_grab_and_riser_hit_pass_audio_realism_gate(tmp_path, kind, seconds):
    a = synthesize_sfx(kind, seconds=seconds, seed=11)
    b = synthesize_sfx(kind, seconds=seconds, seed=11)
    assert np.array_equal(a, b) and len(a) == round(seconds * sfx_synth.RATE)
    assert float(np.max(np.abs(a))) > 1e-4

    res = write_sfx_wav(kind, tmp_path / f"{kind}_{seconds}.wav", seconds=seconds, seed=11, bgm_rms_dbfs=-22.0)
    gate = res["realism_gate"]
    assert gate["verdict"] == "PASS" and gate["fails"] == [] and gate["warnings"] == [], gate

    # Must ALSO pass the strictest soft_organic -26 dBFS ceiling / 80Hz HPF / <6kHz gate!
    strict_gate = check_foley("soft_organic", samples=a, sr=sfx_synth.RATE, source_name=f"{kind}.wav", bgm_rms_dbfs=-22.0)
    assert strict_gate["verdict"] == "PASS" and strict_gate["fails"] == [] and strict_gate["warnings"] == [], strict_gate
    assert strict_gate["metrics"]["active_rms_dbfs"] <= -26.0
    assert strict_gate["metrics"]["sub80_ratio"] <= CEILINGS["soft_organic"]["max_sub80_ratio"]
    assert strict_gate["metrics"]["hf6k_ratio"] <= CEILINGS["soft_organic"]["max_hf_ratio"]


def test_shot_foley_end_at_cut_alignment_and_neutral_score_unchanged(tmp_path):
    sr = 48000
    bed = score([0, 48], 96, 24, tmp_path / "bed.wav", seed=0, mood="neutral")
    bed2 = score([0, 48], 96, 24, tmp_path / "bed2.wav", seed=0)
    assert bed.read_bytes() == bed2.read_bytes()

    cues = [
        ShotFoley(kind="hook_grab", at_s=0.0, seconds=0.25, align="start"),
        ShotFoley(kind="riser_hit", at_s=2.0, seconds=0.8, align="end_at_cut"),
        # Edge case: cue longer than at_s trims head so tail still lands cleanly at 0.4s
        ShotFoley(kind="riser_hit", at_s=3.5, seconds=0.6, align="end_at_cut"),
    ]
    foley_stem = tmp_path / "foley.wav"
    meta = mix_foley(bed, cues, tmp_path / "out.wav", total_s=4.0, fps=24, foley_out=foley_stem)
    assert meta["cues"][0]["resolved_start_s"] == pytest.approx(0.0)
    assert meta["cues"][0]["resolved_end_s"] == pytest.approx(0.25)
    assert meta["cues"][1]["align"] == "end_at_cut"
    assert meta["cues"][1]["resolved_start_s"] == pytest.approx(1.2)
    assert meta["cues"][1]["resolved_end_s"] == pytest.approx(2.0)
    assert meta["cues"][2]["resolved_start_s"] == pytest.approx(2.9)
    assert meta["cues"][2]["resolved_end_s"] == pytest.approx(3.5)

    with wave.open(str(foley_stem), "rb") as w:
        sig = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2).astype(np.float32) / 32768.0
    mono = sig[:, 0]
    # Silent gap between hook_grab (0.25s) and riser_hit start (1.20s), and after riser_hit end (2.00s..2.90s)
    assert float(np.max(np.abs(mono[int(0.35 * sr):int(1.15 * sr)]))) < 1e-4
    assert analyze_waveform(mono[int(1.25 * sr):int(1.98 * sr)], sr)["active_rms_dbfs"] > -45.0
    assert float(np.max(np.abs(mono[int(2.05 * sr):int(2.85 * sr)]))) < 1e-4

    # Head-trim edge case (POLISH-2): at_s=0.4s with 0.8s riser_hit -> starts at 0.0, ends at 0.4s, with 5ms linear fade-in
    head_foley = tmp_path / "head_foley.wav"
    head_meta = mix_foley(
        None,
        [ShotFoley(kind="riser_hit", at_s=0.4, seconds=0.8, align="end_at_cut")],
        tmp_path / "head.wav",
        total_s=2.0,
        fps=24,
        foley_out=head_foley,
    )
    assert head_meta["cue_count"] == 1
    assert head_meta["cues"][0]["placed"] is True and head_meta["cues"][0]["head_trimmed"] is True
    assert head_meta["cues"][0]["resolved_start_s"] == pytest.approx(0.0)
    assert head_meta["cues"][0]["resolved_end_s"] == pytest.approx(0.4)
    with wave.open(str(head_foley), "rb") as w:
        head_sig = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, 2).astype(np.float32) / 32768.0
    assert abs(float(head_sig[0, 0])) < 1e-4  # 5ms fade-in guarantees zero click at sample 0
    assert float(np.max(np.abs(head_sig[int(0.05 * sr):int(0.39 * sr), 0]))) > 1e-3

    # POLISH-2 edge case: align="end_at_cut" at at_s=0.0 has zero room before t=0 -> marked dropped and NOT counted in cue_count
    zero_meta = mix_foley(
        None,
        [ShotFoley(kind="riser_hit", at_s=0.0, seconds=0.8, align="end_at_cut")],
        tmp_path / "zero.wav",
        total_s=2.0,
        fps=24,
    )
    assert zero_meta["cue_count"] == 0
    assert zero_meta["cues"][0]["placed"] is False and zero_meta["cues"][0]["dropped"] is True
    assert zero_meta["cues"][0]["resolved_start_s"] == 0.0 and zero_meta["cues"][0]["resolved_end_s"] == 0.0
