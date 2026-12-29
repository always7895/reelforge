"""ReelForge v7.0.0 Module 2: Documentary Audio-First J/L-Cut timeline & Room Tone tests."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np

from reelforge import cli
from reelforge.post.doc_timeline import (
    DOC_PROFILES,
    DocShot,
    DocTimelineSpec,
    align_lj_cuts,
    assemble_doc_timeline,
    mix_room_tone,
    resolve_doc_profile,
    validate_doc_timeline,
)


def _write_speech_with_pauses(path: Path, sr: int = 48000) -> Path:
    """Create 3.0s WAV: speech [0..1.05s], silence valley [1.05..1.45s], speech [1.45..2.35s], silence [2.35..3.0s]."""
    n = int(3.0 * sr)
    t = np.arange(n, dtype=np.float64) / sr
    mono = np.zeros(n, dtype=np.float64)
    s1 = (t >= 0.05) & (t <= 1.05)
    s2 = (t >= 1.45) & (t <= 2.35)
    mono[s1] = 0.25 * np.sin(2.0 * np.pi * 240.0 * t[s1])
    mono[s2] = 0.25 * np.sin(2.0 * np.pi * 260.0 * t[s2])
    stereo = np.stack([mono, mono], axis=-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(stereo, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return path


def test_doc_profiles_and_overrides():
    assert set(DOC_PROFILES) == {"documentary_interview", "shorts_social", "broadcast_ebu"}
    p_doc = resolve_doc_profile("documentary_interview")
    assert p_doc.single_side_broll_max_s == 3.60 and p_doc.min_breath_gap_s == 0.80 and p_doc.room_tone_lufs == -48.0
    p_ebu = resolve_doc_profile("broadcast_ebu", {"min_breath_gap_s": 1.0})
    assert p_ebu.room_tone_lufs == -52.0 and p_ebu.min_breath_gap_s == 1.0


def test_validate_doc_timeline_blocks_double_bridge_pacing_and_short_breath():
    bad = DocTimelineSpec(
        profile="documentary_interview",
        shots=(
            DocShot(id="s1", kind="talking", duration_s=3.0, l_cut_s=0.6, text="我們從實驗室出發記錄每一刻", speech_duration_s=3.0, breath_after_s=0.3),
            DocShot(id="b1", kind="broll", duration_s=2.8),  # <= 3.60s receives BOTH prev L-cut and next J-cut!
            DocShot(id="s2", kind="talking", duration_s=3.0, j_cut_s=0.5, text="快", speech_duration_s=3.0),  # 3.0 s/char out of [0.20, 0.32]
        ),
    )
    r = validate_doc_timeline(bad)
    assert r["verdict"] == "FAIL"
    joined = "\n".join(r["fails"])
    assert "DOUBLE_SIDED_SHORT_BROLL_COLLISION" in joined
    assert "BREATH_GAP_TOO_SHORT" in joined
    assert "SPEECH_PACING_OUT_OF_BAND" in joined

    # Clean single-side bridge documentary cut passes
    good = DocTimelineSpec(
        profile="documentary_interview",
        shots=(
            DocShot(id="s1", kind="talking", duration_s=3.0, l_cut_s=0.5, text="我們在清晨走進安靜的工坊裡", speech_duration_s=3.0, breath_after_s=0.9),
            DocShot(id="b1", kind="broll", duration_s=2.8),
            DocShot(
                id="s2", kind="talking", duration_s=3.0, j_cut_s=0.0,
                text="Craftsmanship takes steady focus every morning for clear results",
                speech_duration_s=2.4, breath_after_s=0.9,
            ),
        ),
    )
    ok = validate_doc_timeline(good)
    assert ok["verdict"] == "PASS" and ok["fails"] == []


def test_align_lj_cuts_snaps_to_silence_valleys_and_words(tmp_path):
    wav = _write_speech_with_pauses(tmp_path / "voice.wav")
    words_p = tmp_path / "words.json"
    words_p.write_text(json.dumps({
        "words": [
            {"word": "hello,", "start": 0.05, "end": 1.05},
            {"word": "world.", "start": 1.45, "end": 2.35},
        ]
    }), encoding="utf-8")
    shots = [
        DocShot(id="s1", kind="talking", duration_s=1.18, l_cut_s=0.25),
        DocShot(id="s2", kind="broll", duration_s=1.82),
    ]
    aligned, edits = align_lj_cuts(shots, fps=24, words_json=words_p, audio_wav=wav, tolerance_s=0.20)
    assert edits[0]["snapped_anchor_s"] is not None
    # Snapped to exact 24 fps frame grid
    assert abs(aligned[0].duration_s * 24 - round(aligned[0].duration_s * 24)) < 1e-4


def test_mix_room_tone_eliminates_digital_vacuum_and_cli_works(tmp_path, capsys):
    voice = _write_speech_with_pauses(tmp_path / "voice.wav")
    out_rt = tmp_path / "mixed_rt.wav"
    res = mix_room_tone(voice, out_rt, total_s=3.0, room_tone_lufs=-48.0, seed=7)
    assert Path(res["out"]).is_file()
    assert res["digital_vacuum_free"] is True
    assert -52.0 <= res["measured_room_tone_dbfs"] <= -44.0
    assert res["min_window_floor_dbfs"] > -60.0  # no -inf dB silence drop!

    spec_p = tmp_path / "doc.json"
    spec_p.write_text(json.dumps({
        "fps": 24,
        "profile": "shorts_social",
        "voice_wav": str(voice),
        "shots": [
            {"id": "s1", "kind": "talking", "duration_s": 1.5, "l_cut_s": 0.2, "text": "清楚節奏讓畫面更自然", "speech_duration_s": 2.2, "breath_after_s": 0.6},
            {"id": "b1", "kind": "broll", "duration_s": 1.5},
        ],
    }), encoding="utf-8")
    assert cli.main(["doc-timeline", "validate", str(spec_p)]) == 0
    val = json.loads(capsys.readouterr().out)
    assert val["verdict"] == "PASS"

    asm = assemble_doc_timeline(DocTimelineSpec.model_validate_json(spec_p.read_bytes()), tmp_path / "out.mp4")
    assert asm["status"] == "HOLD_PLANNED" and asm["room_tone"]["digital_vacuum_free"] is True
