"""ReelForge v7.0.0 Modules 3, 4 & 5: lip_sync_gate v7, shorts_rhythm_gate, vocal EQ ducking & color_truth_gate tests."""
from __future__ import annotations

import json
import wave
from pathlib import Path

import cv2
import numpy as np

from reelforge import cli
from reelforge.clip.beatsync import Beats
from reelforge.media import Encoder
from reelforge.post import audio_master
from reelforge.qa import color_truth_gate, lip_sync_gate, shorts_rhythm_gate


def _write_stereo_wav(path: Path, samples: np.ndarray, sr: int = 48000) -> Path:
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes((np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes())
    return path


def _make_panning_face_sequence(n_frames: int = 60, *, stiff_upper: bool = True) -> tuple[list[np.ndarray], list[tuple[int, int, int, int]]]:
    """Synthetic textured background + face box panning horizontally at 2 px/frame to verify RANSAC camera subtraction."""
    h, w = 160, 200
    rng = np.random.default_rng(123)
    # Rich textured canvas wider than viewport so camera pan produces clear global flow
    canvas = rng.integers(50, 180, size=(h, w + 160), dtype=np.uint8)
    canvas = cv2.GaussianBlur(canvas, (3, 3), 0.8)

    # Fixed textured face patch (60x70)
    face_base = rng.integers(90, 170, size=(70, 60), dtype=np.uint8)
    face_base = cv2.GaussianBlur(face_base, (3, 3), 0.6)
    # Add eyes/brows landmarks in upper face
    cv2.circle(face_base, (18, 22), 4, 40, -1)
    cv2.circle(face_base, (42, 22), 4, 40, -1)

    frames: list[np.ndarray] = []
    boxes: list[tuple[int, int, int, int]] = []
    for i in range(n_frames):
        fy = 45
        patch = face_base.copy()
        if not stiff_upper:
            # Natural head/brow nod (+-3 px vertical oscillation in upper face)
            dy_brow = int(round(3.0 * np.sin(2.0 * np.pi * i / 10.0)))
            patch[8:34, :] = np.roll(patch[8:34, :], dy_brow, axis=0)
        # Mouth always moves vigorously while speaking
        open_h = int(4 + 5 * (0.5 + 0.5 * np.sin(2.0 * np.pi * i / 6.0)))
        cv2.ellipse(patch, (30, 54), (11, open_h), 0, 0, 360, 25, -1)
        # Slow 1 px/frame camera pan keeps face inside viewport across all frames
        frame = canvas[:, i:i + w].copy()
        fx_i = 120 - i
        frame[fy:fy + 70, fx_i:fx_i + 60] = patch
        frames.append(frame)
        boxes.append((fx_i, fy, 60, 70))
    return frames, boxes


def test_lip_sync_v7_ransac_liveliness_stiff_vs_alive():
    rms = [0.25] * 60
    stiff_frames, stiff_boxes = _make_panning_face_sequence(60, stiff_upper=True)
    r_stiff = lip_sync_gate.liveliness_flow_check(stiff_frames, stiff_boxes, rms, fps=24.0, min_fail_s=1.5)
    assert r_stiff["camera_compensated_frames"] >= 50
    assert r_stiff["verdict"] == "FAIL" and "STIFF_UPPER_FACE" in r_stiff["codes"]

    alive_frames, alive_boxes = _make_panning_face_sequence(60, stiff_upper=False)
    r_alive = lip_sync_gate.liveliness_flow_check(alive_frames, alive_boxes, rms, fps=24.0, min_fail_s=1.5)
    assert r_alive["verdict"] == "PASS" and not r_alive["fails"]


def test_lip_sync_v7_hf_air_deep_male_pass_vs_8khz_cliff_fail():
    sr = 48000
    n = sr * 2
    rng = np.random.default_rng(99)
    t = np.arange(n, dtype=np.float64) / sr
    # Room tone (-48 dBFS pink-ish) + deep male voice harmonics + natural gentle HF sibilance air
    room = rng.standard_normal(n) * (10.0 ** (-48.0 / 20.0))
    speech_env = ((t >= 0.4) & (t <= 1.6)).astype(np.float64)
    # Deep male voice (110 Hz fundamental + rich formants + subtle natural 6..12 kHz air, no brick-wall drop)
    voice = (
        0.22 * np.sin(2.0 * np.pi * 110.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 1800.0 * t)
        + rng.standard_normal(n) * 0.008  # natural broadband breath/sibilance air
    ) * speech_env
    clean_deep = room + voice
    r_ok = lip_sync_gate.audio_hf_air_check(samples_override=clean_deep, sample_rate_override=sr)
    assert r_ok["verdict"] == "PASS" and not r_ok["fails"]

    # Upsampled 16 kHz / brick-wall 8 kHz lowpass negative sample (zero energy > 8.0 kHz)
    spec = np.fft.rfft(voice)
    freqs = np.fft.rfftfreq(n, d=1.0 / sr)
    spec[freqs >= 7900.0] = 0.0
    brickwall = room + np.fft.irfft(spec, n=n)
    r_bad = lip_sync_gate.audio_hf_air_check(samples_override=brickwall, sample_rate_override=sr)
    assert r_bad["verdict"] == "FAIL" and "AUDIO_BANDWIDTH_DEGRADED" in r_bad["codes"]
    assert r_bad["delta_cliff_db"] < -32.0

    # Low sample rate < 44100 immediately fails
    r_sr = lip_sync_gate.audio_hf_air_check(samples_override=voice[::3], sample_rate_override=16000)
    assert r_sr["verdict"] == "FAIL" and "AUDIO_BANDWIDTH_DEGRADED" in r_sr["codes"]


def test_lip_sync_v7_bilabial_bpm_only_and_excludes_f():
    fps = 24.0
    # 72 frames (3.0s): aperture oscillates open (8.0) except true bilabial dips (0.5) at t=0.5s, 1.5s, 2.5s
    aperture = np.full(72, 8.0, dtype=np.float64)
    for t_s in (0.5, 1.5, 2.5):
        f_idx = int(round(t_s * fps))
        aperture[max(0, f_idx - 1):min(72, f_idx + 2)] = 0.5
    # Good b/p/m events pass in both word & phoneme modes
    ev_good = [
        {"word": "ball", "phoneme": "b", "start": 0.50},
        {"word": "paper", "phoneme": "p", "start": 1.50},
        {"word": "們", "start": 2.50},
        {"word": "fire", "phoneme": "f", "start": 1.00},  # labiodental 'f' MUST be excluded!
    ]
    r_ph = lip_sync_gate.bilabial_closure_check(aperture, fps, ev_good, mode="phoneme")
    assert r_ph["verdict"] == "PASS" and r_ph["events_checked"] == 3 and r_ph["hit_rate"] == 1.0

    # Only 'f' events -> skipped cleanly (never tested as bilabial)
    r_f_only = lip_sync_gate.bilabial_closure_check(aperture, fps, [{"word": "five", "phoneme": "f", "start": 1.0}], mode="word")
    assert r_f_only["verdict"] == "SKIP" and r_f_only["events_checked"] == 0

    # Negative sample: mouth stays wide open on b/p/m onsets
    ev_bad = [
        {"word": "book", "start": 1.0},
        {"word": "pen", "start": 2.0},
    ]
    r_bad = lip_sync_gate.bilabial_closure_check(aperture, fps, ev_bad, mode="word")
    assert r_bad["verdict"] == "FAIL" and "BILABIAL_CLOSURE_MISMATCH" in r_bad["codes"]


def test_vocal_band_peaking_eq_response_and_acrossover_fallback(tmp_path, monkeypatch):
    sr = 48000
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    # Multi-tone bed: 100 Hz bass + 1131 Hz vocal mid + 8000 Hz treble sparkle
    tone_100 = 0.20 * np.sin(2.0 * np.pi * 100.0 * t)
    tone_mid = 0.20 * np.sin(2.0 * np.pi * 1131.37 * t)
    tone_hi = 0.20 * np.sin(2.0 * np.pi * 8000.0 * t)
    bed = np.stack([tone_100 + tone_mid + tone_hi] * 2, axis=-1).astype(np.float32)
    voice = (0.25 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)

    ducked, stats = audio_master.peaking_eq_duck_samples(bed, voice, sr=sr, duck_db=-3.0)
    assert stats["min_gain_db"] <= -2.5

    # Measure FFT magnitude change in steady interior [0.5s..1.5s]
    sl = slice(sr // 2, sr + sr // 2)
    freqs = np.fft.rfftfreq(sr, d=1.0 / sr)
    mag_in = np.abs(np.fft.rfft(bed[sl, 0]))
    mag_out = np.abs(np.fft.rfft(ducked[sl, 0]))

    def _gain_db_at(f_hz: float) -> float:
        idx = int(np.argmin(np.abs(freqs - f_hz)))
        return float(20.0 * np.log10((mag_out[idx] + 1e-12) / (mag_in[idx] + 1e-12)))

    g_100 = _gain_db_at(100.0)
    g_mid = _gain_db_at(1131.37)
    g_hi = _gain_db_at(8000.0)
    assert -3.6 <= g_mid <= -2.3, f"expected ~-3 dB vocal dip, got {g_mid:.2f} dB"
    assert abs(g_100) < 0.6 and abs(g_hi) < 0.6, f"bass/treble should stay flat: {g_100:.2f}, {g_hi:.2f}"

    # Verify runtime fallback when acrossover probe reports unavailable
    monkeypatch.setattr(audio_master, "has_ffmpeg_acrossover", lambda **kw: False)
    bed_p = _write_stereo_wav(tmp_path / "bed.wav", bed, sr=sr)
    vox_p = _write_stereo_wav(tmp_path / "vox.wav", voice, sr=sr)
    out_p = tmp_path / "eq_mix.wav"
    res = audio_master.duck_vocal_band_eq(bed_p, vox_p, out_p, seconds=2.0, method="ffmpeg_lr4", apply_loudnorm=False)
    assert res["method_used"] == "peaking_eq" and "unavailable" in res["fallback_reason"]
    assert Path(res["out"]).is_file()


def test_shorts_rhythm_gate_beat_alignment_and_speed_check(tmp_path):
    # Create tiny valid video file
    vid = tmp_path / "short.mp4"
    with Encoder(vid, 64, 64, 24) as enc:
        for i in range(48):
            enc.write(np.full((64, 64, 3), (i * 5) % 255, dtype=np.uint8))

    good_beats = Beats(duration_s=2.0, bpm=120.0, confidence=0.85, beats=(0.0, 0.5, 1.0, 1.5))
    r_ok = shorts_rhythm_gate.run_gate(vid, beats_override=good_beats, cut_times_override=[0.50, 1.00, 1.50])
    assert r_ok["verdict"] == "PASS" and r_ok["alignment"]["median_err_ms"] == 0.0

    # Late entry + off-beat cuts fail
    bad_beats = Beats(duration_s=2.0, bpm=120.0, confidence=0.85, beats=(0.9, 1.4, 1.9))
    r_bad = shorts_rhythm_gate.run_gate(vid, beats_override=bad_beats, cut_times_override=[0.65, 1.15])
    assert r_bad["verdict"] == "FAIL"
    assert any("LATE_BEAT_ENTRY" in f for f in r_bad["fails"])
    assert any("CUT_OFF_BEAT_MEDIAN" in f for f in r_bad["fails"])

    # Speed check rejects unintended 0.80x slowmo, permits allow_slowmo=True
    tl_bad = {"fps": 24, "cuts": [{"id": "c1", "first": 0, "last": 23, "speed": 0.80}]}
    assert shorts_rhythm_gate.check_timeline_speeds(tl_bad)["fails"]
    tl_ok = {"fps": 24, "cuts": [{"id": "c1", "first": 0, "last": 23, "speed": 0.80, "allow_slowmo": True}]}
    assert not shorts_rhythm_gate.check_timeline_speeds(tl_ok)["fails"]


def test_color_truth_gate_ciede2000_bradford_and_motion_immune_flash(tmp_path, capsys):
    # 1. Sharma-Wu-Dalal (2005) canonical CIEDE2000 Pair #1 exact verification (expected 2.0425)
    de_ref = color_truth_gate.ciede2000((50.0, 2.6772, -79.7751), (50.0, 0.0, -82.7485))
    assert abs(de_ref - 2.0425) < 0.001

    # 2. Exact float32 D65 sRGB passthrough vs LUT-tinted shift
    ref_rgb = (180.0, 95.0, 62.0)
    frame_exact = np.full((64, 64, 3), (62, 95, 180), dtype=np.uint8)  # BGR
    r_exact = color_truth_gate.cielab_color_truth_check(frame_exact, ref_rgb, cgi_passthrough=True)
    assert r_exact["verdict"] == "PASS" and r_exact["delta_e00"] < 0.01

    frame_tinted = np.full((64, 64, 3), (42, 105, 195), dtype=np.uint8)  # shifted tint
    r_tint = color_truth_gate.cielab_color_truth_check(frame_tinted, ref_rgb, cgi_passthrough=True)
    assert r_tint["verdict"] == "FAIL" and any("CGI_LUT_CONTAMINATION" in f for f in r_tint["fails"])

    # 2b. Dark near-black RGB(1,1,1) vs RGB(2,2,2) regression: must NOT be misinterpreted as normalized white L*=100!
    frame_dark = np.full((32, 32, 3), (1, 1, 1), dtype=np.uint8)
    r_dark = color_truth_gate.cielab_color_truth_check(frame_dark, (2.0, 2.0, 2.0), cgi_passthrough=True)
    assert r_dark["lab_measured"][0] < 1.0 and r_dark["delta_e00"] < 1.0 and r_dark["verdict"] == "PASS"

    # 3. High-motion waterfall positive sample (high MAD every frame, steady luminance -> 0 false positives!)
    rng = np.random.default_rng(7)
    waterfall = [rng.integers(80, 160, size=(64, 64, 3), dtype=np.uint8) for _ in range(30)]
    r_wf = color_truth_gate.exposure_jump_check(waterfall, cut_frames=[])
    assert r_wf["verdict"] == "PASS" and r_wf["jumps"] == []

    # 4. Single-frame exposure flash jump inside steady shot -> caught at exact frame 15
    steady = [np.full((64, 64, 3), 90, dtype=np.uint8) for _ in range(30)]
    steady[15] = np.full((64, 64, 3), 210, dtype=np.uint8)
    r_flash = color_truth_gate.exposure_jump_check(steady, cut_frames=[])
    assert r_flash["verdict"] == "FAIL"
    assert any(j["frame"] == 15 for j in r_flash["jumps"])

    # 5. Legal hard-cut boundary masked cleanly -> PASS
    cut_vid = tmp_path / "cut_test.mp4"
    with Encoder(cut_vid, 64, 64, 24) as enc:
        for i in range(24):
            val = 60 if i < 12 else 190
            enc.write(np.full((64, 64, 3), val, dtype=np.uint8))
    tl_p = tmp_path / "tl.json"
    tl_p.write_text(json.dumps({"fps": 24, "cuts": [{"id": "a", "first": 0, "last": 11}, {"id": "b", "first": 12, "last": 23}]}), encoding="utf-8")
    assert cli.main(["color-truth", str(cut_vid), "--timeline", str(tl_p), "--json"]) == 0
    cli_res = json.loads(capsys.readouterr().out)
    assert cli_res["verdict"] == "PASS"
