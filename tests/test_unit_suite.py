from __future__ import annotations

import copy
import email.message
import functools
import hashlib
import http.client
import http.server
import io
import json
import math
import os
import random
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
import types
import urllib.error
import uuid
import wave
import weakref
from datetime import UTC, datetime, timedelta
from email.message import Message
from fractions import Fraction
from graphlib import CycleError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import unquote
from xml.etree import ElementTree as ET

import cv2
import numpy as np
import pytest
import render_regression
import yaml
from conftest import ROOT, moving, needs_ffmpeg
from PIL import Image, ImageDraw
from pydantic import BaseModel, ValidationError
from reelforge.analytics.ingest import number as _analytics_number
from reelforge.analytics.ingest import read_csv, summarize
from reelforge.audio.asr import RATE as _transcribe_RATE
from reelforge.audio.asr import FasterWhisperAligner, ScriptTimingEstimator
from reelforge.audio.voiceover import Captions, Ducking, Segment, Voiceover, synthesize
from reelforge.audio.voiceover import provider as _plugins_provider
from reelforge.audio.voiceover import provider as _voice_setup_provider
from reelforge.backends.blender_local import BlenderLocalBackend, scene_script
from reelforge.backends.comfy_custom import ComfyCustomBackend
from reelforge.backends.comfy_local import ComfyLocalBackend
from reelforge.backends.fal_video import FalVideoBackend, Ledger
from reelforge.clip.faces import detector as face_detector
from reelforge.clip.faces import haar
from reelforge.clip.silence import RATE as _silence_RATE
from reelforge.clip.silence import Run, keep, retime, silences, trim
from reelforge.export.base import Edit, Media, Shot, Stem
from reelforge.export.bundle import EXPORTERS, export
from reelforge.export.fcpxml import document
from reelforge.export.otio import timeline as otio
from reelforge.orchestration.cpm_dag import Slot, Task, critical_path, fund, index, schedule, select_projects, verify_schedule
from reelforge.pipeline.report import Report
from reelforge.pipeline.timing import ShotTime, resolve_timing
from reelforge.planner.hooks import variants as _hooks_variants
from reelforge.planner.topic import TopicError, parse_json, plan_topic
from reelforge.post.grade import Look, graded, read_cube
from reelforge.publish.platforms import PLATFORMS as _plugins_PLATFORMS
from reelforge.publish.platforms import XVideo, pick
from reelforge.publish.receipts import Book, Receipts
from reelforge.qa.hook_gate import density
from reelforge.qa.hook_gate import run_gate as _hooks_run_gate
from reelforge.schema.drama_bible import SeriesBible, check_series
from reelforge.schema.provenance import Asset, Provenance
from reelforge.sources.base import SOURCES, Fetch, SourceError, fetch
from render_regression import differences
from render_regression import main as _render_regression_main

import reelforge
from reelforge import clean, cli, doctor, hardware, memory, plugins, processes, skills, vram
from reelforge import media as _autopilot_media
from reelforge import media as _hang_media
from reelforge import media as _hardware_media
from reelforge import media as _media_media
from reelforge import media as _memory_media
from reelforge.audio import asr, breezy_runner, transcribe, tts, voice_setup, voiceover
from reelforge.audio.tts import PROVIDERS, ExternalCLITTSProvider, KokoroSubprocessTTSProvider, PrerecordedAudioProvider, SilentStubTTSProvider
from reelforge.audio.words import Word, Words, align_script_to_asr_words, estimate_words, join, script_lines
from reelforge.backends import JobSpec as _autopilot_JobSpec
from reelforge.backends import JobSpec as _cli_JobSpec
from reelforge.backends import comfy_custom as cc
from reelforge.backends import diffusers_local as dl
from reelforge.backends import fal_video, threejs_fx
from reelforge.backends import local_llm_router as lr
from reelforge.backends import manim_fx as mx
from reelforge.backends import threejs_fx as fx
from reelforge.backends.base import BackendError, Quiet, SourceRef, StartEndFrameSpec
from reelforge.backends.base import JobSpec as _backends_JobSpec
from reelforge.backends.base import JobSpec as _comfy_custom_JobSpec
from reelforge.backends.base import JobSpec as _comfy_once_JobSpec
from reelforge.backends.base import JobSpec as _fal_JobSpec
from reelforge.backends.base import JobSpec as _local_backends_JobSpec
from reelforge.backends.base import JobSpec as _schema_versions_JobSpec
from reelforge.backends.base import JobSpec as _threejs_JobSpec
from reelforge.backends.colab import BLENDER, COMFY, ColabBackend, fill
from reelforge.backends.comfy_remote import LOADERS, ComfyRemoteBackend, build_workflow, is_local
from reelforge.backends.flow import FlowBackend, FlowGate, FlowHalted, FlowNotReady, FlowPolicy, next_slot
from reelforge.backends.local_llm_router import LocalLLMRouter, Route
from reelforge.backends.procedural import ProceduralBackend, ProceduralSpec, painter
from reelforge.backends.registry import BACKENDS, backend, known, native
from reelforge.backends.registry import ready as _fal_ready
from reelforge.clip import beatsync, clipper, reframe
from reelforge.mcp_server import TOOLS
from reelforge.mcp_server import Server as _mcp_Server
from reelforge.media import (
    DRAFT,
    AudioDurationMismatchError,
    Codec,
    EncodeError,
    Encoder,
    atomic_write_json,
    audio_seconds,
    conform,
    contrast,
    decode,
    find_tool,
    is_draft,
    luminance,
    missing_colors,
    probe,
    read_image,
    sha256_file,
    write_image,
)
from reelforge.media import run as _clip_run
from reelforge.media import run as _export_run
from reelforge.media import run as _hang_run
from reelforge.media import run as _mcp_run
from reelforge.media import run as _media_run
from reelforge.media import run as _motion_run
from reelforge.media import run as _render_regression_run
from reelforge.media import run as _transcribe_run
from reelforge.media import run as _voice_run
from reelforge.media import run as _vqa_run
from reelforge.media import tool as _clip_tool
from reelforge.media import tool as _export_tool
from reelforge.media import tool as _hang_tool
from reelforge.media import tool as _mcp_tool
from reelforge.media import tool as _media_tool
from reelforge.media import tool as _motion_tool
from reelforge.media import tool as _render_regression_tool
from reelforge.media import tool as _transcribe_tool
from reelforge.media import tool as _voice_tool
from reelforge.media import tool as _vqa_tool
from reelforge.pipeline import autopilot
from reelforge.pipeline.autopilot import DEMO, Autopilot, Brief, BriefShot, cache_key, from_template
from reelforge.planner import topic
from reelforge.post import compose, cover_picker, grade, master_assembler, subtitles
from reelforge.post.audio_master import duck, master, score
from reelforge.post.master_assembler import POP, TARGET_CONTRAST, Card, CardLayer, Cut, Timeline, _frames, _over, assemble, captions, find_font, load_font, wrap
from reelforge.post.transitions import Transition
from reelforge.publish import PLATFORMS as _autopilot_PLATFORMS
from reelforge.publish import PLATFORMS as _doctor_PLATFORMS
from reelforge.publish import PLATFORMS as _publish_PLATFORMS
from reelforge.publish import Meta, publish_all
from reelforge.publish import base as pub
from reelforge.publish import cli as publish_cli
from reelforge.qa import declarative_eval as ev
from reelforge.qa import flash_gate, structure_gate, vqa_gate
from reelforge.qa import structure_gate as vg
from reelforge.qa.declarative_eval import PRESETS, load_suite
from reelforge.qa.declarative_eval import run as _structure_run
from reelforge.qa.structure_gate import text_contrast
from reelforge.qa.vqa_gate import Thresholds, compare, detect_frozen_background, duplicate_frames, psnr, sound_delay, split_by_camera, ssim, static_runs
from reelforge.qa.vqa_gate import main as _vqa_main
from reelforge.qa.vqa_gate import run_gate as _vqa_run_gate
from reelforge.sources import stock
from reelforge.studio import server as studio
from reelforge.studio.server import ACTIONS, byte_range, command
from reelforge.studio.server import Server as _studio_Server

W, H = (360, 640)
try:
    FONT = find_font()
except FileNotFoundError:
    FONT = None
needs_font = pytest.mark.skipif(FONT is None, reason='no CJK font installed')
def tl(cuts, total, **kw):
    return Timeline(**{'width': W, 'height': H, 'total_frames': total, 'cuts': cuts, **kw})
def cut(i, a, b, src='x.mp4', **kw):
    return Cut(id=i, first=a, last=b, source=src, **kw)
@pytest.mark.parametrize('cuts, total', [([('a', 0, 9), ('b', 11, 19)], 20), ([('a', 0, 9), ('b', 9, 19)], 20), ([('a', 0, 9)], 11), ([('a', 1, 9)], 10), ([('a', 0, 9), ('b', 10,
  8)], 9)])
def test_frame_conservation(cuts, total):
    with pytest.raises(ValidationError, match='expected to start|timeline declares'):
        tl([cut(*c) for c in cuts], total)
def test_cards_must_fit_the_timeline():
    for cards in ([Card(text='x', first=0, last=10)], [Card(text='x', first=0, last=5), Card(text='y', first=5, last=9)]):
        with pytest.raises(ValidationError):
            tl([cut('a', 0, 9)], 10, cards=cards)
@needs_ffmpeg
def test_source_checks(make_video):
    v = make_video(moving(20, W, H))
    assert tl([cut('a', 0, 9, v, sha256=sha256_file(v)), cut('b', 10, 19, v, trim=10)], 20).source_errors() == []
    text = ' '.join(tl([cut('a', 0, 9, v, trim=11), cut('b', 10, 19, v, trim=5, sha256='0' * 64), cut('c', 20, 21, 'none.mp4')], 22, fps=25).source_errors())
    for part in ('needs source frames 11..20', 'replays frames of a', 'hash mismatch', 'missing none.mp4', 'source runs at 24/1'):
        assert part in text
@needs_ffmpeg
def test_assembly_order_length_and_audio(make_video, tmp_path):
    (a, b), short_audio, out = ((make_video(moving(12, W, H)), make_video([np.full((H, W, 3), 128, np.uint8)] * 8)), make_video(moving(3, W, H), audio='sine=frequency=300'),
      tmp_path / '母帶.mp4')
    t = tl([cut('a', 0, 9, a, trim=2), cut('b', 10, 14, b)], 15, audio=short_audio)
    with pytest.raises(AudioDurationMismatchError, match='lasts 0.1. s, the picture 0.62 s'):
        assemble(t, out)
    assert not out.exists()
    _ = ((r := assemble(t.model_copy(update={'audio_loop': True}), out)), (info := probe(out)))
    assert r['frames'] == info['frames'] == 15 and info['channels'] and (r['sha256'] == sha256_file(out))
    got, src = (list(decode(out, W, H)), list(decode(a, W, H)))
    errors = [np.abs(got[0].astype(int) - f).mean() for f in src]
    assert int(np.argmin(errors)) == 2 and (abs(got[9].astype(int) - src[11]).mean() < 6 and abs(got[10].mean() - 128) < 3)
@needs_font
@pytest.mark.parametrize('color, bg', [('#FFFFFF', 255), ('#FFFFFF', 120), ('#1A1C1E', 0), ('#F2C14E', 230), ('#FFFFFF', 0)])
def test_backing_reaches_contrast_and_is_minimal(color, bg):
    _ = ((card := Card(text='雲端影像 STUDIO', first=0, last=0, color=color)), (layer := CardLayer(card, tl([cut('a', 0, 0)], 1), FONT)), (frame := np.full((H, W, 3), bg,
      np.uint8)))
    assert layer.solve([frame]) >= TARGET_CONTRAST and (layer.alpha == 0 or layer.worst(frame, layer.alpha - 0.05) < TARGET_CONTRAST)
    layer.draw(frame)
    x0, y0, x1, y1 = layer.lines[0]
    region, ink = (frame[y0:y1, x0:x1, ::-1], layer.text[y0:y1, x0:x1])
    assert contrast(luminance(layer.color), luminance(region[ink == 0])).min() >= 4.5
@needs_font
def test_contrast_is_local_and_per_line():
    _ = ((card := Card(text='第一行文字\n第二行文字', first=0, last=0)), (layer := CardLayer(card, tl([cut('a', 0, 0)], 1), FONT)))
    assert len(layer.lines) == 2
    frame = np.zeros((H, W, 3), np.uint8)
    assert layer.worst(frame, 0) > 20
    x0, y0, x1, y1 = layer.lines[1]
    frame[y0:y1, x1 - 20:x1] = 255
    assert layer.worst(frame, 0) < 1.1 and (layer.solve([np.zeros_like(frame), frame]) >= 4.5 and layer.alpha > 0)
@needs_font
def test_card_stays_in_the_safe_area_or_is_refused():
    t = tl([cut('a', 0, 0)], 1)
    for pos in ('top', 'center', 'bottom'):
        layer = CardLayer(Card(text='安全區內的一段比較長的說明文字 safe area', first=0, last=0, position=pos), t, FONT)
        x0, y0, x1, y1 = layer.box
        assert len(layer.lines) > 1 and all((a >= x0 and b >= y0 and (c <= x1) and (d <= y1) for a, b, c, d in layer.lines))
    with pytest.raises(ValueError, match='safe area'):
        CardLayer(Card(text='W' * 60, first=0, last=0, size=0.2), t, FONT)
    with pytest.raises(ValueError, match='no glyph'):
        CardLayer(Card(text='🧿', first=0, last=0), t, FONT)
    with pytest.raises(ValueError, match='cannot reach'):
        CardLayer(Card(text='灰', first=0, last=0, color='#767676'), t, FONT).solve([np.random.default_rng(0).integers(0, 255, (H, W, 3), np.uint8)])
def test_wrap_keeps_every_character():
    class Mono:
        getlength = staticmethod(len)
    _ = ((text := '雲端影像工作室 frame craft studio 測試'), (lines := wrap(text, Mono, 8)))
    assert all(len(x) <= 8 for x in lines) and ''.join(lines).replace(' ', '') == text.replace(' ', '')
@needs_ffmpeg
@needs_font
def test_card_survives_encoding(make_video, tmp_path):
    bright = [np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in moving(10, W, H)]
    v, out = (make_video(bright), tmp_path / 'm.mp4')
    _ = ((t := tl([cut('a', 0, 9, v)], 10, cards=[Card(text='雲端影像工作室', first=2, last=7)])), (r := assemble(t, out, FONT)))
    assert r['cards'][0]['contrast'] >= 4.5 and r['cards'][0]['backing'] > 0
    layer, (got, src) = (CardLayer(t.cards[0], t, FONT), (list(decode(out, W, H)), list(decode(v, W, H))))
    x0, y0, x1, y1 = layer.lines[0]
    far = layer.text[y0:y1, x0:x1] == 0
    far &= ~np.lib.stride_tricks.sliding_window_view(np.pad(layer.text[y0:y1, x0:x1] > 0, 3), (7, 7)).any(axis=(2, 3))
    for i in range(2, 8):
        assert np.percentile(contrast(1.0, luminance(got[i][y0:y1, x0:x1, ::-1][far])), 5) >= 4.5
    assert np.abs(got[1].astype(int) - src[1]).mean() < 4 and np.abs(got[8].astype(int) - src[8]).mean() < 4
STYLES = ('edge_band', 'clean_shadow', 'box')
@needs_font
@pytest.mark.parametrize('position', ['top', 'center', 'bottom'])
def test_edge_band_is_a_smooth_gradient_to_the_frame_edge(position):
    _ = ((layer := CardLayer(Card(text='雲端影像', first=0, last=0, position=position, backing='edge_band'), tl([cut('a', 0, 0)], 1), FONT)), (column := layer.backing[:, 0]))
    assert (layer.backing == column[:, None]).all() and (np.abs(np.diff(column)).max() < 0.05 and column.min() == 0)
    _, y0, _, y1 = layer.lines[0]
    assert (column[y0 - layer.rim:y1 + layer.rim] == 1).all() and (column[0], column[-1]) == {'top': (1, 0), 'center': (0, 0), 'bottom': (0, 1)}[position]
@needs_font
def test_clean_shadow_follows_the_letters():
    shadow, box = (CardLayer(Card(text='I          I', first=0, last=0, backing=b), tl([cut('a', 0, 0)], 1), FONT) for b in ('clean_shadow', 'box'))
    x0, y0, x1, y1 = shadow.lines[0]
    at = ((y0 + y1) // 2, (x0 + x1) // 2)
    assert shadow.backing[at] < 0.05 and box.backing[at] == 1 and (shadow.backing[shadow.zone] == 1).all()
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('color', ['#FFFFFF', '#F2C14E', '#1A1C1E'])
def test_three_layers_keep_wcag_after_yuv420p(style, color, make_video, tmp_path):
    _ = ((shade := (60 if color != '#1A1C1E' else -40)), (v := make_video([np.clip(f.astype(int) + shade, 0, 255).astype(np.uint8) for f in moving(16, W, H)])), (cards := [Card(
      text='雲端 STUDIO', first=0, last=15, position=p, backing=style, color=color, motion='rise', motion_frames=6) for p in ('top', 'center', 'bottom')]))
    t, out = (tl([cut('a', 0, 15, v)], 16, cards=cards), tmp_path / 'm.mp4')
    assert all(c['contrast'] >= TARGET_CONTRAST for c in assemble(t, out, FONT)['cards']) and probe(out)['pix_fmt'] == 'yuv420p'
    got = text_contrast(out, t, FONT)
    assert min(got.values()) >= 4.5, got
@needs_ffmpeg
@needs_font
def test_small_bright_spots_do_not_split_solver_and_gate(make_video, tmp_path):
    film = []
    for i in range(12):
        f = np.full((H, W, 3), 12, np.uint8)
        for k in range(9):
            f[470 + 8 * (k % 3):474 + 8 * (k % 3), 60 + 28 * k + i:64 + 28 * k + i] = 250
        film.append(f)
    t, out = (tl([cut('a', 0, 11, make_video(film))], 12, cards=[Card(text='光點經過文字', first=0, last=11, backing='edge_band')]), tmp_path / 'm.mp4')
    assemble(t, out, FONT)
    assert text_contrast(out, t, FONT)['bottom'] >= 4.5
@needs_font
def test_rise_moves_then_settles():
    _ = ((card := Card(text='上升', first=0, last=20, motion='rise', motion_frames=8, backing='edge_band')), (layer := CardLayer(card, tl([cut('a', 0, 20)], 21), FONT)))
    def drawn(i):
        return ((f := np.zeros((H, W, 3), np.uint8)), layer.draw(f, i), f)[-1]
    def middle(f):
        return ((y := np.nonzero(f.max(axis=(1, 2)) > 20)[0]), y.mean())[-1]
    frames = [drawn(i) for i in range(12)]
    assert (middle(frames[1]) > middle(frames[4]) > middle(frames[8]) and frames[1].max() < frames[8].max() == 255) and ((frames[8] == frames[11]).all() and (frames[8] == drawn(
      None)).all())
    with pytest.raises(ValidationError, match='before its motion'):
        tl([cut('a', 0, 9)], 10, cards=[Card(text='x', first=0, last=5, motion='rise')])
@needs_ffmpeg
@pytest.mark.parametrize('enter', ['punch', 'dip'])
def test_transitions_change_own_frames_only(enter, make_video, tmp_path):
    (a, b), films = ((make_video(moving(12, W, H)), make_video(moving(12, W, H, start=30))), [])
    for i, kind in enumerate(('cut', enter)):
        _ = (assemble(tl([cut('a', 0, 9, a), cut('b', 10, 19, b, enter=kind)], 20), tmp_path / f'{i}.mp4'), films.append(list(decode(tmp_path / f'{i}.mp4', W, H))))
    gap = [np.abs(x.astype(int) - y).mean() for x, y in zip(*films)]
    assert len(films[1]) == 20 and max(gap[:10]) < 3 and (gap[10] > 8) and (gap[10] > gap[13]) and (max(gap[17:]) < 3)
def solve_from_a_list(layer, frames):
    kept, step = (list(frames), 0)
    for f in kept:
        while layer.worst(f, step * 0.05) < TARGET_CONTRAST:
            step += 1
    return (step * 0.05, min(layer.worst(f, step * 0.05) for f in kept))
@needs_font
@pytest.mark.parametrize('backing', STYLES)
def test_streaming_solver_gives_the_contrast_of_the_old_one_without_keeping_the_frames(backing):
    n, alive, most = (60, 0, 0)
    class Frame(np.ndarray):
        pass
    def gone():
        nonlocal alive
        alive -= 1
    def film():
        nonlocal alive, most
        for i in range(n):
            _ = ((f := np.clip(np.random.default_rng(i).integers(0, 120, (H, W, 3)) + 130 * np.sin(np.pi * i / n), 0, 255).astype(np.uint8).view(Frame)), weakref.finalize(f, gone))
            alive += 1
            most = max(most, alive)
            yield f
    t = tl([cut('a', 0, n - 1)], n)
    new, old = (CardLayer(Card(text='串流求解 STREAM', first=0, last=n - 1, backing=backing), t, FONT) for _ in range(2))
    got = new.solve(film)
    assert most <= 3, f'{most} of {n} frames were held at once'
    alpha, low = solve_from_a_list(old, film())
    assert new.alpha == alpha > 0 and abs(got - low) <= 0.05 and (got >= TARGET_CONTRAST)
def brief(**kw):
    return Brief.model_validate(json.loads(DEMO.read_text(encoding='utf-8')) | kw)
@pytest.fixture(scope='module')
def demo(tmp_path_factory):
    return ((out := (tmp_path_factory.mktemp('示範') / 'demo')), (code := cli.main(['autopilot', '--demo', '--ab', '--out', str(out)])), (code, out, json.loads((
      out / 'report.json').read_text(encoding='utf-8'))))[-1]
@needs_ffmpeg
@needs_font
def test_demo_runs_all_eight_stages_and_holds(demo):
    code, out, r = demo
    assert code == 0 and r['status'] == 'HOLD', r['stages'][-1]
    assert [s['name'] for s in r['stages']] == ['timing', 'routing', 'storyboard', 'schedule', 'shots', 'look', 'sound', 'quality gates', 'rules', 'publish'] and [s['status'] for
      s in r['stages']] == ['PASS'] * 9 + ['HOLD'] and ([s['stage'] for s in r['stages']] == [0, 0, 1, 2, 3, 4, 5, 6, 7, 8] and r['schema_version'] == 1 and (r['error_code'] ==
      ''))
    for v in 'AB':
        info = probe(out / f'film_{v}.mp4')
        assert (info['width'], info['height'], info['frames'], info['codec'], info['pix_fmt'], info['audio_codec']) == (540, 960, 144, 'h264', 'yuv420p', 'aac')
        film = r['stages'][7]['films'][v]
        assert (film['structure']['verdict'] == film['technical']['verdict'] == 'PASS' and film['technical']['frozen_background'] == []) and min(film['structure']['contrast']
          .values()) >= 4.5 and (film['structure']['sync']['sync_evidence'] == 'by_construction') and (json.loads((out / f'film_{v}.timeline.json').read_text(encoding='utf-8'))[
          'audio'].endswith(f'master_{v}.wav') and (out / f'master_{v}.wav').is_file()) and (read_image(out / f'report_{v}.png').shape == (1120, 1600, 3))
    assert r['forecast']['status'] == 'UNVERIFIED'
@needs_ffmpeg
@needs_font
def test_demo_package_covers_six_platforms_and_sends_nothing(demo):
    _, out, r = demo
    rows = r['stages'][-1]['platforms']
    assert (len(rows) == 6 and {x['status'] for x in rows} == {'dry_run'} and (not list(out.rglob('receipt*.json')))) and (out / 'publish/video.mp4').read_bytes() == (
      out / 'film_A.mp4').read_bytes()
@needs_ffmpeg
@needs_font
def test_second_run_reuses_shots_and_a_tampered_clip_is_rendered_again(demo, tmp_path):
    _, first, _ = demo
    _ = (shutil.copytree(first, tmp_path / 'again'), (pilot := Autopilot(brief(), tmp_path / 'again', ab=True)), pilot.resolve(), pilot.route(), pilot.storyboard(), pilot.plan())
    assert pilot.twin == {'hook-b': 'hook-a'} and pilot.render()['rendered'] == []
    (tmp_path / 'again/clips/shot-02.mp4').write_bytes(b'x')
    assert pilot.render()['rendered'] == ['shot-02']
@pytest.fixture
def approve(demo, tmp_path, monkeypatch):
    _ = ((out := (tmp_path / 'hold')), shutil.copytree(demo[1], out), (web := tiktok('PROCESSING_UPLOAD')), setattr(web, 'answers', list(web.answers)), monkeypatch.setenv(
      'REELFORGE_TIKTOK_TOKEN', 't0ken-for-tests'), (fakes := {n: functools.partial(c, http=web, sleep=lambda s: None) for n, c in _autopilot_PLATFORMS.items()}),
      monkeypatch.setattr(autopilot, 'publish_all', functools.partial(publish_all, publishers=fakes)), [monkeypatch.setattr(owner, name, lambda *a, **k: pytest.fail(
      'an approval made something')) for owner, name in ((autopilot, 'assemble'), (autopilot.audio_master, 'master'), (autopilot.vqa_gate, 'run_gate'), (autopilot.structure_gate,
      'run_gate'), (autopilot.hook_gate, 'run_gate'), (Autopilot, 'render'))])
    def go(*options, brief=out / 'brief.json'):
        return cli.main(['autopilot', str(brief), '--out', str(out), '--approve-publish', *options])
    go.out, go.web = (out, web)
    return go
def uploads(web):
    return [body for method, _, _, body in web.calls if method == 'PUT']
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize('options, name', [((), 'film_A.mp4'), (('--ab', '--variant', 'B'), 'film_B.mp4')])
def test_an_approval_sends_the_film_that_was_on_hold_and_makes_nothing(approve, options, name):
    hold, (film, other) = ((approve.out / 'report.json').read_bytes(), ((approve.out / f'film_{v}.mp4').read_bytes() for v in ('AB' if name == 'film_A.mp4' else 'BA')))
    assert approve(*options) == 2 and (uploads(approve.web) == [film] and film != other and ((approve.out / name).read_bytes() == film))
    _ = ((r := json.loads((approve.out / f'publish_report_{name[5]}.json').read_text(encoding='utf-8'))), (row := r['stages'][0]))
    assert (r['status'], r['error_code'], len(r['stages']), row['film']) == ('WAITING', 'PUBLISH_PROCESSING', 1, name) and row['sha256'] == json.loads(hold)['stages'][7]['films'][
      name[5]]['sha256'] == sha256_file(approve.out / name) and (r['brief_sha256'] == json.loads(hold)['brief_sha256'] == sha256_file(approve.out / 'brief.json')) and ((
      approve.out / 'report.json').read_bytes() == hold)
    approve.web.answers[-1] = ('status/fetch', {'error': {'code': 'ok'}, 'data': {'status': 'SEND_TO_USER_INBOX'}})
    assert approve(*options) == 0 and uploads(approve.web) == [film]
def change_brief(out):
    _ = ((b := json.loads((out / 'brief.json').read_text(encoding='utf-8'))), b['meta'].__setitem__('title', 'Another title'), (out / 'brief.json').write_text(json.dumps(b),
      encoding='utf-8'))
def change_film(out):
    with open(out / 'film_A.mp4', 'r+b') as f:
        _ = (f.seek(-1, 2), (last := f.read(1)), f.seek(-1, 2), f.write(bytes([last[0] ^ 1])))
def change_report(out, **new):
    _ = ((r := json.loads((out / 'report.json').read_text(encoding='utf-8'))), (out / 'report.json').write_text(json.dumps(r | new), encoding='utf-8'))
def forget(out, field):
    stages = json.loads((out / 'report.json').read_text(encoding='utf-8'))['stages']
    del stages[-1][field]
    change_report(out, stages=stages)
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize('change, why', [(change_brief, 'not the one this film was made from'), (change_film, 'not the file that passed the gates'), (lambda out: (
  out / 'film_A.mp4').unlink(), 'not the file'), (lambda out: (out / 'report.json').unlink(), 'no finished film on HOLD'), (lambda out: (out / 'report.json').write_text('{',
  encoding='utf-8'), 'no finished film on HOLD'), (lambda out: (out / 'provenance.json').unlink(), 'no finished film on HOLD'), (lambda out: change_report(out, status='FAIL'),
  'ended with FAIL'), (lambda out: change_report(out, stages=[]), 'made no film A'), (lambda out: (out / 'provenance.json').write_text((out / 'provenance.json').read_text(
  encoding='utf-8') + ' ', encoding='utf-8'), 'provenance.json is not the one'), (lambda out: forget(out, 'provenance_sha256'), 'an older version of ReelForge')])
def test_an_approval_without_the_watched_film_is_refused(approve, capsys, change, why):
    _ = (change(approve.out), (before := {p: p.stat().st_mtime_ns for p in approve.out.rglob('*')}))
    assert approve() == 1
    said = capsys.readouterr().out
    assert ('APPROVAL_STALE' in said and why in said and ('Run again without --approve-publish' in said)) and (approve.web.calls == [] and before == {p: p.stat().st_mtime_ns for
      p in approve.out.rglob('*')})
@needs_ffmpeg
@needs_font
def test_an_approval_after_the_rules_changed_is_refused(approve, tmp_path, monkeypatch, capsys):
    _ = ((rules := Path(PRESETS['general_creative']).read_text(encoding='utf-8')), (tmp_path / 'rules.yaml').write_text(rules.replace('rules:\n',
      "rules:\n  - {id: NEW, type: forbid_regex, value: 'a word that is forbidden now'}\n", 1), encoding='utf-8'), monkeypatch.setitem(PRESETS, 'general_creative',
      tmp_path / 'rules.yaml'))
    assert approve() == 1 and 'are not the ones this film was checked with' in capsys.readouterr().out and (approve.web.calls == [])
@needs_ffmpeg
@needs_font
def test_a_platform_that_refuses_the_film_does_not_stop_the_others(approve, monkeypatch, capsys):
    _ = (monkeypatch.setattr(_autopilot_PLATFORMS['youtube_shorts'], 'max_s', 1), (pilot := Autopilot(Brief.model_validate_json((approve.out / 'brief.json').read_bytes()),
      approve.out, ab=True)), (row := pilot.package(autopilot.Provenance.model_validate_json((approve.out / 'provenance.json').read_bytes()))))
    assert ((row['status'], row['error_code']) == ('HOLD', '') and 'youtube_shorts: duration' in row['detail'] and ('tiktok' not in row['detail'])) and approve.web.calls == [
      ] and (approve() == 2 and len(uploads(approve.web)) == 1)
    approve.web.answers[-1] = ('status/fetch', {'error': {'code': 'ok'}, 'data': {'status': 'SEND_TO_USER_INBOX'}})
    assert approve() == 1 and len(uploads(approve.web)) == 1
    _ = ((r := json.loads((approve.out / 'publish_report_A.json').read_text(encoding='utf-8'))), (states := {p['platform']: p['status'] for p in r['stages'][0]['platforms']}))
    assert r['error_code'] == 'PUBLISH_BLOCKED' and states['youtube_shorts'] == 'blocked' and (states['tiktok'] == 'drafted')
def test_an_approval_before_any_run_is_refused_and_leaves_no_folder(tmp_path):
    r = Autopilot(brief(), tmp_path / 'new', approve_publish=True).run()
    assert (r['status'], r['error_code']) == ('FAIL', 'APPROVAL_STALE') and (not (tmp_path / 'new').exists())
@needs_ffmpeg
@needs_font
def test_a_film_that_changes_while_it_is_copied_is_not_sent(approve, monkeypatch):
    from reelforge.publish import package
    monkeypatch.setattr(package.shutil, 'copyfile', lambda a, b, real=shutil.copyfile: (change_film(approve.out), real(a, b)))
    assert approve() == 1 and approve.web.calls == []
@needs_ffmpeg
@needs_font
def test_an_unchanged_brief_encodes_nothing_again_and_any_change_does(demo, tmp_path, monkeypatch):
    out, done = (tmp_path / 'again', [])
    _ = (shutil.copytree(demo[1], out), (before := sha256_file(out / 'film_A.mp4')), monkeypatch.setattr(autopilot, 'assemble', lambda *a, real=autopilot.assemble, **k:
      done.append('film') or real(*a, **k)), monkeypatch.setattr(autopilot.audio_master, 'master', lambda *a, real=master, **k: done.append('master') or real(*a, **k)))
    def again(b):
        _ = (done.clear(), (r := Autopilot(b, out).run()))
        assert r['status'] == 'HOLD', r['stages'][-1]
        return (done, r['stages'][6]['films']['A']['reused'], r['stages'][7]['films']['A'])
    b = Brief.model_validate_json((out / 'brief.json').read_bytes())
    made, master_kept, film = again(b)
    assert made == [] and master_kept and film['reused'] and (film['sha256'] == before == sha256_file(out / 'film_A.mp4')) and (film['technical']['fails'] == [])
    monkeypatch.setattr(autopilot, '__version__', '0.0.0')
    assert again(b)[0] == ['master', 'film']
    change_film(out)
    assert again(b)[0] == ['film']
    (out / 'master_A.made.json').write_text('[]', encoding='utf-8')
    assert again(b)[0] == ['master']
    card = b.model_copy(update={'shots': (b.shots[0].model_copy(update={'card': 'Light bends'}), *b.shots[1:])})
    made, _, film = again(card)
    assert made == ['film'] and film['sha256'] != before
@needs_ffmpeg
@needs_font
def test_cloud_shot_waits_then_continues_with_the_delivered_clip(tmp_path, capsys, frame_files, make_video):
    _ = ((b := json.loads(DEMO.read_text(encoding='utf-8'))), b['shots'].__setitem__(0, {'picture': 'Waves break on rocks', 'cause': 'Wind drives the swell', 'seconds': 1, 'kind':
      'video', 'engine': 'colab', 'start': str(frame_files[0]), 'job': {'width': 720, 'height': 1280}, 'card': 'Waves', 'enter': 'punch'}), (path := (tmp_path / 'b.json')),
      path.write_text(json.dumps(b), encoding='utf-8'))
    assert cli.main(['autopilot', str(path), '--out', str(tmp_path / 'o')]) == 2 and 'clips/shot-02.mp4' in capsys.readouterr().out
    r = json.loads((tmp_path / 'o/report.json').read_text(encoding='utf-8'))
    assert r['status'] == 'WAITING' and r['error_code'] == 'CLIP_MISSING' and (len(r['stages']) == 5)
    shutil.copyfile(make_video(moving(40, 720, 1280), fps=30), tmp_path / 'o/clips/shot-02.mp4')
    assert cli.main(['autopilot', str(path), '--out', str(tmp_path / 'o')]) == 1
    _ = ((r := json.loads((tmp_path / 'o/report.json').read_text(encoding='utf-8'))), (last := r['stages'][-1]))
    assert (last['name'] == 'publish' and r['error_code'] == 'RIGHTS_BLOCKED' and (r['stages'][4]['rendered'] == []) and (r['stages'][4]['converted'] == ['shot-02'])) and (
      'shot-02: commercial use unknown' in last['detail'] and 'shot-02-start: commercial use unknown' in last['detail']) and ((tmp_path / 'o/film_A.mp4').is_file() and (not (
      tmp_path / 'o/film_B.mp4').exists()))
    _ = (b.__setitem__('assets', [{'asset_id': 'shot-02', 'commercial_use': 'allowed', 'license_id': 'own work'}, {'asset_id': 'shot-02-start', 'commercial_use': 'allowed'}]),
      path.write_text(json.dumps(b), encoding='utf-8'))
    assert cli.main(['autopilot', str(path), '--out', str(tmp_path / 'o')]) == 0
    record = {a['asset_id']: a for a in json.loads((tmp_path / 'o/provenance.json').read_text(encoding='utf-8'))['assets']}
    assert (record['shot-02']['origin'] == 'provided' and record['shot-02']['provider'] == '' and (record['shot-02']['parents'] == ['shot-02-start'])) and (record['hook-a'][
      'origin'] == 'generated' and record['hook-a']['provider'] == 'procedural' and (len(record['hook-a']['workflow_sha256']) == 64)) and (record['film-A']['sha256'] ==
      sha256_file(tmp_path / 'o/film_A.mp4') and record['score-A']['origin'] == 'synthesized')
def test_budget_stops_paid_shots(tmp_path, frame_files):
    _ = ((b := json.loads(DEMO.read_text(encoding='utf-8'))), b['shots'].__setitem__(0, {'picture': 'a', 'cause': 'b', 'seconds': 4, 'kind': 'video', 'engine': 'flow', 'start':
      str(frame_files[0]), 'end': str(frame_files[1])}), (r := Autopilot(Brief.model_validate(b), tmp_path / 'o').run()))
    assert r['status'] == 'FAIL' and 'budget is 0' in r['stages'][-1]['detail'] and (r['error_code'] == 'BUDGET_EXCEEDED') and (len(r['stages']) == 4)
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize('change, stage, word', [({'shots': [{'picture': 'p', 'cause': 'c', 'seconds': 1.5, 'params': {'effect': 'ribbons'}, 'card': 'Guaranteed viral'}]},
  'rules', 'UNVERIFIED_REACH'), ({'shots': [{'picture': 'p', 'cause': 'c', 'seconds': 1.5, 'source': 'still.mp4'}]}, 'quality gates', 'background frozen')])
def test_a_failed_gate_stops_before_the_package(change, stage, word, tmp_path, make_video, monkeypatch):
    if stage == 'quality gates':
        change['shots'][0]['source'] = str(make_video(still_background(36, 540, 960)))
    _ = ((pilot := Autopilot(brief(width=540, height=960, **change), tmp_path / 'o')), monkeypatch.setattr(pilot, 'publish', lambda: pytest.fail('publish was reached')), (
      r := pilot.run()), (last := r['stages'][-1]))
    assert (r['status'] == 'FAIL' and last['name'] == stage and (word in last['detail']) and (r['error_code'] == ('RULES' if stage == 'rules' else 'QUALITY_GATE'))
      ) and pilot.engine['shot-02'] == ('procedural' if stage == 'rules' else 'source')
def still_background(n, w, h):
    _ = ((rng := np.random.default_rng(3)), (wall := np.kron(rng.integers(40, 200, (h // 20, w // 20, 3), np.uint8), np.ones((20, 20, 1), np.uint8))), (out := []))
    for i in range(n):
        _ = ((f := wall.copy()), (x := (w // 3 + 4 * i)))
        f[h // 3:2 * h // 3, x:x + w // 6] = 240
        out.append(f)
    return out
def test_brief_rules():
    with pytest.raises(ValidationError, match='same length'):
        brief(hooks=[{'picture': 'a', 'cause': 'b', 'seconds': 2}, {'picture': 'a', 'cause': 'b', 'seconds': 1}])
    with pytest.raises(ValidationError, match='unknown engine'):
        brief(shots=[{'picture': 'a', 'cause': 'b', 'seconds': 2, 'engine': 'magic'}])
    with pytest.raises(ValidationError, match='unknown platforms'):
        brief(platforms=['myspace'])
    with pytest.raises(ValidationError, match='needs a source file'):
        brief(shots=[{'picture': 'a', 'cause': 'b', 'seconds': 2, 'engine': 'source'}])
    with pytest.raises(ValidationError, match='nothing in the brief'):
        brief(assets=[{'asset_id': 'typo'}])
    with pytest.raises(ValueError, match='two hooks'):
        Autopilot(brief(hooks=[{'picture': 'a', 'cause': 'b', 'seconds': 2}]), 'x', ab=True)
    b = from_template('How rivers bend')
    assert b.meta.title == 'How rivers bend' and b.hooks[0].card != b.hooks[1].card and ((b.width, b.height) == (1080, 1920))
def test_cli_wants_one_source_and_never_publishes_the_demo():
    for args in ([], ['--demo', '--template', 'x'], ['--demo', '--approve-publish'], ['--template', 'x', '--approve-publish'], ['--topic', 'x', '--approve-publish'], ['--topic',
      'x', '--demo'], ['--demo', '--llm']):
        with pytest.raises(SystemExit):
            cli.main(['autopilot', *args])
def test_shots_get_stable_ids_that_are_written_back():
    _ = ((one := {'picture': 'a', 'cause': 'b', 'seconds': 1, 'params': {'effect': 'ribbons'}}), (b := brief(shots=[one, {**one, 'id': 'finale'}, one])))
    assert [s.id for s in (*b.hooks, *b.shots)] == ['hook-a', 'hook-b', 'shot-02', 'finale', 'shot-04']
    _ = ((again := json.loads(b.model_dump_json())), again.__setitem__('shots', [again['shots'][2], one, *again['shots'][:2]]))
    assert [s.id for s in Brief.model_validate(again).shots] == ['shot-04', 'shot-03', 'shot-02', 'finale']
    with pytest.raises(ValidationError, match='duplicate shot id'):
        brief(shots=[{**one, 'id': 'x'}, {**one, 'id': 'x'}])
def test_timing_is_settled_before_any_engine_is_chosen(tmp_path, monkeypatch):
    t = resolve_timing(brief(), 'AB')
    assert [s.id for s in t['B'].shots] == ['hook-b', 'shot-02', 'shot-03', 'shot-04'] and t['A'].starts == t['B'].starts == [0, 48, 72, 114] and (t['A'].total_frames == 144)
    _ = (monkeypatch.setitem(autopilot.ENGINES, 'fx', ()), (r := Autopilot(brief(), tmp_path / 'o').run()))
    assert [s['name'] for s in r['stages']] == ['timing', 'routing'] and r['stages'][0]['frames'] == 144 and (r['error_code'] == 'ENGINE_UNAVAILABLE')
    written = json.loads((tmp_path / 'o/report.json').read_text(encoding='utf-8'))
    assert written['status'] == 'FAIL' and [s['id'] for s in json.loads((tmp_path / 'o/brief.json').read_text(encoding='utf-8'))['shots']] == ['shot-02', 'shot-03', 'shot-04']
def test_a_new_optional_job_field_keeps_every_cache_key():
    class NextJobSpec(_autopilot_JobSpec):
        lora: str | None = None
        quality: int = 5
    _ = ((data := {'id': 'shot-02', 'project': 'p', 'kind': 'fx', 'width': 540, 'height': 960, 'num_frames': 24, 'seed': 21, 'params': {'effect': 'caustics'}}), (key := cache_key(
      'procedural', _autopilot_JobSpec(**data), 'workflow')))
    assert key == '06b9449640e91a6088c661abc109ab36dd3604331a1cdf48243039e01705333a' and cache_key('procedural', NextJobSpec(**data), 'workflow') == key and (cache_key(
      'procedural', _autopilot_JobSpec(**data, fps=24, prompt=''), 'workflow') == key)
    for other in (cache_key('procedural', NextJobSpec(**data, quality=6), 'workflow'), cache_key('procedural', _autopilot_JobSpec(**data), 'new workflow'), cache_key('threejs',
      _autopilot_JobSpec(**data), 'workflow')):
        assert other != key
def test_frame_rules_come_from_the_registry():
    assert (native('colab', 'video', {}, 48, 24) == (49, 24) and native('comfy_local', 'video', {'engine': 'ltx'}, 48, 24) == (49, 24)) and (native('comfy_local', 'video', {
      'engine': 'ltx'}, 50, 24) == (57, 24) and native('comfy_local', 'video', {}, 50, 24) == (53, 24)) and (native('flow', 'video', {}, 60, 30) == (48, 24) and native(
      'procedural', 'fx', {}, 60, 30) == (60, 30))
def test_a_backend_that_is_added_to_the_registry_is_accepted_everywhere(monkeypatch):
    from reelforge.orchestration.cpm_dag import Task
    monkeypatch.setitem(BACKENDS, 'my_renderer', BACKENDS['procedural'].__class__('procedural', 'ProceduralBackend', 'local CPU', 'nothing'))
    assert brief(shots=[{'picture': 'a', 'cause': 'b', 'seconds': 2, 'engine': 'my_renderer'}]).shots[0].engine == 'my_renderer' and Task(id='a', lane='my_renderer',
      duration_s=1).lane == 'my_renderer'
@needs_ffmpeg
@needs_font
def test_own_clip_with_trim_locked_camera_and_own_mix(tmp_path, make_video):
    _ = ((clip := make_video(still_background(60, 540, 960), fps=30)), (shot := {'picture': 'p', 'cause': 'c', 'seconds': 1.5, 'camera': 'locked', 'source': {'path': str(clip),
      'in_s': 0.4, 'sha256': sha256_file(clip), 'asset_id': 'stock-7'}}), (rest := {'picture': 'p', 'cause': 'c', 'seconds': 1, 'params': {'effect': 'ribbons'}}), (mix := score([
      0, 48, 84], 108, 24, tmp_path / 'mix.wav')), (own := [{'asset_id': x, 'commercial_use': 'allowed'} for x in ('stock-7', 'audio')]), (b := brief(shots=[shot, rest],
      audio=str(mix), assets=own)), (r := Autopilot(b, tmp_path / 'o').run()))
    assert r['status'] == 'HOLD', r['stages'][-1]['detail']
    film = r['stages'][7]['films']['A']
    assert 'locked shot' in ' '.join(film['warnings']) and film['structure']['sync']['sync_evidence'] == 'measured' and (r['stages'][6]['sync_evidence'] == 'measured')
    record = {a['asset_id']: a for a in json.loads((tmp_path / 'o/provenance.json').read_text(encoding='utf-8'))['assets']}
    assert (record['stock-7']['sha256'] == sha256_file(clip) and record['stock-7']['origin'] == 'provided') and set(record['film-A']['parents']) == {'hook-a', 'stock-7',
      'shot-03', 'audio'}
    _ = ((long := score([0], 200, 24, tmp_path / 'long.wav')), (r := Autopilot(b.model_copy(update={'audio': b.audio.model_copy(update={'path': long})}), tmp_path / 'o').run()))
    assert (r['status'], r['error_code'], r['stages'][-1]['name']) == ('FAIL', 'AUDIO_LENGTH', 'sound')
    _ = (clip.write_bytes(b'other'), (r := Autopilot(b, tmp_path / 'o').run()))
    assert r['error_code'] == 'ENGINE_UNAVAILABLE' and 'hash mismatch' in r['stages'][-1]['detail']
@needs_ffmpeg
def test_demo_runs_without_ffprobe_and_without_a_cjk_font(tmp_path, monkeypatch):
    _ = (monkeypatch.setattr(_autopilot_media, 'find_tool', lambda name, real=find_tool: None if name == 'ffprobe' else real(name)), monkeypatch.setattr(master_assembler, 'FONTS',
      ()), monkeypatch.delenv('REELFORGE_FONT', raising=False))
    assert cli.main(['autopilot', '--demo', '--out', str(tmp_path / 'd')]) == 0 and ((tmp_path / 'd/film_A.mp4').is_file() and (not (tmp_path / 'd/film_B.mp4').exists()))
@pytest.mark.parametrize(
    "states, status, code",
    [
        (["published", "package_only"], "PASS", ""),
        (["processing", "published"], "WAITING", "PUBLISH_PROCESSING"),
        (["unknown"], "FAIL", "PUBLISH_UNKNOWN"),
        (["failed", "processing"], "FAIL", "PUBLISH_FAILED"),
        (["blocked"], "FAIL", "PUBLISH_BLOCKED"),
        (["blocked", "failed"], "FAIL", "PUBLISH_FAILED"),
        (["blocked", "unknown"], "FAIL", "PUBLISH_UNKNOWN"),
        (["blocked", "processing"], "WAITING", "PUBLISH_PROCESSING"),
        (["blocked", "dry_run"], "HOLD", ""),
        (["dry_run"], "HOLD", ""),
    ],
)
def test_publish_results_have_stable_codes(states, status, code, tmp_path, monkeypatch):
    from reelforge.publish import PublishResult
    pilot, film = (Autopilot(brief(), tmp_path), tmp_path / 'film_A.mp4')
    _ = (film.write_bytes(b'x'), (asset := {'asset_id': 'film-A', 'sha256': sha256_file(film), 'role': 'film', 'origin': 'assembled', 'commercial_use': 'allowed'}),
      monkeypatch.setattr(pilot, 'provenance', lambda: autopilot.Provenance(assets=[asset])), monkeypatch.setattr(autopilot, 'publish_all', lambda *a, **k: [PublishResult(
      platform=f'p{i}', status=s) for i, s in enumerate(states)]), (r := pilot.publish()))
    assert (r['status'], r['error_code']) == (status, code)
@pytest.mark.parametrize('effect', ['nebula', 'caustics', 'ribbons', 'network'])
def test_procedural_frames_are_deterministic_and_move(effect):
    a, b = (painter(ProceduralSpec(effect=effect), 180, 320, 5) for _ in range(2))
    first = a(0.0)
    assert ((first == b(0.0)).all() and first.shape == (320, 180, 3)) and (np.abs(a(1 / 24).astype(int) - first).mean() > 0.8 and first.std() > 5) and ((painter(ProceduralSpec(
      effect=effect), 180, 320, 6)(0.0) != first).any() or effect == 'caustics')
def test_procedural_backend_refuses_bad_jobs(tmp_path):
    _ = ((be := ProceduralBackend(tmp_path)), (text := ' '.join(be.validate(_autopilot_JobSpec(id='a', project='p', kind='video', params={'effect': 'fire'})))))
    assert 'cannot render kind video' in text and 'effect' in text
@needs_ffmpeg
def test_master_reaches_the_target(tmp_path):
    r = master(score([0, 24, 50], 96, 24, tmp_path / 's.wav'), tmp_path / 'm.wav')
    assert abs(r['lufs'] + 14) <= 0.5 and r['true_peak'] <= -1.2
    score([], 48, 24, tmp_path / 'quiet.wav')
    with pytest.raises(ValueError, match='silent'):
        from reelforge.media import run, tool
        _ = (run([tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', 'anullsrc', '-t', '2', str(tmp_path / 'none.wav')]), master(tmp_path / 'none.wav', tmp_path / 'n.wav'))
TOKEN, FACTS, META, DIRECT, POSTIZ_URL = ('t0ken-for-tests', {'width': 1080, 'height': 1920, 'fps': 24.0, 'cfr': True, 'frames': 720, 'duration_s': 30.0, 'bytes': 25000123,
  'container': 'mp4', 'codec': 'h264', 'pix_fmt': 'yuv420p', 'audio_codec': 'aac', 'sample_rate': 48000, 'channels': 2, 'sha256': 'a' * 64}, Meta(title='How light moves',
  description='A short study.', tags=('light', 'motion graphics'), language='en', cover_s=1.5, privacy='public', mode='direct', localizations={'zh-Hant': {'title': '光怎麼移動'}},
  chapters=({'at_s': 0, 'text': 'Start'}, {'at_s': 65, 'text': 'End'}), postiz={'channels': [{'id': 'ch-1', 'type': 'youtube'}]}), [n for n, c in _publish_PLATFORMS.items() if
  c.env], 'https://post.example.com/api/public/v1')
@pytest.fixture()
def no_tokens_and_no_network(monkeypatch):
    for c in _publish_PLATFORMS.values():
        _ = [monkeypatch.delenv(e or 'UNUSED', raising=False) for e in (*c.env, *getattr(c, 'refresh_env', ()), c.account_env)]
    monkeypatch.setattr(pub.urllib.request, 'build_opener', lambda *a: pytest.fail('a test reached for the network'))
@pytest.fixture
def tokens(monkeypatch):
    for n in DIRECT:
        _ = [monkeypatch.setenv(e, '17841400000000000' if e.endswith('USER_ID') else POSTIZ_URL if e.endswith('URL') else TOKEN) for e in _publish_PLATFORMS[n].env]
class FakeWeb:
    def __init__(self, *answers):
        self.answers, self.calls = (answers, [])
    def __call__(self, method, url, headers, body=None):
        self.calls.append((method, url, headers, body))
        for part, answer in self.answers:
            if part in url:
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if isinstance(answer, BaseException):
                    raise answer
                head, data = answer if isinstance(answer, tuple) else ({}, answer)
                return (200, head, json.dumps(data).encode())
        raise AssertionError(f'unexpected request {url}')
ok = {'error': {'code': 'ok'}}
WEB = {'youtube_shorts': [('upload_id=1', {'id': 'yt1'}), ('uploadType=resumable', ({'location': 'https://www.googleapis.com/upload/youtube/v3/videos?upload_id=1'}, {}))],
  'tiktok': [('creator_info', {**ok, 'data': {'privacy_level_options': ['PUBLIC_TO_EVERYONE'], 'max_video_post_duration_sec': 60}}), ('video/init/', {**ok, 'data': {'publish_id':
  'tt1', 'upload_url': 'https://open-upload.tiktokapis.com/video/?id=1'}}), ('open-upload', {}), ('status/fetch', {**ok, 'data': {'status': 'PUBLISH_COMPLETE',
  'publicaly_available_post_id': [71]}})], 'instagram_reels': [('/media_publish', {'id': 'ig1'}), ('rupload', {'success': True}), ('status_code', {'status_code': 'FINISHED'}), (
  '/media', {'id': '77', 'uri': 'https://rupload.facebook.com/ig-api-upload/v27.0/77'})], 'x_video': [('initialize', {'data': {'id': '9'}}), ('append', {}), ('finalize', {'data':
  {'processing_info': {'state': 'pending', 'check_after_secs': 1}}}), ('command=STATUS', {'data': {'processing_info': {'state': 'succeeded'}}}), ('tweets', {'data': {'id': 'x1'}})
  ]}
def send(name, web, tmp_path, meta=META, **kw):
    return ((film := (tmp_path / 'film.mp4')), film.write_bytes(b'0' * FACTS['bytes']), _publish_PLATFORMS[name](http=web, sleep=lambda s: None).publish(film, meta,
      tmp_path / name, f=FACTS, **{'approve_publish': True, 'rights_confirmed': True, **kw}))[-1]
def tiktok(*states):
    return FakeWeb(*WEB['tiktok'][:-1], ('status/fetch', [x if isinstance(x, BaseException) else {**ok, 'data': {'status': x, 'fail_reason': 'bad_video'}} for x in states]))
@pytest.mark.parametrize('name', _publish_PLATFORMS)
def test_a_good_film_passes_every_platform(no_tokens_and_no_network, name):
    assert [r for r in _publish_PLATFORMS[name]().precheck(FACTS, META) if not r.ok] == []
@pytest.mark.parametrize('name', _publish_PLATFORMS)
@pytest.mark.parametrize('change, check', [({'width': 1200, 'height': 500}, 'aspect ratio'), ({'width': 270, 'height': 480}, 'resolution'), ({'duration_s': 5000}, 'duration'), ({
  'codec': 'vp9'}, 'video codec'), ({'audio_codec': '', 'channels': 0}, 'audio'), ({'cfr': False}, 'frame rate'), ({'container': 'mov'}, 'container'), ({'bytes': 10 ** 11},
  'file size'), ({'duration_s': 1.2}, 'cover time')])
def test_each_film_defect_is_named(no_tokens_and_no_network, name, change, check):
    assert check in [r.check for r in _publish_PLATFORMS[name]().precheck({**FACTS, **change}, META) if not r.ok and r.level == 'error']
@pytest.mark.parametrize('name', ['youtube_shorts', 'tiktok', 'instagram_reels'])
@pytest.mark.parametrize('size', [(1920, 1080), (1080, 1080)])
def test_vertical_only_platforms_reject_landscape_and_square(no_tokens_and_no_network, name, size):
    w, h = size
    bad = [r.check for r in _publish_PLATFORMS[name]().precheck({**FACTS, 'width': w, 'height': h}, META) if not r.ok and r.level == 'error']
    assert 'aspect ratio' in bad
@pytest.mark.parametrize('name', ['x_video', 'bilibili', 'xiaohongshu_douyin'])
@pytest.mark.parametrize('size', [(1080, 1920), (1920, 1080), (1080, 1080)])
def test_multi_aspect_platforms_accept_916_169_and_11(no_tokens_and_no_network, name, size):
    w, h = size
    bad = [r.check for r in _publish_PLATFORMS[name]().precheck({**FACTS, 'width': w, 'height': h}, META) if not r.ok and r.level == 'error']
    assert 'aspect ratio' not in bad
@pytest.mark.parametrize('name, seconds, good', [('youtube_shorts', 60, True), ('youtube_shorts', 60.1, False), ('instagram_reels', 90, True), ('instagram_reels', 91, False), (
  'instagram_reels', 2, False), ('x_video', 140, True), ('x_video', 141, False)])
def test_duration_limits(no_tokens_and_no_network, name, seconds, good):
    assert next(r.ok for r in _publish_PLATFORMS[name]().precheck({**FACTS, 'duration_s': seconds}, META) if r.check == 'duration') is good
@pytest.mark.parametrize('name, change, check', [('youtube_shorts', {'title': 'x' * 101}, 'title'), ('youtube_shorts', {'title': 'a < b'}, 'characters'), ('youtube_shorts', {
  'tags': ('y' * 251, 'z' * 251)}, 'tags'), ('tiktok', {'description': '光' * 2200}, 'caption'), ('instagram_reels', {'tags': tuple(f't{i}' for i in range(31))}, 'hashtags'), (
  'x_video', {'title': '光' * 150}, 'post text')])
def test_text_limits(no_tokens_and_no_network, name, change, check):
    meta = META.model_copy(update=change)
    assert check in [r.check for r in _publish_PLATFORMS[name]().precheck(FACTS, meta) if not r.ok and r.level == 'error']
def test_x_weights_cjk_links_and_latin(no_tokens_and_no_network):
    assert XVideo.weight('abc') == 3 and XVideo.weight('光影') == 4 and (XVideo.weight('see https://example.com/a/very/long/path/that/goes/on') == 4 + 23)
def test_creator_tool_limits_only_warn(no_tokens_and_no_network, tmp_path):
    r = send('xiaohongshu_douyin', None, tmp_path, META.model_copy(update={'title': 'x' * 40}))
    assert r.status == 'package_only' and r.errors == () and ('title' in r.warnings[0])
def test_meta_defaults_are_safe_and_typos_are_errors(no_tokens_and_no_network):
    m = Meta(title='x')
    assert (m.privacy, m.mode, m.made_with_ai) == ('private', 'draft', True)
    for bad in ({'title': 'x', 'overrides': {'myspace': {}}}, {'title': 'x', 'privcy': 'public'}, {'title': ''}):
        with pytest.raises(ValidationError):
            Meta(**bad)
    assert (Meta(title='x', overrides={'tiktok': {'title': 'y'}}).on('tiktok').title == 'y' and META.timestamps() == '00:00 Start\n01:05 End') and (pick('all') == [n for n in
      _publish_PLATFORMS if n != 'postiz'] and pick('tiktok, tiktok') == ['tiktok'])
    for bad in ('', 'tiktok,myspace'):
        with pytest.raises(ValueError, match='choose from'):
            pick(bad)
@pytest.mark.parametrize('name', _publish_PLATFORMS)
@pytest.mark.parametrize('flags', [{'approve_publish': False}, {'approve_publish': True, 'dry_run': True}, {'approve_publish': False, 'dry_run': False}])
def test_nothing_is_sent_without_approval(no_tokens_and_no_network, name, flags, tmp_path, tokens):
    _ = ((web := FakeWeb()), (r := send(name, web, tmp_path, **flags)))
    assert (r.status == 'dry_run' and web.calls == [] and (Receipts().read() == {})) and {p.name for p in (tmp_path / name).iterdir()} == {'post.json', 'post.md', 'precheck.json'}
@pytest.mark.parametrize('name', _publish_PLATFORMS)
def test_approval_without_a_token_falls_back_to_the_package(no_tokens_and_no_network, name, tmp_path):
    _ = ((web := FakeWeb()), (r := send(name, web, tmp_path)))
    assert (r.status == 'package_only' and web.calls == []) and (not _publish_PLATFORMS[name].env or _publish_PLATFORMS[name].env[0] in r.detail)
@pytest.mark.parametrize('name', DIRECT)
def test_a_film_that_fails_the_checks_is_never_sent(no_tokens_and_no_network, name, tmp_path, tokens):
    _ = ((web := FakeWeb()), (r := send(name, web, tmp_path, META.model_copy(update={'title': 'x' * 3000}))))
    assert r.status == 'blocked' and web.calls == []
@pytest.mark.parametrize('name', ['instagram_reels', 'x_video'])
def test_public_only_platforms_need_public_in_writing(no_tokens_and_no_network, name, tmp_path, tokens):
    _ = ((web := FakeWeb()), (r := send(name, web, tmp_path, META.model_copy(update={'privacy': 'private'}))))
    assert r.status == 'blocked' and 'public' in r.detail and (web.calls == [])
@pytest.mark.parametrize('name, post_id', [('youtube_shorts', 'yt1'), ('tiktok', '71'), ('instagram_reels', 'ig1'), ('x_video', 'x1')])
def test_approved_send_and_no_second_post(no_tokens_and_no_network, name, post_id, tmp_path, tokens):
    _ = ((web := FakeWeb(*WEB[name])), (r := send(name, web, tmp_path)))
    assert (r.status, r.post_id) == ('published', post_id), r.detail
    assert all((u.startswith('https://') for _, u, *_ in web.calls)) and (not any(TOKEN in p.read_text(encoding='utf-8') for f in (tmp_path / name, tmp_path / 'state') for p in
      f.rglob('*.*')))
    n = len(web.calls)
    assert send(name, web, tmp_path).status == 'already_sent' and len(web.calls) == n
def test_request_shapes(no_tokens_and_no_network, tmp_path, tokens):
    _ = ((web := FakeWeb(*WEB['youtube_shorts'])), send('youtube_shorts', web, tmp_path), (body := json.loads(web.calls[0][3])))
    assert body['status'] == {'privacyStatus': 'public', 'selfDeclaredMadeForKids': False, 'containsSyntheticMedia': True} and (body['localizations']['zh-Hant'] == {'title':
      '光怎麼移動', 'description': 'A short study.'} and 'localizations' in web.calls[0][1]) and (web.calls[0][2]['X-Upload-Content-Length'] == str(FACTS['bytes']))
    _ = ((web := FakeWeb(*WEB['tiktok'])), send('tiktok', web, tmp_path), (info := json.loads(web.calls[1][3])))
    assert info['source_info'] == {'source': 'FILE_UPLOAD', 'video_size': 25000123, 'chunk_size': 10000000, 'total_chunk_count': 2} and (info['post_info']['privacy_level'] ==
      'PUBLIC_TO_EVERYONE' and info['post_info']['video_cover_timestamp_ms'] == 1500)
    puts = [c for c in web.calls if c[0] == 'PUT']
    assert [c[2]['Content-Range'] for c in puts] == ['bytes 0-9999999/25000123', 'bytes 10000000-25000122/25000123'] and (all('Authorization' not in c[2] for c in puts) and sum(
      len(c[3]) for c in puts) == FACTS['bytes'])
    _ = ((web := FakeWeb(*WEB['instagram_reels'])), send('instagram_reels', web, tmp_path))
    assert json.loads(web.calls[0][3])['thumb_offset'] == 1500 and web.calls[1][2]['Authorization'] == f'OAuth {TOKEN}' and (web.calls[1][2]['file_size'] == '25000123')
    _ = ((web := FakeWeb(*WEB['x_video'])), send('x_video', web, tmp_path), (chunks := [c for c in web.calls if 'append' in c[1]]))
    assert (len(chunks) == 6 and all(len(c[3]) < 5 * 1024 ** 2 for c in chunks)) and json.loads(web.calls[-1][3])['media'] == {'media_ids': ['9']}
def test_tiktok_draft_uses_the_inbox(no_tokens_and_no_network, tmp_path, tokens):
    _ = ((web := tiktok('PROCESSING_UPLOAD', 'SEND_TO_USER_INBOX')), (r := send('tiktok', web, tmp_path, META.model_copy(update={'mode': 'draft', 'privacy': 'private'}))))
    assert r.status == 'drafted' and '/inbox/video/init/' in web.calls[0][1] and ('post_info' not in json.loads(web.calls[0][3]))
def test_tiktok_respects_the_account(no_tokens_and_no_network, tmp_path, tokens):
    _ = ((web := FakeWeb(('creator_info', {**ok, 'data': {'privacy_level_options': ['SELF_ONLY'], 'max_video_post_duration_sec': 60}}))), (r := send('tiktok', web, tmp_path)))
    assert r.status == 'failed' and 'SELF_ONLY' in r.detail and (len(web.calls) == 1)
def test_errors_hide_the_token_and_a_lost_answer_blocks_a_retry(no_tokens_and_no_network, tmp_path, tokens):
    r = send('x_video', FakeWeb(('initialize', pub.PublishError(f'HTTP 401: bad token {TOKEN}'))), tmp_path)
    assert r.status == 'failed' and TOKEN not in r.detail and ('***' in r.detail)
    lost = [(k, pub.OutcomeUnknown('connection failed') if k == 'tweets' else v) for k, v in WEB['x_video']]
    assert send('x_video', FakeWeb(*lost), tmp_path).status == 'unknown'
    web = FakeWeb(*WEB['x_video'])
    assert send('x_video', web, tmp_path).status == 'unknown' and web.calls == []
@pytest.mark.parametrize('address', ['https://evil.example.com/x', 'https://www.googleapis.com.evil.example.com/x', ''])
def test_film_and_token_only_go_to_known_hosts(no_tokens_and_no_network, address, tmp_path, tokens):
    _ = ((web := FakeWeb(('uploadType=resumable', ({'location': address}, {})))), (r := send('youtube_shorts', web, tmp_path)))
    assert r.status == 'failed' and 'refused to contact' in r.detail and (len(web.calls) == 1)
def test_plain_http_is_refused(no_tokens_and_no_network):
    with pytest.raises(pub.PublishError, match='https'):
        pub.https('GET', 'http://example.com', {})
def test_tiktok_is_published_only_when_tiktok_says_so(no_tokens_and_no_network, tmp_path, tokens):
    _ = ((web := tiktok('PROCESSING_UPLOAD', pub.PublishError('HTTP 429'), pub.OutcomeUnknown('connection failed'), 'PUBLISH_COMPLETE')), (r := send('tiktok', web, tmp_path)), (
      asked := [json.loads(b) for _, u, _, b in web.calls if 'status/fetch' in u]))
    assert r.status == 'published' and asked == [{'publish_id': 'tt1'}] * 4 and (r.remote_id == 'tt1')
def test_tiktok_refusal_after_the_upload_is_a_failure(no_tokens_and_no_network, tmp_path, tokens):
    r = send('tiktok', tiktok('PROCESSING_UPLOAD', 'FAILED'), tmp_path)
    assert (r.status == 'failed' and 'bad_video' in r.detail) and send('tiktok', tiktok('PUBLISH_COMPLETE'), tmp_path).status == 'published'
def test_tiktok_timeout_is_processing_and_the_next_run_only_asks(no_tokens_and_no_network, tmp_path, tokens):
    r = send('tiktok', tiktok('PROCESSING_DOWNLOAD'), tmp_path)
    assert (r.status, r.remote_id, r.post_id) == ('processing', 'tt1', '')
    for state, want in (('PROCESSING_DOWNLOAD', 'processing'), ('PUBLISH_COMPLETE', 'published'), ('PUBLISH_COMPLETE', 'already_sent')):
        web = tiktok(state)
        assert send('tiktok', web, tmp_path).status == want and all(('status/fetch' in u for _, u, *_ in web.calls))
def test_youtube_exchanges_the_refresh_token(no_tokens_and_no_network, tmp_path, monkeypatch):
    for e, v in (('YOUTUBE_REFRESH_TOKEN', 'refresh-secret'), ('YOUTUBE_CLIENT_ID', 'client'), ('YOUTUBE_CLIENT_SECRET', 'client-secret')):
        assert send('youtube_shorts', FakeWeb(), tmp_path).status == 'package_only'
        monkeypatch.setenv(e, v)
    web = FakeWeb(('oauth2', {'access_token': 'fresh-access'}), *WEB['youtube_shorts'])
    assert send('youtube_shorts', web, tmp_path).status == 'published'
    (method, url, head, body), *rest = web.calls
    assert ((method, url) == ('POST', 'https://oauth2.googleapis.com/token') and 'Authorization' not in head and (b'grant_type=refresh_token' in body)) and [c[2]['Authorization']
      for c in rest] == ['Bearer fresh-access'] * 2
    _ = ((bad := FakeWeb(('oauth2', {'access_token': 'fresh-access'}), ('uploadType', pub.PublishError('HTTP 401: fresh-access refresh-secret client-secret')))), (r := send(
      'youtube_shorts', bad, tmp_path, force_republish=True)))
    assert (r.status == 'failed' and 'secret' not in r.detail and ('fresh' not in r.detail)) and (not any(x in (tmp_path / 'state/receipts.json').read_text(encoding='utf-8') for
      x in ('fresh-access', 'secret')))
def test_receipts_belong_to_the_user_not_to_the_folder(no_tokens_and_no_network, tmp_path, tokens):
    assert send('tiktok', FakeWeb(*WEB['tiktok']), tmp_path).status == 'published'
    _ = ((tmp_path / 'other').mkdir(), (web := FakeWeb(*WEB['tiktok'])))
    assert (send('tiktok', web, tmp_path / 'other').status == 'already_sent' and web.calls == []) and list(Receipts().read()) == [f"tiktok:default:{'a' * 64}"] and (json.loads((
      tmp_path / 'state/receipts.json').read_text(encoding='utf-8'))['schema_version'] == 1)
def test_another_account_may_post_the_same_film(no_tokens_and_no_network, tmp_path, tokens, monkeypatch):
    assert send('tiktok', FakeWeb(*WEB['tiktok']), tmp_path).status == 'published'
    monkeypatch.setenv('REELFORGE_TIKTOK_ACCOUNT', 'second')
    assert send('tiktok', FakeWeb(*WEB['tiktok']), tmp_path).status == 'published' and {r.account_id for r in Receipts().read().values()} == {'default', 'second'}
def test_a_new_encode_of_the_same_brief_and_variant_is_not_posted(no_tokens_and_no_network, tmp_path, tokens, monkeypatch):
    def go(sha, variant='A', **kw):
        return (monkeypatch.setitem(FACTS, 'sha256', sha * 64), send('tiktok', FakeWeb(*WEB['tiktok']), tmp_path, brief_id='film', variant=variant, **kw).status)[-1]
    assert [go('a'), go('b'), go('c', 'B'), go('b', force_republish=True)] == ['published', 'already_sent', 'published', 'published'] and (go('a', force_republish=True) ==
      'published' and Receipts().read()[f"tiktok:default:{'a' * 64}"].earlier == ('71',))
def test_parallel_runs_post_once(no_tokens_and_no_network, tmp_path, tokens):
    _ = ((film := (tmp_path / 'film.mp4')), film.write_bytes(b'0' * FACTS['bytes']))
    begin, got, webs = (threading.Barrier(6), [], [])
    class Slow(FakeWeb):
        def __call__(self, *a):
            return (time.sleep(0.05), super().__call__(*a))[-1]
    def run(i):
        _ = ((web := Slow(*WEB['tiktok'])), webs.append(web), begin.wait(), (facts := {**FACTS, 'sha256': 'ab'[i % 2] * 64}), got.append(_publish_PLATFORMS['tiktok'](http=web,
          sleep=lambda s: None).publish(film, META, tmp_path / str(i), f=facts, approve_publish=True, rights_confirmed=True, brief_id='film', variant='A').status))
    threads = [threading.Thread(target=run, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(got) == ['already_sent'] * 5 + ['published'] and sum(bool(w.calls) for w in webs) == 1
def test_the_lock_works_between_processes_and_ends_with_the_process(no_tokens_and_no_network, tmp_path):
    _ = ((code := 'import sys, time; from reelforge.publish.receipts import Receipts\nwith Receipts().s' "ending('k') as got: print(got, flush=True); time.sleep(60)"), (
      p := subprocess.Popen([sys.executable, '-c', code], stdout=subprocess.PIPE, cwd=ROOT)))
    try:
        assert p.stdout.readline().strip() == b'True'
        with Receipts().sending('k') as mine:
            assert mine is False
    finally:
        _ = (p.kill(), p.wait(), p.stdout.close())
    for _ in range(100):
        with Receipts().sending('k') as mine:
            if mine:
                return
        time.sleep(0.05)
    pytest.fail('the lock outlived its process')
class Crash(BaseException):
    pass
def test_after_a_crash_before_the_last_request_the_film_is_sent_again(no_tokens_and_no_network, tmp_path, tokens):
    with pytest.raises(Crash):
        send('x_video', FakeWeb(('initialize', {'data': {'id': '9'}}), ('append', Crash())), tmp_path)
    r, = Receipts().read().values()
    assert (r.status, r.remote_id, r.final_sent) == ('sending', '9', False) and send('x_video', FakeWeb(*WEB['x_video']), tmp_path).status == 'published'
def test_after_a_crash_behind_the_last_request_the_platform_is_asked(no_tokens_and_no_network, tmp_path, tokens):
    with pytest.raises(Crash):
        send('tiktok', tiktok(Crash()), tmp_path)
    r, = Receipts().read().values()
    assert (r.status, r.remote_id, r.final_sent) == ('sending', 'tt1', True)
    web = tiktok('PUBLISH_COMPLETE')
    assert send('tiktok', web, tmp_path).status == 'published' and len(web.calls) == 1
    with pytest.raises(Crash):
        send('instagram_reels', FakeWeb(('/media_publish', Crash()), *WEB['instagram_reels'][1:]), tmp_path)
    web = FakeWeb(('status_code', [{'status_code': 'FINISHED'}, {'status_code': 'PUBLISHED'}]))
    assert [send('instagram_reels', web, tmp_path).status for _ in range(2)] == ['unknown', 'published']
    with pytest.raises(Crash):
        send('x_video', FakeWeb(*WEB['x_video'][:-1], ('tweets', Crash())), tmp_path)
    r = send('x_video', FakeWeb(), tmp_path)
    assert r.status == 'unknown' and 'look at the account' in r.detail
def test_a_receipt_file_from_a_newer_version_stops_everything(no_tokens_and_no_network, tmp_path, tokens):
    _ = ((tmp_path / 'state').mkdir(), (tmp_path / 'state/receipts.json').write_text('{"schema_version": 2, "receipts": {}}', encoding='utf-8'), (web := FakeWeb(*WEB['tiktok'])))
    with pytest.raises(ValidationError, match='newer than 1'):
        send('tiktok', web, tmp_path)
    assert web.calls == [] and Book().schema_version == 1
def record(use, intended='commercial'):
    return ((asset := {'role': 'clip', 'origin': 'provided', 'sha256': 'c' * 64, 'asset_id': 'stock', 'commercial_use': use}), (film := {'role': 'film', 'origin': 'assembled',
      'sha256': FACTS['sha256'], 'asset_id': 'film-A', 'commercial_use': 'allowed', 'parents': ['stock']}), Provenance(intended_use=intended, assets=[asset, film]))[-1]
@pytest.mark.parametrize('use, intended, status', [('allowed', 'commercial', 'published'), ('unknown', 'commercial', 'blocked'), ('forbidden', 'commercial', 'blocked'), (
  'unknown', 'noncommercial', 'published')])
def test_a_commercial_film_needs_every_asset_cleared(no_tokens_and_no_network, use, intended, status, tmp_path, tokens):
    _ = ((web := FakeWeb(*WEB['tiktok'])), (r := send('tiktok', web, tmp_path, provenance=record(use, intended))))
    assert r.status == status and (status == 'published' or (web.calls == [] and f'stock: commercial use {use}' in r.errors[0]))
def test_sending_without_any_record_needs_a_word_from_a_person(no_tokens_and_no_network, tmp_path, tokens):
    web = FakeWeb(*WEB['tiktok'])
    assert (send('tiktok', web, tmp_path, rights_confirmed=False).status == 'blocked' and web.calls == []) and send('tiktok', web, tmp_path, rights_confirmed=False,
      approve_publish=False).status == 'dry_run'
    other = record('allowed').model_copy(update={'assets': ()})
    assert 'not listed' in send('tiktok', web, tmp_path, provenance=other).errors[0]
@needs_ffmpeg
def test_package_and_cli(no_tokens_and_no_network, make_video, tmp_path, capsys):
    _ = ((film := make_video(moving(30, 540, 960), audio='sine=frequency=300')), (meta := (tmp_path / 'meta.json')), (text := {'title': '光怎麼移動', 'tags': ['光影'], 'cover_s':
      0.5, 'localizations': {'en': {'title': 'How light moves'}}}), meta.write_text(json.dumps(text, ensure_ascii=False), encoding='utf-8'), (out := (tmp_path / '發布')), (
      args := ['publish', '--video', str(film), '--meta', str(meta), '--out', str(out)]))
    assert cli.main([*args, '--platforms', 'youtube_shorts,tiktok,bilibili']) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r['status'] for r in rows] == ['dry_run'] * 3 and {p.name for p in out.iterdir()} == {'video.mp4', 'cover.jpg', 'manifest.json', 'youtube_shorts', 'tiktok',
      'bilibili'} and ((out / 'video.mp4').read_bytes() == film.read_bytes() and json.loads((out / 'manifest.json').read_text(encoding='utf-8'))['cover']['frame'] == 12)
    sheet = (out / 'bilibili/post.md').read_text(encoding='utf-8')
    assert ('How light moves' in sheet and '#光影' in sheet and ('| duration |' in sheet)) and cli.main([*args, '--platforms', 'instagram_reels', '--approve-publish']) == 1 and (
      'duration' in capsys.readouterr().out) and (cli.main([*args, '--platforms', 'youtube_shorts', '--approve-publish']) == 1 and 'no provenance.json' in capsys.readouterr()
      .out) and (cli.main([*args, '--platforms', 'youtube_shorts', '--approve-publish', '--confirm-rights']) == 0 and 'REELFORGE_YOUTUBE_TOKEN' in capsys.readouterr().out) and (
      cli.main([*args, '--platforms', 'myspace']) == 1)
    with pytest.raises(SystemExit):
        cli.main([*args, '--dry-run', '--approve-publish'])
@needs_ffmpeg
def test_one_failing_platform_does_not_stop_the_others(no_tokens_and_no_network, make_video, tmp_path, tokens):
    film = make_video(moving(30, 540, 960), audio='sine=frequency=300')
    def adapter(name, web):
        return lambda: _publish_PLATFORMS[name](http=web, sleep=lambda s: None)
    _ = ((fakes := {'x_video': adapter('x_video', FakeWeb(('initialize', pub.PublishError('HTTP 403: no access')))), 'tiktok': adapter('tiktok', FakeWeb(*WEB['tiktok']))}), (
      r := publish_all(film, META.model_copy(update={'cover_s': 0}), tmp_path / 'p', ['x_video', 'tiktok'], approve_publish=True, rights_confirmed=True, publishers=fakes)))
    assert [x.status for x in r] == ['failed', 'published']
@needs_ffmpeg
def test_only_the_expected_film_is_sent(no_tokens_and_no_network, make_video, tmp_path):
    film, asked = (make_video(moving(30, 540, 960), audio='sine=frequency=300'), [])
    with pytest.raises(ValueError, match='not the film that was approved'):
        publish_all(film, META, tmp_path / 'p', ['tiktok'], approve_publish=True, rights_confirmed=True, publishers={'tiktok': lambda: asked.append(1)}, expected_sha256='0' * 64)
    assert asked == []
OLD = time.time() - 40 * 86400
def _clean_put(path, text='x'):
    return (path.parent.mkdir(parents=True, exist_ok=True), path.write_text(text if isinstance(text, str) else json.dumps(text), encoding='utf-8'), path)[-1]
def _clean_shot(clips, name, engine, ours=True):
    _ = ((film := _clean_put(clips / f'{name}.mp4', name)), _clean_put(clips / f'{name}.job.json', {'engine': engine}), _clean_put(clips / f'{name}.done.json', {'job': 'k',
      'clip': sha256_file(film)}) if ours else None)
@pytest.fixture
def _clean_root(tmp_path):
    root = tmp_path / '成片'
    a, b = (root / 'hold', root / 'failed')
    _ = (_clean_put(a / 'brief.json', {'id': 'a', 'audio': 'somewhere/else/score_B.wav', 'hooks': [{'source': {'path': 'D:\\clips\\kept.mp4'}}]}), _clean_put(a / 'report.json', {
      'status': 'HOLD', 'stages': [{'name': 'publish'}]}), [_clean_put(a / f) for f in ('film_A.mp4', 'film_A.made.json', 'film_A.timeline.json', 'provenance.json',
      'publish_report_A.json', 'report_A.png', 'words_A.json', 'voice/v1.wav', 'publish/video.mp4', 'publish/manifest.json', 'publish/tiktok/post.json', 'my notes.txt', 'my.wav',
      'clips/mine.mp4')], [_clean_put(a / f) for f in ('draft_A.mp4', 'draft_report.json', 'score_A.wav', 'score_B.wav', 'master_A.wav', 'master_A.made.json',
      'film_A.0123abcd.part.mp4', 'film_A.0123abcd.part.mp4.log', 'report.json.0123abcd.tmp', 'clips/paid.mp4.4711.part')], _clean_shot(a / 'clips', 'drawn', 'procedural'),
      _clean_shot(a / 'clips', 'kept', 'procedural'), _clean_shot(a / 'clips', 'swapped', 'procedural', ours=False), _clean_shot(a / 'clips', 'paid', 'fal_video'), (
      fit := _clean_put(a / 'clips/paid.fit.mp4', 'fit')), _clean_put(a / 'clips/paid.fit.json', {'clip': sha256_file(fit)}), _clean_put(b / 'brief.json', {'id': 'b'}),
      _clean_put(b / 'report.json', {'status': 'FAIL', 'stages': [{'name': 'timing'}, {'name': 'quality gates'}]}), _clean_put(b / 'film_A.mp4'), _clean_put(
      root / 'footage/master_A.wav'), _clean_put(root / 'footage/brief.json', {}))
    for p in root.rglob('*'):
        _ = os.utime(p, (OLD, OLD)) if p.is_file() else None
    return root
GONE = {'runs': {'hold/draft_A.mp4', 'hold/draft_report.json', 'failed/report.json'}, 'cache': {'hold/score_A.wav', 'hold/master_A.wav', 'hold/master_A.made.json',
  'hold/clips/drawn.mp4', 'hold/clips/drawn.done.json', 'hold/clips/drawn.job.json', 'hold/clips/paid.fit.mp4', 'hold/clips/paid.fit.json'}, 'temp': {
  'hold/film_A.0123abcd.part.mp4', 'hold/film_A.0123abcd.part.mp4.log', 'hold/report.json.0123abcd.tmp', 'hold/clips/paid.mp4.4711.part'}}
def files(_clean_root):
    return {p.relative_to(_clean_root).as_posix() for p in _clean_root.rglob('*') if p.is_file()}
def test_without_apply_it_lists_and_deletes_nothing(_clean_root, capsys):
    before = files(_clean_root)
    assert cli.main(['clean', str(_clean_root)]) == 0
    said = capsys.readouterr().out
    assert files(_clean_root) == before and 'Nothing was deleted' in said and ('15 files' in said)
    for category, names in GONE.items():
        for n in names:
            assert any(line.startswith(category) and ' B  ' in line and line.endswith(str(_clean_root / n)) for line in said.splitlines()), n
def test_apply_deletes_exactly_the_list(_clean_root, capsys):
    before = files(_clean_root)
    assert cli.main(['clean', str(_clean_root), '--apply']) == 0 and (before - files(_clean_root) == set().union(*GONE.values()) and 'Deleted 15 files' in capsys.readouterr()
      .out) and (cli.main(['clean', str(_clean_root), '--apply']) == 0 and 'Nothing to clean up' in capsys.readouterr().out)
@pytest.mark.parametrize('category', GONE)
def test_one_category(_clean_root, category):
    before = files(_clean_root)
    assert cli.main(['clean', str(_clean_root), '--category', category, '--apply']) == 0 and before - files(_clean_root) == GONE[category]
def test_age_counts_and_temp_files_of_today_stay(_clean_root, capsys):
    before = files(_clean_root)
    assert cli.main(['clean', str(_clean_root), '--days', '41', '--apply']) == 0 and files(_clean_root) == before
    _ = ([os.utime(_clean_root / 'hold' / f) for f in ('master_A.wav', 'film_A.0123abcd.part.mp4')], cli.main(['clean', str(_clean_root / 'hold'), '--apply']))
    assert {'hold/master_A.wav', 'hold/film_A.0123abcd.part.mp4'} <= files(_clean_root)
    cli.main(['clean', str(_clean_root / 'hold'), '--days', '0', '--apply'])
    assert 'hold/master_A.wav' not in files(_clean_root) and 'hold/film_A.0123abcd.part.mp4' in files(_clean_root)
    with pytest.raises(SystemExit):
        cli.main(['clean', str(_clean_root), '--days', '-1'])
    assert cli.main(['clean', str(_clean_root / 'nowhere')]) == 1
@pytest.mark.parametrize('last, status', [('publish', 'FAIL'), ('publish', 'WAITING'), ('publish', 'PASS')])
def test_the_report_of_an_approval_stays(_clean_root, last, status):
    _ = ((f := _clean_put(_clean_root / 'failed/report.json', {'status': status, 'stages': [{'name': last}]})), os.utime(f, (OLD, OLD)), cli.main(['clean', str(_clean_root),
      '--apply']))
    assert f.is_file()
def test_downloads_only_when_named_and_never_receipts_or_ledgers(_clean_root, tmp_path):
    _ = ((state := (tmp_path / 'state')), (kept := [_clean_put(state / f) for f in ('receipts.json', 'fal_ledger.json', 'voice.json', 'hardware.json', 'locks/receipts',
      'stock/holiday.mp4')]), (cached := [_clean_put(state / f) for f in (f"stock/{'a' * 32}.mp4", f"stock/{'a' * 32}.json", f"stock/search-{'b' * 32}.json",
      f"stock/{'c' * 32}.77.part", 'sources/web/0a/source.json', 'sources/web/0a/clip.mp4')]), [os.utime(p, (OLD, OLD)) for p in (*kept, *cached)], cli.main(['clean', str(
      _clean_root), '--apply']))
    assert all(p.is_file() for p in (*kept, *cached)) and cli.main(['clean', str(_clean_root), '--category', 'downloads', '--apply']) == 0 and (all(p.is_file() for p in kept)
      and (not any(p.exists() for p in cached)))
def test_a_linked_folder_is_not_followed(_clean_root, tmp_path):
    _clean_shot(tmp_path / 'footage', 'drawn', 'procedural')
    try:
        os.symlink(tmp_path / 'footage', _clean_root / 'failed/clips', target_is_directory=True)
    except OSError:
        if os.name != 'nt':
            raise
        import _winapi
        _winapi.CreateJunction(str(tmp_path / 'footage'), str(_clean_root / 'failed/clips'))
    assert not [x for x in clean.find(_clean_root, days=0) if 'failed' in x.path.parts and 'clips' in x.path.parts]
def test_a_file_that_cannot_be_deleted_is_reported(_clean_root, monkeypatch, capsys):
    def locked(self, *a, **k):
        raise PermissionError(13, 'in use')
    monkeypatch.setattr(clean.Path, 'unlink', locked)
    assert cli.main(['clean', str(_clean_root), '--apply']) == 1
    said = capsys.readouterr()
    assert 'in use' in said.err and 'Deleted 0 files' in said.out
def test_backends_lists_every_backend(capsys):
    assert cli.main(['backends']) == 0 and set(json.loads(capsys.readouterr().out)) == set(BACKENDS)
    for name in BACKENDS:
        assert backend(name, ROOT / 'out').name == name
def test_lock_then_plan(tmp_path, capsys):
    _ = [write_image(tmp_path / name, np.full((16, 16, 3), v, np.uint8)) for name, v in (('a.png', 10), ('b.png', 200))]
    assert cli.main(['lock', str(tmp_path / 'a.png'), str(tmp_path / 'b.png')]) == 0
    _ = ((frames := json.loads(capsys.readouterr().out)), (job := (tmp_path / 'job.json')), job.write_text(json.dumps({'id': 's1', 'project': 'demo', 'kind': 'video', 'prompt':
      'a door opens in the wind', 'width': 704, 'height': 1280, 'num_frames': 81, 'frames': frames}), encoding='utf-8'))
    for name in ('flow', 'colab', 'comfy_remote', 'comfy_local', 'diffusers_local'):
        assert cli.main(['plan', name, str(job), '--out', str(tmp_path / 'out')]) == 0, name
        assert json.loads(capsys.readouterr().out)['status'] == 'planned'
    assert (cli.main(['plan', 'manim', str(job)]) == 1 and 'cannot render kind video' in capsys.readouterr().err) and (cli.main(['submit', 'flow', str(job), '--out', str(
      tmp_path / 'out')]) == 1 and 'FlowTransport' in capsys.readouterr().err)
def test_tools_are_reachable(capsys):
    assert cli.main(['fx', str(ROOT / 'examples/fx_scene.json')]) == 0 and cli.main(['manim', str(ROOT / 'examples/manim_bars.json')]) == 0 and (cli.main(['copy', 'short_drama',
      '--text', '真人真事']) == 1)
    capsys.readouterr()
    for tool in cli.TOOLS:
        with pytest.raises(SystemExit) as e:
            cli.main([tool, '--help'])
        assert e.value.code == 0
def test_version_is_the_same_everywhere():
    _ = ((meta := tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']), (release := json.loads((ROOT / 'GITHUB_METADATA_BILINGUAL.json').read_text(
      encoding='utf-8'))['release']))
    assert (meta['name'] == 'reelforge' and set(meta['scripts']) == {'reelforge'} and (len(set(meta['scripts'].values())) == 1)) and ('publish' not in meta[
      'optional-dependencies'] and meta['version'] == reelforge.__version__ == release['tag'].removeprefix('v')) and (f"v{meta['version']}" in (ROOT / 'CHANGELOG.md').read_text(
      encoding='utf-8'))
def test_github_metadata_fits_the_limits():
    d = json.loads((ROOT / 'GITHUB_METADATA_BILINGUAL.json').read_text(encoding='utf-8'))
    assert (len(d['repository']['description']) <= 350 and 5 <= len(d['repository']['topics']) <= 20) and all(re.fullmatch('[a-z0-9][a-z0-9-]{0,49}', t) for t in d['repository'][
      'topics']) and ('## 繁體中文' in d['release']['notes'] and '## English' in d['release']['notes'])
@pytest.mark.parametrize('path', sorted(skills.SKILLS.glob('*/SKILL.md')), ids=lambda p: p.parent.name)
def test_skill_is_short_and_every_command_exists(path):
    _ = ((text := path.read_text(encoding='utf-8')), (head := re.match('---\\nname: (\\S+)\\ndescription: (.+)\\n---\\n', text)))
    assert head and head[1] == path.parent.name and (len(head[2]) <= 1024) and (len(text.splitlines()) <= 90)
    known, used = ({'backends', 'lock', 'plan', 'submit', 'assemble', 'schema', *cli.TOOLS}, re.findall('^reelforge (\\S+)', text, re.M))
    assert used and set(used) <= known
    for flag_line in re.findall('^reelforge (?:plan|submit) (\\S+)', text, re.M):
        assert flag_line in BACKENDS
    for rel in re.findall('`((?:reelforge|examples|tools)/[\\w./]+)`', text):
        assert (ROOT / rel).exists(), rel
def test_nothing_asks_pip_for_a_package_that_is_not_on_pypi():
    files = [p for d in ('reelforge', 'docs', 'notebooks', 'examples') for p in (ROOT / d).rglob('*') if p.suffix in ('.py', '.md', '.ipynb')] + list(ROOT.glob('README*.md'))
    for p in files:
        text = p.read_text(encoding='utf-8')
        assert 'uvx' not in text and (not re.search('pip install [^\\n`]*(?<!/)reelforge(?!\\S* @ git\\+)', text)), p
    assert reelforge.requirement('ffmpeg') == '"reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge.git@v' + f'{reelforge.__version__}"'
def test_skills_install_copies_everything_and_overwrites_nothing(tmp_path, capsys):
    _ = ((dest := (tmp_path / '新的' / 'skills')), (mine := (dest / 'cloud-video-production/SKILL.md')), mine.parent.mkdir(parents=True), mine.write_text('mine', encoding='utf-8')
      , (names := sorted(p.relative_to(skills.SKILLS).as_posix() for p in skills.SKILLS.glob('*/SKILL.md'))))
    assert cli.main(['skills', 'install', '--dest', str(dest)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert (r['skipped'] == ['cloud-video-production/SKILL.md'] and sorted(r['installed'] + r['skipped']) == names and (mine.read_text(encoding='utf-8') == 'mine')) and all((
      dest / n).read_bytes() == (skills.SKILLS / n).read_bytes() for n in r['installed']) and (cli.main(['skills', 'install', '--dest', str(dest)]) == 0) and (json.loads(
      capsys.readouterr().out) == {'installed': [], 'skipped': names} and sorted(p.name for p in tmp_path.iterdir()) == ['新的'])
    with pytest.raises(SystemExit):
        cli.main(['skills', 'install'])
def test_docs_are_bilingual_and_links_resolve():
    assert len(list(skills.SKILLS.glob('*/SKILL.md'))) == 7
    for name in ('README.md', 'README.zh-TW.md', 'CHANGELOG.md', 'CONTRIBUTING.md', 'SECURITY.md', 'docs/TESTED.md', 'docs/PLUGINS.md', 'docs/PROSE_AUDIT_AND_ABLATION.md'):
        text = (ROOT / name).read_text(encoding='utf-8')
        if not name.startswith(('README', 'docs/PROSE_AUDIT')):
            assert '## 繁體中文' in text and '## English' in text, name
        for link in re.findall('\\]\\((?!https?:|#)([^)#]+)', text):
            assert ((ROOT / name).parent / link).exists(), (name, link)
def test_job_examples_validate():
    _ = [_cli_JobSpec.model_validate_json(p.read_bytes()) for p in (ROOT / 'examples').glob('job_*.json')]
def test_readme_languages_match():
    langs = ('README.md', 'README.zh-TW.md')
    for fn in langs:
        assert (ROOT / fn).is_file(), f'missing README: {fn}'
    en, zh = ((ROOT / n).read_text(encoding='utf-8') for n in ('README.md', 'README.zh-TW.md'))
    for fn in langs:
        t = (ROOT / fn).read_text(encoding='utf-8')
        assert ('pip install "reelforge @ git+https://github.com/always7895/reelforge.git@v' + f'{reelforge.__version__}"' in t and '[mcp]' not in t) and ('README.md' in
          t.splitlines()[0] or '**English**' in t.splitlines()[0]) and ('README.zh-TW.md' in t.splitlines()[0] or '**繁體中文**' in t.splitlines()[0])
    assert not re.search('[\u3000-鿿]', en.split('\n', 1)[1]), 'README.md is English only, below the line that switches the language'
    for text in (en, zh):
        assert 'docs/TESTED.md' in text and 'not recorded' not in text and ('無紀錄' not in text)
    assert (re.findall('^#+ ', en, re.M) == re.findall('^#+ ', zh, re.M) and re.findall('^reelforge .*?(?=  |$)', en, re.M) == re.findall('^reelforge .*?(?=  |$)', zh, re.M)
      ) and re.findall('!\\[.*?\\]\\((.*?)\\)', en) == re.findall('!\\[.*?\\]\\((.*?)\\)', zh)
def test_brief_and_meta_examples_validate():
    from reelforge.pipeline.autopilot import Brief
    from reelforge.publish import Meta
    _ = (Brief.model_validate_json((ROOT / 'examples/brief.json').read_bytes()), Meta.model_validate_json((ROOT / 'examples/publish_meta.json').read_bytes()))
def _dag_film(p, shots=2, **kw):
    out = []
    for i in range(shots):
        out += [Task(id=f'{p}k{i}', lane='flow', duration_s=60, project=p), Task(id=f'{p}v{i}', lane='flow', duration_s=300, project=p, credits=24, deps=(f'{p}k{i}',))]
    return [*out, Task(id=f'{p}3d', lane='colab', duration_s=1800, project=p), Task(id=f'{p}fx', lane='threejs', duration_s=200, project=p), Task(id=f'{p}asm', lane='local',
      duration_s=120, project=p, deps=(*(f'{p}v{i}' for i in range(shots)), f'{p}3d', f'{p}fx'))]
def test_critical_path_by_hand():
    _ = ((dag := index([Task(id='a', lane='local', duration_s=3), Task(id='b', lane='colab', duration_s=5, deps=('a',)), Task(id='c', lane='threejs', duration_s=2, deps=('a',)),
      Task(id='d', lane='local', duration_s=1, deps=('b', 'c'))])), (r := critical_path(dag)))
    assert (r['makespan_s'] == 9 and r['path'] == ['a', 'b', 'd'] and (r['slack']['c'] == 3)) and critical_path({})['path'] == []
def test_graph_errors():
    a = Task(id='a', lane='local', duration_s=1, deps=('b',))
    with pytest.raises(ValueError, match='missing'):
        index([a])
    with pytest.raises(CycleError):
        index([a, Task(id='b', lane='local', duration_s=1, deps=('a',))])
    with pytest.raises(ValueError, match='duplicate'):
        index([Task(id='x', lane='local', duration_s=1)] * 2)
    with pytest.raises(ValueError, match='only flow'):
        index([Task(id='x', lane='colab', duration_s=1, credits=1)])
def test_mixed_films_schedule_is_valid_and_parallel():
    _ = ((dag := index([*_dag_film('a'), *_dag_film('b'), *_dag_film('c')])), (slots := schedule(dag, budget=144)))
    assert verify_schedule(dag, slots, budget=144) == []
    end = max(s.end for s in slots)
    assert critical_path(dag)['makespan_s'] <= end < sum(t.duration_s for t in dag.values()) + 3000
    with pytest.raises(ValueError, match='budget'):
        schedule(dag, budget=143)
def test_free_edit_fills_the_cooldown():
    _ = ((dag := index([*(Task(id=f'v{i}', lane='flow', duration_s=10, project=f'v{i}', credits=24) for i in range(6)), Task(id='edit', lane='flow', duration_s=10, project='e')]))
      , (s := {x.id: x.start for x in schedule(dag)}), (paid := sorted((v for k, v in s.items() if k != 'edit'))))
    assert paid[5] - paid[4] == 3000 and paid[4] < s['edit'] < paid[5]
def test_verifier_catches_each_violation():
    _ = ((dag := index([*_dag_film('a'), *_dag_film('b')])), (good := schedule(dag)))
    assert verify_schedule(dag, good[1:])
    by = {s.id: s for s in good}
    for k in by:
        _ = ((moved := ({**by, k: Slot(id=k, start=by[k].start - 1, end=by[k].end - 1)} if by[k].start else None)), verify_schedule(dag, moved.values()) if moved and (dag[k]
          .deps or dag[k].lane == 'flow') else None)
    _ = ((squeezed := [Slot(id=s.id, start=0, end=dag[s.id].duration_s) for s in good]), (text := ' '.join(verify_schedule(dag, squeezed, budget=1))))
    for part in ('before', 'sent 0 s after', 'two Flow jobs', 'colab runs 2', 'spends'):
        assert part in text
@pytest.mark.parametrize('seed', range(40))
def test_random_graphs(seed):
    _ = ((rng := random.Random(seed)), (tasks := []))
    for i in range(rng.randint(1, 30)):
        _ = ((lane := rng.choice(['flow', 'flow', 'colab', 'comfy_remote', 'threejs', 'local'])), tasks.append(Task(id=f't{i}', lane=lane, duration_s=rng.choice([0, 1, 60, 700,
          4000]), project=rng.choice('abc'), not_before=rng.choice([0, 0, 500]), credits=24 if lane == 'flow' and rng.random() < 0.6 else 0, deps=tuple(t.id for t in rng.sample(
          tasks, min(len(tasks), rng.randint(0, 2)))))))
    _ = ((dag := index(tasks)), (cap := {'flow': rng.randint(1, 4), 'colab': rng.randint(1, 2)}), (slots := schedule(dag, capacity=cap)))
    assert verify_schedule(dag, slots, capacity=cap) == [] and max(s.end for s in slots) >= critical_path(dag)['makespan_s'] - 1e-06 and (slots == schedule(dag, capacity=cap))
@pytest.mark.parametrize('seed', range(20))
def test_knapsack_matches_brute_force(seed):
    _ = ((rng := random.Random(seed)), (cost := {f'p{i}': 24 * rng.randint(0, 8) for i in range(8)}), (value := {p: rng.randint(1, 9) for p in cost}), (dag := index((Task(id=p,
      lane='flow', duration_s=1, project=p, credits=c) for p, c in cost.items()))), (budget := rng.randint(0, 600)), (got := select_projects(dag, budget, value)), (best := max(
      sum(value[p] for p in c) for n in range(9) for c in combinations(cost, n) if sum(cost[p] for p in c) <= budget)))
    assert (sum(value[p] for p in got) == best and sum(cost[p] for p in got) <= budget) and {t.project for t in fund(dag, got).values()} == set(got)
def test_fund_refuses_a_broken_dependency():
    dag = index([Task(id='a', lane='local', duration_s=1, project='a'), Task(id='b', lane='local', duration_s=1, project='b', deps=('a',))])
    with pytest.raises(ValueError, match='missing'):
        fund(dag, ['b'])
def test_policy_is_configurable():
    _ = ((dag := index((Task(id=f'v{i}', lane='flow', duration_s=1, project=f'v{i}', credits=10) for i in range(3)))), (p := FlowPolicy(global_gap_s=1, wave_max=1,
      wave_cooldown_s=100)))
    assert [s.start for s in schedule(dag, policy=p)] == [0, 100, 200]
_doctor_GOOD = {'reelforge': '1.1.0', 'opencv-python-headless': '4.13'}
def by(rows):
    return {r['check']: r for r in rows}
def test_the_other_framecraft_is_an_error_with_a_fix():
    assert {r['status'] for r in doctor.conflicts(_doctor_GOOD)} == {'ok'}
    r = by(doctor.conflicts({**_doctor_GOOD, 'framecraft': '0.3'}))['package name']
    assert r['status'] == 'error' and 'uninstall -y framecraft framecraft-studio' in r['fix'] and ('install "reelforge @ git+https://' in r['fix'])
@pytest.mark.parametrize('extra', ['opencv-python', 'opencv-contrib-python', 'opencv-contrib-python-headless'])
def test_two_opencv_distributions_are_an_error_with_a_fix(extra):
    r = by(doctor.conflicts({**_doctor_GOOD, extra: '4.12'}))['opencv']
    assert (r['status'] == 'error' and extra in r['fix'] and ('--force-reinstall' in r['fix'])) and by(doctor.conflicts({'reelforge': '3.0.0'}))['opencv']['status'] == 'error'
def test_conflicts_are_read_from_the_real_metadata(tmp_path, monkeypatch, capsys):
    for name in ('framecraft', 'OpenCV_Python'):
        _ = ((d := (tmp_path / f'{name}-0.1.dist-info')), d.mkdir(), (d / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {name}\nVersion: 0.1\n', encoding='utf-8'))
    _ = (monkeypatch.syspath_prepend(str(tmp_path)), (have := doctor.installed()))
    assert have['framecraft'] == have['opencv-python'] == '0.1' and cli.main(['doctor', '--json']) == 1
    r = json.loads(capsys.readouterr().out)
    assert r['ok'] is False and by(r['checks'])['package name']['status'] == 'error'
def test_values_of_tokens_are_never_printed(monkeypatch, capsys):
    _ = ((names := [e for c in _doctor_PLATFORMS.values() for e in (*c.env, *getattr(c, 'refresh_env', ()))]), monkeypatch.setenv('REELFORGE_COMFY_URL',
      'http://127.0.0.1:9/private-name'))
    for args in (['doctor'], ['doctor', '--json']):
        _ = ([monkeypatch.delenv(e, raising=False) for e in names], cli.main(args), (got := capsys.readouterr().out))
        assert all(f'{e} not set' in got for e in names)
        _ = ([monkeypatch.setenv(e, 's3cret-value') for e in names], cli.main(args), (got := capsys.readouterr()))
        assert ('s3cret' not in got.out + got.err and 'private-name' not in got.out + got.err) and (all(f'{e} set' in got.out for e in names) and got.out.count('not supported')
          == 3)
def test_comfyui_is_asked_only_with_an_address(monkeypatch):
    _ = [monkeypatch.delenv(e, raising=False) for e in ('REELFORGE_COMFY_URL', 'REELFORGE_COMFY_LOCAL_URL')]
    assert 'not checked' in doctor.comfyui(None)[0]['detail']
    class Stats(BaseHTTPRequestHandler):
        def do_GET(self):
            assert self.headers['Authorization'] is None
            _ = (self.send_response(200 if self.path == '/system_stats' else 404), self.end_headers())
        def log_message(self, *a):
            pass
    _ = ((server := ThreadingHTTPServer(('127.0.0.1', 0), Stats)), threading.Thread(target=server.serve_forever, daemon=True).start())
    try:
        assert doctor.comfyui(f'http://127.0.0.1:{server.server_port}/')[0]['status'] == 'ok'
    finally:
        _ = (server.shutdown(), server.server_close())
    assert doctor.comfyui('http://127.0.0.1:9')[0]['status'] == 'warning'
def test_doctor_runs_when_opencv_is_broken(tmp_path):
    _ = ((tmp_path / 'cv2.py').write_text("raise ImportError('broken by a second OpenCV')", encoding='utf-8'), (code := (
      f'import sys; sys.path[:0] = [{str(tmp_path)!r}, {str(ROOT)!r}' + "]; from reelforge.cli import main; sys.exit(main(['doctor', '--json']))")), (p := subprocess.run([
      sys.executable, '-c', code], capture_output=True, cwd=tmp_path)), (r := json.loads(p.stdout)))
    assert p.returncode == 1 and by(r['checks'])['dependencies']['detail'] == 'cannot import cv2 (ImportError)'
SLEEP = 'import sys, time; open(sys.argv[1], \'a\').write(f\'{__import__("os").getpid()}\\n\'); {before}time.sleep(300)'
class Hang:
    def __init__(self, monkeypatch, folder):
        self.pids, self.real, self.which, self.before = (folder / 'pids.txt', subprocess.Popen, lambda cmd: False, '')
        monkeypatch.setattr(subprocess, 'Popen', self.popen)
    def popen(self, cmd, *a, **k):
        if cmd[0] == 'ps' or not self.which(list(cmd)):
            return self.real(cmd, *a, **k)
        inner, outer, (want, end) = ([sys.executable, '-c', SLEEP.replace('{before}', self.before), str(self.pids), *cmd],
          "import os, subprocess, sys; open(sys.argv[1], 'a').write(f'{os.getpid()}\\n'); sys.e" 'xit(subprocess.run(sys.argv[2:]).returncode)', (len(self.started()) + 2,
          time.monotonic() + 120))
        p = self.real([sys.executable, '-c', outer, str(self.pids), *inner], *a, **k)
        while len(self.started()) < want and time.monotonic() < end:
            time.sleep(0.05)
        p.hangs, wait = (True, p.communicate)
        return (setattr(p, 'communicate', lambda *a, timeout=None, **k: wait(*a, timeout=min(timeout or 4, 4), **k)), p)[-1]
    def started(self):
        return [int(x) for x in self.pids.read_text().split()] if self.pids.exists() else []
    def nothing_lives(self):
        pids, end = (self.started(), time.monotonic() + 60)
        while (left := living(pids)) and time.monotonic() < end:
            time.sleep(0.1)
        return len(pids) >= 2 and (not left)
def living(pids):
    if os.name != 'nt':
        return [p for p in pids if alive(p)]
    import ctypes
    kernel, left = (ctypes.WinDLL('kernel32'), [])
    kernel.OpenProcess.restype = ctypes.c_void_p
    for pid in pids:
        if (h := kernel.OpenProcess(1048576, False, pid)):
            _ = (left.append(pid) if kernel.WaitForSingleObject(ctypes.c_void_p(h), 0) == 258 else None, kernel.CloseHandle(ctypes.c_void_p(h)))
    return left
@pytest.fixture
def hang(monkeypatch, tmp_path):
    _ = (monkeypatch.setenv('REELFORGE_STALL_S', '3'), (h := Hang(monkeypatch, tmp_path)), monkeypatch.setattr(_hang_media._Limit, 'within', lambda self, seconds,
      real=_hang_media._Limit.within: real(self, seconds if hasattr(self._p, 'hangs') else 300)))
    yield h
    for pid in living(h.started()):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
def encoding(cmd):
    return cmd[-1].endswith('.mp4') and '-i' in cmd and ('libx264' in cmd)
def one_line(capsys):
    return ((err := capsys.readouterr().err), err.startswith('error: ') and err.count('\n') == 1 and err.endswith('\n') and ('Traceback' not in err) and err)[-1]
FRAME = np.zeros((320, 180, 3), np.uint8).tobytes()
@needs_ffmpeg
def test_a_command_that_hangs(hang, tmp_path, monkeypatch):
    hang.which, out = (lambda cmd: True, tmp_path / 'x.mp4')
    _ = (setattr(hang, 'before', "open(sys.argv[-1], 'wb').write(b'half'); "), (at := time.monotonic()), monkeypatch.setenv('REELFORGE_TIMEOUT_S', '4'))
    with pytest.raises(RuntimeError, match='no result after 4 s$'):
        _hang_run([_hang_tool('ffmpeg'), '-i', 'a', str(out)], out=out)
    assert time.monotonic() - at < 120 and hang.nothing_lives() and (not out.exists())
@needs_ffmpeg
def test_a_command_that_is_interrupted_takes_its_children_along(hang, monkeypatch):
    hang.which = lambda cmd: True
    def interrupted(self, *a, real=hang.real.communicate, **k):
        if k.get('timeout') == 4:
            raise KeyboardInterrupt
        return real(self, *a, **k)
    monkeypatch.setattr(hang.real, 'communicate', interrupted)
    with pytest.raises(KeyboardInterrupt):
        _hang_run([_hang_tool('ffmpeg'), '-version'])
    assert hang.nothing_lives()
@needs_ffmpeg
def test_an_encoder_that_takes_no_more_frames(hang, tmp_path):
    _ = (setattr(hang, 'which', encoding), (at := time.monotonic()))
    with pytest.raises(EncodeError, match='did not go on for 3 s'), Encoder(tmp_path / 'f.mp4', 180, 320, 24) as e:
        _ = [e.write(FRAME) for _ in range(500)]
    assert time.monotonic() - at < 120 and hang.nothing_lives() and (not list(tmp_path.glob('f.mp4*')))
@needs_ffmpeg
def test_an_encoder_that_does_not_finish_its_file(hang, tmp_path, monkeypatch):
    monkeypatch.setenv('REELFORGE_TIMEOUT_S', '4')
    hang.which, hang.before = (encoding, "sys.stdin.buffer.read(); open(sys.argv[-1], 'wb').write(b'half'); ")
    at = time.monotonic()
    with pytest.raises(EncodeError, match='did not go on for 4 s'), Encoder(tmp_path / 'f.mp4', 180, 320, 24) as e:
        _ = [e.write(FRAME) for _ in range(5)]
    assert time.monotonic() - at < 120 and hang.nothing_lives() and (not list(tmp_path.glob('f.mp4*')))
@needs_ffmpeg
def test_what_the_encoder_said_is_the_reason_and_not_the_limit(hang, tmp_path):
    hang.which, hang.before = (encoding, "sys.stderr.write('No capable\\ndevices'); sys.stderr.flush(); ")
    with pytest.raises(EncodeError, match='No capable devices \\(it did not go on for 3 s\\)$') as e, Encoder(tmp_path / 'f.mp4', 180, 320, 24) as enc:
        _ = [enc.write(FRAME) for _ in range(500)]
    assert e.value.__cause__ is None
@needs_ffmpeg
def test_an_error_of_the_caller_does_not_wait_for_an_encoder_that_hangs(hang, tmp_path):
    hang.which, at = (encoding, time.monotonic())
    with pytest.raises(ZeroDivisionError), Encoder(tmp_path / 'f.mp4', 180, 320, 24):
        _ = 1 / 0
    assert time.monotonic() - at < 120 and hang.nothing_lives() and (not list(tmp_path.glob('f.mp4*')))
@needs_ffmpeg
def test_a_decoder_that_gives_no_more_frames(hang, make_video):
    film = make_video(moving(12, 180, 320))
    hang.which, hang.before = (lambda cmd: 'rawvideo' in cmd, f'sys.stdout.buffer.write(bytes({len(FRAME)} + 100)); sys.stdout.flush(); ')
    at, got = (time.monotonic(), [])
    with pytest.raises(RuntimeError, match='no more frames of .* for 3 s'):
        got.extend(decode(film, 180, 320))
    assert len(got) == 1 and time.monotonic() - at < 120 and hang.nothing_lives()
@needs_ffmpeg
def test_a_look_that_hangs(hang, monkeypatch):
    _ = (monkeypatch.setenv('REELFORGE_TIMEOUT_S', '4'), setattr(hang, 'which', lambda cmd: 'lut3d=file=look.cube:interp=tetrahedral' in cmd), (frames := ((i, f) for i, f in
      enumerate(moving(200, 180, 320)))))
    with pytest.raises(RuntimeError, match='lut3d gave no more frames for 4 s'):
        list(grade._through(np.zeros((8, 3)), frames, 180, 320))
    assert hang.nothing_lives()
@needs_ffmpeg
def test_a_slow_caller_is_not_a_hang(monkeypatch, tmp_path, make_video):
    film, (n, ahead) = (make_video(moving(40, 720, 1280)), (0, [0]))
    monkeypatch.setattr(_hang_media, 'time', SimpleNamespace(monotonic=lambda: time.monotonic() + ahead[0], sleep=time.sleep))
    with Encoder(tmp_path / 'f.mp4', 720, 1280, 24) as e:
        for f in decode(film, 720, 1280):
            if n == 2:
                ahead[0] += 3 * _hang_media.stall_s()
                time.sleep(1)
            e.write(f.tobytes())
            n += 1
    assert n == 40 and _hang_media.probe(tmp_path / 'f.mp4')['frames'] == 40
def test_only_real_children_are_found(monkeypatch):
    _ = (monkeypatch.setattr(processes, '_table', lambda: [(30, 20), (1, 0), (20, 10), (10, 1), (40, 1), (50, 10)]), monkeypatch.setattr(processes, '_is_child', lambda pid,
      parent: pid != 50))
    assert processes.below(10) == [20, 30] and processes.below(40) == []
@pytest.mark.skipif(os.name == 'nt', reason='Windows has no ps')
def test_ps_gives_the_same_children_as_proc(monkeypatch):
    p = subprocess.Popen([sys.executable, '-c', "import subprocess, sys; subprocess.run([sys.executable, '-c', 'import time; time.sleep(60)'])"])
    try:
        end = time.monotonic() + 30
        while not (want := processes.below(p.pid)) and time.monotonic() < end:
            time.sleep(0.05)
        monkeypatch.setattr(processes.os.path, 'isdir', lambda path: False)
        assert len(want) == 1 and processes.below(p.pid) == want
    finally:
        _ = (_hang_media.kill_tree(p), p.wait(10))
def test_the_limits_are_checked(monkeypatch):
    assert (_hang_media.stall_s(), _hang_media.total_s()) == (120, 900)
    for bad in ('0', '-1', 'nan', 'inf', 'soon', '1e9'):
        monkeypatch.setenv('REELFORGE_STALL_S', bad)
        with pytest.raises(ValueError, match='REELFORGE_STALL_S has to be'):
            _hang_media.stall_s()
    monkeypatch.setenv('REELFORGE_TIMEOUT_S', '2.5')
    assert _hang_media.total_s() == 2.5
@needs_ffmpeg
def test_no_watcher_outlives_its_program(make_video):
    _ = ((film := make_video(moving(12, 180, 320))), (before := threading.active_count()), [next(iter(decode(film, 180, 320))) for _ in range(3)], (end := (time.monotonic() + 5)))
    while threading.active_count() > before and time.monotonic() < end:
        time.sleep(0.05)
    assert threading.active_count() <= before
@needs_ffmpeg
@pytest.mark.parametrize('args, which', [(['clip', '{film}', '--out', '{out}', '--count', '1', '--seconds', '1'], lambda c: c[-1].endswith('clip_01.mp4') and 'libx264' in c), ([
  'reframe', '{film}', '--out', '{out}/r.mp4', '--size', '540x960'], lambda c: c[-1].endswith('picture.mp4') and 'libx264' in c), (['trim-silence', '{film}', '--out', '{out}'],
  lambda c: c[-1].endswith('film.mp4') and 'libx264' in c), (['covers', '{film}', '--out', '{out}'], lambda c: 'rawvideo' in c), (['structure', '{film}'], lambda c: 'rawvideo' in
  c)], ids=lambda x: x[0] if isinstance(x, list) else '')
def test_every_tool_ends_with_one_line(hang, tmp_path, make_video, capsys, args, which):
    film = make_video(moving(48, 320, 180), audio='sine=f=300')
    hang.which, out = (which, tmp_path / 'out')
    at = time.monotonic()
    assert cli.main([x.format(film=film, out=out) for x in args]) == 1
    assert time.monotonic() - at < 120 and (err := one_line(capsys)) and (' s' in err)
    assert hang.nothing_lives() and (not [p.name for p in out.rglob('*') if p.suffix in ('.mp4', '.log', '.tmp', '.part')])
@pytest.mark.parametrize('content', [None, b'', b'not a film', b'[1]'])
def test_structure_with_a_wrong_file(tmp_path, capsys, content):
    _ = ((f := (tmp_path / 'x.mp4')), f.write_bytes(content) if content is not None else None)
    assert (cli.main(['structure', str(f)]) == 1 and one_line(capsys)) and (cli.main(['structure', '--matrix', str(f)]) == 1 and one_line(capsys)) and (cli.main(['structure', str(
      f), '--policy', str(f)]) == 1 and one_line(capsys)) and (cli.main(['structure', str(f), '--timeline', str(f)]) == 1 and one_line(capsys))
@pytest.mark.parametrize('content', [None, b'', b'{', b'[1]', b'{"subject": 3, "nothing": 1}', b'\xff\xfe\x00'])
def test_fx_with_a_wrong_file(tmp_path, capsys, content):
    _ = ((f := (tmp_path / 'scene.json')), f.write_bytes(content) if content is not None else None)
    assert threejs_fx.main([str(f)]) == 1 and one_line(capsys)
    f.write_text(json.dumps({}), encoding='utf-8')
    assert threejs_fx.main([str(f)]) == 0
REAL_CODECS, NVENC = (hardware.codecs, Codec('h264_nvenc', ('-preset', 'p5', '-cq', '18')))
class FakeFfmpeg:
    def __init__(self, monkeypatch, codec=NVENC):
        self.bad, self.used, self.real = ('', [], subprocess.Popen)
        _ = (monkeypatch.setattr(hardware, 'codecs', lambda w, h: {codec.name: codec}), monkeypatch.setattr(subprocess, 'Popen', self.popen))
    def popen(self, cmd, *a, **k):
        cmd = list(cmd)
        if '-encoders' in cmd:
            return self.real([sys.executable, '-c', "print(' V..... h264_nvenc \\n V..... h264_vaapi ')"], *a, **k)
        if '-c:v' in cmd and (name := cmd[cmd.index('-c:v') + 1]).startswith('h264_'):
            where, _, bad = self.bad.partition(':')
            _ = ((bad := (bad if where == ('test' if cmd[-1].endswith('bars.mp4') else 'film') else '')), self.used.append((name, cmd)))
            if bad == 'dies':
                return self.real([sys.executable, '-c', "import sys; sys.stderr.write('No capable devices found'); sys.exit(1)"], *a, **k)
            (i, j), note = ((cmd.index('-c:v'), cmd.index('-vf')), ['-metadata', cmd[cmd.index('-metadata') + 1]] if '-metadata' in cmd else [])
            cmd = [*cmd[:i], '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '14', *note, *(['-frames:v', '11'] if bad == 'drops' else []), *cmd[j:]]
            _ = ((look := (cmd.index('-vf') + 1)), cmd.__setitem__(look, cmd[look].replace('format=nv12,hwupload', 'format=yuv420p').replace(*{'colours': ('format=yuv420p',
              'format=yuv420p,hue=h=20'), 'label': ('color_primaries=bt709', 'color_primaries=smpte170m'), 'format': ('format=yuv420p', 'format=yuv444p'), 'black': (
              'format=yuv420p', 'format=yuv420p,lutyuv=y=16:u=128:v=128')}.get(bad, ('', '')))))
            for option in ('-init_hw_device', '-filter_hw_device'):
                if option in cmd:
                    del cmd[cmd.index(option):cmd.index(option) + 2]
        return self.real(cmd, *a, **k)
@pytest.fixture
def ffmpeg(monkeypatch):
    return FakeFfmpeg(monkeypatch)
@needs_ffmpeg
def test_the_bars_come_back_right_from_the_encoder_of_every_film():
    assert hardware.test(_hardware_media.software(), 540, 960) == '' and hardware.FRAMES == 12
@needs_ffmpeg
@pytest.mark.parametrize('bad, word', [('dies', 'No capable devices'), ('drops', '11 frames'), ('format', 'yuv444p'), ('label', 'BT.709'), ('colours', 'changes colours')])
def test_an_encoder_that_spoils_the_bars_is_not_used_and_not_remembered(ffmpeg, bad, word):
    ffmpeg.bad = f'test:{bad}'
    codec, why = hardware.choose('auto', 320, 576)
    assert (codec.name == 'libx264' and why.startswith('h264_nvenc: ') and (word in why)) and hardware._passed() == {}
    ffmpeg.bad = ''
    assert hardware.choose('auto', 320, 576) == (NVENC, '')
@needs_ffmpeg
def test_the_test_runs_at_the_size_of_the_film_and_is_kept_for_seven_days(ffmpeg, monkeypatch):
    def tests():
        n = len(ffmpeg.used)
        assert hardware.choose('auto', *size)[0] == NVENC
        return len(ffmpeg.used) - n
    size = (320, 576)
    assert tests() == 1 and '320x576' in ffmpeg.used[-1][1] and (tests() == 0)
    size = (576, 320)
    assert tests() == 1
    monkeypatch.setattr(hardware, 'driver', lambda: 'driver 2')
    assert tests() == 1 and tests() == 0
    _ = ((ffmpeg_path := _hardware_media.tool('ffmpeg')), monkeypatch.setattr(hardware, 'run', lambda cmd, real=hardware.run, **k: subprocess.CompletedProcess(cmd, 0,
      b'ffmpeg version 99\n') if '-version' in cmd else real(cmd, **k)))
    assert tests() == 1
    names = json.loads(max(hardware._passed(), key=hardware._passed().get))
    assert names == [ffmpeg_path, 'ffmpeg version 99', 'h264_nvenc', 576, 320, 'driver 2']
    _ = ((now := hardware.time.time()), monkeypatch.setattr(hardware.time, 'time', lambda: now + 7 * 86400 + 60))
    assert tests() == 1
    hardware._store().write_text('[broken', encoding='utf-8')
    assert tests() == 1
@needs_ffmpeg
def test_vaapi_names_its_own_device_and_uploads(monkeypatch):
    with monkeypatch.context() as m:
        _ = (m.setattr(hardware.sys, 'platform', 'linux'), m.setenv('REELFORGE_VAAPI_DEVICE', '/dev/dri/renderD129'), (codec := REAL_CODECS(320, 576)['h264_vaapi']))
    fake = FakeFfmpeg(monkeypatch, codec)
    assert hardware.test(codec, 320, 576) == ''
    cmd = fake.used[0][1]
    assert cmd.index('-init_hw_device') < cmd.index('-filter_hw_device') < cmd.index('-i') and (cmd[cmd.index('-init_hw_device') + 1] == 'vaapi=va:/dev/dri/renderD129' and cmd[
      cmd.index('-filter_hw_device') + 1] == 'va') and cmd[cmd.index('-vf') + 1].endswith(',format=nv12,hwupload')
    monkeypatch.setenv('REELFORGE_VAAPI_DEVICE', '/no/such/device')
    assert hardware.listed(320, 576) == {}
@needs_ffmpeg
def test_doctor_reports_the_test(ffmpeg):
    _ = (setattr(ffmpeg, 'bad', 'test:dies'), (r := doctor.hardware_encoders()[0]))
    assert (r['check'], r['status']) == ('encoder h264_nvenc', 'info') and 'No capable devices' in r['detail']
    ffmpeg.bad = ''
    assert doctor.hardware_encoders()[0]['status'] == 'ok'
@pytest.fixture
def timeline(make_video):
    return tl([cut('a', 0, 11, make_video(moving(12, 320, 576)))], 12, width=320, height=576)
@needs_ffmpeg
def test_a_master_is_libx264_unless_somebody_asks(ffmpeg, timeline, tmp_path):
    r = assemble(timeline, tmp_path / 'm.mp4')
    assert (r['encoder_used'], r['fallback_reason']) == ('libx264', '') and ffmpeg.used == []
    r = assemble(timeline, tmp_path / 'm.mp4', encoder='auto')
    assert (r['encoder_used'], r['fallback_reason']) == ('h264_nvenc', '') and len(ffmpeg.used) == 2
    with pytest.raises(ValueError, match='unknown encoder'):
        assemble(timeline, tmp_path / 'm.mp4', encoder='h264_nvenc')
@needs_ffmpeg
@pytest.mark.parametrize('bad', ['dies', 'drops'])
def test_an_encoder_that_fails_on_the_film_is_replaced_reported_and_tested_again(ffmpeg, timeline, tmp_path, bad):
    _ = (setattr(ffmpeg, 'bad', f'film:{bad}'), (r := assemble(timeline, tmp_path / 'm.mp4', encoder='auto')))
    assert (r['encoder_used'] == 'libx264' and r['fallback_reason'].startswith('h264_nvenc: ') and (probe(tmp_path / 'm.mp4')['frames'] == 12)) and (hardware._passed() == {} and [
      p.name for p in tmp_path.glob('m*')] == ['m.mp4'])
@needs_ffmpeg
def test_other_errors_are_not_swallowed(ffmpeg, timeline, tmp_path, monkeypatch):
    film = tmp_path / 'm.mp4'
    film.write_bytes(b'the film of the last run')
    short = timeline.model_copy(update={'audio': tmp_path / 's.wav'})
    _hardware_media.run([_hardware_media.tool('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i', 'sine', '-t', '3', str(short.audio)])
    with pytest.raises(_hardware_media.AudioDurationMismatchError):
        assemble(short, film, encoder='auto')
    monkeypatch.setattr(master_assembler, '_frames', lambda *a: (_ for _ in ()).throw(RuntimeError('could not decode')))
    with pytest.raises(RuntimeError, match='could not decode') as e:
        assemble(timeline, film, encoder='auto')
    assert (not isinstance(e.value, EncodeError) and len(ffmpeg.used) == 2) and (film.read_bytes() == b'the film of the last run' and hardware._passed())
@needs_ffmpeg
@needs_font
def test_contrast_without_a_solution_is_the_same_error(ffmpeg, timeline, tmp_path):
    card = master_assembler.Card(text='x', first=0, last=11, color='#757575', backing='clean_shadow')
    with pytest.raises(ValueError, match='cannot reach contrast'):
        assemble(timeline.model_copy(update={'cards': (card,)}), tmp_path / 'm.mp4', encoder='auto')
    assert ffmpeg.used == []
@needs_ffmpeg
@needs_font
def test_drafts_are_kept_apart_from_the_film(ffmpeg, tmp_path, capsys):
    _ = ((out := (tmp_path / 'o')), (b := brief()), (small := b.model_copy(update={'width': 720, 'height': 1280})), (r := Autopilot(small, out, draft=True).run()), (last := r[
      'stages'][-1]))
    assert (r['status'], last['name'], len(r['stages'])) == ('HOLD', 'draft', 8) and last['films']['A']['encoder_used'] == 'h264_nvenc' and ('cannot be published' in last['note'])
    info = probe(out / 'draft_A.mp4')
    assert ((info['width'], info['height'], info['frames']) == (540, 960, 144) and probe(out / 'clips/shot-02.mp4')['width'] == 720) and (not {'film_A.mp4', 'report.json',
      'provenance.json', 'publish'} & {p.name for p in out.iterdir()}) and (json.loads((out / 'brief.json').read_text(encoding='utf-8'))['width'] == 720) and ({re.sub(
      '\\.\\w{8}\\.part', '.part', cmd[-1].rsplit('/')[-1].rsplit('\\')[-1]) for _, cmd in ffmpeg.used} == {'bars.mp4', 'draft_A.part.mp4'})
    _ = ((draft := sha256_file(out / 'draft_A.mp4')), (clips := {p.name: p.stat().st_mtime_ns for p in (out / 'clips').glob('*.mp4')}), (r := Autopilot(small, out).run()))
    assert (r['status'] == 'HOLD' and r['stages'][4]['rendered'] == [] and (r['stages'][7]['films']['A']['encoder_used'] == 'libx264')) and clips == {p.name: p.stat()
      .st_mtime_ns for p in (out / 'clips').glob('*.mp4')}
    film, record = (sha256_file(out / 'film_A.mp4'), json.loads((out / 'provenance.json').read_text(encoding='utf-8')))
    assert draft not in {a['sha256'] for a in record['assets']} and sha256_file(out / 'draft_A.mp4') == draft
    Autopilot(small, out, draft=True).run()
    assert sha256_file(out / 'film_A.mp4') == film and json.loads((out / 'report.json').read_text(encoding='utf-8'))['stages'][-1]['name'] == 'publish'
    _ = ((renamed := (tmp_path / 'film.mp4')), (out / 'draft_A.mp4').replace(renamed), (tmp_path / 'meta.json').write_text(Meta(title='t').model_dump_json(), encoding='utf-8'),
      capsys.readouterr())
    assert publish_cli.main(['--video', str(renamed), '--meta', str(tmp_path / 'meta.json'), '--out', str(tmp_path / 'p'), '--confirm-rights', '--approve-publish']) == 1
    rows = json.loads(capsys.readouterr().out)
    assert ({r['status'] for r in rows} == {'blocked'} and all('draft: made with --draft' in ' '.join(r['errors']) for r in rows)) and (is_draft(renamed) and (not is_draft(
      out / 'film_A.mp4')) and DRAFT)
@needs_ffmpeg
def test_a_draft_is_never_approved(tmp_path):
    with pytest.raises(ValueError, match='never published'):
        Autopilot(brief(), tmp_path, draft=True, approve_publish=True)
    with pytest.raises(SystemExit):
        cli.main(['autopilot', 'b.json', '--draft', '--approve-publish'])
@needs_ffmpeg
@needs_font
def test_a_failed_gate_makes_the_film_again_with_libx264_once(ffmpeg, tmp_path, monkeypatch):
    from reelforge.pipeline import autopilot
    _ = ((made := []), monkeypatch.setattr(autopilot, 'assemble', lambda tl, out, real=autopilot.assemble, **k: made.append(k['encoder']) or real(tl, out, **k)), setattr(ffmpeg,
      'bad', 'film:black'), (r := Autopilot(brief(), tmp_path / 'o', encoder='auto').run()), (film := r['stages'][7]['films']['A']))
    assert (r['status'] == 'HOLD' and made == ['auto', 'libx264'] and (film['fails'] == []) and (film['encoder_used'] == 'libx264')) and (film['fallback_reason'].startswith(
      'h264_nvenc: a gate failed: ') and 'black frames' in film['fallback_reason']) and (film['sha256'] == sha256_file(tmp_path / 'o/film_A.mp4') and film['technical']['black'] ==
      [])
@needs_ffmpeg
@needs_font
def test_a_film_that_fails_with_libx264_too_stays_failed(ffmpeg, tmp_path, monkeypatch):
    from reelforge.pipeline import autopilot
    _ = (monkeypatch.setattr(autopilot.hook_gate, 'run_gate', lambda *a: {'fails': ['planted'], 'warnings': []}), (r := Autopilot(brief(), tmp_path / 'o', encoder='auto').run()))
    assert r['error_code'] == 'QUALITY_GATE' and r['stages'][-1]['films']['A']['encoder_used'] == 'libx264' and ('planted' in r['stages'][-1]['films']['A']['fallback_reason'])
@needs_ffmpeg
def test_only_assemble_gives_the_encoder_a_codec():
    from conftest import ROOT
    users = [p.relative_to(ROOT).as_posix() for p in (ROOT / 'reelforge').rglob('*.py') if 'codec=codec' in p.read_text(encoding='utf-8')]
    assert sorted(users) == ['reelforge/hardware.py', 'reelforge/post/master_assembler.py']
@needs_ffmpeg
def test_the_reason_of_the_encoder_wins_over_the_time_limit(ffmpeg, monkeypatch, tmp_path):
    _ = (monkeypatch.setattr(hardware, 'TEST_S', 2), monkeypatch.setattr(hardware, 'GRACE_S', 120), (ready := (tmp_path / 'ready')))
    talks, hangs = ("sys.stderr.write('Driver does not support the required nvenc API version'); sys.stderr.flush(); ", '')
    def popen(cmd, *a, **k):
        if 'h264_nvenc' not in cmd:
            return ffmpeg.popen(cmd, *a, **k)
        _ = (ready.unlink(missing_ok=True), (p := ffmpeg.real([sys.executable, '-c', f"import sys, time; {says}open(sys.argv[1], 'w').close(); time.sleep(300)", str(ready)], *a,
          **k)))
        while not ready.exists() and p.poll() is None:
            time.sleep(0.05)
        return p
    monkeypatch.setattr(subprocess, 'Popen', popen)
    for says, word in ((talks, 'required nvenc API version'), (hangs, 'gave no result within 2 s')):
        why = hardware.test(NVENC, 1080, 1920)
        assert word in why and ('gave no result' in why) == (says == hangs)
@needs_ffmpeg
@pytest.mark.parametrize('error', [ValueError('embedded null byte'), OSError('gone'), RuntimeError('bad'), subprocess.TimeoutExpired('ffmpeg', 30)])
def test_encoders_that_cannot_be_listed_mean_libx264(monkeypatch, error):
    monkeypatch.setattr(hardware, 'listed', lambda w, h: (_ for _ in ()).throw(error))
    codec, why = hardware.choose('auto', 320, 576)
    assert codec.name == 'libx264' and 'could not be listed' in why
    with pytest.raises(ValueError, match='unknown encoder'):
        hardware.choose('h264_nvenc', 320, 576)
@needs_ffmpeg
def test_forget_looks_at_the_encoder_and_at_nothing_else():
    def k(name, path='ffmpeg', driver='d'):
        return json.dumps([path, 'ffmpeg version 8', name, 320, 576, driver])
    _ = ((stay := [k('h264_qsv'), k('h264_qsv', path='C:/"h264_nvenc"/ffmpeg'), k('h264_qsv', path='h264_nvenc'), k('h264_qsv', driver='h264_nvenc')]), hardware._store()
      .parent.mkdir(parents=True), hardware._keep({x: 1.0 for x in (*stay, k('h264_nvenc'), k('h264_nvenc', path='other'), 'no json', '{}', '3', '[]')}), hardware.forget(
      'h264_nvenc'))
    assert list(hardware._passed()) == stay
TEMPLATES = sorted((ROOT / 'examples/templates').iterdir())
_hooks_W, _hooks_H = (360, 640)
def _hooks_spoken(path, start, source='manual'):
    return (atomic_write_json(path, Words(timing_source=source, words=(Word(word='Go', start_s=start, end_s=start + 0.2, segment_id='s'),)).model_dump(mode='json')), path)[-1]
@needs_ffmpeg
def test_hook_codes(make_video, tmp_path, capsys):
    _ = ((black := np.zeros((_hooks_H, _hooks_W, 3), np.uint8)), (bad := make_video([black] * 3 + moving(45, _hooks_W, _hooks_H), audio='aevalsrc=0:d=2')), (late := [Card(
      text='many words ' * 9, first=20, last=30, size=0.04), Card(text='很多很多很多很多很多很多字', first=32, last=40, size=0.04)]), (r := _hooks_run_gate(bad, tl([cut('a', 0,
      47, bad)], 48, cards=late), _hooks_spoken(tmp_path / 'w.json', 0.9))))
    assert (r['fails'] == ['HOOK_BLACK: black frames [0, 1, 2] in the first 3 s'] and r['verdict'] == 'FAIL' and (r['limits'] == r['forecast']['status'] == 'UNVERIFIED')) and [
      x.split(':')[0] for x in r['warnings']] == ['HOOK_TEXT_LATE', 'HOOK_TEXT_DENSE', 'HOOK_TEXT_DENSE', 'HOOK_VOICE_LATE', 'HOOK_SILENT'] and ('words per second' in r[
      'warnings'][1] and 'characters per second' in r['warnings'][2])
    _ = ((good := make_video(moving(48, _hooks_W, _hooks_H), audio='sine=frequency=300')), (r := _hooks_run_gate(good, tl([cut('a', 0, 47, good)], 48, cards=[Card(text='Go',
      first=2, last=40)]), _hooks_spoken(tmp_path / 'w.json', 0.9, 'script_estimated'))))
    assert ((r['fails'], r['warnings'], r['verdict']) == ([], [], 'PASS') and r['unmeasured'] == ['HOOK_VOICE_LATE: the word times are estimated from the script']) and (cli.main([
      'hook-gate', str(bad)]) == 1 and 'HOOK_BLACK' in capsys.readouterr().out) and (cli.main(['hook-gate', str(good), '--json']) == 0 and len(json.loads(capsys.readouterr().out)[
      'unmeasured']) == 2)
def test_density_counts_scripts_apart():
    assert density("Don't stop 停下來", 2) == {'cjk_per_s': 1.5, 'latin_per_s': 1.0}
def test_hooks_writes_one_brief_per_single_change(tmp_path, capsys):
    _ = ((axes := (tmp_path / 'axes.json')), axes.write_text(json.dumps({'card': ['Look closer', 'What is this?'], 'params.effect': ['nebula', 'ribbons', 'network']}),
      encoding='utf-8'), (argv := ['hooks', str(ROOT / 'examples/brief.json'), '--axes', str(axes), '--out', str(tmp_path / 'o')]))
    assert cli.main(argv) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r['changed'] for r in rows] == [['card'], ['params.effect'], ['params.effect']] and json.loads((tmp_path / 'o/matrix.json').read_text(encoding='utf-8')) == rows
    for r in rows:
        b = Brief.model_validate_json((tmp_path / 'o' / r['brief']).read_bytes())
        control, other = b.hooks
        assert (control.card, control.params['effect']) == ('Look closer', 'nebula') and (len([k for k in BriefShot.model_fields if k != 'id' and getattr(control, k) != getattr(
          other, k)]) == 1 and r['forecast']['views'] is None)
    assert cli.main(argv) == 1 and 'is not empty' in capsys.readouterr().err
@pytest.mark.parametrize('axes', [{'sound': ['a', 'b']}, {'params.': ['a', 'b']}, {'picture': ['a', 'b']}, {'card': ['a']}, {'card': ['a', 'a']}, {'enter': ['cut', 'wipe']}])
def test_axes_without_a_real_difference_are_refused(axes):
    with pytest.raises(ValueError):
        _hooks_variants(brief(), axes)
def test_the_variant_speaks_and_has_the_rights_of_its_control():
    b = brief(voiceover={'segments': [{'id': 'a', 'shot_id': 'hook-a', 'text': 'Hi', 'audio_path': 'a.wav'}, {'id': 'b', 'shot_id': 'hook-b', 'text': 'Ho', 'provider': 'silent'},
      {'id': 'c', 'shot_id': 'shot-02', 'text': 'Hm', 'provider': 'silent'}]}, assets=[{'asset_id': 'voice-a', 'commercial_use': 'allowed'}, {'asset_id': 'voice-b',
      'commercial_use': 'allowed'}])
    row, = _hooks_variants(b, {'card': ['One', 'Two']})
    made = row['brief']
    assert [(v.id, v.shot_id, v.asset_id) for v in made.voiceover.segments] == [('a', 'hook-a', 'voice-a'), ('c', 'shot-02', 'voice-c'), ('a-b', 'hook-b', 'voice-a')] and [
      a.asset_id for a in made.assets] == ['voice-a']
@needs_ffmpeg
def test_compose_makes_an_ordinary_clip_and_names_computed_motion(make_video, tmp_path, capsys):
    film, short, picture = (make_video(moving(30, 640, 360)), make_video(moving(10, _hooks_W, _hooks_H)), tmp_path / '圖.png')
    write_image(picture, moving(1, 500, 700)[0])
    pip, split = (tmp_path / 'pip.mp4', tmp_path / 'split.mp4')
    assert cli.main(['compose', 'pip', str(film), str(film), '--out', str(pip), '--seconds', '1', '--size', '360x640']) == 0 and cli.main(['compose', 'split', str(film), str(
      picture), '--out', str(split), '--seconds', '1', '--size', '360x640', '--ratio', '0.4']) == 0
    capsys.readouterr()
    for p, evidence in ((pip, ''), (split, 'synthetic')):
        info = probe(p)
        assert (info['width'], info['height'], info['frames'], info['fps'], info['channels']) == (360, 640, 24, '24/1', 0) and compose.evidence(p) == evidence
    assert tl([cut('a', 0, 23, split)], 24).source_errors() == [] and cli.main(['compose', 'split', str(film), str(short), '--out', str(tmp_path / 'x.mp4'), '--seconds', '1',
      '--size', '360x640']) == 1 and ('gives 10 frames' in capsys.readouterr().err and (not (tmp_path / 'x.mp4').exists()))
    split.write_bytes(pip.read_bytes())
    assert compose.evidence(split) == ''
@needs_ffmpeg
@needs_font
def test_a_dissolve_lengthens_only_the_clip_before_it(tmp_path, make_video):
    _ = ((picture := (tmp_path / 'p.png')), write_image(picture, moving(1, _hooks_W, _hooks_H)[0]), compose.compose('split', make_video(moving(30, _hooks_W, _hooks_H)), picture,
      tmp_path / 's.mp4', seconds=1, width=_hooks_W, height=_hooks_H), (b := (json.loads((ROOT / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8')) | {'width':
      _hooks_W, 'height': _hooks_H, 'look': {'lut': 'mono', 'grain': 1.0}})), b['shots'].__setitem__(1, {'picture': 'p', 'cause': 'c', 'seconds': 1, 'source': str(
      tmp_path / 's.mp4'), 'card': 'Split', 'card_size': 0.1}), (old := Autopilot(Brief.model_validate(b), tmp_path / 'old')), b['shots'][1].__setitem__('transition', {'kind':
      'dissolve', 'frames': 6}), (new := Autopilot(Brief.model_validate(b), tmp_path / 'new')))
    for p in (old, new):
        _ = (p.resolve(), p.route())
    assert (old.frames == new.frames and old.total == new.total and (new.handles == {'shot-02': 6})) and ({k for k in new.jobs if new.jobs[k] != old.jobs[k]} == {'shot-02'} and
      new.jobs['shot-02'].num_frames == old.jobs['shot-02'].num_frames + 6)
    _ = ((r := new.run()), (films := [s for s in r['stages'] if s['name'] == 'quality gates'][0]['films']['A']))
    assert films['technical']['frames'] == new.total and films['opening']['black'] == [] and (films['technical']['flash']['fails'] == []), films['fails']
    record = {a.asset_id: a for a in new.provenance().assets}
    assert (record['shot-03'].motion_evidence == 'synthetic' and record['shot-03'].sha256 == sha256_file(tmp_path / 's.mp4')) and 'motion_evidence' not in record[
      'hook-a'].model_dump()
@pytest.mark.parametrize('folder', TEMPLATES, ids=lambda p: p.name)
def test_templates_are_six_seconds_offline_and_use_the_new_look(folder):
    b = Brief.model_validate_json((folder / 'brief.json').read_bytes())
    assert ([sum(s.seconds for s in (h, *b.shots)) for h in b.hooks] == [6.0] * len(b.hooks) and b.look and any(s.transition for s in b.shots)) and ({s.kind for s in (*
      b.hooks, *b.shots)} == {'fx'} and (not any(s.stock_query for s in b.shots)))
    for v in b.voiceover.segments if b.voiceover else ():
        assert v.provider == 'silent' or (ROOT / v.audio_path.path).is_file()
    if folder.name == 'podcast_clip':
        assert {a.license_id for a in b.assets} == {'CC0-1.0'} and len(b.assets) == 3
def test_templates_are_the_three_of_the_readme():
    assert [p.name for p in TEMPLATES] == ['data_shock', 'podcast_clip', 'tech_kinetic']
_media_W, _media_H = (180, 320)
def _media_tone(path, seconds):
    with wave.open(str(path), 'wb') as f:
        _ = (f.setnchannels(2), f.setsampwidth(2), f.setframerate(48000), f.writeframes((np.sin(np.arange(round(seconds * 48000)) / 20) * 8000).astype('<i2').repeat(2).tobytes()))
    return path
@needs_ffmpeg
@pytest.mark.skipif(not find_tool('ffprobe'), reason='nothing to compare with')
@pytest.mark.parametrize('args', [['-r', '24', '-pix_fmt', 'yuv420p'], ['-r', '30000/1001', '-pix_fmt', 'yuv420p'], ['-r', '24000/1001', '-pix_fmt', 'yuv444p'], ['-r', '12.5',
  '-pix_fmt', 'yuv420p']])
@pytest.mark.parametrize('sound', [[], ['-ac', '1', '-ar', '44100'], ['-ac', '2', '-ar', '48000'], ['-ac', '6', '-ar', '48000']])
def test_probe_gives_the_same_facts_with_ffmpeg_alone(args, sound, tmp_path, monkeypatch):
    _ = ((out := (tmp_path / '影片 Video: 16x16, 99 fps.mp4'.replace(':', ''))), _media_run([_media_tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i',
      'testsrc=s=128x96:d=1:r=60', *(['-f', 'lavfi', '-i', 'sine=d=1'] if sound else []), *args, '-c:v', 'libx264', *(['-c:a', 'aac', *sound] if sound else []), '-metadata',
      'title=Stream #0:0: Video: fake, 1x1, 5 fps', str(out)]), (want := probe(out)), monkeypatch.setattr(_media_media, 'find_tool', lambda name, real=find_tool: None if name ==
      'ffprobe' else real(name)))
    assert probe(out) == want
@needs_ffmpeg
def test_probe_without_ffprobe_refuses_a_file_without_picture(tmp_path, monkeypatch):
    monkeypatch.setattr(_media_media, 'find_tool', lambda name, real=find_tool: None if name == 'ffprobe' else real(name))
    with pytest.raises(ValueError, match='no video stream'):
        probe(_media_tone(tmp_path / 'a.wav', 0.5))
def test_ffmpeg_of_the_extra_is_the_last_resort(monkeypatch):
    extra = pytest.importorskip('imageio_ffmpeg')
    monkeypatch.setattr(_media_media.shutil, 'which', lambda name: None)
    monkeypatch.delenv('REELFORGE_FFMPEG', raising=False)
    monkeypatch.delenv('REELFORGE_FFPROBE', raising=False)
    assert find_tool('ffmpeg') == extra.get_ffmpeg_exe() and find_tool('ffprobe') is None
    monkeypatch.setattr(extra, 'get_ffmpeg_exe', lambda: (_ for _ in ()).throw(RuntimeError()))
    with pytest.raises(FileNotFoundError, match='reelforge\\[ffmpeg\\]'):
        _media_tool('ffmpeg')
@needs_ffmpeg
@pytest.mark.parametrize('seconds, good', [(1.0, True), (1.08, True), (0.92, True), (1.2, False), (0.8, False), (3.0, False)])
def test_narration_is_never_cut_or_padded_in_silence(seconds, good, tmp_path):
    wav, out, frames = (_media_tone(tmp_path / 'a.wav', seconds), tmp_path / 'f.mp4', moving(24, _media_W, _media_H))
    assert audio_seconds(wav) == pytest.approx(seconds, abs=0.002)
    def encode(**kw):
        with Encoder(out, _media_W, _media_H, 24, audio=wav, frames=24, **kw) as e:
            _ = [e.write(f.tobytes()) for f in frames]
    if good:
        encode()
    else:
        with pytest.raises(AudioDurationMismatchError):
            encode()
        assert list(tmp_path.glob('f.mp4*')) == []
        encode(loop_audio=True)
    assert probe(out)['frames'] == 24 and audio_seconds(out) == pytest.approx(1, abs=0.05)
@needs_ffmpeg
@pytest.mark.parametrize('rate, count, in_s', [(24, 24, 0), (30, 40, 0.2), (16, 17, 0), (60, 90, 0.5), (25, 25, 0)])
def test_conform_gives_size_rate_and_length_without_repeated_frames(rate, count, in_s, make_video, tmp_path):
    _ = ((out := (tmp_path / 'fit.mp4')), conform(make_video(moving(count, 320, 320), fps=rate, audio='sine'), out, _media_W, _media_H, 24, 24, in_s), (got := probe(out)))
    assert (got['width'], got['height'], got['fps'], got['cfr'], got['frames'], got['channels'], got['pix_fmt']) == (_media_W, _media_H, '24/1', True, 24, 0, 'yuv420p')
    g = [f.astype(int) for f in decode(out, _media_W, _media_H, gray=True)]
    assert min((np.abs(a - b).mean() for a, b in zip(g, g[1:]))) > 1
@needs_ffmpeg
def test_conform_refuses_a_short_clip(make_video, tmp_path):
    with pytest.raises(ValueError, match='the shot needs 24'):
        conform(make_video(moving(12, _media_W, _media_H)), tmp_path / 'fit.mp4', _media_W, _media_H, 24, 24)
    assert not (tmp_path / 'fit.mp4').exists()
@needs_ffmpeg
def test_conform_labels_an_hd_clip_without_colour_facts_as_bt709(tmp_path):
    def source(name, size, matrix='unknown', primaries='unknown', trc='unknown'):
        return (_media_run([_media_tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', f'color=c=0x20C040:s={size}:r=24:d=0.5', '-vf',
          'scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=colorspace=' + f'{matrix}:color_primaries={primaries}:color_trc={trc}', '-c:v', 'libx264', str(
          tmp_path / name)]), tmp_path / name)[-1]
    _ = ((everything := {'colorspace': 'bt709', 'color_primaries': 'bt709', 'color_trc': 'bt709'}), (hd := source('hd.mp4', '1280x720')))
    assert missing_colors(hd) == missing_colors(source('tall.mp4', '720x1280')) == everything and missing_colors(source('sd.mp4', '640x360')) == {} and (missing_colors(source(
      'named.mp4', '1280x720', 'bt709', 'bt709', 'bt709')) == {}) and (missing_colors(source('bt601.mp4', '1280x720', 'smpte170m')) == {}) and (missing_colors(source('half.mp4',
      '1280x720', primaries='bt2020')) == {'colorspace': 'bt709', 'color_trc': 'bt709'})
    def colour(video):
        return next(iter(decode(video, 320, 180)))[90, 160].astype(int)
    assert conform(hd, tmp_path / 'fit.mp4', 1280, 720, 24, 12) == everything and missing_colors(tmp_path / 'fit.mp4') == {}
    want = np.array([64, 192, 32])
    assert np.abs(colour(tmp_path / 'fit.mp4') - want).max() <= 5 < 15 < np.abs(colour(hd) - want).max()
GOP = ['-c:v', 'libx264', '-bf', '3', '-g', '48', '-pix_fmt', 'yuv420p']
@needs_ffmpeg
@pytest.mark.parametrize('name, encode, remux', [('b_frames.mp4', GOP, None), ('no_b_frames.mp4', ['-c:v', 'libx264', '-bf', '0', '-g', '24'], None), ('starts_at_5s.mp4', GOP, [
  '-output_ts_offset', '5']), ('starts_at_5s.mkv', GOP, ['-output_ts_offset', '5.013']), ('edit_list.mp4', GOP, ['-ss', '1.3']), ('ntsc.mov', [*GOP, '-r', '30000/1001'], None), (
  'changing_rate.mkv', [*GOP, '-vf', "select='not(eq(mod(n,7),3))'", '-fps_mode', 'vfr'], None), ('hevc.mp4', ['-c:v', 'libx265', '-x265-params',
  'log-level=none:keyint=48:open-gop=0'], None)])
def test_seek_gives_exactly_the_frames_of_trim(name, encode, remux, tmp_path, monkeypatch):
    _ = ((out := (tmp_path / f'影 {name}')), (first := (tmp_path / f'first{out.suffix}' if remux else out)), _media_run([_media_tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi',
      '-i', 'testsrc2=s=160x90:r=24:d=6', *encode, str(first)]), _media_run([_media_tool('ffmpeg'), '-v', 'error', '-y', *(remux if remux[0] == '-ss' else []), '-i', str(first),
      '-c', 'copy', *(remux if remux[0] != '-ss' else []), str(out)]) if remux else None)
    def hashes(**kw):
        return [hashlib.sha256(f.tobytes()).hexdigest() for f in decode(out, 160, 90, **kw)]
    _ = ((everything := hashes()), (n := len(everything)))
    assert n > 90 and len(set(everything)) == n
    for start in (1, 2, 47, 48, 49, 50, n - 13, n - 1):
        assert _media_media._seek(out, start), 'this file has to take the fast way'
        assert hashes(start=start, count=9) == everything[start:start + 9], start
    assert hashes(start=n - 30) == everything[-30:] and (hashes(start=n, count=3) == [] and _media_media._seek(out, 0) == [])
    monkeypatch.setattr(_media_media, '_seek', lambda *a: [])
    assert hashes(start=50, count=9) == everything[50:59]
@needs_ffmpeg
def test_seek_is_left_out_where_the_file_cannot_promise_the_frame(tmp_path):
    for name, codec in (('a.ts', GOP), ('a.mkv', ['-c:v', 'libvpx', '-auto-alt-ref', '1', '-b:v', '200k'])):
        _media_run([_media_tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=160x90:r=24:d=2', *codec, str(tmp_path / name)])
        assert _media_media._seek(tmp_path / name, 20) == [] and len(list(decode(tmp_path / name, 160, 90, start=20, count=5))) == 5
    for name, codec in (('hevc.mp4', ['-c:v', 'libx265', '-x265-params', 'log-level=none:keyint=48:open-gop=1']), ('h264.mp4', [*GOP, '-x264-params', 'open-gop=1'])):
        _ = ((clip := (tmp_path / name)), _media_run([_media_tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc2=s=160x90:r=24:d=6', *codec, str(clip)]), (
          want := [f.tobytes() for f in decode(clip, 160, 90)][47:50]))
        assert _media_media._seek(clip, 47) == [] and [f.tobytes() for f in decode(clip, 160, 90, start=47, count=3)] == want
    clip = tmp_path / 'again.mp4'
    for seconds, start in ((1, 30), (2, 30)):
        _media_run([_media_tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', f'testsrc2=s=160x90:r=24:d={seconds}', *GOP, str(clip)])
        assert bool(_media_media._seek(clip, start)) == (seconds == 2)
@needs_ffmpeg
def test_write_stops_when_ffmpeg_is_dead(tmp_path):
    (out, sent), frame = ((tmp_path / 'f.mp4', 0), np.zeros((_media_H, _media_W, 3), np.uint8).tobytes())
    with pytest.raises(RuntimeError, match='ffmpeg encode failed'):
        with Encoder(out, _media_W, _media_H, 24) as e:
            for sent in range(10000):
                if sent == 5:
                    _ = (e._p.kill(), e._p.wait())
                e.write(frame)
    assert sent == 5 and os.listdir(tmp_path) == []
@needs_ffmpeg
def test_write_passes_on_what_ffmpeg_said(tmp_path):
    with pytest.raises(RuntimeError, match='(?i)invalid|error|no such'):
        with Encoder(tmp_path / 'f.unknown', _media_W, _media_H, 24) as e:
            for _ in range(500):
                _ = (e.write(bytes(_media_W * _media_H * 3)), time.sleep(0.01))
            pytest.fail('500 frames went to a dead process')
def test_latin_text_needs_no_cjk_font(monkeypatch):
    _ = (monkeypatch.setattr(master_assembler, 'FONTS', ()), monkeypatch.delenv('REELFORGE_FONT', raising=False), (t := Timeline(width=360, height=640, total_frames=1, cuts=[Cut(
      id='a', first=0, last=0, source='x.mp4')])), (layer := CardLayer(Card(text='How light moves: 50% “bent”', first=0, last=0), t)))
    assert layer.text.max() == 1 and layer.solve([np.full((640, 360, 3), 128, np.uint8)]) >= 5
    with pytest.raises(ValueError, match='no glyph'):
        CardLayer(Card(text='café', first=0, last=0), t)
    for text in ('光', 'かな', '한글', 'Latin 和中文', 'Ａ'):
        with pytest.raises(FileNotFoundError, match='REELFORGE_FONT'):
            load_font(text, 20)
GIB = 1024 ** 3
@pytest.mark.parametrize(
    "host, limit, low, usable",
    [
        (16 * GIB, str(3 * GIB) + "\n", True, 3 * GIB),
        (16 * GIB, "max\n", False, 16 * GIB),
        (16 * GIB, None, False, 16 * GIB),
        (4 * GIB, "max", True, 4 * GIB),
        (4 * GIB, str(64 * GIB), True, 4 * GIB),
        (16 * GIB, str(6 * GIB), True, 6 * GIB),
        (16 * GIB, str(6 * GIB + 1), False, 6 * GIB + 1),
        (None, None, False, None),
        (None, str(2 * GIB), True, 2 * GIB),
    ],
)
def test_auto_takes_the_smaller_of_host_and_container(host, limit, low, usable, tmp_path, monkeypatch):
    _ = ((tmp_path / 'memory.max').write_text(limit, encoding='ascii') if limit is not None else None, monkeypatch.setattr(memory, 'CGROUP', tmp_path / 'memory.max'),
      monkeypatch.setattr(memory, 'host', lambda: host), monkeypatch.setattr(memory, '_low', None))
    assert (memory.usable() == usable and memory.low() is low) and (memory.use('auto') is low and memory.use('low') is True and memory.low() and (memory.use('standard') is False)
      and (not memory.low()))
    with pytest.raises(ValueError, match='unknown memory profile'):
        memory.use('tiny')
def test_host_memory_is_read_on_this_system():
    assert memory.host() > GIB // 2
def test_doctor_shows_the_profile(monkeypatch, tmp_path, capsys):
    _ = ((tmp_path / 'memory.max').write_text(str(GIB // 2), encoding='ascii'), monkeypatch.setattr(memory, 'CGROUP', tmp_path / 'memory.max'))
    for args, word in ((['--memory-profile', 'standard'], 'standard'), (['--memory-profile', 'low'], 'low'), ([], 'low')):
        _ = (cli.main(['doctor', '--json', *args]), (row := next(r for r in json.loads(capsys.readouterr().out)['checks'] if r['check'] == 'memory')))
        assert row['detail'] == f'profile {word}, 0.5 GiB usable, limited by the container'
@needs_ffmpeg
def test_low_limits_ffmpeg_and_nothing_else(tmp_path, monkeypatch):
    seen, real = ([], _memory_media.subprocess.Popen)
    monkeypatch.setattr(_memory_media.subprocess, 'Popen', lambda cmd, **kw: (seen.append(cmd), real(cmd, **kw))[1])
    for low in (False, True):
        monkeypatch.setattr(memory, '_low', low)
        with Encoder(tmp_path / 'f.mp4', 180, 320, 24) as e:
            _ = [e.write(f.tobytes()) for f in moving(3, 180, 320)]
        assert len(list(_memory_media.decode(tmp_path / 'f.mp4', 180, 320))) == 3
    (enc, dec), (low_enc, low_dec) = (seen[:2], seen[2:])
    at = low_enc.index('-threads')
    assert low_enc[at:at + 4] == ['-threads', '2', '-rc-lookahead', '10'] and low_enc[:at] + low_enc[at + 4:] == enc
    at = low_dec.index('-threads')
    assert at < low_dec.index('-i') and low_dec[:at] + low_dec[at + 2:] == dec
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize('profile', ['low', 'standard'])
def test_low_makes_films_and_gates_one_after_the_other_at_full_size(profile, tmp_path, monkeypatch, capsys):
    busy, most, lock = ({'film': 0, 'gate': 0}, {'film': 0, 'gate': 0}, threading.Lock())
    def watch(kind, fn):
        def run(*a, **kw):
            with lock:
                busy[kind] += 1
                most[kind] = max(most[kind], busy[kind])
            try:
                return fn(*a, **kw)
            finally:
                with lock:
                    busy[kind] -= 1
        return run
    _ = (monkeypatch.setattr(autopilot, 'assemble', watch('film', autopilot.assemble)), [monkeypatch.setattr(gate, 'run_gate', watch('gate', gate.run_gate)) for gate in (vqa_gate,
      structure_gate)])
    assert cli.main(['autopilot', '--demo', '--ab', '--memory-profile', profile, '--out', str(tmp_path / 'o')]) == 0
    printed = capsys.readouterr().out
    assert ('memory profile low' in printed) == (profile == 'low') and (max(most.values()) == 1 if profile == 'low' else most['film'] == 2)
    report = (tmp_path / 'o/report.json').read_text(encoding='utf-8')
    assert 'memory' not in report and 'assumed_color' not in report
    for v in 'AB':
        info = probe(tmp_path / f'o/film_{v}.mp4')
        assert (info['width'], info['height'], info['frames']) == (540, 960, 144)
@needs_ffmpeg
def test_low_assembles_the_master_at_full_size(tmp_path, make_video):
    _ = ((clip := make_video(moving(6, 1080, 1920))), (tmp_path / 't.json').write_text(json.dumps({'total_frames': 6, 'cuts': [{'id': 'a', 'first': 0, 'last': 5, 'source': str(
      clip)}]}), encoding='utf-8'))
    assert cli.main(['assemble', str(tmp_path / 't.json'), '--memory-profile', 'low', '--out', str(tmp_path / 'm.mp4')]) == 0 and (memory.low() and (probe(tmp_path / 'm.mp4')[
      'width'], probe(tmp_path / 'm.mp4')['height']) == (1080, 1920))
FAKE_WHISPER = ('\nimport os, types\nclass WhisperModel:\n    def __init__(self, name, **kw):\n      '
  '  open(os.environ["FAKE_LOG"], "w").write(f"{os.getpid()} {name}")\n        print("a' ' library that talks")\n    def transcribe(self, audio, **kw):\n        return iter(['
  'types.SimpleNamespace(words=[types.SimpleNamespace(word=w, start=i, end=i + 1) for i' ', w in enumerate("水面")])]), None\n')
@needs_ffmpeg
def test_low_recognizes_speech_in_a_process_that_ends(tmp_path, monkeypatch, make_video):
    _ = ((tmp_path / 'faster_whisper.py').write_text(FAKE_WHISPER, encoding='utf-8'), monkeypatch.setenv('PYTHONPATH', str(tmp_path)), monkeypatch.setenv('FAKE_LOG', str(
      tmp_path / 'log')), (sound := make_video(moving(48, 64, 64), audio='sine')), monkeypatch.setattr(memory, '_low', True), (got := FasterWhisperAligner('tiny').words('水面',
      sound, 's1')))
    pid, name = (tmp_path / 'log').read_text().split()
    assert [w.word for w in got] == ['水', '面'] and {w.segment_id for w in got} == {'s1'} and (int(pid) != os.getpid()) and (name == 'tiny')
    with pytest.raises(BackendError, match='right recording'):
        FasterWhisperAligner('tiny').words('完全不同的一句話', sound)
    (tmp_path / 'faster_whisper.py').write_text('raise SystemExit(9)', encoding='utf-8')
    with pytest.raises(BackendError, match='ended with code 9'):
        FasterWhisperAligner('tiny').words('水面', sound)
@needs_ffmpeg
@needs_font
def test_the_report_says_which_colours_were_assumed(tmp_path, make_video):
    _ = ((clip := (tmp_path / 'hd.mp4')), _memory_media.run([_memory_media.tool('ffmpeg'), '-v', 'error', '-y', '-i', str(make_video(moving(36, 720, 1280))), '-c:v', 'libx264',
      '-pix_fmt', 'yuv420p', '-vf', 'setparams=colorspace=unknown:color_primaries=unknown:color_trc=unknown', str(clip)]), (b := json.loads(DEMO.read_text(encoding='utf-8'))), b[
      'shots'].__setitem__(0, {'picture': 'p', 'cause': 'c', 'seconds': 1, 'source': str(clip)}), (pilot := Autopilot(Brief.model_validate(b), tmp_path / 'o')), pilot.out.mkdir(),
      pilot.resolve(), pilot.route(), pilot.storyboard(), pilot.plan())
    for _ in range(2):
        assert pilot.render()['assumed_color'] == {'shot-02': {'colorspace': 'bt709', 'color_primaries': 'bt709', 'color_trc': 'bt709'}}
_motion_KINDS = ('flash', 'zoom', 'whip', 'dissolve', 'slide')
def near(a, b):
    return float(np.abs(a.astype(int) - b).mean())
@needs_ffmpeg
@pytest.mark.parametrize('kind', _motion_KINDS)
def test_every_transition_keeps_the_length_and_the_cut(kind, make_video, tmp_path):
    (a, b), films = ((make_video(moving(16, W, H)), make_video(moving(12, W, H, start=40))), [])
    for i, t in enumerate((None, Transition(kind=kind, frames=5))):
        assemble(tl([cut('a', 0, 9, a), cut('b', 10, 19, b, transition=t)], 20), tmp_path / f'{i}.mp4')
        assert probe(tmp_path / f'{i}.mp4')['frames'] == 20
        films.append(list(decode(tmp_path / f'{i}.mp4', W, H)))
    gap = [near(x, y) for x, y in zip(*films)]
    assert max(gap[:10]) < 3 and gap[10] > 8 and (min(gap[10:13]) > 3) and (max(gap[15:]) < 3)
@needs_ffmpeg
def test_dissolve_and_slide_show_the_real_next_frames_and_refuse_a_short_clip(make_video):
    a, b = (make_video(moving(14, W, H)), make_video([np.zeros((H, W, 3), np.uint8)] * 10))
    _ = ((source := list(decode(a, W, H, fit='cover'))), (t := tl([cut('a', 0, 9, a), cut('b', 10, 19, b, transition={'kind': 'dissolve', 'frames': 4})], 20)))
    assert t.handle(0) == 4 and t.handle(1) == 0 and (t.source_errors() == [])
    got = dict(_frames(t))
    for n in range(4):
        assert near(got[10 + n], source[10 + n] * (1 - (n + 1) / 5)) < 1
    assert all(((x == got[i]).all() for i, x in _frames(t, 11, 12)))
    short = tl([cut('a', 0, 9, a, trim=1), cut('b', 10, 19, b, transition={'kind': 'slide', 'frames': 4})], 20)
    assert short.source_errors() == ['a: needs source frames 1..14, 4 of them for the slide into b, file has 14']
    again = tl([cut('a', 0, 7, a), cut('b', 8, 11, a, trim=8, transition={'kind': 'dissolve', 'frames': 2})], 12)
    assert again.source_errors() == ['b: replays frames of a']
    own = tl([cut('a', 0, 9, a, trim=4), cut('b', 10, 19, b, transition={'kind': 'whip', 'frames': 4})], 20)
    assert own.source_errors() == []
@pytest.mark.parametrize('cuts', [[cut('a', 0, 9, transition={'kind': 'dissolve'})], [cut('a', 0, 3), {'id': 'b', 'first': 4, 'last': 9, 'source': 'x', 'transition': {'kind':
  'zoom', 'frames': 7}}], [{'id': 'a', 'first': 0, 'last': 9, 'source': 'x', 'enter': 'dip', 'transition': {'kind': 'zoom'}}], [{'id': 'a', 'first': 0, 'last': 9, 'source': 'x',
  'transition': {'kind': 'zoom', 'frames': 13}}], [{'id': 'a', 'first': 0, 'last': 9, 'source': 'x', 'transition': {'kind': 'xfade'}}]])
def test_transitions_that_cannot_work_are_refused(cuts):
    with pytest.raises(ValidationError):
        tl(cuts, 10)
@needs_ffmpeg
@needs_font
def test_the_order_is_transition_look_cards_encoder(make_video, tmp_path, monkeypatch):
    seen = []
    def spy(owner, name):
        _ = ((real := getattr(owner, name)), monkeypatch.setattr(owner, name, lambda *a, **k: (seen.append(name), real(*a, **k))[1]))
    _ = ([spy(owner, name) for owner, name in ((master_assembler, 'decode'), (master_assembler, 'own'), (grade, 'grain'), (CardLayer, 'worst'), (CardLayer, 'draw'), (Encoder,
      'write'))], (v := make_video(moving(3, W, H))), assemble(tl([cut('a', 0, 2, v, transition={'kind': 'flash', 'frames': 3})], 3, look={'grain': 1}, cards=[Card(text='x',
      first=0, last=2)]), tmp_path / 'o.mp4'), (film := seen[len(seen) - seen[::-1].index('decode') - 1:]))
    assert film == ['decode'] + ['own', 'grain', 'draw', 'write'] * 3 and seen.index('own') < seen.index('grain') < seen.index('worst')
def cube(path, n=2, rows=None, head=''):
    return ((rows := ([(r, g, b) for b in range(n) for g in range(n) for r in range(n)] if rows is None else rows)), path.write_text(f'{head}LUT_3D_SIZE {n}\n' + '\n'.join(
      ' '.join(f'{v / (n - 1)}' for v in r) for r in rows), encoding='utf-8'), path)[-1]
@needs_ffmpeg
def test_a_lut_is_applied_from_any_file_name_and_never_reaches_ffmpeg_by_name(tmp_path, monkeypatch):
    _ = ((f := cube(tmp_path / "a'b;[x],調色.cube", rows=[(b, g, r) for b in range(2) for g in range(2) for r in range(2)],
      head='TITLE "a"\n# note\nDOMAIN_MIN 0 0 0\nDOMAIN_MAX 1 1 1\n')), (frame := moving(1, 64, 48)[0]), (seen := []), (real := grade.subprocess.Popen), monkeypatch.setattr(
      grade.subprocess, 'Popen', lambda cmd, **k: (seen.append(cmd), real(cmd, **k))[1]), (got := list(graded(Look(lut=f), ((i, frame) for i in range(30)), 64, 48))))
    assert ([i for i, _ in got] == list(range(30)) and np.abs(got[7][1].astype(int) - frame[..., ::-1]).max() <= 1) and ('調色' not in str(seen) and
      'lut3d=file=look.cube:interp=tetrahedral' in seen[0])
@pytest.mark.parametrize(
    "text",
    [
        "",
        "LUT_1D_SIZE 2\n0 0 0\n1 1 1",
        "LUT_3D_SIZE 2\n0 0 0",
        "LUT_3D_SIZE 99",
        "LUT_3D_SIZE 2\n" + "2 0 0\n" * 8,
        "LUT_3D_SIZE 2\n" + "nan 0 0\n" * 8,
        "LUT_3D_SIZE 2\nDOMAIN_MAX 2 2 2\n" + "0 0 0\n" * 8,
        "LUT_3D_SIZE 2\n" + "0 0 0\n" * 9,
        "movie=x.mp4",
    ],
)
def test_a_broken_cube_is_refused(text, tmp_path):
    _ = ((f := (tmp_path / 'x.cube')), f.write_text(text, encoding='utf-8'))
    with pytest.raises(ValueError):
        read_cube(f)
    assert Look(lut=f).errors()[0].startswith('lut x.cube: ') and Look(lut=tmp_path / 'no.cube').errors() == ['missing lut no.cube']
def test_look_limits():
    for bad in ({'grain': 3.1}, {'grain': -1}, {'lut': 'sepia'}, {'lut': 'x.png'}):
        with pytest.raises(ValidationError):
            Look(**bad)
    for name in ('warm_film', 'cool_tech', 'mono'):
        assert isinstance(Look(lut=name).lut, str) and grade.built_in(name).shape == (33 ** 3, 3)
@needs_ffmpeg
def test_errors_of_the_clip_pass_through_the_lut(tmp_path):
    def broken():
        yield (0, np.zeros((48, 64, 3), np.uint8))
        raise RuntimeError('the clip is broken')
    with pytest.raises(RuntimeError, match='the clip is broken'):
        list(graded(Look(lut='mono'), broken(), 64, 48))
    _ = ((started := graded(Look(lut='mono'), ((i, np.zeros((48, 64, 3), np.uint8)) for i in range(10 ** 6)), 64, 48)), next(started), started.close())
def test_grain_repeats_by_seed_and_frame():
    f = np.full((H, W, 3), 128, np.uint8)
    a, b, c, d = (grade.grain(f, Look(grain=3, seed=s), i) for s, i in ((1, 5), (1, 5), (1, 6), (2, 5)))
    assert (a == b).all() and (a != c).any() and (a != d).any() and (a[..., 0] == a[..., 2]).all()
    big = grade.grain(np.full((1920, 1080, 3), 128, np.uint8), Look(grain=3), 0).astype(float)
    assert 2.6 < big.std() < 3.1 and abs(big.mean() - 128) < 0.05 and (a.astype(float).std() < 1.3)
@needs_ffmpeg
@pytest.mark.parametrize('width, height', [(1080, 1920), (1280, 720), (540, 960), (360, 640)])
def test_the_most_grain_does_not_hide_a_still_picture(width, height, make_video, tmp_path):
    _ = ((still := make_video(moving(1, width, height) * 30)), (out := (tmp_path / 'o.mp4')), assemble(tl([cut('a', 0, 29, still)], 30, width=width, height=height, look={'grain':
      3.0}), out), (size := (vqa_gate.SMALL if width < height else vqa_gate.SMALL[::-1])), (gray := np.stack(list(decode(out, *size, gray=True)))))
    assert vqa_gate.static_runs(gray, 24, 0.6) == [(0, 29)] and vqa_gate.detect_frozen_background(gray, 24) == [(0, 29)]
@pytest.fixture
def words(tmp_path):
    def make(text, end=1.9):
        return ((f := (tmp_path / 'words.json')), atomic_write_json(f, Words(timing_source='script_estimated', words=tuple(estimate_words(text, 's', 0.0, end))).model_dump(
          mode='json')), f)[-1]
    return make
def layers(t):
    return [CardLayer(part, t, FONT, w) for c in t.cards for part, w in captions(c, t.fps)]
@needs_font
@pytest.mark.parametrize("backing", ["outline", "box", "edge_band", "clean_shadow"])
@pytest.mark.parametrize(
    "width, height, text, area",
    [(W, H, "Jumpy fly word 每個字彈出來", {}), (362, 642, "奇偶寬度 odd widths", {}), (W, H, "貼邊文字彈跳 at the edge", {"top": 0, "bottom": 0, "left": 0, "right": 0})],
)
def test_the_tile_of_a_word_gives_the_pixels_of_the_whole_card(backing, width, height, text, area, words):
    t, (rng, sizes) = (tl([cut('a', 0, 47)], 48, width=width, height=height, safe_area=area, cards=[Card(mode='karaoke', words=words(text), first=0, last=47, size=0.11,
      backing=backing, word_motion='pop', second_line='第二行 second line', position='bottom')]), (np.random.default_rng(1), set()))
    for layer in layers(t):
        _ = (setattr(layer, 'alpha', 0.8), (odd := {(b[2] - b[0]) % 2 for b in (layer._extent(x, s) for x in layer._tokens for s in layer._fonts)}))
        assert odd == {0, 1}
        for i in range(layer.card.first, layer.card.last + 1):
            frame = rng.integers(0, 256, (height, width, 3), np.uint8)
            tile, whole = (frame.copy(), frame.copy())
            _ = (layer.draw(tile, i), (m := layer.mask_at(i)), whole.__setitem__(layer.crop, _over(whole[layer.crop], layer._mix(1.0, layer.crop, m.lit))))
            assert (tile == whole).all(), i
            _ = ((scale := (layer._popped[1] if layer._popped else 1.0)), sizes.add(scale), (full := Image.fromarray(layer._base.copy())), [ImageDraw.Draw(full).text(at,
              layer._tokens[k], font=layer._fonts[scale if k == m.lit else 1.0], fill=255, anchor='mm') for k, at in enumerate(layer._at)])
            assert (np.asarray(full, np.float32) / 255 == m.text).all(), i
            assert m.popped == (scale != 1.0)
            fresh = CardLayer(layer.card, t, FONT, layer.words)._zone(np.asarray(full))
            assert (fresh == m.zone).all()
    assert sizes == {1.0, *POP}
@needs_font
def test_a_popped_word_stays_in_its_room(words):
    _ = ((t := tl([cut('a', 0, 47)], 48, cards=[Card(preset='bold_pop', mode='karaoke', words=words('寬寬寬 WWW jjj 字字'), first=0, last=47, size=0.12)])), (card := t.cards[0]))
    assert (card.backing, card.word_motion, card.size) == ('outline', 'pop', 0.12) and 'preset' not in card.model_dump()
    for layer in layers(t):
        for k in range(len(layer.words)):
            _ = ((most := np.zeros((H, W), np.uint8)), layer._paste(most, (slice(0, H), slice(0, W)), k, max(POP)))
            (ys, xs), (y, x) = (np.nonzero(most), layer.spots[k])
            assert (y.start <= ys.min() and ys.max() < y.stop and (x.start <= xs.min()) and (xs.max() < x.stop)) and (not any(a[0].start < y.stop and y.start < a[0].stop and (a[
              1].start < x.stop) and (x.start < a[1].stop) for a in layer.spots[:k]))
        x0, y0, x1, y1 = layer.box
        assert all((a >= x0 and b >= y0 and (c <= x1) and (d <= y1) for a, b, c, d in layer.lines))
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize('backing', ['outline', 'box', 'edge_band', 'clean_shadow'])
def test_every_frame_of_a_pop_is_readable_after_encoding(backing, make_video, words, tmp_path):
    _ = ((bright := make_video([np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in moving(48, 540, 960)])), (card := Card(mode='karaoke', words=words(
      'Every word pops 每個字彈跳'), first=0, last=47, size=0.1, backing=backing, word_motion='pop', second_line='第二行也要清楚')))
    t, out = (tl([cut('a', 0, 47, bright)], 48, width=540, height=960, look={'grain': 2.0}, cards=[card]), tmp_path / 'o.mp4')
    assert assemble(t, out, FONT)['cards'][0]['contrast'] >= 5.2
    got = text_contrast(out, t, FONT)
    assert got['karaoke_pop'] >= 4.5 and got['karaoke_highlight'] >= 4.5 and (got['bottom'] >= 4.5), got
@needs_font
def test_a_thin_outline_also_needs_contrast_to_the_picture():
    def layer(size):
        return CardLayer(Card(text='細字', first=0, last=0, size=size, backing='outline'), tl([cut('a', 0, 0)], 1), FONT)
    (white, dark), (thin, thick) = ((np.full((H, W, 3), 255, np.uint8), np.zeros((H, W, 3), np.uint8)), (layer(0.05), layer(0.15)))
    assert (thin.thin and (not thick.thin)) and (thick.solve([white]) > 15 and thick.alpha == 1.0 and (thin.solve([dark]) > 15))
    with pytest.raises(ValueError, match='too thin to stand alone'):
        thin.solve([white])
def test_caption_fields_that_do_not_fit_are_refused():
    for bad in ({'text': 'x', 'word_motion': 'pop'}, {'text': 'x', 'second_line': 'y'}, {'text': 'x', 'preset': 'somebody'}):
        with pytest.raises(ValidationError):
            Card(first=0, last=1, **bad)
@needs_font
def test_pop_costs_at_most_twice_the_time(words):
    _ = ((f := words('Every single word pops up. 每個字都會彈出來。', 3.9)), (frames := ([x.copy() for x in moving(1, 1080, 1920)] * 96)), (took := {}))
    for motion in ('none', 'pop'):
        _ = ((t := tl([cut('a', 0, 95)], 96, width=1080, height=1920, cards=[Card(mode='karaoke', words=f, first=0, last=95, size=0.085, backing='outline', word_motion=motion)])),
          (rounds := []))
        for _ in range(3):
            begin = time.process_time()
            for layer in layers(t):
                _ = (layer.solve(frames[layer.card.first:layer.card.last + 1]), [layer.draw(frames[i], i) for i in range(layer.card.first, layer.card.last + 1)])
            rounds.append(time.process_time() - begin)
        took[motion] = min(rounds)
    assert took['pop'] <= 2 * took['none'], took
def strobe(hold, low=(20, 20, 20), high=(230, 230, 230), part=1.0):
    out = []
    for i in range(36):
        f = np.full((H, W, 3), 120, np.uint8)
        f[:round(H * part)] = high if i // hold % 2 else low
        out.append(f)
    return out
@needs_ffmpeg
@pytest.mark.parametrize(
    "frames, fails",
    [
        (strobe(1), True),
        (strobe(3), True),
        (strobe(4), False),
        (strobe(2, (0, 0, 60), (0, 0, 230)), True),
        (strobe(2, part=0.2), True),
        (strobe(2, part=0.04), False),
        (moving(36, W, H), False),
        (strobe(2, (120, 120, 120), (135, 135, 135)), False),
    ],
    ids=["12", "4", "3", "red", "fifth", "small", "texture", "faint"],
)
def test_flash_limit(frames, fails, make_video):
    r = vqa_gate.run_gate(make_video(frames), vqa_gate.Thresholds(width=W, height=H))
    assert any('FLASH_LIMIT' in x for x in r['fails']) is fails is (r['flash']['most_in_one_second'] > 3)
def test_a_light_that_wanders_is_not_a_flash():
    yy, xx = np.mgrid[0:320, 0:180]
    _ = ((film := [np.repeat((230 * np.exp(-((xx - 90 - 60 * np.sin(i)) ** 2 + (yy - 160 - 110 * np.cos(i * 0.7)) ** 2) / 300))[..., None], 3, 2).astype(np.uint8) for i in range(
      48)]), (light := np.stack([flash_gate.tiles(f)[0] for f in film])))
    assert flash_gate.flashes(flash_gate.turns(light, 0.1, lambda i, dark: dark < 0.8), 24).max() <= 3
@needs_ffmpeg
def test_no_gate_reads_a_transition_as_a_strobe(make_video, tmp_path):
    _ = ((clips := [make_video(moving(24, W, H, start=30 * i)) for i in range(3)]), (t := tl([cut(str(i), 12 * i, 12 * i + 11, c, transition={'kind': 'flash', 'frames': 6} if
      i else None) for i, c in enumerate(clips)], 36)), assemble(t, tmp_path / 'o.mp4'))
    assert flash_gate.run_gate(tmp_path / 'o.mp4')['fails'] == []
    _motion_run([_motion_tool('ffmpeg'), '-v', 'error', '-i', str(tmp_path / 'o.mp4'), '-f', 'null', '-'])
CODE = ('\nfrom reelforge.audio.tts import SilentStubTTSProvider\nfrom reelforge.backends.pro'
  'cedural import ProceduralBackend\nfrom reelforge.backends.registry import Backend, k' 'nown\nfrom reelforge.publish import Meta\nfrom reelforge.publish.platforms import Bi'
  'libili\nknown("procedural")  # using ReelForge while it loads the plugin is fine\ncl' 'ass Render(ProceduralBackend):\n    name = "my-render"\nRENDER = Backend("", Render,'
  ' "local CPU", "nothing", free=True, commercial_use="allowed")\nclass Voice(SilentStu' 'bTTSProvider):\n    name = "my-voice"\nclass Post(Bilibili):\n    name = title = "my'
  '-post"\nclass Half(ProceduralBackend.__mro__[1]):\n    name = "half"\nHALF = Backend' '("", Half, "cloud", "nothing")\nimport shutil\nfrom pathlib import Path\nfrom reelfo'
  'rge.backends.base import BackendError\nfrom reelforge.export.base import Exporter\nf' 'rom reelforge.sources.base import Download, MediaSource\nclass Clips(MediaSource):\n'
  '    """ref: USE, a space, and the file to deliver."""\n    name = "my-clips"\n    ca' 'lls = 0\n    def fetch(self, ref, folder):\n        Clips.calls += 1\n        use, f'
  'ile = ref.split(" ", 1)\n        if use == "down":\n            raise BackendError("' 'the site is down")\n        if use == "crash":\n            raise RuntimeError("s3cr'
  'et")\n        if use == "outside":\n            return Download(path=file)\n        ' 'return Download(path=shutil.copy(file, folder / "clip.mp4"), commercial_use=use, lic'
  'ense_id="CC-BY-4.0", creator="Maker", source_url="https://example.com/v")\nclass Tex' 't(Exporter):\n    name = "my-text"\n    def write(self, edit, folder):\n        (fol'
  'der / "cuts.txt").write_text("\\n".join(f"{s.id} {s.first} {s.trim} {s.frames} {s.me' 'dia.url}" for s in edit.shots), encoding="utf-8")\n        return "cuts.txt"\n    de'
  'f lost(self, edit):\n        return [{"feature": "tracks", "detail": str(len(edit.st' 'ems))}]\n')
@pytest.fixture
def install(tmp_path, monkeypatch):
    _ = ((tables := [(t, dict(t)) for t in (BACKENDS, PROVIDERS, _plugins_PLATFORMS, SOURCES, EXPORTERS)]), monkeypatch.setattr(plugins, '_found', None),
      monkeypatch.syspath_prepend(str(tmp_path)), (tmp_path / 'fc_test_plugin.py').write_text(CODE, encoding='utf-8'), (tmp_path / 'fc_test_broken.py').write_text(
      "raise SystemExit('s3cret')", encoding='utf-8'))
    def make(package, points):
        _ = ((d := (tmp_path / f'{package}-0.1.dist-info')), d.mkdir(), (d / 'METADATA').write_text(f'Metadata-Version: 2.1\nName: {package}\nVersion: 0.1\n', encoding='utf-8'), (
          d / 'entry_points.txt').write_text(points, encoding='utf-8'))
    yield make
    for table, before in tables:
        _ = (table.clear(), table.update(before))
_plugins_GOOD = ('[reelforge.backends]\nmy-render = fc_test_plugin:RENDER\n[reelforge.tts]\nmy-voice ='
  ' fc_test_plugin:Voice\n[reelforge.publishers]\nmy-post = fc_test_plugin:Post\n[reelf' 'orge.sources]\nmy-clips = fc_test_plugin:Clips\n[reelforge.exporters]\nmy-text = fc_'
  'test_plugin:Text\n')
def test_plugins_of_all_five_groups_work(install, tmp_path, capsys):
    install('good', _plugins_GOOD)
    assert (known('my-render') == 'my-render' and backend('my-render', tmp_path).name == 'my-render') and (_plugins_provider(Segment(id='a', shot_id='a', text='hi',
      provider='my-voice')).name == 'my-voice' and pick('my-post') == ['my-post'] and ('my-post' in pick('all'))) and (cli.main(['backends']) == 0 and 'my-render' in json.loads(
      capsys.readouterr().out))
    _ = (cli.main(['doctor']), (text := capsys.readouterr().out))
    assert (all(f'plugin {x}' in text for x in ('my-render', 'my-voice', 'my-post', 'my-clips', 'my-text')) and 'reelforge.tts from good 0.1' in text) and (
      'reelforge.sources from good 0.1; its licence claims count as unknown' in text and 'reelforge.exporters from good 0.1' in text) and (set(SOURCES) == {'my-clips'} and set(
      EXPORTERS) == {'otio', 'fcpxml', 'opencut', 'remotion', 'my-text'})
def test_taken_names_and_broken_plugins_are_reported_and_left_out(install, capsys):
    _ = ((before := dict(BACKENDS)), install('one', '[reelforge.backends]\nprocedural = fc_test_plugin:RENDER\nauto = fc_test_plugin:REND'
      'ER\ntwice = fc_test_plugin:RENDER\nother-name = fc_test_plugin:RENDER\nhalf = fc_tes' 't_plugin:HALF\nbroken = fc_test_broken:X\ngone = fc_test_nowhere:X\nwrong = fc_test_'
      'plugin:Voice\n[reelforge.publishers]\nall = fc_test_plugin:Post\n[reelforge.sources]' '\npexels = fc_test_plugin:Clips\nno-source = fc_test_plugin:Text\n[reelforge.exporte'
      'rs]\notio = fc_test_plugin:Text\n'), install('two', '[reelforge.backends]\ntwice = fc_test_plugin:RENDER\n'), (got := {(p.name, p.package): p for p in plugins.load()}))
    assert (BACKENDS == before and len(got) == 13 and (SOURCES == {}) and (not [p for p in got.values() if p.status == 'ok'])) and ({k for (k, _), p in got.items() if p.status ==
      'conflict'} == {'procedural', 'auto', 'twice', 'all', 'pexels', 'otio'} and ('twice', 'two 0.1') in got)
    why = {k: p.detail for (k, _), p in got.items()}
    assert ("calls itself 'my-render'" in why['other-name'] and 'does not implement plan, submit' in why['half'] and ('Backend' in why['wrong'])) and why[
      'no-source'] == 'has no MediaSource class' and (why['broken'] == 'does not load: SystemExit' and 'ModuleNotFoundError' in why['gone'])
    rows = {r['check']: r for r in doctor.plugin_list()}
    assert rows['plugin broken']['status'] == 'warning' and 's3cret' not in json.dumps(rows)
    with pytest.raises(ValueError, match='unknown engine twice'):
        known('twice')
def test_no_plugins_is_normal(monkeypatch):
    monkeypatch.setattr(plugins, '_found', [])
    assert doctor.plugin_list()[0]['detail'] == 'none installed'
def test_doctor_shows_planner_and_stock_settings_without_values(monkeypatch):
    _ = (monkeypatch.setenv('PEXELS_API_KEY', 's3cret'), monkeypatch.setenv('REELFORGE_LLM_BASE_URL', 'https://private.example.com/v1'), (rows := {r['check']: r for r in
      doctor.keys()}))
    assert (rows['stock pexels']['status'] == 'ok' and rows['stock pixabay']['status'] == 'info') and 'REELFORGE_LLM_BASE_URL set, REELFORGE_LLM_MODEL not set' in rows[
      'planner llm']['detail'] and ('s3cret' not in json.dumps(rows) and 'private' not in json.dumps(rows))
def test_fetch_in_a_brief(install):
    shot = {'picture': 'p', 'cause': 'c', 'seconds': 1, 'fetch': {'plugin': 'my-clips', 'ref': 'allowed a.mp4'}}
    with pytest.raises(ValidationError, match='unknown source plugin my-clips; installed: none'):
        brief(shots=[shot])
    _ = (setattr(plugins, '_found', None), install('good', _plugins_GOOD))
    assert json.loads(brief(shots=[shot]).model_dump_json())['shots'][0]['fetch']['plugin'] == 'my-clips' and '"fetch"' not in brief().model_dump_json()
    for bad in ({'source': 'a.mp4'}, {'stock_query': 'sea'}, {'engine': 'procedural'}):
        with pytest.raises(ValidationError, match='do not apply'):
            brief(shots=[{**shot, **bad}])
    for ref in ('--exec=calc', '-', '', ' x', 'a\nb', 'a\x00b'):
        with pytest.raises(ValidationError):
            Fetch(plugin='my-clips', ref=ref)
@needs_ffmpeg
@pytest.mark.parametrize('claim, recorded', [('allowed', 'unknown'), ('unknown', 'unknown'), ('forbidden', 'forbidden')])
def test_a_source_plugin_never_clears_a_clip(install, make_video, claim, recorded):
    _ = (install('good', _plugins_GOOD), plugins.load(), (clip := make_video(moving(10, 64, 64))), (want := Fetch(plugin='my-clips', ref=f'{claim} {clip}', in_s=0.2)), (
      c := fetch(want)))
    assert (c.rights['commercial_use'] == recorded and c.rights['license_id'] == 'CC-BY-4.0' and (c.rights['creator'] == 'Maker') and (c.source.in_s == 0.2) and (c.provider ==
      'my-clips')) and ('reported commercial use "allowed"' in c.caveat) == (claim == 'allowed')
    n = SOURCES['my-clips'].calls
    assert fetch(want) == c and SOURCES['my-clips'].calls == n
    c.source.path.write_bytes(b'damaged')
    assert sha256_file(fetch(want).source.path) == sha256_file(clip) and SOURCES['my-clips'].calls == n + 1
@needs_ffmpeg
def test_a_source_plugin_that_fails_is_explained(install, tmp_path, make_video):
    _ = (install('good', _plugins_GOOD), plugins.load(), (junk := (tmp_path / 'junk.mp4')), junk.write_bytes(b'x'))
    for ref, why in (('down x', 'my-clips: the site is down'), ('crash x', 'my-clips: failed with RuntimeError'), (f'outside {make_video(moving(5, 64, 64))}', 'into its folder'),
      (f'allowed {junk}', 'cannot be decoded'), (f'free {junk}', 'failed with ValidationError')):
        with pytest.raises(SourceError, match=why) as e:
            fetch(Fetch(plugin='my-clips', ref=ref))
        assert 's3cret' not in str(e.value)
    _ = ((shot := {'picture': 'p', 'cause': 'c', 'seconds': 1, 'fetch': {'plugin': 'my-clips', 'ref': 'down x'}}), (r := Autopilot(brief(shots=[shot]), tmp_path / 'o').run()))
    assert (r['error_code'], r['stages'][-1]['name'], r['stages'][-1]['detail']) == ('SOURCE_UNAVAILABLE', 'routing', 'my-clips: the site is down')
@needs_ffmpeg
@needs_font
def test_only_the_brief_can_clear_a_fetched_clip_and_nothing_lifts_forbidden(install, tmp_path, make_video):
    _ = (install('good', _plugins_GOOD), (clip := shutil.copy(make_video(moving(40, 540, 960)), tmp_path / 'c.mp4')), (fx := {'picture': 'p', 'cause': 'c', 'seconds': 1, 'params':
      {'effect': 'ribbons'}}))
    def run(claim, **more):
        return ((b := brief(shots=[{'picture': 'p', 'cause': 'c', 'seconds': 1.5, 'fetch': {'plugin': 'my-clips', 'ref': f'{claim} {clip}'}}, fx], **more)), (r := Autopilot(b,
          tmp_path / 'o').run()), (record := {a['asset_id']: a for a in json.loads((tmp_path / 'o/provenance.json').read_text(encoding='utf-8'))['assets']}), (r['error_code'],
          record['shot-02']['commercial_use'], record['film-A']['commercial_use'], record['shot-02'], r))[-1]
    mine, (code, clip_use, film_use, asset, r) = ({'assets': [{'asset_id': 'shot-02', 'commercial_use': 'allowed', 'attribution': 'by me'}]}, run('allowed'))
    assert ((code, clip_use, film_use) == ('RIGHTS_BLOCKED', 'unknown', 'unknown') and 'shot-02: commercial use unknown' in r['stages'][-1]['detail']) and (asset['provider'] ==
      'my-clips' and asset['origin'] == 'provided' and ('counts as unknown' in asset['caveat'])) and (run('allowed', assets=[{'asset_id': 'shot-02', 'license_id': 'MIT'}])[:3] ==
      ('RIGHTS_BLOCKED', 'unknown', 'unknown'))
    code, clip_use, film_use, asset, r = run('allowed', **mine)
    assert ((code, clip_use, film_use, r['status']) == ('', 'allowed', 'allowed', 'HOLD') and asset['attribution'] == 'by me' and (asset['creator'] == 'Maker')) and run(
      'forbidden', **mine)[:3] == ('RIGHTS_BLOCKED', 'forbidden', 'forbidden') and (run('unknown', assets=[{'asset_id': 'shot-02', 'commercial_use': 'forbidden'}])[:3] == (
      'RIGHTS_BLOCKED', 'forbidden', 'forbidden'))
@needs_ffmpeg
def test_an_exporter_plugin_is_called_by_name(install, tmp_path, make_video, capsys):
    _ = (install('good', _plugins_GOOD), (clip := make_video(moving(20, 64, 36))), (tl := (tmp_path / 't.json')), tl.write_text(json.dumps({'width': 64, 'height': 36,
      'total_frames': 10, 'cuts': [{'id': 'a', 'first': 0, 'last': 9, 'source': str(clip), 'trim': 4}]}), encoding='utf-8'))
    assert cli.main(['export', str(tl), '--out', str(tmp_path / 'e'), '--to', 'my-text,otio']) == 0
    r = json.loads(capsys.readouterr().out)
    assert (r['files'] == {'my-text': 'cuts.txt', 'otio': 't.otio'} and {'formats': 'my-text', 'feature': 'tracks', 'detail': '0'} in r['lost']) and (
      tmp_path / 'e/cuts.txt').read_text(encoding='utf-8').startswith('a 0 4 10 media/')
_render_regression_MUSIC = 'aevalsrc=0.2*sin(2*PI*(200+90*t)*t):s=48000'
@pytest.fixture(scope='module')
def supported(tmp_path_factory):
    out = tmp_path_factory.mktemp('options') / 'x.mp4'
    try:
        _ = (_render_regression_run([_render_regression_tool('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i', 'color=s=16x16:d=0.2', '-fps_mode:v', 'passthrough', str(out)]),
          _render_regression_run([_render_regression_tool('ffmpeg'), '-v', 'error', '-i', str(out), '-fps_mode:v', 'passthrough', '-enc_time_base:v', 'demux', '-f', 'framehash',
          '-']))
    except RuntimeError as e:
        pytest.skip(f'this FFmpeg lacks an option the comparison needs: {e}')
@pytest.fixture(scope='module')
def _render_regression_film(make_video):
    return make_video(moving(24, 180, 320), audio=_render_regression_MUSIC)
def altered(_render_regression_film, tmp_path, *options):
    return ((out := (tmp_path / 'altered.mp4')), _render_regression_run([_render_regression_tool('ffmpeg'), '-v', 'error', '-y', '-i', str(_render_regression_film), *options, str(
      out)]), out)[-1]
@needs_ffmpeg
def test_another_title_is_no_difference(supported, _render_regression_film, tmp_path):
    assert differences(_render_regression_film, _render_regression_film) == differences(_render_regression_film, altered(_render_regression_film, tmp_path, '-c', 'copy',
      '-metadata', 'title=x')) == []
@needs_ffmpeg
@pytest.mark.parametrize('options, what', [(('-vf', 'eq=brightness=0.02', '-c:v', 'libx264', '-qp', '0', '-c:a', 'copy'), 'picture'), (('-vf',
  "eq=brightness=0.012:enable='mod(n,2)'", '-c:v', 'libx264', '-qp', '0', '-c:a', 'copy'), 'picture'), (('-c:v', 'copy', '-af', 'volume=0.98', '-c:a', 'aac'), 'sound'), (('-c:v',
  'copy', '-af', 'adelay=42', '-c:a', 'aac', '-t', '1'), 'sound'), (('-c:v', 'copy', '-an'), 'sound'), (('-c', 'copy', '-t', '0.5'), 'picture')])
def test_degraded_films_differ(supported, _render_regression_film, tmp_path, options, what):
    assert any(x.startswith(what) for x in differences(_render_regression_film, altered(_render_regression_film, tmp_path, *options)))
@needs_ffmpeg
def test_one_frame_shown_at_another_time_differs(supported, _render_regression_film, tmp_path):
    def lossless(name, shift):
        return ((out := (tmp_path / name)), _render_regression_run([_render_regression_tool('ffmpeg'), '-v', 'error', '-i', str(_render_regression_film), '-vf',
          f'settb=1/24000,setpts=N*1000+{shift}*eq(N\\,5)', '-fps_mode:v', 'passthrough', '-enc_time_base:v', '1/24000', '-c:v', 'libx264', '-qp', '0', '-bf', '0',
          '-video_track_timescale', '24000', '-c:a', 'copy', str(out)]), out)[-1]
    even, odd = (lossless('even.mp4', 0), lossless('odd.mp4', 300))
    found = differences(even, odd)
    assert len(found) == 1 and found[0].startswith('picture: ') and found[0].endswith(('frame 4', 'frame 5'))
@pytest.fixture(scope='module')
def tree(tmp_path_factory):
    return ((root := tmp_path_factory.mktemp('程式 tree')), shutil.copytree(ROOT / 'reelforge', root / 'reelforge', ignore=shutil.ignore_patterns('__pycache__')), [
      _render_regression_run(['git', '-C', str(root), '-c', 'core.autocrlf=false', *args]) for args in (['init', '-q'], ['add', '-A'], ['-c', 'user.name=t', '-c',
      'user.email=t@example.com', '-c', 'commit.gpgsign=false', 'commit', '-q', '-m', 'x'])], root)[-1]
@needs_ffmpeg
@pytest.mark.parametrize('file, old, new, code, said, unsaid', [(None, '', '', 0, 'identical', 'differ'), ('backends/procedural.py', 'soft += 0.55 *', 'soft += 0.56 *', 1,
  'picture:', 'sound:'), ('post/audio_master.py', 'pad *= 0.10 *', 'pad *= 0.101 *', 1, 'sound:', 'picture:'), ('post/audio_master.py', 'pad *= 0.10 *', 'pad *= oops *', 2,
  'no film from the files as they are now', 'differ')])
def test_old_code_against_new_code(supported, tree, monkeypatch, capsys, file, old, new, code, said, unsaid):
    monkeypatch.setattr(render_regression, 'ROOT', tree)
    if file:
        _ = ((path := (tree / 'reelforge' / file)), (before := path.read_bytes()))
        assert before.count(old.encode()) == 1
        path.write_bytes(before.replace(old.encode(), new.encode()))
    try:
        assert _render_regression_main(['--base', 'HEAD']) == code, capsys.readouterr()
    finally:
        _ = path.write_bytes(before) if file else None
    out = ''.join(capsys.readouterr())
    assert said in out and unsaid not in out.replace('brightness', '')
@needs_ffmpeg
def test_an_unknown_base_is_not_called_identical(supported, tree, monkeypatch, capsys, _render_regression_film):
    _ = (monkeypatch.setattr(render_regression, 'ROOT', tree), monkeypatch.setattr(render_regression, 'render', lambda *a: _render_regression_film))
    assert _render_regression_main(['--base', 'no-such-commit']) == 2 and 'no film from no-such-commit' in capsys.readouterr().err
SERIES = {'title': '巷口的杯子', 'characters': [{'id': 'C1', 'name': '小晴', 'look': 'short black hair, grey linen shirt'}], 'products': [{'id': 'cup', 'name': '霧面陶杯',
  'approved_text': ['霧面陶杯']}], 'scenes': {'kitchen': 'wooden table, window on the left'}, 'episodes': [{'id': 'E1', 'title': '早晨', 'total_frames': 192, 'shots': [{'id':
  'S1', 'first': 0, 'last': 71, 'backend': 'flow', 'scene': 'kitchen', 'picture': 'Steam curls up from a cup', 'cause': 'hot water meets cool air'}, {'id': 'S2', 'first': 72,
  'last': 131, 'backend': 'flow', 'scene': 'kitchen', 'picture': 'She turns to the window', 'cause': 'a bird lands outside', 'characters': ['C1'], 'dialogue': [{'character': 'C1',
  'text': '今天會放晴吧'}]}, {'id': 'S3', 'first': 132, 'last': 191, 'backend': 'threejs', 'scene': 'kitchen', 'picture': 'The cup turns', 'cause': 'turntable', 'product': 'cup',
  'card': '霧面陶杯'}]}]}
def edited(fn):
    return ((d := copy.deepcopy(SERIES)), fn(d['episodes'][0], d), d)[-1]
def test_valid_series_and_prompt():
    s = SeriesBible(**SERIES)
    assert check_series(s, ev.load_suite()) == []
    p = s.prompt('E1', 'S2')
    assert 'grey linen shirt' in p and 'window on the left' in p and ('bird lands' in p)
@pytest.mark.parametrize(
    "fn, msg",
    [
        (lambda e, d: e["shots"][1].update(first=73), "expected 72"),
        (lambda e, d: e["shots"][1].update(first=71), "expected 72"),
        (lambda e, d: e.update(total_frames=193), "declares 193"),
        (lambda e, d: e["shots"][2].update(id="S1"), "duplicate shot"),
        (lambda e, d: e["shots"][0].update(cause=""), "at least 1"),
        (lambda e, d: e["shots"][0].update(scene="roof"), "unknown scene"),
        (lambda e, d: e["shots"][0].update(characters=["C9"]), "unknown characters"),
        (lambda e, d: e["shots"][2].update(product="mug"), "unknown product"),
        (lambda e, d: e["shots"][1].update(characters=[]), "on-screen speakers"),
        (lambda e, d: d["episodes"].append(e), "duplicate episode"),
        (lambda e, d: e.update(mood="x"), "Extra inputs"),
        (lambda e, d: e["shots"][0].update(backend="magic"), "unknown engine magic"),
    ],
)
def test_structure_errors(fn, msg):
    with pytest.raises(ValidationError, match=msg):
        SeriesBible(**edited(fn))
def test_pluggable_limits_and_copy_rules(tmp_path):
    _ = ((f := (tmp_path / '品牌.yaml')), f.write_text(yaml.safe_dump({'limits': {'min_shot_frames': 61, 'frame_grid': 24, 'max_product_share': 0.2, 'first_product_by_s': 2},
      'rules': [{'id': 'NO_WEATHER', 'type': 'forbid_regex', 'value': '放晴'}]}), encoding='utf-8'), (d := edited(lambda e, _: e['shots'][2].update(card='最棒的杯子'))), (got := {
      x.rule for x in check_series(SeriesBible(**d), ev.load_suite(f))}))
    assert got == {'MIN_SHOT', 'FRAME_GRID', 'PRODUCT_SHARE', 'FIRST_PRODUCT', 'NO_WEATHER', 'CARD_TEXT'}
def test_default_suite_blocks_every_attack():
    r = ev.run(ev.load_suite())
    assert r['counts']['FAIL'] == 0, [x for x in r['rows'] if x['status'] == 'FAIL']
    assert r['counts']['PASS'] >= 40 and r['counts']['KNOWN_GAP'] >= 1
@pytest.mark.parametrize(
    "bad",
    [
        {"rules": []},
        {"rules": [{"id": "A", "type": "forbid", "value": "x"}]},
        {"rules": [{"id": "A", "type": "forbid_regex", "value": "("}]},
        {"rules": [{"id": "A", "type": "forbid_regex", "value": "x*"}]},
        {"rules": [{"id": "A", "type": "max_length", "value": "9"}]},
        {"rules": [{"id": "A", "type": "forbid_regex", "value": "x", "vaule": 1}]},
        {"rules": [{"id": "A", "type": "forbid_regex", "value": "x"}] * 2},
        {"rules": [{"id": "A", "type": "forbid_regex", "value": "x"}], "mutations": ["nope"]},
        {"rules": [{"id": "A", "type": "forbid_regex", "value": "x"}], "cases": [{"id": "c", "text": "x", "expect": "block", "rule": "B"}]},
    ],
)
def test_broken_suite_is_refused(tmp_path, bad):
    _ = ((f := (tmp_path / 's.yaml')), f.write_text(yaml.safe_dump(bad), encoding='utf-8'))
    with pytest.raises((ValidationError, Exception)) as e:
        ev.load_suite(f)
    assert type(e.value).__name__ in ('ValidationError', 'PatternError', 'error')
def test_rule_types_and_exit_codes(capsys, tmp_path):
    s = ev.Suite(rules=[{'id': 'NAME', 'type': 'require_regex', 'value': '陶杯'}, {'id': 'LEN', 'type': 'max_length', 'value': 5}])
    assert (set(s.findings('一二三四五六')) == {'NAME', 'LEN'} and s.findings('陶 杯') == {}) and (ev.main(['--text', '保證獲利']) == 1 and ev.main(['--text', '陶瓷杯']) ==
      0) and (ev.main(['--text', '最後3組']) == 0 and 'FALSE_URGENCY' in capsys.readouterr().out) and (ev.main([]) == 0)
    _ = ((f := (tmp_path / 's.yaml')), f.write_text(yaml.safe_dump({'rules': [{'id': 'A', 'type': 'forbid_regex', 'value': 'x'}], 'cases': [{'id': 'c', 'text': 'y', 'expect':
      'block'}]}), encoding='utf-8'))
    assert ev.main([str(f)]) == 1
OLD_TIMELINE, OLD_JOB = ('{"width":360,"height":640,"fps":24,"total_frames":20,"cuts":[{"id":"a","first":0,"la'
  'st":19,"source":"a.mp4","trim":3,"sha256":null}],\n"cards":[{"text":"x","first":1,"l' 'ast":9,"position":"top","size":0.06,"color":"#FFFFFF"}],"safe_area":{"top":0.12,"bot'
  'tom":0.2,"left":0.08,"right":0.12},"audio":"mix.wav"}', '{"id":"waves-01","project":"demo","kind":"video","prompt":"Waves","negative_prompt":'
  '"","frames":null,"edit_from":null,"edit_from_sha256":null,"width":480,"height":832,' '\n"fps":16,"num_frames":81,"seed":0,"params":{"engine":"wan","offload":"model"}}')
def test_v1_0_1_files_are_readable():
    t = Timeline.model_validate_json(OLD_TIMELINE)
    assert (t.schema_version, t.cuts[0].camera, t.audio_loop, t.cards[0].backing, t.sync_evidence) == (1, 'moving', False, 'box',
      'measured') and _schema_versions_JobSpec.model_validate_json(OLD_JOB).num_frames == 81
    old = json.loads(OLD_JOB)
    assert json.loads(_schema_versions_JobSpec.model_validate_json(OLD_JOB).model_dump_json()) == old
@pytest.mark.parametrize('cls, data', [(Timeline, json.loads(OLD_TIMELINE)), (Brief, json.loads(DEMO.read_bytes())), (Provenance, {}), (Book, {}), (Report, {'brief': 'b',
  'status': 'HOLD', 'variants': 'A', 'took_s': 1, 'stages': [], 'forecast': {}})])
def test_a_newer_schema_is_refused_by_name(cls, data):
    assert cls.model_validate(data).model_dump()['schema_version'] == cls.SUPPORTED == 1
    with pytest.raises(ValidationError, match=f'schema_version 2 of this {cls.__name__} is newer than 1'):
        cls.model_validate({**data, 'schema_version': 2, 'a_field_of_the_future': 1})
    with pytest.raises(ValidationError):
        cls.model_validate({**data, 'schema_version': 0})
def test_source_ref_takes_a_path_or_a_record(tmp_path):
    _ = ((f := (tmp_path / 'a.mp4')), f.write_bytes(b'x'))
    assert (SourceRef.model_validate(str(f)) == SourceRef(path=f) and SourceRef(path=f, sha256=sha256_file(f)).errors() == []) and (SourceRef(path=f, sha256='0' * 64).errors() ==
      ['hash mismatch a.mp4'] and SourceRef(path=tmp_path / 'b').errors() == ['missing b'])
def test_provenance_is_checked_and_follows_parents():
    def asset(i, use='allowed', role='clip', parents=()):
        return {'asset_id': i, 'sha256': i[0] * 64, 'role': role, 'origin': 'provided', 'commercial_use': use, 'parents': parents}
    p = Provenance(assets=[asset('a-key', 'forbidden', 'keyframe'), asset('b-clip', parents=['a-key']), asset('c-other', 'unknown'), asset('f-film', role='film', parents=[
      'b-clip'])])
    assert p.problems('f' * 64) == ['a-key: commercial use forbidden'] and p.problems('0' * 64) == ['this film is not listed in provenance.json']
    for bad in ([asset('a'), asset('a')], [asset('a', parents=['b'])], [{**asset('a'), 'commercial_use': 'maybe'}]):
        with pytest.raises(ValidationError):
            Provenance(assets=bad)
V1_3 = {k: set(v.split()) for k, v in {'Brief': 'assets audio audio_loop budget_credits fps height hooks id intended_use meta platfor'
  'ms scene schema_version seed shots suite voiceover width', 'Meta': 'chapters cover_s description language localizations made_for_kids made_with_ai mode '
  'overrides own_brand paid_partnership postiz privacy tags title', 'LocalText': 'description tags title', 'Chapter': 'at_s text', 'PostizTarget': 'channels schedule_at',
  'PostizChannel': 'id settings type', 'BriefShot': 'camera card card_motion card_position card_style cause end engine enter estimate_s i'
  'd job kind params picture seconds source start stock_query', 'SourceRef': 'asset_id in_s path sha256', 'Rights':
  'asset_id attribution commercial_use creator license_id license_url source_url', 'Voiceover': 'align asr_model captions ducking segments', 'Segment':
  'audio_path end_s id provider shot_id speed start_s text voice', 'Ducking': 'attack_ms bed_db ratio release_ms threshold_db', 'Captions':
  'backing color highlight_color position size', 'Timeline': 'audio audio_loop cards cuts fps height safe_area schema_version sync_evidence total_' 'frames width', 'Cut':
  'camera enter first id last sha256 source trim', 'Card': 'backing color first highlight_color last mode motion motion_frames position size tex' 't words', 'SafeArea':
  'bottom left right top', 'Provenance': 'assets brief_id intended_use schema_version', 'Asset':
  'asset_id attribution caveat commercial_use creator license_id license_url model orig' 'in parents provider retrieved_at role sha256 source_url workflow_sha256', 'JobSpec':
  'edit_from edit_from_sha256 fps frames height id kind negative_prompt num_frames para' 'ms project prompt seed width', 'StartEndFrameSpec': 'end end_sha256 start start_sha256'}
  .items()}
def unknown_to_v1_3(m) -> set[str]:
    out, written = (set(), m.model_dump(mode='json'))
    if type(m).__name__ in V1_3:
        out |= {f'{type(m).__name__}.{k}' for k in set(written) - V1_3[type(m).__name__]}
    for v in (getattr(m, k) for k in type(m).model_fields):
        for x in v if isinstance(v, tuple) else (v,):
            out |= unknown_to_v1_3(x) if isinstance(x, BaseModel) else set()
    return out
def test_files_without_the_new_fields_can_be_read_by_v1_3():
    _ = ((voice := {'segments': [{'id': 'a', 'shot_id': 'hook-a', 'text': 'x', 'provider': 'silent'}]}), (b := Brief.model_validate(json.loads(DEMO.read_bytes()) | {'voiceover':
      voice})), (asset := {'asset_id': 'a', 'sha256': 'a' * 64, 'role': 'clip', 'origin': 'provided', 'caveat': 'kept'}), (t := Timeline.model_validate(json.loads(OLD_TIMELINE))),
      (karaoke := Card(mode='karaoke', words='w.json', first=0, last=3)), (p := Provenance(assets=[asset])))
    for m in (b, t, p, karaoke, _schema_versions_JobSpec.model_validate_json(OLD_JOB)):
        assert unknown_to_v1_3(m) == set() and type(m).model_validate_json(m.model_dump_json()) == m
    assert p.model_dump()['assets'][0]['caveat'] == 'kept'
    _ = ((new := t.model_copy(update={'look': Look(grain=1), 'cuts': (t.cuts[0].model_copy(update={'transition': Transition(kind='zoom')}),)})), (loud := Card(preset='bold_pop',
      mode='karaoke', words='w.json', first=0, last=3, second_line='y')))
    assert (unknown_to_v1_3(new) == {'Timeline.look', 'Cut.transition'} and unknown_to_v1_3(loud) == {'Card.word_motion', 'Card.second_line'}) and Provenance(assets=[asset | {
      'motion_evidence': 'synthetic'}]).model_dump()['assets'][0]['motion_evidence'] == 'synthetic'
@pytest.mark.parametrize('cls', [_schema_versions_JobSpec, Cut, Card, Timeline, Brief, BriefShot, Voiceover, Captions, Segment, Asset])
def test_new_fields_have_a_plain_default(cls):
    assert (issubclass(cls, Quiet) and cls.NEW <= set(cls.model_fields)) and all(cls.model_fields[k].default_factory is None and (not cls.model_fields[k].is_required()) for k in
      cls.NEW)
def test_cache_keys_of_v1_3_are_unchanged():
    jobs = (_schema_versions_JobSpec(id='a', project='p', kind='fx', params={'effect': 'nebula'}), _schema_versions_JobSpec(id='b-2', project='p', kind='video', prompt='海浪',
      width=480, height=832, fps=16, num_frames=81, seed=7, params={'engine': 'wan', 'rights': {'license_id': 'x'}}))
    assert [cache_key('procedural', j, w) for j, w in zip(jobs, (None, {'n': 1}))] == ['ab53146feccefead17c24ff57e30d076aa4aa60ea0b7bd5218dd2bfd4c4dabb3',
      'ea067a65d55b5d83810ac6479507524f3aea36741edd6fb2996586e294113d5b']
_structure_W, _structure_H, _structure_FPS = (180, 320, 24)
CUTS = [20, 34, 62]
def clicks(frames):
    return ((gate := '+'.join((f'between(t,{f / _structure_FPS:.4f},{f / _structure_FPS + 0.05:.4f})' for f in frames))), f"aevalsrc='0.5*sin(2*PI*900*t)*({gate})':s=48000")[-1]
def _structure_film(n=90, cuts=CUTS):
    out, edges = ([], [0, *cuts, n])
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        shot = moving(b - a, _structure_W, _structure_H, start=k * 37)
        out += [f[::-1].copy() if k % 2 else f for f in shot]
    return out
@needs_ffmpeg
def test_a_structured_film_is_incomplete_without_text_and_never_forecast(make_video, capsys):
    _ = ((v := make_video(_structure_film(), audio=clicks(CUTS))), (r := vg.run_gate(v)))
    assert (r['fails'] == [] and r['verdict'] == 'INCOMPLETE' and (r['unmeasured'] == ['contrast: needs a timeline with cards'])) and (r['rhythm']['shots'] == 4 and r['hook'][
      'density'] > 0.9 and (r['hook']['cuts'] == 2)) and (r['sync']['score'] == 1 and r['sync']['chance'] < 0.3) and (r['forecast']['status'] == 'UNVERIFIED' and r['forecast'][
      'views'] is None) and (vg.main([str(v)]) == 0 and 'UNVERIFIED' in capsys.readouterr().out)
@needs_ffmpeg
def test_each_weakness_is_named(make_video):
    _ = ((frozen := ([_structure_film()[0]] * 30 + _structure_film(60, [30]))), (r := vg.run_gate(make_video(frozen, audio=clicks([10])))), (text := ' | '.join(r['fails'])))
    for word in ('hook: ', 'first motion', 'static longer', 'sync'):
        assert word in text, (word, text)
    assert r['verdict'] == 'FAIL' and r['static'][0][0] == 0
    one = vg.run_gate(make_video(_structure_film(48, [])))
    assert any('1 shots' in x for x in one['fails']) and 'sync: no audio' in one['unmeasured']
    even = vg.run_gate(make_video(_structure_film(80, [20, 40, 60]), audio=clicks([20, 40, 60])))
    assert [x for x in even['fails'] if 'variation' in x]
def test_dense_sound_earns_no_sync_credit():
    s = vg.sync([10, 30, 50], list(range(0, 60, 4)), 60, 2)
    assert (s['score'] == 1 and s['lift'] < 0.05) and vg.sync([10, 30], [11, 50], 60, 2)['missed'] == [30]
@needs_ffmpeg
def test_onsets_land_on_the_right_frame(make_video):
    _ = ((want := [0, 13, 40, 71]), (got := vg.onsets(make_video(moving(90, _structure_W, _structure_H), audio=clicks(want)), _structure_FPS, 90)))
    assert len(got) == len(want) and all((abs(a - b) <= 1 for a, b in zip(got, want))), got
def test_cut_detection_ignores_flashes_and_fast_motion():
    gray = np.stack([f[..., 0] for f in _structure_film()])
    assert vg.detect_cuts(gray) == CUTS
    flash = np.stack([f[..., 0] for f in moving(40, _structure_W, _structure_H)]).astype(int)
    flash[20] += 50
    assert vg.detect_cuts(np.clip(flash, 0, 255).astype(np.uint8)) == []
@needs_ffmpeg
@needs_font
def test_three_text_layers_are_measured_on_the_finished_film(make_video, tmp_path):
    src, edges = (make_video(_structure_film()), [0, *CUTS, 90])
    _ = ((cuts := [Cut(id=f'c{i}', first=a, last=b - 1, source=src, trim=a) for i, (a, b) in enumerate(zip(edges, edges[1:]))]), (cards := [Card(text=t, first=2, last=30,
      position=p, size=0.1) for t, p in (('鉤子', 'top'), ('說明', 'center'), ('行動', 'bottom'))]), (tl := Timeline(width=_structure_W, height=_structure_H, total_frames=90,
      cuts=cuts, cards=cards)), (out := (tmp_path / '母帶.mp4')), assemble(tl, out, FONT), (got := vg.text_contrast(out, tl, FONT)))
    assert set(got) == {'top', 'center', 'bottom'} and all(v >= 4.5 for v in got.values()), got
    bare = vg.text_contrast(src, tl, FONT)
    assert max(bare.values()) < 4.5
    r = vg.run_gate(src, timeline=tl, font=FONT)
    assert sum(x.startswith('contrast') for x in r['fails']) == 3 and r['cut_source'] == 'timeline'
    with pytest.raises(ValueError, match='does not describe'):
        vg.run_gate(src, timeline=tl.model_copy(update={'fps': 30}))
    assert len(list(decode(out, _structure_W, _structure_H))) == 90
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize('color', ['#FFFFFF', '#F2C14E', '#1A1C1E'])
def test_text_keeps_its_contrast_through_h264(make_video, tmp_path, color):
    _ = ((src := make_video([np.clip(f.astype(int) + 60, 0, 255).astype(np.uint8) for f in moving(32, _structure_W, _structure_H)])), (cards := [Card(text=t, first=2, last=30,
      position=p, size=0.1, color=color) for t, p in (('鉤子', 'top'), ('說明', 'center'), ('行動', 'bottom'))]), (tl := Timeline(width=_structure_W, height=_structure_H,
      total_frames=32, cuts=[Cut(id='a', first=0, last=31, source=src)], cards=cards)), (r := assemble(tl, tmp_path / 'm.mp4', FONT)))
    assert min(c['contrast'] for c in r['cards']) >= TARGET_CONTRAST
    got = vg.text_contrast(tmp_path / 'm.mp4', tl, FONT)
    assert set(got) == {'top', 'center', 'bottom'} and min(got.values()) >= 4.5, got
def test_hook_matrix_changes_one_thing_at_a_time(tmp_path, capsys):
    _ = ((axes := {'visual': ['wave', 'glass', 'door'], 'text': ['門後是什麼', '保證爆紅的門']}), (rows := vg.hook_matrix(axes)))
    assert [r['changed'] for r in rows] == [[], ['visual'], ['visual'], ['text']] and [bool(r['copy_errors']) for r in rows] == [False, False, False, True] and (all(r['forecast']
      ['status'] == 'UNVERIFIED' for r in rows) and len(vg.hook_matrix(axes, full=True)) == 6)
    for bad in ({}, {'a': []}, {'a': ['x', 'x']}, {'a': [str(i) for i in range(99)]}):
        with pytest.raises(ValueError):
            vg.hook_matrix(bad)
    _ = ((f := (tmp_path / 'axes.json')), f.write_text(json.dumps(axes), encoding='utf-8'))
    assert vg.main(['--matrix', str(f)]) == 1 and 'H03' in capsys.readouterr().out
def test_old_names_still_work_for_one_version(tmp_path, capsys):
    with pytest.warns(DeprecationWarning, match='structure_gate'):
        import importlib

        import reelforge.qa.viral_retention_gate as old
        importlib.reload(old)
    assert old.RetentionPolicy is vg.StructurePolicy and old.run_gate is vg.run_gate and (old.text_contrast is vg.text_contrast)
    _ = ((f := (tmp_path / 'axes.json')), f.write_text(json.dumps({'text': ['a', 'b']}), encoding='utf-8'))
    assert cli.main(['structure', '--matrix', str(f)]) == 0
    new = capsys.readouterr()
    assert cli.main(['retention', '--matrix', str(f)]) == 0
    got = capsys.readouterr()
    assert got.out == new.out and 'deprecated' in got.err and (new.err == '')
@needs_ffmpeg
def test_a_slide_shot_is_only_a_warning_and_built_sound_is_no_evidence(make_video):
    frames = _structure_film(120, [34, 90])
    frames[34:90] = [frames[34]] * 56
    v = make_video(frames, audio=clicks([34, 90]))
    def gate(**kw):
        return ((cuts := [Cut(id=f'c{i}', first=a, last=b, source=v, trim=a, camera=c) for i, (a, b, c) in enumerate(((0, 33, 'moving'), (34, 89, kw.pop('camera')), (90, 119,
          'moving')))]), vg.run_gate(v, timeline=Timeline(width=_structure_W, height=_structure_H, total_frames=120, cuts=cuts, **kw)))[-1]
    r = gate(camera='moving')
    assert any('static' in x for x in r['fails']) and r['sync']['sync_evidence'] == 'measured' and (r['warnings'] == [])
    r = gate(camera='locked', sync_evidence='by_construction')
    assert (r['fails'] == [] and r['sync']['sync_evidence'] == 'by_construction') and ('locked shot' in r['warnings'][0] and 'by construction' in r['warnings'][1])
@pytest.mark.parametrize('name', ['general_creative', 'commercial_brand', 'short_drama', 'documentary', 'tech_explainer'])
def test_preset_blocks_every_attack(name):
    _ = ((suite := load_suite(name)), (r := _structure_run(suite)))
    assert r['counts']['FAIL'] == 0, [x for x in r['rows'] if x['status'] == 'FAIL']
    assert r['counts']['PASS'] >= 20 and suite.mutations
    errors = {x.id for x in suite.rules if x.severity == 'error'}
    assert errors == {c.rule for c in suite.cases if c.rule}
def test_preset_list_is_complete():
    assert len(PRESETS) == 5
_vqa_W, _vqa_H = (180, 320)
T, LOUD, CANCEL, _vqa_CLIP = (Thresholds(width=_vqa_W, height=_vqa_H), 'aevalsrc=0.2*sin(2*PI*440*t)|0.2*sin(2*PI*440*t):s=48000',
  'aevalsrc=0.2*sin(2*PI*440*t)|-0.2*sin(2*PI*440*t):s=48000', 'aevalsrc=0.99*sin(2*PI*440*t)|0.99*sin(2*PI*440*t):s=48000')
def test_cjk_path_round_trip(tmp_path):
    _ = ((im := np.random.default_rng(0).integers(0, 255, (20, 30, 3), np.uint8)), (p := (tmp_path / '關鍵幀 測試.png')), write_image(p, im))
    assert (read_image(p) == im).all()
    p.write_bytes(b'')
    with pytest.raises(ValueError, match='cannot decode'):
        read_image(p)
def test_ssim_and_psnr_reference_values():
    _ = ((skimage := pytest.importorskip('skimage.metrics')), (rng := np.random.default_rng(1)), (a := cv2.GaussianBlur(rng.integers(0, 255, (120, 90), np.uint8), (0, 0), 2)), (
      b := np.clip(a + rng.normal(0, 8, a.shape), 0, 255).astype(np.uint8)), (want := skimage.structural_similarity(a, b, gaussian_weights=True, sigma=1.5,
      use_sample_covariance=False, data_range=255)))
    assert ssim(a, b) == pytest.approx(want, abs=0.001) and psnr(a, b) == pytest.approx(skimage.peak_signal_noise_ratio(a, b, data_range=255)) and (ssim(a, a) == pytest.approx(1)
      and psnr(a, a) == 100)
def test_static_runs_sees_drift_as_motion_and_noise_as_static():
    _ = ((rng := np.random.default_rng(2)), (base := np.full((40, 40), 100.0)), (noise := np.stack([base + rng.normal(0, 0.3, base.shape) for _ in range(30)]).round().astype(
      np.uint8)))
    assert static_runs(noise, 24, 0.6) == [(0, 29)] and static_runs(noise[:24], 24, 0.6) == []
    drift = np.stack([base + i * 0.1 for i in range(60)]).astype(np.uint8)
    assert static_runs(drift, 24, 0.6) == []
def test_duplicate_frames_finds_a_stuck_frame():
    _ = ((g := np.stack([f[..., 0] for f in moving(10, _vqa_W, _vqa_H)])), g.__setitem__(5, g[4]))
    assert duplicate_frames(g, 0.02, 0.05) == [5] and duplicate_frames(g[:1], 0.02, 0.05) == []
@needs_ffmpeg
def test_good_film_passes(make_video):
    _ = ((v := make_video(moving(36, _vqa_W, _vqa_H), audio=LOUD)), (r := _vqa_run_gate(v, T.model_copy(update={'total_frames': 36}))))
    assert (r['fails'] == [] and r['frames'] == 36 and (abs(r['mono_loss_lu']) < 0.5)) and _vqa_main([str(v), '--size', f'{_vqa_W}x{_vqa_H}']) == 0
@needs_ffmpeg
def test_each_defect_is_reported(make_video):
    f = moving(60, _vqa_W, _vqa_H)
    f[10:14] = [np.zeros_like(f[0])] * 4
    f[20:50] = [f[20]] * 30
    r = _vqa_run_gate(make_video(f, audio=CANCEL), T.model_copy(update={'total_frames': 61}))
    assert r['black'] == [10, 11, 12, 13] and r['static'] == [(20, 49)] and (r['mono_loss_lu'] > 20)
    text = ' '.join(r['fails'])
    for part in ('expected 61', 'static', 'black', 'duplicate', 'channels cancel'):
        assert part in text
@needs_ffmpeg
def test_format_audio_and_peak_failures(make_video):
    _ = ((f := moving(24, _vqa_W, _vqa_H)), (silent := ' '.join(_vqa_run_gate(make_video(f, fps=30), Thresholds())['fails'])))
    assert all(p in silent for p in ('size', 'frame rate', 'no audio'))
    loud = ' '.join(_vqa_run_gate(make_video(f, audio=_vqa_CLIP), T)['fails'])
    assert all(p in loud for p in ('loudness', 'true peak', 'mono peak'))
@needs_ffmpeg
def test_reference_comparison(make_video):
    _ = ((f := moving(8, _vqa_W, _vqa_H)), (a := make_video(f)))
    assert compare(a, a, T)['bad_frames'] == []
    _ = ((g := [x.copy() for x in f]), g.__setitem__(3, 255 - g[3]))
    assert compare(a, make_video(g), T)['bad_frames'] == [3]
    with pytest.raises(ValueError, match='differ'):
        compare(a, make_video(f[:7]), T)
_vqa_MUSIC = 'aevalsrc=0.2*sin(2*PI*(200+90*t)*t)+0.2*sin(2*PI*330*t)*exp(-6*mod(t\\,0.5))|0.2*sin(2*PI*(200+90*t)*t):s=48000'
@pytest.fixture(scope='module')
def original(make_video):
    return make_video(moving(48, 540, 960), audio=_vqa_MUSIC)
@pytest.fixture
def variant(original, tmp_path):
    def make(*options, source=original):
        return ((out := (tmp_path / 'variant.mp4')), _vqa_run([_vqa_tool('ffmpeg'), '-v', 'error', '-y', '-i', str(source), *options, str(out)]), out)[-1]
    return make
X264, AAC = (('-c:v', 'libx264', '-crf', '16'), ('-c:a', 'aac', '-b:a', '192k'))
@needs_ffmpeg
@pytest.mark.parametrize('options', [('-c', 'copy', '-metadata', 'title=another'), ('-c:v', 'copy', *AAC), (*X264, '-c:a', 'copy'), (*X264, *AAC)])
def test_reference_accepts_a_copy_and_an_encode(original, variant, options):
    r = compare(original, variant(*options), Thresholds())
    assert r['fails'] == r['warnings'] == [] and abs(r['audio']['delay_ms']) < 1, r
@needs_ffmpeg
@pytest.mark.parametrize(
    "options, what",
    [
        ((*X264, "-vf", "eq=brightness=0.02", "-c:a", "copy"), "brightness is off"),
        ((*X264, "-vf", "eq=brightness=0.012:enable='mod(n,2)'", "-c:a", "copy"), "brightness jumps"),
        ((*X264, "-vf", "drawbox=100:300:16:16:white:fill:enable='between(n,20,22)'", "-c:a", "copy"), "3 frames differ"),
        (("-c:v", "copy", "-af", "volume=0.98", *AAC), "in level"),
        (("-c:v", "copy", "-af", "adelay=42:all=1", *AAC, "-t", "2"), "late against the picture"),
        (("-c:v", "copy", "-af", "volume=0:enable='between(t,1,1.1)'", *AAC), "different sound at 1.0 s"),
        (("-c:v", "copy", "-ac", "1", *AAC), "1 channels"),
        (("-c:v", "copy", "-an"), "0 channels"),
    ],
)
def test_reference_finds_defects(original, variant, options, what):
    r = compare(original, variant(*options), Thresholds())
    assert any(what in f for f in r['fails']), r
@needs_ffmpeg
def test_reference_finds_a_delay_that_only_the_time_stamps_hold(original, variant):
    late = variant('-itsoffset', '0.042', '-i', str(original), '-map', '0:v', '-map', '1:a', '-c', 'copy')
    assert compare(original, late, Thresholds())['audio']['delay_ms'] == pytest.approx(42, abs=1)
    late = variant('-itsoffset', '0.042', '-i', str(original), '-map', '1:v', '-map', '0:a', '-c', 'copy')
    assert compare(original, late, Thresholds())['audio']['delay_ms'] == pytest.approx(-42, abs=1)
@needs_ffmpeg
def test_reference_without_sound_is_a_warning_and_never_a_silent_pass(original, variant, capsys):
    _ = ((mute := variant('-c:v', 'copy', '-an')), (r := compare(mute, original, Thresholds())))
    assert r['fails'] == [] and r['audio'] == 'not_compared' and ('not compared' in r['warnings'][0])
    _vqa_main([str(original), '--ref', str(mute), '--size', '540x960'])
    assert 'the sound was not compared' in capsys.readouterr().out
def test_sound_delay():
    _ = ((t := (np.arange(48000) / 48000)), (noise := np.random.default_rng(3).normal(0, 0.1, (48000, 2))))
    for x in (np.sin(2 * np.pi * 440 * t)[:, None], noise):
        for late in (0, 2016, -700):
            y = np.zeros_like(x)
            y[max(0, late):len(x) + min(0, late)] = 0.5 * x[max(0, -late):len(x) - max(0, late)]
            assert sound_delay(x, y, 4800) == late
    assert sound_delay(noise, noise * 0, 4800) == 0
@needs_ffmpeg
def test_bad_input_is_one_line(tmp_path, original, monkeypatch, capsys):
    _ = ((tmp_path / 'bad.mp4').write_bytes(b'not a video'), (tmp_path / 't.json').write_text('{}'))
    for args in ([str(tmp_path / 'bad.mp4')], [str(tmp_path / 'none.mp4')], [str(original), '--size', 'wide'], [str(original), '--timeline', str(tmp_path / 't.json')]):
        assert _vqa_main(args) == 1
        out = capsys.readouterr()
        assert out.err.startswith('error:') and out.err.count('\n') == 1 and (not out.out)
    def slow(*a, **k):
        raise subprocess.TimeoutExpired('ffmpeg', 1)
    monkeypatch.setattr('reelforge.qa.vqa_gate.probe', slow)
    assert _vqa_main([str(original)]) == 1 and 'timed out' in capsys.readouterr().err
@needs_ffmpeg
def test_decode_ranges_and_broken_file(make_video, tmp_path):
    _ = ((v := make_video(moving(10, _vqa_W, _vqa_H))), (everything := list(decode(v, _vqa_W, _vqa_H))), (part := list(decode(v, _vqa_W, _vqa_H, start=3, count=4))))
    assert len(everything) == 10 and len(part) == 4 and (part[0] == everything[3]).all()
    _ = ((bad := (tmp_path / 'bad.mp4')), bad.write_bytes(b'not a video'))
    for fn in (probe, lambda p: list(decode(p, _vqa_W, _vqa_H))):
        with pytest.raises(RuntimeError):
            fn(bad)
def _vqa_scene(n, *, still=True, flat=False, pulses=(), size=(_vqa_H, _vqa_W)):
    (h, w), rng = (size, np.random.default_rng(4))
    _ = ((wall := np.kron(rng.integers(50, 190, (h // 16 + 1, (w + 4 * n) // 16 + 1), np.uint8), np.ones((16, 16), np.uint8))[:h, :w + 4 * n]), (wall := (np.full_like(wall, 90) if
      flat else wall)), (out := []))
    for i in range(n):
        _ = ((f := (wall[:, 0 if still else 3 * i:][:, :w].astype(np.int16) + (3 if i in pulses else 0))), (x := (w // 3 + 2 * i % (w // 4))))
        f[h // 3:2 * h // 3, x:x + w // 6] = 235
        out.append(np.clip(f, 0, 255).astype(np.uint8))
    return np.stack(out)
def test_frozen_background_behind_a_moving_subject():
    g = _vqa_scene(40)
    assert static_runs(g, 24, 0.6) == [] and (detect_frozen_background(g, 24) == [(0, 39)] and detect_frozen_background(g, 40) == []) and (detect_frozen_background(_vqa_scene(40,
      still=False), 24) == []) and (detect_frozen_background(_vqa_scene(40, flat=True), 24) == [])
@pytest.mark.parametrize('pulses, runs', [((8, 16, 24, 32), [(0, 39)]), ((18, 19, 20, 21), [(0, 39)]), ((18, 19, 20, 21, 22), []), (tuple(range(0, 40, 2)), [(0, 38)])])
def test_encoder_pulses_do_not_hide_a_frozen_background(pulses, runs):
    assert detect_frozen_background(_vqa_scene(40, pulses=pulses), 24) == runs
def test_frozen_background_after_a_live_start():
    g = np.concatenate([_vqa_scene(20, still=False), _vqa_scene(40)])
    (a, b), = detect_frozen_background(g, 24)
    assert abs(a - 20) <= 5 and b == 59
@needs_ffmpeg
def test_gate_reports_a_frozen_background_on_the_encoded_film(make_video):
    _ = ((film := [np.repeat(f[..., None], 3, 2) for f in _vqa_scene(36, size=(640, 360))]), (v := make_video(film, audio=LOUD)), (t := Thresholds(width=360, height=640)), (
      r := _vqa_run_gate(v, t)))
    assert (r['frozen_background'] == [(0, 35)] and 'background frozen' in ' '.join(r['fails'])) and _vqa_run_gate(v, t.model_copy(update={'max_frozen_bg_s': 0}))['fails'] == []
@needs_ffmpeg
def test_a_locked_shot_warns_where_a_moving_one_fails(make_video, tmp_path):
    film = [np.repeat(f[..., None], 3, 2) for f in _vqa_scene(36, size=(640, 360))]
    v, t = (make_video(film, audio=LOUD), Thresholds(width=360, height=640))
    def timeline(*cameras):
        return ((edges := np.linspace(0, 36, len(cameras) + 1).astype(int).tolist()), (cuts := [Cut(id=f'c{i}', first=a, last=b - 1, source=v, trim=a, camera=c) for i, (a, b, c)
          in enumerate(zip(edges, edges[1:], cameras))]), Timeline(width=360, height=640, total_frames=36, cuts=cuts))[-1]
    assert 'background frozen' in ' '.join(_vqa_run_gate(v, t, timeline=timeline('moving'))['fails'])
    r = _vqa_run_gate(v, t, timeline=timeline('locked'))
    assert (r['fails'] == [] and r['frozen_background'] == [] and ('in a locked shot: [(0, 35)]' in r['warnings'][0])) and _vqa_run_gate(v, t, timeline=timeline('moving',
      'locked'))['fails'] == [] and (_vqa_run_gate(v, t, timeline=timeline('moving', 'moving', 'moving', 'moving', 'locked'))['fails'] != [])
    _ = ((f := (tmp_path / 't.json')), f.write_text(timeline('locked').model_dump_json(), encoding='utf-8'))
    assert _vqa_main([str(v), '--size', '360x640', '--timeline', str(f)]) == 0 and _vqa_main([str(v), '--size', '360x640']) == 1
def test_split_by_camera():
    assert split_by_camera([(0, 39)], [(10, 39)], 10) == ([], [(0, 39)]) and split_by_camera([(0, 39)], [(11, 39)], 10) == ([(0, 39)], [])
class _Resp:
    def __init__(self, body: bytes=b'{}', status: int=200):
        _ = (setattr(self, '_buf', io.BytesIO(body)), setattr(self, 'status', status))
    def read(self):
        return self._buf.read()
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
def test_free_comfy_vram_refuses_non_local():
    assert vram.free_comfy_vram('https://example.com:8188', force=True) is False
def test_free_comfy_vram_respects_local_gpu_disabled(monkeypatch):
    monkeypatch.setenv('REELFORGE_DISABLE_LOCAL_GPU', '1')
    with patch.object(vram._OPENER, 'open') as mocked:
        assert vram.free_comfy_vram('http://127.0.0.1:8188', force=True) is False
        res = vram.release_local_gpu(min_free_mib=24000)
    mocked.assert_not_called()
    assert res == {'comfy_freed': False, 'free_mib': None, 'ok': True}
def test_free_vram_mib_respects_cuda_visible_devices(monkeypatch):
    _ = (monkeypatch.delenv('REELFORGE_DISABLE_LOCAL_GPU', raising=False), monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '-1'))
    assert vram.free_vram_mib() is None
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '')
    assert vram.free_vram_mib() is None
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '1,2')
    with patch('subprocess.run') as run_mock:
        run_mock.return_value = types.SimpleNamespace(stdout='24500\n')
        assert vram.free_vram_mib() == 24500 and run_mock.call_args[0][0][:3] == ['nvidia-smi', '-i', '1']
def test_free_comfy_vram_skips_when_queue_busy(monkeypatch):
    _ = (monkeypatch.delenv('REELFORGE_DISABLE_LOCAL_GPU', raising=False), (busy := json.dumps({'queue_running': [['id1']], 'queue_pending': []}).encode()), (calls := []))
    def fake_open(req, timeout=None):
        return (calls.append(req.full_url), _Resp(busy))[-1]
    with patch.object(vram._OPENER, 'open', side_effect=fake_open):
        assert vram.free_comfy_vram('http://127.0.0.1:8188') is False
    assert calls == ['http://127.0.0.1:8188/queue']
def test_free_comfy_vram_posts_free_when_idle(monkeypatch):
    _ = (monkeypatch.delenv('REELFORGE_DISABLE_LOCAL_GPU', raising=False), (idle := json.dumps({'queue_running': [], 'queue_pending': []}).encode()), (calls := []))
    def fake_open(req, timeout=None):
        return (calls.append((req.full_url, req.get_method(), req.data)), _Resp(idle if req.full_url.endswith('/queue') else b'{}', status=200))[-1]
    with patch.object(vram._OPENER, 'open', side_effect=fake_open):
        assert vram.free_comfy_vram('http://127.0.0.1:8188') is True
    assert len(calls) == 2 and calls[1][0] == 'http://127.0.0.1:8188/free' and (calls[1][1] == 'POST') and (json.loads(calls[1][2]) == {'unload_models': True, 'free_memory': True})
def test_release_local_gpu_never_initializes_cuda(monkeypatch):
    monkeypatch.delenv('REELFORGE_DISABLE_LOCAL_GPU', raising=False)
    monkeypatch.setenv('REELFORGE_AUTO_FREE_COMFY', '0')
    emptied = []
    fake_cuda = types.SimpleNamespace(is_initialized=lambda: False, is_available=lambda: (_ for _ in ()).throw(AssertionError('must not call is_available when uninitialized')),
      empty_cache=lambda: emptied.append(1))
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    with patch.dict(sys.modules, {'torch': fake_torch}):
        res = vram.release_local_gpu()
    assert emptied == [] and res['ok'] is True
def test_llm_router_skips_vram_release_for_cpu_and_dead_routes():
    _ = ((cpu_route := Route(name='cpu-local', url='http://127.0.0.1:18080/v1', model='m1', uses_gpu=False)), (dead_gpu := Route(name='dead-gpu', url='http://127.0.0.1:18081/v1',
      uses_gpu=True)), (router := LocalLLMRouter([dead_gpu, cpu_route])))
    def fake_call(r, path, body=None, timeout=None):
        if r.name == 'dead-gpu':
            from reelforge.backends.base import BackendError
            raise BackendError('connection refused')
        return {'data': [{'id': 'm1'}]} if path == '/models' else {'choices': [{'message': {'content': '{"ok": true}'}}]}
    with patch.object(router, '_call', side_effect=fake_call), patch.object(vram, 'release_local_gpu') as rel:
        val, used = router.ask('hi', {'type': 'object'}, lambda d: d)
    assert val == {'ok': True} and used == 'cpu-local'
    rel.assert_not_called()
def test_backends_expose_free_vram(tmp_path: Path, monkeypatch):
    _ = (monkeypatch.delenv('REELFORGE_DISABLE_LOCAL_GPU', raising=False), (loc := ComfyLocalBackend(tmp_path)), (cust_local := ComfyCustomBackend(tmp_path,
      url='http://127.0.0.1:8188')), (cust_remote := ComfyCustomBackend(tmp_path, url='https://comfy.example.com')))
    with patch.object(vram, 'free_comfy_vram', return_value=True) as mocked:
        assert loc.free_vram() is True and cust_local.free_vram() is True and (cust_remote.free_vram() is False)
    assert mocked.call_count == 2
STUDIO = ('Content,Video title,Video publish time,Duration,Views,Average view duration,Average '
  'percentage viewed (%),Impressions,Impressions click-through rate (%)\nTotal,,,,"6,00' '0",0:00:18,60.0,"50,000",4.1\nvidA,How light moves A,"Dec 1, 2026",30,"4,000",0:00:1'
  '5,50.0,"30,000",4.0\nvidB,How light moves B,"Dec 1, 2026",30,"2,000",0:00:24,80.0,"2' '0,000",0.5\n')
def _analytics_put(path, text, encoding='utf-8'):
    return (path.write_text(text, encoding=encoding), path)[-1]
def test_numbers():
    assert [_analytics_number(x) for x in ('1,234', '1,234,567.5', '12.5', '12,5', '45%', '0:00:27', '1:05', '1:00:00', '', '--', 7)] == [1234, 1234567.5, 12.5, 12.5, 45, 27, 65,
      3600, None, None, 7]
    for bad in ('1.2K', 'nan', 'abc'):
        with pytest.raises(ValueError, match='cannot read'):
            _analytics_number(bad)
def test_youtube_studio_csv(tmp_path):
    r = summarize([_analytics_put(tmp_path / 'Table data.csv', STUDIO, 'utf-8-sig')], variants={'A': 'vidA', 'B': 'moves B'})
    a, b = r['videos']
    assert (a['id'], a['views'], a['average_view_s'], a['average_viewed'], a['ctr'], b['ctr'], a['duration_s']) == ('vidA', 4000, 15, 0.5, 0.04, 0.005, 30) and (r['totals'][
      'views'] == 6000 and r['totals']['average_viewed'] == {'value': 0.6, 'videos': 2, 'views': 6000}) and (r['totals']['retention_3s']['value'] is None and any(
      'retention_3s' in w and 'not estimated' in w for w in r['warnings']))
    ab = r['ab']
    assert (ab['metrics']['average_viewed']['difference'] == 0.3 and ab['metrics']['average_viewed']['verdict'] == 'NOT_TESTABLE') and (ab['metrics']['retention_3s']['verdict'] ==
      'NO_DATA' and r['unused_columns'] == {'Table data.csv': ['Video publish time']})
def test_tiktok_instagram_and_chinese_columns(tmp_path):
    _ = ((tiktok := _analytics_put(tmp_path / 't.csv', 'Video title\tVideo views\tAverage watch time\tWatched full video\tShares\nclip\t1500' '\t8.2\t35.5%\t12\n', 'utf-16')), (
      insta := _analytics_put(tmp_path / 'i.csv', 'Post ID;Description;Duration (sec);Views;3-second views;Average seconds viewed\n17;r' 'eel;20;2000;1300;10\n')), (
      chinese := _analytics_put(tmp_path / 'c.csv', '內容,影片標題,觀看次數,平均觀看百分比 (%)\n總計,,900,\nv9,光,900,44\n')))
    (t,), _ = read_csv(tiktok)
    (i,), _ = read_csv(insta)
    (c,), _ = read_csv(chinese)
    assert (t.views, t.average_view_s, t.completion, t.shares, t.average_viewed) == (1500, 8.2, 0.355, 12, None) and ((i.retention_3s, i.average_viewed, i.id) == (0.65, 0.5, '17')
      and (c.id, c.title, c.average_viewed) == ('v9', '光', 0.44))
def ab(tmp_path, a, b):
    return ((text := ('variant,title,views,3-second retention (%),completion rate (%)\nA,x,' + f'{a[0]},{a[1]},{a[2]}\nB,y,{b[0]},{b[1]},{b[2]}\n')), summarize([_analytics_put(
      tmp_path / 'ab.csv', text)])['ab'])[-1]
def test_a_b_statistics(tmp_path):
    r = ab(tmp_path, (5000, 60, 20), (5000, 66, 20.5))
    assert (r['metrics']['retention_3s']['verdict'] == 'DIFFERENT' and r['metrics']['retention_3s']['p'] == pytest.approx(5.2e-10, rel=0.1)) and (r['metrics']['completion'][
      'verdict'] == 'NO_DIFFERENCE_FOUND' and r['metrics']['completion']['p'] == pytest.approx(0.533, abs=0.01)) and any('Not a controlled experiment' in w for w in r['warnings']
      )
def test_a_small_sample_never_has_a_winner(tmp_path):
    r = ab(tmp_path, (200, 10, 5), (180, 90, 80))
    assert ({m['verdict'] for m in r['metrics'].values()} == {'INSUFFICIENT_SAMPLE', 'NO_DATA'} and all(m['p'] is None for m in r['metrics'].values())
      ) and 'INSUFFICIENT SAMPLE' in r['warnings'][0]
def test_youtube_analytics_json(tmp_path, capsys):
    def report(name, names, rows):
        return _analytics_put(tmp_path / name, json.dumps({'kind': 'youtubeAnalytics#resultTable', 'columnHeaders': [{'name': n} for n in names], 'rows': rows}))
    _ = ((table := report('table.json', ['video', 'views', 'averageViewDuration', 'averageViewPercentage', 'likes'], [['vidA', 3000, 14, 46.7, 80], ['vidB', 2500, 20, 0.9, 90]])),
      (curve := report('vidA.json', ['elapsedVideoTimeRatio', 'audienceWatchRatio'], [[0.05, 1.1], [0.15, 0.7], [0.5, 0.4]])))
    assert cli.main(['analytics', str(table), str(curve), '--duration', 'vidA=30', '--variant', 'A=vidA', '--variant', 'B=vidB', '--out', str(tmp_path / '輸出')]) == 0
    r = json.loads((tmp_path / '輸出/analytics_summary.json').read_text(encoding='utf-8'))
    a, b = r['videos']
    assert (a['retention_3s'] == pytest.approx(0.9) and a['views'] == 3000 and (a['average_viewed'] == 0.467) and (b['average_viewed'] == pytest.approx(0.009))
      ) and 'do not promise' in r['note']
    capsys.readouterr()
    assert (cli.main(['analytics', str(curve)]) == 1 and '--duration vidA=SECONDS' in capsys.readouterr().err) and (cli.main(['analytics', str(_analytics_put(tmp_path / 'x.json',
      '{}'))]) == 1 and 'columnHeaders' in capsys.readouterr().err)
def test_bad_input_is_named(tmp_path):
    _ = ((csv := _analytics_put(tmp_path / 'a.csv', STUDIO)), (twice := _analytics_put(tmp_path / 'b.csv', 'Content,Views\nvidA,9\n')))
    for args, text in ((([csv, twice],), 'twice'), (([_analytics_put(tmp_path / 'c.csv', 'a,b\n1,2\n')],), 'names the video'), (([_analytics_put(tmp_path / 'd.csv',
      'Content,Views\nv,1.2K\n')],), 'line 2')):
        with pytest.raises(ValueError, match=text):
            summarize(*args)
    for variants, text in (({'A': 'nothing'}, 'no video'), ({'A': 'light', 'B': 'vidB'}, 'to A and to B'), ({'C': 'vidA'}, 'A or B')):
        with pytest.raises(ValueError, match=text):
            summarize([csv], variants=variants)
T0 = datetime(2026, 1, 5, 1, tzinfo=UTC).timestamp()
class Clock:
    def __init__(self):
        self.t = T0
    def __call__(self):
        return self.t
class FakeFlow:
    def __init__(self, balance=1000):
        self.balance, self.sent, self.fail = (balance, [], False)
    def read_balance(self):
        return self.balance
    def send(self, payload):
        self.sent.append(payload)
        self.balance -= payload['credits']
        if self.fail:
            raise ConnectionError('lost connection after sending')
        return f'r{len(self.sent)}'
@pytest.fixture
def flow(tmp_path):
    clock, remote = (Clock(), FakeFlow())
    return (FlowBackend(FlowGate(tmp_path / 's.json', clock=clock), remote), clock, remote)
def _backends_video(frames, i=0, project='a', **kw):
    return _backends_JobSpec(**{'id': f'j{i}', 'project': project, 'kind': 'video', 'prompt': 'steam rises', 'frames': StartEndFrameSpec.lock(*frames), **kw})
def test_frame_lock_detects_replaced_file(frame_files):
    spec = StartEndFrameSpec.lock(*frame_files)
    assert spec.errors() == []
    write_image(frame_files[1], np.zeros((8, 8, 3), np.uint8))
    assert spec.errors() == ['end frame hash mismatch: 尾幀.png']
    frame_files[0].unlink()
    assert len(spec.errors()) == 2
def test_frame_lock_rejects_identical_or_half_pair(frame_files):
    with pytest.raises(ValidationError, match='identical'):
        StartEndFrameSpec.lock(frame_files[0], frame_files[0])
    with pytest.raises(ValidationError, match='together'):
        StartEndFrameSpec(start=frame_files[0], start_sha256='a' * 64, end=frame_files[1])
@pytest.mark.parametrize('bad', ['../x', 'a/b', '', 'a b', 'C:x'])
def test_ids_cannot_be_paths(bad):
    with pytest.raises(ValidationError):
        _backends_JobSpec(id=bad, project='a', kind='fx')
def test_flow_spacing_mutex_and_ledger(flow, frame_files):
    b, clock, remote = flow
    assert b.submit(_backends_video(frame_files, 0)).credits_spent == 24
    clock.t += 240
    with pytest.raises(FlowNotReady, match='next slot') as e:
        b.submit(_backends_video(frame_files, 1, 'b'))
    assert e.value.retry_at == T0 + 241
    clock.t += 1
    with pytest.raises(FlowNotReady, match='busy with j0'):
        b.submit(_backends_video(frame_files, 1))
    _ = (b.gate.release('a', 'j0'), b.submit(_backends_video(frame_files, 1)))
    with pytest.raises(BackendError, match='already sent'):
        b.submit(_backends_video(frame_files, 1, 'c'))
    assert (remote.balance == 1000 - 48 and len(remote.sent) == 2) and set(remote.sent[0]) >= {'start', 'start_sha256', 'end', 'end_sha256'}
def test_flow_wave_cooldown_lets_free_edits_through(flow, frame_files):
    b, clock, _ = flow
    for i in range(5):
        b.submit(_backends_video(frame_files, i, f'p{i}'))
        clock.t += 241
    with pytest.raises(FlowNotReady) as e:
        b.submit(_backends_video(frame_files, 5, 'p5'))
    assert e.value.retry_at == T0 + 4 * 241 + 3000
    edit = _backends_JobSpec(id='e1', project='p6', kind='image_edit', prompt='remove one cup', edit_from=frame_files[0], edit_from_sha256=sha256_file(frame_files[0]))
    assert b.submit(edit).credits_spent == 0
    _ = (setattr(clock, 't', e.value.retry_at), b.submit(_backends_video(frame_files, 5, 'p5')))
def test_flow_topup_once_per_local_day(flow):
    gate, clock = (flow[0].gate, flow[1])
    _ = (gate.observe(100), gate.observe(150))
    with pytest.raises(FlowHalted, match='not conserved'):
        gate.observe(200)
    assert gate.state() == 'HALTED'
    with pytest.raises(FlowHalted):
        gate.observe(150)
    gate.clear_halt(200, 'checked the billing page')
    clock.t += 15 * 3600
    gate.observe(250)
    clock.t += 3 * 86400
    gate.observe(400)
@pytest.mark.parametrize('delta', [-24, -1, 1, 26, 49, 51, 100])
def test_flow_unexplained_change_halts_before_sending(flow, frame_files, delta):
    b, _, remote = flow
    b.gate.observe(1000)
    remote.balance += delta
    with pytest.raises(FlowHalted):
        b.submit(_backends_video(frame_files))
    assert remote.sent == []
@pytest.mark.parametrize('charged', [True, False])
def test_flow_uncertain_send_is_never_repeated_and_balance_settles_it(flow, frame_files, charged):
    b, clock, remote = flow
    remote.fail = True
    with pytest.raises(ConnectionError):
        b.submit(_backends_video(frame_files))
    assert b.gate.state() == 'SENDING'
    if not charged:
        remote.balance += 24
    remote.fail = False
    clock.t += 241
    with pytest.raises(BackendError, match='already sent'):
        b.submit(_backends_video(frame_files))
    b.submit(_backends_video(frame_files, 1, 'b'))
    assert b.gate.state() == 'READY' and len(remote.sent) == 2
def test_flow_refuses_without_credits_lock_or_frames(flow, frame_files, tmp_path):
    b, _, remote = flow
    remote.balance = 23
    with pytest.raises(BackendError, match='below cost'):
        b.submit(_backends_video(frame_files))
    with b.gate.locked(), pytest.raises(FlowNotReady, match='another process'):
        b.submit(_backends_video(frame_files))
    with pytest.raises(BackendError, match='start_only'):
        b.plan(_backends_video(frame_files[:1]))
    b.plan(_backends_video(frame_files[:1], params={'start_only': True}))
    with pytest.raises(BackendError, match='no FlowTransport'):
        FlowBackend(b.gate).submit(_backends_video(frame_files))
    assert remote.sent == []
@pytest.mark.parametrize('seed', range(20))
def test_flow_random_walk_keeps_every_invariant(tmp_path, frame_files, seed):
    rng, clock, remote = (random.Random(seed), Clock(), FakeFlow(600))
    b, (topups, sent) = (FlowBackend(FlowGate(tmp_path / 's.json', clock=clock), remote), ({}, []))
    for i in range(60):
        day = b.gate.day(clock.t)
        if day not in topups and rng.random() < 0.3:
            topups[day] = 50
            remote.balance += 50
        try:
            _ = (b.submit(_backends_video(frame_files, i, f'p{i}')), sent.append(clock.t))
        except FlowNotReady:
            pass
        except BackendError as e:
            assert 'below cost' in str(e)
        clock.t += rng.choice([30, 241, 700, 3000, 20000])
    assert remote.balance == 600 + sum(topups.values()) - 24 * len(sent) >= 0 and all((y - x >= 241 for x, y in zip(sent, sent[1:])))
    assert all(max((y - x for x, y in zip(w, w[1:]))) >= 3000 for i in range(len(sent) - 5) if (w := sent[i:i + 6]))
def test_next_slot_counts_a_long_pause_as_a_new_wave():
    p = FlowPolicy(wave_max=2)
    assert next_slot(p, [], True, 5) == 5 and next_slot(p, [(0, True), (3000, True)], True, 3300) == 3300 and (next_slot(p, [(0, True), (300, True)], True, 600) == 3300) and (
      next_slot(p, [(0, True), (300, True)], False, 600) == 600)
def wan(frames, i=0, **kw):
    return _backends_video(frames, i, **{'width': 32, 'height': 64, 'num_frames': 5, 'fps': 16, **kw})
def test_workflow_links_and_end_frame(frame_files):
    g = build_workflow(wan(frame_files))
    for node in g.values():
        for v in node['inputs'].values():
            if isinstance(v, list):
                assert v[0] in g
    assert g['flf']['inputs']['end_image'] == ['end', 0] and '首幀' not in json.dumps(g, ensure_ascii=False) and ('end' not in build_workflow(wan(frame_files[:1])))
def test_comfy_reports_all_size_problems_at_once(tmp_path, frame_files):
    errors = ComfyRemoteBackend(tmp_path).validate(_backends_video(frame_files, prompt=' ', num_frames=96))
    assert len(errors) == 3
def test_comfy_refuses_local_and_plain_http(tmp_path):
    for url in ('http://127.0.0.1:8188', 'http://localhost:8188', 'http://gpu.example.com'):
        with pytest.raises(BackendError):
            ComfyRemoteBackend(tmp_path, url)
@pytest.fixture
def comfy_server(tmp_path):
    _ = ((seen := {'auth': set(), 'uploads': 0, 'redirect': False, 'images': 5}), write_image(tmp_path / 'f.png', np.full((64, 32, 3), 90, np.uint8)), (png := (tmp_path / 'f.png')
      .read_bytes()))
    class H(BaseHTTPRequestHandler):
        def reply(self, body):
            _ = (seen['auth'].add(self.headers.get('Authorization')), self.send_response(302 if seen['redirect'] else 200), self.send_header('Location',
              'https://other.example.com/') if seen['redirect'] else None, self.end_headers(), self.wfile.write(body))
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            seen['uploads'] += self.path == '/upload/image'
            self.reply(b'{"prompt_id": "p1", "node_errors": {}}')
        def do_GET(self):
            if self.path.startswith('/history'):
                _ = ((images := [{'filename': f'../../evil{i}.png', 'subfolder': '', 'type': 'output'} for i in range(seen['images'])]), self.reply(json.dumps({'p1': {'status': {
                'status_str': 'success'}, 'outputs': {'save': {'images': images}}}}).encode()))
            else:
                self.reply(png)
        def log_message(self, *a):
            pass
    _ = ((s := ThreadingHTTPServer(('127.0.0.1', 0), H)), threading.Thread(target=s.serve_forever, daemon=True).start())
    yield (f'http://127.0.0.1:{s.server_port}', seen)
    _ = (s.shutdown(), s.server_close())
@needs_ffmpeg
def test_comfy_round_trip(comfy_server, tmp_path, frame_files):
    url, seen = comfy_server
    _ = ((b := ComfyRemoteBackend(tmp_path / 'out', url, 'test-token', allow_loopback=True, poll_s=0.01)), (r := b.submit(wan(frame_files))))
    assert (probe(r.outputs[0])['frames'] == 5 and seen['uploads'] == 2 and (seen['auth'] == {'Bearer test-token'})) and (not list(tmp_path.rglob('evil*')))
    seen['images'] = 4
    with pytest.raises(BackendError, match='got 4 frames'):
        b.submit(wan(frame_files, 1))
    seen['redirect'] = True
    with pytest.raises(BackendError, match='302'):
        b.submit(wan(frame_files, 2))
@pytest.mark.parametrize('path', [BLENDER, COMFY], ids=lambda p: p.stem)
def test_notebook_is_clean_and_compiles(path):
    nb = json.loads(path.read_text(encoding='utf-8'))
    assert (nb['nbformat'] == 4 and nb['metadata']['accelerator'] == 'GPU') and len({c['id'] for c in nb['cells']}) == len(nb['cells'])
    for c in nb['cells']:
        if c['cell_type'] == 'code':
            assert c['outputs'] == [] and c['execution_count'] is None
            compile(''.join(c['source']), path.name, 'exec')
def test_blender_scene_script_compiles():
    _ = ((nb := json.loads(BLENDER.read_text(encoding='utf-8'))), (cell := next(s for c in nb['cells'] if 'SCENE = r' in (s := ''.join(c['source'])))), compile(cell.split('"""')
      [1], 'scene.py', 'exec'))
def test_comfy_template_matches_the_workflow_builder(frame_files):
    _ = ((nb := json.loads(COMFY.read_text(encoding='utf-8'))), (scope := {}), exec(''.join(next(c for c in nb['cells'] if c['metadata'].get('tags'))['source']), scope), (
      d := scope['JOB']), (job := _backends_video(frame_files, prompt=d['workflow']['pos']['inputs']['text'], negative_prompt=d['workflow']['neg']['inputs']['text'], width=d[
      'width'], height=d['height'], num_frames=d['num_frames'], id=d['id'])), (want := build_workflow(job)))
    for slot in ('start', 'end'):
        want[slot]['inputs']['image'] = f'{slot}.png'
    assert d['workflow'] == want
def test_colab_bundle(tmp_path, frame_files):
    _ = ((tricky := 'quote \' " """ and \\ and 中文'), (b := ColabBackend(tmp_path / 'jobs')), (r := b.submit(wan(frame_files, prompt=tricky))))
    assert r.status == 'planned' and len(r.outputs) == 3
    text = r.outputs[0].read_text(encoding='utf-8')
    assert tmp_path.name not in text
    _ = ((scope := {}), exec(''.join(next(c for c in json.loads(text)['cells'] if c['metadata'].get('tags'))['source']), scope))
    assert scope['JOB']['workflow']['pos']['inputs']['text'] == tricky and {p.name: sha256_file(p) for p in r.outputs[1:]} == scope['JOB']['inputs'] and (read_image(r.outputs[1])
      == read_image(frame_files[0])).all()
    with pytest.raises(BackendError, match='already exists'):
        b.submit(wan(frame_files))
def test_colab_scene_params(tmp_path):
    _ = ((b := ColabBackend(tmp_path)), (job := {'id': 's', 'project': 'a', 'kind': 'scene3d'}))
    assert b.plan(_backends_JobSpec(**job, params={'model_glb': 'cup.glb'})).metadata['job']['samples'] == 128
    for bad in ({'model_glb': '../x.glb'}, {'samples': 0}, {'typo': 1}):
        with pytest.raises(BackendError):
            b.plan(_backends_JobSpec(**job, params=bad))
def test_fill_needs_one_parameter_cell(tmp_path):
    _ = ((p := (tmp_path / 'n.ipynb')), p.write_text('{"cells": []}', encoding='utf-8'))
    with pytest.raises(ValueError, match='exactly one'):
        fill(p, {})
_clip_FPS = 24
def wav(path, x, rate=22050):
    with wave.open(str(path), 'wb') as f:
        _ = (f.setnchannels(1), f.setsampwidth(2), f.setframerate(rate), f.writeframes((np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()))
    return path
def drums(bpm, seconds, first=0.0, rate=22050):
    (rng, x, times), s = ((np.random.default_rng(3), np.zeros(round(seconds * rate)), np.arange(first, seconds - 0.05, 60 / bpm)), np.arange(round(0.2 * rate)) / rate)
    kick, hat = (0.8 * np.sin(2 * np.pi * (50 * s + 5 * (1 - np.exp(-s * 30)))) * np.exp(-s * 18), 0.12 * rng.standard_normal(len(s)) * np.exp(-s * 70))
    for t in times:
        for sound, at in ((kick, t), (hat, t + 30 / bpm)):
            a = round(at * rate)
            x[a:a + len(s)] += sound[:max(0, len(x) - a)]
    return (x, times)
@pytest.fixture(scope='session')
def long_film(make_video):
    return ((frames := [f for k in range(6) for f in np.roll(np.array(moving(96, 320, 180, start=0)), 37 * k, axis=3) * np.uint8(1) // (1 + k % 2) + 9 * k]), make_video([f.astype(
      np.uint8) for f in frames], _clip_FPS, audio="aevalsrc='sin(2*PI*300*t)*(0.01+0.5*between(t,8,12)+0.2*between(t,18,21))'"))[-1]
@needs_ffmpeg
def test_clip_finds_the_loud_parts_and_cuts_them_exactly(long_film, tmp_path, capsys):
    assert cli.main(['clip', str(long_film), '--out', str(tmp_path / '片段'), '--count', '2', '--seconds', '4']) == 0
    r = json.loads((tmp_path / '片段/clips_report.json').read_text(encoding='utf-8'))
    a, b = r['clips']
    assert (7 <= a['start_s'] <= 9 and 11 <= a['end_s'] <= 13 and (b['start_s'] < 21) and (b['end_s'] > 18) and (a['score'] >= b['score'] > 0)) and (a['end_s'] <= b['start_s'] or
      b['end_s'] <= a['start_s'])
    for c in (a, b):
        info = probe(tmp_path / '片段' / c['out_path'])
        assert abs(info['frames'] - (c['end_s'] - c['start_s']) * _clip_FPS) <= 1 and info['audio_codec'] == 'aac' and ('dB' in c['reason'])
    assert r['forecast']['status'] == 'UNVERIFIED'
    _ = ((got := next(iter(decode(tmp_path / '片段' / a['out_path'], 320, 180, count=1))).astype(int)), (want := next(iter(decode(long_film, 320, 180, start=round(a['start_s'] *
      _clip_FPS), count=1)))))
    assert np.abs(got - want).mean() < 4
    capsys.readouterr()
@needs_ffmpeg
def test_clip_uses_words_and_never_cuts_through_one(make_video, tmp_path):
    _ = ((film := make_video(moving(120, 160, 90) * 4, _clip_FPS)), (slow := [{'word': 'calm', 'start_s': t, 'end_s': t + 0.4, 'segment_id': 'a', 'line_idx': i} for i, t in
      enumerate(np.arange(0, 14, 1.5).tolist())]), (fast := [{'word': w, 'start_s': 14.2 + 0.3 * i, 'end_s': 14.45 + 0.3 * i, 'segment_id': 'b', 'line_idx': 0} for i, w in
      enumerate(['the', 'secret'] + ['words'] * 10)]), (words := Words(timing_source='manual', words=[*slow, *fast])), (r := clipper.clip(film, tmp_path, count=1, seconds=4,
      words=words, keywords=['secret'])))
    c, = r['clips']
    assert (c['start_s'] < 14.5 and c['end_s'] > 16 and ('secret' in c['reason']) and ('words per second' in c['reason'])) and (not any(w.start_s < t < w.end_s for w in
      words.words for t in (c['start_s'], c['end_s'])))
def test_keywords_are_whole_latin_words_and_run_across_chinese_characters():
    def words(*x):
        return Words(timing_source='manual', words=[{'word': w, 'start_s': i, 'end_s': i + 0.5, 'segment_id': 'a'} for i, w in enumerate(x)]).words
    assert clipper.keyword_times(words('show', 'how,', 'HOW'), ['how']) == [(1, 'how'), (2, 'how')] and clipper.keyword_times(words('這', '是', '秘', '密', '。A'), ['秘密']) == [(
      2, '秘密')]
@needs_ffmpeg
def test_clip_copy_silence_and_errors(long_film, make_video, tmp_path, capsys):
    r = clipper.clip(long_film, tmp_path / 'copy', count=1, seconds=4, copy=True)
    assert 'keyframe' in r['notes'][0] and probe(tmp_path / 'copy/clip_01.mp4')['codec'] == 'h264'
    _ = ((silent := make_video(moving(72, 160, 90))), (r := clipper.clip(silent, tmp_path / 'silent', count=5, seconds=1)))
    assert (len(r['clips']) < 5 and 'without overlap' in r['notes'][0] and ('no sound' in r['notes'][-1]) and (probe(tmp_path / 'silent/clip_01.mp4')['channels'] == 0)) and (
      cli.main(['clip', str(silent), '--out', str(tmp_path / 'x')]) == 1 and 'shorter than one clip' in capsys.readouterr().err and (not (tmp_path / 'x').exists())) and (cli.main(
      ['clip', str(silent), '--out', str(tmp_path), '--keywords', 'a']) == 1 and '--words' in capsys.readouterr().err)
def test_shot_changes_do_not_depend_on_the_blocks(monkeypatch):
    _ = ((rng := np.random.default_rng(0)), (looks := [cv2.resize(rng.integers(0, 255, (9, 16), np.uint8), (144, 80), interpolation=cv2.INTER_CUBIC) for _ in range(5)]), (
      cuts := [500, 1022, 1025 + 4, 2050]), (film := [looks[sum(i >= c for c in cuts)] for i in range(2200)]), monkeypatch.setattr(clipper, 'decode', lambda *a, **k: iter(film))
      )
    assert clipper.shot_changes('x', {'width': 160, 'height': 90}) == cuts
def test_the_path_ignores_jitter_follows_slowly_and_jumps_at_a_cut():
    _ = ((rng := np.random.default_rng(1)), (still := (500 + rng.uniform(-20, 20, 240))), (p := reframe.smooth(still, 24, dead=36)))
    assert np.ptp(p) < 12 and np.abs(np.diff(p)).max() < 1 < np.abs(np.diff(still)).max()
    _ = ((walk := np.r_[np.full(48, 300.0), np.full(120, 700.0)]), (p := reframe.smooth(walk, 24, dead=36)))
    assert np.all(np.diff(p) >= 0) and np.diff(p).max() < 0.1 * 400 and (abs(p[-1] - 664) < 1)
    p = reframe.smooth(walk, 24, dead=36, cuts=(48,))
    assert p[47] == 300 and p[48] == 700
def _clip_scene(n, w=640, h=360, x=lambda i: 150 + 2 * i):
    return ((back := (moving(1, w, h)[0] // 4).astype(np.uint8)), [cv2.circle(back.copy(), (round(x(i)), h // 2), 40, (240, 220, 200), -1) for i in range(n)])[-1]
def ball(film, w, h):
    return [float(np.nonzero(f > 150)[1].mean()) for f in decode(film, w, h, gray=True)]
@needs_ffmpeg
def test_reframe_is_9_16_smooth_and_keeps_the_sound(make_video, tmp_path, capsys):
    (film, out), rng = ((make_video(_clip_scene(96), _clip_FPS, audio='sine=frequency=440'), tmp_path / '直式.mp4'), np.random.default_rng(5))
    def shaky(gray):
        return [(int(np.nonzero(gray > 150)[1].mean() - 40 + rng.integers(-12, 13)), 140, 80, 80)]
    _ = ((r := reframe.reframe(film, out, width=540, height=960, faces=shaky)), (info := probe(out)))
    assert ((info['width'], info['height'], info['frames'], info['fps'], info['audio_codec']) == (540, 960, 96, '24/1', 'aac') and info['width'] * 16 == info['height'] * 9) and (
      r['looks']['face'] == 24 and r['travel']['smoothed'] < r['travel']['wanted'] and (r['largest_step'] < 0.04)) and all(100 < x < 440 for x in ball(out, 540, 960))
    def sound(p):
        return np.frombuffer(_clip_run([_clip_tool('ffmpeg'), '-v', 'error', '-i', str(p), '-map', '0:a:0', '-ac', '1', '-f', 's16le', '-']).stdout, '<i2')
    a, b = (sound(film), sound(out))
    assert abs(len(a) - len(b)) <= 1024 and np.array_equal(a[:90000], b[:90000])
@needs_ffmpeg
def test_without_a_face_the_crop_follows_what_moves(make_video, tmp_path, capsys):
    film = make_video(_clip_scene(72, x=lambda i: 120 + 5 * i), 24)
    assert cli.main(['reframe', str(film), '--out', str(tmp_path / 'v.mp4'), '--size', '270x480', '--report', str(tmp_path / 'r.json')]) == 0
    r = json.loads((tmp_path / 'r.json').read_text(encoding='utf-8'))
    assert (r['looks']['motion'] > 10 and r['looks']['face'] == 0 and (len(r['path']) == 72) and (r['path'][-1] - r['path'][0] > 150) and (r['audio'] == '')
      ) and 'path' not in json.loads(capsys.readouterr().out)
@needs_ffmpeg
def test_reframe_jumps_at_a_shot_change_and_takes_tall_and_ntsc_films(make_video, tmp_path):
    _ = ((other := [255 - f for f in _clip_scene(36, x=lambda i: 520)]), (r := reframe.reframe(make_video(_clip_scene(36, x=lambda i: 120) + other, 24), tmp_path / 'a.mp4',
      width=270, height=480, faces=lambda g: [(80, 140, 80, 80)] if g.mean() < 128 else [(480, 140, 80, 80)])))
    assert r['shot_changes'] == [36] and r['path'][35] < 200 < 500 < r['path'][36] and (r['largest_step'] < 0.001)
    tall = make_video(_clip_scene(24, 180, 640, x=lambda i: 90), 24)
    assert reframe.reframe(tall, tmp_path / 'b.mp4', width=270, height=480)['crop'] == [180, 320]
    _ = ((ntsc := (tmp_path / 'ntsc.mp4')), _clip_run([_clip_tool('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i', 'testsrc2=s=320x180:r=30000/1001:d=2', '-pix_fmt', 'yuv420p', str(
      ntsc)]))
    assert reframe.reframe(ntsc, tmp_path / 'c.mp4', width=270, height=480)['fps'] == probe(ntsc)['fps'] == '30000/1001'
@needs_ffmpeg
def test_phone_films_with_a_changing_frame_rate_stay_in_time(make_video, tmp_path):
    film, vfr = (make_video(_clip_scene(96), 24, audio='sine=frequency=440'), tmp_path / 'phone.mp4')
    _clip_run([_clip_tool('ffmpeg'), '-v', 'error', '-i', str(film), '-vf', "select='lt(n,48)+not(mod(n,3))'", '-fps_mode', 'vfr', '-c:a', 'copy', str(vfr)])
    assert not probe(vfr)['cfr']
    r = reframe.reframe(vfr, tmp_path / 'v.mp4', width=270, height=480)
    num, den = map(int, r['fps'].split('/'))
    assert abs(r['frames'] * den / num - 4) < 0.15 and probe(tmp_path / 'v.mp4')['cfr']
def test_reframe_refuses_other_shapes_and_overwriting(tmp_path):
    for args, text in (((tmp_path / 'a.mp4', tmp_path / 'b.mp4', 1080, 1080), '9:16'), ((tmp_path / 'a.mp4', tmp_path / 'a.mp4', 1080, 1920), 'replace')):
        with pytest.raises(ValueError, match=text):
            reframe.reframe(*args[:2], width=args[2], height=args[3])
def portrait(w=640, h=360, x=420):
    from skimage import data
    _ = ((face := cv2.resize(data.astronaut()[..., ::-1][:300, 60:360], (h * 2 // 3, h * 2 // 3), interpolation=cv2.INTER_AREA)), (out := np.full((h, w, 3), 110, np.uint8)))
    out[60:60 + len(face), x - len(face) // 2:x - len(face) // 2 + len(face)] = face
    return out
@needs_ffmpeg
def test_the_built_in_detector_finds_a_real_face_or_says_that_it_is_missing(make_video, tmp_path, capsys):
    _ = ((film := make_video([portrait(x=400 + i // 4) for i in range(48)], 24)), (r := reframe.reframe(film, tmp_path / 'v.mp4', width=270, height=480)))
    if face_detector():
        assert (r['face_detector'] != 'missing' and r['looks']['face'] > 0 and (abs(r['path'][-1] - 411) < 40)) and cover_picker.covers(film, tmp_path / 'c', count=1, faces=True)[
          'covers'][0]['face'] > 0.01
    else:
        assert r['face_detector'] == 'missing' and r['looks']['face'] == 0
@needs_ffmpeg
@pytest.mark.parametrize('bpm, first', [(120, 0.0), (120, 0.33), (90, 0.2), (174, 0.1)])
def test_beats_of_a_drum_track(bpm, first, tmp_path):
    x, kicks = drums(bpm, 20, first)
    _ = ((b := beatsync.find_beats(wav(tmp_path / '鼓.wav', x))), (off := [min(abs(t - k) for k in kicks) for t in b.beats]), print(
      f'{bpm} BPM from {first} s: measured {b.bpm}, largest error ' + f'{max(off) * 1000:.1f} ms, mean {np.mean(off) * 1000:.1f} ms, ' + f'{len(b.beats)} of {len(kicks)}'))
    assert abs(b.bpm - bpm) < 0.5 and max(off) < 0.02 and (len(kicks) - 2 <= len(b.beats) <= len(kicks)) and (b.confidence > 0.3)
@needs_ffmpeg
def test_music_without_a_beat_is_an_error(tmp_path, capsys):
    t = np.arange(22050 * 5) / 22050
    for x, text in ((0 * t, 'silent'), (t[:22050], 'shorter')):
        assert cli.main(['beatsync', str(wav(tmp_path / 'm.wav', x)), '--out', str(tmp_path / 'b.json')]) == 1 and text in capsys.readouterr().err
    assert not (tmp_path / 'b.json').exists()
def shots(*frames):
    at, out = (0, [])
    for i, n in enumerate(frames):
        out.append(ShotTime(id=f's{i}', first=at, last=at + n - 1))
        at += n
    return out
def test_snapping_keeps_the_film_whole():
    _ = ((beats := [i * 0.5 for i in range(20)]), (new := beatsync.snap_cuts_to_beats(shots(22, 29, 41, 28), beats)))
    assert ([s.first for s in new] == [0, 24, 48, 96] and new[-1].last == 119) and beatsync.snap_cuts_to_beats(shots(18, 30), [2.0]) == tuple(shots(18, 30)) and (
      beatsync.snap_cuts_to_beats(shots(22, 29), beats, 0) == tuple(shots(22, 29)))
    rng = np.random.default_rng(0)
    for _ in range(300):
        _ = ((old := shots(*rng.integers(1, 40, 12))), (new := beatsync.snap_cuts_to_beats(old, sorted(rng.uniform(0, 12, 25)), 0.25)))
        assert (new[0].first == 0 and new[-1].last == old[-1].last and all((b.first == a.last + 1 for a, b in zip(new, new[1:])))) and (all(s.frames >= 1 for s in new) and all((
          abs(a.first - b.first) <= 6 for a, b in zip(old, new))) and ([s.id for s in new] == [s.id for s in old]))
    with pytest.raises(ValueError, match='gaps'):
        beatsync.snap_cuts_to_beats(shots(5, 5)[1:], beats)
@needs_ffmpeg
def test_a_brief_is_moved_onto_a_120_bpm_track(tmp_path, capsys):
    data = json.loads(DEMO.read_text(encoding='utf-8'))
    for s, x in zip((*data['hooks'], *data['shots']), (1.9, 1.9, 1.3, 1.7, 1.1)):
        s['seconds'] = x
    _ = ((tmp_path / 'brief.json').write_text(json.dumps(data), encoding='utf-8'), (music := wav(tmp_path / 'm.wav', drums(120, 12)[0])), (args := ['beatsync', str(music),
      '--out', str(tmp_path / 'beats.json'), '--brief', str(tmp_path / 'brief.json')]))
    assert cli.main([*args, '--brief-out', str(tmp_path / 'new.json')]) == 0
    r, (old, new) = (json.loads(capsys.readouterr().out), (resolve_timing(Brief.model_validate_json((tmp_path / n).read_bytes()), 'AB') for n in ('brief.json', 'new.json')))
    assert (abs(r['bpm'] - 120) < 0.5 and all(c['on_beat'] and c['to_frame'] % 12 in (0, 1, 11) for c in r['cuts'])) and (all(new[v].total_frames == old[v].total_frames for
      v in 'AB') and new['A'].starts == new['B'].starts == [0, *(c['to_frame'] for c in r['cuts'])]) and (beatsync.Beats.model_validate_json((tmp_path / 'beats.json').read_bytes(
      )).bpm == r['bpm'])
    with pytest.raises(SystemExit):
        cli.main(args)
@needs_ffmpeg
def test_five_covers_are_sharp_different_and_not_black(make_video, tmp_path, capsys):
    frames = []
    for k in range(6):
        look = np.roll(moving(1, 540, 960, start=6 * k)[0], (k * 111, k * 70), axis=(0, 1)) // (1 + k % 2)
        frames += [look] * 24 + [cv2.GaussianBlur(look, (0, 0), 5)] * 8 + [np.zeros_like(look)] * 4 + [np.full_like(look, 120)] * 4
    film = make_video(frames, 24)
    assert cli.main(['covers', str(film), '--out', str(tmp_path / '封面'), '--title', 'LIGHT 2026']) == 0
    r = json.loads((tmp_path / '封面/covers_report.json').read_text(encoding='utf-8'))
    assert (len(r['covers']) == 5 and r['left_out']['black'] == r['left_out']['blank'] == 24 and (r['left_out']['blurred'] >= 40) and (r['notes'] == [])) and (all(c['frame']
      % 40 < 24 for c in r['covers']) and len({c['frame'] // 40 for c in r['covers']}) == 5) and ([c['score'] for c in r['covers']] == sorted((c['score'] for c in r['covers']),
      reverse=True))
    pictures = [read_image(tmp_path / '封面' / c['file']) for c in r['covers']]
    assert {p.shape for p in pictures} == {(960, 540, 3)} and all(c['file'].endswith('.png') for c in r['covers'])
    print('covers:', [(c['frame'], c['laplacian'], c['score']) for c in r['covers']])
    assert min((np.abs(a.astype(int) - b).mean() for i, a in enumerate(pictures) for b in pictures[:i])) > 10
    _ = ((with_title := read_image(tmp_path / '封面' / r['covers'][0]['titled'])), (changed := (np.abs(with_title.astype(int) - pictures[0]).max(axis=2) > 20)))
    assert 0.005 < changed.mean() < 0.4 and (not changed[:100].any())
@needs_ffmpeg
def test_a_still_film_gives_fewer_covers_and_says_so(make_video, tmp_path):
    r = cover_picker.covers(make_video(moving(1, 160, 90) * 48, 24), tmp_path)
    assert len(r['covers']) == 1 and 'only 1' in r['notes'][0]
    with pytest.raises(ValueError, match='black or blank'):
        cover_picker.covers(make_video([np.zeros((90, 160, 3), np.uint8)] * 24, 24), tmp_path)
def test_faces_box_format():
    find = haar()
    if find:
        (x, y, w, h), = find(cv2.cvtColor(portrait(), cv2.COLOR_BGR2GRAY))
        assert 340 < x + w / 2 < 480 and w == h
FLOWS, STILL, VIDEO = (ROOT / 'examples/comfy_workflows', {'prompt': '6.inputs.text', 'negative_prompt': '7.inputs.text', 'seed': '3.inputs.seed', 'width': '5.inputs.width',
  'height': '5.inputs.height'}, {'prompt': '6.inputs.text', 'negative_prompt': '7.inputs.text', 'seed': '3.inputs.seed', 'width': '55.inputs.width', 'height': '55.inputs.height',
  'frames': '55.inputs.length', 'image': '52.inputs.image'})
def still(**kw):
    return _comfy_custom_JobSpec(**{'id': 'a', 'project': 'p', 'kind': 'image', 'prompt': 'a boat', 'seed': 9, 'width': 64, 'height': 96, 'params': {'workflow': str(
      FLOWS / 'text_to_image_api.json'), 'bind': STILL}, **kw})
def _comfy_custom_video(frames, **kw):
    return _comfy_custom_JobSpec(**{'id': 'v', 'project': 'p', 'kind': 'video', 'prompt': 'wind', 'width': 64, 'height': 96, 'num_frames': 9, 'frames': StartEndFrameSpec.lock(
      frames[0]), 'params': {'workflow': str(FLOWS / 'image_to_video_api.json'), 'bind': VIDEO, 'frame_step': 4}, **kw})
@pytest.fixture
def _comfy_custom_comfy(tmp_path, monkeypatch):
    _ = ((known := {n['class_type']: {} for f in FLOWS.glob('*.json') for n in json.loads(f.read_text(encoding='utf-8')).values()}), (seen := {'known': known, 'log': [], 'graph':
      None, 'auth': set(), 'running': [], 'outputs': {}, 'files': {}}), (rng := np.random.default_rng(1)))
    for i in range(9):
        _ = (write_image(tmp_path / f'{i}.png', rng.integers(0, 255, (96, 64, 3), np.uint8)), seen['files'].__setitem__(f'{i}.png', (tmp_path / f'{i}.png').read_bytes()))
    seen['outputs'] = {'9': {'images': [{'filename': f'{i}.png', 'subfolder': '', 'type': 'output'} for i in range(9)]}, '20': {'images': [{'filename': '0.png', 'type': 'temp'}]}}
    class H(BaseHTTPRequestHandler):
        def reply(self, body):
            _ = (seen['log'].append(self.path.split('?')[0]), seen['auth'].add(self.headers.get('Authorization')), self.send_response(200), self.end_headers(), self.wfile.write(
              body if isinstance(body, bytes) else json.dumps(body).encode()))
        def do_POST(self):
            body = self.rfile.read(int(self.headers['Content-Length']))
            if self.path == '/prompt':
                seen['graph'] = json.loads(body)['prompt']
            self.reply({'prompt_id': 'p1', 'node_errors': {}})
        def do_GET(self):
            if self.path == '/queue':
                self.reply({'queue_running': [[0, i, {}] for i in seen['running']], 'queue_pending': []})
            elif self.path == '/object_info':
                self.reply(seen['known'])
            elif self.path.startswith('/history'):
                self.reply({'p1': {'status': {'status_str': 'success'}, 'outputs': seen['outputs']}})
            else:
                self.reply(next((v for k, v in seen['files'].items() if f'filename={k}&' in self.path)))
        def log_message(self, *a):
            pass
    _ = ((s := ThreadingHTTPServer(('127.0.0.1', 0), H)), threading.Thread(target=s.serve_forever, daemon=True).start(), monkeypatch.setenv('REELFORGE_COMFY_LOCAL_URL',
      f'http://127.0.0.1:{s.server_port}'))
    yield seen
    _ = (s.shutdown(), s.server_close())
def test_values_are_put_into_a_copy_of_the_workflow(tmp_path, frame_files):
    _ = ((meta := ComfyCustomBackend(tmp_path).plan(_comfy_custom_video(frame_files)).metadata), (g := meta['workflow']))
    assert (g['6']['inputs']['text'], g['3']['inputs']['seed'], g['55']['inputs']['width'], g['55']['inputs']['length']) == ('wind', 0, 64, 9) and g['7']['inputs'][
      'text'].startswith('static') and (g['52']['inputs']['image'].startswith('reelforge_') and '首幀' not in json.dumps(g, ensure_ascii=False) and (meta['not_bound'] == ['fps']))
    both = {**STILL, 'prompt': ['6.inputs.text', '7.inputs.text']}
    del both['negative_prompt']
    g = ComfyCustomBackend(tmp_path).plan(still(params={**still().params, 'bind': both})).metadata['workflow']
    assert g['6']['inputs']['text'] == g['7']['inputs']['text'] == 'a boat'
@pytest.mark.parametrize('bind, word', [({'prompt': '99.inputs.text'}, 'no node 99'), ({'prompt': '6.inputs.words'}, 'no input words; it has text, clip'), ({'prompt': '6.text'},
  'is not'), ({'mood': '6.inputs.text'}, 'unknown value mood'), ({'prompt': '3.inputs.seed'}, 'holds int, expected text'), ({'seed': '6.inputs.text'},
  'holds str, expected a number'), ({'prompt': '6.inputs.clip'}, 'connected to node 4'), ({'seed': '3.inputs.seed', 'fps': '3.inputs.seed'}, 'already bound to seed'), ({'image':
  '6.inputs.text'}, 'no start frame'), ({'seed': 3}, 'bind')])
def test_wrong_bindings_are_found_offline(tmp_path, bind, word):
    with pytest.raises(BackendError, match=word):
        ComfyCustomBackend(tmp_path).plan(still(params={**still().params, 'bind': bind}))
def test_wrong_files_and_frames_are_found_offline(tmp_path, frame_files):
    b = ComfyCustomBackend(tmp_path)
    for name, text, word in (('a', '{"nodes": [], "links": []}', 'Export \\(API\\)'), ('b', '{', 'not JSON'), ('c', '[]', 'no nodes'), ('d', '{"1": {"inputs": {}}}',
      'without class_type')):
        (tmp_path / name).write_text(text, encoding='utf-8')
        with pytest.raises(BackendError, match=word):
            b.plan(still(params={'workflow': str(tmp_path / name)}))
    with pytest.raises(BackendError, match='cannot read the workflow'):
        b.plan(still(params={'workflow': 'nowhere.json'}))
    no_image = {k: v for k, v in VIDEO.items() if k != 'image'}
    with pytest.raises(BackendError, match='bind has no image'):
        b.plan(_comfy_custom_video(frame_files, params={**_comfy_custom_video(frame_files).params, 'bind': no_image}))
    with pytest.raises(BackendError, match='4n\\+1'):
        b.plan(_comfy_custom_video(frame_files, num_frames=8))
    assert native('custom', 'video', {'frame_step': 4}, 48, 24) == (49, 24) and native('custom', 'video', {}, 48, 24) == (48, 24)
def test_a_missing_node_stops_before_anything_is_sent(_comfy_custom_comfy, tmp_path, frame_files):
    del _comfy_custom_comfy['known']['Wan22ImageToVideoLatent'], _comfy_custom_comfy['known']['KSampler']
    with pytest.raises(BackendError, match='lacks 2 node types: KSampler \\(node 3\\); Wan22ImageToVideoLatent \\(node 55\\)'):
        ComfyCustomBackend(tmp_path / 'o').submit(_comfy_custom_video(frame_files))
    assert _comfy_custom_comfy['log'] == ['/queue', '/object_info']
    _comfy_custom_comfy['known'].clear()
    with pytest.raises(BackendError, match='gave no node list'):
        ComfyCustomBackend(tmp_path / 'o').submit(_comfy_custom_video(frame_files))
@needs_ffmpeg
def test_pictures_become_a_clip_and_a_busy_queue_is_respected(_comfy_custom_comfy, tmp_path, frame_files, monkeypatch):
    _ = (monkeypatch.setenv('REELFORGE_COMFY_TOKEN', 'remote-only'), (b := ComfyCustomBackend(tmp_path / 'o', poll_s=0.01)), _comfy_custom_comfy.__setitem__('running', ['x']))
    with pytest.raises(BackendError, match='already has 1 jobs'):
        b.submit(_comfy_custom_video(frame_files))
    _ = (_comfy_custom_comfy.__setitem__('running', []), (info := probe(b.submit(_comfy_custom_video(frame_files)).outputs[0])))
    assert ((info['frames'], info['width'], info['height']) == (9, 64, 96) and _comfy_custom_comfy['auth'] == {None}) and (_comfy_custom_comfy['log'].index('/object_info') <
      _comfy_custom_comfy['log'].index('/upload/image') < _comfy_custom_comfy['log'].index('/prompt') and _comfy_custom_comfy['graph']['55']['inputs']['length'] == 9) and (
      read_image(b.submit(still()).outputs[0]).shape == (96, 64, 3))
    with pytest.raises(BackendError, match='got 9 frames, expected 13'):
        b.submit(_comfy_custom_video(frame_files, num_frames=13))
    _comfy_custom_comfy['outputs']['11'] = _comfy_custom_comfy['outputs']['9']
    with pytest.raises(BackendError, match='nodes 9, 11 all saved something'):
        b.submit(_comfy_custom_video(frame_files))
    assert b.submit(_comfy_custom_video(frame_files, params={**_comfy_custom_video(frame_files).params, 'output': '9'})).status == 'succeeded'
    _comfy_custom_comfy['outputs'] = {}
    with pytest.raises(BackendError, match='without a picture or video'):
        b.submit(_comfy_custom_video(frame_files))
@needs_ffmpeg
def test_a_video_file_is_brought_to_the_rate_of_the_job(_comfy_custom_comfy, tmp_path, frame_files, make_video):
    _ = (_comfy_custom_comfy['files'].__setitem__('../clip.mp4'.replace('/', '%2F'), make_video(moving(16, 128, 192), fps=16).read_bytes()), _comfy_custom_comfy.__setitem__(
      'outputs', {'30': {'gifs': [{'filename': '../clip.mp4', 'subfolder': '', 'type': 'output', 'format': 'video/h264-mp4'}]}}), (info := probe(ComfyCustomBackend(tmp_path / 'o',
      poll_s=0.01).submit(_comfy_custom_video(frame_files, num_frames=21)).outputs[0])))
    assert (info['frames'], info['fps'], info['width'], info['height']) == (21, '24/1', 128, 192) and (not (tmp_path / 'clip.mp4').exists())
@needs_ffmpeg
@needs_font
def test_cache_and_licence_in_the_pipeline(_comfy_custom_comfy, tmp_path, frame_files, make_video, monkeypatch):
    clip = make_video(moving(40, 540, 960), fps=24).read_bytes()
    _comfy_custom_comfy['files']['clip.mp4'], _comfy_custom_comfy['outputs'] = (clip, {'30': {'images': [{'filename': 'clip.mp4', 'subfolder': '', 'type': 'output'}], 'animated':
      [True]}})
    _ = ((flow := (tmp_path / 'flow.json')), flow.write_text((FLOWS / 'image_to_video_api.json').read_text(encoding='utf-8'), encoding='utf-8'))
    def run(rights, bind=VIDEO, submit=True, **kw):
        return ((shot := {'picture': 'p', 'cause': 'c', 'seconds': 1.5, 'kind': 'video', 'engine': 'custom', 'start': str(frame_files[0]), 'params': {'workflow': str(flow),
          'bind': bind, 'frame_step': 4, 'rights': rights}}), (fx := {'picture': 'p', 'cause': 'c', 'seconds': 1, 'params': {'effect': 'ribbons'}}), (start := [{'asset_id':
          'shot-02-start', 'commercial_use': 'allowed'}]), (r := Autopilot(brief(shots=[shot, fx], assets=start + kw.pop('assets', []), **kw), tmp_path / 'o', submit=submit).run()
          ), (r, next(s for s in r['stages'] if s['name'] == 'shots')['rendered']))[-1]
    r, _ = run({}, submit=False)
    assert r['status'] == 'WAITING' and '--submit' in r['stages'][-1]['waiting']['shot-02'] and (_comfy_custom_comfy['log'] == [])
    r, made = run({'model': 'SVD', 'license_id': 'nc', 'nc_restricted': True}, assets=[{'asset_id': 'shot-02', 'commercial_use': 'allowed'}])
    assert ('shot-02' in made and _comfy_custom_comfy['graph']['55']['inputs']['length'] == 37) and (r['error_code'] == 'RIGHTS_BLOCKED' and 'shot-02: commercial use forbidden' in
      r['stages'][-1]['detail'])
    a = {a['asset_id']: a for a in json.loads((tmp_path / 'o/provenance.json').read_text(encoding='utf-8'))['assets']}['shot-02']
    assert ((a['provider'], a['model'], a['license_id'], a['origin'], a['parents']) == ('custom', 'SVD', 'nc', 'generated', ['shot-02-start']) and len(a['workflow_sha256']) ==
      64) and run({'nc_restricted': True}, intended_use='noncommercial')[0]['status'] == 'HOLD'
    r, made = run({})
    assert r['error_code'] == 'RIGHTS_BLOCKED' and 'unknown' in r['stages'][-1]['detail'] and (made == [])
    r, made = run({'nc_restricted': False, 'license_id': 'Apache-2.0'})
    assert r['status'] == 'HOLD' and made == []
    flow.write_text(flow.read_text(encoding='utf-8').replace('"steps": 20', '"steps": 21'), encoding='utf-8')
    assert run({'nc_restricted': False})[1] == ['shot-02'] and run({'nc_restricted': False})[1] == []
    less = {k: v for k, v in VIDEO.items() if k != 'seed'}
    assert run({'nc_restricted': False}, less)[1] == ['shot-02']
    monkeypatch.setattr(cc, 'CACHE_VERSION', 2)
    assert run({'nc_restricted': False}, less)[1] == ['shot-02']
def test_the_examples_are_clean_and_generic():
    for f in FLOWS.glob('*.json'):
        g = json.loads(f.read_text(encoding='utf-8'))
        assert all(v[0] in g for n in g.values() for v in n['inputs'].values() if isinstance(v, list)) and all('YOUR_' in v for n in g.values() for v in n['inputs'].values() if
          isinstance(v, str) and v.endswith('.safetensors'))
BIND = {'prompt': '6.inputs.text', 'seed': '3.inputs.seed', 'width': '5.inputs.width', 'height': '5.inputs.height'}
def _comfy_once_job(**kw):
    return _comfy_once_JobSpec(**{'id': 'a', 'project': 'p', 'kind': 'image', 'prompt': 'a boat', 'seed': 9, 'width': 64, 'height': 96, **kw})
def custom(**kw):
    return _comfy_once_job(params={'workflow': str(ROOT / 'examples/comfy_workflows/text_to_image_api.json'), 'bind': BIND, 'output': '9'}, **kw)
class Comfy(ThreadingHTTPServer):
    daemon_threads = True
    def __init__(self, png):
        self.png, self.sent, self.queue, self.history, self.asked = (png, [], [], {}, [])
        self.answer, self.old, self.on_prompt = ('ok', False, lambda: None)
        _ = (super().__init__(('127.0.0.1', 0), Handler), threading.Thread(target=self.serve_forever, daemon=True).start(), setattr(self, 'url',
          f'http://127.0.0.1:{self.server_port}'))
    def finish(self, status='success'):
        for i in self.queue:
            self.history[i] = {'status': {'status_str': status, 'messages': []}, 'outputs': {n: {'images': [{'filename': 'x.png', 'type': 'output'}]} for n in ('save', '9')}}
        self.queue = []
class Handler(BaseHTTPRequestHandler):
    def reply(self, body, code=200):
        _ = (self.send_response(code), self.end_headers(), self.wfile.write(body if isinstance(body, bytes) else json.dumps(body).encode()))
    def do_POST(self):
        s, body = (self.server, json.loads(self.rfile.read(int(self.headers['Content-Length']))))
        if s.answer == '400':
            return self.reply({'error': 'bad node', 'node_errors': {}}, 400)
        _ = ((rid := (str(uuid.uuid4()) if s.old else body['prompt_id'])), s.sent.append(rid), s.queue.append(rid), s.on_prompt())
        if s.answer == '500':
            self.reply(b'gateway', 502)
        elif s.answer == 'html':
            self.reply(b'<html>')
        elif s.answer == 'ok':
            self.reply({'prompt_id': rid, 'number': 1, 'node_errors': {}})
        else:
            _ = self.reply({'prompt_id': rid, 'number': 1, 'node_errors': {'12': {'errors': [{'message': 'Value not in list'}]}}}) if s.answer == 'partly' else None
    def do_GET(self):
        s, path = (self.server, self.path.split('?')[0])
        s.asked.append(path)
        if path == '/queue':
            self.reply({'queue_running': [[0, i, {}] for i in s.queue], 'queue_pending': []})
        elif path.startswith('/history/'):
            _ = ((i := path.rpartition('/')[2]), self.reply({i: s.history[i]} if i in s.history else {}))
        elif path == '/object_info':
            self.reply({n: {'output_node': n in ('SaveImage', 'PreviewImage')} for n in ('KSampler', 'CheckpointLoaderSimple', 'EmptyLatentImage', 'CLIPTextEncode', 'VAEDecode',
              'SaveImage', 'PreviewImage')})
        else:
            self.reply(s.png)
    def log_message(self, *a):
        pass
@pytest.fixture
def start(tmp_path):
    _ = (write_image(tmp_path / 'x.png', np.full((96, 64, 3), 90, np.uint8)), (made := []))
    def make():
        return (made.append(Comfy((tmp_path / 'x.png').read_bytes())), made[-1])[-1]
    yield make
    for s in made:
        _ = (s.shutdown(), s.server_close())
@pytest.fixture
def _comfy_once_server(start):
    return start()
def remote(_comfy_once_server, out, **kw):
    return ComfyRemoteBackend(out, _comfy_once_server.url, 'secret-token', allow_loopback=True, **{'poll_s': 0.01, 'timeout_s': 0.1, **kw})
def note(out):
    return json.loads((out / 'a.comfy.json').read_text(encoding='utf-8'))['requests']
ENGINES = {'remote': (remote, _comfy_once_job), 'local': (lambda s, out, **kw: ComfyLocalBackend(out, s.url, **{'poll_s': 0.01, 'timeout_s': 0.1, **kw}), _comfy_once_job),
  'custom': (lambda s, out, **kw: ComfyCustomBackend(out, s.url, **{'poll_s': 0.01, 'timeout_s': 0.1, **kw}), custom)}
@pytest.mark.parametrize('name', ENGINES)
def test_after_a_timeout_the_same_run_is_fetched(_comfy_once_server, tmp_path, name):
    make, spec = ENGINES[name]
    with pytest.raises(BackendError, match='timed out'):
        make(_comfy_once_server, tmp_path / 'o').submit(spec())
    with pytest.raises(BackendError, match='timed out'):
        make(_comfy_once_server, tmp_path / 'o').submit(spec())
    _ = (_comfy_once_server.finish(), (r := make(_comfy_once_server, tmp_path / 'o').resume(spec())))
    assert (len(_comfy_once_server.sent) == 1 and r.metadata['prompt_id'] == _comfy_once_server.sent[0] and (read_image(r.outputs[0]).shape == (96, 64, 3))) and (make(
      _comfy_once_server, tmp_path / 'o').submit(spec()).status == 'succeeded' and len(_comfy_once_server.sent) == 1)
    _comfy_once_server.queue = ['of somebody else']
    if name != 'remote':
        with pytest.raises(BackendError, match='already has 1 jobs'):
            make(_comfy_once_server, tmp_path / 'o').submit(spec(seed=10))
def test_a_run_that_is_killed_right_after_sending_is_found_again(_comfy_once_server, tmp_path):
    _ = ((code := 'import sys; from reelforge.backends.base import JobSpec; from reelforge.backends.com'
      'fy_remote import ComfyRemoteBackend as B\nB(sys.argv[1], sys.argv[2], allow_loopback' '=True).submit(JobSpec.model_validate_json(sys.argv[3]))'), (ready := threading.Event(
      )), (p := subprocess.Popen([sys.executable, '-c', code, str(tmp_path / 'o'), _comfy_once_server.url, _comfy_once_job().model_dump_json()], cwd=ROOT)), setattr(
      _comfy_once_server, 'on_prompt', lambda: (ready.wait(30), p.kill(), p.wait(30))), ready.set())
    assert p.wait(60) != 0 and note(tmp_path / 'o')[0]['status'] == 'submitting'
    _ = (setattr(_comfy_once_server, 'on_prompt', lambda: None), _comfy_once_server.finish())
    assert remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job()).status == 'succeeded' and len(_comfy_once_server.sent) == 1
@pytest.mark.parametrize('name', ENGINES)
def test_a_workflow_that_is_refused_in_part_is_in_the_queue_and_not_sent_again(_comfy_once_server, tmp_path, name):
    (make, spec), _comfy_once_server.answer = (ENGINES[name], 'partly')
    with pytest.raises(BackendError, match='refused a part of the workflow.*Value not in list'):
        make(_comfy_once_server, tmp_path / 'o').submit(spec())
    assert [(r['status'], r['prompt_id']) for r in note(tmp_path / 'o')] == [('submitted', _comfy_once_server.sent[0])]
    with pytest.raises(BackendError, match='timed out'):
        make(_comfy_once_server, tmp_path / 'o').submit(spec())
    _comfy_once_server.finish()
    assert make(_comfy_once_server, tmp_path / 'o').submit(spec()).metadata['prompt_id'] == _comfy_once_server.sent[0] and len(_comfy_once_server.sent) == 1
def test_after_a_refusal_in_part_no_other_node_is_taken_for_the_result(_comfy_once_server, tmp_path):
    def spec(output):
        return _comfy_once_job(params={k: v for k, v in (custom().params | {'output': output}).items() if v})
    def go(output):
        return ENGINES['custom'][0](_comfy_once_server, tmp_path / 'o').submit(spec(output))
    _comfy_once_server.answer, _comfy_once_server.on_prompt = ('partly', _comfy_once_server.finish)
    with pytest.raises(BackendError, match='name the node of the result in params.output'):
        go('')
    for _ in range(2):
        with pytest.raises(BackendError, match='nobody said which node.*"output": "9"'):
            go('')
    assert not list((tmp_path / 'o').rglob('*.png')) and (go('9').status == 'succeeded' and len(_comfy_once_server.sent) == 1)
@pytest.mark.parametrize('second', ['SaveImage', 'PreviewImage', ''])
def test_when_the_answer_is_lost_too_the_result_is_not_guessed(_comfy_once_server, tmp_path, second):
    graph = json.loads((ROOT / 'examples/comfy_workflows/text_to_image_api.json').read_text(encoding='utf-8'))
    if second:
        graph['12'] = {'class_type': second, 'inputs': {'images': ['8', 0]}}
    (tmp_path / 'w.json').write_text(json.dumps(graph), encoding='utf-8')
    def go(**kw):
        return ENGINES['custom'][0](_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job(params={'workflow': str(tmp_path / 'w.json'), 'bind': BIND, **kw}))
    def only_node_9():
        _ = (_comfy_once_server.finish(), [run['outputs'].pop('save', None) for run in _comfy_once_server.history.values()])
    _comfy_once_server.answer, _comfy_once_server.on_prompt = ('lost', only_node_9)
    with pytest.raises(BackendError, match='may have arrived all the same'):
        go()
    if second:
        for _ in range(2):
            with pytest.raises(BackendError, match='may have refused a part.*"output": "9"'):
                go()
        assert not list((tmp_path / 'o').rglob('*.png'))
    assert go(**{'output': '9'} if second else {}).status == 'succeeded' and len(_comfy_once_server.sent) == 1
@pytest.mark.parametrize('answer', ['lost', '500', 'html'])
@pytest.mark.parametrize('old', [False, True])
def test_a_lost_answer_is_never_a_second_run(_comfy_once_server, tmp_path, answer, old):
    _comfy_once_server.answer, _comfy_once_server.old = (answer, old)
    with pytest.raises(BackendError, match='may have arrived all the same'):
        remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job())
    _ = (setattr(_comfy_once_server, 'answer', 'ok'), _comfy_once_server.finish())
    if not old:
        assert remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job()).metadata['prompt_id'] == _comfy_once_server.sent[0] and len(_comfy_once_server.sent) == 1
        return
    for _ in range(2):
        with pytest.raises(BackendError, match='neither in its history nor in its queue.*--force-resend a'):
            remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job())
    assert len(_comfy_once_server.sent) == 1
    with pytest.raises(BackendError, match='timed out'):
        remote(_comfy_once_server, tmp_path / 'o', force_resend=['a']).submit(_comfy_once_job())
    _comfy_once_server.finish()
    assert remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job()).metadata['prompt_id'] == _comfy_once_server.sent[1] and len(_comfy_once_server.sent) == 2
def test_an_older_server_gives_its_own_number(_comfy_once_server, tmp_path):
    _comfy_once_server.old = True
    with pytest.raises(BackendError, match='timed out'):
        remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job())
    assert note(tmp_path / 'o')[0]['prompt_id'] == _comfy_once_server.sent[0]
    _comfy_once_server.finish()
    assert remote(_comfy_once_server, tmp_path / 'o').resume(_comfy_once_job()).status == 'succeeded' and len(_comfy_once_server.sent) == 1
@pytest.mark.parametrize('change', [{'prompt': 'a train'}, {'seed': 10}])
def test_another_request_is_a_new_run_and_the_first_one_stays_on_record(_comfy_once_server, tmp_path, change):
    _ = (setattr(_comfy_once_server, 'on_prompt', _comfy_once_server.finish), [remote(_comfy_once_server, tmp_path / 'o').submit(spec) for spec in (_comfy_once_job(),
      _comfy_once_job(**change), _comfy_once_job(), _comfy_once_job(**change))])
    assert len(_comfy_once_server.sent) == 2
def test_another_server_is_not_asked_for_the_old_run(start, tmp_path):
    a, b = (start(), start())
    b.on_prompt = b.finish
    with pytest.raises(BackendError, match='timed out'):
        remote(a, tmp_path / 'o').submit(_comfy_once_job())
    remote(b, tmp_path / 'o').submit(_comfy_once_job())
    assert len(b.sent) == 1 and (not any(a.sent[0] in x for x in b.asked))
    a.finish()
    assert remote(a, tmp_path / 'o').submit(_comfy_once_job()).metadata['prompt_id'] == a.sent[0] and len(a.sent) == 1
def test_what_was_refused_or_failed_may_be_sent_again(_comfy_once_server, tmp_path):
    _comfy_once_server.answer = '400'
    with pytest.raises(BackendError, match='returned 400'):
        remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job())
    assert note(tmp_path / 'o') == []
    _comfy_once_server.answer, _comfy_once_server.on_prompt = ('ok', lambda: _comfy_once_server.finish('error'))
    with pytest.raises(BackendError, match='failed'):
        remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job())
    _comfy_once_server.on_prompt = lambda: None
    with pytest.raises(BackendError, match='timed out'):
        remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job())
    assert len(_comfy_once_server.sent) == 2
    _ = (_comfy_once_server.finish('error'), setattr(_comfy_once_server, 'on_prompt', _comfy_once_server.finish))
    assert remote(_comfy_once_server, tmp_path / 'o').resume(_comfy_once_job()) is None and (remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job()).status ==
      'succeeded' and len(_comfy_once_server.sent) == 3)
def test_a_run_that_fails_while_it_is_waited_for_is_not_sent_again_in_the_same_breath(_comfy_once_server, tmp_path):
    with pytest.raises(BackendError, match='timed out'):
        remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job())
    threading.Timer(0.5, _comfy_once_server.finish, ['error']).start()
    with pytest.raises(BackendError, match='failed'):
        remote(_comfy_once_server, tmp_path / 'o', timeout_s=30).submit(_comfy_once_job())
    assert len(_comfy_once_server.sent) == 1
def test_a_server_that_is_not_there_leaves_nothing_to_clear_up(_comfy_once_server, tmp_path):
    b = ComfyRemoteBackend(tmp_path / 'o', 'http://127.0.0.1:9', allow_loopback=True)
    with pytest.raises(BackendError, match='unreachable'):
        b.submit(_comfy_once_job())
    assert note(tmp_path / 'o') == []
def test_a_restarted_server_does_not_stop_a_job_that_was_fetched_once(_comfy_once_server, tmp_path):
    _ = (setattr(_comfy_once_server, 'on_prompt', _comfy_once_server.finish), remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job()), setattr(_comfy_once_server,
      'history', {}), remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job()))
    assert len(_comfy_once_server.sent) == 2
def test_the_record_is_on_disk_before_the_request_and_holds_no_address_or_token(_comfy_once_server, tmp_path):
    _ = ((seen := []), setattr(_comfy_once_server, 'on_prompt', lambda: (seen.extend(note(tmp_path / 'o')), _comfy_once_server.finish())), remote(_comfy_once_server,
      tmp_path / 'o').submit(_comfy_once_job()))
    assert [(r['status'], r['prompt_id']) for r in seen] == [('submitting', _comfy_once_server.sent[0])]
    text = (tmp_path / 'o/a.comfy.json').read_text(encoding='utf-8')
    assert 'secret-token' not in text and '127.0.0.1' not in text and (str(_comfy_once_server.server_port) not in text) and ('boat' not in text)
    (tmp_path / 'o/a.comfy.json').write_text('{', encoding='utf-8')
    with pytest.raises(BackendError, match='damaged'):
        remote(_comfy_once_server, tmp_path / 'o').submit(_comfy_once_job())
    assert len(_comfy_once_server.sent) == 1
def test_force_resend_reaches_the_engine_from_both_command_lines(_comfy_once_server, tmp_path, monkeypatch, capsys):
    _ = (monkeypatch.setenv('REELFORGE_COMFY_LOCAL_URL', _comfy_once_server.url), setattr(_comfy_once_server, 'on_prompt', _comfy_once_server.finish), (tmp_path / 'job.json')
      .write_text(_comfy_once_job().model_dump_json(), encoding='utf-8'))
    for args in ([], [], ['--force-resend', 'b']):
        assert cli.main(['submit', 'comfy_local', str(tmp_path / 'job.json'), '--out', str(tmp_path / 'o'), *args]) == 0
    assert len(_comfy_once_server.sent) == 1 and cli.main(['submit', 'comfy_local', str(tmp_path / 'job.json'), '--out', str(tmp_path / 'o'), '--force-resend', 'a']) == 0 and (
      len(_comfy_once_server.sent) == 2)
def test_autopilot_fetches_instead_of_sending_again(_comfy_once_server, tmp_path, monkeypatch, frame_files):
    _ = (monkeypatch.setenv('REELFORGE_COMFY_LOCAL_URL', _comfy_once_server.url), monkeypatch.setattr(ComfyLocalBackend.__init__, '__kwdefaults__', {
      **ComfyLocalBackend.__init__.__kwdefaults__, 'timeout_s': 0.1, 'poll_s': 0.01}), monkeypatch.setattr(ComfyLocalBackend, '_upload', lambda *a: None), (shot := {'picture':
      'p', 'cause': 'c', 'seconds': 1.5, 'kind': 'video', 'engine': 'comfy_local', 'start': str(frame_files[0])}), (fx := {'picture': 'p', 'cause': 'c', 'seconds': 1, 'params': {
      'effect': 'ribbons'}}), (b := brief(width=720, height=1280, shots=[shot, fx], assets=[{'asset_id': 'shot-02-start', 'commercial_use': 'allowed'}])))
    def waiting(**kw):
        r = Autopilot(b, tmp_path / 'o', submit=True, **kw).run()
        assert r['stages'][-1]['name'] == 'shots', r['stages'][-1]['detail']
        return r['stages'][-1]['waiting']['shot-02']
    assert 'timed out' in waiting() and 'timed out' in waiting() and (len(_comfy_once_server.sent) == 1)
    _comfy_once_server.queue = []
    assert ('--force-resend shot-02' in waiting() and len(_comfy_once_server.sent) == 1) and ('timed out' in waiting(paid={'force_resend': ('shot-02',)}) and len(
      _comfy_once_server.sent) == 2)
_export_EVIL = 'a "b" <c> & \'d\' ]]> \x0b\ud800 雨&amp;\n'
def edit(**kw):
    (a, b), wavs = ((Media(name=n, url=u, frames=90, width=w, height=360) for n, u, w in (('A & B.mp4', 'media/A%20%26%20B.mp4', 640), ('b.mp4', 'media/b.mp4', 360))), [Stem(
      role=r, media=Media(name=f'{r}.wav', url=f'audio/{r}.wav', frames=70, channels=c)) for r, c in (('voiceover', 1), ('bed', 2), ('foley', 2))])
    return Edit(**{'name': _export_EVIL, 'fps': 24, 'width': 640, 'height': 360, 'total_frames': 70, 'stems': wavs, 'shots': (Shot(id=_export_EVIL, first=0, frames=31, trim=7,
      media=a), Shot(id='b', first=31, frames=1, trim=0, media=b), Shot(id='c', first=32, frames=38, trim=52, media=a)), **kw})
def cuts(e):
    return [(s.first, s.trim, s.frames, s.media.url) for s in e.shots]
DTD = {'fcpxml': (['resources', 'library'], {'version'}, set()), 'resources': (['format', 'asset'], set(), set()), 'format': ([], {'id'}, {'name', 'frameDuration', 'fieldOrder',
  'width', 'height', 'colorSpace'}), 'asset': (['media-rep'], {'id'}, {'name', 'uid', 'start', 'duration', 'hasVideo', 'format', 'hasAudio', 'videoSources', 'audioSources',
  'audioChannels', 'audioRate'}), 'media-rep': ([], {'src'}, {'kind', 'sig', 'suggestedFilename'}), 'library': (['event'], set(), {'location', 'colorProcessing'}), 'event': ([
  'project'], set(), {'name', 'uid'}), 'project': (['sequence'], set(), {'name', 'uid', 'id', 'modDate'}), 'sequence': (['spine'], {'format'}, {'duration', 'tcStart', 'tcFormat',
  'audioLayout', 'audioRate', 'renderFormat', 'keywords'}), 'spine': (['asset-clip'], set(), {'lane', 'offset', 'name', 'format'}), 'asset-clip': (['adjust-conform', 'asset-clip']
  , {'ref'}, {'lane', 'offset', 'name', 'start', 'duration', 'enabled', 'srcEnable', 'format', 'tcFormat', 'audioRole', 'videoRole'}), 'adjust-conform': ([], set(), {'type'})}
VALUES = {'srcEnable': {'all', 'audio', 'video'}, 'tcFormat': {'DF', 'NDF'}, 'kind': {'original-media', 'proxy-media'}, 'audioLayout': {'mono', 'stereo', 'surround'}, 'type': {
  'fit', 'fill', 'none'}}
def check_fcpxml(text):
    assert text.startswith('<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n<fcpxml version="1.10">')
    _ = ((root := ET.fromstring(text)), (ids := [x.get('id') for x in root.find('resources')]))
    assert len(set(ids)) == len(ids)
    fps = 1 / Fraction(root.find('resources/format').get('frameDuration')[:-1])
    def frames(value):
        assert re.fullmatch('\\d+(/\\d+)?s', value)
        n = Fraction(value[:-1]) * fps
        assert n.denominator == 1
        return int(n)
    for x in root.iter():
        children, needed, optional = DTD[x.tag]
        assert needed <= set(x.keys()) <= needed | optional, x.tag
        if x.tag != 'resources':
            order = [children.index(c.tag) for c in x]
            assert order == sorted(order)
        for k, v in x.items():
            assert v in VALUES.get(k, {v})
            _ = frames(v) if k in ('duration', 'start', 'offset', 'tcStart', 'frameDuration') else None
        if x.tag in ('asset-clip', 'sequence', 'asset'):
            assert x.get('ref', ids[0]) in ids and x.get('format', ids[0]) in ids
    assert [len(root.findall(p)) for p in ('library', 'library/event', 'library/event/project', './/sequence', 'library/event/project/sequence/spine')] == [1] * 5
    return (root, frames)
def read_fcpxml(text):
    root, frames = check_fcpxml(text)
    src, (shots, tracks) = ({a.get('id'): (a.find('media-rep').get('src'), frames(a.get('duration'))) for a in root.iter('asset')}, ([], {}))
    for c in root.find('.//spine'):
        start, n = (frames(c.get('start')), frames(c.get('duration')))
        assert start + n <= src[c.get('ref')][1] and c.get('srcEnable') == 'video'
        shots.append((frames(c.get('offset')), start, n, src[c.get('ref')][0]))
        for a in c.findall('asset-clip'):
            assert int(a.get('lane')) < 0 and a.get('srcEnable') == 'audio'
            tracks[a.get('name')] = (frames(a.get('offset')) - start + shots[-1][0], frames(a.get('duration')), src[a.get('ref')][0], a.get('audioRole'))
    return (shots, tracks, frames(root.find('.//sequence').get('duration')))
def read_otio(d):
    assert d['OTIO_SCHEMA'] == 'Timeline.1' and d['tracks']['OTIO_SCHEMA'] == 'Stack.1'
    out = {}
    for t in d['tracks']['children']:
        assert t['OTIO_SCHEMA'] == 'Track.1' and t['kind'] in ('Video', 'Audio')
        at, rows = (0, [])
        for c in t['children']:
            ref = c['media_reference']
            assert c['OTIO_SCHEMA'] == 'Clip.1' and ref['OTIO_SCHEMA'] == 'ExternalReference.1'
            (start, n), (_, have) = ([r[k]['value'] for k in ('start_time', 'duration')] for r in (c['source_range'], ref['available_range']))
            for r in (c['source_range'], ref['available_range']):
                assert r['OTIO_SCHEMA'] == 'TimeRange.1' and all(r[k]['OTIO_SCHEMA'] == 'RationalTime.1' and r[k]['rate'] == 24 for k in ('start_time', 'duration'))
            assert start == int(start) and start + n <= have
            rows.append((at, int(start), int(n), ref['target_url']))
            at += int(n)
        out[t['name']] = (t['kind'], rows, at)
    return out
def test_cuts_come_back_without_an_error_and_names_cannot_break_out():
    e = edit()
    shots, tracks, total = read_fcpxml(document(e))
    assert (shots == cuts(e) and total == 70) and tracks == {'voiceover': (0, 70, 'audio/voiceover.wav', 'dialogue'), 'bed': (0, 70, 'audio/bed.wav', 'music'), 'foley': (0, 70,
      'audio/foley.wav', 'effects')}
    back = read_otio(json.loads(json.dumps(otio(e))))
    assert back == {'picture': ('Video', cuts(e), 70), **{r: ('Audio', [(0, 0, 70, f'audio/{r}.wav')], 70) for r in ('voiceover', 'bed', 'foley')}}
    _ = ((root := ET.fromstring(document(e))), json.dumps(otio(e), ensure_ascii=False).encode())
    assert root.find('.//project').get('name') == root.find('.//spine/asset-clip').get('name') == e.name == otio(e)['name'] == _export_EVIL.replace('\x0b', '').replace('\ud800',
      '') and len(list(root.iter())) == len(list(ET.fromstring(document(e.model_copy(update={'name': 'x'}))).iter()))
@pytest.mark.parametrize('fps', [1, 15, 24, 25, 30, 48, 60])
def test_fcpxml_times_are_exact_at_every_rate(fps):
    assert read_fcpxml(document(edit(fps=fps)))[0] == cuts(edit())
@pytest.fixture
def _export_film(make_video, tmp_path):
    _ = ((d := (tmp_path / 'Private Client')), [(d / n).mkdir(parents=True) for n in ('one', 'two')])
    a, b = (d / 'one/clip & 雨.mp4', d / 'two/clip & 雨.mp4')
    return (shutil.copy(make_video(moving(40, 64, 36)), a), shutil.copy(make_video(moving(30, 36, 64)), b), [_export_run([_export_tool('ffmpeg'), '-v', 'error', '-f', 'lavfi',
      '-i', f'sine=frequency={hz}', '-t', str(seconds), '-metadata', f'comment={d}', str(d / f'{name}.wav')]) for name, seconds, hz in (('voice', 1.5, 300), ('bed', 2.5, 100), (
      'foley', 2.5, 900), ('short', 0.7, 200))], (d / 'words.json').write_text(json.dumps({'timing_source': 'manual', 'words': [{'word': 'Rain ', 'start_s': 0.1, 'end_s': 0.4,
      'segment_id': 's'}, {'word': 'falls', 'start_s': 0.4, 'end_s': 1, 'segment_id': 's'}]}), encoding='utf-8'), (table := (d / 'client.cube')), table.write_text(
      'LUT_3D_SIZE 2\n' + '\n'.join(f'{r} {g} {b}' for b in (0, 1) for g in (0, 1) for r in (0, 1)), encoding='utf-8'), (data := {'width': 64, 'height': 36, 'fps': 24,
      'total_frames': 60, 'audio': str(d / 'bed.wav'), 'look': {'lut': str(table), 'grain': 1}, 'cuts': [{'id': 's1', 'first': 0, 'last': 19, 'source': str(a), 'trim': 3}, {'id':
      's2', 'first': 20, 'last': 44, 'source': str(b), 'trim': 5, 'transition': {'kind': 'flash'}}, {'id': 's3', 'first': 45, 'last': 59, 'source': str(a), 'trim': 25, 'enter':
      'punch'}], 'cards': [{'text': 'Title', 'first': 2, 'last': 9, 'position': 'top'}, {'mode': 'karaoke', 'words': str(d / 'words.json'), 'first': 0, 'last': 59, 'preset':
      'bold_pop', 'second_line': '下雨'}]}), (f := (tmp_path / 'film.timeline.json')), f.write_text(json.dumps(data), encoding='utf-8'), (f, d))[-1]
@needs_ffmpeg
def test_the_export_is_complete_relative_and_honest(_export_film, tmp_path, capsys):
    (f, d), out = (_export_film, tmp_path / 'for the editor')
    args = ['export', str(f), '--out', str(out), '--voice', str(d / 'voice.wav'), '--bed', str(d / 'bed.wav'), '--foley', str(d / 'foley.wav')]
    assert cli.main(args) == 0
    r = json.loads(capsys.readouterr().out)
    assert r == json.loads((out / 'export_report.json').read_text(encoding='utf-8')) and r['files'] == {'otio': 'film.otio', 'fcpxml': 'film.fcpxml'}
    want, (shots, tracks, _), back = ([(0, 3, 20), (20, 5, 25), (45, 25, 15)], read_fcpxml((out / 'film.fcpxml').read_text(encoding='utf-8')), read_otio(json.loads((
      out / 'film.otio').read_text(encoding='utf-8'))))
    assert ([s[:3] for s in shots] == [s[:3] for s in back['picture'][1]] == want and [s[3] for s in shots] == [s[3] for s in back['picture'][1]]) and [(c['film'][0], c['source'][
      0], c['film'][1] - c['film'][0] + 1) for c in r['cuts']] == want and all(not re.match('[a-z]+:|/|\\.\\.', s[3]) for s in shots) and ([sha256_file(out / unquote(s[3])) for
      s in shots] == [sha256_file(c.source) for c in Timeline.model_validate_json(f.read_bytes()).cuts]) and (set(tracks) == {'voiceover', 'bed', 'foley'} and set(back) == {
      'picture', *tracks})
    for (_, _, url, _), hz in zip((tracks[k] for k in ('voiceover', 'bed', 'foley')), (300, 100, 900)):
        with wave.open(str(out / url)) as w:
            assert (w.getnframes(), w.getframerate()) == (120000, 48000)
            x = np.frombuffer(w.readframes(48000), '<i2').reshape(-1, w.getnchannels())[:, 0]
        assert abs(np.abs(np.fft.rfft(x)).argmax() - hz) <= 1
    assert (out / 'film.srt').read_text(encoding='utf-8') == '1\n00:00:00,100 --> 00:00:01,250\nRain falls\n' and r['subtitles'] == 'film.srt'
    lost = {x['feature'] for x in r['lost']}
    assert {'captions bold_pop', 'second caption line', 'text card', 'transition flash', 'transition punch', 'colour table', 'grain', 'sound mix'} <= lost and next(x for x in r[
      'lost'] if x['feature'] == 'fill and crop') == {'formats': 'otio', 'feature': 'fill and crop', 'detail': 'set these clips to fill the frame: s2'} and (r['lossless'] is
      False and set(r['opened_in'].values()) == {'not recorded'})
    for p in (p for p in out.rglob('*') if p.is_file()):
        raw = p.read_bytes()
        assert b'Private' not in raw and tmp_path.name.encode() not in raw, p.name
    before = {p: sha256_file(p) for p in out.rglob('*') if p.is_file()}
    assert cli.main(args) == 0 and before == {p: sha256_file(p) for p in before}
@needs_ffmpeg
def test_absolute_paths_only_on_request(_export_film, tmp_path, capsys):
    (f, d), out = (_export_film, tmp_path / 'o')
    assert cli.main(['export', str(f), '--out', str(out), '--to', 'fcpxml', '--bed', str(d / 'bed.wav'), '--absolute-paths']) == 0
    r, (shots, tracks, _) = (json.loads(capsys.readouterr().out), read_fcpxml((out / 'film.fcpxml').read_text(encoding='utf-8')))
    assert (r['paths'] == 'absolute' and [s[3] for s in shots] == [c.source.as_uri() for c in Timeline.model_validate_json(f.read_bytes()).cuts]) and (tracks['bed'][2] == (
      out / 'audio/bed.wav').as_uri() and (not (out / 'media').exists()) and (not (out / 'film.otio').exists()))
@needs_ffmpeg
def test_refusals_and_repeated_music(_export_film, tmp_path, capsys):
    f, d = _export_film
    for args, why in (([], 'needs separate tracks'), (['--to', 'aaf', '--bed', str(d / 'bed.wav')], 'unknown export format aaf; choose otio, fcpxml'), (['--bed', str(
      d / 'none.wav')], 'missing bed none.wav'), (['--to', ',', '--bed', str(d / 'bed.wav')], 'at least one format')):
        assert cli.main(['export', str(f), '--out', str(tmp_path / 'o'), *args]) == 1 and why in capsys.readouterr().err
    _ = ((tl := Timeline.model_validate_json(f.read_bytes())), (short := tl.model_copy(update={'total_frames': 20, 'cuts': tl.cuts[:1], 'cards': (), 'look': None})))
    with pytest.raises(ValueError, match='would be cut off'):
        export(short, tmp_path / 'o', stems={'voiceover': d / 'voice.wav'})
    _ = (export(tl, tmp_path / 'loop', stems={'bed': d / 'short.wav'}, loop=True), export(tl, tmp_path / 'once', stems={'bed': d / 'short.wav'}), (ends := []))
    for n in ('loop', 'once'):
        with wave.open(str(tmp_path / n / 'audio/bed.wav')) as w:
            _ = (w.setpos(96000), ends.append(np.abs(np.frombuffer(w.readframes(20000), '<i2')).max()))
    assert ends[0] > 1000 and ends[1] == 0
    silent = export(short.model_copy(update={'audio': None}), tmp_path / 'silent')
    assert silent['tracks'] == {} and silent['subtitles'] == '' and ([x['feature'] for x in silent['lost']] == ['picture size'])
@needs_ffmpeg
def test_a_clip_in_the_media_folder_is_never_overwritten(_export_film, tmp_path):
    f, d = _export_film
    tl = Timeline.model_validate_json(f.read_bytes())
    a, b = (tl.cuts[i].source for i in (0, 1))
    _ = ((mine := (tmp_path / 'o/media' / a.name)), mine.parent.mkdir(parents=True), shutil.copy(b, mine), (want := [sha256_file(a), sha256_file(b)]), (r := export(tl.model_copy(
      update={'audio': None, 'cuts': (tl.cuts[0], tl.cuts[1].model_copy(update={'source': mine}), tl.cuts[2])}), tmp_path / 'o')))
    assert [sha256_file(tmp_path / 'o/media' / c['media']) for c in r['cuts'][:2]] == want
@needs_ffmpeg
@needs_font
def test_autopilot_films_bring_their_own_tracks_and_words(tmp_path, capsys):
    _ = ((brief := json.loads((ROOT / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))), (voice := {'captions': {'preset': 'bold_pop'}, 'segments': [{'id': 'a',
      'shot_id': 'shot-02', 'text': 'Look here', 'provider': 'silent'}]}))
    brief |= {'width': 540, 'height': 960, 'voiceover': voice}
    from reelforge.pipeline.autopilot import Autopilot, Brief
    _ = ((pilot := Autopilot(Brief.model_validate(brief), tmp_path / 'o')), (r := pilot.run()))
    assert (tmp_path / 'o/film_A.timeline.json').is_file(), r['stages'][-1]['detail']
    assert cli.main(['export', str(tmp_path / 'o/film_A.timeline.json'), '--out', str(tmp_path / 'e')]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r['name'] == 'film_A' and r['tracks'] == {'voiceover': 'audio/voiceover.wav', 'bed': 'audio/bed.wav'} and (r['subtitles'] == 'film_A.srt')
    shots, _, total = read_fcpxml((tmp_path / 'e/film_A.fcpxml').read_text(encoding='utf-8'))
    assert ([(s[0], s[0] + s[2] - 1) for s in shots] == [(t.first, t.last) for t in pilot.timing['A'].shots] and total == probe(tmp_path / 'o/film_A.mp4')['frames']
      ) and 'captions bold_pop' in {x['feature'] for x in r['lost']}
MODEL, Q, _fal_KEY, EXACT = ('fal-ai/wan-25-preview/text-to-video', 'https://queue.fal.run/fal-ai/wan-25-preview/requests/r-1', 'id-1:s3cret', {'currency': 'USD', 'status':
  'complete', 'confidence': 'exact', 'cost_total': '0.250000000', 'items': [{'error': None}]})
SENT, _fal_CLIP = ({'request_id': 'r-1', 'status_url': f'{Q}/status', 'response_url': Q}, 'https://v3.fal.media/files/x/clip.mp4')
class Fal:
    def __init__(self, clip: bytes):
        self.calls = []
        self.price, self.post, self.status, self.result, self.file = ([EXACT], [SENT], [{'status': 'IN_QUEUE'}, {'status': 'COMPLETED'}], [{'video': {'url': _fal_CLIP}}], [clip])
        self.on_post = lambda: None
    def open(self, req, timeout):
        assert timeout
        url, kind = (req.full_url, None)
        host = url.split('/')[2]
        if host == 'api.fal.ai':
            kind = 'price'
        else:
            kind = ('post' if req.get_method() == 'POST' else 'status' if url.endswith('/status') else 'result') if host == 'queue.fal.run' else 'file'
        _ = (self.calls.append((kind, req)), self.on_post() if kind == 'post' else None, (answers := getattr(self, kind)), (got := (answers.pop(0) if len(answers) > 1 else
          answers[0])))
        if isinstance(got, Exception):
            raise got
        _ = ((r := io.BytesIO(got if isinstance(got, bytes) else json.dumps(got).encode())), setattr(r, 'headers', Message()))
        if isinstance(got, bytes):
            r.headers['Content-Length'] = str(len(got))
        return r
    def count(self, kind):
        return sum((k == kind for k, _ in self.calls))
def _fal_http(code, body=b'{}'):
    return urllib.error.HTTPError('https://x', code, 'x', Message(), io.BytesIO(body))
def _fal_job(id='shot-02', **kw):
    return ((params := ({'model': MODEL, 'input': {'duration': '5', 'aspect_ratio': '9:16'}} | kw.pop('params', {}))), _fal_JobSpec(**{'id': id, 'project': 'film', 'kind':
      'video', 'prompt': 'Waves break', 'num_frames': 48, 'fps': 24, 'params': params} | kw))[-1]
@pytest.fixture(scope='module')
def clip(make_video):
    return make_video(moving(125, 90, 160)).read_bytes()
@pytest.fixture
def fal(clip, monkeypatch):
    return ((f := Fal(clip)), monkeypatch.setattr(fal_video, '_open', f.open), monkeypatch.setenv('FAL_KEY', _fal_KEY), f)[-1]
@pytest.fixture
def make(tmp_path):
    return lambda **kw: FalVideoBackend(tmp_path / 'clips', sleep=lambda s: None, **{'max_usd': 1, **kw})
def rows():
    return json.loads(Ledger().path.read_text(encoding='utf-8'))['requests']
@pytest.mark.parametrize(
    "change, word",
    [
        ({"params": {"model": "fal-ai/wan/image-to-video"}}, "text-to-video endpoint"),
        ({"params": {"model": "../text-to-video"}}, "text-to-video endpoint"),
        ({"params": {"model": "https://evil.example/a/text-to-video"}}, "text-to-video endpoint"),
        ({"params": {"model": None}}, "text-to-video endpoint"),
        ({"params": {"input": {"duration": "5", "image_url": "x"}}}, "names files"),
        ({"params": {"input": {"duration": 5, "ref": ["https://a/b.png"]}}}, "names files"),
        ({"params": {"input": {"duration": 5, "ref": "data:image/png;base64,"}}}, "names files"),
        ({"params": {"input": {}}}, "length of the clip"),
        ({"params": {"input": {"duration": "1"}}}, "shot needs 2.00 s"),
        ({"params": {"input": {"duration": "5", "prompt": "x"}}}, "come from the shot"),
        ({"params": {"typo": 1}}, "unknown params"),
        ({"prompt": " "}, "prompt is empty"),
        ({"kind": "image"}, "cannot render kind image"),
    ],
)
def test_only_text_becomes_video(make, change, word):
    assert word in '; '.join(make().validate(_fal_job(**change))) and make().validate(_fal_job()) == [] == make().validate(_fal_job(params={'input': {}, 'seconds': 4}))
def test_keyframes_are_refused(make, frame_files):
    from reelforge.backends.base import StartEndFrameSpec
    assert 'from text only' in '; '.join(make().validate(_fal_job(frames=StartEndFrameSpec.lock(frame_files[0]))))
def test_plan_is_offline_and_auto_never_chooses_it(make, monkeypatch):
    r = make().plan(_fal_job()).metadata
    assert r['request'] == {'endpoint_id': MODEL, 'input': {'duration': '5', 'aspect_ratio': '9:16', 'prompt': 'Waves break'}} and (r['spent_usd'] == '0' and r['sent_before'] is
      None) and ('fal_video' not in autopilot.ENGINES['video'] and (not BACKENDS['fal_video'].free) and (_fal_ready('fal_video') is False)) and {x['check']: x['detail'] for x in
      doctor.keys()}['engine fal_video'].startswith('FAL_KEY not set')
    _ = (monkeypatch.setenv('FAL_KEY', _fal_KEY), (row := {x['check']: x for x in doctor.keys()}['engine fal_video']))
    assert _fal_ready('fal_video') is True and row['status'] == 'ok' and ('s3cret' not in str(row))
@needs_ffmpeg
def test_the_intent_is_on_disk_before_the_request_and_the_clip_is_paid_for_once(fal, make, tmp_path):
    _ = ((seen := []), setattr(fal, 'on_post', lambda: seen.extend(rows())), (r := make().submit(_fal_job())))
    assert (r.status == 'succeeded' and probe(r.outputs[0])['frames'] == 125 and (r.metadata == {'request_id': 'r-1', 'model': MODEL, 'usd': '0.250000000', 'usd_source':
      'estimate'})) and (len(seen) == 1 and (seen[0]['status'], seen[0]['model'], seen[0]['usd']) == ('submitting', MODEL, '0.250000000') and (len(seen[0]['key']) == 64) and (
      seen[0]['time'] > 0))
    post = next((q for k, q in fal.calls if k == 'post'))
    assert (post.full_url == f'https://queue.fal.run/{MODEL}' and post.get_header('X-fal-no-retry') == '1' and (post.get_header('Authorization') == f'Key {_fal_KEY}')
      ) and json.loads(post.data) == {'duration': '5', 'aspect_ratio': '9:16', 'prompt': 'Waves break'}
    file = next((q for k, q in fal.calls if k == 'file'))
    assert (file.full_url == _fal_CLIP and 'Authorization' not in file.headers and (_fal_KEY not in str(file.headers))) and (_fal_KEY not in Ledger().path.read_text(
      encoding='utf-8') and rows()[0]['status'] == 'succeeded')
    n = len(fal.calls)
    assert make().submit(_fal_job()).status == 'succeeded' and len(fal.calls) == n
    _ = (r.outputs[0].unlink(), make().submit(_fal_job()))
    assert fal.count('post') == 1 and r.outputs[0].is_file()
    make().submit(_fal_job(seed=9))
    assert fal.count('post') == 1
@pytest.mark.parametrize('answer', [TimeoutError('slow'), ConnectionResetError('gone'), _fal_http(500), _fal_http(503), _fal_http(302), _fal_http(408), b'no json', b'[1]'])
def test_no_clear_answer_stops_until_somebody_forces_it(fal, make, answer):
    fal.post = [answer]
    with pytest.raises(BackendError, match='not sent again'):
        make().submit(_fal_job())
    assert rows()[0]['status'] == 'submitting'
    fal.post = [SENT]
    for call in (make().submit, make().resume):
        with pytest.raises(BackendError, match='--force-resend shot-02'):
            call(_fal_job())
    assert fal.count('post') == 1
    with pytest.raises(BackendError, match='--force-resend'):
        make(force_resend=('shot-03',)).submit(_fal_job())
@needs_ffmpeg
def test_a_forced_request_is_sent_and_counted_again(fal, make):
    fal.post = [TimeoutError(), SENT]
    with pytest.raises(BackendError):
        make().submit(_fal_job())
    with pytest.raises(BackendError, match='brings film to 0.5'):
        make(max_usd='0.4', force_resend=('shot-02',)).submit(_fal_job())
    make(max_usd='0.5', force_resend=('shot-02',)).submit(_fal_job())
    assert [r['status'] for r in rows()] == ['submitting', 'succeeded'] and fal.count('post') == 2
def test_a_crash_during_the_request_counts_as_sent(fal, make):
    def crash():
        raise KeyboardInterrupt
    fal.on_post = crash
    with pytest.raises(KeyboardInterrupt):
        make().submit(_fal_job())
    fal.on_post = lambda: None
    with pytest.raises(BackendError, match='no answer is on record'):
        make().submit(_fal_job())
    assert fal.count('post') == 1
@needs_ffmpeg
def test_a_clear_refusal_costs_nothing(fal, make):
    fal.post = [_fal_http(422, b'{"detail": "bad duration for id-1:s3cret"}'), SENT]
    with pytest.raises(BackendError, match='refused shot-02: HTTP 422') as e:
        make().submit(_fal_job())
    assert ('s3cret' not in str(e.value) and rows()[0]['status'] == 'rejected') and make(max_usd='0.25').submit(_fal_job()).status == 'succeeded'
@needs_ffmpeg
def test_a_run_that_gave_up_waiting_goes_on_later(fal, make):
    _ = (setattr(fal, 'status', [{'status': 'IN_PROGRESS'}]), (ticks := iter(range(0, 10 ** 6, 1000))))
    with pytest.raises(BackendError, match='request r-1 is paid for and kept'):
        make(clock=lambda: next(ticks)).submit(_fal_job())
    assert rows()[0]['status'] == 'submitted'
    fal.status = [TimeoutError(), _fal_http(503), {'status': 'COMPLETED'}]
    assert make(max_usd=0).submit(_fal_job()).status == 'succeeded' and fal.count('post') == 1 and (fal.count('price') == 1)
def test_completed_can_mean_failed(fal, make):
    fal.status = [{'status': 'COMPLETED', 'error': 'Runner died', 'error_type': 'runner_disconnected'}]
    with pytest.raises(BackendError, match='r-1: runner_disconnected Runner died'):
        make().submit(_fal_job())
    assert rows()[0]['status'] == 'failed' and fal.count('result') == 0
    with pytest.raises(BackendError, match='--force-resend'):
        make().submit(_fal_job())
    assert fal.count('post') == 1
@pytest.mark.parametrize('url', ['http://queue.fal.run/x', 'https://queue.fal.run.evil.example/x', 'https://queue.fal.run:@evil.example/x', 'https://queue.fal.run:444/x',
  'https://evil.example/queue.fal.run', 'https://rest.fal.ai/x', ''])
@pytest.mark.parametrize('field', ['status_url', 'response_url'])
def test_the_key_goes_to_the_queue_only(fal, make, url, field):
    fal.post = [{**SENT, field: url}]
    with pytest.raises(BackendError, match='without usable addresses, request r-1'):
        make().submit(_fal_job())
    assert fal.count('post') == 1 == len(fal.calls) - 1 and rows()[0]['request_id'] == 'r-1'
    if url:
        with pytest.raises(BackendError, match='another host'):
            make()._ask('GET', url)
@pytest.mark.parametrize('url', ['https://evil.example/a.mp4', 'http://v3.fal.media/a.mp4', 'https://fal.media.evil.example/a.mp4', 'https://evilfal.media/a.mp4',
  'https://u:@fal.media/a.mp4', 'https://fal.media:8443/a.mp4', 'https://127.0.0.1/a.mp4', 'file:///etc/passwd'])
def test_clips_come_from_fal_media_only(fal, make, url, tmp_path):
    fal.result = [{'video': {'url': url}}]
    for _ in range(2):
        with pytest.raises(BackendError, match='request r-1 lies on a host that is not fal.media'):
            make().submit(_fal_job())
    assert fal.count('file') == 0 and fal.count('post') == 1 and (rows()[0]['request_id'] == 'r-1') and (not list(tmp_path.rglob('*.mp4*')))
@needs_ffmpeg
@pytest.mark.parametrize('file, word', [(_fal_http(302), 'HTTP 302'), (b'#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd\n', 'no video'), (b'\x00\x00\x00\x18ftypmp42' + b'\x00' * 64,
  'cannot be decoded'), (ConnectionResetError(), 'ConnectionResetError'), (b'x' * 5000, 'larger than')])
def test_a_bad_download_is_thrown_away_and_can_be_repeated(fal, make, file, word, tmp_path, monkeypatch):
    good, fal.file = (fal.file, [file])
    _ = monkeypatch.setattr(fal_video, 'MAX_BYTES', 4000) if word == 'larger than' else None
    with pytest.raises(BackendError, match=word):
        make().submit(_fal_job())
    assert not list(tmp_path.rglob('*.mp4*')) and rows()[0]['status'] == 'submitted'
    _ = (monkeypatch.setattr(fal_video, 'MAX_BYTES', 10 ** 9), setattr(fal, 'file', good))
    assert make().submit(_fal_job()).status == 'succeeded' and fal.count('post') == 1
def test_redirects_are_refused_by_the_opener():
    from reelforge.backends.comfy_remote import _NoRedirect
    assert _NoRedirect().redirect_request(None, None, 302, '', {}, 'https://evil.example') is None
@pytest.mark.parametrize('price, word', [({**EXACT, 'status': 'partial'}, 'status partial'), ({**EXACT, 'confidence': 'approximate'}, 'confidence approximate'), ({**EXACT,
  'cost_total': None}, 'no exact price'), ({**EXACT, 'currency': 'EUR'}, 'no exact price'), ({**EXACT, 'cost_total': 'NaN'}, 'no exact price'), ({**EXACT, 'cost_total': '-1'},
  'no exact price'), ({'status': 'complete', 'confidence': 'unavailable', 'items': [{'error': {'type': 'not_supported'}}]}, 'not_supported'), (_fal_http(500), 'HTTP 500'), (
  _fal_http(302), 'HTTP 302'), (TimeoutError('slow'), 'TimeoutError'), (b'<html>', 'no exact price')])
def test_only_an_exact_price_is_enough(fal, make, price, word):
    fal.price = [price]
    with pytest.raises(BackendError, match=word) as e:
        make().submit(_fal_job())
    assert '--accept-usd' in str(e.value) and fal.count('post') == 0 and (not Ledger().path.exists())
@needs_ffmpeg
def test_a_person_can_state_the_price(fal, make):
    fal.price = [{**EXACT, 'confidence': 'approximate', 'cost_total': '0.60'}]
    with pytest.raises(BackendError, match='more than --accept-usd 0.5'):
        make(accept_usd='0.5').submit(_fal_job())
    with pytest.raises(BackendError, match='--max-usd is 0.65'):
        make(accept_usd='0.7', max_usd='0.65').submit(_fal_job())
    assert fal.count('post') == 0
    r = make(accept_usd='0.7').submit(_fal_job())
    assert (r.metadata['usd'], r.metadata['usd_source']) == ('0.7', 'accepted by you')
def test_the_request_for_a_price_is_the_request_that_is_sent(fal, make):
    fal.post = [_fal_http(400)]
    with pytest.raises(BackendError):
        make().submit(_fal_job())
    ask, post = (fal.calls[0][1], fal.calls[1][1])
    assert ask.full_url == 'https://api.fal.ai/v1/models/pricing/estimate?expand=account_pricing' and json.loads(ask.data) == {'items': [{'endpoint_id': MODEL, 'input':
      json.loads(post.data)}]}
@needs_ffmpeg
def test_the_budget_adds_up_over_runs_and_folders(fal, make, tmp_path):
    with pytest.raises(BackendError, match='give a budget'):
        make(max_usd=0).submit(_fal_job())
    assert fal.calls == []
    _ = (make(max_usd='0.5').submit(_fal_job('a')), FalVideoBackend(tmp_path / 'elsewhere', max_usd='0.5', sleep=lambda s: None).submit(_fal_job('b')))
    with pytest.raises(BackendError, match='c costs 0.250000000 USD, which brings film to 0.750000000 USD; --max-usd is 0.5'):
        make(max_usd='0.5').submit(_fal_job('c'))
    assert fal.count('post') == 2 and len(rows()) == 2
    make(max_usd='0.25').submit(_fal_job('c', project='another'))
    assert make().plan(_fal_job('d')).metadata['spent_usd'] == '0.500000000'
def test_a_damaged_ledger_is_not_an_empty_one(fal, make):
    _ = (Ledger().path.parent.mkdir(parents=True, exist_ok=True), Ledger().path.write_text('{', encoding='utf-8'))
    with pytest.raises(BackendError, match='damaged'):
        make().submit(_fal_job())
    assert fal.calls == []
def test_without_a_key_nothing_happens(make):
    with pytest.raises(BackendError, match='set FAL_KEY'):
        make().submit(_fal_job())
@needs_ffmpeg
def test_autopilot_asks_the_ledger_first(fal, tmp_path, monkeypatch, capsys):
    _ = (monkeypatch.setattr(fal_video.time, 'sleep', lambda s: None), (shot := {'picture': 'Waves break', 'cause': 'Wind', 'seconds': 1, 'kind': 'video', 'engine': 'fal_video',
      'params': {'model': MODEL, 'input': {'duration': '5'}}}), (b := brief(shots=[shot, {'picture': 'p', 'cause': 'c', 'seconds': 1, 'params': {'effect': 'ribbons'}}])))
    def render(b, folder='o', submit=True, **paid):
        return ((pilot := Autopilot(b, tmp_path / folder, submit=submit, paid=paid)), pilot.out.mkdir(exist_ok=True), [stage() for stage in (pilot.resolve, pilot.route,
          pilot.storyboard, pilot.plan)], (pilot, pilot.render()))[-1]
    assert '--submit' in render(b, submit=False)[1]['waiting']['shot-02'] and '--max-usd' in render(b)[1]['waiting']['shot-02'] and (fal.calls == [])
    fal.post = [ConnectionResetError()]
    assert 'not sent again' in render(b, max_usd=1)[1]['waiting']['shot-02']
    _ = (setattr(fal, 'post', [SENT]), monkeypatch.setattr(FalVideoBackend, 'submit', lambda self, job, real=FalVideoBackend.submit: sent.append(job.id) or real(self, job)), (
      sent := []))
    assert '--force-resend shot-02' in render(b, max_usd=1)[1]['waiting']['shot-02'] and sent == []
    pilot, r = render(b, max_usd=1, force_resend=('shot-02',))
    assert (r['status'] == 'PASS' and sent == ['shot-02'] and (fal.count('post') == 2) and (r['converted'] == ['shot-02'])) and render(b, max_usd=1)[1]['rendered'] == []
    _, r = render(b, 'another folder', max_usd=1)
    assert ('shot-02' in r['rendered'] and sent == ['shot-02'] and (fal.count('post') == 2)) and (pilot.jobs['shot-02'].params['model'] == MODEL and backend('fal_video', tmp_path)
      .rights(pilot.jobs['shot-02']) == {'model': MODEL, 'commercial_use': 'unknown'})
    with pytest.raises(ValueError, match='unknown shots'):
        Autopilot(b, tmp_path / 'o', paid={'force_resend': ('typo',)})
    for bad in ('-1', 'nan', 'inf', 'x'):
        with pytest.raises(SystemExit):
            cli.main(['autopilot', 'b.json', '--max-usd', bad])
@needs_ffmpeg
def test_command_line(fal, tmp_path, monkeypatch, capsys):
    _ = (monkeypatch.setattr(fal_video.time, 'sleep', lambda s: None), (tmp_path / 'j.json').write_text(_fal_job().model_dump_json(), encoding='utf-8'), (args := ['submit',
      'fal_video', str(tmp_path / 'j.json'), '--out', str(tmp_path)]))
    assert (cli.main(args) == 1 and '--max-usd' in capsys.readouterr().err) and (cli.main([*args, '--max-usd', '0.3']) == 0 and json.loads(capsys.readouterr().out)['metadata'][
      'request_id'] == 'r-1')
DEAD = lr.Route(name='dead', url='http://127.0.0.1:9/v1')
@pytest.fixture
def _llm_router_server():
    state = {'answer': '{}', 'seen': [], 'auth': []}
    class H(BaseHTTPRequestHandler):
        def send(self, obj):
            _ = (state['auth'].append(self.headers.get('Authorization')), self.send_response(200), self.end_headers(), self.wfile.write(json.dumps(obj).encode()))
        def do_GET(self):
            self.send({'data': [{'id': 'tiny'}]} if self.path == '/v1/models' else {})
        def do_POST(self):
            _ = (state['seen'].append(json.loads(self.rfile.read(int(self.headers['Content-Length'])))), self.send({'choices': [{'message': {'content': state['answer']}}]}))
        def log_message(self, *a):
            pass
    _ = ((s := ThreadingHTTPServer(('127.0.0.1', 0), H)), threading.Thread(target=s.serve_forever, daemon=True).start(), state.__setitem__('route', lr.Route(name='live',
      url=f'http://127.0.0.1:{s.server_port}/v1')))
    yield state
    _ = (s.shutdown(), s.server_close())
def test_falls_over_to_a_live_server(_llm_router_server):
    _ = (_llm_router_server.__setitem__('answer', '<think>hm</think>```json\n{"reason": "slow", "choice": "cut"}\n```'), (router := lr.LocalLLMRouter([DEAD, _llm_router_server[
      'route']])))
    assert router.decide('Cut or hold?', ['cut', 'hold'], context='shot 3') == lr.Decision(choice='cut', reason='slow', route='live')
    body = _llm_router_server['seen'][0]
    assert body['model'] == 'tiny' and body['response_format']['json_schema']['schema']['properties']['choice']['enum'] == ['cut', 'hold']
    s = router.status()
    assert (s['dead']['up'], s['live']) == (False, {'up': True, 'models': ['tiny']})
@pytest.mark.parametrize('answer', ['', 'cut', '{"choice": "maybe", "reason": ""}', '[]', '"cut"', 'null'])
def test_bad_answers_are_refused(_llm_router_server, answer):
    _llm_router_server['answer'] = answer
    with pytest.raises(BackendError, match='out of format'):
        lr.LocalLLMRouter([_llm_router_server['route']]).decide('?', ['cut', 'hold'])
def test_model_can_add_doubt_but_never_clear_a_rule(_llm_router_server):
    _ = ((router := lr.LocalLLMRouter([_llm_router_server['route']])), _llm_router_server.__setitem__('answer', '{"choice": "no", "reason": "fine"}'))
    assert router.precheck('保證獲利')['verdict'] == 'BLOCK' and router.precheck('最後3組')['verdict'] == 'REVIEW' and (router.precheck('陶瓷杯')['verdict'] == 'CLEAR')
    _llm_router_server['answer'] = '{"choice": "yes", "reason": "vague"}'
    assert router.precheck('陶瓷杯')['verdict'] == 'REVIEW'
    offline = lr.LocalLLMRouter([DEAD]).precheck('陶瓷杯')
    assert offline['verdict'] == 'REVIEW' and offline['model']['choice'] == 'unavailable'
def test_draft_shots(_llm_router_server):
    router, shot = (lr.LocalLLMRouter([_llm_router_server['route']]), {'picture': 'rain on glass', 'cause': 'wind', 'seconds': 2})
    _llm_router_server['answer'] = json.dumps({'shots': [shot, shot]})
    shots, route = router.draft_shots('a quiet morning', 2)
    assert len(shots) == 2 and shots[0].cause == 'wind' and (route == 'live')
    with pytest.raises(BackendError):
        router.draft_shots('a quiet morning', 3)
def test_images_need_a_vision_route(_llm_router_server, frame_files, monkeypatch):
    _llm_router_server['answer'] = '{"choice": "yes", "reason": ""}'
    with pytest.raises(BackendError, match='vision'):
        lr.LocalLLMRouter([_llm_router_server['route']]).decide('Is it dark?', ['yes', 'no'], images=frame_files[:1])
    _ = (monkeypatch.setenv('MY_KEY', 'abc'), (route := _llm_router_server['route'].model_copy(update={'vision': True, 'key_env': 'MY_KEY'})), lr.LocalLLMRouter([route]).decide(
      'Is it dark?', ['yes', 'no'], images=frame_files[:1]))
    assert _llm_router_server['seen'][-1]['messages'][-1]['content'][1]['image_url']['url'].startswith('data:image/png;base64,') and _llm_router_server['auth'][-1] == 'Bearer abc'
def test_routes_config(tmp_path, monkeypatch):
    with pytest.raises(BackendError, match='https'):
        lr.LocalLLMRouter([lr.Route(name='lan', url='http://gpu.example.com/v1')])
    _ = ((f := (tmp_path / 'r.json')), f.write_text('[{"name": "x", "url": "http://localhost:1/v1", "model": "m"}]', encoding='utf-8'), monkeypatch.setenv('REELFORGE_LLM_ROUTES',
      str(f)))
    assert lr.LocalLLMRouter().routes[0].model == 'm'
def _local_backends_video(frames=(), **kw):
    return _local_backends_JobSpec(**{'id': 'j', 'project': 'a', 'kind': 'video', 'prompt': 'waves reach the rocks', 'width': 64, 'height': 96, 'num_frames': 9, 'fps': 16,
      'frames': StartEndFrameSpec.lock(*frames) if frames else None, **kw})
@pytest.mark.parametrize('engine', ['wan', 'ltx', 'cogvideox'])
@pytest.mark.parametrize('count', [1, 2])
def test_every_engine_builds_a_closed_graph(frame_files, engine, count):
    _ = ((g := build_workflow(_local_backends_video(frame_files[:count], params={'engine': engine}))), (used := {v[0] for node in g.values() for v in node['inputs'].values() if
      isinstance(v, list)}))
    assert used == set(g) - {'save'} and sum(n['class_type'] == 'LoadImage' for n in g.values()) == count and ('首幀' not in json.dumps(g, ensure_ascii=False))
def test_ltx_guides_first_and_last_frame_and_crops_them(frame_files):
    g = build_workflow(_local_backends_video(frame_files, params={'engine': 'ltx'}))
    assert (g['guide']['inputs']['frame_idx'], g['guide_end']['inputs']['frame_idx']) == (0, -1) and g['decode']['inputs']['samples'] == ['crop', 2]
def test_engine_params_are_checked(tmp_path, frame_files):
    _ = ((b := ComfyLocalBackend(tmp_path)), (g := b.plan(_local_backends_video(frame_files, params={'files': {'high': 'mine.safetensors'}, 'steps': 8})).metadata['workflow']))
    assert (g['high']['inputs']['unet_name'] == 'mine.safetensors' and g['sample_high']['inputs']['end_at_step'] == 4) and all(cls in {n['class_type'] for e in ('wan',
      'cogvideox') for n in build_workflow(_local_backends_video(frame_files, params={'engine': e})).values()} | {'CheckpointLoaderSimple'} for cls in LOADERS)
    for bad, msg in (({'engine': 'sora'}, 'engine'), ({'files': {'sample_high': 'x'}}, 'unknown loader'), ({'typo': 1}, 'typo')):
        with pytest.raises(BackendError, match=msg):
            b.plan(_local_backends_video(frame_files, params=bad))
    with pytest.raises(BackendError, match='multiple of 32.*8n'):
        b.plan(_local_backends_video(frame_files, width=48, num_frames=5, params={'engine': 'ltx'}))
    with pytest.raises(BackendError, match='default Wan or FLUX'):
        ColabBackend(tmp_path).plan(_local_backends_video(frame_files, params={'engine': 'ltx'}))
@pytest.mark.parametrize('url, local', [('http://127.0.0.1:8188', True), ('http://localhost:1', True), ('http://[::1]:8188', True), ('http://127.example.com', False), (
  'http://localhost.example.com', False), ('https://gpu.example.com', False)])
def test_is_local(url, local, tmp_path):
    assert is_local(url) == local
    if not local:
        with pytest.raises(BackendError, match='only talks to this machine'):
            ComfyLocalBackend(tmp_path, url)
@pytest.fixture
def _local_backends_comfy(tmp_path):
    _ = ((seen := {'running': [], 'pending': [], 'auth': set(), 'prompts': 0}), write_image(tmp_path / 'f.png', np.full((96, 64, 3), 90, np.uint8)), (png := (tmp_path / 'f.png')
      .read_bytes()))
    class H(BaseHTTPRequestHandler):
        def reply(self, body):
            _ = (seen['auth'].add(self.headers.get('Authorization')), self.send_response(200), self.end_headers(), self.wfile.write(body))
        def do_POST(self):
            self.rfile.read(int(self.headers['Content-Length']))
            seen['prompts'] += self.path == '/prompt'
            self.reply(b'{"prompt_id": "p1", "node_errors": {}}')
        def do_GET(self):
            if self.path == '/queue':
                self.reply(json.dumps({'queue_running': [[0, i, {}] for i in seen['running']], 'queue_pending': [[1, i, {}] for i in seen['pending']]}).encode())
            elif self.path.startswith('/history'):
                _ = ((images := [{'filename': f'{i}.png', 'subfolder': '', 'type': 'output'} for i in range(9)]), self.reply(json.dumps({'p1': {'status': {'status_str': 'success'}
                , 'outputs': {'save': {'images': images}}}}).encode()))
            else:
                self.reply(png)
        def log_message(self, *a):
            pass
    _ = ((s := ThreadingHTTPServer(('127.0.0.1', 0), H)), threading.Thread(target=s.serve_forever, daemon=True).start())
    yield (f'http://127.0.0.1:{s.server_port}', seen)
    _ = (s.shutdown(), s.server_close())
@needs_ffmpeg
def test_comfy_local_waits_for_a_free_queue_and_keeps_the_remote_token(_local_backends_comfy, tmp_path, frame_files, monkeypatch):
    url, seen = _local_backends_comfy
    _ = (monkeypatch.setenv('REELFORGE_COMFY_TOKEN', 'remote-only'), monkeypatch.setenv('REELFORGE_COMFY_LOCAL_URL', url))
    b, job = (ComfyLocalBackend(tmp_path / 'out', poll_s=0.01), _local_backends_video(frame_files[:1], params={'engine': 'ltx'}, height=96))
    seen['running'], seen['pending'] = (['x'], ['y'])
    assert b.queue_status() == {'running': ['x'], 'pending': ['y']}
    with pytest.raises(BackendError, match='already has 2 jobs'):
        b.submit(job)
    assert seen['prompts'] == 0
    seen['running'], seen['pending'] = ([], [])
    assert probe(b.submit(job).outputs[0])['frames'] == 9 and seen['auth'] == {None}
def test_comfy_local_offline(tmp_path, frame_files):
    _ = ((b := ComfyLocalBackend(tmp_path, 'http://127.0.0.1:9')), b.plan(_local_backends_video(frame_files)))
    with pytest.raises(BackendError, match='unreachable'):
        b.submit(_local_backends_video(frame_files))
def test_diffusers_plan_picks_the_model_by_frames(tmp_path, frame_files):
    _ = ((b := dl.DiffusersLocalBackend(tmp_path)), (got := {n: b.plan(_local_backends_video(frame_files[:n])).metadata['recipe']['model'] for n in (0, 1, 2)}))
    assert 'T2V' in got[0] and 'I2V' in got[1] and ('FLF2V' in got[2])
    meta = b.plan(_local_backends_video(frame_files, params={'engine': 'ltx'})).metadata
    assert meta['recipe']['pipeline'] == 'LTXConditionPipeline' and meta['command'][1:3] == ['-m', 'reelforge.backends.diffusers_local']
    for kw, msg in (({'params': {'engine': 'cogvideox'}}, 'no end-frame'), ({'num_frames': 8}, '4n'), ({'width': 50}, 'multiple of 16'), ({'params': {'engine': 'x'}}, 'engine')):
        with pytest.raises(BackendError, match=msg):
            b.plan(_local_backends_video(frame_files, **kw))
def test_planning_never_imports_torch():
    code = "import sys, reelforge.cli, reelforge.backends.diffusers_local, reelforge.backends.manim_fx\nprint([x for x in ('torch', 'diffusers', 'manim') if x in sys.modules])"
    assert subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip() == '[]'
FAKE_TORCH, FAKE_DIFFUSERS = ('\nbfloat16, float32 = "bf16", "f32"\nclass Generator:\n    def __init__(self, device'
  '): pass\n    def manual_seed(self, s): self.seed = s; return self\n', '\nimport json, sys, types\nimport numpy as np\nclass Pipe:\n    vae = types.SimpleNa'
  'mespace(enable_tiling=lambda: None)\n    @classmethod\n    def from_pretrained(cls, ' 'repo, **kw):\n        assert len(kw["revision"]) == 40\n        return cls()\n    de'
  'f enable_model_cpu_offload(self): pass\n    def __call__(self, *, image, last_image,' ' num_frames, height, width, generator, **kw):\n        assert image.size == last_ima'
  'ge.size == (width, height) and kw["output_type"] == "np"\n        n = num_frames - (' '"SHORT" in kw["prompt"])\n        return types.SimpleNamespace(frames=[np.linspace(0'
  ', 1, n)[:, None, None, None] * np.ones((1, height, width, 3))])\nWanImageToVideoPipe' 'line = AutoencoderKLWan = Pipe\n')
@needs_ffmpeg
def test_diffusers_submit_runs_in_its_own_process(tmp_path, frame_files, monkeypatch):
    _ = ((stub := (tmp_path / 'stub')), stub.mkdir(), (stub / 'torch.py').write_text(FAKE_TORCH, encoding='utf-8'), (stub / 'diffusers.py').write_text(FAKE_DIFFUSERS,
      encoding='utf-8'), monkeypatch.setenv('PYTHONPATH', str(stub)), (b := dl.DiffusersLocalBackend(tmp_path / '輸出')), (info := probe(b.submit(_local_backends_video(
      frame_files)).outputs[0])))
    assert (info['frames'], info['width'], info['height'], info['fps']) == (9, 64, 96, '16/1')
    with pytest.raises(BackendError, match='returned 8 frames'):
        b.submit(_local_backends_video(frame_files, id='short', prompt='SHORT'))
def test_diffusers_cli_is_a_dry_run_by_default(tmp_path, frame_files, capsys):
    _ = ((f := (tmp_path / 'job.json')), f.write_text(_local_backends_video(frame_files).model_dump_json(), encoding='utf-8'))
    assert dl.main([str(f), '--out', str(tmp_path / 'x.mp4')]) == 0 and (json.loads(capsys.readouterr().out)['mode'] == 'start_end' and (not (tmp_path / 'x.mp4').exists()))
FAKE_BLENDER = ('\nimport json, sys\nimport numpy as np\nsys.path.insert(0, ROOT)\nfrom reelforge.med'
  'ia import write_image\njob, frames = json.load(open(sys.argv[1], encoding="utf-8")),' ' sys.argv[2]\nfrom pathlib import Path\nfor i in range(1, job["num_frames"] + 1):\n '
  '   f = Path(frames) / f"{i:05d}.png"\n    if not f.exists():\n        write_image(f,' ' np.full((job["height"], job["width"], 3), i * 20, np.uint8))\n        if job["seed"'
  '] == 1:\n            sys.exit(3)\n')
@needs_ffmpeg
def test_blender_local_shares_the_job_and_script_with_colab(tmp_path, monkeypatch):
    _ = ((job := _local_backends_JobSpec(id='s', project='a', kind='scene3d', width=64, height=96, num_frames=3, params={'samples': 8})), (b := BlenderLocalBackend(
      tmp_path / 'out', 'blender')), (plan := b.plan(job).metadata))
    assert plan['job'] == ColabBackend(tmp_path).plan(job).metadata['job'] and (plan['command'][:2] == ['blender', '-b'] and plan['command'][-1] == 'CPU')
    _ = (compile(scene_script(), 'scene.py', 'exec'), (fake := (tmp_path / 'fake.py')), fake.write_text(FAKE_BLENDER.replace('ROOT', repr(str(ROOT))), encoding='utf-8'),
      monkeypatch.setattr(BlenderLocalBackend, 'command', lambda self, j: [sys.executable, str(fake), str(self.out_dir / j.id / 'job.json'), str(self.out_dir / j.id / 'frames')]))
    assert probe(b.submit(job).outputs[0])['frames'] == 3
    with pytest.raises(BackendError, match='other parameters'):
        b.submit(job.model_copy(update={'num_frames': 2}))
    stopped = job.model_copy(update={'id': 'resume', 'seed': 1})
    for left in ('1 of 3', '2 of 3', '3 of 3'):
        with pytest.raises(BackendError, match=left):
            b.submit(stopped)
    assert b.submit(stopped).status == 'succeeded'
    with pytest.raises(BackendError, match='put cup.glb'):
        b.submit(job.model_copy(update={'id': 'm', 'params': {'model_glb': 'cup.glb'}}))
def test_blender_missing_is_explained(tmp_path, monkeypatch):
    _ = (monkeypatch.delenv('REELFORGE_BLENDER', raising=False), monkeypatch.setattr('shutil.which', lambda _: None))
    b, job = (BlenderLocalBackend(tmp_path), _local_backends_JobSpec(id='s', project='a', kind='scene3d'))
    b.plan(job)
    with pytest.raises(BackendError, match='Blender not found'):
        b.submit(job)
def test_manim_spec_and_command(tmp_path):
    _ = ((spec := mx.ManimSpec.model_validate_json((ROOT / 'examples/manim_bars.json').read_text(encoding='utf-8'))), (cmd := mx.command(spec, 'w', 'python')))
    assert (cmd[:4] == ['python', '-m', 'manim', 'render'] and '1080,1920' in cmd) and '1920,1080' in mx.command(spec.model_copy(update={'aspect': '16:9'}), 'w', 'python')
    _ = (compile(mx.SCENES.read_text(encoding='utf-8'), 'scene.py', 'exec'), (base := {'kind': 'bars', 'title': 't', 'labels': ['a', 'b'], 'values': [1, 2]}))
    for bad in ({'values': [1]}, {'values': [1, -1]}, {'values': [0, 0]}, {'values': [1, float('nan')]}, {'kind': 'steps'}, {'labels': ['a', ' ']}, {'frames': 8}, {'typo': 1}):
        with pytest.raises(ValidationError):
            mx.ManimSpec(**{**base, 'frames': 48, **bad})
    _ = ((b := mx.ManimBackend(tmp_path)), (job := _local_backends_JobSpec(id='m', project='a', kind='fx', width=1920, height=1080, num_frames=48, params=base)))
    assert b.plan(job).metadata['spec']['aspect'] == '16:9'
    with pytest.raises(BackendError, match='not one of'):
        b.plan(job.model_copy(update={'width': 640}))
FAKE_MANIM = ('\nimport json, sys\nfrom pathlib import Path\nimport numpy as np\nsys.path.insert(0,'
  ' ROOT)\nfrom reelforge.media import Encoder\nhere = Path.cwd()\nassert (here / "scen' 'e.py").exists()\ns = json.loads((here / "spec.json").read_text(encoding="utf-8"))\no'
  'ut = here / "media/videos/scene"\nout.mkdir(parents=True)\nn = s["frames"] - (s["tit' 'le"] == "short")\nwith Encoder(out / "clip.mp4", s["width"], s["height"], s["fps"]) '
  'as e:\n    for i in range(n):\n        e.write(np.full((s["height"], s["width"], 3),' ' i, np.uint8).tobytes())\n')
@needs_ffmpeg
def test_manim_result_is_checked_frame_by_frame(tmp_path, monkeypatch):
    _ = ((fake := (tmp_path / 'fake.py')), fake.write_text(FAKE_MANIM.replace('ROOT', repr(str(ROOT))), encoding='utf-8'), monkeypatch.setattr(mx, 'command', lambda *a: [
      sys.executable, str(fake)]), (params := {'kind': 'steps', 'title': '步驟', 'labels': ['一', '二']}), (job := _local_backends_JobSpec(id='m', project='a', kind='fx',
      num_frames=12, params=params)), (b := mx.ManimBackend(tmp_path / 'out')))
    assert probe(b.submit(job).outputs[0])['frames'] == 12
    with pytest.raises(BackendError, match='11 frames; expected 12'):
        b.submit(job.model_copy(update={'params': {**params, 'title': 'short'}}))
    monkeypatch.setattr(mx, 'command', lambda *a: [sys.executable, '-c', "raise SystemExit('No module named manim')"])
    with pytest.raises(BackendError, match='pip install'):
        b.submit(job)
NAMES = {'reelforge_doctor', 'reelforge_plan_brief', 'reelforge_assemble', 'reelforge_audit_qa', 'reelforge_export_subtitles', 'reelforge_prepare_publish_pack',
  'reelforge_produce_bible', 'reelforge_anti_slop'}
@pytest.fixture
def _mcp_server(tmp_path):
    return ((tmp_path / 'root').mkdir(), _mcp_Server(tmp_path / 'root'))[-1]
def _mcp_ask(_mcp_server, method, params=None, rid=1):
    return _mcp_server.handle({'jsonrpc': '2.0', 'id': rid, 'method': method, **({} if params is None else {'params': params})})
def call(_mcp_server, name, **arguments):
    return _mcp_ask(_mcp_server, 'tools/call', {'name': name, 'arguments': arguments})
def good(answer):
    assert 'error' not in answer, answer
    r = answer['result']
    assert not r['isError'], r['structuredContent']
    assert json.loads(r['content'][0]['text']) == json.loads(json.dumps(r['structuredContent'], allow_nan=False))
    return r['structuredContent']
def refused(answer, code, error_code):
    assert (answer['error']['code'], answer['error']['data']['error_code']) == (code, error_code), answer
    return answer['error']['message']
def _mcp_put(path, data):
    return (path.write_text(json.dumps(data), encoding='utf-8'), path)[-1]
@pytest.fixture
def _mcp_film(_mcp_server, make_video):
    return ((out := (_mcp_server.work.root / 'clip.mp4')), out.write_bytes(make_video(moving(96, 540, 960), audio='sine=frequency=440').read_bytes()), out)[-1]
def test_handshake():
    _ = ((s := _mcp_Server(ROOT)), (r := _mcp_ask(s, 'initialize', {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': 't', 'version': '1'}})['result']))
    assert (r['protocolVersion'] == '2025-06-18' and r['capabilities'] == {'tools': {}} and (r['serverInfo']['version'] == reelforge.__version__)) and _mcp_ask(s, 'initialize', {
      'protocolVersion': '2099-01-01'})['result']['protocolVersion'] == '2025-11-25'
    refused(_mcp_ask(s, 'initialize', {}), -32602, 'INVALID_ARGUMENT')
    assert s.handle({'jsonrpc': '2.0', 'method': 'notifications/initialized'}) is None and _mcp_ask(s, 'ping', rid='a') == {'jsonrpc': '2.0', 'id': 'a', 'result': {}}
def test_exactly_six_tools_and_none_can_publish(_mcp_server):
    tools = _mcp_ask(_mcp_server, 'tools/list')['result']['tools']
    assert {t['name'] for t in tools} == NAMES and len(tools) == 8
    for t in tools:
        assert (t['inputSchema']['type'] == 'object' and t['inputSchema']['additionalProperties'] is False and t['description']) and (not {'approve_publish', 'submit',
          'force_republish', 'confirm_rights', 'dry_run', 'token'} & set(t['inputSchema'].get('properties', {})))
    _ = (refused(call(_mcp_server, 'reelforge_publish'), -32602, 'UNKNOWN_TOOL'), refused(call(_mcp_server, 'reelforge_prepare_publish_pack', video='a', meta='b', out='c',
      approve_publish=True), -32602, 'INVALID_ARGUMENT'))
@pytest.mark.parametrize(
    "msg, code",
    [
        ([], -32600),
        ("x", -32600),
        ({"id": 1, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": None, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": True, "method": "ping"}, -32600),
        ({"jsonrpc": "2.0", "id": 1}, -32600),
        ({"jsonrpc": "2.0", "id": 1, "method": "server/discover"}, -32601),
        ({"jsonrpc": "2.0", "id": 1, "method": "ping", "params": [1]}, -32602),
    ],
)
def test_bad_messages_have_the_standard_codes(_mcp_server, msg, code):
    assert _mcp_server.handle(msg)['error']['code'] == code
def test_one_answer_per_line_and_a_bad_line_does_not_end_the_server(_mcp_server):
    _ = ((lines := [b'{oops\n', b'\n', b'\xff\xfe\n', b'{"jsonrpc":"2.0","method":"notifications/initialized"}\n', b'{"jsonrpc":"2.0","id":9,"result":{}}\n',
      b'[{"jsonrpc":"2.0","id":1,"method":"ping"},{"jsonrpc":"2.0","method":"x"}]\n', b'{"jsonrpc":"2.0","id":2,"method":"ping"}\n']), (out := io.BytesIO()), _mcp_server.serve(
      lines, out), (got := [json.loads(x) for x in out.getvalue().splitlines()]))
    assert [g['error']['code'] for g in got[:2]] == [-32700, -32700] and got[2] == [{'jsonrpc': '2.0', 'id': 1, 'result': {}}] and (got[3]['id'] == 2) and (len(got) == 4)
@needs_ffmpeg
def test_real_process_over_stdio(tmp_path):
    _ = ((asked := [{'jsonrpc': '2.0', 'id': 1, 'method': 'initialize', 'params': {'protocolVersion': '2025-11-25'}}, {'jsonrpc': '2.0', 'method': 'notifications/initialized'}, {
      'jsonrpc': '2.0', 'id': 2, 'method': 'tools/list'}, {'jsonrpc': '2.0', 'id': 3, 'method': 'tools/call', 'params': {'name': 'reelforge_plan_brief', 'arguments': {'template':
      '光', 'out': 'plan'}}}]), (p := subprocess.run([sys.executable, '-m', 'reelforge', 'mcp', '--root', str(tmp_path)], input=''.join(json.dumps(m) + '\n' for m in asked)
      .encode(), capture_output=True, timeout=120, env={**os.environ, 'PYTHONPATH': str(ROOT)})), (got := [json.loads(x) for x in p.stdout.decode('utf-8').splitlines()]))
    assert (p.returncode == 0 and [g['id'] for g in got] == [1, 2, 3] and (got[2]['result']['structuredContent']['status'] == 'HOLD')) and (tmp_path / 'plan/brief.json').is_file()
MCP = 'io.modelcontextprotocol/'
_mcp_META, SCHEMA, _mcp_KINDS = ({MCP + 'protocolVersion': '2026-07-28', MCP + 'clientInfo': {'name': 't', 'version': '1'}, MCP + 'clientCapabilities': {}}, json.loads((
  ROOT / 'tests/fixtures/mcp_2026_07_28.schema.json').read_text(encoding='utf-8'))['$defs'], {'object': dict, 'array': list, 'string': str, 'boolean': bool, 'integer': int,
  'number': (int, float), 'null': type(None)})
def flaws(x, s, at='$'):
    assert not s.keys() - {'$ref', 'type', 'const', 'enum', 'required', 'properties', 'additionalProperties', 'items', 'anyOf', 'allOf', 'minimum', 'maximum', 'format'}
    if '$ref' in s:
        yield from flaws(x, SCHEMA[s['$ref'].rsplit('/', 1)[1]], at)
    kinds = [s['type']] if isinstance(s.get('type'), str) else s.get('type', [])
    if kinds and (not any(isinstance(x, _mcp_KINDS[k]) and (k == 'boolean' or not isinstance(x, bool)) for k in kinds)):
        yield f'{at} is no {kinds}'
        return
    if 'const' in s and x != s['const'] or ('enum' in s and x not in s['enum']):
        yield f'{at} is {x!r}'
    if 'minimum' in s and x < s['minimum'] or ('maximum' in s and x > s['maximum']):
        yield f'{at} is out of range'
    if isinstance(x, dict):
        yield from (f'{at}.{k} is missing' for k in s.get('required', ()) if k not in x)
        for k, v in x.items():
            if isinstance((rule := s.get('properties', {}).get(k, s.get('additionalProperties', {}))), dict):
                yield from flaws(v, rule, f'{at}.{k}')
            elif not rule:
                yield f'{at}.{k} is not allowed'
    if isinstance(x, list) and 'items' in s:
        for i, v in enumerate(x):
            yield from flaws(v, s['items'], f'{at}[{i}]')
    for one in s.get('allOf', ()):
        yield from flaws(x, one, at)
    if 'anyOf' in s and all(any(flaws(x, one, at)) for one in s['anyOf']):
        yield f'{at} matches none of the choices'
def modern(_mcp_server, method, meta=_mcp_META, **params):
    return _mcp_ask(_mcp_server, method, params | {'_meta': meta})
def fits(answer, name):
    answer = json.loads(json.dumps(answer, allow_nan=False))
    assert not list(flaws(answer, SCHEMA[name])), list(flaws(answer, SCHEMA[name]))
    return answer
def test_the_schema_check_finds_flaws(_mcp_server):
    good_one = modern(_mcp_server, 'server/discover')
    assert not list(flaws(good_one, SCHEMA['DiscoverResultResponse'])) and (not list(flaws(_mcp_META, SCHEMA['RequestMetaObject'])))
    for change in (
        {"ttlMs": -1},
        {"ttlMs": "1"},
        {"ttlMs": True},
        {"cacheScope": "all"},
        {"supportedVersions": [1]},
        {"capabilities": []},
        {"_meta": {MCP + "serverInfo": {"name": "x"}}},
    ):
        assert list(flaws(good_one | {'result': good_one['result'] | change}, SCHEMA['DiscoverResultResponse'])), change
    for gone in ('resultType', 'ttlMs', 'supportedVersions'):
        assert list(flaws(good_one | {'result': {k: v for k, v in good_one['result'].items() if k != gone}}, SCHEMA['DiscoverResultResponse'])), gone
    assert list(flaws(_mcp_ask(_mcp_server, 'tools/list'), SCHEMA['ListToolsResultResponse']))
def test_modern_discover_and_list_need_no_handshake(_mcp_server):
    r = fits(modern(_mcp_server, 'server/discover'), 'DiscoverResultResponse')['result']
    assert (r['supportedVersions'] == ['2026-07-28'] and r['capabilities'] == {'tools': {}} and ('cannot publish' in r['instructions'])) and r['_meta'][MCP + 'serverInfo'][
      'version'] == reelforge.__version__
    r = fits(modern(_mcp_server, 'tools/list'), 'ListToolsResultResponse')['result']
    assert (r['resultType'] == 'complete' and r['ttlMs'] > 0 and (r['_meta'][MCP + 'serverInfo']['name'] == 'reelforge')) and r['tools'] == modern(_mcp_server, 'tools/list')[
      'result']['tools'] == _mcp_ask(_mcp_server, 'tools/list')['result']['tools'] and ({t['name'] for t in r['tools']} == NAMES and len(r['tools']) == 8)
def test_modern_call_and_its_errors(_mcp_server, tmp_path):
    _ = ((r := modern(_mcp_server, 'tools/call', name='reelforge_doctor', arguments={})), fits(r['result'], 'CallToolResult'))
    assert good(r)['checks'] and r['result']['resultType'] == 'complete' and r['result']['_meta']
    secret = _mcp_put(tmp_path / 'secret.json', {})
    for name, args, code in (('reelforge_audit_qa', {'video': str(secret)}, 'PATH_OUTSIDE_ROOT'), ('reelforge_audit_qa', {'video': 3}, 'INVALID_ARGUMENT'), ('reelforge_audit_qa',
      {'video': 'none.mp4'}, 'TOOL_FAILED'), ('reelforge_prepare_publish_pack', {'video': 'a', 'meta': 'b', 'out': 'c', 'approve_publish': True}, 'INVALID_ARGUMENT')):
        r = fits(modern(_mcp_server, 'tools/call', name=name, arguments=args)['result'], 'CallToolResult')
        assert r['isError'] and r['structuredContent']['error_code'] == code, r
    refused(modern(_mcp_server, 'tools/call', name='reelforge_publish', arguments={}), -32602, 'UNKNOWN_TOOL')
    assert not list(_mcp_server.work.root.iterdir())
@pytest.mark.parametrize('asked', ['1900-01-01', '2025-11-25', '2099-01-01'])
def test_modern_version_that_is_not_supported(_mcp_server, asked):
    for method in ('server/discover', 'tools/list', 'initialize'):
        a = fits(modern(_mcp_server, method, _mcp_META | {MCP + 'protocolVersion': asked}), 'UnsupportedProtocolVersionError')
        assert a['error']['code'] == -32022 and a['error']['data']['supported'] == ['2026-07-28'] and (a['error']['data']['requested'] == asked)
def test_modern_requests_that_are_incomplete_or_removed(_mcp_server):
    for meta in ({k: v for k, v in _mcp_META.items() if not k.endswith('clientCapabilities')}, {k: v for k, v in _mcp_META.items() if not k.endswith('protocolVersion')},
      _mcp_META | {MCP + 'clientCapabilities': []}, _mcp_META | {MCP + 'protocolVersion': 20260728}):
        assert list(flaws(meta, SCHEMA['RequestMetaObject']))
        _ = ((a := modern(_mcp_server, 'tools/list', meta)), refused(a, -32602, 'INVALID_ARGUMENT'), fits(a['error'], 'InvalidParamsError'))
    for method in ('ping', 'initialize', 'logging/setLevel', 'subscriptions/listen'):
        _ = ((a := modern(_mcp_server, method, protocolVersion='2025-11-25')), refused(a, -32601, 'METHOD_NOT_FOUND'), fits(a['error'], 'MethodNotFoundError'))
    assert _mcp_server.handle({'jsonrpc': '2.0', 'method': 'notifications/cancelled', 'params': {'requestId': 1, '_meta': _mcp_META}}) is None
def test_both_generations_in_one_process_do_not_touch_each_other(tmp_path):
    _ = ((old := {'protocolVersion': '2025-06-18', 'capabilities': {}, 'clientInfo': {'name': 't', 'version': '1'}}), (asked := [('server/discover', {'_meta': _mcp_META}), (
      'initialize', old), ('tools/list', {'_meta': _mcp_META}), ('ping', {}), ('tools/list', {'_meta': {'progressToken': 1}}), ('ping', {'_meta': _mcp_META}), ('tools/list', {}),
      ('tools/call', {'name': 'reelforge_plan_brief', 'arguments': {}, '_meta': _mcp_META}), ('tools/call', {'name': 'reelforge_plan_brief', 'arguments': {}})]), (
      p := subprocess.run([sys.executable, '-m', 'reelforge', 'mcp', '--root', str(tmp_path)], capture_output=True, timeout=120, env={**os.environ, 'PYTHONPATH': str(ROOT)},
      input=''.join((json.dumps({'jsonrpc': '2.0', 'id': i, 'method': m, 'params': x}) + '\n' for i, (m, x) in enumerate(asked))).encode())), (got := [json.loads(x) for x in
      p.stdout.decode('utf-8').splitlines()]))
    assert (p.returncode == 0 and [g['id'] for g in got] == list(range(len(asked)))) and [g.get('result', {}).get('resultType') for g in got] == ['complete', None, 'complete',
      None, None, None, None, 'complete', None] and (got[1]['result']['protocolVersion'] == '2025-06-18' and got[3]['result'] == {} and (got[4]['result'] == got[6]['result'])
      ) and (got[5]['error']['code'] == -32601 and got[7]['result']['isError'] and (got[8]['error']['code'] == -32602))
@pytest.mark.parametrize('name', ['../secret.json', 'a/../../secret.json', 'ABSOLUTE'])
def test_paths_outside_the_root_are_refused(_mcp_server, tmp_path, name):
    _ = ((secret := _mcp_put(tmp_path / 'secret.json', {})), (name := (str(secret) if name == 'ABSOLUTE' else name)))
    for tool_name, args in (
        ("reelforge_plan_brief", {"brief": name, "out": "o"}),
        ("reelforge_plan_brief", {"template": "x", "out": name}),
        ("reelforge_assemble", {"timeline": name, "out": "o"}),
        ("reelforge_assemble", {"demo": True, "out": name}),
        ("reelforge_audit_qa", {"video": name}),
        ("reelforge_export_subtitles", {"words": name, "out": "o"}),
        ("reelforge_prepare_publish_pack", {"video": name, "meta": "m", "out": "o"}),
    ):
        assert 'outside the root' in refused(call(_mcp_server, tool_name, **args), -32010, 'PATH_OUTSIDE_ROOT')
    assert not list(_mcp_server.work.root.iterdir()) and secret.read_text() == '{}'
def test_a_link_out_of_the_root_is_refused(_mcp_server, tmp_path):
    outside, link = (tmp_path / 'outside', _mcp_server.work.root / 'link')
    _ = (outside.mkdir(), _mcp_put(outside / 'words.json', {}))
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        subprocess.run(['cmd', '/c', 'mklink', '/J', str(link), str(outside)], check=True, capture_output=True)
    _ = (refused(call(_mcp_server, 'reelforge_export_subtitles', words='link/words.json', out='o'), -32010, 'PATH_OUTSIDE_ROOT'), refused(call(_mcp_server, 'reelforge_plan_brief',
      template='x', out='link/new'), -32010, 'PATH_OUTSIDE_ROOT'))
    assert [p.name for p in outside.iterdir()] == ['words.json']
def test_paths_inside_files_are_checked_too(_mcp_server, tmp_path):
    _ = ((root := _mcp_server.work.root), (tmp_path / 'x.mp4').write_bytes(b'x'), _mcp_put(root / 't.json', {'total_frames': 2, 'cuts': [{'id': 'a', 'first': 0, 'last': 1,
      'source': '../x.mp4'}]}), refused(call(_mcp_server, 'reelforge_assemble', timeline='t.json', out='o'), -32010, 'PATH_OUTSIDE_ROOT'), (brief := json.loads((
      ROOT / 'reelforge/pipeline/demo_brief.json').read_text(encoding='utf-8'))))
    for change in ({'audio': '../x.mp4'}, {'suite': '../x.yaml'}, {'shots': [{'picture': 'a', 'cause': 'b', 'seconds': 2, 'params': {'subject': {'glb': '../x.glb'}}}]}, {'shots':
      [{'picture': 'a', 'cause': 'b', 'seconds': 2, 'source': str(tmp_path / 'x.mp4')}]}):
        _ = (_mcp_put(root / 'b.json', brief | change), refused(call(_mcp_server, 'reelforge_plan_brief', brief='b.json', out='o'), -32010, 'PATH_OUTSIDE_ROOT'))
    assert not (root / 'o').exists()
def test_a_playlist_is_not_a_video(_mcp_server, tmp_path):
    _ = ((_mcp_server.work.root / 'list.mp4').write_text(f"#EXTM3U\n#EXTINF:1,\n{(tmp_path / 'x.ts').as_posix()}\n", encoding='utf-8'), (r := call(_mcp_server,
      'reelforge_audit_qa', video='list.mp4')['result']))
    assert r['isError'] and r['structuredContent']['error_code'] == 'TOOL_FAILED' and ('not a video' in r['structuredContent']['message'])
def test_nothing_is_overwritten(_mcp_server):
    _ = ((_mcp_server.work.root / 'full').mkdir(), (keep := _mcp_put(_mcp_server.work.root / 'full/brief.json', {'mine': 1})), (r := call(_mcp_server, 'reelforge_plan_brief',
      template='x', out='full')['result']))
    assert r['isError'] and 'not empty' in r['content'][0]['text'] and (json.loads(keep.read_text()) == {'mine': 1})
@pytest.mark.parametrize('name, args', [('reelforge_doctor', {'x': 1}), ('reelforge_plan_brief', {'out': 'o'}), ('reelforge_plan_brief', {'brief': 'a', 'template': 'b', 'out':
  'o'}), ('reelforge_assemble', {'out': 'o'}), ('reelforge_assemble', {'demo': True, 'words': 'w', 'out': 'o'}), ('reelforge_audit_qa', {}), ('reelforge_audit_qa', {'video': 3}),
  ('reelforge_audit_qa', {'video': 'a\x00b'}), ('reelforge_export_subtitles', {'words': 'w', 'out': 'o', 'width': 'wide'}), ('reelforge_audit_qa', [1])])
def test_bad_arguments_have_a_code(_mcp_server, name, args):
    refused(_mcp_ask(_mcp_server, 'tools/call', {'name': name, 'arguments': args}), -32602, 'INVALID_ARGUMENT')
def test_doctor(_mcp_server):
    r = good(call(_mcp_server, 'reelforge_doctor'))
    assert {'python', 'ffmpeg', 'plugins'} <= {c['check'] for c in r['checks']} | {'plugins'}
@needs_ffmpeg
def test_plan_brief(_mcp_server, monkeypatch):
    _ = (monkeypatch.setattr('reelforge.pipeline.autopilot.synthesize', lambda *a, **k: pytest.fail('a plan must not start a speech program')), (r := good(call(_mcp_server,
      'reelforge_plan_brief', template='How rivers bend', out='plan'))))
    assert r['status'] == 'HOLD' and r['files'] == ['plan/brief.json', 'plan/storyboard.json'] and ('sample material' in r['note'])
    brief = json.loads((_mcp_server.work.root / 'plan/brief.json').read_text(encoding='utf-8'))
    brief['shots'][0] |= {'stock_query': 'river', 'params': {}}
    _ = (brief.__setitem__('voiceover', {'segments': [{'id': 'v', 'shot_id': brief['shots'][0]['id'], 'text': 'Water turns.', 'provider': 'silent'}]}), _mcp_put(
      _mcp_server.work.root / 'mine.json', brief))
    assert good(call(_mcp_server, 'reelforge_plan_brief', brief='mine.json', out='again'))['status'] == 'HOLD'
    monkeypatch.setitem(SOURCES, 'clips', lambda: pytest.fail('a plan must not start a source plugin'))
    del brief['shots'][0]['stock_query']
    _ = (brief['shots'][0].__setitem__('fetch', {'plugin': 'clips', 'ref': 'x'}), _mcp_put(_mcp_server.work.root / 'fetch.json', brief))
    assert good(call(_mcp_server, 'reelforge_plan_brief', brief='fetch.json', out='fetched'))['status'] == 'HOLD'
    _ = (_mcp_put(_mcp_server.work.root / 'bad.json', {k: v for k, v in brief.items() if k != 'voiceover'} | {'shots': [brief['shots'][1] | {'engine': 'flow', 'kind': 'video',
      'params': {}}]}), (r := good(call(_mcp_server, 'reelforge_plan_brief', brief='bad.json', out='third'))))
    assert r['status'] == 'FAIL' and r['stages'][-1]['detail']
@needs_ffmpeg
def test_assemble_then_audit_and_subtitles(_mcp_server, _mcp_film):
    _ = ((root := _mcp_server.work.root), (words := Words(timing_source='script_estimated', words=tuple(estimate_words('Look at this', 'a', 0.1, 1.8)))), _mcp_put(
      root / 'words.json', words.model_dump(mode='json')), _mcp_put(root / 't.json', {'width': 540, 'height': 960, 'total_frames': 96, 'audio': 'clip.mp4', 'cuts': [{'id': 'a',
      'first': 0, 'last': 95, 'source': 'clip.mp4'}], 'cards': [{'text': 'Up here', 'first': 0, 'last': 47, 'position': 'top', 'backing': 'edge_band'}]}), (r := good(call(
      _mcp_server, 'reelforge_assemble', timeline='t.json', words='words.json', out='film'))))
    assert r['film'] == 'film/film.mp4' and r['frames'] == 96 and ([c['style'] for c in r['cards']] == ['edge_band'] * 2)
    r = good(call(_mcp_server, 'reelforge_audit_qa', video=r['film'], timeline=r['timeline'], min_shots=1))
    assert (r['structure']['contrast']['top'] >= 4.5 and r['structure']['contrast']['karaoke_highlight'] >= 4.5 and (r['technical']['frozen_background'] == [])) and (abs(r[
      'length']['sound_s'] - r['length']['picture_s']) < 0.1 and (not [f for f in r['fails'] if 'sound lasts' in f]))
    r = good(call(_mcp_server, 'reelforge_export_subtitles', words='words.json', out='subs', width=540, height=960))
    assert r['files'] == ['subs/words.ass', 'subs/words.srt'] and 'Look at this' in (root / 'subs/words.srt').read_text(encoding='utf-8')
@needs_ffmpeg
def test_audit_finds_defects(_mcp_server, make_video):
    _ = ((root := _mcp_server.work.root), (still := np.full((960, 540, 3), 90, np.uint8)), (root / 'still.mp4').write_bytes(make_video([still] * 48, audio='anullsrc').read_bytes()
      ), (r := good(call(_mcp_server, 'reelforge_audit_qa', video='still.mp4'))))
    assert r['verdict'] == 'FAIL' and any('static' in f for f in r['fails']) and (r['technical']['loudness']['true_peak'] is None)
    _ = (_mcp_run([_mcp_tool('ffmpeg'), '-v', 'error', '-i', str(root / 'still.mp4'), '-t', '1', '-c:v', 'copy', '-an', str(root / 'v.mp4')]), _mcp_run([_mcp_tool('ffmpeg'), '-v',
      'error', '-i', str(root / 'v.mp4'), '-f', 'lavfi', '-t', '2', '-i', 'sine', '-c:v', 'copy', '-c:a', 'aac', str(root / 'long.mp4')]))
    assert any('the sound lasts' in f for f in good(call(_mcp_server, 'reelforge_audit_qa', video='long.mp4'))['fails'])
@needs_ffmpeg
def test_publish_pack_is_always_a_dry_run(_mcp_server, _mcp_film, monkeypatch):
    from reelforge.media import sha256_file
    from reelforge.publish import PLATFORMS, base
    _ = (monkeypatch.setattr(base, 'https', lambda *a, **k: pytest.fail('the network was used')), [monkeypatch.setenv(e, 'a-token') for e in ('REELFORGE_TIKTOK_TOKEN',
      'REELFORGE_X_TOKEN', 'REELFORGE_YOUTUBE_TOKEN')], (root := _mcp_server.work.root), _mcp_put(root / 'meta.json', {'title': 'A clip', 'privacy': 'public'}), (r := good(call(
      _mcp_server, 'reelforge_prepare_publish_pack', video='clip.mp4', meta='meta.json', out='one'))))
    assert (r['status'] == 'HOLD' and r['sent'] is False and (r['rights']['verdict'] == 'MISSING')) and (len(r['platforms']) == 6 and {p['status'] for p in r['platforms']} == {
      'dry_run'} and ('one/manifest.json' in r['files']))
    with monkeypatch.context() as patch:
        _ = (patch.setattr(PLATFORMS['youtube_shorts'], 'max_s', 0.1), (mixed := good(call(_mcp_server, 'reelforge_prepare_publish_pack', video='clip.mp4', meta='meta.json',
          out='mixed'))))
    assert mixed['status'] == r['status'] == 'HOLD' and {p['status'] for p in mixed['platforms']} == {'dry_run', 'blocked'}
    asset = {'asset_id': 'film-A', 'sha256': sha256_file(_mcp_film), 'role': 'film', 'origin': 'assembled', 'provider': 'reelforge'}
    for use, verdict, status in (('unknown', 'BLOCKED', 'FAIL'), ('allowed', 'CLEARED', 'HOLD')):
        _ = (_mcp_put(root / 'provenance.json', {'assets': [asset | {'commercial_use': use}]}), (r := good(call(_mcp_server, 'reelforge_prepare_publish_pack', video='clip.mp4',
          meta='meta.json', platforms=['tiktok'], out=use))))
        assert (r['rights']['verdict'], r['status'], r['sent']) == (verdict, status, False)
    refused(call(_mcp_server, 'reelforge_prepare_publish_pack', video='clip.mp4', meta='meta.json', platforms=['myspace'], out='z'), -32602, 'INVALID_ARGUMENT')
@needs_ffmpeg
def test_demo_film(_mcp_server):
    r = good(call(_mcp_server, 'reelforge_assemble', demo=True, out='demo'))
    assert r['status'] == 'HOLD' and (_mcp_server.work.root / r['film']).stat().st_size and ('demo/provenance.json' in r['files'])
def test_tools_match_the_readme():
    for name in ('README.md', 'README.zh-TW.md'):
        text = (ROOT / name).read_text(encoding='utf-8')
        assert set(TOOLS) == NAMES and all(f'`{n}`' in text for n in NAMES) and ('"mcpServers"' in text)
SOON = datetime.now(UTC) + timedelta(days=2)
TWO = META.model_copy(update={'postiz': pub.PostizTarget(channels=[{'id': 'ch-1', 'type': 'youtube'}, {'id': 'ch-2', 'type': 'mastodon', 'settings': {'x': 1}}], schedule_at=SOON)})
def _postiz_server(*states, posts=None):
    return ((rows := [{'id': f'p{i}', 'state': s, 'error': 'too long' if s == 'ERROR' else None, 'releaseURL': f'https://example.com/{i}'} for i, s in enumerate(states, 1)]),
      FakeWeb(('/integrations', [[{'id': 'ch-1', 'identifier': 'youtube', 'disabled': False}, {'id': 'ch-2', 'identifier': 'mastodon', 'disabled': False}]]), ('/upload', {'id':
      'm1', 'path': 'https://post.example.com/m1.mp4', 'status': 'ready'}), ('/posts?', {'posts': rows}), ('/posts', posts if posts is not None else [[{'postId': 'p1',
      'integration': 'ch-1'}, {'postId': 'p2', 'integration': 'ch-2'}]])))[-1]
def test_a_scheduled_post_is_asked_about_and_not_sent_twice(tmp_path, tokens):
    _ = ((web := _postiz_server()), (r := send('postiz', web, tmp_path, TWO)))
    assert (r.status == 'processing' and r.post_id == 'p1,p2' and ('will not be sent twice' in r.detail) and any('mastodon' in w for w in r.warnings)) and [(m, u.removeprefix(
      POSTIZ_URL)) for m, u, *_ in web.calls] == [('GET', '/integrations'), ('POST', '/upload'), ('POST', '/posts')] and all((h['Authorization'] == TOKEN for _, _, h, _ in
      web.calls))
    form = web.calls[1][3]
    assert b'name="file"; filename="video.mp4"' in form and len(form) > FACTS['bytes'] and web.calls[1][2]['Content-Type'].startswith('multipart/form-data; boundary=')
    body = json.loads(web.calls[2][3])
    assert body['type'] == 'schedule' and datetime.fromisoformat(body['date']) == SOON.replace(microsecond=0)
    first, second = body['posts']
    assert (first['integration'] == {'id': 'ch-1'} and first['value'][0]['image'] == [{'id': 'm1', 'path': 'https://post.example.com/m1.mp4', 'thumbnailTimestamp': 1500}]
      ) and first['settings'] == {'__type': 'youtube', 'title': META.title, 'type': 'public', 'selfDeclaredMadeForKids': 'no', 'made_with_ai': True, 'tags': [{'value': t, 'label':
      t} for t in META.tags]} and (second['settings'] == {'__type': 'mastodon', 'x': 1} and META.title in second['value'][0]['content'])
    for states, want in ((('QUEUE', 'QUEUE'), 'processing'), (('PUBLISHED', 'ERROR'), 'unknown'), (('PUBLISHED',), 'unknown'), (('PUBLISHED',) * 2, 'published'), ((),
      'already_sent')):
        web = _postiz_server(*states)
        assert send('postiz', web, tmp_path, TWO).status == want and all((m == 'GET' for m, *_ in web.calls))
    assert not any(TOKEN in p.read_text(encoding='utf-8') for f in (tmp_path / 'postiz', tmp_path / 'state') for p in f.rglob('*.*'))
@pytest.mark.parametrize('change, kind, status', [({'mode': 'draft', 'privacy': 'private'}, 'draft', 'drafted'), ({}, 'now', 'processing')])
def test_mode_decides_between_draft_and_post(change, kind, status, tmp_path, tokens):
    web = _postiz_server(posts=[[{'postId': 'p1', 'integration': 'ch-1'}]])
    assert send('postiz', web, tmp_path, META.model_copy(update=change)).status == status and json.loads(web.calls[-1][3])['type'] == kind
def test_a_refused_film_may_be_sent_again(tmp_path, tokens):
    assert send('postiz', _postiz_server(), tmp_path, TWO).status == 'processing'
    r = send('postiz', _postiz_server('ERROR', 'ERROR'), tmp_path, TWO)
    assert r.status == 'failed' and 'too long' in r.detail and (send('postiz', _postiz_server(), tmp_path, TWO).status == 'processing')
@pytest.mark.parametrize('use, provenance, status', [('allowed', True, 'processing'), ('unknown', True, 'blocked'), ('forbidden', True, 'blocked'), ('', False, 'blocked')])
def test_rights_gate(use, provenance, status, tmp_path, tokens):
    _ = ((web := _postiz_server()), (r := send('postiz', web, tmp_path, TWO, provenance=record(use) if provenance else None, rights_confirmed=False)))
    assert r.status == status and bool(web.calls) is (status != 'blocked') and (status != 'blocked' or ('rights' in r.errors[0] and Receipts().read() == {}))
@pytest.mark.parametrize('target, change, check', [(None, {}, 'channels'), ({'channels': [{'id': 'a', 'type': 'mastodon'}]}, {'privacy': 'unlisted'}, 'privacy'), ({'channels': [{
  'id': 'a', 'type': 'youtube'}], 'schedule_at': '2020-01-01T00:00:00Z'}, {}, 'schedule_at'), ({'channels': [{'id': 'a', 'type': 'youtube', 'settings': {'type': 'public'}}]}, {},
  'youtube settings'), ({'channels': [{'id': 'a', 'type': 'x'}]}, {'title': '光' * 150}, 'x post text')])
def test_problems_are_found_before_anything_is_sent(target, change, check, tmp_path, tokens):
    web, meta = (_postiz_server(), META.model_copy(update={'postiz': target and pub.PostizTarget(**target), **change}))
    r = send('postiz', web, tmp_path, meta)
    assert r.status == 'blocked' and web.calls == [] and any(e.startswith(check) for e in r.errors), r.errors
@pytest.mark.parametrize(
    "error, status",
    [(pub.PublishError(f"HTTP 401: {TOKEN}"), "failed"), (pub.PublishError("HTTP 429: slow down"), "failed"), (pub.OutcomeUnknown("HTTP 502"), "unknown"), ([[]], "unknown")],
)
def test_errors_of_the_last_request(error, status, tmp_path, tokens):
    r = send('postiz', _postiz_server(posts=error), tmp_path, TWO)
    assert r.status == status and TOKEN not in r.detail
    web = _postiz_server()
    assert (send('postiz', web, tmp_path, TWO).status == 'unknown') is (status == 'unknown')
def test_channels_and_address_are_checked_first(tmp_path, tokens, monkeypatch):
    def go(web=None, **channel):
        return ((web := (web or _postiz_server())), (send('postiz', web, tmp_path, META.model_copy(update={'postiz': pub.PostizTarget(channels=[{'id': 'ch-1', 'type': 'youtube',
          **channel}])})), web))[-1]
    for channel, text in (({'id': 'gone'}, 'not connected'), ({'id': 'ch-2'}, 'is mastodon, not youtube')):
        r, web = go(**channel)
        assert r.status == 'failed' and text in r.detail and (len(web.calls) == 1)
    r, _ = go(FakeWeb(('/integrations', [[{'id': 'ch-1', 'identifier': 'youtube', 'disabled': True}]])))
    assert 'disabled' in r.detail
    for bad in ('https://post.example.com', 'post.example.com/public/v1', 'https://user:pw@post.example.com/public/v1'):
        monkeypatch.setenv('POSTIZ_API_URL', bad)
        r, web = go()
        assert r.status == 'failed' and 'POSTIZ_API_URL' in r.detail and (bad not in r.detail) and (web.calls == [])
def test_plain_http_only_for_this_machine(monkeypatch):
    class Opener:
        def open(self, request, timeout):
            raise OSError('closed')
    monkeypatch.setattr(pub.urllib.request, 'build_opener', lambda *a: Opener())
    with pytest.raises(pub.OutcomeUnknown):
        pub.https('GET', 'http://127.0.0.1:4007/api/public/v1/integrations', {})
    for url in ('http://post.example.com/x', 'http://127.0.0.1.example.com/x', 'file:///x', 'http://localhost@example.com/'):
        with pytest.raises(pub.PublishError, match='https'):
            pub.https('GET', url, {})
def test_meta_without_postiz_is_written_as_before():
    assert 'postiz' not in Meta(title='x').model_dump() and 'postiz' in META.model_dump()
    for bad in ({'channels': []}, {'channels': [{'id': 'a', 'type': 'x'}] * 2}, {'channels': [{'id': 'a', 'type': 'x'}], 'schedule_at': '2027-01-01T00:00:00'}):
        with pytest.raises(ValidationError):
            Meta(title='x', postiz=bad)
_silence_W, _silence_H, F24 = (64, 48, Fraction(24))
TONES = [(0.5, 1.5, 300), (3.0, 4.0, 600), (6.2, 7.4, 900)]
def _silence_spoken(*items):
    return Words(timing_source='manual', words=tuple((Word(word=w, start_s=a, end_s=b, segment_id='s', line_idx=i) for i, (w, a, b) in enumerate(items))))
WORDS = _silence_spoken(('Hello, ', 0.55, 1.05), ('你', 1.05, 1.45), ('好。', 3.02, 3.98), ('End.', 6.3, 7.3))
def gray(i):
    return np.concatenate([np.full((_silence_H, _silence_W // 2, 3), 20 + 13 * v, np.uint8) for v in divmod(i, 16)], axis=1)
def _silence_number(frame):
    a, b = (round((frame[8:-8, s].mean() - 20) / 13) for s in (slice(6, _silence_W // 2 - 6), slice(_silence_W // 2 + 6, _silence_W - 6)))
    return a * 16 + b
def write(path, x):
    with wave.open(str(path), 'wb') as f:
        _ = (f.setparams((1, 2, _silence_RATE, 0, 'NONE', '')), f.writeframes((x * 32767).astype('<i2').tobytes()))
    return path
def tones(seconds):
    return ((t := (np.arange(round(seconds * _silence_RATE)) / _silence_RATE)), sum((0.4 * np.sin(2 * np.pi * hz * t) * ((t >= a) & (t < b)) for a, b, hz in TONES)) + 0.0005 *
      np.sin(2 * np.pi * 50 * t))[-1]
@pytest.fixture(scope='module')
def talk(tmp_path_factory):
    d, out = (tmp_path_factory.mktemp('訪談'), {})
    for fps in (F24, Fraction(30000, 1001)):
        _ = ((n := round(8 * fps)), (wav := write(d / f'{n}.wav', tones(n / fps))))
        with Encoder(d / f'talk {n}.mp4', _silence_W, _silence_H, fps, audio=wav, frames=n) as e:
            _ = [e.write(gray(i).tobytes()) for i in range(n)]
        out[fps] = d / f'talk {n}.mp4'
    return out
def pitch(x):
    return np.abs(np.fft.rfft(x * np.hanning(len(x)))).argmax() * _silence_RATE / len(x)
def test_silences_and_kept_frames(tmp_path):
    _ = ((wav := write(tmp_path / 'a.wav', tones(8))), (quiet := silences(wav, -40, 0.5)))
    assert np.allclose(quiet, [(0, 0.5), (1.5, 3), (4, 6.2), (7.4, 8)], atol=0.011) and (silences(wav, -40, 1.6) == quiet[2:3] and silences(wav, -90, 0.5) == [])
    runs, spared = keep(quiet, 192, F24, 0.1)
    assert spared == 0 and [r.at for r in runs] == [0, runs[0].count, runs[0].count + runs[1].count]
    for r, (a, b, _) in zip(runs, TONES, strict=True):
        assert a - 0.1 - 1 / 24 - 0.011 <= r.first / 24 <= a and b <= (r.first + r.count) / 24 <= b + 0.1 + 1 / 24 + 0.011
    assert keep([], 192, F24, 0.1)[0] == [(0, 192, 0)]
    with pytest.raises(ValueError, match='everything is below'):
        keep([(0, 8)], 192, F24, 0.1)
def test_a_word_is_never_cut_and_keeps_text_length_and_caption():
    _ = ((quiet := [(1.0, 5.0)]), (words := _silence_spoken(('before ', 0.2, 0.9), ('whisper', 2.5, 3.0), ('after', 5.1, 5.6))))
    runs, spared = keep(quiet, 144, F24, 0.1, words.words)
    assert spared == 12 and [(r.first, r.count) for r in runs] == [(0, 27), (60, 12), (117, 27)]
    new = retime(words, runs, F24)
    assert [(w.word, w.segment_id, w.line_idx) for w in new.words] == [(w.word, w.segment_id, w.line_idx) for w in words.words] and new.timing_source == 'manual'
    for r, old, w in zip(runs, words.words, new.words):
        assert w.start_s - r.at / 24 == pytest.approx(old.start_s - r.first / 24, abs=2e-06) and w.end_s - w.start_s == pytest.approx(old.end_s - old.start_s, abs=2e-06)
@needs_ffmpeg
@pytest.mark.parametrize('fps', [F24, Fraction(30000, 1001)], ids=['24', '29.97'])
def test_picture_sound_and_words_share_every_cut(talk, tmp_path, fps):
    _ = ((out := (tmp_path / 'out')), (r := trim(talk[fps], out, words=WORDS)), (kept := [i for k in r['kept'] for i in range(k['first'], k['last'] + 1)]))
    assert (len(r['kept']) == 3 and r['frames'] == len(kept) == probe(out / 'film.mp4')['frames']) and r['removed_s'] == pytest.approx(float((r['frames_before'] - len(kept))
      / fps), abs=0.001) and ([_silence_number(f) for f in decode(out / 'film.mp4', _silence_W, _silence_H)] == kept) and (abs(audio_seconds(out / 'film.mp4') - len(kept) / fps)
      <= 0.1 and abs(r['sound_minus_picture_s']) <= 0.1)
    with wave.open(str(out / 'audio.wav')) as f:
        assert f.getnframes() == round(len(kept) / fps * _silence_RATE)
        x = np.frombuffer(f.readframes(f.getnframes()), '<i2') / 32768
    for a, b, hz in TONES:
        _ = ((k := next((k for k in r['kept'] if k['first'] / fps <= a and b <= (k['last'] + 1) / fps))), (by := float((k['at'] - k['first']) / fps)), (on := (np.flatnonzero(
          np.abs(x[round(k['at'] / fps * _silence_RATE):]) > 0.05)[0] + round(k['at'] / fps * _silence_RATE))))
        assert abs(on / _silence_RATE - (a + by)) < 0.003 and abs(pitch(x[round((a + by + 0.1) * _silence_RATE):round((b + by - 0.1) * _silence_RATE)]) - hz) < 3
    new = Words.model_validate_json((out / 'words.json').read_bytes())
    assert ''.join(w.word for w in new.words) == ''.join(w.word for w in WORDS.words)
    for old, w in zip(WORDS.words, new.words, strict=True):
        then = [int((s + 1e-06) * fps) for s in (old.start_s, w.start_s)]
        assert kept[then[1]] == then[0] and w.end_s - w.start_s == pytest.approx(old.end_s - old.start_s, abs=2e-06)
    assert (out / 'timeline.json').exists() == (fps == F24) and bool(r['notes']) == (fps != F24)
    if fps == F24:
        tl = Timeline.model_validate_json((out / 'timeline.json').read_bytes())
        assert tl.source_errors() == [] and tl.total_frames == len(kept)
        assemble(tl, tmp_path / 'again.mp4')
        assert [_silence_number(f) for f in decode(tmp_path / 'again.mp4', _silence_W, _silence_H)] == kept
@needs_ffmpeg
def test_cli_and_refusals(talk, tmp_path, capsys):
    film, words, out = (str(talk[F24]), tmp_path / 'words.json', tmp_path / 'out')
    words.write_text(WORDS.model_dump_json(), encoding='utf-8')
    assert cli.main(['trim-silence', film, '--out', str(out), '--words', str(words), '--min-silence', '2']) == 0
    r = json.loads(capsys.readouterr().out)
    assert (len(r['kept']) == 2 and set(r['files']) == {'film.mp4', 'audio.wav', 'words.json', 'timeline.json'} and (str(tmp_path) not in json.dumps(r))) and sorted(p.name for
      p in out.iterdir()) == sorted([*r['files'], 'trim_report.json'])
    _ = ((late := (tmp_path / 'late.json')), late.write_text(_silence_spoken(('x', 60, 61)).model_dump_json(), encoding='utf-8'))
    for args, why in (
        ([film, "--out", str(out)], "words.json of another run"),
        ([film, "--out", str(tmp_path), "--words", str(words)], "would replace words.json"),
        ([str(out / "film.mp4"), "--out", str(out), "--words", str(late)], "would replace the film"),
        ([film, "--out", str(tmp_path / "b"), "--words", str(late)], "another film"),
        ([film, "--out", str(tmp_path / "b"), "--threshold-db", "3"], "threshold_db"),
        ([film, "--out", str(tmp_path / "b"), "--threshold-db", "-1"], "everything is below"),
    ):
        assert cli.main(['trim-silence', *args]) == 1 and why in capsys.readouterr().err
_stock_KEY = 'k3y-of-the-test'
class Web:
    def __init__(self, **answers):
        self.answers, self.calls, self.slept = (answers, [], [])
    def __call__(self, request, timeout):
        self.calls.append(request)
        for part, answer in self.answers.items():
            if part in request.full_url:
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if isinstance(answer, BaseException):
                    raise answer
                return ((r := io.BytesIO(answer)), setattr(r, 'headers', {'Content-Length': str(len(answer))}), r)[-1]
        raise AssertionError('unexpected request')
    def fetch(self, *a, **kw):
        return stock.fetch(*a, sleep=self.slept.append, **kw)
def error(code, **headers):
    m = email.message.Message()
    for k, v in headers.items():
        m[k.replace('_', '-')] = v
    return urllib.error.HTTPError(f'https://x.example.com/?key={_stock_KEY}', code, 'no', m, io.BytesIO(b''))
def pexels(*clips):
    return json.dumps({'videos': [{'id': i, 'url': f'https://www.pexels.com/video/{i}/', 'duration': s, 'user': {'name': f'Maker {i}'}, 'video_files': [{'file_type': 'video/mp4',
      'width': w, 'height': h, 'link': f'https://videos.pexels.com/video-files/{i}/{w}.mp4'} for w, h in sizes]} for i, s, sizes in clips]}).encode()
def pixabay(*clips):
    return json.dumps({'hits': [{'id': i, 'pageURL': f'https://pixabay.com/videos/id-{i}/', 'duration': s, 'user': f'maker{i}', 'videos': {'large': {'url': '', 'width': 0,
      'height': 0}, 'medium': {'url': f'https://cdn.pixabay.com/video/{i}.mp4', 'width': w, 'height': h}}} for i, s, (w, h) in clips]}).encode()
TALL = [(540, 960), (1080, 1920), (2160, 3840)]
@pytest.fixture
def _stock_web(monkeypatch, make_video):
    return (monkeypatch.setenv('PEXELS_API_KEY', _stock_KEY), (clip := make_video(moving(60, 540, 960), fps=30).read_bytes()), (w := Web(**{'api.pexels.com': pexels((1, 9, [(1920,
      1080)]), (2, 2, TALL), (3, 9, TALL), (4, 9, TALL)), 'videos.pexels.com': clip, 'pixabay.com/api': pixabay((7, 9, (1920, 1080)), (8, 9, (1080, 1920))), 'cdn.pixabay.com':
      clip})), monkeypatch.setattr(stock, '_open', w), w)[-1]
@needs_ffmpeg
def test_the_first_fitting_clip_is_fetched_once(_stock_web, monkeypatch, tmp_path):
    c, (search, load) = (_stock_web.fetch('ocean waves', 2), _stock_web.calls)
    assert ('orientation=portrait' in search.full_url and 'query=ocean+waves' in search.full_url and (search.get_header('Authorization') == _stock_KEY)) and (
      load.full_url.endswith('/3/1080.mp4') and load.get_header('Authorization') is None) and (c.provider == 'pexels' and c.rights['source_url'].endswith('/3/') and (c.rights[
      'creator'] == 'Maker 3')) and (c.rights['commercial_use'] == 'allowed' and 'not cleared' in c.caveat)
    monkeypatch.delenv('PEXELS_API_KEY')
    assert _stock_web.fetch('Ocean Waves', 2) == c and len(_stock_web.calls) == 2
    c.source.path.write_bytes(b'damaged')
    assert (sha256_file(_stock_web.fetch('ocean waves', 2).source.path) and len(_stock_web.calls) == 3) and _stock_web.fetch('ocean waves', 2, used={c.rights['source_url']}
      ).rights['creator'] == 'Maker 4' and (_stock_KEY not in ''.join(f.read_text(encoding='utf-8') for f in (tmp_path / 'state/stock').glob('*.json')))
@needs_ffmpeg
def test_pixabay_is_asked_when_pexels_has_nothing(_stock_web, monkeypatch):
    _ = (monkeypatch.setenv('PIXABAY_API_KEY', _stock_KEY), _stock_web.answers.__setitem__('api.pexels.com', pexels()), (c := _stock_web.fetch('harbour', 2)))
    assert (c.provider == 'pixabay' and c.rights['source_url'].endswith('id-8/') and (c.rights['license_id'] == 'Pixabay Content License')
      ) and 'safesearch=true' in _stock_web.calls[1].full_url
@needs_ffmpeg
def test_limits_are_waited_for_and_then_reported(_stock_web):
    _ = ((good := _stock_web.answers['api.pexels.com']), _stock_web.answers.__setitem__('api.pexels.com', [error(429, Retry_After='7'), error(503), TimeoutError(), good]))
    assert _stock_web.fetch('a', 2) and _stock_web.slept == [7, 2, 4]
    _stock_web.answers['api.pexels.com'] = error(429)
    with pytest.raises(stock.StockError, match='429 after 4 tries'):
        _stock_web.fetch('b', 2)
    _ = (_stock_web.slept.clear(), _stock_web.answers.__setitem__('api.pexels.com', error(429, Retry_After='3600')))
    with pytest.raises(stock.StockError, match='wait 3600 s'):
        _stock_web.fetch('b', 2)
    assert _stock_web.slept == []
@pytest.mark.parametrize(
    "answer, word",
    [
        (error(401), "check PEXELS_API_KEY"),
        (error(404), "HTTP 404"),
        (b"<html>", "unusable answer"),
        (b'{"videos": [{}]}', "unusable answer"),
        (b"[]", "unusable answer"),
        (pexels((1, 9, [(1920, 1080)])), "no unused portrait clip"),
        (pexels((1, 9, [(180, 320)])), "no unused portrait"),
    ],
)
def test_bad_answers_are_explained_without_the_key(_stock_web, answer, word):
    _stock_web.answers['api.pexels.com'] = answer
    with pytest.raises(stock.StockError, match=word) as e:
        _stock_web.fetch('a', 2)
    assert _stock_KEY not in str(e.value) and _stock_web.slept == []
@needs_ffmpeg
def test_other_hosts_and_broken_files_are_refused(_stock_web, tmp_path):
    _stock_web.answers['api.pexels.com'] = pexels((3, 9, TALL)).replace(b'https://videos.pexels.com', b'https://evil.example.com')
    with pytest.raises(stock.StockError, match='no unused portrait'):
        _stock_web.fetch('a', 2)
    _stock_web.answers |= {'api.pexels.com': pexels((3, 9, TALL)), 'videos.pexels.com': b'not a film'}
    with pytest.raises(stock.StockError, match='cannot be decoded'):
        _stock_web.fetch('b', 2)
    assert not [f for f in (tmp_path / 'state/stock').iterdir() if f.suffix != '.json']
def test_no_key_names_both_variables():
    with pytest.raises(stock.StockError, match='set PEXELS_API_KEY or PIXABAY_API_KEY'):
        stock.fetch('a', 2)
def test_stock_query_in_a_brief():
    shot = {'picture': 'p', 'cause': 'c', 'seconds': 1, 'stock_query': 'sea'}
    assert json.loads(brief(shots=[shot]).model_dump_json())['shots'][0]['stock_query'] == 'sea' and 'stock_query' not in brief().model_dump_json()
    for bad in ({'source': 'a.mp4'}, {'engine': 'procedural'}):
        with pytest.raises(ValidationError, match='stock_query finds the clip'):
            brief(shots=[{**shot, **bad}])
@needs_ffmpeg
@needs_font
def test_stock_shots_go_through_the_whole_pipeline(_stock_web, tmp_path):
    _ = ((shot := {'picture': 'p', 'cause': 'c', 'seconds': 1.5, 'stock_query': 'sea', 'card': 'Sea'}), (fx := {'picture': 'p', 'cause': 'c', 'seconds': 1, 'params': {'effect':
      'ribbons'}}), (b := brief(shots=[shot, fx])), (r := Autopilot(b, tmp_path / 'o').run()))
    assert r['status'] == 'HOLD', r['stages'][-1]['detail']
    assert (r['stages'][1]['engines']['shot-02'] == 'source' and r['stages'][4]['converted'] == ['shot-02']) and r['stages'][1]['stock'] == {'shot-02':
      'https://www.pexels.com/video/3/'}
    _ = ((record := {a['asset_id']: a for a in json.loads((tmp_path / 'o/provenance.json').read_text(encoding='utf-8'))['assets']}), (a := record['shot-02']))
    assert (a['provider'], a['creator'], a['license_id'], a['commercial_use'], a['origin']) == ('pexels', 'Maker 3', 'Pexels License', 'allowed', 'provided') and (a['source_url']
      == 'https://www.pexels.com/video/3/' and 'not cleared' in a['caveat'] and ('caveat' not in record['hook-a']) and ('shot-02' in record['film-A']['parents']))
    _ = ((calls := len(_stock_web.calls)), (r := Autopilot(brief(shots=[shot, fx], assets=[{'asset_id': 'shot-02', 'commercial_use': 'forbidden'}]), tmp_path / 'o').run()))
    assert r['error_code'] == 'RIGHTS_BLOCKED' and 'shot-02: commercial use forbidden' in r['stages'][-1]['detail'] and (len(_stock_web.calls) == calls)
    a = next(x for x in json.loads((tmp_path / 'o/provenance.json').read_text(encoding='utf-8'))['assets'] if x['asset_id'] == 'shot-02')
    assert a['creator'] == 'Maker 3'
def test_a_missing_clip_has_its_own_error_code_and_hooks_share_one(tmp_path, monkeypatch):
    _ = ((hook := {'picture': 'a', 'cause': 'b', 'seconds': 1, 'stock_query': 'sea'}), (b := brief(hooks=[{**hook, 'card': 'A'}, {**hook, 'card': 'B'}], shots=[hook])), (
      r := Autopilot(b, tmp_path / 'o').run()))
    assert r['error_code'] == 'STOCK_UNAVAILABLE' and r['stages'][-1]['name'] == 'routing'
    seen = []
    def fetch(query, seconds, w, h, *, used):
        return (seen.append(len(used)), stock.Clip(source=stock.SourceRef(path=f'{len(seen)}.mp4'), provider='pexels', rights={'source_url': str(len(seen))}))[-1]
    _ = (monkeypatch.setattr(stock, 'fetch', fetch), (pilot := Autopilot(b, tmp_path / 'o', ab=True)), pilot.resolve(), pilot.find_stock())
    assert seen == [0, 1] and pilot.sources['hook-a'] == pilot.sources['hook-b'] != pilot.sources['shot-02']
_studio_EVIL = '<img src=x onerror="document.title=1">'
@pytest.fixture
def _studio_root(tmp_path):
    return ((p := (tmp_path / 'root' / '影片')), p.mkdir(parents=True), shutil.copyfile(DEMO, p / 'brief.json'), (p / 'film_A.mp4').write_bytes(bytes(range(256)) * 1000), (
      p / 'secret.txt').write_text('s', encoding='utf-8'), (tmp_path / 'root' / 'no project').mkdir(), (tmp_path / 'outside').mkdir(), shutil.copyfile(DEMO,
      tmp_path / 'outside' / 'brief.json'), p.parent)[-1]
def sha(folder):
    return hashlib.sha256((folder / 'brief.json').read_bytes()).hexdigest()
@pytest.fixture
def _studio_web(_studio_root):
    _ = ((s := _studio_Server(_studio_root)), threading.Thread(target=s.serve_forever, kwargs={'poll_interval': 0.02}, daemon=True).start())
    yield s
    _ = (s.shutdown(), s.server_close())
def _studio_ask(_studio_web, method, path, body=None, raw=False, **headers):
    _ = ((c := http.client.HTTPConnection('127.0.0.1', _studio_web.server_address[1], timeout=20)), (own := {'Host': _studio_web.address, 'Origin': f'http://{_studio_web.address}'
      , 'X-ReelForge-Token': _studio_web.studio.token, 'Content-Type': 'application/json'}))
    own |= {k.replace('_', '-'): v for k, v in headers.items()}
    _ = (c.putrequest(method, path, skip_host=True, skip_accept_encoding=True), (data := (b'' if body is None else body if isinstance(body, bytes) else json.dumps(body).encode())))
    if method == 'POST' and 'Content-Length' not in own:
        own['Content-Length'] = str(len(data))
    for k, v in own.items():
        _ = c.putheader(k, v) if v is not None else None
    return (c.endheaders(data), (r := c.getresponse()), (got := r.read()), c.close(), (r.status, dict(r.headers), got) if raw else (r.status, json.loads(got)))[-1]
def _studio_media(_studio_web, file='film_A.mp4', project='影片', token=None, method='GET', **headers):
    from urllib.parse import urlencode
    return ((q := urlencode({'project': project, 'file': file, 'token': _studio_web.studio.media_token if token is None else token})), _studio_ask(_studio_web, method,
      f'/media?{q}', raw=True, Origin=None, X_ReelForge_Token=None, **headers))[-1]
def test_only_this_machine_is_served(_studio_web, _studio_root):
    assert _studio_web.server_address[0] == '127.0.0.1' and _studio_web.socket.getsockname()[0] == '127.0.0.1'
    for args in (['--host', '0.0.0.0'], ['--bind', '0.0.0.0']):
        with pytest.raises(SystemExit):
            cli.main(['studio', '--root', str(_studio_root), *args])
    assert '0.0.0.0' not in (ROOT / 'reelforge/studio/server.py').read_text(encoding='utf-8') and cli.main(['studio', '--root', str(_studio_root / 'none')]) == 1
@pytest.mark.parametrize('host', ['evil.example', 'localhost', '127.0.0.1', '127.0.0.1:1', '0.0.0.0', '', None])
def test_another_host_name_is_refused_everywhere(_studio_web, host):
    port = _studio_web.server_address[1]
    for h in {host, f'{host}:{port}' if host in ('evil.example', 'localhost', '0.0.0.0') else host}:
        for method, path in (('GET', '/'), ('GET', '/api/projects'), ('GET', '/media'), ('POST', '/api/run')):
            assert _studio_ask(_studio_web, method, path, {} if method == 'POST' else None, Host=h)[0] == 403
def test_every_action_needs_the_origin_and_the_token(_studio_web):
    other = 'http://evil.example'
    for path in ACTIONS:
        for bad in ({'Origin': None}, {'Origin': other}, {'Origin': 'null'}, {'Origin': f'http://localhost:{_studio_web.server_address[1]}'}, {'Origin':
          f'https://{_studio_web.address}'}, {'X_ReelForge_Token': None}, {'X_ReelForge_Token': 'x'}, {'X_ReelForge_Token': _studio_web.studio.media_token}, {'X_ReelForge_Token':
          'ü'}):
            assert _studio_ask(_studio_web, 'POST', path, {'project': '影片', 'action': 'film'}, **bad)[0] == 403, bad
    assert _studio_web.studio.runner.rows() == []
    for path in ('/api/projects', '/api/project?name=x', '/api/jobs'):
        assert _studio_ask(_studio_web, 'GET', path, X_ReelForge_Token=None)[0] == 403 and _studio_ask(_studio_web, 'GET',
          f"{path}{('&' if '?' in path else '?')}token={_studio_web.studio.token}", X_ReelForge_Token=None)[0] == 403
    assert _studio_media(_studio_web, token='')[0] == _studio_media(_studio_web, token=_studio_web.studio.token)[0] == 403
def test_every_start_has_another_token(_studio_web, _studio_root):
    s = _studio_Server(_studio_root)
    assert s.studio.token != _studio_web.studio.token and len(s.studio.token) >= 40 and (s.link == f'http://{s.address}/#token={s.studio.token}')
    s.server_close()
def test_headers_and_page(_studio_web):
    for path in ('/', '/app.js', '/style.css', '/nothing', '/api/projects'):
        _, h, _ = _studio_ask(_studio_web, 'GET', path, raw=True)
        policy = h['Content-Security-Policy']
        assert (policy.startswith("default-src 'self';") and 'unsafe' not in policy and ("frame-ancestors 'none'" in policy)) and (h['X-Content-Type-Options'], h[
          'Referrer-Policy'], h['Cross-Origin-Resource-Policy']) == ('nosniff', 'no-referrer', 'same-origin') and ('Access-Control-Allow-Origin' not in h)
    folder = ROOT / 'reelforge/studio'
    page, script = ((folder / 'index.html').read_text(encoding='utf-8'), (folder / 'app.js').read_text(encoding='utf-8'))
    assert not re.search('<script>|<style|\\son\\w+=|style=|https?://', page) and (not re.search(
      'innerHTML|outerHTML|insertAdjacentHTML|document\\.write|eval\\(|new Function|localSt' 'orage|sessionStorage|https?://', script)) and (script.index('history.replaceState') <
      script.index('fetch(')) and (_studio_ask(_studio_web, 'OPTIONS', '/api/run', raw=True)[0] == 501)
@pytest.mark.parametrize('headers', [{'Content_Length': str(2 << 20)}, {'Content_Length': '-1'}, {'Content_Length': None}, {'Transfer_Encoding': 'chunked'}])
def test_bodies_have_a_known_small_size(_studio_web, headers):
    assert _studio_ask(_studio_web, 'POST', '/api/run', b'', **headers)[0] == 413
def test_there_is_no_way_to_publish_or_to_spend(_studio_web):
    assert set(ACTIONS) == {'/api/save', '/api/run', '/api/cancel'}
    for path in ('/api/publish', '/api/approve', '/publish', '/api/run/publish'):
        assert _studio_ask(_studio_web, 'POST', path, {'project': '影片'})[0] == 404 == _studio_ask(_studio_web, 'GET', path)[0]
    _ = ((started := []), setattr(_studio_web.studio.runner, 'add', lambda name, action, cmd: started.append(cmd) or {}))
    for action in ('film', 'draft'):
        assert _studio_ask(_studio_web, 'POST', '/api/run', {'project': '影片', 'action': action})[0] == 200
    assert [c[:5] for c in started] == [[sys.executable, '-P', '-m', 'reelforge', 'autopilot']] * 2 and [c[8:] for c in started] == [['--ab'], ['--ab', '--draft']]
    for bad in ({'action': 'publish'}, {'action': 'film', 'args': ['--approve-publish']}, {'action': 'film', 'command': 'x'}, {'action': 'film', 'engine': 'x'}, {'action':
      'film --submit'}, {'action': 'film', 'workflow': 'w.json'}, {'action': 'covers', 'variant': '../A'}, {}):
        assert _studio_ask(_studio_web, 'POST', '/api/run', {'project': '影片'} | bad)[0] == 422
    assert len(started) == 2
    code = (ROOT / 'reelforge/studio/server.py').read_text(encoding='utf-8')
    assert 'shell=True' not in code and (not re.search('import.*publish|publish_all|--submit\\"', code))
def test_a_film_on_hold_shows_the_command_only(_studio_web, _studio_root):
    p = _studio_root / '影片'
    assert _studio_ask(_studio_web, 'GET', '/api/project?name=%E5%BD%B1%E7%89%87')[1]['publish'] is None
    _ = ((p / 'report.json').write_text(json.dumps({'status': 'HOLD', 'brief_sha256': sha(p), 'variants': 'AB', 'stages': [], 'x': float('-inf')}), encoding='utf-8'), (
      r := _studio_ask(_studio_web, 'GET', '/api/project?name=%E5%BD%B1%E7%89%87')[1]))
    assert (r['publish']['folder'] == str(_studio_root.resolve()) and len(r['publish']['commands']) == 2 and (r['report']['x'] is None)) and (all('autopilot' in c and
      '影片/brief.json' in c and ('--approve-publish' in c) for c in r['publish']['commands']) and '--variant B' in r['publish']['commands'][1])
    (p / 'report.json').write_text(json.dumps({'status': 'FAIL', 'variants': 'A', 'stages': []}), encoding='utf-8')
    assert _studio_ask(_studio_web, 'GET', '/api/project?name=%E5%BD%B1%E7%89%87')[1]['publish'] is None
def test_a_folder_name_cannot_become_an_instruction(monkeypatch):
    bad = 'a$(calc)'
    if os.name == 'nt':
        assert all('rename' in command(['reelforge', x]) for x in (bad, 'a"b', 'a`b', 'a%PATH%', 'a”b')) and command(['reelforge', 'a b & c']) == 'reelforge "a b & c"'
    else:
        assert command(['reelforge', bad]) == f"reelforge '{bad}'"
def test_only_projects_and_their_films_are_served(_studio_web, _studio_root):
    assert _studio_ask(_studio_web, 'GET', '/api/projects')[1]['projects'] == ['影片']
    for name in ('../outside', '..', str(_studio_root.parent / 'outside'), 'no project', '', '影片/../../outside'):
        from urllib.parse import quote
        assert _studio_ask(_studio_web, 'GET', f'/api/project?name={quote(name)}')[0] == 404 and _studio_ask(_studio_web, 'POST', '/api/run', {'project': name, 'action': 'film'})[
          0] == 404 and (_studio_media(_studio_web, project=name)[0] == 404)
    for file in ('secret.txt', 'brief.json', '../影片/film_A.mp4', 'film_A.mp4/../secret.txt', 'film_C.mp4', 'covers_A/../secret.txt', 'film_A.mp4\n', 'film_A.mp4\x00'):
        assert _studio_media(_studio_web, file)[0] == 404
    for path in ('/../server.py', '/server.py', '/%2e%2e/server.py', '/__init__.py'):
        assert _studio_ask(_studio_web, 'GET', path)[0] == 404
def test_links_that_lead_out_are_refused(_studio_web, _studio_root):
    try:
        _ = ((_studio_root / 'link').symlink_to(_studio_root.parent / 'outside', target_is_directory=True), (_studio_root / '影片/film_B.mp4').symlink_to(
          _studio_root.parent / 'outside/brief.json'))
    except OSError:
        import _winapi
        _ = (_winapi.CreateJunction(str(_studio_root.parent / 'outside'), str(_studio_root / 'link')), _winapi.CreateJunction(str(_studio_root.parent / 'outside'), str(
          _studio_root / '影片/covers_A')), (_studio_root.parent / 'outside/cover_1.png').write_bytes(b'x'))
        assert _studio_media(_studio_web, 'covers_A/cover_1.png')[0] == 403
    else:
        assert _studio_media(_studio_web, 'film_B.mp4')[0] == 403
    assert _studio_ask(_studio_web, 'GET', '/api/projects')[1]['projects'] == ['影片'] and _studio_ask(_studio_web, 'GET', '/api/project?name=link')[0] == 404
def test_a_brief_is_checked_before_it_is_kept(_studio_web, _studio_root):
    _ = ((path := (_studio_root / '影片/brief.json')), (p := _studio_ask(_studio_web, 'GET', '/api/project?name=%E5%BD%B1%E7%89%87')[1]), (good := json.loads(p['brief'])), good[
      'meta'].__setitem__('title', _studio_EVIL), (text := json.dumps(good, ensure_ascii=False)))
    def save(text, sha=p['sha256']):
        return _studio_ask(_studio_web, 'POST', '/api/save', {'project': '影片', 'text': text, 'sha256': sha})[0]
    _ = ((outside := json.loads(p['brief'])), outside['shots'].__setitem__(0, {'picture': 'p', 'cause': 'c', 'seconds': 1, 'source': str(
      _studio_root.parent / 'outside/brief.json')}))
    assert ((save('{'), save('{}'), save(json.dumps(outside)), save(text, '0' * 64)) == (422, 422, 403, 409) and path.read_bytes() == DEMO.read_bytes()) and (save(text) == 200 and
      path.read_text(encoding='utf-8') == text) and (save(text) == 409)
    path.write_text(json.dumps(outside), encoding='utf-8')
    assert _studio_ask(_studio_web, 'POST', '/api/run', {'project': '影片', 'action': 'film'})[0] == 403
@pytest.mark.parametrize('header, want', [('bytes=0-1', (0, 1)), ('bytes=100-', (100, 999)), ('bytes=-10', (990, 999)), ('bytes=990-5000', (990, 999)), ('bytes=-5000', (0, 999)),
  (None, None), ('bytes=5-2', None), ('bytes=0-1,5-6', None), ('items=0-1', None), ('bytes=-', None), ('bytes=a-b', None), ('bytes=1000-', ValueError), ('bytes=-0', ValueError)])
def test_byte_ranges(header, want):
    if want is ValueError:
        with pytest.raises(ValueError):
            byte_range(header, 1000)
    else:
        assert byte_range(header, 1000) == want
def test_a_player_gets_the_part_it_asks_for(_studio_web, _studio_root):
    whole, (code, h, got) = ((_studio_root / '影片/film_A.mp4').read_bytes(), _studio_media(_studio_web))
    assert (code, h['Accept-Ranges'], h['Content-Type'], h['Content-Length']) == (200, 'bytes', 'video/mp4', '256000') and got == whole and ('Content-Range' not in h)
    code, h, got = _studio_media(_studio_web, Range='bytes=0-1')
    assert (code, h['Content-Range'], h['Content-Length'], got) == (206, 'bytes 0-1/256000', '2', whole[:2])
    code, h, got = _studio_media(_studio_web, Range='bytes=70000-200000')
    assert (code, h['Content-Range']) == (206, 'bytes 70000-200000/256000') and got == whole[70000:200001]
    code, h, got = _studio_media(_studio_web, Range='bytes=-300')
    assert code == 206 and got == whole[-300:]
    code, h, got = _studio_media(_studio_web, Range='bytes=256000-')
    assert (code, h['Content-Range'], got) == (416, 'bytes */256000', b'')
    code, h, got = _studio_media(_studio_web, method='HEAD', Range='bytes=0-99')
    assert (code, h['Content-Length'], got) == (206, '100', b'') and (_studio_media(_studio_web, Range='bytes=0-1', If_Range=h['ETag'])[0] == 206 and _studio_media(_studio_web,
      Range='bytes=0-1', If_Range='"old"')[0] == 200)
def test_a_player_that_leaves_does_not_hurt(_studio_web, _studio_root):
    with open(_studio_root / '影片/film_A.mp4', 'wb') as f:
        f.truncate(200 << 20)
    from urllib.parse import quote
    for _ in range(3):
        with socket.create_connection(_studio_web.server_address) as s:
            s.sendall((f"GET /media?project={quote('影片')}&file=film_A.mp4&token=" + f'{_studio_web.studio.media_token} HTTP/1.1\r\nHost: ' + f'{_studio_web.address}\r\n\r\n')
              .encode())
            assert s.recv(100).startswith(b'HTTP/1.1 200')
    assert _studio_ask(_studio_web, 'GET', '/api/projects')[0] == 200
def wait(_studio_web, number, *states, seconds=60):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        row = next(j for j in _studio_web.studio.runner.rows() if j['job'] == number)
        if row['state'] in states:
            return row
        time.sleep(0.05)
    pytest.fail(f'job {number} is {row}')
def alive(pid):
    import subprocess
    if os.name == 'nt':
        return str(pid) in subprocess.run(['tasklist', '/FI', f'PID eq {pid}', '/NH'], capture_output=True, text=True).stdout
    return ((state := subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()), bool(state) and state[0] != 'Z')[-1]
@pytest.mark.skipif(os.name == 'nt', reason='Windows has no such state')
def test_a_process_that_ended_is_not_alive_before_its_parent_asks():
    import subprocess
    p = subprocess.Popen([sys.executable, '-c', 'input()'], stdin=subprocess.PIPE)
    try:
        assert alive(p.pid)
        _ = (p.stdin.close(), (end := (time.monotonic() + 30)))
        while alive(p.pid) and time.monotonic() < end:
            time.sleep(0.05)
        assert p.returncode is None and (not alive(p.pid))
    finally:
        _ = (p.kill(), p.wait())
    assert not alive(p.pid)
def test_one_run_at_a_time_and_cancel_ends_the_whole_tree(_studio_web):
    _ = ((run := _studio_web.studio.runner), (parent := "import subprocess, sys, time; p = subprocess.Popen([sys.executable, '-c', 'import ti"
      "me; time.sleep(300)']); print(p.pid, flush=True); time.sleep(300)"), run.add('a', 'film', [sys.executable, '-c', parent]), run.add('b', 'film', [sys.executable, '-c',
      "print('b')"]), run.add('c', 'film', [sys.executable, '-c', 'import sys; sys.exit(1)']))
    with pytest.raises(studio.Refused):
        run.add('a', 'draft', ['x'])
    _ = (wait(_studio_web, 1, 'running'), (end := (time.monotonic() + 30)))
    while not run.rows()[0]['log'] and time.monotonic() < end:
        time.sleep(0.05)
    pids = [run.jobs[0].process.pid, int(run.rows()[0]['log'][0])]
    assert ([j['state'] for j in run.rows()] == ['running', 'queued', 'queued'] and all(map(alive, pids))) and _studio_ask(_studio_web, 'POST', '/api/cancel', {'job': 1})[1][
      'state'] == 'cancelled' and (wait(_studio_web, 2, 'done')['log'] == ['b'] and wait(_studio_web, 3, 'failed'))
    time.sleep(0.3)
    assert (not any(map(alive, pids)) and run.rows()[0]['state'] == 'cancelled') and (_studio_ask(_studio_web, 'POST', '/api/cancel', {'job': 99})[0] == 404 and _studio_ask(
      _studio_web, 'POST', '/api/cancel', {'job': 2})[1]['state'] == 'done')
    run.add('d', 'film', ['/no/such/program'])
    assert 'could not start' in wait(_studio_web, 4, 'failed')['log'][0]
def test_the_brief_is_locked_while_its_project_runs(_studio_web):
    _ = (_studio_web.studio.runner.add('影片', 'film', [sys.executable, '-c', 'import time; time.sleep(300)']), (p := _studio_ask(_studio_web, 'GET',
      '/api/project?name=%E5%BD%B1%E7%89%87')[1]))
    assert _studio_ask(_studio_web, 'POST', '/api/save', {'project': '影片', 'text': p['brief'], 'sha256': p['sha256']})[0] == 409
@needs_ffmpeg
@needs_font
def test_a_real_run_ends_with_a_film_and_covers(_studio_web, _studio_root):
    _ = ((_studio_root / 'json.py').write_text("raise SystemExit('planted')", encoding='utf-8'), (_studio_root / '影片/film_A.mp4').unlink(), (d := json.loads(DEMO.read_text(
      encoding='utf-8'))), (_studio_root / '影片/brief.json').write_text(json.dumps(d | {'hooks': d['hooks'][:1]}), encoding='utf-8'))
    assert _studio_ask(_studio_web, 'POST', '/api/run', {'project': '影片', 'action': 'film'})[0] == 200
    row = wait(_studio_web, 1, 'done', 'failed', 'waiting', seconds=180)
    assert row['state'] == 'done', row['log']
    p = _studio_ask(_studio_web, 'GET', '/api/project?name=%E5%BD%B1%E7%89%87')[1]
    assert (p['report']['status'] == 'HOLD' and set(p['files']) == {'film_A.mp4', 'report_A.png'} and (len(p['publish']['commands']) == 1)) and _studio_ask(_studio_web, 'POST',
      '/api/run', {'project': '影片', 'action': 'covers'})[0] == 200 and (wait(_studio_web, 2, 'done', 'failed')['state'] == 'done')
    _ = ((p := _studio_ask(_studio_web, 'GET', '/api/project?name=%E5%BD%B1%E7%89%87')[1]), (covers := p['covers']['A']['covers']))
    assert 1 <= len(covers) <= 5 and _studio_media(_studio_web, f"covers_A/{covers[0]['file']}")[2].startswith(b'\x89PNG')
@needs_ffmpeg
def test_the_page_in_a_browser(_studio_web, _studio_root, make_video):
    _ = ((pw := pytest.importorskip('playwright.sync_api')), [shutil.copyfile(make_video(moving(48, 90, 160)), _studio_root / f'影片/film_{v}.mp4') for v in 'AB'], (film := {
      'technical': {}, 'fails': [_studio_EVIL], 'warnings': [], 'encoder_used': 'libx264', 'fallback_reason': _studio_EVIL}), (_studio_root / '影片/report.json').write_text(
      json.dumps({'status': 'HOLD', 'brief_sha256': sha(_studio_root / '影片'), 'variants': 'AB', 'stages': [{'name': _studio_EVIL, 'status': 'HOLD', 'detail': _studio_EVIL,
      'error_code': '', 'films': {'A': film}}]}), encoding='utf-8'))
    with pw.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except pw.Error:
            pytest.skip('Chromium not installed')
        page, errors, urls = (browser.new_page(), [], [])
        _ = (page.on('console', lambda m: errors.append(m.text) if m.type == 'error' else None), page.on('pageerror', lambda e: errors.append(str(e))), page.on('request',
          lambda r: urls.append(r.url)), page.goto(_studio_web.link), page.click('nav button'), page.wait_for_selector('#stages td'))
        assert (page.url == f'http://{_studio_web.address}/' and _studio_web.studio.token not in page.evaluate(
          'JSON.stringify([location.href, document.referrer, document.cookie])')) and (not any(_studio_web.studio.token in u for u in urls[1:]) and all(u.startswith(
          f'http://{_studio_web.address}/') for u in urls)) and (page.inner_text('#stages td') == _studio_EVIL and page.locator('main img[src=x]').count() == 0 and (page.title()
          == 'ReelForge Studio')) and (page.locator('#films video').count() == 2 and '--approve-publish' in page.inner_text('#commands') and (page.locator('#hold button').count()
          == 0))
        page.evaluate("Promise.all([...document.querySelectorAll('video')].map(v => v.error || v.readyState || new Promise(r => v.onloadedmetadata = v.onerror = r)))")
        if page.evaluate('document.createElement(\'video\').canPlayType(\'video/mp4; codecs="avc1.42E01E"\')'):
            at = page.evaluate("new Promise(r => { const v = document.querySelector('video'); v.onseeked = () => r(v.currentTime); v.currentTime = 1.5; })")
            assert at == 1.5
        _ = (page.fill('#brief', page.input_value('#brief').replace('}', ' }', 1)), page.click('#save'), page.wait_for_selector('#stale'))
        assert page.locator('#hold').is_hidden() and page.inner_text('#commands') == ''
        _ = (page.fill('#brief', '{'), page.click('#save'), page.wait_for_selector('#status.error'), page.set_viewport_size({'width': 390, 'height': 800}))
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth') and [e for e in errors if '422' not in e] == []
        browser.close()
def test_spec_is_reproducible_and_rejects_bad_input():
    text = (ROOT / 'examples/fx_scene.json').read_text(encoding='utf-8')
    a, b = (fx.SceneSpec.model_validate_json(text).resolve() for _ in range(2))
    assert a == b and (a['width'], a['height']) == (1080, 1920)
    for bad in ({'typo': 1}, {'captions': [{'text': 'x', 'start': 0, 'end': 96}]}, {'captions': [{'text': 'x', 'start': 5, 'end': 4}]}, {'subject': {'color': 'red'}}, {
      'font_family': 'x;}'}, {'captions': [{'text': t, 'start': 0, 'end': 9} for t in 'ab']}):
        with pytest.raises(ValidationError):
            fx.SceneSpec(**bad)
@pytest.mark.parametrize('color', ['#FFFFFF', '#F2C14E', '#1A1C1E', '#000000', '#C9D2D6'])
def test_caption_backing_holds_on_any_picture(color):
    r, *_, alpha = fx.caption_backing(color)[5:-1].split(',')
    text = luminance(fx.rgb(color))
    for bg in range(256):
        assert contrast(text, luminance([round(int(r) * float(alpha) + bg * (1 - float(alpha)))] * 3)) >= 4.5
def test_caption_backing_cannot_be_supplied():
    c = fx.Caption(text='x', start=0, end=1, backing='rgba(0,0,0,0)')
    assert c.backing == fx.caption_backing('#FFFFFF')
def test_shaders_have_no_clock_or_unseeded_random():
    for name in ('shaders.js', 'scene_engine.html', 'remotion_template/src/ThreeFxScene.tsx'):
        code = '\n'.join(x.split('//')[0] for x in (fx.WEB / name).read_text(encoding='utf-8').splitlines())
        for banned in ('Math.random', 'Date.', 'performance.now', 'requestAnimationFrame', 'useFrame(', 'THREE.Clock'):
            assert banned not in code, (name, banned)
@pytest.mark.skipif(not shutil.which('node'), reason='node not installed')
def test_generator_matches_javascript(tmp_path):
    _ = ((seeds := [0, 1, 20260101, 2 ** 31, 2 ** 32 - 1]), (m := (tmp_path / 'shaders.mjs')), shutil.copyfile(fx.WEB / 'shaders.js', m), (js := (
      f'import {{mulberry32}} from {json.dumps(m.as_uri())}' + f'; console.log(JSON.stringify({seeds}' +
      '.map(s => {const r = mulberry32(s); return Array.from({length: 50}, r)})))')), (out := subprocess.run(['node', '--input-type=module', '-e', js], capture_output=True,
      text=True, check=True).stdout), (want := []))
    for s in seeds:
        _ = ((g := fx.mulberry32(s)), want.append([next(g) for _ in range(50)]))
    assert json.loads(out) == want and all(0 <= v < 1 for row in want for v in row)
def test_backend_plan_takes_size_and_length_from_the_job(tmp_path):
    b, job = (fx.ThreeJsBackend(tmp_path), {'id': 'f', 'project': 'a', 'kind': 'fx'})
    p = b.plan(_threejs_JobSpec(**job, seed=9, num_frames=10, params={'total_frames': 99, 'seed': 1})).metadata['spec']
    assert (p['total_frames'], p['seed']) == (10, 9)
    for bad in ({'width': 720, 'height': 1280}, {'params': {'typo': 1}}):
        with pytest.raises(BackendError):
            b.plan(_threejs_JobSpec(**job, **bad))
@pytest.fixture(scope='module')
def spec():
    pw = pytest.importorskip('playwright.sync_api')
    try:
        with pw.sync_playwright() as p:
            p.chromium.launch().close()
    except pw.Error:
        pytest.skip('Chromium not installed')
    return fx.SceneSpec(seed=3, total_frames=6, captions=[{'text': '雲端 CLOUD', 'start': 0, 'end': 2, 'fade': 0}])
def test_frames_do_not_depend_on_order_or_session(spec):
    def digest(f, i):
        return hashlib.sha256(f(i)).hexdigest()
    with fx.renderer(spec) as f:
        a = {i: digest(f, i) for i in (0, 3, 5)}
        assert 'SwiftShader' in f.gpu()
        with pytest.raises(Exception, match='outside'):
            f(6)
    with fx.renderer(spec) as f:
        b = {i: digest(f, i) for i in (5, 0, 3)}
    assert a == b and len(set(a.values())) == 3
def test_caption_changes_only_the_safe_area(spec):
    shots = []
    for s in (spec, spec.model_copy(update={'captions': ()})):
        with fx.renderer(s) as f:
            shots.append(cv2.imdecode(np.frombuffer(f(0), np.uint8), cv2.IMREAD_COLOR).astype(int))
    assert shots[0].shape == (1920, 1080, 3) and shots[1].std() > 10
    (y, x), a = (np.nonzero(np.abs(shots[0] - shots[1]).max(axis=2) > 60), spec.safe_area)
    assert len(y) and y.min() >= a.top * 1920 and (y.max() <= (1 - a.bottom) * 1920) and (x.min() >= a.left * 1080) and (x.max() <= (1 - a.right) * 1080)
@needs_ffmpeg
def test_render_to_mp4(spec, tmp_path):
    _ = ((r := fx.ThreeJsBackend(tmp_path).submit(_threejs_JobSpec(id='clip', project='a', kind='fx', width=1920, height=1080, num_frames=3))), (info := probe(r.outputs[0])))
    assert (info['width'], info['height'], info['frames'], info['fps']) == (1920, 1080, 3, '24/1')
def test_vendored_three_matches_the_notice():
    _ = ((vendor := (fx.WEB / 'vendor')), (digest := hashlib.sha256((vendor / 'three.module.min.js').read_bytes()).hexdigest()))
    assert (digest in (ROOT / 'NOTICE.md').read_text(encoding='utf-8') and 'MIT' in (vendor / 'THREE_LICENSE').read_text(encoding='utf-8')) and hashlib.sha256((
      vendor / 'GLTFLoader.min.js').read_bytes()).hexdigest() in (ROOT / 'NOTICE.md').read_text(encoding='utf-8')
def make_glb(path):
    import struct
    texture = np.zeros((8, 8, 3), np.uint8)
    texture[:, :4], texture[:, 4:] = ((0, 0, 255), (255, 0, 0))
    _ = ((png := cv2.imencode('.png', texture)[1].tobytes()), (pos := np.array([[-1, 0, 0], [1, 0, 0], [1, 1, 0], [-1, 1, 0]], '<f4').tobytes()))
    (uv, index), (views, blob) = ((np.array([[0, 1], [1, 1], [1, 0], [0, 0]], '<f4').tobytes(), np.array([0, 1, 2, 0, 2, 3], '<u2').tobytes()), ([], b''))
    for part in (pos, uv, index, png):
        views.append({'buffer': 0, 'byteOffset': len(blob), 'byteLength': len(part)})
        blob += part + b'\x00' * (-len(part) % 4)
    _ = ((doc := {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}], 'nodes': [{'mesh': 0}], 'buffers': [{'byteLength': len(blob)}], 'bufferViews': views,
      'accessors': [{'bufferView': 0, 'componentType': 5126, 'count': 4, 'type': 'VEC3', 'min': [-1, 0, 0], 'max': [1, 1, 0]}, {'bufferView': 1, 'componentType': 5126, 'count': 4,
      'type': 'VEC2'}, {'bufferView': 2, 'componentType': 5123, 'count': 6, 'type': 'SCALAR'}], 'images': [{'bufferView': 3, 'mimeType': 'image/png'}], 'textures': [{'source': 0}]
      , 'materials': [{'doubleSided': True, 'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}, 'metallicFactor': 0}}], 'meshes': [{'primitives': [{'attributes': {
      'POSITION': 0, 'TEXCOORD_0': 1}, 'indices': 2, 'material': 0}]}]}), (text := json.dumps(doc).encode()))
    text += b' ' * (-len(text) % 4)
    return (path.write_bytes(struct.pack('<III', 1179937895, 2, 28 + len(text) + len(blob)) + struct.pack('<II', len(text), 1313821514) + text + struct.pack('<II', len(blob),
      5130562) + blob), fx.Subject(glb=path, glb_sha256=sha256_file(path)))[-1]
def test_glb_is_locked_and_its_path_stays_private(tmp_path):
    _ = ((subject := make_glb(tmp_path / '模型.glb')), (b := fx.ThreeJsBackend(tmp_path / 'out')), (job := _threejs_JobSpec(id='g', project='a', kind='fx', params={'subject':
      subject.model_dump(mode='json')})), (p := b.plan(job).metadata['spec']))
    assert p['subject']['glb_sha256'] == subject.glb_sha256 and '模型' not in json.dumps(p, ensure_ascii=False)
    subject.glb.write_bytes(b'x')
    with pytest.raises(BackendError, match='hash mismatch'):
        b.plan(job)
    with pytest.raises(ValidationError, match='together'):
        fx.Subject(glb=subject.glb)
def test_glb_renders_with_its_own_texture(spec, tmp_path):
    s = fx.SceneSpec(total_frames=4, subject=make_glb(tmp_path / '模型.glb'), camera={'orbit_deg': 0, 'spin_deg': 0}, effects={'caustics': 0, 'volumetric': 0, 'particles': 0},
      palette={'key': '#FFFFFF', 'accent': '#FFFFFF'})
    with fx.renderer(s) as f:
        first, again = (f(0), (f(3), f(0))[1])
    assert first == again
    im = cv2.imdecode(np.frombuffer(first, np.uint8), cv2.IMREAD_COLOR).astype(int)
    b, _, r = np.moveaxis(im, 2, 0)
    red, blue = (np.nonzero(r > b + 60)[1], np.nonzero(b > r + 60)[1])
    assert len(red) > 5000 and len(blue) > 5000 and (red.mean() < 540 < blue.mean())
def _topic_shot(seconds=1.5, effect='caustics', **kw):
    return {'picture': 'Water runs between stones', 'cause': 'Gravity pulls it down', 'seconds': seconds, 'card': 'Outside is faster', 'look': {'effect': effect, 'speed': 2}, **kw}
def plan(**kw):
    return {'title': 'How rivers bend', 'description': 'Why a river is never straight.', 'tags': ['river'], 'language': 'en', 'hooks': [_topic_shot(2, 'nebula',
      card='Rivers never run straight'), _topic_shot(1.5, 'nebula', card='Why do rivers bend?')], 'shots': [_topic_shot(1), _topic_shot(1.75, 'ribbons',
      card='It cuts the outer bank'), _topic_shot(1.25, 'network', card='The bend grows')], **kw}
@pytest.fixture
def llm(monkeypatch):
    state = {'answers': [json.dumps(plan())], 'seen': [], 'auth': [], 'status': 200, 'raw': None}
    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            _ = (state['seen'].append((self.path, json.loads(self.rfile.read(int(self.headers['Content-Length']))))), state['auth'].append(self.headers.get('Authorization')), (
              a := state['answers']), (text := (a.pop(0) if len(a) > 1 else a[0])), self.send_response(state['status']), self.end_headers(), self.wfile.write(state['raw'] or
              json.dumps({'choices': [{'message': {'content': text}}]}).encode()))
        def log_message(self, *a):
            pass
    _ = ((s := ThreadingHTTPServer(('127.0.0.1', 0), H)), threading.Thread(target=s.serve_forever, daemon=True).start(), monkeypatch.setenv('REELFORGE_LLM_BASE_URL',
      f'http://127.0.0.1:{s.server_port}/v1'), monkeypatch.setenv('REELFORGE_LLM_MODEL', 'tiny'), [monkeypatch.delenv(e, raising=False) for e in ('REELFORGE_TTS_COMMAND',
      'REELFORGE_KOKORO_PYTHON')])
    yield state
    _ = (s.shutdown(), s.server_close())
@needs_ffmpeg
@needs_font
def test_a_topic_becomes_a_film_with_the_texts_of_the_model(llm, tmp_path, capsys):
    out = tmp_path / 'o'
    assert cli.main(['autopilot', '--topic', 'How rivers bend', '--out', str(out)]) == 0
    text = capsys.readouterr().out
    assert 'A language model wrote this plan' in text and 'no PEXELS_API_KEY' in text
    b, r = (json.loads((out / f).read_text(encoding='utf-8')) for f in ('brief.json', 'report.json'))
    assert (r['status'] == 'HOLD' and (out / 'film_A.mp4').is_file() and ([s['card'] for s in b['shots']] == ['Outside is faster', 'It cuts the outer bank', 'The bend grows'])
      ) and (b['id'].startswith('topic-') and b['meta']['made_with_ai'] is True and (b['hooks'][0]['seconds'] == b['hooks'][1]['seconds'] == 2))
    path, body = llm['seen'][0]
    assert path == '/v1/chat/completions' and set(body) == {'model', 'messages', 'stream'} and ('How rivers bend' in body['messages'][1]['content']) and (llm['auth'] == [None])
    with pytest.raises(SystemExit):
        cli.main(['autopilot', '--topic', 'How rivers bend', '--out', str(out)])
    assert len(llm['seen']) == 1
@pytest.mark.parametrize('wrap', ['{}', '```json\n{}\n```', '```\n{}\n```', '<think>maybe {{a}}?</think>\n{}', 'Here is the plan:\n```json\n{}\n```\nEnjoy {{it}}!'])
def test_fences_thoughts_and_chatter_are_ignored(llm, wrap):
    llm['answers'] = [wrap.format(json.dumps(plan()))]
    assert plan_topic('rivers')[0].meta.title == 'How rivers bend' and len(llm['seen']) == 1
def test_the_model_gets_one_chance_to_correct_itself(llm):
    llm['answers'] = ['{broken', json.dumps(plan())]
    assert plan_topic('rivers')[0].meta.title == 'How rivers bend'
    again = llm['seen'][1][1]['messages']
    assert again[2] == {'role': 'assistant', 'content': '{broken'} and 'cannot be used' in again[3]['content']
BAD_COLOUR, LONG = (_topic_shot(), [_topic_shot(12)] * 6)
BAD_COLOUR['look'] = {'effect': 'caustics', 'dark': 'blue'}
@pytest.mark.parametrize(
    "answer, code, word",
    [
        ("", "LLM_BAD_JSON", "no JSON object"),
        ("I cannot do that.", "LLM_BAD_JSON", "no JSON object"),
        ('{"title": "cut off', "LLM_BAD_JSON", "after 2 answers"),
        ("[1, 2]", "LLM_BAD_JSON", "no JSON object"),
        ("{}", "LLM_BAD_PLAN", "shots: Field required"),
        (json.dumps({**plan(), "shots": [_topic_shot()]}), "LLM_BAD_PLAN", "at least 2"),
        (json.dumps({**plan(), "shots": [{"picture": "x"}] * 2}), "LLM_BAD_PLAN", "shots.0.cause"),
        (json.dumps({**plan(), "shots": [_topic_shot(), BAD_COLOUR]}), "LLM_BAD_PLAN", "look.dark"),
        (json.dumps({**plan(), "shots": LONG}), "LLM_BAD_PLAN", "limit is 60 s"),
    ],
)
def test_unusable_answers_have_a_code_and_make_no_film(llm, tmp_path, capsys, answer, code, word):
    llm['answers'] = [answer]
    assert cli.main(['autopilot', '--topic', 'rivers', '--out', str(tmp_path / 'o')]) == 1
    err = capsys.readouterr().err
    assert code in err and word in err and (len(llm['seen']) == 2) and (not (tmp_path / 'o').exists())
def test_the_plan_cannot_reach_files_rights_or_publishing(llm):
    llm['answers'] = [json.dumps({**plan(), 'assets': [{'asset_id': 'x', 'commercial_use': 'allowed'}], 'audio': 'secret.wav', 'platforms': ['tiktok'], 'shots': [_topic_shot(
      source='secret.mp4', engine='flow', params={'workflow': 'x'}), _topic_shot()]})]
    b, _ = plan_topic('rivers')
    assert b.audio is None and b.assets == () and (b.platforms == ('all',)) and (b.shots[0].source is None) and (b.shots[0].engine == 'auto') and (set(b.shots[0].params) >= {
      'effect'})
def test_missing_settings_are_named_and_no_sample_is_passed_off(monkeypatch, tmp_path, capsys):
    assert cli.main(['autopilot', '--topic', 'rivers', '--out', str(tmp_path / 'o')]) == 1
    err = capsys.readouterr().err
    assert 'LLM_NOT_CONFIGURED' in err and 'REELFORGE_LLM_BASE_URL, REELFORGE_LLM_MODEL' in err and (not (tmp_path / 'o').exists())
    monkeypatch.setenv('REELFORGE_LLM_MODEL', 'm')
    for url, word in (('https://llm.example.com/v1', 'REELFORGE_LLM_API_KEY'), ('http://llm.example.com/v1', 'https')):
        monkeypatch.setenv('REELFORGE_LLM_BASE_URL', url)
        with pytest.raises(TopicError, match=word) as e:
            plan_topic('rivers')
        assert e.value.code == 'LLM_NOT_CONFIGURED'
        monkeypatch.setenv('REELFORGE_LLM_API_KEY', 'abc')
def test_server_errors_do_not_show_the_key(llm, monkeypatch):
    monkeypatch.setenv('REELFORGE_LLM_API_KEY', 'k3y-of-the-test')
    llm |= {'status': 401, 'raw': b'wrong key k3y-of-the-test'}
    with pytest.raises(TopicError, match='LLM_REQUEST_FAILED.*401') as e:
        plan_topic('rivers')
    assert 'k3y' not in str(e.value) and llm['auth'] == ['Bearer k3y-of-the-test']
    for raw in (b'{}', b'[]', b'{"choices": []}', b'<html>'):
        llm |= {'status': 200, 'raw': raw}
        with pytest.raises(TopicError, match='LLM_REQUEST_FAILED'):
            plan_topic('rivers')
def test_stock_and_narration_are_used_only_when_they_are_set_up(llm, monkeypatch):
    _ = ((text := 'The water outside the bend runs faster and takes the bank with it, year after year.'), llm.__setitem__('answers', [json.dumps({**plan(), 'shots': [_topic_shot(
      1, stock_query='river bend', narration=text), _topic_shot()]})]))
    b, notes = plan_topic('rivers')
    assert b.voiceover is None and b.shots[0].stock_query == '' and (b.shots[0].params['effect'] == 'caustics') and (len(notes) == 2)
    _ = (monkeypatch.setenv('PEXELS_API_KEY', 'x'), monkeypatch.setattr(topic, '_voice', lambda language: 'af_heart'))
    b, notes = plan_topic('rivers')
    s = b.voiceover.segments[0]
    assert (notes == [] and b.shots[0].stock_query == 'river bend' and (b.shots[0].params == {}) and ((s.shot_id, s.text, s.voice) == ('shot-02', text, 'af_heart'))) and (b.shots[
      0].seconds > 3 and {x.card_position for x in b.shots} == {'top'})
def test_the_voice_fits_the_language(monkeypatch, tmp_path):
    assert topic._voice('en') is None
    _ = ((python := (tmp_path / 'python')), python.write_bytes(b''), monkeypatch.setenv('REELFORGE_KOKORO_PYTHON', str(python)), monkeypatch.delenv('REELFORGE_TTS_COMMAND',
      raising=False))
    assert (topic._voice('en-US'), topic._voice('zh-Hant'), topic._voice('fi')) == ('af_heart', 'zf_xiaobei', None)
def test_parse_json_reads_the_first_object():
    assert parse_json('x {"a": {"b": 1}} {"c": 2}') == {'a': {'b': 1}}
TALK = [(' 今天的 AI 影片，', [(' 今天', 0.2, 0.5), ('的', 0.5, 0.6), (' AI', 0.6, 1.0), (' 影片，', 1.0, 1.4)]), ('  ', [(' ', 1.4, 1.4)]), (' 我們開始吧。', [('我們', 1.3, 1.3),
  ('開始', 1.6, 1.9), ('吧。', 1.9, 9.0)])]
class Heard:
    def __init__(self, parts):
        self.parts, self.asked = (parts, {})
    def transcribe(self, sound, **kw):
        return (setattr(self, 'asked', kw), ((types.SimpleNamespace(text=t, words=[types.SimpleNamespace(word=w, start=a, end=b) for w, a, b in ws]) for t, ws in self.parts),
          None))[-1]
def loud(seconds):
    return np.full(round(seconds * _transcribe_RATE), 0.1, np.float32)
@pytest.fixture
def _transcribe_film(tmp_path):
    return ((out := (tmp_path / '錄音 1.mp4')), _transcribe_run([_transcribe_tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', 'testsrc=s=180x320:r=24:d=3', '-f', 'lavfi',
      '-i', 'sine=300:d=3', '-pix_fmt', 'yuv420p', str(out)]), out)[-1]
def test_times_rise_and_stay_inside_the_recording_and_the_text_is_kept():
    words = transcribe.recognize((model := Heard(TALK)), loud(3), 'zh')
    assert [w.word for w in words.words] == ['今', '天', '的 ', 'AI ', '影', '片，', '我', '們', '開', '始', '吧。'] and (all(w.end_s > w.start_s for w in words.words) and all((
      b.start_s >= a.end_s for a, b in zip(words.words, words.words[1:]))) and (words.words[-1].end_s <= 3)) and ([c.text for c in words.cues()] == ['今天的 AI 影片，',
      '我們開始吧。']) and (words.text_source == 'recognized' and model.asked['vad_filter'] and model.asked['word_timestamps'] and (model.asked['language'] == 'zh'))
def test_text_source_is_written_only_when_it_is_used_and_survives_a_cut():
    words = transcribe.recognize(Heard(TALK), loud(3))
    assert json.loads(words.model_dump_json())['text_source'] == 'recognized' and Words.model_validate_json(words.model_dump_json()) == words
    old = Words(timing_source='manual', words=words.words)
    assert ('text_source' not in json.loads(old.model_dump_json()) and old.text_source == 'script') and retime(words, [Run(0, 72, 0)], 24).text_source == 'recognized'
def test_silence_and_no_speech_are_errors():
    with pytest.raises(ValueError, match='silent'):
        transcribe.recognize(Heard(TALK), np.zeros(_transcribe_RATE, np.float32))
    with pytest.raises(ValueError, match='no speech'):
        transcribe.recognize(Heard([(' ... ', [(' ...', 0, 1)])]), loud(3))
@needs_ffmpeg
def test_the_output_goes_into_the_other_tools(_transcribe_film, tmp_path, monkeypatch, capsys):
    _ = (monkeypatch.setattr(transcribe, 'load', lambda name, agreed: Heard(TALK)), (out := (tmp_path / 'out')))
    assert cli.main(['transcribe', str(_transcribe_film), '--out', str(out), '--language', 'zh']) == 0 and ('read and correct' in json.loads(capsys.readouterr().out)['note'] and
      '今天的 AI 影片' in (out / 'words.srt').read_text(encoding='utf-8'))
    words = str(out / 'words.json')
    assert cli.main(['trim-silence', str(_transcribe_film), '--out', str(tmp_path / 'trim'), '--words', words]) == 0 and json.loads((tmp_path / 'trim/words.json').read_text(
      encoding='utf-8'))['text_source'] == 'recognized' and (cli.main(['clip', str(_transcribe_film), '--out', str(tmp_path / 'clips'), '--words', words, '--count', '1',
      '--seconds', '2']) == 0)
    timeline = tmp_path / 'trim/timeline.json'
    assert cli.main(['assemble', str(timeline), '--words', words, '--out', str(tmp_path / 'film.mp4')]) == 0
@needs_ffmpeg
@pytest.mark.parametrize('mine', ['words.json', 'words.srt'])
def test_corrected_words_are_never_overwritten_and_a_bad_file_downloads_nothing(_transcribe_film, tmp_path, monkeypatch, capsys, mine):
    _ = (monkeypatch.setattr(transcribe, 'load', lambda name, agreed: pytest.fail('the model was loaded')), (tmp_path / 'out').mkdir(), (tmp_path / 'out' / mine).write_text(
      'mine', encoding='utf-8'))
    assert cli.main(['transcribe', str(_transcribe_film), '--out', str(tmp_path / 'out'), '--yes']) == 1 and (f'already holds {mine}' in capsys.readouterr().err and (
      tmp_path / 'out' / mine).read_text(encoding='utf-8') == 'mine') and ([p.name for p in (tmp_path / 'out').iterdir()] == [mine])
    (tmp_path / 'broken.mp4').write_bytes(b'no film')
    assert cli.main(['transcribe', str(tmp_path / 'broken.mp4'), '--out', str(tmp_path / 'new'), '--yes']) == 1 and (not (tmp_path / 'new').exists())
@needs_ffmpeg
def test_a_silent_file_writes_nothing(tmp_path, monkeypatch, capsys):
    _ = (monkeypatch.setattr(transcribe, 'load', lambda name, agreed: Heard(TALK)), _transcribe_run([_transcribe_tool('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i', 'anullsrc',
      '-t', '1', str(tmp_path / 'a.wav')]))
    assert cli.main(['transcribe', str(tmp_path / 'a.wav'), '--out', str(tmp_path / 'out')]) == 1 and ('silent' in capsys.readouterr().err and (not (tmp_path / 'out').exists()))
def test_without_the_package_there_is_one_command_to_run(monkeypatch):
    monkeypatch.setattr(FasterWhisperAligner, 'installed', staticmethod(lambda: False))
    with pytest.raises(BackendError, match='pip install faster-whisper'):
        transcribe.load('small', True)
def test_a_named_model_is_pinned_and_downloaded_only_after_somebody_agrees(monkeypatch, capsys, tmp_path):
    asked = []
    class Missing(Exception):
        pass
    def snapshot_download(**kw):
        asked.append(kw)
        if kw.get('local_files_only'):
            raise Missing
        return str(tmp_path)
    _ = (monkeypatch.setitem(sys.modules, 'huggingface_hub', types.SimpleNamespace(snapshot_download=snapshot_download)), monkeypatch.setitem(sys.modules,
      'huggingface_hub.errors', types.SimpleNamespace(LocalEntryNotFoundError=Missing)), monkeypatch.setattr(sys.stdin, 'isatty', lambda: False, raising=False))
    with pytest.raises(BackendError, match='--yes'):
        transcribe.folder('breeze-asr-25', False)
    text = capsys.readouterr().err
    assert (len(asked) == 1 and 'third party' in text and ('Apache-2.0' in text) and (' MB from https://huggingface.co/' in text)) and (transcribe.folder('breeze-asr-25', True) ==
      str(tmp_path) and asked[-1]['revision'] == transcribe.MODELS['breeze-asr-25'].revision)
    with pytest.raises(ValueError, match='folder'):
        transcribe.folder('large-v9', True)
SCRIPT = '他說：「AI 時代來了！」We\'re "ready" for v3.5, 100% sure.'
@pytest.fixture()
def no_engines(monkeypatch):
    _ = ([monkeypatch.delenv(e, raising=False) for e in ('REELFORGE_TTS_COMMAND', 'REELFORGE_KOKORO_PYTHON')], monkeypatch.setattr(FasterWhisperAligner, 'installed', staticmethod(
      lambda: False)))
def sound(path, expr, seconds):
    return (_voice_run([_voice_tool('ffmpeg'), '-v', 'error', '-y', '-f', 'lavfi', '-i', f"aevalsrc='{expr}':s=48000", '-t', str(seconds), str(path)]), path)[-1]
def save(path, words, source='manual'):
    return (path.write_text(Words(timing_source=source, words=words).model_dump_json(), encoding='utf-8'), path)[-1]
def test_the_words_of_a_script_are_the_script(no_engines):
    lines = script_lines(SCRIPT + '\n第二行 hello  world - again')
    assert ''.join(w for x in lines for w in x) == SCRIPT + '第二行 hello world - again' and (lines[0] == ['他', '說：', '「AI ', '時', '代', '來', '了！」'] and '"ready" ' in
      lines[1] and ('v3.5, ' in lines[1]) and ('100% ' in lines[1])) and all(re.search('\\w', w) for x in lines for w in x)
    long = script_lines('光線穿過水面在池底交織成一張不斷流動的網像是活著的地圖')
    assert len(long) == 2 and abs(len(long[0]) - len(long[1])) <= 1
    for bad in ('', '  \n', '……'):
        with pytest.raises(ValueError):
            script_lines(bad)
def test_alignment_shows_the_script_and_takes_only_times(no_engines):
    _ = ((heard := [(' Reel', 0.5, 0.8), ('Forje', 0.8, 1.1), ('让', 1.2, 1.4), ('影片', 1.4, 1.8), ('嗯', 1.8, 1.9), ('說話', 2.1, 2.5)]), (got := align_script_to_asr_words(
      'ReelForge 讓影片會說話，真的。', heard, 's1', 0, 4)))
    assert ''.join(w.word for w in got) == 'ReelForge 讓影片會說話，真的。' and (not {'Forje', '让', '嗯'} & {w.word.strip() for w in got})
    at = {w.word.strip(): (w.start_s, w.end_s) for w in got}
    assert (at['ReelForge'] == (0.5, 1.1) and at['讓'] == (1.2, 1.4) and (at['影'] == (1.4, 1.6)) and (at['說'][0] == 2.1) and (1.8 <= at['會'][0] < at['會'][1] <= 2.1)) and (at[
      '真'][0] == 2.5 and at['的。'][1] == 4 and ({w.segment_id for w in got} == {'s1'}))
@pytest.mark.parametrize(
    "heard", [[("one", 0, 0), ("four", 0, 0.1)], [("four", 0.5, 0.2), ("one", 0.1, 9)], [("banana", 1, 2)], [("one two three four", 0, 1)], [("four", 0, 0.05)]]
)
def test_alignment_stays_in_order_and_inside_the_sound_for_any_recognition(no_engines, heard):
    got = align_script_to_asr_words('One, two - three four!', heard, end_s=2.0)
    assert [w.word for w in got] == ['One, ', 'two - ', 'three ', 'four!']
    Words(timing_source='faster_whisper', words=got)
    assert got[0].start_s >= 0 and got[-1].end_s <= 2.0 and all(w.end_s - w.start_s >= 0.0499 for w in got)
def test_words_json_contract(no_engines):
    _ = ((w := [Word(word=x, start_s=i, end_s=i + 1, segment_id='a', line_idx=i // 2) for i, x in enumerate(['Hello', 'world', '你', '好'])]), (d := json.loads(Words(
      timing_source='manual', words=w).model_dump_json())))
    assert set(d) == {'schema_version', 'timing_source', 'words'} and set(d['words'][0]) == {'word', 'start_s', 'end_s', 'segment_id', 'line_idx'}
    cues = Words.model_validate(d).cues()
    assert [c.text for c in cues] == ['Hello world', '你好'] and cues[0].end_s == 2 and (cues[1].end_s == 4.25) and (join(['a', 'b ']) == 'a b')
    for bad in ({'timing_source': 'guess'}, {'words': []}, {'words': [d['words'][1], d['words'][0]]}, {'schema_version': 2}):
        with pytest.raises(ValidationError):
            Words.model_validate(d | bad)
def test_estimate_gives_long_words_and_pauses_more_time(no_engines):
    a, b, c = estimate_words('Hi, extraordinary day', 's', 1.0, 5.0)
    assert a.start_s == 1 and c.end_s == 5 and (b.end_s - b.start_s > 2 * (a.end_s - a.start_s)) and (b.start_s > a.end_s)
@needs_ffmpeg
def test_estimate_starts_with_the_sound_and_says_that_it_is_one(no_engines, tmp_path):
    _ = ((wav := sound(tmp_path / 'a.wav', '0.3*sin(2*PI*300*t)*between(t,0.5,1.5)', 2.5)), (e := ScriptTimingEstimator()), (got := e.words('光線彎曲', wav)))
    assert e.timing_source == 'script_estimated' and abs(got[0].start_s - 0.5) < 0.02 and (abs(got[-1].end_s - 1.5) < 0.02)
@needs_ffmpeg
def test_faster_whisper_is_optional_and_its_text_is_not_shown(no_engines, tmp_path, monkeypatch):
    _ = ((wav := sound(tmp_path / 'a.wav', '0.3*sin(2*PI*300*t)', 2)), monkeypatch.setitem(sys.modules, 'faster_whisper', None))
    with pytest.raises(BackendError, match='pip install faster-whisper'):
        FasterWhisperAligner().words('水面', wav)
    heard = [types.SimpleNamespace(word=x, start=a, end=a + 0.5) for x, a in (('在', 0.2), ('此', 0.7), ('底', 1.2))]
    class Model:
        def __init__(self, name, **kw):
            assert kw['device'] == 'cpu'
        def transcribe(self, audio, **kw):
            assert len(audio) == 32000 and kw == {'language': 'zh', 'word_timestamps': True}
            return (iter([types.SimpleNamespace(words=heard)]), None)
    _ = (monkeypatch.setitem(sys.modules, 'faster_whisper', types.SimpleNamespace(WhisperModel=Model)), (got := FasterWhisperAligner().words('在池底', wav)))
    assert [(w.word, w.start_s) for w in got] == [('在', 0.2), ('池', 0.7), ('底', 1.2)]
    with pytest.raises(BackendError, match='right recording'):
        FasterWhisperAligner().words('完全不同的一句話', wav)
FAKE_TTS = ('import sys, wave\nopen(sys.argv[1] + ".txt", "w", encoding="utf-8").write("|".join(s'
  'ys.argv[2:]))\nf = wave.open(sys.argv[1], "wb"); f.setnchannels(1); f.setsampwidth(2' '); f.setframerate(22050); f.writeframes(b"\\0\\x10" * 11025); f.close()\n')
@needs_ffmpeg
def test_external_command_gets_the_text_as_one_argument_and_no_shell(no_engines, tmp_path, monkeypatch):
    real, seen = (subprocess.run, [])
    _ = (monkeypatch.setattr(subprocess, 'run', lambda cmd, **kw: (seen.append((cmd, kw)), real(cmd, **kw))[1]), (fake := (tmp_path / 'fake.py')), fake.write_text(FAKE_TTS,
      encoding='utf-8'), (text := '看 "這裡" & echo hacked > x.txt; $(whoami) `id` %PATH% {voice} {out_wav}'), (p := ExternalCLITTSProvider([sys.executable, str(fake),
      '{out_wav}', '--text={text}', '-v', '{voice}', '--rate={speed}'])), (out := p.speak(text, tmp_path / '語音' / 'a.wav', 'amy', 1.25)))
    assert (out.parent / 'a.raw.wav.txt').read_text(encoding='utf-8').split('|') == [f'--text={text}', '-v', 'amy', '--rate=1.25'] and (probe_audio(out) == (48000, 1) and abs(
      audio_seconds(out) - 0.5) < 0.01 and (not (out.parent / 'a.raw.wav').exists())) and (seen and all((isinstance(cmd, list) and (not kw.get('shell')) for cmd, kw in seen)))
def probe_audio(path):
    import wave
    with wave.open(str(path)) as f:
        return (f.getframerate(), f.getnchannels())
def test_no_source_file_uses_a_shell(no_engines):
    for f in (ROOT / 'reelforge').rglob('*.py'):
        assert not re.search('shell\\s*=\\s*True|os\\.system|os\\.popen', f.read_text(encoding='utf-8')), f
def test_external_command_problems_are_named(no_engines, tmp_path, monkeypatch):
    def errors(command, *a):
        return ' '.join(ExternalCLITTSProvider(command).errors(*a))
    assert ('REELFORGE_TTS_COMMAND' in errors(None) and 'no {out_wav}' in errors([sys.executable, '{text}']) and ('not found' in errors(['no-such-tts', '{text}', '{out_wav}']))
      ) and ('needs a voice' in errors([sys.executable, '{text}{out_wav}{voice}']) and 'no {speed}' in errors([sys.executable, '{text}{out_wav}'], '', 1.5))
    _ = ((batch := (tmp_path / 'say.cmd')), batch.write_text('@echo off'), monkeypatch.setattr(tts.shutil, 'which', lambda x: str(batch)))
    assert 'cannot take text safely' in errors(['say', '{text}', '{out_wav}'])
    monkeypatch.undo()
    with pytest.raises(BackendError, match='take for an option'):
        ExternalCLITTSProvider([sys.executable, '{text}', '{out_wav}']).speak('--help me', tmp_path / 'a.wav')
    with pytest.raises(BackendError, match='ended with code 3'):
        ExternalCLITTSProvider([sys.executable, '-c', 'import sys; sys.exit(3)', '{text}{out_wav}']).speak('x', tmp_path / 'a.wav')
    with pytest.raises(BackendError, match='wrote no sound'):
        ExternalCLITTSProvider([sys.executable, '-c', '', '{text}{out_wav}']).speak('x', tmp_path / 'a.wav')
    _ = (monkeypatch.setenv('REELFORGE_STATE_DIR', str(tmp_path)), (tmp_path / 'voice.json').write_text(json.dumps({'tts_command': ['mine', '{text}'], 'kokoro_python': 'py'})))
    assert ExternalCLITTSProvider().command == ['mine', '{text}'] and KokoroSubprocessTTSProvider().python == 'py'
    monkeypatch.setenv('REELFORGE_TTS_COMMAND', '["other", "{text}"]')
    assert ExternalCLITTSProvider().command[0] == 'other'
@needs_ffmpeg
def test_kokoro_runs_in_its_own_process(no_engines, tmp_path, monkeypatch):
    text = '; '.join(KokoroSubprocessTTSProvider().errors('af_heart'))
    assert ('pip install kokoro' in text and 'REELFORGE_KOKORO_PYTHON' in text) and 'does not exist' in KokoroSubprocessTTSProvider(str(tmp_path / 'none')).errors('af_heart')[0]
    p = KokoroSubprocessTTSProvider(sys.executable)
    assert p.errors('af_heart') == [] and 'af_heart' in p.errors('../../evil.pt')[0]
    with pytest.raises(BackendError, match="No module named 'kokoro'"):
        p.speak('hi', tmp_path / 'a.wav', 'af_heart')
    _ = ((fake := (tmp_path / 'env')), fake.mkdir(), (fake / 'kokoro.py').write_text('import numpy as np\nclass KPipeline:\n def __init__(s, lang_code, repo_id): assert l'
      "ang_code == 'z'\n def __call__(s, text, voice, speed):\n  assert (text, voice, speed" ") == ('你好', 'zf_xiaobei', 1.5)\n  yield '', '', np.full(12000, .2)\n",
      encoding='utf-8'), (runner := (tmp_path / 'runner.py')), runner.write_text(f'import sys; sys.path.insert(0, {str(fake)!r})\n' + tts.RUNNER.read_text(encoding='utf-8'),
      encoding='utf-8'), monkeypatch.setattr(tts, 'RUNNER', runner))
    assert abs(audio_seconds(p.speak('你好', tmp_path / 'b.wav', 'zf_xiaobei', 1.5)) - 0.5) < 0.01
def test_no_speech_engine_is_a_dependency_or_an_import(no_engines):
    import tomllib
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))['project']
    assert not re.search('kokoro|espeak|mmaudio|f5-tts|whisper', json.dumps([project['dependencies'], project['optional-dependencies']]).lower())
    code = ('import sys, reelforge.cli, reelforge.audio.voiceover, reelforge.pipeline.autopilot, '
      "reelforge.doctor as d; d.voice(); sys.exit(any(m.split('.')[0] in ('kokoro', 'faster" "_whisper', 'misaki', 'torch') for m in sys.modules))")
    assert subprocess.run([sys.executable, '-c', code], cwd=ROOT).returncode == 0
    users = [f.name for f in (ROOT / 'reelforge').rglob('*.py') if re.search('^\\s*(from|import) kokoro\\b', f.read_text(encoding='utf-8'), re.M)]
    assert users == ['kokoro_runner.py'] and 'kokoro_runner' not in ''.join(x for f in (ROOT / 'reelforge').rglob('*.py') for x in re.findall('^\\s*(?:from|import) .*',
      f.read_text(encoding='utf-8'), re.M))
def test_doctor_lists_voices_as_optional(no_engines, tmp_path, monkeypatch):
    rows = {r['check']: r for r in doctor.voice()}
    assert set(rows) == {'voice external', 'voice kokoro', 'voice breezyvoice', 'voice faster-whisper'} and all(r['status'] == 'info' and 'optional, skipped' in r['detail'] and
      r['fix'] for r in rows.values())
    _ = (monkeypatch.setenv('REELFORGE_KOKORO_PYTHON', str(tmp_path / 'private-name')), monkeypatch.setenv('REELFORGE_TTS_COMMAND', json.dumps([sys.executable, '{text}',
      '{out_wav}'])), (rows := {r['check']: r for r in doctor.voice()}))
    assert rows['voice kokoro']['status'] == 'warning' and rows['voice external']['status'] == 'ok' and ('private-name' not in json.dumps(rows))
def _voice_tone(path, hz, a, b):
    return ((raw := _voice_run([_voice_tool('ffmpeg'), '-v', 'error', '-i', str(path), '-ac', '1', '-ar', '16000', '-f', 'f32le', '-']).stdout), (x := np.frombuffer(raw, '<f4')[
      round(a * 16000):round(b * 16000)].astype(np.float64)), 20 * math.log10(abs(np.sum(x * np.exp(-2j * np.pi * hz * np.arange(len(x)) / 16000))) / len(x) * 2 + 1e-12))[-1]
@needs_ffmpeg
def test_music_steps_back_while_somebody_speaks(no_engines, tmp_path):
    bed, voice = (sound(tmp_path / 'bed.wav', '0.3*sin(2*PI*220*t)', 6), sound(tmp_path / 'voice.wav', '0.05*sin(2*PI*1000*t)*between(t,2,4)', 5))
    r, (before, under, after) = (duck(bed, voice, tmp_path / 'mix.wav', 6), (_voice_tone(tmp_path / 'mix.wav', 220, a, a + 1) for a in (0.5, 2.5, 4.9)))
    print(f"ducked by {before - under:.2f} dB, reported {r['ducked_db']} dB")
    assert (before - under > 9 and abs(after - before) < 1 and (abs(before - under - r['ducked_db']) < 1.5)) and (_voice_tone(tmp_path / 'mix.wav', 1000, 2.5, 3.5) > under +
      10 and abs(audio_seconds(tmp_path / 'mix.wav') - 6) < 0.01)
    x = np.frombuffer(_voice_run([_voice_tool('ffmpeg'), '-v', 'error', '-i', str(tmp_path / 'mix.wav'), '-af', 'lowpass=f=400,highpass=f=3000', '-ac', '1', '-ar', '16000', '-f',
      'f32le', '-']).stdout, '<f4')
    assert np.abs(x[1600:-1600]).max() < 0.01
    done = master(tmp_path / 'mix.wav', tmp_path / 'master.wav', max_peak=-2.0)
    assert (abs(done['lufs'] + 14) <= 0.5 and done['true_peak'] <= -2.0) and _voice_tone(tmp_path / 'master.wav', 220, 0.5, 1.5) - _voice_tone(tmp_path / 'master.wav', 220, 2.5,
      3.5) > 7
    gentle = duck(bed, voice, tmp_path / 'gentle.wav', 6, Ducking(ratio=1.5))
    assert 2 < gentle['ducked_db'] < r['ducked_db'] - 3
    silent = duck(bed, sound(tmp_path / 'none.wav', '0', 6), tmp_path / 's.wav', 6)
    assert (silent['ducked_db'] is None and abs(_voice_tone(tmp_path / 's.wav', 220, 2.5, 3.5) - before) < 0.1) and (duck(None, voice, tmp_path / 'alone.wav', 6)['ducked_db'] is
      None and abs(audio_seconds(tmp_path / 'alone.wav') - 6) < 0.01)
    _ = ((short := sound(tmp_path / 'short.wav', '0.3*sin(2*PI*220*t)', 1.5)), duck(short, voice, tmp_path / 'looped.wav', 6, loop=True))
    assert _voice_tone(tmp_path / 'looped.wav', 220, 5, 5.9) > -25
    with pytest.raises(AudioDurationMismatchError, match='lasts 5.00 s, the film 4.00 s'):
        duck(bed, voice, tmp_path / 'x.wav', 4)
def _voice_spoken(text='光線穿過水面 draws a net', a=0.0, b=1.0, segment='s'):
    return tuple(estimate_words(text, segment, a, b))
@needs_ffmpeg
@needs_font
@pytest.mark.parametrize('style', ['edge_band', 'clean_shadow', 'box'])
@pytest.mark.parametrize('color, highlight', [('#FFFFFF', '#FFC83D'), ('#1A1C1E', '#7A1020')])
def test_both_karaoke_colours_keep_wcag_after_yuv420p(no_engines, style, color, highlight, make_video, tmp_path):
    _ = ((shade := (60 if color == '#FFFFFF' else -40)), (v := make_video([np.clip(f.astype(int) + shade, 0, 255).astype(np.uint8) for f in moving(24, W, H)])), (words := save(
      tmp_path / 'words.json', _voice_spoken())), (cards := [Card(mode='karaoke', words=words, first=0, last=23, position=p, backing=style, color=color, highlight_color=highlight,
      size=0.08) for p in ('top', 'center', 'bottom')]))
    t, out = (tl([cut('a', 0, 23, v)], 24, cards=cards), tmp_path / 'm.mp4')
    assert all(c['contrast'] >= TARGET_CONTRAST for c in assemble(t, out, FONT)['cards']) and probe(out)['pix_fmt'] == 'yuv420p'
    _ = ((got := text_contrast(out, t, FONT)), print(style, color, highlight, got))
    assert set(got) == {'top', 'center', 'bottom', 'karaoke_text', 'karaoke_highlight'} and min(got.values()) >= 4.5, got
@needs_ffmpeg
@needs_font
def test_the_spoken_word_and_no_other_has_the_second_colour(no_engines, make_video, tmp_path):
    _ = ((words := save(tmp_path / 'words.json', [Word(word=x, start_s=i / 4, end_s=(i + 1) / 4, segment_id='s') for i, x in enumerate(['One ', 'two ', '水'])])), (t := tl([cut(
      'a', 0, 23, make_video([np.full((H, W, 3), 20, np.uint8)] * 24))], 24, cards=[Card(mode='karaoke', words=words, first=0, last=23, size=0.1)])), assemble(t,
      tmp_path / 'm.mp4', FONT))
    (card, shown), = captions(t.cards[0], 24)
    layer = CardLayer(card, t, FONT, shown)
    for i, f in enumerate(decode(tmp_path / 'm.mp4', W, H)):
        for k, spot in enumerate(layer.spots):
            core = layer.text[spot] > 0.98
            if i > card.last:
                assert f[spot].max() < 60
                continue
            b, g, r = (np.median(f[spot][..., c][core]) for c in range(3))
            assert b < 140 and r > 200 if k == i // 6 else b > 220, (i, k, (r, g, b))
    assert layer.spoken(0) == 0 and layer.spoken(18) is None
@needs_font
def test_karaoke_wraps_inside_the_safe_area_and_loses_nothing(no_engines):
    _ = ((words := _voice_spoken('用 AI 剪接影片，making films with code 很快。')), (layer := CardLayer(Card(mode='karaoke', words='w.json', first=0, last=0, size=0.1), tl([cut(
      'a', 0, 0)], 1), FONT, words)))
    x0, y0, x1, y1 = layer.box
    assert len(layer.lines) > 1 and all((a >= x0 and b >= y0 and (c <= x1) and (d <= y1) for a, b, c, d in layer.lines))
    seen = np.zeros(layer.text.shape, int)
    for spot in layer.spots:
        seen[spot] += 1
        assert layer.text[spot].max() > 0.9
    assert (seen[layer.text > 0] == 1).all()
@needs_font
def test_a_highlight_that_cannot_be_read_is_refused(no_engines):
    _ = ((t := tl([cut('a', 0, 0)], 1)), (noise := [np.random.default_rng(0).integers(0, 255, (H, W, 3), np.uint8)]))
    with pytest.raises(ValueError, match='highlight #767676'):
        CardLayer(Card(mode='karaoke', words='w.json', first=0, last=0, highlight_color='#767676'), t, FONT, _voice_spoken()).solve(noise)
    white, both = (CardLayer(Card(mode='karaoke', words='w.json', first=0, last=0, highlight_color=c), t, FONT, _voice_spoken()) for c in ('#FFFFFF', '#E07A00'))
    assert both.solve(noise) >= TARGET_CONTRAST and white.solve(noise) and (both.alpha > white.alpha)
    ground = both.under * both.alpha + 255 * (1 - both.alpha)
    assert contrast(luminance(both.colors[1]), luminance((ground,) * 3)) >= 4.5
def test_captions_follow_each_other_without_overlap(no_engines, tmp_path):
    _ = ((f := save(tmp_path / 'w.json', [*_voice_spoken('第一句。第二句。', 0.5, 2), *_voice_spoken('第三句', 3, 4, 't')])), (parts := captions(Card(mode='karaoke', words=f,
      first=0, last=95), 24)))
    assert [join(w.word for w in x) for _, x in parts] == ['第一句。', '第二句。', '第三句'] and (all((a.last < b.first for (a, _), (b, _) in zip(parts, parts[1:]))) and parts[
      0][0].first == 12 and (parts[-1][0].last <= 95)) and (len(captions(Card(mode='karaoke', words=f, first=72, last=95), 24)) == 1)
    with pytest.raises(ValueError, match='no caption between'):
        captions(Card(mode='karaoke', words=f, first=110, last=120), 24)
    for bad in ({'mode': 'karaoke'}, {'text': ''}, {'text': 'x', 'words': 'w.json'}, {'mode': 'karaoke', 'words': 'w.json', 'motion': 'rise'}):
        with pytest.raises(ValidationError):
            Card(first=0, last=20, **bad)
def test_srt_and_ass(no_engines, tmp_path, capsys):
    _ = ((w := Words(timing_source='manual', words=[*(Word(word=x, start_s=3599.5 + i / 2, end_s=3599.9996 + i / 2, segment_id='a') for i, x in enumerate(['光', '線 ', '{b}\\N']))
      , Word(word='End', start_s=3602, end_s=3603, segment_id='b')])), (f := (tmp_path / 'words.json')), f.write_text(w.model_dump_json(), encoding='utf-8'))
    assert cli.main(['subtitles', str(f), '--out', str(tmp_path / 'o'), '--size', '720x1280']) == 0 and capsys.readouterr().out.split() == ['words.srt', 'words.ass']
    blocks = (tmp_path / 'o/words.srt').read_text(encoding='utf-8').strip().split('\n\n')
    assert blocks[0] == '1\n00:59:59,500 --> 01:00:01,250\n光線 {b}\\N' and blocks[1].startswith('2\n01:00:02,000 --> 01:00:03,250\nEnd')
    text = (tmp_path / 'o/words.ass').read_text(encoding='utf-8')
    assert 'PlayResX: 720' in text and '&H003DC8FF,&H00FFFFFF' in text and (text.index('[Script Info]') < text.index('[V4+ Styles]') < text.index('[Events]'))
    lines = [x for x in text.splitlines() if x.startswith('Dialogue: ')]
    assert lines[0] == 'Dialogue: 0,0:59:59.50,1:00:01.25,Karaoke,,0,0,0,,{\\k50}光{\\k50}線 {\\k50}\\{b\\}\\\u2060N'
    style, form = (next(x for x in text.splitlines() if x.startswith(p)) for p in ('Style: ', 'Format: Name, Font'))
    assert style.count(',') == form.count(',') and cli.main(['subtitles', str(tmp_path / 'none.json')]) == 1
@needs_ffmpeg
def test_ffmpeg_reads_both_subtitle_files(no_engines, tmp_path):
    subtitles.write(Words(timing_source='manual', words=_voice_spoken('光線穿過水面。It bends.', 0, 3)), tmp_path, 's')
    for ext in ('srt', 'ass'):
        got = _voice_run([_voice_tool('ffmpeg'), '-v', 'error', '-i', str(tmp_path / f's.{ext}'), '-f', 'srt', '-']).stdout.decode('utf-8')
        assert got.count('-->') == 2 and 'It bends.' in re.sub('<.*?>', '', got)
@needs_ffmpeg
@needs_font
def test_assemble_with_voice_and_words(no_engines, make_video, tmp_path, capsys):
    _ = ((v := make_video(moving(48, W, H))), (t := tl([cut('a', 0, 47, v)], 48, audio=sound(tmp_path / 'bed.wav', '0.2*sin(2*PI*220*t)', 2))), (tmp_path / 't.json').write_text(
      t.model_dump_json(), encoding='utf-8'))
    voice, words = (sound(tmp_path / 'v.wav', '0.2*sin(2*PI*900*t)', 1), save(tmp_path / 'w.json', _voice_spoken()))
    assert cli.main(['assemble', str(tmp_path / 't.json'), '--out', str(tmp_path / 'f.mp4'), '--voice', str(voice), '--words', str(words)]) == 0
    r = json.loads(capsys.readouterr().out)
    assert (r['sound']['ducked_db'] > 6 and r['cards'][0]['mode'] == 'karaoke' and (r['cards'][0]['text'] == '光線穿過水面 draws a net') and (probe(tmp_path / 'f.mp4')['frames']
      == 48)) and ((tmp_path / 'f.master.wav').is_file() and (not (tmp_path / 'f.master.mix.wav').exists()))
    long = sound(tmp_path / 'long.wav', '0.2*sin(2*PI*900*t)', 3)
    assert cli.main(['assemble', str(tmp_path / 't.json'), '--out', str(tmp_path / 'g.mp4'), '--voice', str(long)]) == 1 and (not (tmp_path / 'g.mp4').exists())
def _voice_seg(i, text='Light bends', **kw):
    return {'id': i, 'text': text, 'provider': 'silent', **kw}
def test_files_without_a_voice_look_as_in_v1_1_0(no_engines):
    d = json.loads(brief().model_dump_json())
    assert 'voiceover' not in d and Brief.model_validate(d).voiceover is None
    card = json.loads(tl([cut('a', 0, 9)], 10, cards=[Card(text='x', first=0, last=9)]).model_dump_json())['cards'][0]
    assert set(card) == {'text', 'first', 'last', 'position', 'size', 'color', 'backing', 'motion', 'motion_frames'}
    full = brief(voiceover={'segments': [_voice_seg('a', shot_id='hook-a')]})
    assert Brief.model_validate_json(full.model_dump_json()) == full and 'voiceover' in full.model_dump()
    again = Card(mode='karaoke', words='w.json', first=0, last=9)
    assert Card.model_validate_json(again.model_dump_json()) == again
def test_a_voice_changes_no_job_and_no_cache_key(no_engines, tmp_path):
    plain, voiced = (Autopilot(b, tmp_path / str(i), ab=True) for i, b in enumerate((brief(), brief(voiceover={'segments': [_voice_seg('a', start_s=0, end_s=6)]}))))
    for p in (plain, voiced):
        _ = (setattr(p, 'timing', resolve_timing(p.b, 'AB')), setattr(p, 'frames', {s.id: s.frames for t in p.timing.values() for s in t.shots}), p.route())
    assert plain.jobs == voiced.jobs and plain.twin == voiced.twin
def test_voiceover_timing_and_rules(no_engines, tmp_path):
    _ = ((v := {'segments': [_voice_seg('late', start_s=3, end_s=5.5), _voice_seg('a', shot_id='hook-a'), _voice_seg('b', shot_id='hook-b'), _voice_seg('two', shot_id='shot-02')]}
      ), (t := resolve_timing(brief(voiceover=v), 'AB')))
    assert ([x.id for x in t['A'].voice] == ['a', 'two', 'late'] and [x.id for x in t['B'].voice] == ['b', 'two', 'late']) and ((t['A'].voice[1].start_s, t['A'].voice[1].end_s) ==
      (2, 3) and resolve_timing(brief(), 'A')['A'].voice == ())
    for bad, why in (([_voice_seg('a', start_s=0, end_s=2.5), _voice_seg('b', shot_id='shot-02')], 'overlap'), ([_voice_seg('a', start_s=5, end_s=7)], 'ends at 7 s')):
        r = Autopilot(brief(voiceover={'segments': bad}), tmp_path).run()
        assert r['error_code'] == 'TIMING_INVALID' and why in r['stages'][0]['detail']
    with pytest.raises(ValidationError, match='unknown shots'):
        brief(voiceover={'segments': [_voice_seg('a', shot_id='nope')]})
    for bad in ({}, {'start_s': 1}, {'shot_id': 'x', 'start_s': 1, 'end_s': 2}, {'start_s': 2, 'end_s': 1}, {'shot_id': 'x', 'text': '…'}, {'shot_id': 'x', 'voice': '-rf'}, {
      'shot_id': 'x', 'audio_path': 'a.wav'}, {'shot_id': 'x', 'provider': 'prerecorded'}):
        with pytest.raises(ValidationError):
            Voiceover(segments=[_voice_seg('a') | bad])
def test_a_missing_voice_stops_before_any_engine_runs(no_engines, tmp_path):
    for provider, word in (('auto', 'REELFORGE_TTS_COMMAND'), ('kokoro', 'REELFORGE_KOKORO_PYTHON'), ('external', 'no command')):
        r = Autopilot(brief(voiceover={'segments': [_voice_seg('a', shot_id='hook-a') | {'provider': provider}]}), tmp_path / provider).run()
        assert (r['error_code'], len(r['stages'])) == ('ENGINE_UNAVAILABLE', 1) and word in r['stages'][0]['detail']
@needs_ffmpeg
def test_narration_that_is_too_long_is_never_cut(no_engines, tmp_path):
    r = Autopilot(brief(voiceover={'segments': [_voice_seg('a', '這一句旁白對一秒的鏡頭來說實在是太長了', shot_id='shot-02')]}), tmp_path).run()
    assert (r['error_code'], len(r['stages'])) == ('AUDIO_LENGTH', 1) and 'shorten the text' in r['stages'][0]['detail']
@needs_ffmpeg
@needs_font
def test_two_films_with_their_own_voice(no_engines, tmp_path, monkeypatch):
    _ = ((buzz := '0.25*(sin(2*PI*180*t)+0.5*sin(2*PI*900*t))*(0.55-0.45*cos(2*PI*4*t))'), (files := {k: sound(tmp_path / f'{k}.wav', buzz, s) for k, s in (('a', 1.5), ('body',
      2.6))}), (b := json.loads(brief().model_dump_json())))
    for s in (*b['hooks'], *b['shots']):
        s['card_position'] = 'top'
    _ = (b.__setitem__('voiceover', {'align': 'faster_whisper', 'segments': [{'id': 'a', 'text': 'Light bends.', 'shot_id': 'hook-a', 'audio_path': {'path': str(files['a']),
      'asset_id': 'take-a'}}, _voice_seg('b', '光會轉彎。', shot_id='hook-b'), {'id': 'body', 'text': 'Water draws 一張光的網。', 'start_s': 3, 'end_s': 6, 'audio_path': str(
      files['body'])}]}), monkeypatch.setattr(FasterWhisperAligner, 'words', lambda self, script, audio, segment_id: align_script_to_asr_words(script, [(script, 0.1, 1.2)],
      segment_id, 0, audio_seconds(audio))), (out := (tmp_path / 'o')), (r := Autopilot(Brief.model_validate(b), out, ab=True).run()))
    assert r['error_code'] == 'RIGHTS_BLOCKED' and all(f'{x}: commercial use unknown' in r['stages'][-1]['detail'] for x in ('take-a', 'voice-body'))
    films, sounds = (r['stages'][7]['films'], r['stages'][6]['films'])
    for v in 'AB':
        assert (films[v]['fails'] == [] and films[v]['structure']['contrast']['karaoke_text'] >= 4.5 <= films[v]['structure']['contrast']['karaoke_highlight']) and (abs(
          audio_seconds(out / f'master_{v}.wav') - 6) <= 0.1 and abs(audio_seconds(out / f'voiceover_{v}.wav') - 6) < 0.01 and (sounds[v]['ducked_db'] > 6)) and (abs(films[v][
          'technical']['loudness']['lufs'] + 14) <= 0.6 and films[v]['technical']['loudness']['true_peak'] <= -1.8) and ((out / f'subtitles_{v}.srt').is_file() and (
          out / f'subtitles_{v}.ass').is_file())
    words = {v: json.loads((out / f'words_{v}.json').read_text(encoding='utf-8')) for v in 'AB'}
    assert (words['A']['timing_source'] == 'faster_whisper' and words['B']['timing_source'] == 'script_estimated') and (join(w['word'] for w in words['A']['words']) ==
      'Light bends. Water draws 一張光的網。' and words['B']['words'][0]['word'] == '光') and (words['A']['words'][2]['start_s'] == pytest.approx(3.1) and sha256_file(
      out / 'voiceover_A.wav') != sha256_file(out / 'voiceover_B.wav'))
    record = {a['asset_id']: a for a in json.loads((out / 'provenance.json').read_text(encoding='utf-8'))['assets']}
    assert (record['take-a']['sha256'] == sha256_file(files['a']) and record['voice-b']['origin'] == 'synthesized') and ('take-a' in record['film-A']['parents'] and 'take-a' not
      in record['film-B']['parents'])
    words['A'] |= {'timing_source': 'manual'}
    _ = (words['A']['words'][0].__setitem__('end_s', 0.33), (out / 'words_A.json').write_text(json.dumps(words['A']), encoding='utf-8'), b.__setitem__('assets', [{'asset_id': x,
      'commercial_use': 'allowed'} for x in ('take-a', 'voice-body')]), (pilot := Autopilot(Brief.model_validate(b), out)), monkeypatch.setattr(PrerecordedAudioProvider, 'speak',
      lambda *a: pytest.fail('a finished segment was made again')))
    assert pilot.run()['status'] == 'HOLD' and json.loads((out / 'words_A.json').read_text(encoding='utf-8'))['words'][0]['end_s'] == 0.33
    _ = (b['voiceover']['segments'][0].__setitem__('text', 'Light turns.'), monkeypatch.undo(), (r := Autopilot(Brief.model_validate(b | {'voiceover': b['voiceover'] | {'align':
      'estimated'}}), out).run()))
    assert 'marked manual' in r['stages'][0]['detail']
@needs_ffmpeg
def test_narration_goes_through_the_rules(no_engines, tmp_path):
    _ = ((pilot := Autopilot(brief(voiceover={'segments': [_voice_seg('a', 'Guaranteed viral', shot_id='hook-a')], 'captions': None}), tmp_path)), tmp_path.mkdir(exist_ok=True),
      pilot.resolve(), pilot.route(), pilot.storyboard(), (r := pilot.rules()))
    assert r['status'] == 'FAIL' and 'narration a: UNVERIFIED_REACH' in r['detail']
@needs_ffmpeg
def test_auto_falls_back_to_an_estimate_and_says_why(no_engines, tmp_path, monkeypatch):
    monkeypatch.setattr(FasterWhisperAligner, 'installed', staticmethod(lambda: True))
    monkeypatch.setattr(asr.FasterWhisperAligner, 'words', lambda *a: (_ for _ in ()).throw(OSError('no network')))
    wav = sound(tmp_path / 'a.wav', '0.2*sin(2*PI*300*t)', 1)
    for mode in ('auto', 'faster_whisper'):
        b = brief(voiceover={'align': mode, 'segments': [{'id': 'a', 'text': 'Hi', 'shot_id': 'hook-a', 'audio_path': str(wav)}]})
        row = Autopilot(b, tmp_path / mode).resolve() if (tmp_path / mode).mkdir() is None else {}
        if mode == 'auto':
            assert row['voice']['a']['timing_source'] == 'script_estimated' and 'no network' in row['voice']['a']['note']
        else:
            assert row['error_code'] == 'ENGINE_UNAVAILABLE' and 'no network' in row['detail']
@needs_ffmpeg
def test_silent_stub_is_deterministic(no_engines, tmp_path):
    a, b = (SilentStubTTSProvider().speak('Hello 世界', tmp_path / f'{x}.wav') for x in 'ab')
    assert a.read_bytes() == b.read_bytes() and audio_seconds(a) > 0.5
DATA, FAKE = ({'a.onnx': b'weights' * 1000, 'voices/v.json': b'{}'}, '\nimport json, math, os, struct, sys, wave\nopen(os.environ["LOADS"], "a").write("lo'
  'ad\\n")\nprint(json.dumps({"ready": True}), flush=True)\nfor line in sys.stdin.buffe' 'r:\n    job = json.loads(line)\n    if job["text"] == "crash":\n        sys.exit("th'
  'e model fell over")\n    if job["text"] == "refuse":\n        print(json.dumps({"err' 'or": "ValueError: no"}), flush=True)\n        continue\n    with wave.open(job["out"'
  '], "wb") as f:\n        f.setparams((1, 2, 22050, 0, "NONE", ""))\n        f.writefr' 'ames(b"".join(struct.pack("<h", int(9000 * math.sin(i / 9))) for i in range(9000)))'
  '\n    print(json.dumps({"seconds": 0.4, "voice": job["voice"]}), flush=True)\n')
@pytest.fixture
def home(tmp_path, monkeypatch):
    _ = ((state := (tmp_path / '使用者 小明')), (runner := (tmp_path / '執行 fake.py')), runner.write_text(FAKE, encoding='utf-8'), monkeypatch.setenv('REELFORGE_STATE_DIR', str(
      state)), monkeypatch.setenv('LOADS', str(tmp_path / 'loads')), [monkeypatch.delenv(e, raising=False) for e in ('REELFORGE_TTS_COMMAND', 'REELFORGE_KOKORO_PYTHON')],
      monkeypatch.setattr(tts, 'BREEZY_RUNNER', runner), monkeypatch.setattr(voice_setup, 'FILES', {k: (len(v), hashlib.sha256(v).hexdigest()) for k, v in DATA.items()}),
      monkeypatch.setattr(voice_setup, 'python', lambda: __import__('pathlib').Path(sys.executable)), monkeypatch.setattr(voice_setup, 'environment', lambda: None))
    yield (state / 'voice')
    tts.close_engine()
@pytest.fixture
def repository(monkeypatch):
    class Handler(http.server.BaseHTTPRequestHandler):
        seen, cut, files = ([], None, dict(DATA))
        def do_GET(self):
            data, start = (self.files[self.path[1:]], int((self.headers.get('Range') or 'bytes=0-')[6:-1]))
            _ = (self.seen.append((self.path[1:], start)), self.send_response(206 if start else 200), self.end_headers(), self.wfile.write(data[start:][:self.cut]))
        def log_message(self, *a):
            pass
    _ = ((server := http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)), threading.Thread(target=server.serve_forever, daemon=True).start(), monkeypatch.setattr(
      voice_setup, 'SOURCE', f'http://127.0.0.1:{server.server_port}/'))
    yield Handler
    _ = (server.shutdown(), server.server_close())
def _voice_setup_seg(text, **kw):
    return Segment(**{'id': 'a', 'shot_id': 's', 'text': text} | kw)
def test_nothing_is_downloaded_before_somebody_agrees(home, repository, capsys, monkeypatch):
    monkeypatch.setattr(sys.stdin, 'isatty', lambda: False, raising=False)
    assert cli.main(['voice', 'install']) == 1
    text = capsys.readouterr()
    assert (repository.seen == [] and (not home.exists()) and ('--yes' in text.err)) and all((licence in text.out and url in text.out for _, licence, url in voice_setup.LICENCES))
@needs_ffmpeg
def test_install_speak_and_remove(home, repository, capsys, tmp_path):
    assert (cli.main(['voice', 'install', '--yes']) == 0 and voice_setup.installed()) and ((home / 'model/voices/v.json').read_bytes() == b'{}' and (not list(home.rglob('*.part'))
      ) and (not (home / 'test.wav').exists()))
    asked = len(repository.seen)
    assert (cli.main(['voice', 'install', '--yes']) == 0 and len(repository.seen) == asked) and cli.main(['voice', 'say', '你好', '--out', str(tmp_path / 'x.wav')]) == 0
    with wave.open(str(tmp_path / 'x.wav')) as f:
        assert f.getframerate() == 48000 and np.abs(np.frombuffer(f.readframes(f.getnframes()), '<i2')).max() > 5000
    capsys.readouterr()
    assert (cli.main(['voice', 'list']) == 0 and json.loads(capsys.readouterr().out)['installed'] is True) and (cli.main(['voice', 'remove']) == 0 and (not home.exists()) and (not
      voice_setup.installed()))
def test_a_file_with_another_content_is_deleted(home, repository, capsys):
    repository.files = DATA | {'a.onnx': b'x' * len(DATA['a.onnx'])}
    assert cli.main(['voice', 'install', '--yes']) == 1 and ('SHA-256' in capsys.readouterr().err and (not [f for f in home.rglob('*') if f.is_file()]) and (not
      voice_setup.installed()))
@needs_ffmpeg
def test_a_download_that_broke_off_goes_on(home, repository, capsys):
    repository.cut = 3000
    assert cli.main(['voice', 'install', '--yes']) == 1 and 'again' in capsys.readouterr().err and (not voice_setup.installed())
    repository.cut = None
    assert cli.main(['voice', 'install', '--yes']) == 0 and (repository.seen[:2] == [('a.onnx', 0), ('a.onnx', 3000)] and (home / 'model/a.onnx').read_bytes() == DATA['a.onnx'])
def test_a_voice_that_cannot_speak_here_does_not_count_as_installed(home, repository, capsys, monkeypatch):
    monkeypatch.setattr(tts.BreezyVoiceTTSProvider, '_make', lambda self, *a: None)
    assert cli.main(['voice', 'install', '--yes']) == 1 and 'wrote no sound file' in capsys.readouterr().err and (not voice_setup.installed())
@pytest.fixture
def _voice_setup_ready(home):
    return (home.mkdir(parents=True), (home / 'installed.json').write_text(json.dumps({'version': voice_setup.version()}), encoding='utf-8'), home)[-1]
@needs_ffmpeg
def test_five_segments_load_the_model_once_and_finished_ones_need_no_engine(_voice_setup_ready, tmp_path, monkeypatch):
    loads = tmp_path / 'loads'
    for i in range(5):
        assert _voice_setup_provider(s := _voice_setup_seg(f'第{i}段旁白', id=f's{i}')).name == 'breezyvoice'
        synthesize(s, tmp_path / 'voice')
    assert loads.read_text().count('load') == 1
    _ = (tts.close_engine(), monkeypatch.setattr(tts, 'Engine', lambda *a: pytest.fail('a finished segment was spoken again')), synthesize(_voice_setup_seg('第0段旁白', id='s0'),
      tmp_path / 'voice'))
@needs_ffmpeg
def test_a_crash_and_a_refusal_are_errors_and_the_next_text_works(_voice_setup_ready, tmp_path):
    p, out = (tts.BreezyVoiceTTSProvider(), tmp_path / 'x.wav')
    with pytest.raises(BackendError, match='breezyvoice: ended with code 1: the model fell over'):
        p.speak('crash', out)
    with pytest.raises(BackendError, match='breezyvoice: ValueError: no'):
        p.speak('refuse', out)
    assert not out.exists()
    p.speak('ok', out)
    assert (tmp_path / 'loads').read_text().count('load') == 2
def test_an_engine_that_hangs_is_stopped(tmp_path):
    _ = ((e := tts.Engine([sys.executable, '-c', 'import time; time.sleep(60)'], 'slow')), setattr(e.process, 'wait', lambda t=None, w=e.process.wait: w(0.1 if t else None)))
    with pytest.raises(BackendError, match='slow: no result after 0.2 s'):
        e.answer(0.2)
    assert e.process.poll() is not None
@pytest.mark.parametrize('text', ['こんにちは', '안녕하세요', 'Привет', 'déjà vu', 'ㄅㄆㄇ'])
def test_other_languages_are_refused_instead_of_silent(_voice_setup_ready, tmp_path, text):
    with pytest.raises(BackendError, match='Mandarin and English'):
        tts.BreezyVoiceTTSProvider().speak(text, tmp_path / 'x.wav')
    assert not (tmp_path / 'x.wav').exists() and (not (tmp_path / 'loads').exists())
def test_without_any_voice_the_error_names_the_command(home):
    with pytest.raises(BackendError, match='reelforge voice install'):
        _voice_setup_provider(_voice_setup_seg('你好'))
    with pytest.raises(BackendError, match='reelforge voice install'):
        voiceover.provider(_voice_setup_seg('你好', provider='breezyvoice')).speak('你好', home / 'x.wav')
    assert 'no voice nobody' in tts.BreezyVoiceTTSProvider().errors('nobody')[1]
def test_the_pinned_packages_have_hashes():
    lines = (ROOT / 'reelforge/audio/voice_requirements.txt').read_text(encoding='utf-8')
    assert {'onnxruntime', 'numpy'} <= {x.split('==')[0] for x in lines.splitlines() if '==' in x and (not x.startswith((' ', '#')))} and all('--hash=sha256:' in x for x in
      lines.split('==')[1:])
def test_the_default_voice_is_part_of_the_package_and_has_the_shape_the_model_needs(tmp_path):
    assert tts.DEFAULT_VOICE in voice_setup.VOICES and voice_setup.OWN_VOICE.stem == tts.DEFAULT_VOICE
    engine = breezy_runner.Breezy.__new__(breezy_runner.Breezy)
    engine.folder, engine.voices = (tmp_path, {})
    v = engine.voice(tts.DEFAULT_VOICE)
    assert (len(v['embedding']) == 192 and len(v['llm_spk']) == breezy_runner.WIDTH and (v['feat'].shape == (breezy_runner.MEL, v['prompt_frames']))) and (v['prompt_frames'] ==
      len(v['prompt_speech_token']) * breezy_runner.RATE // (50 * breezy_runner.HOP) and all(isinstance(t, int) for t in v['prompt_text']))
@pytest.mark.parametrize('text,said', [('3個', '三個'), ('10天', '十天'), ('成長12.5%', '成長百分之十二點五'), ('共1,024位', '共一千零二十四位'), ('2026年', '二零二六年'), (
  '20,000元', '二萬元'), ('100300', '100300'), ('一共100300元', '一共十萬零三百元'), ('打0912345678', '打零九一二三四五六七八'), ('第110號', '第一百一十號'), ('only 3 words',
  'only 3 words'), ('0度', '零度'), ('v3.5版', 'v三點五版')])
def test_numbers_are_read_in_chinese(text, said):
    assert breezy_runner.readable(text) == said
def test_long_texts_are_cut_at_punctuation_and_lose_nothing():
    _ = ((text := ('今天天氣很好，' * 12 + '我們出門吧。真的嗎？Yes. It is 3.5 km away.\n「好！」')), (got := breezy_runner.parts(text)))
    assert (max(map(breezy_runner.size, got)) <= breezy_runner.LONGEST and breezy_runner.parts('。，！') == []) and [c for c in ''.join(got) if c.isalnum()] == [c for c in text if
      c.isalnum()]
