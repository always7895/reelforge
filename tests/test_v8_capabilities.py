from __future__ import annotations

import json
import wave

import cv2
import numpy as np
from reelforge.backends.blender_stage import BlenderStageSpec, compile_blender_stage
from reelforge.backends.comfy_stack import ComfyStackManifest, ModelEntry, audit_manifest, plan_stack_storage
from reelforge.backends.talking_portrait import TalkingPortraitSpec, plan_talking_portrait
from reelforge.benchmark.style_benchmarks import benchmark_summary, get_style_benchmark, list_all_references, list_style_benchmarks
from reelforge.benchmark.visual_excellence import evaluate_visual_excellence
from reelforge.director.studio import DirectorProject, run_director, verify_receipt_chain
from reelforge.motion.shotcraft import CameraNode, compile_onetake_camera, list_shot_recipes
from reelforge.planner.production_bible import produce_bible
from reelforge.post.motion_bridge import safe_zoom_pan_trajectory, wrap_without_orphans
from reelforge.qa.color_truth_gate import ciede2000, rgb_to_lab_d65
from reelforge.qa.shorts_rhythm_gate import check_cut_beat_alignment, check_timeline_speeds

from reelforge import __version__, cli
from reelforge.backends.enhance_stage import EnhanceStageSpec, plan_enhance_stage
from reelforge.backends.sota_2027_router import route_sota_2027, validate_seedvr2_precision
from reelforge.clean import AutoCleanPolicy, auto_clean_workspace, enforce_workspace_mb_cap, find, prune_expired_worktrees, quarantine_items, restore_quarantine
from reelforge.post.doc_timeline import DocShot, DocTimelineSpec, resolve_doc_profile
from reelforge.qa.anti_slop import audit_anti_slop
from reelforge.qa.v8_sota_gates import (
    SignatureCache,
    adaptive_geiru_tail_trim,
    align_24_to_25_cadence,
    apply_rcas,
    check_non_speaking_lip_lock,
    check_object_permanence,
    check_speech_rate_budget,
    check_visual_semantic_dedup,
    layout_founder_chyron,
    linear_zoom_pan_crop,
    pick_eyes_open_cover_frame,
    probe_audio_seam,
    render_founder_chyron,
    sweep_interval_collisions,
    verify_d65_packaging_contract,
)
from reelforge.styles import STYLE_PACKS, get_style
from reelforge.styles_matrix import compose_styles, list_style_matrix, resolve_style_matrix


def test_version_is_8_0_0():
    assert __version__ == '8.0.0'
def test_styles_matrix_and_style_benchmarks():
    assert len(STYLE_PACKS) >= 22 and get_style('vox_documentary').id == 'vox_documentary'
    mat = list_style_matrix()
    assert len(mat) == 100
    _ = ((s0 := resolve_style_matrix('anamorphic_blockbuster')), (comp := compose_styles('anamorphic_blockbuster', overrides={'motion_archetype': 'snappy'})))
    assert (s0.id == 'anamorphic_blockbuster' and comp.motion_archetype == 'snappy') and (len(list_style_benchmarks()) == 7 and len(list_all_references()) >= 28) and (
      get_style_benchmark('luxury').style_id == 'luxury_editorial') and (benchmark_summary('asmr')['forecast']['status'] == 'UNVERIFIED')
def test_visual_excellence_anti_slop_and_color_truth():
    _ = ((rng := np.random.default_rng(11)), (good_frames := []))
    for i in range(16):
        yy, xx = np.mgrid[0:128, 0:96]
        _ = ((base := np.clip(yy * 1.4 + xx * 0.6 + i * 4, 12, 242).astype(np.uint8)), (ch := np.clip(base.astype(np.int16) + rng.integers(-14, 15, size=(128, 96), dtype=np.int16)
          , 5, 248).astype(np.uint8)), good_frames.append(np.stack([ch, np.clip(ch - 8, 0, 255), np.clip(ch + 6, 0, 255)], axis=2)))
    ve = evaluate_visual_excellence(good_frames, 'luxury_editorial')
    assert ve.overall_score > 45.0
    slop = audit_anti_slop(images=good_frames, texts=('Hand sets amber bottle on oak table.',))
    assert slop.verdict in ('PASS', 'WARN')
    _ = ((lab_w := rgb_to_lab_d65(np.array([[[255, 255, 255]]], np.uint8))[0, 0]), (lab_b := rgb_to_lab_d65(np.array([[[0, 0, 0]]], np.uint8))[0, 0]), (de := float(ciede2000(
      lab_w, lab_b))))
    assert 95.0 <= de <= 105.0
def test_shotcraft_blender_enhance_and_bible(tmp_path):
    assert len(list_shot_recipes()) >= 36
    traj = compile_onetake_camera([CameraNode(id='n1', duration_frames=12), CameraNode(id='n2', zoom=1.1, duration_frames=12)])
    assert len(traj) == 24
    bp = compile_blender_stage(BlenderStageSpec(stage_id='b1', frames=24), tmp_path / 'b3d')
    assert 'BLACKMAN_HARRIS' in json.dumps(bp)
    _ = ((clip := (tmp_path / 'in.mp4')), clip.write_bytes(b'00'), (ep := plan_enhance_stage(EnhanceStageSpec(clip=clip, out_dir=tmp_path / 'enh', matte_backend='sam2_birefnet',
      upscale_backend='realesrgan'))))
    assert isinstance(ep, dict) and len(ep) >= 2
    bible = produce_bible(topic='Artisanal Cold Brew Pour', out_dir=tmp_path / 'bible')
    assert (tmp_path / 'bible' / 'brief.json').is_file() and 'brief' in bible or (tmp_path / 'bible' / '01_SCREENPLAY.md').is_file()
def test_omni_director_talking_portrait_doc_rhythm_motion_and_comfy_stack(tmp_path):
    mf = ComfyStackManifest(models=(ModelEntry(role_id='wan_s2v_14b', tier='hot', hf_repo='Wan-AI/Wan2.2-S2V-14B', hf_revision='abcdef123456', hf_filename='wan_s2v.safetensors',
      drive_rel_path='diffusion_models/wan_s2v.safetensors', size_bytes=1024 * 1024, license_id='Apache-2.0', license_tier='L1_COMMERCIAL_OK', commercial_use=True), ModelEntry(
      role_id='wan22_vae', tier='hot', hf_repo='Wan-AI/Wan2.2-S2V-14B', hf_revision='abcdef123456', hf_filename='vae.safetensors', drive_rel_path='vae/vae.safetensors',
      size_bytes=1024, license_id='Apache-2.0', license_tier='L1_COMMERCIAL_OK', commercial_use=True), ModelEntry(role_id='umt5_xxl', tier='hot', hf_repo='Wan-AI/Wan2.2-S2V-14B',
      hf_revision='abcdef123456', hf_filename='umt5.safetensors', drive_rel_path='text_encoders/umt5.safetensors', size_bytes=1024, license_id='Apache-2.0',
      license_tier='L1_COMMERCIAL_OK', commercial_use=True), ModelEntry(role_id='wav2vec2_zh', tier='hot', hf_repo='Wan-AI/Wan2.2-S2V-14B', hf_revision='abcdef123456',
      hf_filename='w2v.safetensors', drive_rel_path='wav2vec2/w2v.safetensors', size_bytes=1024, license_id='Apache-2.0', license_tier='L1_COMMERCIAL_OK', commercial_use=True)))
    assert audit_manifest(mf, commercial_only=True)['verdict'] == 'PASS' and plan_stack_storage(mf, free_gb=80.0, buffer_gb=20.0)['verdict'] == 'PASS'
    _ = ((prof := resolve_doc_profile('documentary_interview')), (dt := DocTimelineSpec(fps=24, shots=(DocShot(id='s1', duration_s=2.0, l_cut_s=0.2),))))
    assert (prof.room_tone_lufs == -48.0 and len(dt.shots) == 1) and check_cut_beat_alignment([0.5, 1.0, 1.5], [0.5, 1.0, 1.5], fps=24.0)['fails'] == [] and (
      check_timeline_speeds({'cuts': [{'id': 'c1', 'speed': 1.0}]})['fails'] == [])
    k_env, clamped = safe_zoom_pan_trajectory(1080, 1920, [{'dx': 0.0, 'dy': 0.0, 'z': 1.0}, {'dx': 0.03, 'dy': 0.0, 'z': 1.06}])
    assert (k_env >= 1.0 and len(clamped) == 2) and len(wrap_without_orphans('Craft documentary lower third title line', 18)) >= 1
    _ = ((dp := DirectorProject(project_id='dp1', topic='Mountain tea craft')), (rep := run_director(dp, tmp_path / 'dir_out')))
    assert rep['auto_publish_allowed'] is False and verify_receipt_chain(tmp_path / 'dir_out')['verdict'] == 'PASS' and (TalkingPortraitSpec and plan_talking_portrait)
def test_v71_and_v80_clean_hygiene_quarantine_worktrees_and_cap(tmp_path):
    _ = ((tmp_path / 'film_A.mp4').write_bytes(b'MASTER' * 500), (tmp_path / 'report.json').write_text(json.dumps({'status': 'HOLD', 'ref': 'keep_me.mp4'}), encoding='utf-8'), (
      tmp_path / 'keep_me.mp4').write_bytes(b'KEEP' * 400), (tmp_path / 'notes.txt').write_text('primary', encoding='utf-8'), (tmp_path / 'notes.txt.bak.1').write_text('b1',
      encoding='utf-8'), (tmp_path / 'notes.txt.bak.2').write_text('b2', encoding='utf-8'), (tmp_path / 'pass1.trf').write_bytes(b'TRF' * 800), (
      tmp_path / 'shot_overflow_fp16.mp4').write_bytes(b'FP16' * 800), (wt := (tmp_path / '_ablation_wt_old')), wt.mkdir(), (wt / 'scratch.txt').write_text('old',
      encoding='utf-8'), (items := find(tmp_path, ('backups', 'scratch', 'redundant'), days=0, keep_backups=1, min_age_minutes=0.0)), (names := {it.path.name for it in items}))
    assert ('pass1.trf' in names and 'shot_overflow_fp16.mp4' in names) and ('film_A.mp4' not in names and 'keep_me.mp4' not in names)
    q = quarantine_items(tmp_path, items, run_id='batch_v8')
    assert q['bytes_moved'] > 0 and (not (tmp_path / 'pass1.trf').exists())
    r = restore_quarantine(tmp_path, 'batch_v8')
    assert r['failed'] == [] and (tmp_path / 'pass1.trf').is_file()
    wt_res = prune_expired_worktrees(tmp_path, min_age_minutes=0.0, apply=True)
    assert '_ablation_wt_old' in wt_res['pruned'] and (not wt.exists())
    ac = auto_clean_workspace(tmp_path, AutoCleanPolicy(enabled=True, min_age_minutes=0.0, categories=('scratch', 'redundant', 'backups'), max_workspace_mb=1.0), succeeded=True)
    assert (ac['skipped'] is False and (tmp_path / 'film_A.mp4').is_file() and (tmp_path / 'keep_me.mp4').is_file()) and enforce_workspace_mb_cap(tmp_path, 10.0)[
      'within_cap'] is True
def test_v80_sota_gates_and_router_end_to_end(tmp_path):
    img_a = np.full((96, 96, 3), 60, dtype=np.uint8)
    img_a[20:70, 20:70] = (40, 180, 230)
    img_b = np.full((96, 96, 3), 200, dtype=np.uint8)
    img_b[10:40, 50:85], (p_a, p_b) = ((220, 50, 40), (tmp_path / 'a.png', tmp_path / 'b.png'))
    _ = (cv2.imwrite(str(p_a), img_a), cv2.imwrite(str(p_b), img_b), (cache := SignatureCache(tmp_path / 'sig_cache.json')), (dedup_ok := check_visual_semantic_dedup([{'id': 'c1',
      'film_id': 'f1', 'path': p_a, 'source_clip': 'clip1.mp4', 'scene_tag': 'desk', 'prop_tags': ['bottle']}, {'id': 'c2', 'film_id': 'f2', 'path': p_b, 'source_clip':
      'clip2.mp4', 'scene_tag': 'kitchen', 'prop_tags': ['cup']}], cache=cache)))
    assert dedup_ok['verdict'] == 'PASS' and (tmp_path / 'sig_cache.json').is_file()
    seq = linear_zoom_pan_crop(img_a, 18, zoom_start=1.0, zoom_end=1.08)
    assert check_object_permanence(seq, (0.15, 0.15, 0.8, 0.8))['verdict'] == 'PASS' and len(align_24_to_25_cadence(seq, target_frames=20)) == 20 and (check_speech_rate_budget(
      'Calm documentary voiceover pacing check here', 2.2)['in_budget'] is True) and (0 <= pick_eyes_open_cover_frame(seq)['selected_frame'] < 18) and (
      check_non_speaking_lip_lock(seq, is_speaking=False)['verdict'] == 'PASS') and (adaptive_geiru_tail_trim(seq)['tail_continuity_state']['end_of_prev_clip_outranks_plan'] is
      True)
    rng = np.random.default_rng(5)
    assert probe_audio_seam(rng.normal(0, 0.02, 8000), rng.normal(0, 0.02, 8000), sr=16000)['verdict'] == 'PASS'
    lay = layout_founder_chyron(1080, 1920, face_chin_y=0.48, subtitle_box=(0.1, 0.69, 0.78, 0.74))
    assert render_founder_chyron(np.full((1920, 1080, 3), 120, dtype=np.uint8), lay).shape == (1920, 1080, 3) and sweep_interval_collisions([{'id': 'ch', 'first_f': 10, 'last_f':
      130, 'box_norm': lay['box_norm']}])['verdict'] == 'PASS' and (apply_rcas(img_a, amount=0.35).shape == img_a.shape)
    d65 = verify_d65_packaging_contract({'active_skus': ['A1'], 'frozen_skus': ['F1'], 'referenced_skus': ['A1'], 'deliverable_paths': ['out/film_1.mp4'], 'model_weights': [
      'wan22_int8.safetensors'], 'gpu_tier': 'T4', 'weight_training_dtype': 'bf16', 'runtime_dtype': 'int8', 'auto_publish_allowed': False, 'packaging_specs': [{'sku': 'A1',
      'declared_units': 30, 'prompt_units': 30}]})
    assert d65['verdict'] == 'PASS' and validate_seedvr2_precision('T4', 'fp16')['ok'] is False
    rt = route_sota_2027('i2v', gpu_tier='T4', runtime_dtype='int8', disable_local_gpu=True)
    assert (rt['local_gpu_locked'] is True and rt['colab_teardown_contract'] == 'Active assignments == 0') and cli.main(['sota-gate', '--chyron-preview']) == 0 and (cli.main([
      'sota-stack', '--capability', 'upscale_v2v', '--gpu-tier', 'T4', '--dtype', 'int8']) == 0) and wave
