from __future__ import annotations

import json
from pathlib import Path

from reelforge.qa.production_audit import audit_production_plan

from reelforge import cli
from reelforge.qa.enforced_rules import export_schema, lint_brief, lint_docs_and_skills, lint_plugin_templates, lint_rule_presets

ROOT = Path(__file__).resolve().parents[1]
def test_skills_and_security_prose_hygiene():
    res = lint_docs_and_skills(ROOT, max_skill_bytes=3200, max_skill_lines=40)
    assert res['verdict'] == 'PASS', res
    assert res['total_skill_bytes'] <= 3200
    assert len(res['skill_bytes']) == 7
    assert all(n <= 40 for n in res['skill_lines'].values())
def test_schema_licenses_cli_and_export(capsys):
    lic = export_schema('licenses')
    assert lic['schema_version'] == 1
    assert set(lic['tiers']) == {'L1', 'L2', 'L3'}
    assert 'wan_2_2' in lic['tiers']['L1'] and 'qwen3_tts' in lic['tiers']['L1']
    assert {'matanyone', 'matanyone2', 'mmaudio', 'tangoflux', 'f5_tts', 'flux_dev', 'omni2sound', 'suno_free', 'udio_free'} <= set(lic['tiers']['L3'])
    assert cli.main(['schema', 'licenses']) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out['tiers'] == lic['tiers']
def test_lint_rules_all_cli_covers_docs_plugins_and_presets(capsys):
    assert cli.main(['lint-rules', '--all', '--repo-root', str(ROOT)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out['verdict'] == 'PASS'
    assert out['web_renderer']['verdict'] == 'PASS'
    assert out['docs_and_skills']['verdict'] == 'PASS'
    assert out['plugin_templates']['verdict'] == 'PASS'
    assert out['rule_presets']['verdict'] == 'PASS'
def test_lint_docs_catches_restated_enums_and_strict_drift(tmp_path):
    sk = tmp_path / 'reelforge/_skills/demo/SKILL.md'
    sk.parent.mkdir(parents=True)
    sk.write_text('---\nname: demo\ndescription: x\n---\nUse box, edge_band, clean_shadow, outline with v5.0.0 and 4n+1.\n', encoding='utf-8')
    (tmp_path / 'SECURITY.md').write_text('latest 1.x\n', encoding='utf-8')
    (tmp_path / 'docs').mkdir()
    (tmp_path / 'docs/TESTED.md').write_text('| a |\n|---|\n| 1 |\n## 繁體中文\n| a |\n|---|\n', encoding='utf-8')
    res = lint_docs_and_skills(tmp_path, strict_docs=True)
    assert res['verdict'] == 'FAIL'
    joined = '\n'.join(res['fails'])
    assert '4n+1' in joined
    assert 'full backing enum' in joined
    assert 'hardcoded release version' in joined
    assert "stale '1.x'" in joined
    assert 'EN/ZH table row parity' in joined
def test_lint_brief_enforces_l3_transitions_ab_lut_and_commercial_claims(tmp_path):
    base = json.loads((ROOT / 'examples/brief.json').read_text(encoding='utf-8'))
    base['intended_use'] = 'commercial'
    base['look'] = {'lut': 'custom_grade.cube', 'grain': 0.5}
    base['assets'] = [{'asset_id': 'shot-02', 'commercial_use': 'allowed'}]
    base['hooks'][1]['card'] = 'Different card'
    base['hooks'][1]['enter'] = 'punch'
    base['hooks'][0].pop('enter', None)
    base['hooks'][0]['transition'] = {'kind': 'whip', 'frames': 4}
    base['shots'][0].pop('enter', None)
    base['shots'][0]['transition'] = {'kind': 'flash', 'frames': 4}
    base['shots'][1].pop('enter', None)
    base['shots'][1]['transition'] = {'kind': 'zoom', 'frames': 4}
    base['shots'][0]['params'] = {'model': 'matanyone'}
    bp = tmp_path / 'bad_brief.json'
    bp.write_text(json.dumps(base, ensure_ascii=False), encoding='utf-8')
    res = lint_brief(bp)
    assert res['verdict'] == 'FAIL'
    assert any('L3_NONCOMMERCIAL_MODEL_IN_COMMERCIAL_BRIEF' in f for f in res['fails'])
    warns = '\n'.join(res['warnings'])
    assert 'EXCESSIVE_TRANSITION_VARIETY' in warns
    assert 'AB_MULTI_VARIABLE_CHANGE' in warns
    assert 'UNSUBSTANTIATED_COMMERCIAL_CLAIM' in warns
    assert 'UNDECLARED_CUSTOM_LUT_RIGHTS' in warns
def test_lint_plugin_templates_real_and_synthetic(tmp_path):
    assert lint_plugin_templates(ROOT)['verdict'] == 'PASS'
    bad_dir = tmp_path / 'examples/plugins'
    bad_dir.mkdir(parents=True)
    fake_key = 'sk-' + 'live1234567890abcdef'
    fake_path = 'C:\\\\' + 'Users' + '\\\\alice\\\\secret.json'
    (bad_dir / 'bad_bridge.py').write_text(f'import os, subprocess\nKEY = "{fake_key}"\nP = "{fake_path}"\nos.system("echo hi")\nsubprocess.run(["tool", "arg"], shell=True)\n',
        encoding='utf-8')
    res = lint_plugin_templates(tmp_path)
    assert res['verdict'] == 'FAIL'
    joined = '\n'.join(res['fails'])
    for code in ('PLUGIN_HARDCODED_SECRET', 'PLUGIN_PERSONAL_PATH', 'PLUGIN_OS_SYSTEM', 'PLUGIN_SHELL_TRUE', 'PLUGIN_MISSING_END_OF_OPTIONS',
        'PLUGIN_MISSING_DASH_OPERAND_GUARD'):
        assert code in joined
def test_mr7_to_mr13_sota_contract_and_dash_guard(tmp_path):
    from reelforge.qa.enforced_rules import lint_sota_contract
    bad_contract = {'active_skus': ['SKU_1'], 'frozen_skus': ['SKU_OLD'], 'referenced_skus': ['SKU_1', 'SKU_OLD'], 'deliverable_paths': ['/content/job_out/film.mp4'],
        'model_weights': ['seedvr2.ckpt'], 'gpu_tier': 'T4', 'weight_training_dtype': 'bf16', 'runtime_dtype': 'fp16', 'auto_publish_allowed': True, 'clips': [{'id': 'c1',
            'film_id': 'f1', 'source_clip': 'dup.mp4'}, {'id': 'c2', 'film_id': 'f2', 'source_clip': 'dup.mp4'}], 'overlays': [{'id': 'bad_chyron', 'first_f': 10,
                'last_f': 100, 'box_norm': [0.08, 0.7, 0.92, 0.88]}]}
    res = lint_sota_contract(bad_contract)
    assert res['verdict'] == 'FAIL'
    joined = '\n'.join(res['fails'])
    for code in ('FAIL_FROZEN_ARCHIVE_CONTAMINATION', 'FAIL_REMOTE_CONTAINER_PATH_LEAK', 'FAIL_UNSAFE_PICKLE_WEIGHT', 'FAIL_T4_BF16_TO_FP16_OVERFLOW',
        'FAIL_HOLD_PROMOTED_WITHOUT_APPROVAL', 'FAIL_CROSS_FILM_SOURCE_REUSE', 'SAFEZONE_VIOLATION:bad_chyron'):
        assert code in joined
def test_lint_rule_presets_real_and_synthetic(tmp_path):
    assert lint_rule_presets(ROOT)['verdict'] == 'PASS'
    pdir = tmp_path / 'reelforge/qa/rules/presets'
    pdir.mkdir(parents=True)
    (pdir / 'weak.yaml').write_text("description: weak\nrules:\n  - {id: R1, type: forbid_regex, value: 'bad'}\ncases: []\n", encoding='utf-8')
    res = lint_rule_presets(tmp_path)
    assert res['verdict'] == 'FAIL'
    joined = '\n'.join(res['fails'])
    assert 'missing block case' in joined and "expect='pass'" in joined and ('known_gap=true' in joined)
def test_production_audit_enforces_l3_consent_and_transitions():
    bad_plan = {'name': 'commercial_trap', 'intended_use': 'commercial', 'models': ['wan_2_2', 'matanyone', 'f5_tts'], 'biometric_actions': [{'id': 's2_lipsync',
        'kind': 'lipsync', 'consent_recorded': False}], 'transitions': ['flash', 'zoom', 'whip']}
    res = audit_production_plan(bad_plan)
    assert res['verdict'] == 'FAIL'
    joined_f = '\n'.join(res['fails'])
    assert 'L3_NONCOMMERCIAL_MODEL' in joined_f and 'BIOMETRIC_CONSENT_REQUIRED' in joined_f
    assert any('EXCESSIVE_TRANSITION_VARIETY' in w for w in res['warnings'])
