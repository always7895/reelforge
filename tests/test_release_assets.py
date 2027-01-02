import ast
import json
import re

import pytest
import yaml
from conftest import ROOT
from PIL import Image

HERO = ('data_shock', 'podcast_clip', 'tech_kinetic')
GIFS = ('demo_3d_card', 'demo_karaoke_wcag', 'demo_qa_gates', *(f'hero_{n}' for n in HERO))
def test_dockerfile():
    _ = ((text := (ROOT / 'Dockerfile').read_text(encoding='utf-8')), (steps := re.sub('^#.*\\n', '', text, flags=re.M)))
    assert set(re.findall('^FROM (\\S+)', steps, re.M)) == {'python:3.13-slim'} and (re.search('apt-get install -y --no-install-recommends ffmpeg &&', steps) and steps.count(
      'apt-get install') == 1) and (not re.search('kokoro|espeak|torch|cuda|playwright', steps, re.I)) and ('ENTRYPOINT ["reelforge"]' in steps and 'HEALTHCHECK' in steps) and (
      re.findall('^USER (\\S+)', steps, re.M)[-1] == 'reelforge' and steps.index('USER ') > steps.rindex('RUN '))
    for name in re.search('COPY (.+) \\./', steps)[1].split():
        assert (ROOT / name).is_file()
    ignore = (ROOT / '.dockerignore').read_text(encoding='utf-8').splitlines()
    assert '*' in ignore and all(f'!{n}' in ignore for n in ('pyproject.toml', 'README.md', 'LICENSE', 'NOTICE.md', 'reelforge'))
def workflow(name):
    _ = ((text := (ROOT / '.github/workflows' / name).read_text(encoding='utf-8')), (d := yaml.safe_load(text)), (uses := [s['uses'] for j in d['jobs'].values() for s in j[
      'steps'] if 'uses' in s]))
    assert uses and all(re.fullmatch('[\\w./-]+@[0-9a-f]{40}', u) for u in uses), 'actions are pinned to a commit'
    return (d, d[True], d['jobs'])
def test_publish_workflow_gives_the_identity_only_to_the_job_that_uploads_the_tested_wheel():
    d, on, jobs = workflow('publish.yml')
    assert on == {'workflow_dispatch': None} and d['permissions'] == {} and (list(jobs) == ['build', 'publish'])
    build, publish = (jobs['build'], jobs['publish'])
    assert (build['permissions'] == {'contents': 'read'} and 'environment' not in build) and (publish['permissions'] == {'id-token': 'write'} and publish['environment'] ==
      'pypi' and (publish['needs'] == 'build'))
    steps = str(build['steps'])
    assert ('refs/tags/v{version}' in steps and steps.index('reelforge autopilot --demo') < steps.index('upload-artifact')) and (not re.search('checkout|build --wheel', str(
      publish['steps'])) and 'sha256sum --check' in str(publish['steps'])) and ('secrets.' not in str(d) and 'password' not in str(d))
def test_low_memory_job_runs_in_3_gb_both_ways():
    _, _, jobs = workflow('ci.yml')
    _ = ((job := jobs['docker-lowmem']), (text := str(job['steps'])))
    assert (job['strategy']['matrix']['profile'] == ['auto', 'low'] and 0 < job['timeout-minutes'] <= 60) and ('--memory=3g --memory-swap=3g' in text and '--cgroup' in text and (
      'fonts-noto-cjk' in text)) and ('fonts-noto' not in (ROOT / 'Dockerfile').read_text(encoding='utf-8'))
    script = (ROOT / 'tools/lowmem_check.py').read_text(encoding='utf-8')
    assert all(x in script for x in ('oom_kill', 'memory.peak', '"--ab"', '(1080, 1920, 1440)'))
def test_colab_notebook():
    nb = json.loads((ROOT / 'notebooks/reelforge_colab.ipynb').read_text(encoding='utf-8'))
    assert nb['nbformat'] == 4 and nb['nbformat_minor'] >= 5 and (nb['metadata']['kernelspec']['name'] == 'python3')
    ids = [c['id'] for c in nb['cells']]
    assert len(set(ids)) == len(ids) and all(re.fullmatch('[a-zA-Z0-9_-]{1,64}', i) for i in ids)
    code = []
    for c in nb['cells']:
        assert c['cell_type'] in ('code', 'markdown') and isinstance(c['metadata'], dict)
        if c['cell_type'] == 'code':
            assert c['outputs'] == [] and c['execution_count'] is None
            _ = (code.append(''.join(c['source'])), ast.parse('\n'.join(x for x in code[-1].splitlines() if not x.startswith(('!', '%')))))
    text = '\n'.join(code)
    assert 'reelforge[ffmpeg] @ git+https://github.com/always7895/reelforge@' in text and text.index('reelforge doctor') < text.index('reelforge autopilot --demo') < text.index(
      'Video(') and (not re.search('kokoro|token|api_key|drive\\.mount', text, re.I))
@pytest.mark.parametrize('name', GIFS)
def test_showcase_gif(name):
    path = ROOT / 'docs/assets' / f'{name}.gif'
    assert 50000 < path.stat().st_size <= 1200000
    with Image.open(path) as im:
        assert im.format == 'GIF' and im.is_animated and (im.n_frames >= 12) and (im.info['loop'] == 0)
        _ = ((first := im.convert('RGB').tobytes()), im.seek(im.n_frames // 2))
        assert im.convert('RGB').tobytes() != first
    for readme in ('README.md', 'README.zh-TW.md'):
        assert f'](docs/assets/{name}.gif)' in (ROOT / readme).read_text(encoding='utf-8')
def test_only_the_showcase_is_in_assets():
    want = [f'{n}.gif' for n in GIFS] + [f'hero_{n}.report.json' for n in HERO] + ['gates_off_vs_on.png', 'styles_showcase.png']
    assert sorted(p.name for p in (ROOT / 'docs/assets').iterdir()) == sorted(want)
    showcase = ROOT / 'docs/assets/styles_showcase.png'
    assert 10000 < showcase.stat().st_size < 450 * 1024
    with Image.open(showcase) as im:
        assert im.format == 'PNG' and im.width > 400 and (im.height > 300)
@pytest.mark.parametrize('name', HERO)
def test_the_films_of_the_front_page_passed_every_gate(name):
    r = json.loads((ROOT / f'docs/assets/hero_{name}.report.json').read_text(encoding='utf-8'))
    assert r['status'] == 'HOLD' and [s['status'] for s in r['stages']] == ['PASS'] * 9 + ['HOLD']
    film = r['stages'][7]['films']['A']
    assert (film['fails'] == [] and film['technical']['frames'] == 144 and (film['technical']['flash']['most_in_one_second'] <= 3) and (film['opening']['black'] == [])) and min(
      v for v in film['structure']['contrast'].values() if v is not None) >= 4.5
    for readme in ('README.md', 'README.zh-TW.md'):
        text = (ROOT / readme).read_text(encoding='utf-8')
        assert f'reelforge autopilot examples/templates/{name}/brief.json' in text[:text.index('## ')] and '](docs/assets/gates_off_vs_on.png)' in text
