import io
import json
import subprocess
import tarfile
import zipfile

import privacy_scan as ps
import pytest
from conftest import ROOT

SECRETS = {'github-token': ['gho' + '_abcdEFGH1234', 'github' + '_pat_11ABCDEFG0'], 'openai-style-key': ['sk' + '-proj-abcdefgh12345678'], 'google-api-key': ['AI' +
    'zaSyA1234567890abcdef'], 'huggingface-token': ['hf' + '_abcdefghijklmnopqrst'], 'aws-key': ['AK' + 'IAABCDEFGHIJKLMNOP'], 'private-key': ['-----BEGIN RSA ' +
        'PRIVATE KEY-----'], 'windows-user-path': ['C:' + '\\Users\\someone\\x', 'c:' + '/users/someone', 'C:' + '\\\\Users\\\\someone'], 'windows-project-path': ['D:' +
            '\\AI_' + 'Projects\\x'], 'git-bash-path': ['/d/AI_' + 'Projects/x', '/c/' + 'Users/x'], 'unix-home-path': ['/ho' + 'me/someone/x'], 'private-endpoint': [
                'https://abc-8188.proxy.' + 'runpod.net', 'https://a-b-c.trycloud' + 'flare.com'], 'private-address': ['192.' + '168.1.20'], 'email': ['someone' +
                    '@mail-host.com', '+some.one' + '@mail-host.com'], 'bearer-token': ['Authorization: Bear' + 'er abcdefghijklmnop']}
@pytest.mark.parametrize('rule, text', [(r, t) for r, ts in SECRETS.items() for t in ts])
def test_each_pattern_fires_and_is_masked(rule, text):
    hits = ps.scan_text(f"line one\nvalue = '{text}'\n")
    assert (2, rule) in {(line, r) for line, r, _ in hits}
    assert all((len(m) <= 7 for *_, m in hits))
@pytest.mark.parametrize('text', ['task-based-scheduling', 'risk-free-evaluation', 'user@example.com', 'a@b.invalid', '@remotion/three@4.0.549', '+@pytest.mark.skip',
    '/content/drive', 'C:/Windows/Fonts', 'https://github.com/users/x', '127.0.0.1', 'version 10.0.0', 'https://example.com/home/page'])
def test_ordinary_text_passes(text):
    assert ps.scan_text(text) == []
def test_blocked_names_match_across_width_case_and_escapes():
    terms = frozenset({'示例客戶', 'acme9'})
    for text in ('x示例客戶x', 'ACME9', 'ａｃｍｅ９', json.dumps('示例客戶'), json.dumps(json.dumps('示例客戶'))):
        assert [r for _, r, _ in ps.scan_text(text, terms)] == ['blocked-name'], text
    assert ps.scan_text('示例 客人 acme8', terms) == []
def test_public_scanner_names_nobody():
    assert not hasattr(ps, 'DENY') and 'sha256' not in (ROOT / 'tools/privacy_scan.py').read_text(encoding='utf-8')
def git(root, *a):
    subprocess.run(['git', '-C', str(root), '-c', 'user.name=t', '-c', 'user.email=t@example.com', *a], check=True, capture_output=True)
def test_scan_covers_names_utf16_history_and_local_terms(tmp_path, monkeypatch):
    git(tmp_path, 'init', '-q')
    (tmp_path / 'ok.txt').write_text('clean', encoding='utf-8')
    assert ps.scan_repo(tmp_path) == (1, []) and ps.main([str(tmp_path)]) == 0
    (tmp_path / 'u16.txt').write_text(SECRETS['github-token'][0], encoding='utf-16')
    assert ps.main([str(tmp_path)]) == 1
    (tmp_path / 'u16.txt').unlink()
    (tmp_path / '.gitignore').write_text('.privacy_terms.local\n', encoding='utf-8')
    (tmp_path / '.privacy_terms.local').write_text('祕密專案\n', encoding='utf-8')
    (tmp_path / '祕密專案.txt').write_text('x', encoding='utf-8')
    assert ps.scan_repo(tmp_path)[1] == ['祕密專案.txt: blocked-name in file name']
    (tmp_path / '祕密專案.txt').unlink()
    (tmp_path / 'leak.txt').write_text(SECRETS['google-api-key'][0], encoding='utf-8')
    git(tmp_path, 'add', 'ok.txt', 'leak.txt')
    git(tmp_path, 'commit', '-qm', 'one')
    git(tmp_path, 'rm', '-q', 'leak.txt')
    git(tmp_path, 'commit', '-qm', 'two')
    assert [x.split(' ')[:3] for x in ps.scan_repo(tmp_path)[1]] == [['git', 'history:', 'google-api-key']]
    monkeypatch.setattr(ps, 'git', lambda *a: None)
    with pytest.raises(RuntimeError):
        ps.scan_repo(tmp_path)
def test_empty_root_is_not_a_pass(tmp_path):
    assert ps.main([str(tmp_path)]) == 1
def test_this_repository_is_clean():
    n, found = ps.scan_repo(ROOT)
    assert found == [] and n > 30
@pytest.mark.parametrize('kind', ['zip', 'tar.gz'])
def test_scan_reads_inside_release_archives(tmp_path, kind):
    git(tmp_path, 'init', '-q')
    (tmp_path / 'ok.txt').write_text('clean', encoding='utf-8')
    dist = tmp_path / 'dist'
    dist.mkdir()
    def pack(files):
        out = dist / f'r.{kind}'
        if kind == 'zip':
            with zipfile.ZipFile(out, 'w', zipfile.ZIP_DEFLATED) as z:
                for name, text in files.items():
                    z.writestr(name, text)
        else:
            with tarfile.open(out, 'w:gz') as t:
                for name, text in files.items():
                    info = tarfile.TarInfo(name)
                    info.size = len(text.encode())
                    t.addfile(info, io.BytesIO(text.encode()))
        return ps.scan_repo(tmp_path)[1]
    assert pack({'r/ok.txt': 'clean'}) == []
    assert any('huggingface-token' in x for x in pack({'r/a.txt': SECRETS['huggingface-token'][0]}))
    for name in ('r/.git/config', 'r/__pycache__/a.pyc', 'r/.cache/x', 'r/.env.local', 'r/.privacy_terms.local'):
        assert any('does not belong' in x for x in pack({name: 'x'})), name
    assert any('empty archive' in x for x in pack({}))
def test_terms_file_outside_the_repository_and_commit_messages(tmp_path):
    repo, terms = (tmp_path / 'repo', tmp_path / 'terms.txt')
    repo.mkdir()
    terms.write_text('祕密專案\n', encoding='utf-8')
    git(repo, 'init', '-q')
    (repo / 'ok.txt').write_text('clean', encoding='utf-8')
    git(repo, 'add', '.')
    git(repo, 'commit', '-qm', '為祕密專案修正')
    assert ps.main([str(repo)]) == 0 and ps.main([str(repo), '--terms', str(terms)]) == 1
    with pytest.raises(FileNotFoundError):
        ps.scan_repo(repo, tmp_path / 'typo.txt')
