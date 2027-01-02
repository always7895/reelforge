import socket

import pytest

import reelforge


def online() -> bool:
    try:
        return (socket.create_connection(('pypi.org', 443), timeout=5).close(), True)[-1]
    except OSError:
        return False
@pytest.mark.skipif(not online(), reason='needs PyPI for the dependencies')
def test_the_wheel_works_in_a_clean_environment(tmp_path):
    pytest.importorskip('build')
    from wheel_smoke import smoke
    r = smoke(tmp_path / 'w')
    assert (r['wheel'] == f'reelforge-{reelforge.__version__}-py3-none-any.whl' and r['version'] == reelforge.__version__ and (r['demo'] == 'HOLD') and (len(r['skills']) == 7)
      ) and r['doctor']['package name'] == r['doctor']['opencv'] == r['doctor']['ffmpeg'] == 'ok'
