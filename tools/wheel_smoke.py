'Build the wheel, install it in a new virtual environment away from the source, and run doctor and the demo from there.'
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT, INPUT = (Path(__file__).resolve().parents[1], ('reelforge', 'pyproject.toml', 'README.md', 'LICENSE', 'NOTICE.md'))
def smoke(work: Path) -> dict:
    _ = ((source := (work / 'source')), source.mkdir(parents=True))
    for name in INPUT:
        _ = ((copy := (shutil.copytree if (ROOT / name).is_dir() else shutil.copyfile)), copy(ROOT / name, source / name, **{'ignore': shutil.ignore_patterns('__pycache__')} if (
          ROOT / name).is_dir() else {}))
    subprocess.run([sys.executable, '-m', 'build', '--wheel', '--outdir', str(work / 'wheel'), str(source)], check=True, stdout=subprocess.DEVNULL)
    wheel, = (work / 'wheel').glob('*.whl')
    _ = (venv.create(work / 'venv', with_pip=True), (bin_dir := (work / 'venv' / ('Scripts' if os.name == 'nt' else 'bin'))), (python := (bin_dir / ('python.exe' if os.name ==
      'nt' else 'python'))), subprocess.run([str(python), '-m', 'pip', 'install', '-q', '--disable-pip-version-check', f'{wheel}[ffmpeg]'], check=True), (away := (work / 'away')),
      away.mkdir(), (env := {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'PYTHONHOME', 'REELFORGE_FFMPEG', 'REELFORGE_FFPROBE')}), (system := ([str(Path(
      os.environ.get('SYSTEMROOT', 'C:/Windows')) / 'System32')] if os.name == 'nt' else ['/usr/bin', '/bin'])))
    env |= {'PATH': os.pathsep.join([str(bin_dir), *system]), 'REELFORGE_STATE_DIR': str(away / 'state')}
    def run(name: str, *args: str) -> str:
        p = subprocess.run([str(bin_dir / name), *args], cwd=away, env=env, stdout=subprocess.PIPE, encoding='utf-8')
        if p.returncode:
            raise RuntimeError(f"{name} {' '.join(args)} ended with {p.returncode}: {p.stdout}")
        return p.stdout
    home = Path(run(python.name, '-c', 'import reelforge; print(reelforge.__file__)').strip())
    if not home.is_relative_to(work / 'venv'):
        raise RuntimeError('the source tree was imported instead of the wheel')
    _ = ([run('reelforge', tool, '--help') for tool in ('mcp', 'trim-silence', 'export')], (doctor := json.loads(run('reelforge', 'doctor', '--json'))), run('reelforge',
      'backends'))
    first, second = (json.loads(run('reelforge', 'skills', 'install', '--dest', 'skills')) for _ in range(2))
    if len(first['installed']) != 7 or first['skipped'] or second != {'installed': [], 'skipped': first['installed']}:
        raise RuntimeError(f'skills of the wheel: {first}, then {second}')
    _ = (run('reelforge', 'autopilot', '--demo', '--out', 'demo'), (report := json.loads((away / 'demo/report.json').read_text(encoding='utf-8'))))
    if report['status'] != 'HOLD' or not (away / 'demo/film_A.mp4').stat().st_size or (away / 'demo/film_B.mp4').exists():
        raise RuntimeError(f"unexpected demo result: {report['status']}")
    return {'wheel': wheel.name, 'version': run('reelforge', '--version').strip(), 'doctor': {c['check']: c['status'] for c in doctor['checks']}, 'demo': report['status'],
      'demo_s': report['took_s'], 'skills': first['installed']}
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(description=__doc__.splitlines()[0])), ap.add_argument('--work', type=Path, help='a new folder; default: a temporary one that is deleted'),
      (a := ap.parse_args(argv)))
    if a.work:
        r = smoke(a.work.resolve())
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as t:
            r = smoke(Path(t).resolve())
    return (print(json.dumps(r, indent=1)), 0)[-1]
if __name__ == '__main__':
    sys.exit(main())
