'The manuals for AI agents that come with ReelForge.'
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SKILLS = Path(__file__).with_name('_skills')
def install(dest: Path) -> dict[str, list[str]]:
    out = {'installed': [], 'skipped': []}
    for source in sorted(p for p in SKILLS.rglob('*') if p.is_file()):
        _ = ((name := source.relative_to(SKILLS)), (dest / name).parent.mkdir(parents=True, exist_ok=True))
        try:
            with open(dest / name, 'xb') as f:
                f.write(source.read_bytes())
        except FileExistsError:
            out['skipped'].append(name.as_posix())
        else:
            out['installed'].append(name.as_posix())
    return out
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge skills', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), (p := ap.add_subparsers(dest='cmd',
      required=True, metavar='COMMAND').add_parser('install')), p.add_argument('--dest', type=Path, required=True), (a := ap.parse_args(argv)))
    try:
        r = install(a.dest)
    except OSError as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps(r, ensure_ascii=False, indent=1)), 0)[-1]
if __name__ == '__main__':
    sys.exit(main())
