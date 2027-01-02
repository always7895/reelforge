'Read what the platforms measured, and compare version A with version B.'
from __future__ import annotations

import argparse
import csv
import importlib as _importlib
import io
import json
import math
import re
import sys
from collections.abc import Iterable
from pathlib import Path

from pydantic import Field

from reelforge.backends.base import Strict
from reelforge.media import atomic_write_json

MIN_VIEWS, ALPHA = (1000, 0.05)
COLUMNS = {'id': ('content', 'video', 'videoid', 'postid', '內容', '影片id'), 'title': ('videotitle', 'title', 'description', '影片標題', '標題'), 'variant': ('variant', '版本'),
  'duration_s': ('duration', 'durationsec', 'durationseconds', 'videoduration', '時長', '影片長度'), 'views': ('views', 'videoviews', 'totalviews', 'plays', '觀看次數'),
  'impressions': ('impressions', 'videothumbnailimpressions', '曝光次數'), 'ctr': ('impressionsclickthroughrate', 'videothumbnailimpressionsclickrate', 'clickthroughrate',
  '曝光點閱率'), 'average_view_s': ('averageviewduration', 'averagewatchtime', 'averagesecondsviewed', '平均觀看時長', '平均觀看時間'), 'average_viewed': (
  'averagepercentageviewed', 'averageviewpercentage', '平均觀看百分比', '平均觀看比例'), 'completion': ('watchedfullvideo', 'completionrate', 'fullvideowatchedrate',
  '看完整部影片', '完播率'), 'retention_3s': ('3secondretention', 'retentionat3s', '3sretention', '3秒留存率', '3秒留存'), 'views_3s': ('3secondvideoviews', '3secondviews',
  '3秒觀看次數'), 'likes': ('likes', '喜歡次數', '按讚數'), 'comments': ('comments', 'commentsadded', '留言數'), 'shares': ('shares', '分享次數')}
FIELD, SHARES, COUNTS = ({name: field for field, names in COLUMNS.items() for name in names}, ('ctr', 'average_viewed', 'completion', 'retention_3s'), ('views', 'impressions',
  'views_3s', 'likes', 'comments', 'shares'))
class Video(Strict):
    id: str = ''
    title: str = ''
    variant: str = ''
    source: str
    duration_s: float | None = Field(default=None, gt=0)
    views: int | None = Field(default=None, ge=0)
    impressions: int | None = Field(default=None, ge=0)
    ctr: float | None = Field(default=None, ge=0)
    average_view_s: float | None = Field(default=None, ge=0)
    average_viewed: float | None = Field(default=None, ge=0)
    completion: float | None = Field(default=None, ge=0, le=1)
    retention_3s: float | None = Field(default=None, ge=0)
    views_3s: int | None = Field(default=None, ge=0)
    likes: int | None = Field(default=None, ge=0)
    comments: int | None = Field(default=None, ge=0)
    shares: int | None = Field(default=None, ge=0)
def _key(name: str) -> str:
    return re.sub('\\([^()]*\\)|（[^（）]*）|[\\W_]+', '', name.casefold())
def number(text) -> float | None:
    if isinstance(text, (int, float)) and (not isinstance(text, bool)):
        return float(text)
    s = str(text or '').strip().replace('\xa0', '').replace(' ', '').removesuffix('%')
    if s in ('', '-', '--', '—', 'N/A', 'n/a', 'null'):
        return None
    if re.fullmatch('\\d+(:[0-5]?\\d){1,2}(\\.\\d+)?', s):
        return float(sum((float(x) * 60 ** i for i, x in enumerate(reversed(s.split(':'))))))
    s = s.replace(',', '') if re.fullmatch('\\d{1,3}(,\\d{3})+(\\.\\d+)?', s) else s.replace(',', '.') if re.fullmatch('\\d+,\\d+', s) else s
    try:
        value = float(s)
    except ValueError:
        value = math.nan
    if not math.isfinite(value):
        raise ValueError(f'cannot read the number {text!r}')
    return value
def _share(cell, percent: bool) -> float | None:
    return ((v := number(cell)), None if v is None else v / 100 if percent or '%' in str(cell) or v > 1 else v)[-1]
def _video(cells: dict[str, tuple[object, bool]], source: str) -> Video | None:
    data = {'source': source}
    for field, (cell, percent) in cells.items():
        if field in ('id', 'title', 'variant'):
            data[field] = str(cell or '').strip()
        elif field in SHARES:
            data[field] = _share(cell, percent)
        else:
            _ = ((v := number(cell)), data.__setitem__(field, v if v is None or field not in COUNTS else round(v)))
    if data.get('id', '').casefold() in ('total', '總計', '合計') or not (data.get('id') or data.get('title') or data.get('variant')):
        return None
    if not data.get('duration_s'):
        data['duration_s'] = None
    if data.get('retention_3s') is None and data.get('views') and (data.get('views_3s') is not None):
        data['retention_3s'] = data['views_3s'] / data['views']
    if data.get('average_viewed') is None and data.get('average_view_s') is not None and data['duration_s']:
        data['average_viewed'] = data['average_view_s'] / data['duration_s']
    return Video(**data)
def read_csv(path: Path) -> tuple[list[Video], list[str]]:
    _ = ((raw := path.read_bytes()), (text := raw.decode('utf-16' if raw[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig')), (head := text.lstrip().split('\n', 1)[0]), (
      rows := csv.DictReader(io.StringIO(text.lstrip()), delimiter=max(',;\t', key=head.count), restval='')), (names := [n for n in rows.fieldnames or () if n]), (fields := {}))
    for n in names:
        if (f := FIELD.get(_key(n))) and f not in fields.values():
            fields[n] = f
    if not {'id', 'title', 'variant'} & set(fields.values()) or not {*SHARES, *COUNTS, 'average_view_s'} & set(fields.values()):
        raise ValueError(f'{path.name}' + ': needs a column that names the video and one with numbers; found ' + f"{', '.join(names)}")
    out = []
    for n, r in enumerate(rows, 2):
        try:
            _ = out.append(v) if (v := _video({f: (r[c], '%' in c) for c, f in fields.items()}, path.name)) else None
        except ValueError as e:
            raise ValueError(f'{path.name} line {n}: {e}') from None
    return (out, [n for n in names if n not in fields])
def read_youtube(path: Path, durations: dict[str, float]) -> tuple[list[Video], list[str]]:
    d = json.loads(path.read_text(encoding='utf-8-sig'))
    try:
        names, rows = ([h['name'] for h in d['columnHeaders']], d.get('rows') or [])
        table = [dict(zip(names, r, strict=True)) for r in rows]
    except (KeyError, TypeError, ValueError):
        raise ValueError(f'{path.name}' + ' is not a report of the YouTube Analytics API: columnHeaders and rows are missing or do not fit') from None
    if {'elapsedVideoTimeRatio', 'audienceWatchRatio'} <= set(names):
        seconds = durations.get(path.stem)
        if not seconds:
            raise ValueError(f'{path.name} is a retention curve; add --duration {path.stem}=SECONDS')
        curve, (at, value) = (sorted((float(r['elapsedVideoTimeRatio']), float(r['audienceWatchRatio'])) for r in table), (3 / seconds, None))
        for (x0, y0), (x1, y1) in zip(curve, curve[1:]):
            if x0 <= at <= x1 and x1 > x0:
                value = y0 + (y1 - y0) * (at - x0) / (x1 - x0)
                break
        return ([Video(id=path.stem, source=path.name, duration_s=seconds, retention_3s=value)], [])
    fields = {n: f for n in names if (f := FIELD.get(_key(n)))}
    if 'id' not in fields.values():
        raise ValueError(f'{path.name}: needs the dimension video, or elapsedVideoTimeRatio with audienceWatchRatio')
    return ((videos := [_video({f: (r[n], n == 'averageViewPercentage') for n, f in fields.items()}, path.name) for r in table]), ([v for v in videos if v], [n for n in names if
      n not in fields]))[-1]
def merge(videos: Iterable[Video]) -> list[Video]:
    out = {}
    for v in videos:
        key = v.id or f'{v.source}:{v.title}:{v.variant}'
        if key not in out:
            out[key] = v
            continue
        a, b = (out[key].model_dump(), v.model_dump())
        if (bad := [k for k in a if k != 'source' and a[k] not in (None, '') and (b[k] not in (None, '')) and (a[k] != b[k])]):
            raise ValueError(f"{key} appears twice with different {', '.join(bad)}; give one export per video and period")
        out[key] = Video(**{k: b[k] if a[k] in (None, '') else a[k] for k in a} | {'source': a['source'] if a['source'] == b['source'] else f"{a['source']}, {b['source']}"})
    return list(out.values())
def average(videos: list[Video], field: str) -> dict:
    return ((rows := [(v.views, getattr(v, field)) for v in videos if v.views and getattr(v, field) is not None]), (n := sum((w for w, _ in rows))), {'value': round(sum((w * x for
      w, x in rows)) / n, 5) if n else None, 'videos': len(rows), 'views': n})[-1]
def two_shares(a: float, n: int, b: float, m: int) -> float:
    return ((p := ((a * n + b * m) / (n + m))), (se := math.sqrt(p * (1 - p) * (1 / n + 1 / m))), math.erfc(abs(a - b) / se / math.sqrt(2)) if se else 1.0)[-1]
def compare(videos: list[Video], min_views: int=MIN_VIEWS) -> dict | None:
    groups = {k: [v for v in videos if v.variant == k] for k in 'AB'}
    if not all(groups.values()):
        return None
    _ = ((out := {'videos': {k: len(g) for k, g in groups.items()}, 'views': {k: sum((v.views or 0 for v in g)) for k, g in groups.items()}, 'metrics': {}, 'warnings': []}), (
      tests := [f for f in ('retention_3s', 'completion') if all(average(g, f)['views'] for g in groups.values())]))
    for f in ('retention_3s', 'average_viewed', 'completion'):
        a, b = (average(g, f) for g in groups.values())
        row = {'A': a, 'B': b, 'difference': None, 'p': None, 'verdict': 'NO_DATA'}
        if a['views'] and b['views']:
            row['difference'] = round(b['value'] - a['value'], 5)
            if min(a['views'], b['views']) < min_views:
                row['verdict'] = 'INSUFFICIENT_SAMPLE'
            elif f not in tests or max(a['value'], b['value']) > 1:
                row['verdict'] = 'NOT_TESTABLE'
            else:
                p = two_shares(a['value'], a['views'], b['value'], b['views'])
                row |= {'p': float(f'{p:.3g}'), 'verdict': 'DIFFERENT' if p < ALPHA / len(tests) else 'NO_DIFFERENCE_FOUND'}
        out['metrics'][f] = row
    return (out['warnings'].append(f"INSUFFICIENT SAMPLE: A has {out['views']['A']} views, B " + f"{out['views']['B']}. Below {min_views}" +
      ' each a difference can easily be chance; do not name a winner') if min(out['views'].values()) < min_views else None, out['warnings'].append(
      'Not a controlled experiment: the platform chose the viewers of A and B, and time, ti' 'tle and cover may differ too. The test treats every view as a different person, so p'
      ' is lower than it should be.'), out)[-1]
def summarize(files: Iterable, *, variants: dict[str, str] | None=None, durations: dict[str, float] | None=None, min_views: int=MIN_VIEWS) -> dict:
    videos, unused = ([], {})
    for path in map(Path, files):
        got, rest = read_youtube(path, durations or {}) if path.suffix.lower() == '.json' else read_csv(path)
        videos += got
        if rest:
            unused[path.name] = rest
    videos = merge(videos)
    if not videos:
        raise ValueError('no video in these files')
    for k, text in (variants or {}).items():
        if k not in ('A', 'B'):
            raise ValueError('a variant is A or B')
        hits = [i for i, v in enumerate(videos) if v.id == text] or [i for i, v in enumerate(videos) if text and text.casefold() in v.title.casefold()]
        if not hits:
            raise ValueError(f'variant {k}: no video has the id or title {text!r}')
        for i in hits:
            if videos[i].variant not in ('', k):
                raise ValueError(f'{videos[i].title or videos[i].id!r} would belong to A and to B')
            videos[i] = videos[i].model_copy(update={'variant': k})
    _ = ((views := sum((v.views or 0 for v in videos))), (warnings := ([] if views >= min_views else [f'INSUFFICIENT SAMPLE: {views} views in total, below {min_views}' +
      '. These averages can change a lot'])), (totals := {f: average(videos, f) for f in ('retention_3s', 'average_viewed', 'completion')}))
    warnings += [f'{f}: no file has this number together with views, so it is null and not estimated' for f, x in totals.items() if x['value'] is None]
    return {'videos': [v.model_dump() for v in videos], 'totals': {'videos': len(videos), 'views': views, **totals}, 'ab': compare(videos, min_views), 'unused_columns': unused,
      'warnings': warnings, 'note': 'Measured by the platforms, copied from your files. retention_3s: viewers still there'
      ' after 3 s. average_viewed: average part of the film that was watched. completion: v' 'iewers who reached the end. Past results do not promise future views.'}
def main(argv=None) -> int:
    _ = ((ap := argparse.ArgumentParser(prog='reelforge analytics', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)), ap.add_argument('files',
      type=Path, nargs='+'), ap.add_argument('--out', type=Path, default=Path('.'), help='folder for analytics_summary.json'), ap.add_argument('--variant', action='append',
      default=[], metavar='A=ID', help='which video is A and which is B'), ap.add_argument('--duration', action='append', default=[], metavar='NAME=SECONDS'), ap.add_argument(
      '--min-views', type=int, default=MIN_VIEWS, help='views per variant below which nothing is concluded'), (a := ap.parse_args(argv)))
    try:
        if any('=' not in x for x in (*a.variant, *a.duration)):
            raise ValueError('--variant and --duration need NAME=VALUE')
        _ = ((variants := dict((x.split('=', 1) for x in a.variant))), (r := summarize(a.files, variants=variants, durations={k: float(v) for k, v in (x.rsplit('=', 1) for x in
          a.duration)}, min_views=a.min_views)), a.out.mkdir(parents=True, exist_ok=True), atomic_write_json(a.out / 'analytics_summary.json', r))
    except (ValueError, OSError) as e:
        return (print(f'error: {e}', file=sys.stderr), 1)[-1]
    return (print(json.dumps({k: r[k] for k in ('totals', 'ab', 'warnings')}, ensure_ascii=False, indent=1)), 0)[-1]
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
