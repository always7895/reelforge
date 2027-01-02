from __future__ import annotations

import http.client
import importlib as _importlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Literal

from pydantic import Field, TypeAdapter, ValidationError, model_validator

from reelforge import __version__, plugins
from reelforge.backends.base import BackendError, SourceRef, Strict
from reelforge.media import atomic_write_json, probe, sha256_file, sha256_json
from reelforge.net_guard import NoRedirect as _NoRedirect
from reelforge.net_guard import SafeHTTPHandler, SafeHTTPSHandler
from reelforge.publish.receipts import state_dir
from reelforge.schema.provenance import reported


class SourceError(BackendError):
    pass
class Download(Strict):
    path: Path
    source_url: str = ''
    creator: str = ''
    license_id: str = ''
    license_url: str = ''
    attribution: str = ''
    caveat: str = ''
    commercial_use: Literal['allowed', 'forbidden', 'unknown'] = 'unknown'
class MediaSource(ABC):
    name: str
    @abstractmethod
    def fetch(self, ref: str, folder: Path) -> Download:
        pass
SOURCES: dict[str, type[MediaSource]] = {}
class Fetch(Strict):
    plugin: str
    ref: str = Field(min_length=1, max_length=2000, pattern='^[^-\\s\\x00-\\x1f\\x7f][^\\x00-\\x1f\\x7f]*$')
    in_s: float = Field(default=0, ge=0, allow_inf_nan=False)
    @model_validator(mode='after')
    def _known(self):
        plugins.load()
        if self.plugin not in SOURCES:
            raise ValueError(f"unknown source plugin {self.plugin}; installed: {', '.join(SOURCES) or 'none'}")
        return self
def _base_fetch(want: Fetch) -> Clip:
    _ = ((folder := (state_dir() / 'sources' / want.plugin / sha256_json(want.ref)[:32])), (mark := (folder / 'source.json')), (got := _kept(mark)))
    if not got:
        folder.mkdir(parents=True, exist_ok=True)
        try:
            got = SOURCES[want.plugin]().fetch(want.ref, folder)
        except BackendError as e:
            raise SourceError(f'{want.plugin}: {e}') from e
        except (Exception, SystemExit) as e:
            raise SourceError(f'{want.plugin}: failed with {type(e).__name__}') from e
        if not isinstance(got, Download):
            raise SourceError(f'{want.plugin}: did not return a Download')
        path = got.path.resolve()
        if not path.is_file() or not path.is_relative_to(folder.resolve()):
            raise SourceError(f'{want.plugin}: did not put the clip into its folder')
        try:
            probe(path)
        except (RuntimeError, ValueError):
            raise SourceError(f'{want.plugin}: the clip cannot be decoded') from None
        _ = ((got := got.model_copy(update={'path': path})), atomic_write_json(mark, {'sha256': sha256_file(path), 'download': got.model_dump(mode='json')}))
    return ((claim := (f'The plugin {want.plugin}' + ' reported commercial use "allowed". That is not a declaration, so it counts as unknown.' if got.commercial_use ==
      'allowed' else '')), (rights := (got.model_dump(include={'source_url', 'creator', 'license_id', 'license_url', 'attribution'}) | {'commercial_use': reported(
      got.commercial_use)})), Clip(source=SourceRef(path=got.path, in_s=want.in_s), provider=want.plugin, rights=rights, caveat=' '.join(x for x in (got.caveat, claim) if x)))[-
      1]
def _kept(mark: Path) -> Download | None:
    try:
        return ((d := json.loads(mark.read_text(encoding='utf-8'))), (got := Download.model_validate(d['download'])), got if sha256_file(got.path) == d['sha256'] else None)[-1]
    except (OSError, ValueError, KeyError, TypeError, ValidationError):
        return None
KEYS, HOSTS, RIGHTS, CAVEAT = ({'pexels': 'PEXELS_API_KEY', 'pixabay': 'PIXABAY_API_KEY'}, {'pexels': ('api.pexels.com', 'videos.pexels.com'), 'pixabay': ('pixabay.com',
  'cdn.pixabay.com')}, {'pexels': {'license_id': 'Pexels License', 'license_url': 'https://www.pexels.com/license/', 'commercial_use': 'allowed'}, 'pixabay': {'license_id':
  'Pixabay Content License', 'license_url': 'https://pixabay.com/service/license-summary/', 'commercial_use': 'allowed'}},
  'The licence covers the footage only. Recognizable people, brands, artworks and priva' 'te property are not cleared; do not suggest that they endorse anything, and do not p'
  'ass the clip on unchanged.')
TRIES, MAX_WAIT_S, MAX_BYTES = (4, 60, 512 * 1024 ** 2)
_open = urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open
class StockError(BackendError):
    pass
class File(Strict):
    url: str
    width: int
    height: int
class Found(Strict):
    provider: str
    page: str
    creator: str
    seconds: float
    files: tuple[File, ...]
class Clip(Strict):
    source: SourceRef
    provider: str
    rights: dict[str, str]
    caveat: str = CAVEAT
def available() -> list[str]:
    return [name for name, env in KEYS.items() if os.environ.get(env)]
def _allowed(provider: str, url: str) -> bool:
    return ((u := urllib.parse.urlsplit(url)), u.scheme == 'https' and u.hostname in HOSTS[provider])[-1]
def _get(provider: str, url: str, headers: dict[str, str], use: Callable, sleep: Callable[[float], None]):
    if not _allowed(provider, url):
        raise StockError(f'{provider}: refused to contact another host')
    why = ''
    for i in range(TRIES):
        wait = 2.0 ** i
        try:
            with _open(urllib.request.Request(url, headers={'User-Agent': f'reelforge/{__version__}', **headers}), timeout=60) as r:
                return use(r)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise StockError(f'{provider}: HTTP {e.code}, check {KEYS[provider]}') from None
            if e.code != 429 and e.code < 500:
                raise StockError(f'{provider}: HTTP {e.code}') from None
            why, asked = (f'HTTP {e.code}', e.headers.get('Retry-After', '') if e.headers else '')
            if asked.isdigit():
                wait = max(wait, int(asked))
        except (OSError, http.client.HTTPException) as e:
            why = f'connection failed ({type(e).__name__})'
        if wait > MAX_WAIT_S:
            raise StockError(f'{provider}: {why}, asks to wait {wait:.0f} s; try again later')
        _ = sleep(wait) if i < TRIES - 1 else None
    raise StockError(f'{provider}: {why} after {TRIES} tries; try again later')
def _ask(provider: str, query: str, shape: str, sleep) -> list[Found]:
    key = os.environ[KEYS[provider]]
    if provider == 'pexels':
        url, headers = ('https://api.pexels.com/v1/videos/search?' + urllib.parse.urlencode({'query': query, 'orientation': shape, 'per_page': 80}), {'Authorization': key})
    else:
        url, headers = ('https://pixabay.com/api/videos/?' + urllib.parse.urlencode({'key': key, 'q': query, 'video_type': 'film', 'safesearch': 'true', 'per_page': 200}), {})
    try:
        got = _get(provider, url, headers, lambda r: json.loads(r.read()), sleep)
        if provider == 'pexels':
            return [Found(provider=provider, page=v['url'], creator=v['user']['name'], seconds=v['duration'], files=tuple(File(url=f['link'], width=f['width'], height=f['height']
              ) for f in v['video_files'] if f.get('file_type') == 'video/mp4' and f.get('width') and f.get('height'))) for v in got['videos']]
        return [Found(provider=provider, page=v['pageURL'], creator=v['user'], seconds=v['duration'], files=tuple(File(url=f['url'], width=f['width'], height=f['height']) for
          f in v['videos'].values() if f.get('url') and f.get('width') and f.get('height'))) for v in got['hits']]
    except (KeyError, TypeError, AttributeError, ValueError) as e:
        raise StockError(f'{provider}: unusable answer ({type(e).__name__})') from None
def search(provider: str, query: str, shape: str, folder: Path, sleep: Callable[[float], None]=time.sleep) -> list[Found]:
    f, kind = (folder / f'search-{sha256_json([1, provider, query.casefold(), shape])[:32]}.json', TypeAdapter(list[Found]))
    if f.is_file():
        try:
            return kind.validate_json(f.read_bytes())
        except ValidationError:
            pass
    if not os.environ.get(KEYS[provider]):
        return []
    found = _ask(provider, query, shape, sleep)
    if found:
        _ = (folder.mkdir(parents=True, exist_ok=True), atomic_write_json(f, [x.model_dump(mode='json') for x in found]))
    return found
def _pick(x: Found, width: int, height: int) -> File | None:
    return ((side := ((width > height) - (width < height))), (files := [f for f in x.files if _allowed(x.provider, f.url) and (not side or (f.width > f.height) - (f.width <
      f.height) == side)]), (full := [f for f in files if f.width >= width and f.height >= height]), (best := (min(full, key=lambda f: f.width * f.height) if full else max(files,
      key=lambda f: f.width * f.height, default=None))), best if best and best.width * 2 >= width and (best.height * 2 >= height) else None)[-1]
def _download(x: Found, file: File, folder: Path, sleep) -> Path:
    _ = ((out := (folder / f'{sha256_json(file.url)[:32]}.mp4')), (mark := out.with_suffix('.json')))
    try:
        if json.loads(mark.read_text(encoding='utf-8'))['sha256'] == sha256_file(out):
            return out
    except (OSError, ValueError, KeyError, TypeError):
        pass
    part = out.with_suffix(f'.{os.getpid()}.part')
    def save(r) -> None:
        size, want = (0, r.headers.get('Content-Length'))
        with open(part, 'wb') as f:
            while (data := r.read(1 << 20)):
                size += len(data)
                if size > MAX_BYTES:
                    raise StockError(f'{x.provider}: the clip is larger than {MAX_BYTES >> 20} MB')
                f.write(data)
        if want and size != int(want):
            raise http.client.IncompleteRead(b'', int(want) - size)
    try:
        _get(x.provider, file.url, {}, save, sleep)
        try:
            probe(part)
        except (RuntimeError, ValueError):
            raise StockError(f'{x.provider}: the clip cannot be decoded') from None
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    return (atomic_write_json(mark, {'sha256': sha256_file(out), 'page': x.page}), out)[-1]
def _stock_fetch(query: str, seconds: float, width: int=1080, height: int=1920, *, used: Collection[str]=(), folder: Path | None=None, sleep: Callable[[float], None]
  =time.sleep) -> Clip:
    (folder, shape), tried = ((folder or state_dir() / 'stock', 'portrait' if height > width else 'landscape' if width > height else 'square'), [])
    for provider in KEYS:
        try:
            found = search(provider, query, shape, folder, sleep)
            for x in found:
                if x.page not in used and x.seconds >= seconds + 1 and (file := _pick(x, width, height)):
                    return (
                        (path := _download(x, file, folder, sleep)),
                        Clip(
                            source=SourceRef(path=path),
                            provider=provider,
                            rights={**RIGHTS[provider], "source_url": x.page, "creator": x.creator, "attribution": f"Video by {x.creator} on {provider.capitalize()}"},
                        ),
                    )[-1]
            _ = tried.append(f'{provider}: no unused {shape} clip of {seconds + 1:g} s or more') if found or os.environ.get(KEYS[provider]) else None
        except StockError as e:
            tried.append(str(e))
    raise StockError(f'stock_query "{query}": ' + ('; '.join(tried) or f"set {' or '.join(KEYS.values())}"))
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
