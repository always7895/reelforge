from __future__ import annotations

import contextlib
import hashlib
import http.client
import json
import os
import re
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import AwareDatetime, Field, model_validator

from reelforge import plugins
from reelforge.backends.base import Quiet, Strict, Versioned
from reelforge.env import env_get
from reelforge.media import atomic_write_json, decode, is_draft, probe, sha256_file, write_image
from reelforge.net_guard import NoRedirect as _NoRedirect
from reelforge.net_guard import SafeHTTPHandler, SafeHTTPSHandler
from reelforge.schema.provenance import Provenance


class PublishError(RuntimeError):
    pass
class OutcomeUnknown(PublishError):
    pass
class LocalText(Strict):
    title: str | None = None
    description: str | None = None
    tags: tuple[str, ...] | None = None
class Chapter(Strict):
    at_s: float = Field(ge=0)
    text: str = Field(min_length=1)
class PostizChannel(Strict):
    id: str = Field(pattern='^[\\w-]{1,64}$')
    type: str = Field(pattern='^[a-z0-9-]{1,40}$')
    settings: dict[str, Any] = {}
class PostizTarget(Strict):
    channels: tuple[PostizChannel, ...] = Field(min_length=1)
    schedule_at: AwareDatetime | None = None
    @model_validator(mode='after')
    def _once(self):
        if len({c.id for c in self.channels}) != len(self.channels):
            raise ValueError('a channel is listed twice')
        return self
class Meta(Quiet):
    title: str = Field(min_length=1)
    description: str = ''
    tags: tuple[str, ...] = ()
    language: str = Field(default='en', pattern='^[A-Za-z]{2,3}(-[A-Za-z0-9]{2,8})*$')
    localizations: dict[str, LocalText] = {}
    overrides: dict[str, LocalText] = {}
    chapters: tuple[Chapter, ...] = ()
    cover_s: float = Field(default=0, ge=0)
    privacy: Literal['private', 'unlisted', 'public'] = 'private'
    mode: Literal['draft', 'direct'] = 'draft'
    made_with_ai: bool = True
    made_for_kids: bool = False
    paid_partnership: bool = False
    own_brand: bool = False
    postiz: PostizTarget | None = None
    cover_mode: Literal['fixed', 'smart'] = 'fixed'
    NEW: ClassVar[frozenset[str]] = frozenset({'postiz', 'cover_mode'})
    @model_validator(mode='after')
    def _known(self):
        from .platforms import all_platforms
        if (bad := (self.overrides.keys() - all_platforms().keys())):
            raise ValueError(f'overrides for unknown platforms {sorted(bad)}')
        return self
    def on(self, platform: str) -> Meta:
        return ((o := self.overrides.get(platform)), self.model_copy(update=o.model_dump(exclude_none=True)) if o else self)[-1]
    def hashtags(self) -> list[str]:
        return ['#' + x for t in self.tags if (x := re.sub('[\\W_]+', '', t))]
    def timestamps(self) -> str:
        return '\n'.join(f'{int(c.at_s) // 60:02d}:{int(c.at_s) % 60:02d} {c.text}' for c in self.chapters)
    def caption(self, *, title: bool=True, chapters: bool=False) -> str:
        return ((parts := [self.title if title else '', self.description, self.timestamps() if chapters else '', ' '.join(self.hashtags())]), '\n\n'.join(x for x in parts if x)
          )[-1]
class Row(Strict):
    check: str
    value: Any
    limit: str
    ok: bool
    level: Literal['error', 'warning'] = 'error'
class PublishResult(Strict):
    platform: str
    status: Literal['dry_run', 'package_only', 'blocked', 'processing', 'drafted', 'published', 'failed', 'unknown', 'already_sent']
    detail: str = ''
    post_id: str = ''
    remote_id: str = ''
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
def facts(video) -> dict:
    _ = ((video := Path(video)), (info := probe(video)))
    num, den = map(int, info['fps'].split('/'))
    return {**info, 'fps': num / den, 'duration_s': round(info['frames'] * den / num, 3), 'bytes': video.stat().st_size, 'container': video.suffix.lower().lstrip('.'), 'sha256':
      sha256_file(video), 'draft': is_draft(video)}
def https(method: str, url: str, headers: dict[str, str], body: bytes | None=None) -> tuple[int, dict[str, str], bytes]:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != 'https' and (not (parts.scheme == 'http' and parts.hostname in ('localhost', '127.0.0.1', '::1'))):
        raise PublishError('only https addresses are allowed')
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.build_opener(SafeHTTPHandler(), SafeHTTPSHandler(), _NoRedirect).open(request, timeout=300) as r:
            return (r.status, {k.lower(): v for k, v in r.headers.items()}, r.read())
    except urllib.error.HTTPError as e:
        text = e.read().decode('utf-8', 'replace')[:300]
        raise (OutcomeUnknown if e.code >= 500 else PublishError)(f'HTTP {e.code}: {text}') from None
    except (OSError, http.client.HTTPException) as e:
        raise OutcomeUnknown(f'connection failed: {e}') from None
_ASPECT_RATIOS: dict[str, float] = {'9:16': 9 / 16, '16:9': 16 / 9, '1:1': 1.0}
class SocialPublisher(ABC):
    name: str
    title: str
    env: tuple[str, ...] = ()
    aspects: tuple[str, ...] = ('9:16',)
    max_s: float = 60
    min_s: float = 1
    max_bytes: int = 512 * 1024 ** 2
    fps: tuple[float, float] = (23, 60)
    public_only = False
    in_all = True
    hosts: tuple[str, ...] = ()
    account_env = ''
    refresh = 'not supported: replace the token by hand when it expires'
    note = ''
    def __init__(self, http: Callable=https, sleep: Callable[[float], None]=time.sleep):
        self._http, self._sleep = (http, sleep)
        self._final = False
        self._note: Callable[..., None] = lambda **changes: None
        self._secrets: list[str] = []
    @property
    def direct(self) -> bool:
        return bool(self.env)
    def missing_env(self) -> list[str]:
        return [e for e in self.env if not os.environ.get(e)]
    @property
    def account_id(self) -> str:
        return os.environ.get(self.account_env) or 'default'
    def token(self) -> str:
        return os.environ[self.env[0]]
    def precheck(self, f: dict, meta: Meta) -> list[Row]:
        return ((ratio := (f['width'] / f['height'])), (aspect_ok := any(abs(ratio - _ASPECT_RATIOS[a]) < 0.01 for a in self.aspects if a in _ASPECT_RATIOS)), (
          aspect_limit := ', '.join(self.aspects)), [Row(check='container', value=f['container'], limit='mp4', ok=f['container'] == 'mp4'), Row(check='video codec',
          value=f"{f['codec']} {f['pix_fmt']}", limit='h264 yuv420p', ok=(f['codec'], f['pix_fmt']) == ('h264', 'yuv420p')), Row(check='audio',
          value=f"{f['audio_codec'] or 'none'} {f['sample_rate']} Hz, {f['channels']} ch", limit='aac, up to 48 kHz, mono or stereo', ok=f['audio_codec'] == 'aac' and f[
          'sample_rate'] <= 48000 and (f['channels'] <= 2)), Row(check='aspect ratio', value=f"{f['width']}x{f['height']}", limit=aspect_limit, ok=aspect_ok), Row(
          check='resolution', value=f"{f['width']}x{f['height']}", limit='at least 540x960', ok=min(f['width'], f['height']) >= 540), Row(check='duration',
          value=f"{f['duration_s']:g} s", limit=f'{self.min_s:g} to {self.max_s:g} s', ok=self.min_s <= f['duration_s'] <= self.max_s), Row(check='frame rate', value=round(f[
          'fps'], 3), limit=f'{self.fps[0]:g} to {self.fps[1]:g}, constant', ok=self.fps[0] <= f['fps'] <= self.fps[1] and f['cfr']), Row(check='file size',
          value=f"{f['bytes'] / 1024 ** 2:.1f} MB", limit=f'{self.max_bytes / 1024 ** 2:g} MB', ok=f['bytes'] <= self.max_bytes), Row(check='cover time',
          value=f'{meta.cover_s:g} s', limit='inside the film', ok=meta.cover_s < f['duration_s']), *self.text_rows(meta)])[-1]
    @abstractmethod
    def text_rows(self, meta: Meta) -> list[Row]:
        pass
    @abstractmethod
    def request(self, meta: Meta, f: dict) -> dict:
        pass
    def _call(self, method: str, url: str, headers: dict | None=None, body=None, *, final: bool=False, auth: str='Bearer') -> tuple[int, dict, Any]:
        host = urllib.parse.urlsplit(url).hostname or ''
        if not any(host == h or (h.startswith('.') and host.endswith(h)) for h in self.hosts):
            raise PublishError(f"refused to contact {host or 'an empty address'}")
        headers = {'Authorization': f'{auth} {self.token()}', **(headers or {})} if auth else dict(headers or {})
        if isinstance(body, dict):
            body, headers['Content-Type'] = (json.dumps(body, ensure_ascii=False).encode(), 'application/json; charset=UTF-8')
        if final and (not self._final):
            _ = (setattr(self, '_final', True), self._note(final_sent=True))
        status, got, raw = self._http(method, url, headers, body)
        try:
            return (status, got, json.loads(raw) if raw else {})
        except ValueError:
            return (status, got, {})
    def send(self, video: Path, meta: Meta, f: dict) -> tuple[str, str, str]:
        raise PublishError(f'{self.title} has no direct upload here')
    def check(self, remote_id: str) -> tuple[str, str, str]:
        return ('unknown', '', 'this platform does not report on an upload')
    def _clean(self, text: str) -> str:
        for v in (*self._secrets, *(os.environ.get(e) for e in self.env)):
            if v:
                text = text.replace(v, '***')
        return text
    def publish(self, video, meta: Meta, folder, *, f: dict | None=None, dry_run: bool | None=None, approve_publish: bool=False, provenance: Provenance | None=None,
      rights_confirmed: bool=False, brief_id: str='', variant: str='', force_republish: bool=False, receipts: Receipts | None=None) -> PublishResult:
        video, folder, meta = (Path(video), Path(folder), meta.on(self.name))
        _ = ((f := (f or facts(video))), folder.mkdir(parents=True, exist_ok=True))
        (rows, sending), problems = ((self.precheck(f, meta), approve_publish and (not dry_run)), provenance.problems(f['sha256']) if provenance else [] if rights_confirmed else [
          'no provenance.json'])
        _ = (rows.append(Row(check='rights', value='; '.join(problems) or 'declared' if provenance else problems[0] if problems else 'confirmed by you',
          limit='every asset cleared for the intended use', ok=not problems, level='error' if provenance or (sending and self.direct) else 'warning')), rows.append(Row(
          check='draft', value='made with --draft', limit='a film that passed the gates', ok=False)) if f.get('draft') else None, (errors := tuple(
          f'{r.check}: {r.value}, limit {r.limit}' for r in rows if not r.ok and r.level == 'error')), (warnings := tuple(f'{r.check}: {r.value}, limit {r.limit}' for r in
          rows if not r.ok and r.level == 'warning')), atomic_write_json(folder / 'precheck.json', {'platform': self.name, 'verdict': 'FAIL' if errors else 'PASS', 'note':
          self.note, 'film': f, 'checks': [r.model_dump() for r in rows]}), atomic_write_json(folder / 'post.json', {'platform': self.name, 'request': self.request(meta, f),
          'title': meta.title, 'description': meta.description, 'hashtags': meta.hashtags(), 'timestamps': meta.timestamps(), 'language': meta.language, 'localizations': {k:
          v.model_dump(exclude_none=True) for k, v in meta.localizations.items()}}), (folder / 'post.md').write_text(self.sheet(meta, rows), encoding='utf-8', newline='\n'))
        def result(status, detail='', post_id='', remote_id=''):
            return PublishResult(platform=self.name, status=status, detail=detail, post_id=post_id, remote_id=remote_id, errors=errors, warnings=warnings)
        if errors:
            return result('blocked', 'fix the errors first')
        if not sending:
            return result('dry_run', 'nothing was sent')
        if not self.direct:
            return result('package_only', self.note)
        if (missing := self.missing_env()):
            return result('package_only', f"not sent: set {', '.join(missing)}")
        if self.public_only and meta.privacy != 'public':
            return result('blocked', f'{self.title} can only post publicly; set "privacy": "public" to confirm that')
        return self._send_once(video, meta, f, result, receipts or Receipts(), force_republish, Receipt(platform=self.name, account_id=self.account_id, sha256=f['sha256'],
          brief_id=brief_id, variant=variant))
    def _send_once(self, video: Path, meta: Meta, f: dict, result: Callable, book: Receipts, force: bool, new: Receipt) -> PublishResult:
        busy = 'another process is sending this film right now'
        with book.sending(new.key) as mine:
            if not mine:
                return result('already_sent', busy)
            while (old := book.claim(new, force=force)):
                with book.sending(old.key) if old.key != new.key else contextlib.nullcontext(True) as idle:
                    if not idle:
                        return result('already_sent', busy)
                    if old.status != 'sending' or old.final_sent:
                        return self._follow_up(old, book, result)
                    book.update(old.key, status='failed', detail='interrupted before anything was posted')
            self._final, self._note = (False, lambda **changes: book.update(new.key, **changes))
            def record(status, post_id='', detail=''):
                return (self._note(status=status, post_id=post_id, detail=detail), result(status, detail, post_id, book.read()[new.key].remote_id))[-1]
            try:
                return record(*self.send(video, meta, f))
            except OutcomeUnknown as e:
                return record('unknown' if self._final else 'failed', detail=self._clean(str(e)))
            except (PublishError, KeyError, TypeError, OSError) as e:
                return ((refused := isinstance(e, PublishError)), record('failed' if refused or not self._final else 'unknown', detail=self._clean(f'{type(e).__name__}: {e}')))[-1]
            finally:
                self._note = lambda **changes: None
    def _follow_up(self, old: Receipt, book: Receipts, result: Callable) -> PublishResult:
        again = 'use --force-republish to post it again on purpose'
        if old.status in ('drafted', 'published'):
            return result('already_sent', f'the receipt says {old.status}; {again}', old.post_id, old.remote_id)
        status, post_id, detail = ('unknown', old.post_id, '')
        if old.remote_id:
            try:
                status, post_id, detail = self.check(old.remote_id)
            except (PublishError, KeyError, TypeError, OSError) as e:
                detail = self._clean(f'{type(e).__name__}: {e}')
        if status == 'unknown':
            return result('unknown', f'not sent again: the receipt says {old.status}; look at the account, then {again}. {detail}'.strip(), post_id, old.remote_id)
        return (book.update(old.key, status=status, post_id=post_id, detail=detail), result(status, detail or f'the earlier upload is now {status}', post_id, old.remote_id))[-1]
    def sheet(self, meta: Meta, rows: Sequence[Row]) -> str:
        out = [f'# {self.title}', '', self.note, '', f'## {meta.language}', '', '```text', meta.title, '```', '', '```text', meta.caption(title=False, chapters=True), '```']
        for lang, x in meta.localizations.items():
            m = meta.model_copy(update=x.model_dump(exclude_none=True))
            out += ['', f'## {lang}', '', '```text', m.title, '```', '', '```text', m.caption(title=False), '```']
        out += ['', '## Checks', '', '| Check | Value | Limit | Result |', '|---|---|---|---|']
        out += [f"| {r.check} | {r.value} | {r.limit} | {('PASS' if r.ok else r.level.upper())} |" for r in rows]
        return '\n'.join(out) + '\n'
if os.name == 'nt':
    import msvcrt
    def _try_lock(fd: int) -> None:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
else:
    import fcntl
    def _try_lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
class Receipt(Strict):
    platform: str
    account_id: str
    sha256: str
    brief_id: str = ''
    variant: str = ''
    status: Literal['sending', 'processing', 'drafted', 'published', 'failed', 'unknown'] = 'sending'
    remote_id: str = ''
    post_id: str = ''
    final_sent: bool = False
    detail: str = ''
    time: int = 0
    earlier: tuple[str, ...] = ()
    @property
    def key(self) -> str:
        return f'{self.platform}:{self.account_id}:{self.sha256}'
class Book(Versioned):
    receipts: dict[str, Receipt] = {}
def _migrate_legacy_ledgers(new_dir: Path, legacy_dir: Path) -> None:
    if not legacy_dir.is_dir():
        return
    for name in ('receipts.json', 'fal_ledger.json'):
        _ = ((src := (legacy_dir / name)), (dst := (new_dir / name)))
        if src.is_file() and (not dst.exists()):
            _ = (new_dir.mkdir(parents=True, exist_ok=True), (tmp := dst.with_name(f'.{name}.{os.getpid()}.mig')), (flags := (os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os,
              'O_BINARY', 0))), (fd := os.open(str(tmp), flags, 384)))
            with os.fdopen(fd, 'wb') as f:
                _ = (f.write(src.read_bytes()), f.flush())
            try:
                os.chmod(tmp, 384)
            except OSError:
                pass
            os.replace(tmp, dst)
def state_dir() -> Path:
    if (raw := env_get('STATE_DIR')):
        return Path(raw)
    return ((new_dir := (Path.home() / '.reelforge')), _migrate_legacy_ledgers(new_dir, Path.home() / '.framecraft'), new_dir)[-1]
class Receipts:
    def __init__(self, folder: Path | None=None):
        _ = (setattr(self, 'folder', Path(folder or state_dir())), setattr(self, 'path', self.folder / 'receipts.json'))
    @contextmanager
    def _lock(self, name: str, wait_s: float) -> Iterator[bool]:
        _ = ((self.folder / 'locks').mkdir(parents=True, exist_ok=True), (fd := os.open(self.folder / 'locks' / name, os.O_RDWR | os.O_CREAT, 384)))
        try:
            end = time.monotonic() + wait_s
            while True:
                try:
                    _try_lock(fd)
                    break
                except OSError:
                    if time.monotonic() >= end:
                        yield False
                        return
                    time.sleep(0.05)
            yield True
        finally:
            os.close(fd)
    def sending(self, key: str):
        return self._lock(hashlib.sha256(key.encode()).hexdigest()[:32], 0)
    def _load(self) -> dict[str, Receipt]:
        return Book.model_validate(json.loads(self.path.read_text(encoding='utf-8'))).receipts if self.path.is_file() else {}
    @contextmanager
    def _book_lock(self) -> Iterator[None]:
        with self._lock('receipts', 30) as got:
            if not got:
                raise OSError('receipts.json is locked by another process')
            yield
    def read(self) -> dict[str, Receipt]:
        with self._book_lock():
            return self._load()
    @contextmanager
    def _edit(self) -> Iterator[dict[str, Receipt]]:
        with self._book_lock():
            book = self._load()
            yield book
            atomic_write_json(self.path, Book(receipts=book).model_dump(mode='json'))
    def claim(self, new: Receipt, *, force: bool=False) -> Receipt | None:
        with self._edit() as book:
            same = [r for r in book.values() if (r.platform, r.account_id) == (new.platform, new.account_id) and r.status != 'failed' and (r.sha256 == new.sha256 or (
              new.brief_id and (r.brief_id, r.variant) == (new.brief_id, new.variant)))]
            if same and (not force):
                return next((r for r in same if r.key == new.key), same[0])
            _ = ((old := book.get(new.key)), (earlier := ((*old.earlier, *([x] if (x := (old.post_id or old.remote_id)) else [])) if old else ())), book.__setitem__(new.key,
              new.model_copy(update={'time': int(time.time()), 'earlier': earlier})))
        return None
    def update(self, key: str, **changes) -> None:
        with self._edit() as book:
            book[key] = Receipt.model_validate({**book[key].model_dump(), **changes, 'time': int(time.time())})
KNOWN, MAY_BE_PRIVATE, OWNED = ({'youtube': 'youtube_shorts', 'tiktok': 'tiktok', 'instagram': 'instagram_reels', 'instagram-standalone': 'instagram_reels', 'x': 'x_video'}, {
  'youtube', 'tiktok'}, {'__type', 'type', 'title', 'privacy_level', 'content_posting_method', 'tags', 'made_with_ai', 'video_made_with_ai', 'selfDeclaredMadeForKids',
  'paid_partnership', 'brand_content_toggle', 'brand_organic_toggle'})
def iso(t: datetime) -> str:
    return t.astimezone(UTC).strftime('%Y-%m-%dT%H:%M:%S.000Z')
class Postiz(SocialPublisher):
    name, title = ('postiz', 'Postiz')
    env = ('POSTIZ_API_KEY', 'POSTIZ_API_URL')
    in_all = False
    refresh = 'not needed for an API key'
    max_s, max_bytes = (600, 1024 ** 3)
    note = ('Optional bridge to more than 20 networks. The limits of YouTube, TikTok, Instagram a'
      'nd X are checked here; those of other networks are not. A film sent directly to an a' 'ccount is not recognised when Postiz sends it to the same account.')
    def precheck(self, f, meta):
        from .platforms import PLATFORMS
        rows = super().precheck(f, meta)
        for c in meta.postiz.channels if meta.postiz else ():
            if c.type not in KNOWN:
                rows.append(Row(check=f'{c.type} limits', value='not checked', limit='see the documents of that network', ok=False, level='warning'))
                continue
            _ = ((theirs := PLATFORMS[KNOWN[c.type]]()), (shared := {'container', 'video codec', 'audio', 'aspect ratio', 'resolution', 'cover time'}))
            rows += [r.model_copy(update={'check': f'{c.type} {r.check}'}) for r in theirs.precheck(f, meta) if r.check not in shared]
        return rows
    def text_rows(self, meta):
        _ = ((o := meta.postiz), (rows := [Row(check='channels', value=len(o.channels) if o else 0, limit='at least 1 in "postiz" of meta.json', ok=bool(o))]))
        if not o:
            return rows
        if meta.mode == 'direct':
            _ = ((open_only := sorted({c.type for c in o.channels} - MAY_BE_PRIVATE)), rows.append(Row(check='privacy', value=meta.privacy,
              limit='"public" to confirm: posts on ' + f"{', '.join(open_only) or 'these channels'} are visible to others", ok=not open_only or meta.privacy == 'public')),
              rows.append(Row(check='schedule_at', value=iso(o.schedule_at), limit='in the future', ok=o.schedule_at > datetime.now(UTC))) if o.schedule_at else None)
        for c in o.channels:
            _ = (rows.append(Row(check=f'{c.type} settings', value=', '.join(bad), limit='set these with the other fields of meta.json', ok=False)) if c.type in KNOWN and (
              bad := sorted(OWNED & c.settings.keys())) else None, rows.append(Row(check='youtube title', value=len(meta.title), limit='2 characters or more', ok=len(meta.title)
              >= 2)) if c.type == 'youtube' else None)
        return rows
    @staticmethod
    def _content(kind: str, meta: Meta) -> str:
        from .platforms import XVideo
        return meta.caption(title=False, chapters=True) or meta.title if kind == 'youtube' else XVideo().text(meta) if kind == 'x' else meta.caption()
    @staticmethod
    def _settings(kind: str, meta: Meta, extra: dict) -> dict:
        from .platforms import TikTok
        return ((base := {'youtube': {'title': meta.title, 'type': meta.privacy, 'selfDeclaredMadeForKids': 'yes' if meta.made_for_kids else 'no', 'tags': [{'value': t, 'label':
          t} for t in meta.tags], 'made_with_ai': meta.made_with_ai}, 'tiktok': {'title': meta.title[:90], 'privacy_level': TikTok.PRIVACY[meta.privacy], 'duet': False, 'stitch':
          False, 'comment': True, 'autoAddMusic': 'no', 'brand_content_toggle': meta.paid_partnership, 'brand_organic_toggle': meta.own_brand, 'video_made_with_ai':
          meta.made_with_ai, 'content_posting_method': 'DIRECT_POST'}, 'instagram': {'post_type': 'post', 'made_with_ai': meta.made_with_ai, 'paid_partnership':
          meta.paid_partnership}, 'x': {'who_can_reply_post': 'everyone', 'made_with_ai': meta.made_with_ai, 'paid_partnership': meta.paid_partnership}}.get(kind.removesuffix(
          '-standalone') if kind in KNOWN else kind, {})), {**base, **extra, '__type': kind})[-1]
    def request(self, meta, f):
        return ((o := meta.postiz), (at := (o.schedule_at if o and o.schedule_at else datetime.now(UTC))), {'type': 'draft' if meta.mode == 'draft' else 'schedule' if o and
          o.schedule_at else 'now', 'date': iso(at), 'shortLink': False, 'tags': [], 'posts': [{'integration': {'id': c.id}, 'value': [{'content': self._content(c.type, meta),
          'image': []}], 'settings': self._settings(c.type, meta, c.settings)} for c in (o.channels if o else ())]})[-1]
    def _base(self) -> str:
        _ = ((url := os.environ['POSTIZ_API_URL'].strip().rstrip('/')), (parts := urllib.parse.urlsplit(url)))
        if not parts.hostname or parts.username or parts.query or parts.fragment or (not parts.path.endswith('/public/v1')):
            raise PublishError('POSTIZ_API_URL has to look like https://api.postiz.com/public/v1 or https://YOUR-HOST/api/public/v1')
        return (setattr(self, 'hosts', (parts.hostname,)), url)[-1]
    def _api(self, method: str, path: str, body=None, headers: dict | None=None, *, final: bool=False):
        return self._call(method, self._base() + path, {'Authorization': self.token(), **(headers or {})}, body, final=final, auth='')[2]
    def send(self, video, meta, f):
        there = {x['id']: x for x in self._api('GET', '/integrations')}
        for c in meta.postiz.channels:
            x = there.get(c.id)
            if not x or x.get('disabled'):
                raise PublishError(f"channel {c.id} is {('disabled' if x else 'not connected')} in Postiz")
            if x['identifier'] != c.type:
                raise PublishError(f"channel {c.id} is {x['identifier']}, not {c.type}")
        _ = ((edge := ('reelforge-' + f['sha256'][:32])), (form := ((f'--{edge}' + '\r\nContent-Disposition: form-data; name="file"; filename="video.mp4"\r\nContent-Typ'
          'e: video/mp4\r\n\r\n').encode() + video.read_bytes() + f'\r\n--{edge}--\r\n'.encode())), (media := self._api('POST', '/upload', form, {'Content-Type':
          f'multipart/form-data; boundary={edge}'})), (body := self.request(meta, f)))
        for p in body['posts']:
            p['value'][0]['image'] = [{'id': media['id'], 'path': media['path'], 'thumbnailTimestamp': round(meta.cover_s * 1000)}]
        _ = ((ids := [x['postId'] for x in self._api('POST', '/posts', body, final=True)]), self._note(remote_id=f"{','.join(ids)}@{body['date']}"))
        if len(ids) != len(body['posts']):
            raise TypeError(f"Postiz made {len(ids)} posts for {len(body['posts'])} channels")
        if body['type'] == 'draft':
            return ('drafted', ','.join(ids), 'finish the draft in Postiz')
        return ((when := (f"at {body['date']}" if body['type'] == 'schedule' else 'now')), ('processing', ','.join(ids), f'Postiz took the film and posts it {when}' +
          '; run the same command again to ask, it will not be sent twice'))[-1]
    def check(self, remote_id):
        ids, _, date = remote_id.partition('@')
        wanted, at = (ids.split(','), datetime.fromisoformat(date))
        _ = ((span := urllib.parse.urlencode({'startDate': iso(at - timedelta(days=1)), 'endDate': iso(at + timedelta(days=1))})), (found := {p['id']: p for p in self._api('GET',
          f'/posts?{span}')['posts'] if p['id'] in wanted}), (states := [found[i]['state'] if i in found else 'missing' for i in wanted]))
        if (one := set(states)) == {'PUBLISHED'}:
            return ('published', ids, ' '.join(u for i in wanted if (u := found[i].get('releaseURL'))))
        if one == {'DRAFT'}:
            return ('drafted', ids, 'finish the draft in Postiz')
        if one == {'ERROR'}:
            return ('failed', ids, '; '.join(str(found[i].get('error') or 'no reason given') for i in wanted))
        return ('processing', ids, f"Postiz says {', '.join(states)}") if 'missing' not in one and 'QUEUE' in one else ('unknown', ids, f"Postiz says {', '.join(states)}")
MB = 1024 ** 2
def _length(check: str, text: str, limit: int, level='error', *, empty_ok: bool=True) -> Row:
    return Row(check=check, value=len(text), limit=f'{limit} characters', ok=len(text) <= limit and (empty_ok or bool(text)), level=level)
class YouTubeShorts(SocialPublisher):
    name, title = ('youtube_shorts', 'YouTube Shorts')
    env = ('REELFORGE_YOUTUBE_TOKEN',)
    refresh_env = ('YOUTUBE_REFRESH_TOKEN', 'YOUTUBE_CLIENT_ID', 'YOUTUBE_CLIENT_SECRET')
    account_env = 'REELFORGE_YOUTUBE_ACCOUNT'
    refresh = 'supported with YOUTUBE_REFRESH_TOKEN, YOUTUBE_CLIENT_ID and YOUTUBE_CLIENT_SECRET'
    max_s, fps = (60, (23, 60))
    hosts = ('www.googleapis.com', 'oauth2.googleapis.com')
    note = 'YouTube accepts Shorts up to 180 s; this profile stays at 60 s. Google may lock uploads from unverified API projects to private.'
    URL = 'https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status'
    TOKEN_URL = 'https://oauth2.googleapis.com/token'
    def _refreshable(self) -> bool:
        return all(os.environ.get(e) for e in self.refresh_env)
    def missing_env(self):
        return [] if self._refreshable() else super().missing_env()
    def token(self):
        if not self._refreshable():
            return super().token()
        if not self._secrets:
            token, client, secret = (os.environ[e] for e in self.refresh_env)
            _ = (setattr(self, '_secrets', [token, secret]), (form := urllib.parse.urlencode({'grant_type': 'refresh_token', 'refresh_token': token, 'client_id': client,
              'client_secret': secret}).encode()), (got := self._call('POST', self.TOKEN_URL, {'Content-Type': 'application/x-www-form-urlencoded'}, form, auth='')[2]))
            if not got.get('access_token'):
                self._secrets = []
                raise PublishError('Google returned no access token')
            self._secrets.append(got['access_token'])
        return self._secrets[-1]
    def text_rows(self, meta):
        return ((tags := (sum((len(t) + 2 * (' ' in t) for t in meta.tags)) + max(0, len(meta.tags) - 1))), (body := meta.caption(title=False, chapters=True)), [_length('title',
          meta.title, 100), _length('description', body, 5000), Row(check='tags', value=tags, limit='500 characters in total', ok=tags <= 500), Row(check='characters',
          value='< or >' if re.search('[<>]', meta.title + body) else 'ok', limit='no < or >', ok=not re.search('[<>]', meta.title + body))])[-1]
    def request(self, meta, f):
        body = {'snippet': {'title': meta.title, 'description': meta.caption(title=False, chapters=True), 'tags': list(meta.tags), 'defaultLanguage': meta.language, 'categoryId':
          '22'}, 'status': {'privacyStatus': meta.privacy, 'selfDeclaredMadeForKids': meta.made_for_kids, 'containsSyntheticMedia': meta.made_with_ai}}
        if meta.localizations:
            body['localizations'] = {k: {'title': v.title or meta.title, 'description': v.description or meta.description} for k, v in meta.localizations.items()}
        return body
    def send(self, video, meta, f):
        url = self.URL + (',localizations' if meta.localizations else '')
        _, head, _ = self._call('POST', url, {'X-Upload-Content-Type': 'video/mp4', 'X-Upload-Content-Length': str(f['bytes'])}, self.request(meta, f))
        _, _, got = self._call('PUT', head.get('location', ''), {'Content-Type': 'video/mp4'}, video.read_bytes(), final=True)
        return (self._note(remote_id=got['id']), ('published', got['id'], ''))[-1]
class TikTok(SocialPublisher):
    name, title = ('tiktok', 'TikTok')
    env = ('REELFORGE_TIKTOK_TOKEN',)
    account_env = 'REELFORGE_TIKTOK_ACCOUNT'
    polls, poll_s = (60, 5)
    max_s = 600
    max_bytes = 4096 * MB
    hosts = ('open.tiktokapis.com', '.tiktokapis.com')
    note = 'TikTok limits apps that have not passed its audit to private posts. The longest film allowed depends on the account.'
    API = 'https://open.tiktokapis.com/v2/post/publish/'
    CHUNK = 10000000
    PRIVACY = {'private': 'SELF_ONLY', 'unlisted': 'MUTUAL_FOLLOW_FRIENDS', 'public': 'PUBLIC_TO_EVERYONE'}
    def text_rows(self, meta):
        return ((units := (len(meta.caption().encode('utf-16-le')) // 2)), [Row(check='caption', value=units, limit='2200 UTF-16 units', ok=units <= 2200)])[-1]
    def request(self, meta, f):
        _ = ((size := f['bytes']), (count := max(1, size // self.CHUNK)), (body := {'source_info': {'source': 'FILE_UPLOAD', 'video_size': size, 'chunk_size': self.CHUNK if
          count > 1 else size, 'total_chunk_count': count}}))
        if meta.mode == 'direct':
            body['post_info'] = {'title': meta.caption(), 'privacy_level': self.PRIVACY[meta.privacy], 'video_cover_timestamp_ms': round(meta.cover_s * 1000),
              'brand_content_toggle': meta.paid_partnership, 'brand_organic_toggle': meta.own_brand, 'is_aigc': meta.made_with_ai}
        return body
    def _data(self, got: dict) -> dict:
        if got.get('error', {}).get('code') != 'ok':
            raise PublishError(f"TikTok: {got.get('error')}")
        return got['data']
    def send(self, video, meta, f):
        body = self.request(meta, f)
        if meta.mode == 'direct':
            creator = self._data(self._call('POST', self.API + 'creator_info/query/', body={})[2])
            if body['post_info']['privacy_level'] not in creator['privacy_level_options']:
                raise PublishError(f"this account allows {creator['privacy_level_options']}")
            if f['duration_s'] > creator['max_video_post_duration_sec']:
                raise PublishError(f"this account allows {creator['max_video_post_duration_sec']} s")
        _ = ((start := self._data(self._call('POST', self.API + ('video/init/' if meta.mode == 'direct' else 'inbox/video/init/'), body=body)[2])), self._note(remote_id=start[
          'publish_id']))
        info, size = (body['source_info'], f['bytes'])
        with open(video, 'rb') as fh:
            for i in range(info['total_chunk_count']):
                _ = ((last := (i == info['total_chunk_count'] - 1)), (data := (fh.read() if last else fh.read(info['chunk_size']))), (at := (i * info['chunk_size'])), self._call(
                'PUT', start['upload_url'], {'Content-Type': 'video/mp4', 'Content-Range': f'bytes {at}-{at + len(data) - 1}/{size}'}, data, final=last, auth=''))
        for _ in range(self.polls):
            self._sleep(self.poll_s)
            try:
                status, post_id, detail = self.check(start['publish_id'])
            except (PublishError, KeyError, TypeError):
                continue
            if status != 'processing':
                return (status, post_id, detail)
        return ('processing', '', 'TikTok is still processing the film; run the same command again to ask, it will not be sent twice')
    def check(self, remote_id):
        _ = ((got := self._data(self._call('POST', self.API + 'status/fetch/', body={'publish_id': remote_id})[2])), (state := got['status']))
        if state == 'PUBLISH_COMPLETE':
            return ((ids := (got.get('publicaly_available_post_id') or [])), ('published', str(ids[0]) if ids else '', ''))[-1]
        if state == 'SEND_TO_USER_INBOX':
            return ('drafted', '', 'open the TikTok app to finish the draft')
        return ('failed', '', f"TikTok refused the film: {got.get('fail_reason', 'no reason given')}") if state == 'FAILED' else ('processing', '', f'TikTok says {state}')
class InstagramReels(SocialPublisher):
    name, title = ('instagram_reels', 'Instagram Reels')
    env = ('REELFORGE_INSTAGRAM_TOKEN', 'REELFORGE_INSTAGRAM_USER_ID')
    account_env = 'REELFORGE_INSTAGRAM_USER_ID'
    max_s, min_s, max_bytes = (90, 3, 300 * MB)
    hosts = ('graph.facebook.com', 'rupload.facebook.com')
    public_only = True
    note = 'The API accepts Reels up to 15 minutes; this profile stays at 90 s. Needs a professional account and always posts publicly.'
    API = 'https://graph.facebook.com/v27.0/'
    def text_rows(self, meta):
        return ((text := meta.caption()), [_length('caption', text, 2200), Row(check='hashtags', value=len(re.findall('#\\w', text)), limit='30', ok=len(re.findall('#\\w', text))
          <= 30), Row(check='mentions', value=len(re.findall('@\\w', text)), limit='20', ok=len(re.findall('@\\w', text)) <= 20)])[-1]
    def request(self, meta, f):
        return {'media_type': 'REELS', 'upload_type': 'resumable', 'caption': meta.caption(), 'thumb_offset': round(meta.cover_s * 1000), 'is_ai_generated': meta.made_with_ai}
    def send(self, video, meta, f):
        user = os.environ[self.env[1]]
        if not re.fullmatch('\\d+', user):
            raise PublishError(f'{self.env[1]} must be a number')
        _ = ((box := self._call('POST', f'{self.API}{user}/media', body=self.request(meta, f))[2]), self._note(remote_id=box['id']), self._call('POST', box['uri'], {'offset': '0',
          'file_size': str(f['bytes'])}, video.read_bytes(), auth='OAuth'))
        for _ in range(30):
            state = self._call('GET', f"{self.API}{box['id']}?fields=status_code")[2].get('status_code')
            if state == 'FINISHED':
                return ('published', self._call('POST', f'{self.API}{user}/media_publish', body={'creation_id': box['id']}, final=True)[2]['id'], '')
            if state in ('ERROR', 'EXPIRED'):
                raise PublishError(f'container {state}')
            self._sleep(10)
        raise PublishError('Instagram is still processing the upload; nothing was posted')
    def check(self, remote_id):
        state = self._call('GET', f'{self.API}{remote_id}?fields=status_code')[2].get('status_code')
        if state in ('ERROR', 'EXPIRED'):
            return ('failed', '', f'container {state}')
        return ('published', '', '') if state == 'PUBLISHED' else ('unknown', '', f'Instagram says {state}')
class XVideo(SocialPublisher):
    name, title = ('x_video', 'X')
    env = ('REELFORGE_X_TOKEN',)
    aspects = ('9:16', '16:9', '1:1')
    account_env = 'REELFORGE_X_ACCOUNT'
    max_s, fps = (140, (1, 60))
    hosts = ('api.x.com',)
    public_only = True
    note = 'X documents a longer limit for some accounts; this profile stays at 140 s. Posts are always public. API access may be paid.'
    API = 'https://api.x.com/2/'
    CHUNK = 4 * MB
    @staticmethod
    def weight(text: str) -> int:
        rest, links = re.subn('https?://\\S+', '', text)
        return 23 * links + sum(1 if (c := ord(x)) <= 4351 or 8192 <= c <= 8205 or 8208 <= c <= 8223 or (8242 <= c <= 8247) else 2 for x in rest)
    def text(self, meta: Meta) -> str:
        return ' '.join([meta.title, *meta.hashtags()])
    def text_rows(self, meta):
        return ((n := self.weight(self.text(meta))), [Row(check='post text', value=n, limit='280 weighted characters', ok=n <= 280)])[-1]
    def request(self, meta, f):
        return {'text': self.text(meta), 'made_with_ai': meta.made_with_ai}
    def send(self, video, meta, f):
        _ = ((up := (self.API + 'media/upload')), (media := self._call('POST', f'{up}/initialize', body={'media_type': 'video/mp4', 'media_category': 'tweet_video', 'total_bytes':
          f['bytes']})[2]['data']['id']))
        if not re.fullmatch('\\w+', media):
            raise PublishError('X returned an unusable media id')
        _ = (self._note(remote_id=media), (edge := ('reelforge-' + f['sha256'][:32])))
        with open(video, 'rb') as fh:
            i = 0
            while (data := fh.read(self.CHUNK)):
                body = (f'--{edge}' + f'\r\nContent-Disposition: form-data; name="segment_index"\r\n\r\n{i}\r\n--' + f'{edge}' +
                '\r\nContent-Disposition: form-data; name="media"; filename="chunk"\r\nContent-Type: ' 'application/octet-stream\r\n\r\n').encode()
                body += data + f'\r\n--{edge}--\r\n'.encode()
                self._call('POST', f'{up}/{media}/append', {'Content-Type': f'multipart/form-data; boundary={edge}'}, body)
                i += 1
        info = self._call('POST', f'{up}/{media}/finalize')[2]['data'].get('processing_info')
        for _ in range(120):
            if not info or info['state'] == 'succeeded':
                return ((got := self._call('POST', self.API + 'tweets', body={**self.request(meta, f), 'media': {'media_ids': [media]}}, final=True)[2]), self._note(remote_id=got[
                'data']['id']), ('published', got['data']['id'], ''))[-1]
            if info['state'] == 'failed':
                raise PublishError(f"X could not process the film: {info.get('error')}")
            _ = (self._sleep(min(30, info.get('check_after_secs', 5))), (info := self._call('GET', f'{up}?command=STATUS&media_id={media}')[2]['data'].get('processing_info')))
        raise PublishError('X is still processing the upload; nothing was posted')
class PackageOnly(SocialPublisher):
    limits: tuple[int, int, int]
    def text_rows(self, meta):
        title, body, tags = self.limits
        return [_length('title', meta.title, title, 'warning'), _length('description', meta.caption(title=False), body, 'warning'), Row(check='tags', value=len(meta.tags),
          limit=str(tags), ok=len(meta.tags) <= tags, level='warning')]
    def request(self, meta, f):
        return {'title': meta.title, 'description': meta.caption(title=False), 'tags': list(meta.tags), 'cover': 'cover.jpg', 'video': 'video.mp4'}
class Bilibili(PackageOnly):
    name, title = ('bilibili', 'Bilibili')
    aspects = ('9:16', '16:9', '1:1')
    max_s, max_bytes, limits = (600, 4096 * MB, (80, 250, 10))
    note = 'Package only. The official open platform (open.bilibili.com) needs an approved developer, an allow-listed app and a category id. Upload by hand in the creator studio.'
class XiaohongshuDouyin(PackageOnly):
    name, title = ('xiaohongshu_douyin', 'Xiaohongshu / Douyin')
    aspects = ('9:16', '16:9', '1:1')
    max_s, max_bytes, limits = (300, 4096 * MB, (20, 1000, 10))
    note = ("Package only. Douyin's open platform (open.douyin.com) needs an app approved for pos"
      'ting, and no public posting API was found for Xiaohongshu. Upload by hand in each cr' 'eator studio.')
class YouTubeLongform(YouTubeShorts):
    name, title = ('youtube_longform', 'YouTube Longform')
    aspects = ('16:9',)
    in_all = False
    max_s = 43200
    max_bytes = 256 * 1024 * MB
    note = 'YouTube 16:9 long-form profile up to 12 hours (43200 s). Excluded from --platforms all; select explicitly.'
    def precheck(self, f, meta):
        _ = ((rows := super().precheck(f, meta)), (out := []))
        for r in rows:
            if r.check == 'resolution':
                out.append(Row(check='resolution', value=f"{f['width']}x{f['height']}", limit='at least 640x360', ok=min(f['width'], f['height']) >= 360))
            else:
                out.append(r)
        return out
PLATFORMS: dict[str, type[SocialPublisher]] = {c.name: c for c in (YouTubeShorts, TikTok, InstagramReels, XVideo, Bilibili, XiaohongshuDouyin, Postiz)}
EXTRA_PLATFORMS: dict[str, type[SocialPublisher]] = {YouTubeLongform.name: YouTubeLongform}
def all_platforms() -> dict[str, type[SocialPublisher]]:
    return (plugins.load(), {**PLATFORMS, **EXTRA_PLATFORMS})[-1]
def pick(names: str | list[str]) -> list[str]:
    _ = ((available := all_platforms()), (names := ([x.strip() for x in names.split(',') if x.strip()] if isinstance(names, str) else list(names))), (names := ([n for n, c in
      PLATFORMS.items() if c.in_all] if names == ['all'] else list(dict.fromkeys(names)))))
    if not names or (bad := (set(names) - available.keys())):
        raise ValueError(f"unknown platforms {(sorted(bad) if names else [])}; choose from {', '.join(available)}")
    return names
class FilmChangedError(ValueError):
    pass
def film_variant(p: Provenance, sha256: str) -> str:
    return ((film := p.film(sha256)), film.asset_id.removeprefix('film-') if film else '')[-1]
def publish_all(video, meta: Meta, out, platforms: str | list[str]='all', *, dry_run: bool | None=None, approve_publish: bool=False, publishers: dict | None=None, provenance:
  Provenance | None=None, rights_confirmed: bool=False, brief_id: str='', variant: str='', force_republish: bool=False, expected_sha256: str='') -> list[PublishResult]:
    video, out, names = (Path(video), Path(out), pick(platforms))
    _ = ((f := facts(video)), out.mkdir(parents=True, exist_ok=True), (film := (out / 'video.mp4')), shutil.copyfile(video, film) if film.resolve() != video.resolve() else None)
    f['bytes'], f['sha256'] = (film.stat().st_size, sha256_file(film))
    if expected_sha256 and f['sha256'] != expected_sha256:
        raise FilmChangedError(f'{video.name} is not the film that was approved')
    index = min(round(meta.cover_s * f['fps']), f['frames'] - 1)
    if meta.cover_mode == 'smart':
        try:
            from reelforge.post.cover_picker import pick as pick_covers
            chosen, _ = pick_covers(film, probe(film), count=1)
            if chosen:
                index = min(int(chosen[0]['frame']), f['frames'] - 1)
        except (ValueError, RuntimeError, OSError):
            pass
    return (write_image(out / 'cover.jpg', next(iter(decode(film, f['width'], f['height'], start=index, count=1)))), (pool := (publishers or all_platforms())), (results := [pool[
      n]().publish(film, meta, out / n, f=f, dry_run=dry_run, approve_publish=approve_publish, provenance=provenance, rights_confirmed=rights_confirmed, brief_id=brief_id or (
      provenance.brief_id if provenance else ''), variant=variant or (film_variant(provenance, f['sha256']) if provenance else ''), force_republish=force_republish) for n in
      names]), atomic_write_json(out / 'manifest.json', {'video': {'file': 'video.mp4', 'sha256': f['sha256']}, 'cover': {'file': 'cover.jpg', 'sha256': sha256_file(
      out / 'cover.jpg'), 'frame': index}, 'results': [r.model_dump() for r in results]}), results)[-1]
