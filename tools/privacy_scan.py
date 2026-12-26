"""Fail when the repository holds secrets, personal paths, private endpoints or your own blocked names.

  python tools/privacy_scan.py [ROOT]      scan files, file names, git history and release archives in dist/; exit 1 on any finding

Patterns below are generic. Names of clients or people do not belong in a public file, not even as hashes: put them in
.privacy_terms.local (one per line, git-ignored) or pass --terms FILE. Findings never print the matched text in full.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import unicodedata
import zipfile
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

LOCAL_TERMS = ".privacy_terms.local"
JUNK = {".git", ".venv", "node_modules", "__pycache__", ".pytest_cache", ".ruff_cache", ".cache", ".tmp"}  # skipped outside git, forbidden in archives

_L = r"(?<![A-Za-z0-9])"
PATTERNS = {name: re.compile(rx) for name, rx in {
    "github-token": _L + r"(?:gh[opsur]_|github_pat_)[A-Za-z0-9_]{4,}",
    "openai-style-key": _L + r"sk-[A-Za-z0-9_-]{8,}",
    "google-api-key": _L + r"AIza[A-Za-z0-9_-]{4,}",
    "google-oauth-token": _L + r"ya29\.[A-Za-z0-9_-]{8,}",
    "huggingface-token": _L + r"hf_[A-Za-z0-9]{16,}",
    "aws-key": _L + r"(?:AKIA|ASIA)[A-Z0-9]{16}",
    "slack-token": _L + r"xox[abprs]-[A-Za-z0-9-]{8,}",
    "runpod-key": _L + r"rpa_[A-Za-z0-9]{16,}",
    "modal-key": _L + r"a[ks]-[A-Za-z0-9]{16,}",
    "replicate-token": _L + r"r8_[A-Za-z0-9]{16,}",
    "fal-key": (
        r"(?i)(?:FAL_KEY['\"]?\s*[:=]\s*['\"]?|Authorization['\"]?\s*[:=]\s*['\"]?Key\s+)"
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}:[0-9a-f]{16,}|"
        + _L + r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}:[0-9a-f]{24,}"
    ),
    "webhook-url": (
        r"https?://(?:hooks\.slack\.com/services/[A-Za-z0-9/_-]+"
        r"|discord(?:app)?\.com/api/webhooks/\d+/[A-Za-z0-9_-]+"
        r"|qyapi\.weixin\.qq\.com/cgi-bin/webhook/send\?key=[A-Za-z0-9-]+"
        r"|open\.feishu\.cn/open-apis/bot/v2/hook/[A-Za-z0-9-]+"
        r"|oapi\.dingtalk\.com/robot/send\?access_token=[A-Za-z0-9]+)"
    ),
    "private-key": r"-----BEGIN [A-Z ]*PRIVATE KEY",
    "bearer-token": r"(?i)authorization['\"]?\s*[:=]\s*['\"]?bearer\s+[A-Za-z0-9._-]{12,}",
    "windows-user-path": r"(?i)(?<![a-z0-9])[a-z]:[\\/]+users[\\/]+[^\\/\s\"'<>|{}$%]+",
    "windows-project-path": r"(?i)(?<![a-z0-9])[a-z]:[\\/]+[a-z0-9]+_projects(?![a-z0-9])",
    "git-bash-path": r"(?i)(?<![\w.:/])/[a-z]/(?:users|[a-z0-9]+_projects)/",
    "unix-home-path": r"(?<![\w.:/])/(?:home|Users)/[A-Za-z0-9._-]+",
    "private-endpoint": r"(?i)[a-z0-9-]+\.(?:trycloudflare\.com|ngrok(?:-free)?\.(?:app|io|dev)|proxy\.runpod\.net|ts\.net)",
    "private-address": r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}(?![\d.])",
    "email": r"(?<![\w.-])[A-Za-z0-9][\w.+-]*@(?!(?:[\w-]+\.)*(?:example\.(?:com|org|net)|[\w-]+\.invalid|invalid)\b)[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}(?![\w@])",
}.items()}


# Exact necessary literal needles (case-sensitive if bool=False, case-insensitive if bool=True):
# A regex can NEVER match `text` unless at least one of its needles is a substring.
_NEEDLES: dict[str, tuple[bool, tuple[str, ...]]] = {
    "github-token": (False, ("ghp_", "gho_", "ghs_", "ghu_", "ghr_", "github_pat_")),
    "openai-style-key": (False, ("sk-",)),
    "google-api-key": (False, ("AIza",)),
    "google-oauth-token": (False, ("ya29.",)),
    "huggingface-token": (False, ("hf_",)),
    "aws-key": (False, ("AKIA", "ASIA")),
    "slack-token": (False, ("xoxa-", "xoxb-", "xoxp-", "xoxr-", "xoxs-")),
    "runpod-key": (False, ("rpa_",)),
    "modal-key": (False, ("ak-", "as-")),
    "replicate-token": (False, ("r8_",)),
    "fal-key": (False, (":",)),
    "webhook-url": (False, (
        "hooks.slack.com/services/",
        "discord.com/api/webhooks/",
        "discordapp.com/api/webhooks/",
        "qyapi.weixin.qq.com/cgi-bin/webhook/send",
        "open.feishu.cn/open-apis/bot/v2/hook/",
        "oapi.dingtalk.com/robot/send",
    )),
    "private-key": (False, ("-----BEGIN ",)),
    "bearer-token": (True, ("bearer",)),
    "windows-user-path": (True, ("users",)),
    "windows-project-path": (True, ("_projects",)),
    "git-bash-path": (True, ("users/", "_projects/")),
    "unix-home-path": (False, ("/home/", "/Users/")),
    "private-endpoint": (True, (".trycloudflare.com", ".ngrok", ".proxy.runpod.net", ".ts.net")),
    "private-address": (False, ("10.", "192.168.", "172.")),
    "email": (False, ("@",)),
}
_FAL_PRE_RX = re.compile(r":(?=[0-9a-fA-F]{16})")
_BIN_ASCII_RX = re.compile(rb"[\x20-\x7e\t\r\n]{6,}")
_BIN_U16LE_RX = re.compile(rb"(?:[\x20-\x7e\t\r\n]\x00){6,}")
_BIN_U16BE_RX = re.compile(rb"(?:\x00[\x20-\x7e\t\r\n]){6,}")
_UNI_ESC_RX = re.compile(r"\\+u([0-9a-fA-F]{4})")


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def _scan_chunk(text: str, terms: frozenset[str], skip: tuple[str, ...], line_offset: int = 0) -> set[tuple[int, str, str]]:
    out: set[tuple[int, str, str]] = set()
    low_ascii: str | None = None
    has_win_sep: bool | None = None
    for rule, rx in PATTERNS.items():
        if rule in skip:
            continue
        ci, needles = _NEEDLES[rule]
        if ci:
            if low_ascii is None:
                low_ascii = text.lower()
            hay = low_ascii
        else:
            hay = text
        if not any(n in hay for n in needles):
            continue
        if rule == "fal-key" and ("-" not in text or _FAL_PRE_RX.search(text) is None):
            continue
        if rule in ("windows-user-path", "windows-project-path"):
            if has_win_sep is None:
                has_win_sep = (":\\" in text) or (":/" in text)
            if not has_win_sep:
                continue
        for m in rx.finditer(text):
            out.add((line_offset + text.count("\n", 0, m.start()) + 1, rule, m[0][:4] + "***"))
    if terms:
        low = normalize(text)
        out |= {(line_offset + low.count("\n", 0, low.index(w)) + 1, "blocked-name", "***") for w in terms if w in low}
    return out


def scan_text(text: str, terms: frozenset[str] = frozenset(), skip: tuple[str, ...] = ()) -> list[tuple[int, str, str]]:
    """[(line, rule, masked match)]. Also looks at the text with \\uXXXX escapes decoded, as JSON and notebooks write them."""
    out = _scan_chunk(text, terms, skip, 0)
    if "\\u" in text:
        for idx, line in enumerate(text.splitlines()):
            if "\\u" in line and _UNI_ESC_RX.search(line):
                dec = _UNI_ESC_RX.sub(lambda m: chr(int(m[1], 16)), line).encode("utf-8", "replace").decode()
                out |= _scan_chunk(dec, terms, skip, idx)
    return sorted(out)


def scan_blob(name: str, raw: bytes, terms: frozenset[str]) -> list[str]:
    """Name and content of one file."""
    name_hits = [f"{name}: {rule} in file name" for _, rule, _ in scan_text(name, terms)]
    if b"\0" in raw[:4096]:  # binary or UTF-16 file
        if len(raw) > 4096 and not terms:
            # Extract >=6-char printable ASCII / UTF-16 runs in C so compressed binaries (GIF/PNG/MP4) avoid regex thrashing.
            texts = [
                b"\n".join(_BIN_ASCII_RX.findall(raw)).decode("ascii", "ignore"),
                b"\n\x00".join(_BIN_U16LE_RX.findall(raw)).decode("utf-16-le", "ignore"),
                b"\x00\n".join(_BIN_U16BE_RX.findall(raw)).decode("utf-16-be", "ignore"),
            ]
        else:
            texts = [raw.decode("utf-8", "ignore"), raw.decode("utf-16-le", "ignore"), raw.decode("utf-16-be", "ignore")]
    else:
        texts = [raw.decode("utf-8", "ignore")]
    return name_hits + [f"{name}:{line}: {rule} {match}" for t in texts if t for line, rule, match in scan_text(t, terms)]


def git(root: Path, *args: str) -> str | None:
    p = subprocess.run(["git", "-C", str(root), "-c", "core.quotepath=false", *args], capture_output=True, stdin=subprocess.DEVNULL)
    return p.stdout.decode("utf-8", "replace") if p.returncode == 0 else None


def files(root: Path) -> list[Path]:
    """Tracked plus untracked files that git would add; every file when ROOT is not itself a git work tree."""
    if (root / ".git").exists():
        names = git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
        if names is None:
            raise RuntimeError("git ls-files failed; refusing to report a clean scan")
        return sorted({p for n in names.split("\0") if n and (p := root / n).is_file()})
    return sorted(p for p in root.rglob("*") if p.is_file() and not JUNK & set(p.relative_to(root).parts))


def members(archive: Path) -> Iterator[tuple[str, bytes, str]]:
    """(name, content, metadata) of every file and link in a .zip or tar archive, read in memory and never unpacked to disk."""
    raw = io.BytesIO(archive.read_bytes())
    if archive.suffix in (".zip", ".whl"):
        with zipfile.ZipFile(raw) as z:
            for i in z.infolist():
                if not i.is_dir():
                    yield i.filename, z.read(i), (i.comment + i.extra).decode("utf-8", "ignore")
    else:
        with tarfile.open(fileobj=raw) as t:
            for m in t:
                if not m.isdir():
                    yield m.name, t.extractfile(m).read() if m.isfile() else b"", f"{m.linkname} {m.uname} {m.gname}"


def scan_dist(root: Path, terms: frozenset[str]) -> tuple[int, list[str]]:
    """Release files are git-ignored, so the repository scan does not see them."""
    n, found = 0, []
    for p in sorted(x for x in (root / "dist").rglob("*") if x.is_file()):
        rel = p.relative_to(root).as_posix()
        if not p.name.endswith((".zip", ".tar.gz", ".tgz", ".whl")):
            n, found = n + 1, found + scan_blob(rel, p.read_bytes(), terms)
            continue
        found += [f"{rel}: {rule} in file name" for _, rule, _ in scan_text(rel, terms)]
        inside = list(members(p))
        if not inside:
            found.append(f"{rel}: empty archive")
        for name, raw, meta in inside:
            parts = set(Path(name).parts)
            if parts & (JUNK | {LOCAL_TERMS}) or any(x.startswith(".env") for x in parts):
                found.append(f"{rel}!{name}: file does not belong in a release")
            n, found = n + 1, found + scan_blob(f"{rel}!{name}", raw + b"\n" + meta.encode(), terms)
    return n, found


def _scan_file_batch(args: tuple[str, list[str], frozenset[str]]) -> list[str]:
    root_s, rels, terms = args
    root = Path(root_s)
    out: list[str] = []
    for rel in rels:
        out.extend(scan_blob(rel, (root / rel).read_bytes(), terms))
    return out


def _scan_git_batch(args: tuple[str, list[str], frozenset[str]]) -> tuple[list[str], list[str]]:
    root_s, batch, terms = args
    root = Path(root_s)
    meta = git(root, "log", "--no-walk", "--format=%h %an %ae %cn %ce %s %b", *batch)
    body = git(root, "log", "--no-walk", "--format=commit %h", "-p", "--text", "--no-ext-diff", "--no-textconv", *batch)
    if meta is None or body is None:
        raise RuntimeError("git log failed; refusing to report a clean scan")
    b_found = [f"git metadata: {rule} {match}" for _, rule, match in scan_text(meta, terms, skip=("email",))]
    b_found += [f"git history: {rule} {match}" for rule, match in sorted({(r, m) for _, r, m in scan_text(body, terms)})]
    return batch, b_found


def _scan_git_history(root: Path, terms: frozenset[str]) -> list[str]:
    """Scan all git commit metadata and patches, caching verified-clean commit OIDs in .git/reelforge_privacy_cache.json."""
    oids_raw = git(root, "rev-list", "--all")
    if oids_raw is None:
        raise RuntimeError("git rev-list failed; refusing to report a clean scan")
    all_oids = [o for o in oids_raw.splitlines() if o]
    if not all_oids:
        return []
    cache_key = hashlib.blake2b(
        Path(__file__).read_bytes() + b"\0" + "\n".join(sorted(terms)).encode("utf-8"),
        digest_size=16,
    ).hexdigest()
    git_dir = root / ".git"
    cache_file = (git_dir / "reelforge_privacy_cache.json") if git_dir.is_dir() else None
    clean_set: set[str] = set()
    if cache_file is not None and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("key") == cache_key and isinstance(cached.get("clean"), list):
                clean_set = {str(x) for x in cached["clean"]}
        except (OSError, ValueError):
            clean_set = set()
    new_oids = [o for o in all_oids if o not in clean_set]
    if not new_oids:
        return []
    found: list[str] = []
    workers = min(4, os.cpu_count() or 1)
    # Parallelize multi-commit cold git scans across processes (bypasses Python re GIL) when git is not monkeypatched.
    if len(new_oids) >= 24 and workers > 1 and git is _ORIG_GIT:
        chunk = max(8, (len(new_oids) + workers - 1) // workers)
        tasks = [(str(root), new_oids[i : i + chunk], terms) for i in range(0, len(new_oids), chunk)]
        import multiprocessing
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=multiprocessing.get_context("spawn")) as pool:
            for batch, b_found in pool.map(_scan_git_batch, tasks):
                if b_found:
                    found.extend(b_found)
                else:
                    clean_set.update(batch)
    else:
        batch_size = 150
        for i in range(0, len(new_oids), batch_size):
            batch, b_found = _scan_git_batch((str(root), new_oids[i : i + batch_size], terms))
            if b_found:
                found.extend(b_found)
            else:
                clean_set.update(batch)
    if cache_file is not None and clean_set:
        try:
            cache_file.write_text(json.dumps({"key": cache_key, "clean": sorted(clean_set)}), encoding="utf-8")
        except OSError:
            pass
    return found


_ORIG_GIT = git


def scan_repo(root: Path, terms_file: Path | None = None) -> tuple[int, list[str]]:
    root = root.resolve()
    terms = frozenset(normalize(x.strip()) for f in (root / LOCAL_TERMS, terms_file) if f and (f == terms_file or f.is_file())
                      for x in f.read_text(encoding="utf-8").splitlines() if x.strip())
    checked = files(root)
    rels = [p.relative_to(root).as_posix() for p in checked]
    total_bytes = sum(p.stat().st_size for p in checked)
    workers = min(4, os.cpu_count() or 1)
    if total_bytes >= 8_000_000 and len(rels) >= 16 and workers > 1:
        shards = [rels[i::workers] for i in range(workers)]
        import multiprocessing
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            found = [x for res in pool.map(_scan_file_batch, [(str(root), s, terms) for s in shards]) for x in res]
    else:
        found = [x for p, rel in zip(checked, rels) for x in scan_blob(rel, p.read_bytes(), terms)]
    if (root / ".git").exists() and git(root, "rev-parse", "--verify", "-q", "HEAD"):
        found += _scan_git_history(root, terms)
    extra, more = scan_dist(root, terms) if (root / ".git").exists() else (0, [])
    return len(checked) + extra, sorted(set(found + more))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--terms", type=Path, help="extra blocked names, one per line, kept outside the repository")
    a = ap.parse_args(argv)
    n, found = scan_repo(a.root, a.terms)
    print("\n".join([*found, f"{len(found)} findings in {n} files"]))
    return 1 if found or not n else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
