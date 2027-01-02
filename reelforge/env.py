from __future__ import annotations

import http.client
import ipaddress
import os
import socket
import subprocess
import sys
import urllib.parse
import urllib.request
from contextlib import suppress
from pathlib import Path


def env_get(suffix: str, default: str | None=None) -> str | None:
    return v if (v := os.environ.get(f'REELFORGE_{suffix}')) is not None else v if (v := os.environ.get(f'FRAMECRAFT_{suffix}')) is not None else default
PROFILES, LOW_UP_TO, CGROUP = (('auto', 'standard', 'low'), 6 * 1024 ** 3, Path('/sys/fs/cgroup/memory.max'))
_low: bool | None = None
def host() -> int | None:
    if sys.platform == 'win32':
        import ctypes
        class Status(ctypes.Structure):
            _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32), *((n, ctypes.c_uint64) for n in ('total', 'free', 'p1', 'p2', 'v1', 'v2', 'x'))]
        return ((s := Status(length=ctypes.sizeof(Status))), s.total if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)) else None)[-1]
    try:
        return os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE')
    except (ValueError, OSError):
        return None
def container() -> int | None:
    try:
        return int(CGROUP.read_text(encoding='ascii'))
    except (OSError, ValueError):
        return None
def usable() -> int | None:
    return min((x for x in (host(), container()) if x), default=None)
def use(profile: str) -> bool:
    global _low
    if profile not in PROFILES:
        raise ValueError(f"unknown memory profile {profile!r}, choose from {', '.join(PROFILES)}")
    _low = profile == 'low' or (profile == 'auto' and (usable() or LOW_UP_TO + 1) <= LOW_UP_TO)
    return _low
def low() -> bool:
    return use('auto') if _low is None else _low
def describe() -> str:
    return ((size := usable()), (limit := (', limited by the container' if size and size == container() else '')), f"{('low' if low() else 'standard')}, " +
      f"{(f'{size / 1024 ** 3:.1f} GiB usable' if size else 'size unknown')}" + f'{limit}')[-1]
def add_option(parser) -> None:
    parser.add_argument('--memory-profile', choices=PROFILES, default='auto', help='low: one step at a time, for 6 GiB or less; auto looks at the machine and its container')
if os.name == 'nt':
    import ctypes
    from ctypes import wintypes
    class _Entry(ctypes.Structure):
        _fields_ = [('dwSize', wintypes.DWORD), ('cntUsage', wintypes.DWORD), ('pid', wintypes.DWORD), ('heap', ctypes.c_void_p), ('module', wintypes.DWORD), ('threads',
          wintypes.DWORD), ('parent', wintypes.DWORD), ('priority', wintypes.LONG), ('flags', wintypes.DWORD), ('name', wintypes.WCHAR * 260)]
    _kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    _kernel.CreateToolhelp32Snapshot.argtypes, _kernel.CreateToolhelp32Snapshot.restype = ((wintypes.DWORD, wintypes.DWORD), wintypes.HANDLE)
    _kernel.Process32FirstW.argtypes = _kernel.Process32NextW.argtypes = (wintypes.HANDLE, ctypes.POINTER(_Entry))
    _kernel.OpenProcess.argtypes, _kernel.OpenProcess.restype = ((wintypes.DWORD, wintypes.BOOL, wintypes.DWORD), wintypes.HANDLE)
    _kernel.GetProcessTimes.argtypes = (wintypes.HANDLE, *[ctypes.POINTER(wintypes.FILETIME)] * 4)
    _kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    def _table() -> list[tuple[int, int]]:
        snapshot = _kernel.CreateToolhelp32Snapshot(2, 0)
        if snapshot == wintypes.HANDLE(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            e, rows = (_Entry(dwSize=ctypes.sizeof(_Entry)), [])
            more = _kernel.Process32FirstW(snapshot, ctypes.byref(e))
            while more:
                _ = (rows.append((e.pid, e.parent)), (more := _kernel.Process32NextW(snapshot, ctypes.byref(e))))
            return rows
        finally:
            _kernel.CloseHandle(snapshot)
    def _born(pid: int) -> int | None:
        if not (h := _kernel.OpenProcess(4096, False, pid)):
            return None
        try:
            return ((t := [wintypes.FILETIME() for _ in range(4)]), t[0].dwHighDateTime << 32 | t[0].dwLowDateTime if _kernel.GetProcessTimes(h, *map(ctypes.byref, t)) else None)[
              -1]
        finally:
            _kernel.CloseHandle(h)
    def _is_child(pid: int, parent: int) -> bool:
        a, b = (_born(parent), _born(pid))
        return a is not None and b is not None and (a <= b)
else:
    def _table() -> list[tuple[int, int]]:
        if os.path.isdir('/proc/self'):
            rows = []
            for d in os.listdir('/proc'):
                with suppress(OSError, ValueError, IndexError):
                    rows.append((int(d), int(Path('/proc', d, 'stat').read_text(errors='replace').rpartition(')')[2].split()[1])))
            return rows
        return ((out := subprocess.run(['ps', '-A', '-o', 'pid=', '-o', 'ppid='], capture_output=True, stdin=subprocess.DEVNULL, timeout=10).stdout), [(int(a), int(b)) for a, b in
          (r.split() for r in out.decode().splitlines())])[-1]
    def _is_child(pid: int, parent: int) -> bool:
        return True
def below(pid: int) -> list[int]:
    rows, found = (_table(), [pid])
    for parent in found:
        found += [a for a, b in rows if b == parent and a not in found and _is_child(a, parent)]
    return found[1:]
LOCAL_HOSTS, _CGNAT = (frozenset({'localhost', '127.0.0.1', '::1'}), ipaddress.ip_network('100.64.0.0/10'))
class SSRFError(OSError):
    pass
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None
def is_local_host(host: str) -> bool:
    return (host or '').strip().lower().strip('[]') in LOCAL_HOSTS
def is_local(url: str) -> bool:
    host = (urllib.parse.urlsplit(url).hostname or '').lower()
    if host == 'localhost':
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_unspecified
def validate_ip(ip_str: str, *, allow_local: bool=False) -> None:
    ip = ipaddress.ip_address(ip_str)
    ip = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None else ip
    if ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        raise SSRFError(f'blocked restricted IP {ip}')
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT:
        raise SSRFError(f'blocked CGNAT IP {ip}')
    if allow_local:
        if ip.is_loopback:
            return
        raise SSRFError(f'local host resolved to non-loopback IP {ip}')
    if ip.is_reserved or ip.is_private or ip.is_loopback or (not ip.is_global):
        raise SSRFError(f'blocked non-global IP {ip}')
def _resolve_and_connect(host: str, port: int, timeout: float | None, source_address) -> socket.socket:
    _ = ((allow_local := is_local_host(host)), (infos := socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)))
    if not infos:
        raise OSError(f'could not resolve {host}')
    _ = ([validate_ip(sa[0], allow_local=allow_local) for _, _, _, _, sa in infos], (last_err := None))
    for af, socktype, proto, _, sa in infos:
        sock = None
        try:
            return ((sock := socket.socket(af, socktype, proto)), sock.settimeout(timeout) if timeout is not socket._GLOBAL_DEFAULT_TIMEOUT and timeout is not None else None,
              sock.bind(source_address) if source_address else None, sock.connect(sa), sock)[-1]
        except OSError as e:
            _ = ((last_err := e), sock.close() if sock is not None else None)
    raise last_err or OSError(f'connection failed for {host}:{port}')
def _validate_host_ips(host: str, port: int, *, allow_local: bool) -> None:
    infos = socket.getaddrinfo(host, port, 0, socket.SOCK_STREAM)
    if not infos:
        raise OSError(f'could not resolve {host}')
    _ = [validate_ip(sa[0], allow_local=allow_local) for _, _, _, _, sa in infos]
class SafeHTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        _ = (_validate_host_ips(self._tunnel_host, self._tunnel_port or 80, allow_local=False) if self._tunnel_host else None, setattr(self, 'sock', _resolve_and_connect(
          self.host, self.port, self.timeout, self.source_address)), self._tunnel() if self._tunnel_host else None)
class SafeHTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        _ = (_validate_host_ips(self._tunnel_host, self._tunnel_port or 443, allow_local=False) if self._tunnel_host else None, (sock := _resolve_and_connect(self.host, self.port,
          self.timeout, self.source_address)))
        if self._tunnel_host:
            _ = (setattr(self, 'sock', sock), self._tunnel(), (server_hostname := self._tunnel_host))
        else:
            server_hostname = self.host
        self.sock = self._context.wrap_socket(sock, server_hostname=server_hostname)
class SafeHTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req):
        return self.do_open(SafeHTTPConnection, req)
class SafeHTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req):
        return self.do_open(SafeHTTPSConnection, req, context=self._context)
def safe_opener(*extra_handlers, ignore_proxy: bool=False) -> urllib.request.OpenerDirector:
    return ((handlers := ([urllib.request.ProxyHandler({})] if ignore_proxy else [])), handlers.extend((SafeHTTPHandler(), SafeHTTPSHandler(), NoRedirect(), *extra_handlers)),
      urllib.request.build_opener(*handlers))[-1]
build_safe_opener = safe_opener
def urlopen_safe(url_or_req: str | urllib.request.Request, *, timeout: float=60.0):
    return safe_opener().open(url_or_req, timeout=timeout)
