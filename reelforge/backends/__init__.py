import importlib as _importlib

from .base import BackendError, JobSpec, RenderBackend, RenderResult, StartEndFrameSpec

__all__ = ['BackendError', 'JobSpec', 'RenderBackend', 'RenderResult', 'StartEndFrameSpec']
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
