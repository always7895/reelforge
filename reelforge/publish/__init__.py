import importlib as _importlib

from .base import Meta, PublishError, PublishResult, SocialPublisher
from .package import publish_all
from .platforms import PLATFORMS

__all__ = ['PLATFORMS', 'Meta', 'PublishError', 'PublishResult', 'SocialPublisher', 'publish_all']
def __getattr__(_n: str):
    from reelforge import _ALIASES
    _f = f'{__name__}.{_n}'
    if _f in _ALIASES:
        return _importlib.import_module(_f)
    raise AttributeError(_n)
