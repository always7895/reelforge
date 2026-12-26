"""ReelForge: video production engine with cloud, local and programmatic backends. No local GPU is required."""
__version__ = "6.0.0"


def requirement(extra: str = "") -> str:
    """What to give pip. The package is not on PyPI yet, so it is always the tagged source of this version."""
    return f'"reelforge{f"[{extra}]" if extra else ""} @ git+https://github.com/always7895/reelforge.git@v{__version__}"'


def __getattr__(name: str):
    """PEP 562 lazy export so `reelforge doctor` never imports numpy/cv2/pydantic on broken installs."""
    if name == "Studio":
        from reelforge.api import Studio
        return Studio
    raise AttributeError(f"module 'reelforge' has no attribute {name!r}")
