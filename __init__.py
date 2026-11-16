"""Expose the runtime API when the complete checkout is embedded as a package."""
from . import joinestimate as _runtime
from .joinestimate import __all__


def __getattr__(name):
    if name in __all__:
        return getattr(_runtime, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
