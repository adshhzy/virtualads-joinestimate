"""Compatibility entry point for the packaged soccer_lsd module."""
import sys

if __package__:
    from .joinestimate import soccer_lsd as _implementation
else:
    from joinestimate import soccer_lsd as _implementation

if __name__ == "__main__":
    _implementation.main1()
else:
    sys.modules[__name__] = _implementation
