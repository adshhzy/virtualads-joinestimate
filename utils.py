"""Compatibility entry point for the packaged utils module."""
import sys

if __package__:
    from .joinestimate import utils as _implementation
else:
    from joinestimate import utils as _implementation

sys.modules[__name__] = _implementation
