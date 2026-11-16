"""Compatibility entry point for the packaged calibration_api module."""
import sys

if __package__:
    from .joinestimate import calibration_api as _implementation
else:
    from joinestimate import calibration_api as _implementation

sys.modules[__name__] = _implementation
