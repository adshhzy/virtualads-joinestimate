"""Compatibility entry point for the packaged viz_compare_frames module."""
import sys

if __package__:
    from .joinestimate import viz_compare_frames as _implementation
else:
    from joinestimate import viz_compare_frames as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
