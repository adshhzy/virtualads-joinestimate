"""Compatibility entry point for the packaged joint_refine_estimate module."""
import sys

if __package__:
    from .joinestimate import joint_refine_estimate as _implementation
else:
    from joinestimate import joint_refine_estimate as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
