"""Compatibility entry point for the packaged soccer_lsd module."""
import sys

if __package__:
    from .joinestimate import soccer_lsd as _implementation
else:
    from joinestimate import soccer_lsd as _implementation

if __name__ == "__main__":
    if __package__:
        from .analysis.lsd_audit.detector_demo import main1
    else:
        from analysis.lsd_audit.detector_demo import main1
    main1()
else:
    sys.modules[__name__] = _implementation
