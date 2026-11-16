"""Compatibility imports for the VirtualAds projection and rendering scripts."""
if __package__:
    from .joinestimate.geometry.pitch_result import (
        NOMINAL_CIRCLES, ResultPitch, arc_angles, legacy_resize, physical_wireframe, subdivide,
    )
else:
    from joinestimate.geometry.pitch_result import (
        NOMINAL_CIRCLES, ResultPitch, arc_angles, legacy_resize, physical_wireframe, subdivide,
    )

__all__ = ["NOMINAL_CIRCLES", "ResultPitch", "arc_angles", "legacy_resize", "physical_wireframe", "subdivide"]
