"""Explicit variables for shared distortion polynomials (descending powers).

Unlabelled historical coefficients always mean focal/height. FOV coefficients
require the explicit ``fovy_rad`` label wherever they are evaluated or saved.
The two polynomial families are not related by a coefficient-only conversion.
"""
import numpy as np


DISTORTION_VARIABLES = ("focal_over_height", "fovy_rad")


def validate_distortion_variable(variable):
    if not isinstance(variable, str) or variable not in DISTORTION_VARIABLES:
        raise ValueError(f"Unknown distortion variable {variable!r}; choose {DISTORTION_VARIABLES}")
    return variable


def distortion_abscissa(fovy, variable="focal_over_height"):
    """Evaluate the variable from full vertical FOV in radians, without refitting."""
    validate_distortion_variable(variable)
    fovy = np.asarray(fovy)
    return .5 / np.tan(.5 * fovy) if variable == "focal_over_height" else fovy
