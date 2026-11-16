"""Compatibility imports for callers supplying reviewed corner observations."""
if __package__:
    from .joinestimate.solver.corner_constraints import (
        CORNER_IDS, make_tripod_prior, read_corner_readings, replace_corner_observations,
        tripod_prior_residual,
    )
else:
    from joinestimate.solver.corner_constraints import (
        CORNER_IDS, make_tripod_prior, read_corner_readings, replace_corner_observations,
        tripod_prior_residual,
    )

__all__ = [
    "CORNER_IDS", "make_tripod_prior", "read_corner_readings", "replace_corner_observations",
    "tripod_prior_residual",
]
