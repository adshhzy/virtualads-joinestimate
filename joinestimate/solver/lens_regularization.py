"""Optional physical coverage and curvature priors for a shared cubic k1 curve.

These rows describe a fixed deployment FOV interval, independently of the
observed cameras. They never rescale or replace image observations. The lower
bound is a soft fitting penalty; a separate continuous-domain check rejects a
result whose central inverse branch cannot cover the observed image corners.
"""
from collections.abc import Mapping

import numpy as np
from scipy.optimize import brentq, minimize_scalar

from ..geometry.distortion_curve import validate_distortion_variable


PHYSICAL_Q_LIMIT = -4. / 27.
DEFAULTS = dict(fovy_domain_rad=(.11, .70), inverse_radial_derivative_min=.25,
                physical_scale=1.e5, curvature_sigma_px=1000., node_count=257)


def validate_config(config):
    """Return an owned, JSON-compatible configuration with explicit units."""
    if not isinstance(config, Mapping):
        raise ValueError("lens_regularization must be a configuration mapping or None")
    unknown = set(config) - DEFAULTS.keys()
    if unknown:
        raise ValueError(f"Unknown lens regularization options: {sorted(unknown)}")
    values = dict(DEFAULTS, **config)
    domain = np.asarray(values["fovy_domain_rad"], dtype=np.float64)
    if (domain.shape != (2,) or not np.isfinite(domain).all()
            or not 0. < domain[0] < domain[1] < np.pi):
        raise ValueError("fovy_domain_rad requires 0 < lower < upper < pi in full vertical radians")
    values["fovy_domain_rad"] = domain.tolist()
    for name in ("inverse_radial_derivative_min", "physical_scale", "curvature_sigma_px"):
        value = values[name]
        if name == "curvature_sigma_px" and value is None:
            continue
        if isinstance(value, (bool, np.bool_)) or not np.isscalar(value):
            raise ValueError(f"{name} must be a finite positive scalar")
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite positive scalar")
        values[name] = value
    if values["inverse_radial_derivative_min"] > 1.:
        raise ValueError("inverse_radial_derivative_min must be in (0, 1]")
    count = values["node_count"]
    if isinstance(count, (bool, np.bool_)) or not isinstance(count, (int, np.integer)) or count < 5:
        raise ValueError("node_count must be an integer of at least five")
    values["node_count"] = int(count)
    return values


def curve_matrices(theta, resolution, variable):
    """Return raw-coefficient matrices for q and d''(theta), in descending powers.

    q = k1 * (R/f)^2, d = R*q; d'' is in native pixels per radian squared.
    The focal basis simplifies before differentiating to avoid cancellation of
    its exactly constant displacement term.
    """
    validate_distortion_variable(variable)
    theta = np.asarray(theta, dtype=np.float64).reshape(-1)
    height, width = np.asarray(resolution, dtype=np.float64)
    rho = np.hypot(width/2., height/2.) / height
    z = .5 / np.tan(.5 * theta)
    dz = -(z*z + .25)
    ddz = 2.*z*(z*z + .25)
    inverse2 = z**-2
    dinverse2 = -2.*dz/z**3
    ddinverse2 = 6.*dz**2/z**4 - 2.*ddz/z**3
    if variable == "focal_over_height":
        basis = np.column_stack((z, np.ones_like(z), 1./z, inverse2))
        curvature = np.column_stack((ddz, np.zeros_like(z),
                                     2.*dz**2/z**3-ddz/z**2, ddinverse2))
    else:
        polynomial = np.column_stack((theta**3, theta**2, theta, np.ones_like(theta)))
        first = np.column_stack((3.*theta**2, 2.*theta, np.ones_like(theta), np.zeros_like(theta)))
        second = np.column_stack((6.*theta, 2.*np.ones_like(theta), np.zeros_like(theta), np.zeros_like(theta)))
        basis = inverse2[:, None] * polynomial
        curvature = (ddinverse2[:, None]*polynomial + 2.*dinverse2[:, None]*first
                     + inverse2[:, None]*second)
    return rho**2*basis, height*rho**3*curvature


class LensPhysicalValidityError(RuntimeError):
    """A fitted curve cannot invert every observed corner over the deployment domain."""
    def __init__(self, audit):
        self.audit = audit
        super().__init__(f"Lens curve fails deployment-domain inverse coverage: "
                         f"min q={audit['minimum_q']:.12g} at fovy="
                         f"{audit['minimum_q_fovy_rad']:.12g}; must be > {PHYSICAL_Q_LIMIT:.12g}")


class LensRegularization:
    """Small analytic residual/Jacobian block in raw or fixed nodal coordinates."""
    def __init__(self, resolution, variable, config, *, coefficient_map=None):
        self.config = validate_config(config)
        self.variable = validate_distortion_variable(variable)
        resolution = np.asarray(resolution, dtype=np.float64)
        if resolution.shape != (2,) or not np.isfinite(resolution).all() or np.any(resolution <= 0):
            raise ValueError("Lens regularization requires positive finite [height, width]")
        self.resolution = resolution.copy()
        self.coefficient_map = np.eye(4) if coefficient_map is None else np.array(coefficient_map, dtype=float, copy=True)
        if self.coefficient_map.shape != (4, 4) or not np.isfinite(self.coefficient_map).all():
            raise ValueError("A finite 4x4 cubic coefficient map is required")
        self.theta = np.linspace(*self.config["fovy_domain_rad"], self.config["node_count"])
        weights = np.ones(len(self.theta)) / (len(self.theta)-1)
        weights[[0, -1]] *= .5
        self.sqrt_weights = np.sqrt(weights)
        q, curvature = curve_matrices(self.theta, self.resolution, self.variable)
        self.q_matrix = q @ self.coefficient_map
        length = self.theta[-1] - self.theta[0]
        sigma = self.config["curvature_sigma_px"]
        self.smooth_matrix = (np.empty((0, 4)) if sigma is None else
                              self.sqrt_weights[:, None] * (length**2/sigma) * (curvature @ self.coefficient_map))
        gamma = self.config["inverse_radial_derivative_min"]
        self.q_min = ((gamma-1.)/3.) * ((gamma+2.)/3.)**2
        self.physical_factors = self.config["physical_scale"] * self.sqrt_weights
        self.row_count = len(self.theta) + len(self.smooth_matrix)

    def _values(self, values):
        values = np.asarray(values, dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("A finite four-element cubic distortion block is required")
        return values

    def residual(self, values):
        values = self._values(values)
        q = self.q_matrix @ values
        physical = self.physical_factors * np.maximum(self.q_min-q, 0.)
        return np.r_[physical, self.smooth_matrix @ values]

    def jacobian(self, values):
        values = self._values(values)
        active = self.q_matrix @ values < self.q_min
        physical = -self.physical_factors[:, None] * active[:, None] * self.q_matrix
        return np.vstack((physical, self.smooth_matrix))

    def _extrema(self, coefficients):
        """Validate between penalty nodes using stationary roots and dense bracketing."""
        lo, hi = self.config["fovy_domain_rad"]
        count = max(4097, 16*(self.config["node_count"]-1)+1)
        grid = np.linspace(lo, hi, count)

        def q(theta):
            matrix, _ = curve_matrices(np.atleast_1d(theta), self.resolution, self.variable)
            value = matrix @ coefficients
            return float(value[0]) if np.ndim(theta) == 0 else value

        candidates = [lo, hi]
        if self.variable == "focal_over_height":
            a, _, c, d = coefficients
            stationary = np.trim_zeros(np.array([a, 0., -c, -2.*d]), "f")
            if len(stationary) > 1:
                for root in np.roots(stationary):
                    if abs(root.imag) <= 1.e-9 * max(1., abs(root.real)) and root.real > 0:
                        angle = float(2.*np.arctan(.5/root.real))
                        if lo < angle < hi:
                            candidates.append(angle)
        else:
            derivative = np.polyder(coefficients)

            def stationary(theta):
                return 2.*np.polyval(coefficients, theta) + np.polyval(derivative, theta)*np.sin(theta)

            signs = stationary(grid)
            for index in np.flatnonzero(signs[:-1]*signs[1:] < 0):
                candidates.append(float(brentq(stationary, grid[index], grid[index+1], xtol=1.e-14)))
        # Also inspect actual q extrema, including roots that lie exactly on a
        # sample or nearly repeated stationary roots without a robust sign change.
        sampled = q(grid)
        candidates.extend((float(grid[int(np.argmin(sampled))]), float(grid[int(np.argmax(sampled))])))
        if np.ptp(sampled) > 0:
            for sign in (1., -1.):
                values = sign*sampled
                indices = np.flatnonzero((values[1:-1] < values[:-2]) & (values[1:-1] <= values[2:])) + 1
                for index in indices:
                    result = minimize_scalar(lambda theta: sign*q(theta), bounds=(grid[index-1], grid[index+1]),
                                             method="bounded", options={"xatol": 1.e-14})
                    candidates.append(float(result.x))
        candidates = np.unique(candidates)
        evaluated = q(candidates)
        low, high = int(np.argmin(evaluated)), int(np.argmax(evaluated))
        return float(evaluated[low]), float(candidates[low]), float(evaluated[high]), count

    def audit(self, values):
        values = self._values(values)
        coefficients = self.coefficient_map @ values
        minimum, angle, maximum, count = self._extrema(coefficients)
        valid = bool(np.isfinite(minimum) and minimum > PHYSICAL_Q_LIMIT)
        inverse_derivative = None
        if valid:
            if minimum == 0:
                a = 0.
            else:
                bracket = (-1./3., 0.) if minimum < 0 else (0., max(1., minimum))
                a = brentq(lambda x: x*(1.+x)**2-minimum, *bracket, xtol=1.e-14)
            inverse_derivative = float(1.+3.*a)
        residual = self.residual(values)
        n = len(self.theta)
        return dict(config=dict(self.config), distortion_variable=self.variable,
                    q_target_min=float(self.q_min), physical_q_limit=PHYSICAL_Q_LIMIT,
                    minimum_q=minimum, minimum_q_fovy_rad=angle, maximum_q=maximum,
                    continuous_inverse_coverage_valid=valid,
                    minimum_observed_corner_radial_derivative=inverse_derivative,
                    inverse_derivative_target_met=bool(valid and minimum >= self.q_min),
                    target_q_shortfall=float(max(self.q_min-minimum, 0.)),
                    validation_method="endpoints_dense_grid_stationary_refinement", validation_node_count=count,
                    physical_cost=float(.5*(residual[:n] @ residual[:n])),
                    smoothness_cost=float(.5*(residual[n:] @ residual[n:])),
                    residual_count=self.row_count,
                    quadrature="normalized_trapezoid", curvature_normalization="domain_length_rad_squared",
                    no_positive_distortion_upper_bound=True)

    @staticmethod
    def require_inverse_coverage(audit):
        if not audit["continuous_inverse_coverage_valid"]:
            raise LensPhysicalValidityError(audit)
