"""Independent checks for optional shared-curve priors and observation isolation."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize._numdiff import approx_derivative

from joinestimate import utils
from joinestimate.solver import shared_pitch_width
from joinestimate.solver.lens_regularization import (LensPhysicalValidityError, LensRegularization,
                                                     PHYSICAL_Q_LIMIT, curve_matrices, validate_config)
from joinestimate.sources import SOLVER_SOURCES


RESOLUTION = (1080, 1920)
VARIABLES = ("focal_over_height", "fovy_rad")


def saved_problem(variable="fovy_rad"):
    cameras = np.array([[.3, -.2, 1.38], [.4, -.16, 1.4], [.5, -.22, 1.36]])
    tripod = np.array([.2, 92.5, -18.9, .02])
    factor = curve_matrices([.7], RESOLUTION, variable)[0][0, -1]
    polynomial = np.array([[0., 0., 0., -.144/factor]])
    ids = np.array([1, 28, 24])
    xy = np.asarray(utils.keypoint_world_coords_2D)[ids]
    world = np.column_stack((xy, np.zeros(len(xy))))
    parsed = [utils.parse_params(RESOLUTION, row, tripod, polynomial, distortion_variable=variable)
              for row in cameras]
    pixels = [utils.project(world, *camera) + [.3*i, -.2*i] for i, camera in enumerate(parsed)]
    kw = dict(camera_params_init=cameras, tripod_params_init=tripod, distort_params_init=polynomial,
              distortion_variable=variable, resolution=RESOLUTION,
              update_camera_params=True, update_tripod_params=True, update_distort_params=True,
              gb_matching_dict=dict(pts3d=[world, world[:0], world],
                                    pts2d=[pixels[0]+.2, pixels[1][:0], pixels[2]],
                                    kpidx=[ids, ids[:0], ids]),
              loc_matching_dict={(2, 1): (pixels[2], pixels[1]), (0, 1): (pixels[0], pixels[1])},
              paired_lines_lst=[{"Middle line": {"3d_line": np.array([[0., -34., 0.], [0., 34., 0.]]),
                                                  "2d_pts": pixels[0][:2]+[2., 0.]}}, {}, {}],
              line_points_total_weights=.25)
    return dict(frame_ids=[11, 6, 22], estimate_kwargs=kw,
                loc_residual_weights={(2, 1): np.array([1., .1, 0.]), (0, 1): np.array([.4, .7, 1.])})


class LensRegularizationTests(unittest.TestCase):
    def run_initial(self, saved, *, partial=True, explicit=False, config=None):
        captured = {}

        def solve(fun, x0, *, jac, jac_sparsity, bounds, **kwargs):
            value = fun(x0)
            matrix = jac(x0) if callable(jac) else approx_derivative(
                fun, x0, method="2-point", sparsity=jac_sparsity, bounds=bounds)
            captured.update(x=x0.copy(), residual=value.copy(), jacobian=matrix.toarray(),
                            numerical=approx_derivative(fun, x0, method="3-point"),
                            pattern=jac_sparsity.copy())
            # Derivatives must not leave the final objective at a trial state.
            np.testing.assert_array_equal(fun(x0), value)
            return SimpleNamespace(x=x0.copy(), fun=value, cost=float(.5*(value@value)), success=True,
                                   message="test at initial point", active_mask=np.zeros(len(x0), dtype=int),
                                   nfev=1, njev=1, optimality=0.)

        options = dict(mode="joint", length_mode="joint", near_weight="base", partial_jacobian=partial)
        if explicit:
            options["lens_regularization"] = config
        with patch.object(shared_pitch_width, "least_squares", side_effect=solve):
            result = shared_pitch_width.fit(saved, **options)
        return result, captured

    def test_configuration_and_domain_validation(self):
        cfg = validate_config({})
        self.assertEqual(cfg["fovy_domain_rad"], [.11, .7])
        prior = LensRegularization(RESOLUTION, "fovy_rad", {})
        self.assertEqual(prior.q_min, -9./64.)
        self.assertAlmostEqual(prior.q_min-PHYSICAL_Q_LIMIT, 13./1728.)
        for invalid in ({"fovy_domain_rad": [0., .7]}, {"fovy_domain_rad": [.7, .11]},
                        {"fovy_domain_rad": [.1, np.pi]}, {"fovy_domain_rad": [np.nan, .7]},
                        {"inverse_radial_derivative_min": 0}, {"inverse_radial_derivative_min": 1.1},
                        {"physical_scale": np.inf}, {"curvature_sigma_px": 0},
                        {"node_count": True}, {"node_count": 4}, {"node_count": 10.5}, {"typo": 1}):
            with self.subTest(config=invalid), self.assertRaises(ValueError):
                validate_config(invalid)
        with self.assertRaises(ValueError):
            LensRegularization([0, 1920], "fovy_rad", {})
        with self.assertRaises(ValueError):
            LensRegularization(RESOLUTION, "degrees", {})

    def test_curvature_matrices_match_direct_pixel_displacement(self):
        theta = np.array([.14, .22, .4, .55, .66])
        coefficients = np.array([.0003, -.002, .005, -.02])
        radius = np.hypot(960., 540.)
        for variable in VARIABLES:
            def displacement(t):
                z = .5/np.tan(t/2.)
                k = np.polyval(coefficients, z if variable == "focal_over_height" else t)
                return radius*k*(radius/(1080*z))**2
            q, curvature = curve_matrices(theta, RESOLUTION, variable)
            np.testing.assert_allclose(radius*(q@coefficients), displacement(theta), rtol=1.e-14, atol=1.e-12)
            h = 1.e-4
            numerical = (displacement(theta+h)-2*displacement(theta)+displacement(theta-h))/h**2
            np.testing.assert_allclose(curvature@coefficients, numerical, rtol=2.e-6, atol=1.e-3)
        self.assertTrue(np.all(curve_matrices(theta, RESOLUTION, "focal_over_height")[1][:, 1] == 0))

    def test_analytic_jacobian_matches_differences_in_both_bases_and_nodal_coordinates(self):
        coefficients = np.array([.04, -.03, .02, -.5])
        for variable in VARIABLES:
            nodes = np.linspace(.2, .5, 4) if variable == "fovy_rad" else np.linspace(2., 5., 4)
            evaluation = np.vander(nodes)
            for mapping, values in ((np.eye(4), coefficients), (np.linalg.inv(evaluation), evaluation@coefficients)):
                with self.subTest(variable=variable, nodal=not np.array_equal(mapping, np.eye(4))):
                    prior = LensRegularization(RESOLUTION, variable, {}, coefficient_map=mapping)
                    numerical = approx_derivative(prior.residual, values, method="3-point", rel_step=1.e-6)
                    np.testing.assert_allclose(prior.jacobian(values), numerical, rtol=2.e-5, atol=2.e-3)
                    self.assertTrue(np.any(prior.residual(values)[:prior.config["node_count"]] > 0))

    def test_density_normalization_sigma_scaling_and_no_upper_bound(self):
        coefficients = np.array([.01, .01, .01, .1])
        costs = []
        for count in (129, 257):
            prior = LensRegularization(RESOLUTION, "fovy_rad", {"node_count": count})
            self.assertAlmostEqual(prior.sqrt_weights@prior.sqrt_weights, 1., places=14)
            costs.append(prior.audit(coefficients)["smoothness_cost"])
        self.assertLess(abs(costs[0]/costs[1]-1.), .001)
        half_sigma = LensRegularization(RESOLUTION, "fovy_rad", {"curvature_sigma_px": 500.})
        self.assertAlmostEqual(half_sigma.audit(coefficients)["smoothness_cost"], 4*costs[1], places=11)
        physical_only = LensRegularization(RESOLUTION, "fovy_rad", {"curvature_sigma_px": None})
        np.testing.assert_array_equal(physical_only.residual(coefficients*1.e4), 0.)
        self.assertEqual(physical_only.row_count, 257)
        self.assertTrue(physical_only.audit(coefficients*1.e4)["continuous_inverse_coverage_valid"])

    def test_gamma_target_is_separate_from_the_actual_inverse_coverage_limit(self):
        prior = LensRegularization(RESOLUTION, "fovy_rad", {})
        factor = curve_matrices([.7], RESOLUTION, "fovy_rad")[0][0, -1]
        for target, valid, target_met in ((prior.q_min+1.e-6, True, True),
                                           ((prior.q_min+PHYSICAL_Q_LIMIT)/2, True, False),
                                           (PHYSICAL_Q_LIMIT-1.e-4, False, False)):
            audit = prior.audit(np.array([0., 0., 0., target/factor]))
            self.assertAlmostEqual(audit["minimum_q"], target, places=12)
            self.assertEqual(audit["continuous_inverse_coverage_valid"], valid)
            self.assertEqual(audit["inverse_derivative_target_met"], target_met)
            if valid:
                prior.require_inverse_coverage(audit)
                t = (audit["minimum_observed_corner_radial_derivative"]-1.)/3.
                self.assertAlmostEqual(t*(1+t)**2, target, places=12)
            else:
                with self.assertRaises(LensPhysicalValidityError) as failure:
                    prior.require_inverse_coverage(audit)
                self.assertIs(failure.exception.audit, audit)

    def test_continuous_audit_finds_failure_between_penalty_nodes(self):
        prior = LensRegularization(RESOLUTION, "fovy_rad", {"node_count": 5})
        coefficients = np.array([0., 1000., -660., 107.4])
        self.assertTrue(np.all(prior.q_matrix@coefficients > 0))
        audit = prior.audit(coefficients)
        self.assertFalse(audit["continuous_inverse_coverage_valid"])
        self.assertTrue(.30 < audit["minimum_q_fovy_rad"] < .36)
        self.assertGreater(audit["validation_node_count"], prior.config["node_count"])

    def test_disabled_keyword_is_exact_and_does_not_add_report_or_rows(self):
        saved = saved_problem()
        default, old = self.run_initial(saved)
        explicit, new = self.run_initial(saved, explicit=True, config=None)
        for name in ("x", "residual", "jacobian"):
            np.testing.assert_array_equal(old[name], new[name])
        for first, second in zip(default[0], explicit[0], strict=True):
            np.testing.assert_array_equal(first, second)
        self.assertNotIn("lens_regularization", default[1])
        self.assertEqual(default[1]["residual_count"], len(old["residual"]))

    def test_fit_appends_analytic_rows_without_changing_observations_or_weights(self):
        for variable in VARIABLES:
            saved = saved_problem(variable)
            original = copy.deepcopy(saved)
            _, disabled = self.run_initial(saved)
            partial_result, partial = self.run_initial(saved, explicit=True, config={})
            full_result, full = self.run_initial(saved, partial=False, explicit=True, config={})
            count = len(disabled["residual"])
            np.testing.assert_array_equal(partial["residual"][:count], disabled["residual"])
            np.testing.assert_allclose(partial["jacobian"], full["jacobian"], rtol=2.e-5, atol=3.e-3)
            np.testing.assert_allclose(partial["jacobian"], partial["numerical"], rtol=3.e-4, atol=3.e-2)
            np.testing.assert_array_equal(partial["residual"], full["residual"])
            columns = slice(13, 17)  # Three PTZ rows, tripod, then the four nodal lens values.
            extra = partial["jacobian"][count:]
            np.testing.assert_array_equal(extra[:, :columns.start], 0.)
            np.testing.assert_array_equal(extra[:, columns.stop:], 0.)
            self.assertTrue(np.any(extra[:, columns] != 0))
            report = partial_result[1]
            self.assertEqual(report["observation_residual_count"], count)
            self.assertEqual(report["residual_count"], count+514)
            self.assertEqual(report["lens_regularization"]["config"], validate_config({}))
            self.assertTrue(report["lens_regularization"]["continuous_inverse_coverage_valid"])
            self.assertFalse(report["lens_regularization"]["inverse_derivative_target_met"])
            self.assertEqual(report["lens_regularization"]["observed_fovy_outside_deployment_domain_count"], 0)
            self.assertAlmostEqual(sum(report["block_costs"].values()), report["cost"], places=7)
            for edge in saved["loc_residual_weights"]:
                np.testing.assert_array_equal(saved["loc_residual_weights"][edge], original["loc_residual_weights"][edge])
            for label, mark in saved["estimate_kwargs"]["paired_lines_lst"][0].items():
                for key in mark:
                    np.testing.assert_array_equal(mark[key], original["estimate_kwargs"]["paired_lines_lst"][0][label][key])

    def test_fit_rejects_unsupported_model_and_sources_capture_prior(self):
        saved = saved_problem()
        saved["estimate_kwargs"]["distort_params_init"] = np.array([[.02]])
        with self.assertRaisesRegex(ValueError, "single-k1 cubic"):
            shared_pitch_width.fit(saved, lens_regularization={})
        self.assertIn("joinestimate/solver/lens_regularization.py", SOLVER_SOURCES)


if __name__ == "__main__":
    unittest.main()
