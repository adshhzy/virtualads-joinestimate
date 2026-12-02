"""Polynomial zoom variables have explicit units and survive every solver path."""
import copy
import inspect
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import csr_matrix, hstack

from joinestimate import utils
from joinestimate.calibration_api import calibrate_keyframes
from joinestimate.geometry.distortion_curve import distortion_abscissa, validate_distortion_variable
from joinestimate.solver.observations import camera_params_from_K_w2c
from joinestimate.solver.partial_numeric_jacobian import PartialNumericJacobian
from joinestimate.solver.problem import OfflineProblem, nodal_distortion
from joinestimate.solver.shared_pitch_width import (WidthGeometry, frozen_near_rows,
                                                   local_row_scales, stage2_problem)


VARIABLES = ("focal_over_height", "fovy_rad")


def _saved_problem(variable="fovy_rad"):
    cameras = np.array([[.30, -.20, 1.38], [.44, -.16, 1.40], [.62, -.22, 1.36]])
    tripod = np.array([.2, 92.5, -18.9, .02])
    polynomial = np.array([[.06, -.04, .02, .015], [-.003, .002, -.001, .001]])
    if variable == "focal_over_height":
        polynomial = np.array([[.0002, -.002, .008, .01], [.00001, -.0001, .0003, -.001]])
    ids = np.array([1, 51, 24])
    xy = np.asarray(utils.keypoint_world_coords_2D)[ids]
    world = np.column_stack((xy, np.zeros(len(xy))))
    parsed = [utils.parse_params([1080, 1920], c, tripod, polynomial,
                                distortion_variable=variable) for c in cameras]
    pixels = [utils.project(world, *camera) + [i*.4, -i*.7]
              for i, camera in enumerate(parsed)]
    middle = np.array([[0., -34., 0.], [0., 34., 0.]])
    near = np.array([[-52.5, 34., 0.], [52.5, 34., 0.]])
    along_middle = np.array([[0., -25., 0.], [0., -10., 0.], [0., 12., 0.]])
    along_near = np.array([[-10., 34., 0.], [0., 34., 0.], [10., 34., 0.]])
    marks = [{
        "Middle line": {"3d_line": middle, "2d_pts": utils.project(along_middle, *parsed[0]) + [2., -1.]},
        "Side line bottom": {"3d_line": near, "2d_pts": utils.project(along_near, *parsed[0]) + [.5, 1.],
                             "support_bin_count": 3, "paint_sigma_px": np.full(3, .8),
                             "paint_contrast": np.full(3, 24.), "independent_span_px": np.full(3, 50.)},
    }, {}, {}]
    graph = {(2, 1): (pixels[2], pixels[1]), (0, 1): (pixels[0], pixels[1])}
    kw = dict(
        camera_params_init=cameras, tripod_params_init=tripod, distort_params_init=polynomial,
        distortion_variable=variable, resolution=[1080, 1920],
        update_camera_params=True, update_tripod_params=True, update_distort_params=True,
        gb_matching_dict=dict(pts3d=[world, world[:0], world],
                              pts2d=[pixels[0] + .3, pixels[1][:0], pixels[2]],
                              kpidx=[ids, ids[:0], ids]),
        loc_matching_dict=graph, paired_lines_lst=marks, line_points_total_weights=.25,
    )
    return dict(frame_ids=[11, 6, 22], estimate_kwargs=kw, lower_sampling="coherent",
                loc_residual_weights={(2, 1): np.array([1., .1, 0.]), (0, 1): np.array([.4, .7, 1.])},
                pitch_width_options=dict(mode="joint", width_m=68., length_mode="joint", length_m=105.,
                                         near_weight="strong"))


class DistortionVariableTests(unittest.TestCase):
    def assert_legacy_entry_uses_fovy(self, entry, kwargs, residual, *, online):
        """Exercise the real objective and final camera conversion, without an optimizer run."""
        def solve(objective, x0, *, args, **options):
            trial = x0.copy()
            trial[0] += .012
            trial[-1] += .0002
            for params in (x0, trial):
                np.testing.assert_allclose(objective(params, *args), residual(params, **kwargs),
                                           rtol=2.e-12, atol=2.e-10)
            return SimpleNamespace(x=trial)

        with patch.object(utils, "least_squares", side_effect=solve) as optimizer:
            result = entry(**kwargs, online=online)
        optimizer.assert_called_once()
        intrinsics, poses, distortions, cameras, tripod, polynomial = result[:6]
        self.assertAlmostEqual(cameras[0, 0], kwargs["camera_params_init"][0, 0] + .012)
        self.assertAlmostEqual(polynomial[-1, -1], kwargs["distort_params_init"][-1, -1] + .0002)
        for index, camera in enumerate(cameras):
            expected = utils.parse_params(kwargs["resolution"], camera, tripod, polynomial,
                                          distortion_variable="fovy_rad")
            for actual, wanted in zip((intrinsics[index], poses[index], distortions[index]), expected, strict=True):
                np.testing.assert_array_equal(actual, wanted)
            wrong_lens = utils.parse_params(kwargs["resolution"], camera, tripod, polynomial,
                                            distortion_variable="focal_over_height")[2]
            self.assertGreater(np.linalg.norm(distortions[index] - wrong_lens), .001)

    def test_abscissae_use_full_vertical_fov_in_radians_and_round_trip(self):
        angles = np.deg2rad([2., 6., 18., 42., 70.])
        np.testing.assert_array_equal(distortion_abscissa(angles, "fovy_rad"), angles)
        focal = .5 / np.tan(.5 * angles)
        np.testing.assert_array_equal(distortion_abscissa(angles), focal)
        np.testing.assert_array_equal(distortion_abscissa(angles, "focal_over_height"), focal)
        recovered = 2. * np.arctan(.5 / distortion_abscissa(angles, "focal_over_height"))
        np.testing.assert_allclose(recovered, angles, rtol=2.e-15, atol=0.)
        for variable in VARIABLES:
            self.assertEqual(validate_distortion_variable(variable), variable)
            for angle in angles:
                self.assertAlmostEqual(float(distortion_abscissa(angle, variable)),
                                       angle if variable == "fovy_rad" else .5 / np.tan(.5 * angle))

    def test_legacy_default_and_explicit_focal_model_preserve_camera_and_lens(self):
        tripod = np.array([.2, 92.5, -18.9, .02])
        polynomial = np.array([[.0002, -.002, .008, .01], [.00001, -.0001, .0003, -.001]])
        for height, width in ((1080, 1920), (720, 1280)):
            for angle in np.deg2rad([2., 6., 18., 42., 70.]):
                params = np.array([angle, -.20, 1.38])
                default = utils.parse_params([height, width], params, tripod, polynomial)
                explicit = utils.parse_params([height, width], params, tripod, polynomial,
                                              distortion_variable="focal_over_height")
                for before, after in zip(default, explicit, strict=True):
                    np.testing.assert_array_equal(before, after)
                # Independent expression used by the original implementation.
                focal = .5 * height / np.tan(.5 * angle)
                expected_K = np.array([[focal, 0., width/2.], [0., focal, height/2.], [0., 0., 1.]])
                expected_lens = np.array([np.polyval(row, focal/height) for row in polynomial])
                np.testing.assert_array_equal(default[0], expected_K)
                np.testing.assert_allclose(default[2], expected_lens, rtol=1.e-14, atol=1.e-14)

    def test_two_distortion_rows_and_constant_curves_have_correct_physical_cameras(self):
        tripod = np.array([.2, 92.5, -18.9, .02])
        params = np.array([.44, -.20, 1.38])
        polynomial = np.array([[.005, -.01, .02], [-.001, .002, -.003]])
        results = []
        for variable in VARIABLES:
            camera = utils.parse_params([1080, 1920], params, tripod, polynomial,
                                        distortion_variable=variable)
            results.append(camera)
            x = params[0] if variable == "fovy_rad" else .5/np.tan(params[0]/2.)
            np.testing.assert_allclose(camera[2], [np.polyval(row, x) for row in polynomial], rtol=1.e-14)
            recovered = camera_params_from_K_w2c(camera[0], camera[1], 1080)
            np.testing.assert_allclose(recovered, params, rtol=0., atol=1.e-14)
            # Rays return to the same native distorted pixels with either curve variable.
            pixels = np.array([[800., 500.], [1000., 620.], [1200., 450.]])
            rays, _ = utils.unproject(pixels, *camera)
            np.testing.assert_allclose(utils.project(rays, *camera), pixels, rtol=0., atol=2.e-6)
        np.testing.assert_array_equal(results[0][0], results[1][0])
        np.testing.assert_array_equal(results[0][1], results[1][1])
        self.assertGreater(np.linalg.norm(results[0][2] - results[1][2]), .001)
        for polynomial in (np.array([[.02], [-.003]]), None):
            constants = [utils.parse_params([1080, 1920], np.r_[params, .02, -.003], tripod,
                                            polynomial, distortion_variable=variable) for variable in VARIABLES]
            for first, second in zip(*constants, strict=True):
                np.testing.assert_array_equal(first, second)

    def test_unknown_variable_fails_before_solving_or_using_a_constant(self):
        saved = _saved_problem()
        kw = saved["estimate_kwargs"]
        for unknown in ("fovy", "degrees", "fx", "", None):
            with self.subTest(variable=unknown):
                with self.assertRaises(ValueError):
                    validate_distortion_variable(unknown)
                with self.assertRaises(ValueError):
                    distortion_abscissa(.3, unknown)
                with self.assertRaises(ValueError):
                    utils.parse_params(kw["resolution"], kw["camera_params_init"][0],
                                       kw["tripod_params_init"], np.array([[.02]]), distortion_variable=unknown)
                invalid = dict(saved, estimate_kwargs=dict(kw, distortion_variable=unknown))
                with self.assertRaises(ValueError):
                    OfflineProblem(invalid)

    def test_missing_snapshot_tag_defaults_to_focal_and_frozen_curve_is_preserved(self):
        for variable in VARIABLES:
            saved = _saved_problem(variable)
            kw = saved["estimate_kwargs"]
            kw["update_distort_params"] = False
            problem = OfflineProblem(saved)
            params = problem.x0.copy()
            params[0] += .03
            camera_rows, tripod, polynomial, parsed = problem.cameras_at(params)
            np.testing.assert_array_equal(polynomial, kw["distort_params_init"])
            for row, camera in zip(camera_rows, zip(*parsed, strict=True), strict=True):
                expected = utils.parse_params(kw["resolution"], row, tripod, polynomial,
                                              distortion_variable=variable)
                for actual, wanted in zip(camera, expected, strict=True):
                    np.testing.assert_array_equal(actual, wanted)
            self.assertTrue(np.isfinite(problem.residual(params)).all())
            with self.assertRaises(ValueError):
                nodal_distortion(problem)
        legacy = _saved_problem("focal_over_height")
        tagged = OfflineProblem(legacy)
        legacy["estimate_kwargs"].pop("distortion_variable")
        untagged = OfflineProblem(legacy)
        np.testing.assert_array_equal(untagged.residual(untagged.x0), tagged.residual(tagged.x0))

    def test_nodal_parameterization_matches_raw_coefficients_with_fixed_nodes(self):
        for variable in VARIABLES:
            with self.subTest(variable=variable):
                problem = OfflineProblem(_saved_problem(variable))
                nodal, convert, nodes = nodal_distortion(problem)
                np.testing.assert_allclose(convert(nodal), problem.x0, rtol=2.e-12, atol=2.e-14)
                expected_x = distortion_abscissa(problem.camera[:, 0], variable)
                expected_nodes = expected_x.min() + .5 * (1 + np.cos(np.arange(4)*np.pi/3)) * np.ptp(expected_x)
                np.testing.assert_allclose(nodes, expected_nodes, rtol=1.e-14, atol=1.e-14)
                np.testing.assert_allclose(problem.residual(convert(nodal)), problem.residual(problem.x0),
                                           rtol=2.e-10, atol=1.e-9)
                prefix = len(problem.x0) - problem.distortion.size
                changed = nodal.copy()
                changed[prefix:] += np.linspace(-.0003, .0002, problem.distortion.size)
                raw = convert(changed)
                polynomial = raw[prefix:].reshape(problem.distortion.shape)
                expected_values = changed[prefix:].reshape(problem.distortion.shape)
                np.testing.assert_allclose(polynomial @ np.vander(nodes).T, expected_values,
                                           rtol=2.e-12, atol=2.e-14)
                # Camera motion evaluates a fixed curve at a new x; it must not
                # silently move the interpolation nodes or change coefficients.
                changed[0] += .02
                np.testing.assert_array_equal(convert(changed)[prefix:], raw[prefix:])
                plain_cameras = problem.cameras_at(problem.x0)[3]
                nodal_cameras = problem.cameras_at(convert(nodal))[3]
                for plain, reconstructed in zip(plain_cameras, nodal_cameras, strict=True):
                    np.testing.assert_allclose(plain, reconstructed, rtol=2.e-12, atol=2.e-12)

    def test_fovy_partial_jacobian_matches_full_including_nodal_and_pitch_dimensions(self):
        saved = _saved_problem()
        problem = OfflineProblem(saved)
        geometry = WidthGeometry(problem, joint_length=True)
        nodal, convert, _ = nodal_distortion(problem)
        point = np.r_[nodal, 66.5, 103.]
        pattern = hstack((problem.pattern, csr_matrix(geometry.width_rows[:, None]),
                          csr_matrix(geometry.length_rows[:, None])), format="csr")
        scales = np.ones(len(problem.labels))
        scales[problem.labels == "local"] = local_row_scales(
            problem.kwargs["loc_matching_dict"], saved["loc_residual_weights"])[0]
        bounds = np.full(len(point), -np.inf), np.full(len(point), np.inf)

        def unpack(trial):
            geometry.set_dimensions(trial[-2], trial[-1])
            return convert(trial[:-2])

        def objective(trial):
            return problem.residual(unpack(trial)) * scales

        partial = PartialNumericJacobian(problem, pattern, scales, bounds, unpack)
        expected = approx_derivative(objective, point, method="2-point", f0=objective(point),
                                     bounds=bounds, sparsity=pattern).tocsr()
        actual = partial(point).tocsr()
        np.testing.assert_array_equal(actual.indptr, expected.indptr)
        np.testing.assert_array_equal(actual.indices, expected.indices)
        np.testing.assert_allclose(actual.data, expected.data, rtol=2.e-7, atol=2.e-5)
        dense = approx_derivative(objective, point, method="2-point")
        np.testing.assert_allclose(actual.toarray(), dense, rtol=3.e-5, atol=3.e-4)
        np.testing.assert_array_equal(actual.toarray()[scales == 0], 0.)
        self.assertTrue(np.any(abs(actual.toarray()[problem.labels == "straight", 0]) > 1.))

    def test_second_stage_preserves_variable_and_uses_it_for_frozen_near_weights(self):
        saved = _saved_problem()
        problem = OfflineProblem(saved)
        camera, tripod, polynomial, (intrinsics, poses, distortions) = problem.cameras_at(problem.x0)
        first = intrinsics, poses, distortions, camera, tripod, polynomial
        marks = saved["estimate_kwargs"]["paired_lines_lst"]
        warm = stage2_problem(saved, first, dict(width_m=66.5, length_m=103.), marks)
        self.assertEqual(warm["estimate_kwargs"]["distortion_variable"], "fovy_rad")
        self.assertEqual(warm["pitch_width_options"]["width_m"], 66.5)
        self.assertEqual(warm["pitch_width_options"]["length_m"], 103.)
        points = marks[0]["Side line bottom"]["2d_pts"]
        parsed = (intrinsics[0], poses[0], distortions[0])
        gradient = []
        for direction in np.eye(2):
            plus, _ = utils.unproject(points + .5*direction, *parsed, grounding=True)
            minus, _ = utils.unproject(points - .5*direction, *parsed, grounding=True)
            gradient.append(plus[:, 1] - minus[:, 1])
        expected = 1. / np.linalg.norm(np.column_stack(gradient), axis=1)
        actual = np.array([row["raw_px_per_m"] for row in warm["near_weight_reference"]])
        np.testing.assert_allclose(actual, expected, rtol=1.e-13, atol=1.e-13)
        wrong = copy.deepcopy(warm)
        wrong["estimate_kwargs"]["distortion_variable"] = "focal_over_height"
        wrong_scales = np.array([row["raw_px_per_m"] for row in frozen_near_rows(wrong)])
        self.assertGreater(np.max(abs(actual - wrong_scales)), .001)

    def test_high_level_memory_interface_keeps_its_existing_signature(self):
        parameters = inspect.signature(calibrate_keyframes).parameters
        self.assertEqual(tuple(parameters), (
            "frames", "tripod_init", "matches", "distort_init", "reviewed_corners",
            "pitch_length_m", "pitch_width_m", "detection_workers", "device", "matcher", "export_dir",
            "visualization_dir", "auto_junctions", "estimate_penalty_arc_center_offsets", "curve_keypoint_normals",
            "post_stage1_filter", "post_stage1_global_px", "post_stage1_sift_px", "post_stage1_global_reject_px",
        ))
        self.assertNotIn("distortion_variable", parameters)
        for name in tuple(parameters)[1:]:
            self.assertEqual(parameters[name].kind, inspect.Parameter.KEYWORD_ONLY)

    def test_legacy_offline_estimate_passes_fovy_to_residual_and_final_cameras(self):
        source = _saved_problem()["estimate_kwargs"]
        self.assert_legacy_entry_uses_fovy(utils.estimate, source, utils.loss_func_offline, online=False)

    def test_legacy_online_estimate_passes_fovy_to_residual_and_final_camera(self):
        source = _saved_problem()["estimate_kwargs"]
        source.pop("paired_lines_lst")
        source.pop("line_points_total_weights")
        source["camera_params_init"] = source["camera_params_init"][:1]
        source["gb_matching_dict"] = {key: value[0] for key, value in source["gb_matching_dict"].items()}
        source["loc_matching_dict"] = None
        source["update_tripod_params"] = False
        self.assert_legacy_entry_uses_fovy(utils.estimate, source, utils.loss_func_online, online=True)

    def test_legacy_bounded_offline_estimate_passes_fovy_to_residual_and_final_cameras(self):
        source = _saved_problem()["estimate_kwargs"]
        source.pop("line_points_total_weights")
        self.assert_legacy_entry_uses_fovy(utils.estimate_bound, source, utils.loss_func_linefit, online=False)


if __name__ == "__main__":
    unittest.main()
