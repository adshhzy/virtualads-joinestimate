"""Paint measurements keep their pixels while numerical derivatives use float64."""
import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import csr_matrix, hstack

from joinestimate import utils
from joinestimate.geometry.paint_observations import float64_paint_frame, float64_paint_frames
from joinestimate.soccer_lsd import SoccerLSD
from joinestimate.solver.partial_numeric_jacobian import PartialNumericJacobian
from joinestimate.solver.problem import OfflineProblem
from joinestimate.solver.shared_pitch_width import WidthGeometry, local_row_scales


def _problem_input(*, distortion_only=False):
    """Native, distorted image points; deliberately stay away from the line cusp."""
    cameras = np.array([[.50, -.20, 1.38], [.55, -.16, 1.40], [.48, -.22, 1.36]])
    tripod = np.array([.2, 92.5, -18.9, .02])
    lens = np.array([[.08]])
    middle = np.array([[0., -34., 0.], [0., 34., 0.]])
    along = np.array([[0., -30., 0.], [0., -12., 0.], [0., 8., 0.], [0., 28., 0.]])
    ids = np.array([1, 51, 24])
    xy = np.asarray(utils.keypoint_world_coords_2D)[ids]
    world = np.column_stack((xy, np.zeros(len(xy))))
    parsed = [utils.parse_params([1080, 1920], c, tripod, lens) for c in cameras]
    pixels = [utils.project(world, *camera) + [i*.4, -i*.7]
              for i, camera in enumerate(parsed)]
    paint = (utils.project(along, *parsed[0]) + [3.2, -1.7]).astype(np.float32)
    confidence = np.array([1., .4, .8, .6], dtype=np.float32)
    marks = [{"Middle line": {"3d_line": middle, "2d_pts": paint,
                               "confidence": confidence,
                               "support": np.array([9, 5, 8, 6])}}, {}, {}]
    graph = {(2, 1): (pixels[2], pixels[1]), (0, 1): (pixels[0], pixels[1])}
    weights = {(2, 1): np.array([1., .1, 0.]), (0, 1): np.array([.4, .7, 1.])}
    kwargs = dict(
        camera_params_init=cameras, tripod_params_init=tripod, distort_params_init=lens,
        resolution=[1080, 1920], update_camera_params=not distortion_only,
        update_tripod_params=not distortion_only, update_distort_params=True,
        loc_matching_dict=graph,
        gb_matching_dict=dict(pts3d=[world, world[:0], world],
                              pts2d=[pixels[0] + .3, pixels[1][:0], pixels[2]],
                              kpidx=[ids, ids[:0], ids]),
        paired_lines_lst=marks, line_points_total_weights=.25,
    )
    if distortion_only:
        kwargs.update(loc_matching_dict={}, gb_matching_dict=dict(
            pts3d=[world[:0]]*3, pts2d=[pixels[0][:0]]*3, kpidx=[ids[:0]]*3))
    return dict(frame_ids=[11, 6, 22], estimate_kwargs=kwargs,
                loc_residual_weights=weights)


class PaintPrecisionTests(unittest.TestCase):
    def assert_tree_equal(self, current, original):
        if isinstance(original, np.ndarray):
            self.assertEqual(current.dtype, original.dtype)
            np.testing.assert_array_equal(current, original)
        elif isinstance(original, dict):
            self.assertEqual(current.keys(), original.keys())
            for key in original:
                self.assert_tree_equal(current[key], original[key])
        elif isinstance(original, (tuple, list)):
            self.assertEqual(type(current), type(original))
            self.assertEqual(len(current), len(original))
            for first, second in zip(current, original, strict=True):
                self.assert_tree_equal(first, second)
        else:
            self.assertEqual(current, original)

    def test_conversion_preserves_values_metadata_and_caller_ownership(self):
        backing = np.arange(32, dtype=np.float32).reshape(8, 4) / 7.
        strided = backing[::2, ::2]
        self.assertFalse(strided.flags.c_contiguous)
        double = np.array([[.125, 640.25], [1711.75, 918.5]])
        confidence = np.array([.2, .5, .8, 1.], dtype=np.float32)
        geometry = np.array([[0., -34., 0.], [0., 34., 0.]])
        frame = {
            "Middle line": {"2d_pts": strided, "confidence": confidence,
                            "3d_line": geometry, "note": "detector decision"},
            "Middle circle": {"2d_pts": double, "3d_circle": (np.zeros(3), 9.15)},
            "empty": {"2d_pts": np.empty((0, 2), dtype=np.float32)},
            "missing": {"2d_pts": None},
        }
        before = copy.deepcopy(frame)
        frames = [frame, {}]
        result = float64_paint_frames(frames)
        self.assertIsNot(result, frames)
        self.assertIsNot(result[0], frame)
        self.assertEqual(result[1], {})
        self.assertIsNone(float64_paint_frames(None))
        self.assertEqual(float64_paint_frames([]), [])
        self.assertEqual(float64_paint_frame({}), {})
        self.assert_tree_equal(float64_paint_frames(result), result)
        for label, mark in result[0].items():
            self.assertIsNot(mark, frame[label])
            self.assertEqual(mark.keys(), frame[label].keys())
            original = frame[label]["2d_pts"]
            if original is None:
                self.assertIsNone(mark["2d_pts"])
            else:
                self.assertEqual(mark["2d_pts"].dtype, np.dtype(np.float64))
                np.testing.assert_array_equal(mark["2d_pts"], before[label]["2d_pts"])
                self.assertFalse(np.shares_memory(mark["2d_pts"], original))
                self.assertEqual(original.dtype, before[label]["2d_pts"].dtype)
            for key in mark.keys() - {"2d_pts"}:
                self.assertIs(mark[key], frame[label][key])
        result[0]["Middle line"]["2d_pts"][0, 0] += 100.
        np.testing.assert_array_equal(strided, before["Middle line"]["2d_pts"])
        np.testing.assert_array_equal(confidence, before["Middle line"]["confidence"])
        self.assert_tree_equal(frame, before)

    def test_offline_legacy_snapshot_changes_no_nonpaint_observation_or_weight(self):
        saved = _problem_input()
        before = copy.deepcopy(saved)
        problem = OfflineProblem(saved)
        source = saved["estimate_kwargs"]
        prepared = problem.kwargs["paired_lines_lst"][0]["Middle line"]
        original = source["paired_lines_lst"][0]["Middle line"]
        self.assertEqual(prepared["2d_pts"].dtype, np.dtype(np.float64))
        self.assertEqual(original["2d_pts"].dtype, np.dtype(np.float32))
        np.testing.assert_array_equal(prepared["2d_pts"], original["2d_pts"])
        self.assertFalse(np.shares_memory(prepared["2d_pts"], original["2d_pts"]))
        for field in ("confidence", "support", "3d_line"):
            self.assertIs(prepared[field], original[field])
            np.testing.assert_array_equal(original[field], before["estimate_kwargs"]["paired_lines_lst"][0]["Middle line"][field])
        # The SIFT and global arithmetic and all original residual multipliers
        # are unchanged, including weak matches and exact zero rejection.
        self.assertIs(problem.kwargs["loc_matching_dict"], source["loc_matching_dict"])
        legacy = utils.loss_func_offline(problem.x0, **source, sift_batch=problem.sift_batch)
        current = problem.residual(problem.x0)
        other = problem.labels != "straight"
        np.testing.assert_array_equal(current[other], legacy[other])
        for edge, pair in source["loc_matching_dict"].items():
            for current_points, old_points in zip(pair, before["estimate_kwargs"]["loc_matching_dict"][edge], strict=True):
                np.testing.assert_array_equal(current_points, old_points)
                self.assertEqual(current_points.dtype, old_points.dtype)
            np.testing.assert_array_equal(saved["loc_residual_weights"][edge], before["loc_residual_weights"][edge])
        # Geometry updates must not write through into the host's nominal lines.
        geometry = WidthGeometry(problem, joint_length=True)
        geometry.set_dimensions(65.5, 103.)
        np.testing.assert_array_equal(original["3d_line"], before["estimate_kwargs"]["paired_lines_lst"][0]["Middle line"]["3d_line"])
        np.testing.assert_array_equal(original["2d_pts"], before["estimate_kwargs"]["paired_lines_lst"][0]["Middle line"]["2d_pts"])
        self.assert_tree_equal(saved, before)

    def test_distortion_derivative_survives_real_undistortion_at_small_steps(self):
        problem = OfflineProblem(_problem_input(distortion_only=True))
        self.assertEqual(problem.x0.shape, (1,))
        center = problem.x0
        base = problem.residual(center)
        reference = (problem.residual(center + 1.e-5) - problem.residual(center - 1.e-5)) / 2.e-5
        self.assertGreater(np.linalg.norm(reference), 1.)
        for step in (1.e-8, 3.e-8, 1.e-7, 3.e-7, 1.e-6):
            with self.subTest(step=step):
                derivative = (problem.residual(center + step) - base) / step
                self.assertGreater(np.linalg.norm(derivative), 1.)
                np.testing.assert_allclose(derivative, reference, rtol=2.e-5, atol=2.e-5)

    def test_partial_and_complete_jacobians_share_promoted_pixels_and_sift_weights(self):
        saved = _problem_input()
        problem = OfflineProblem(saved)
        geometry = WidthGeometry(problem, joint_length=True)
        pattern = hstack((problem.pattern, csr_matrix(geometry.width_rows[:, None]),
                          csr_matrix(geometry.length_rows[:, None])), format="csr")
        point = np.r_[problem.x0, 66.5, 103.]
        scales = np.ones(len(problem.labels))
        scales[problem.labels == "local"] = local_row_scales(
            problem.kwargs["loc_matching_dict"], saved["loc_residual_weights"])[0]
        bounds = np.full(len(point), -np.inf), np.full(len(point), np.inf)

        def unpack(trial):
            geometry.set_dimensions(trial[-2], trial[-1])
            return trial[:-2]

        def objective(trial):
            return problem.residual(unpack(trial)) * scales

        partial = PartialNumericJacobian(problem, pattern, scales, bounds, unpack)
        baseline = objective(point)
        expected = approx_derivative(objective, point, method="2-point", f0=baseline,
                                     bounds=bounds, sparsity=pattern).tocsr()
        actual = partial(point).tocsr()
        np.testing.assert_array_equal(actual.indptr, expected.indptr)
        np.testing.assert_array_equal(actual.indices, expected.indices)
        np.testing.assert_allclose(actual.data, expected.data, rtol=2.e-7, atol=2.e-5)
        np.testing.assert_array_equal(actual.toarray()[scales == 0], 0.)
        np.testing.assert_array_equal(partial.objective(point), baseline)
        # Also cover the direct (non-grouped) reference derivative.
        dense = approx_derivative(objective, point, method="2-point")
        np.testing.assert_allclose(actual.toarray(), dense, rtol=2.e-5, atol=2.e-4)
        paint_rows = problem.labels == "straight"
        self.assertGreater(np.linalg.norm(actual.toarray()[paint_rows, len(problem.x0)-1]), 1.)

    def test_detector_promotes_only_after_reliability_and_arc_association(self):
        detector = SoccerLSD(ordinary_sampling="legacy")
        detector.line_names = []
        source = _problem_input()["estimate_kwargs"]["paired_lines_lst"][0]
        arc_points = np.array([[5.5, 4.25], [6.75, 3.125]], dtype=np.float32)
        arc = {"2d_pts": arc_points, "3d_circle": (np.array([-41.5, 0., 0.]), 9.15)}

        def reliable(label, mark, *args):
            self.assertIs(mark, source[label])
            self.assertEqual(mark["2d_pts"].dtype, np.dtype(np.float32))
            return True

        def find_arc(label, *args):
            self.assertEqual(args[-1]["Middle line"]["2d_pts"].dtype, np.dtype(np.float32))
            return arc if label == "Circle left" else None

        with patch.object(detector, "fusion_and_fit", return_value=source), \
                patch.object(detector, "_line_reliable", side_effect=reliable), \
                patch.object(detector, "_penalty_arc_measurement", side_effect=find_arc):
            result = detector(np.zeros((12, 20, 3), dtype=np.uint8), np.eye(3), np.eye(4), np.zeros(5))
        for label, original in (("Middle line", source["Middle line"]), ("Circle left", arc)):
            self.assertEqual(result[label]["2d_pts"].dtype, np.dtype(np.float64))
            self.assertEqual(original["2d_pts"].dtype, np.dtype(np.float32))
            np.testing.assert_array_equal(result[label]["2d_pts"], original["2d_pts"])
        self.assertNotIn("Circle left", source)

    def test_legacy_estimate_entry_promotes_without_mutating_inputs(self):
        source = _problem_input(distortion_only=True)["estimate_kwargs"]
        original = source["paired_lines_lst"][0]["Middle line"]["2d_pts"]

        def least_squares(objective, x0, *, args, **kwargs):
            prepared = args[12][0]["Middle line"]["2d_pts"]
            self.assertEqual(prepared.dtype, np.dtype(np.float64))
            np.testing.assert_array_equal(prepared, original)
            base = objective(x0, *args)
            derivative = (objective(x0 + 1.e-8, *args) - base) / 1.e-8
            self.assertGreater(np.linalg.norm(derivative), 1.)
            return SimpleNamespace(x=x0)

        with patch.object(utils, "least_squares", side_effect=least_squares) as solve:
            utils.estimate(**source, online=False)
        solve.assert_called_once()
        self.assertEqual(original.dtype, np.dtype(np.float32))
        self.assertIs(source["paired_lines_lst"][0]["Middle line"]["2d_pts"], original)

    def test_legacy_bounded_estimate_promotes_without_mutating_inputs(self):
        source = _problem_input(distortion_only=True)["estimate_kwargs"]
        source.pop("line_points_total_weights")
        before = copy.deepcopy(source)
        original = source["paired_lines_lst"][0]["Middle line"]["2d_pts"]

        def least_squares(objective, x0, *, args, **kwargs):
            prepared = args[2][0]["Middle line"]["2d_pts"]
            self.assertEqual(prepared.dtype, np.dtype(np.float64))
            np.testing.assert_array_equal(prepared, original)
            self.assertFalse(np.shares_memory(prepared, original))
            base = objective(x0, *args)
            derivative = (objective(x0 + 1.e-8, *args) - base) / 1.e-8
            self.assertGreater(np.linalg.norm(derivative), 1.)
            return SimpleNamespace(x=x0)

        with patch.object(utils, "least_squares", side_effect=least_squares) as solve:
            utils.estimate_bound(**source, online=False)
        solve.assert_called_once()
        self.assert_tree_equal(source, before)
        self.assertIs(source["paired_lines_lst"][0]["Middle line"]["2d_pts"], original)


if __name__ == "__main__":
    unittest.main()
