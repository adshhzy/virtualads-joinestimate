import unittest
from unittest.mock import patch

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import csr_matrix, hstack

import utils
from joinestimate.solver.partial_numeric_jacobian import PartialNumericJacobian
from joinestimate.solver.problem import OfflineProblem
from joinestimate.solver.shared_pitch_width import WidthGeometry


class PartialJacobianTests(unittest.TestCase):
    def setUp(self):
        cameras = np.array([[.32, -.20, 1.8], [.35, -.16, 1.83], [.36, -.2, 1.79]])
        tripod = np.array([.2, 92.5, -18.9, 1.2])
        lens = np.array([[.02]])
        xyz = np.array([[0., -34., 0.], [0., 9.15, 0.], [-36., 20.16, 0.]])
        pix = [utils.project(xyz, *utils.parse_params([1080, 1920], row, tripod, lens))
               for row in cameras]
        nominal = np.array([[-52.5, 34., 0.], [52.5, 34., 0.]])
        marking = {'3d_line': nominal, '2d_pts': pix[0][:2]}
        arc = (np.array([41.5, 0., 0.]), 9.15)
        arc_pts = utils.project(np.array([[32.35, 0., 0.], [33., -3.4, 0.]]),
                                *utils.parse_params([1080, 1920], cameras[0], tripod, lens))
        # The unsorted edges share endpoints across frames; an empty marking
        # and an unobserved global frame must preserve every later row offset.
        graph = {(2, 1): (pix[2], pix[1]), (0, 1): (pix[0], pix[1])}
        coords = [xyz, xyz[:0], xyz]
        ids = np.array([1, 51, 24])
        kw = dict(camera_params_init=cameras, tripod_params_init=tripod, distort_params_init=lens,
                  resolution=[1080, 1920], update_camera_params=True,
                  update_tripod_params=True, update_distort_params=True,
                  loc_matching_dict=graph, paired_lines_lst=[
                      {'Circle right': {'3d_circle': arc, '2d_pts': arc_pts}, 'Side line bottom': marking},
                      {}, {}],
                  gb_matching_dict=dict(pts3d=coords, pts2d=[pix[0], pix[1][:0], pix[2]],
                                        kpidx=[ids, ids[:0], ids]),
                  max_nfev=20, online=False, verbose=0)
        self.problem = OfflineProblem(dict(estimate_kwargs=kw, frame_ids=[11, 6, 22]))
        self.geometry = WidthGeometry(self.problem, 103., joint_length=True)
        self.x = np.r_[self.problem.x0, 66.5, 103.]
        self.pattern = hstack((self.problem.pattern, csr_matrix(self.geometry.width_rows[:, None]),
                              csr_matrix(self.geometry.length_rows[:, None])), format='csr')
        low, high = np.full(len(self.x), -np.inf), np.full(len(self.x), np.inf)
        low[-2:], high[-2:] = [60., 90.], [75., 120.]
        self.bounds = low, high
        self.scales = np.linspace(.1, 2.5, len(self.problem.labels))
        self.partial = PartialNumericJacobian(self.problem, self.pattern, self.scales,
                                              self.bounds, self.unpack)

    def unpack(self, x):
        self.geometry.set_dimensions(x[-2], x[-1])
        return x[:-2]

    def objective(self, x):
        return self.problem.residual(self.unpack(x)) * self.scales

    def assert_matches_full(self, point):
        initial = self.objective(point)
        expected = approx_derivative(self.objective, point, method='2-point', f0=initial,
                                     bounds=self.bounds, sparsity=self.pattern).tocsr()
        result = self.partial(point).tocsr()
        np.testing.assert_array_equal(result.indptr, expected.indptr)
        np.testing.assert_array_equal(result.indices, expected.indices)
        np.testing.assert_array_equal(result.data, expected.data)
        self.assertEqual(self.geometry.width, point[-2])
        self.assertEqual(self.geometry.length_m, point[-1])
        np.testing.assert_array_equal(self.partial.objective(point), initial)

    def test_weighted_rows_and_base_changes_near_bounds(self):
        arc_rows = self.problem.labels == "arc"
        self.assertEqual(arc_rows.sum(), 4)
        self.assertTrue(self.geometry.length_rows[arc_rows].all())
        self.assertFalse(self.geometry.width_rows[arc_rows].any())
        self.assert_matches_full(self.x)
        upper = self.x.copy()
        upper[1] += .002
        upper[-2:] = [np.nextafter(75., 70.), np.nextafter(90., 100.)]
        self.assert_matches_full(upper)
        self.assert_matches_full(self.x)

    def test_normal_observations_match_full_differences_in_every_subset(self):
        gb = self.problem.kwargs["gb_matching_dict"]
        normals = np.array([[.6, .8], [0., 0.], [-.8, .6]])
        gb["image_normals"] = [normals, normals[:0], normals[::-1]]
        self.partial = PartialNumericJacobian(self.problem, self.pattern, self.scales, self.bounds, self.unpack)
        self.assert_matches_full(self.x)

    def test_curve_keypoints_follow_trial_geometry_in_sparse_derivatives(self):
        kw = self.problem.kwargs.copy()
        ids = np.array([1, 37, 46, 32, 50])
        xy = np.asarray(utils.keypoint_world_coords_2D)[ids]
        xyz = np.column_stack((xy, np.zeros(len(xy))))
        cameras = zip(*self.problem.cameras_at(self.problem.x0)[3], strict=True)
        pixels = [utils.project(xyz, *camera) + [1.2, -2.4] for camera in cameras]
        weights = np.array([1., .6, .8, 0., 1.])
        kw["gb_matching_dict"] = dict(pts3d=[xyz]*3, pts2d=pixels, kpidx=[ids]*3,
                                      observation_weights=[weights]*3)
        kw["paired_lines_lst"] = [{"Circle right": {"3d_circle": (np.array([41.5, 0., 0.]), 9.15),
                                                    "2d_pts": pixels[0][3:4]}}, {}, {}]
        problem = OfflineProblem(dict(frame_ids=self.problem.frame_ids, estimate_kwargs=kw))
        geometry = WidthGeometry(problem, joint_length=True, curve_keypoint_normals=True)
        # No left paint samples exist in these frames. Left network points must
        # still follow the current field length and their supplied arc geometry.
        pattern = hstack((problem.pattern, csr_matrix(geometry.width_rows[:, None]),
                          csr_matrix(geometry.length_rows[:, None]), csr_matrix(geometry.arc_offset_rows)),
                         format="csr")
        z = np.r_[problem.x0, 66.5, 103., .25, -.12]

        def unpack(trial):
            geometry.set_dimensions(trial[-4], trial[-3], trial[-2:])
            return trial[:-4]

        def objective(trial):
            return problem.residual(unpack(trial))

        bounds = (np.full(len(z), -np.inf), np.full(len(z), np.inf))
        jac = PartialNumericJacobian(problem, pattern, np.ones(len(problem.labels)), bounds, unpack)
        actual = jac(z).toarray()
        dense = approx_derivative(objective, z, method="2-point")
        np.testing.assert_allclose(actual, dense, rtol=2.e-5, atol=2.e-4)
        np.testing.assert_allclose(actual[2:4, -4], 0., atol=1.e-10)
        self.assertGreater(abs(actual[4, -2]), .1)
        np.testing.assert_array_equal(actual[6:8], 0.)

    def test_penalty_arc_cost_at_production_line_weight(self):
        self.problem.kwargs["line_points_total_weights"] = .25
        params = self.unpack(self.x)
        mark = self.problem.kwargs["paired_lines_lst"][0]["Circle right"]
        _, _, _, (intrinsics, poses, distortion) = self.problem.cameras_at(params)
        native = utils.penalty_arc_pixel_residual(
            mark["2d_pts"], mark["3d_circle"], intrinsics[0], poses[0], distortion[0])
        self.assertGreater(np.linalg.norm(native), 1.)
        rows = self.problem.residual(params)[self.problem.labels == "arc"]
        np.testing.assert_allclose(rows, .5 * native.ravel(), rtol=0, atol=1.e-10)

    def test_mixed_precision_graph_keeps_per_edge_fallback_in_subsets(self):
        graph = self.problem.kwargs['loc_matching_dict'].copy()
        graph[(2, 1)] = tuple(points.astype(np.float32) for points in graph[(2, 1)])
        self.problem.kwargs['loc_matching_dict'] = graph
        self.problem.sift_batch = utils.prepare_sift_batch(graph)
        self.assertIsNone(self.problem.sift_batch)
        # A singleton column group affecting frame 0 will select only its
        # float64 edge. It must still use the full graph's per-edge arithmetic.
        with patch('joinestimate.solver.partial_numeric_jacobian.group_columns', return_value=np.arange(len(self.x))), \
                patch.object(utils, 'prepare_sift_batch', side_effect=AssertionError('Unexpected subset batching')):
            self.partial = PartialNumericJacobian(self.problem, self.pattern, self.scales,
                                                  self.bounds, self.unpack)
        self.assert_matches_full(self.x)

    def test_restores_geometry_after_failed_trial(self):
        base = self.partial.objective(self.x)
        points = self.geometry.global_points.copy()
        lines = self.geometry.lines.copy()
        original = self.partial.unpack

        def fail_after_geometry_change(trial):
            value = original(trial)
            if np.any(trial[-2:] != self.x[-2:]):
                raise ArithmeticError('trial reached changed dimensions')
            return value

        with patch.object(self.partial, 'unpack', fail_after_geometry_change):
            with self.assertRaises(ArithmeticError):
                self.partial(self.x)
        np.testing.assert_array_equal(self.geometry.global_points, points)
        np.testing.assert_array_equal(self.geometry.lines, lines)
        np.testing.assert_array_equal(self.partial.objective(self.x), base)


if __name__ == '__main__':
    unittest.main()
