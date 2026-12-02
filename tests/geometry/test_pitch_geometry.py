import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from joinestimate.solver.problem import OfflineProblem
from joinestimate.geometry.pitch_geometry import (BOUNDARY_IDS, CIRCLE_RADIUS_M, PITCH_GEOMETRY_VERSION, TANGENT_IDS,
                            circle_world, global_world, segment_world, validate_pitch_length)
from joinestimate.solver.shared_pitch_width import WidthGeometry, fit, write_fit
from utils import keypoint_world_coords_2D, parse_params, project


def canonical_world():
    return np.column_stack((keypoint_world_coords_2D, np.zeros(57)))


class PitchGeometryTests(unittest.TestCase):
    def test_detector_and_camera_helpers_use_the_same_projection(self):
        from joinestimate import soccer_lsd, utils
        from joinestimate.geometry import projection

        for name in ("project", "unproject", "undistort_2d_points"):
            with self.subTest(operation=name):
                self.assertIs(getattr(utils, name), getattr(projection, name))
                self.assertIs(getattr(soccer_lsd, name), getattr(projection, name))

    def test_all_57_ids_and_exact_side_tangency(self):
        ids = np.arange(57)
        raw = canonical_world()
        raw[11, 2] = -2.44
        original = raw.copy()
        for width, length in [(68., 105.), (60., 100.), (75., 110.)]:
            with self.subTest(width=width, length=length):
                world = global_world(raw, ids, width, length)
                tangents = np.isin(ids, TANGENT_IDS)
                boundary = np.isin(ids, BOUNDARY_IDS)
                goal_side = abs(raw[:, 0]) > 30.
                expected_x = raw[~tangents, 0].copy()
                expected_x[goal_side[~tangents]] += (
                    np.sign(expected_x[goal_side[~tangents]]) * (length - 105.) / 2.)
                np.testing.assert_allclose(world[~tangents, 0], expected_x, atol=1.e-14)
                expected_y = raw[~tangents, 1].copy()
                expected_y[boundary[~tangents]] *= width / 68.
                np.testing.assert_allclose(world[~tangents, 1], expected_y, atol=1.e-14)
                np.testing.assert_array_equal(world[:, 2], raw[:, 2])
                t = world[tangents, :2]
                outer = np.column_stack((np.zeros(4), width / 2 * np.sign(raw[tangents, 1])))
                np.testing.assert_allclose(np.linalg.norm(t, axis=1), CIRCLE_RADIUS_M, atol=1.e-14)
                np.testing.assert_allclose(np.sum(t * (outer-t), axis=1), 0., atol=1.e-13)
                np.testing.assert_array_equal(np.sign(t), np.sign(raw[tangents, :2]))
        np.testing.assert_array_equal(raw, original)
        self.assertEqual(global_world([], [], 68.).shape, (0, 3))
        with self.assertRaisesRegex(ValueError, "0..56"):
            global_world([[0., 0., 0.]], [57], 68.)

    def test_fitted_tangents_keep_radius_height_and_signed_angular_offset(self):
        ids = np.asarray(TANGENT_IDS)
        legacy = canonical_world()[ids]
        exact = global_world(legacy, ids, 68.)
        offsets = np.array([-.17, .08, .13, -.09])
        angle = np.arctan2(exact[:, 1], exact[:, 0]) + offsets
        radius = np.array([9.15, 9.151, 9.13, 9.14])
        fitted = np.column_stack((radius*np.cos(angle), radius*np.sin(angle), [.001, 0., -.004, 0.]))
        np.testing.assert_array_equal(global_world(fitted, ids, 68.), fitted)
        for width in (60., 65.5, 75.):
            t = global_world(legacy, ids, width)
            moved = global_world(fitted, ids, width)
            np.testing.assert_allclose(np.linalg.norm(moved[:, :2], axis=1), radius)
            np.testing.assert_array_equal(moved[:, 2], fitted[:, 2])
            np.testing.assert_allclose(np.arctan2(moved[:, 1], moved[:, 0])
                                       - np.arctan2(t[:, 1], t[:, 0]), offsets, atol=1.e-13)

    def test_partial_segments_goalpost_arcs_and_exterior_guides(self):
        nominal = np.array([
            [[-52.5, -34., 0.], [52.5, -34., 0.]],     # far touchline
            [[-26.25, 34., 0.], [0., 34., 0.]],        # part of near touchline
            [[52.5, 0., 0.], [52.5, 17., 0.]],         # half an endline subdivision
            [[0., -34., 0.], [0., 17., 0.]],           # halfway line
            [[52.5, 3.66, 0.], [52.5, 3.66, -2.44]],  # goalpost
            [[-52.5, 20.16, 0.], [-36., 20.16, 0.]],  # penalty box
            [[-52.5, 9.16, 0.], [-47., 9.16, 0.]],    # goal area
            [[-52.5, -40., 0.], [52.5, -40., 0.]],    # outside guide
        ])
        expected = np.array([
            [[-51., -32., 0.], [51., -32., 0.]],
            [[-25.5, 32., 0.], [0., 32., 0.]],
            [[51., 0., 0.], [51., 16., 0.]],
            [[0., -32., 0.], [0., 16., 0.]],
            [[51., 3.66, 0.], [51., 3.66, -2.44]],
            [[-51., 20.16, 0.], [-34.5, 20.16, 0.]],
            [[-51., 9.16, 0.], [-45.5, 9.16, 0.]],
            [[-51., -38., 0.], [51., -38., 0.]],
        ])
        original = nominal.copy()
        np.testing.assert_allclose(segment_world(nominal, 64., 102.), expected, atol=1.e-14)
        np.testing.assert_array_equal(nominal, original)
        for x, new_x in [(-41.5, -40.), (0., 0.), (41.5, 40.)]:
            center, radius = circle_world(([x, 0., 0.], 9.15), 64., 102.)
            np.testing.assert_array_equal(center, [new_x, 0., 0.])
            self.assertEqual(radius, 9.15)
        with self.assertRaisesRegex(ValueError, "Segment is outside"):
            segment_world([[20., 10., 0.], [30., 10., 0.]], 68., 102.)
        with self.assertRaisesRegex(ValueError, "circle center"):
            circle_world(([20., 0., 0.], 9.15), 68., 102.)
        for length in (33., -1., np.inf, np.nan):
            with self.assertRaisesRegex(ValueError, "greater than 33"):
                validate_pitch_length(length)
        self.assertEqual(validate_pitch_length(126.), 126.)

    def test_nonstandard_length_reaches_arc_and_line_residuals(self):
        camera = np.array([[.32, -.2, 1.8]])
        tripod = np.array([.2, 92.5, -18.9, -.035])
        lens = np.zeros((1, 1))
        parsed = parse_params([1080, 1920], camera[0], tripod, lens)
        endline = np.array([[-52.5, -34., 0.], [-52.5, 34., 0.]])
        center = np.array([-41.5, 0., 0.])
        source = {"Side line left": {"3d_line": endline, "2d_pts": project(np.array([[-51., 18., 0.]]), *parsed)},
                  "Left circle": {"3d_circle": (center, 9.15),
                                  "2d_pts": project(np.array([[-40. + 9.15, 0., 0.]]), *parsed)}}
        kw = dict(gb_matching_dict=dict(pts3d=[np.empty((0, 3))], pts2d=[np.empty((0, 2))], kpidx=[[]]),
                  loc_matching_dict={}, resolution=[1080, 1920], camera_params_init=camera,
                  tripod_params_init=tripod, distort_params_init=lens, update_camera_params=False,
                  update_tripod_params=False, update_distort_params=True, paired_lines_lst=[source],
                  online=False, max_nfev=60, verbose=0)
        problem = OfflineProblem(dict(frame_ids=[123], estimate_kwargs=kw))
        geometry = WidthGeometry(problem, 102.)
        geometry.set_width(65.)
        np.testing.assert_allclose(problem.residual(problem.x0), 0., atol=1.e-6)
        np.testing.assert_array_equal(geometry.width_rows, [True, False])
        np.testing.assert_array_equal(source["Side line left"]["3d_line"],
                                      [[-52.5, -34., 0.], [-52.5, 34., 0.]])
        np.testing.assert_array_equal(source["Left circle"]["3d_circle"][0], [-41.5, 0., 0.])

    def test_tangent_only_width_evidence_and_final_export(self):
        # No touchline observations. Both the PnL tangency and fixed length must
        # reach the optimizer, its sparse width column, and the saved coordinates.
        ids = np.array([*TANGENT_IDS, 4, 25, 50])
        source = canonical_world()[ids]
        source[0, :2] = [-8.88, -2.20]  # a previously fitted off-template tangent
        camera = np.array([[.32, -.2, 1.8]])
        tripod = np.array([.2, 92.5, -18.9, -.035])
        lens = np.array([[.02]])
        parsed = parse_params([1080, 1920], camera[0], tripod, lens)
        physical = global_world(source, ids, 64.8, 103.)
        pixels = project(physical, *parsed)
        kw = dict(gb_matching_dict=dict(pts3d=[source], pts2d=[pixels], kpidx=[ids]),
                  loc_matching_dict={}, resolution=[1080, 1920], camera_params_init=camera,
                  tripod_params_init=tripod, distort_params_init=lens,
                  update_camera_params=False, update_tripod_params=False, update_distort_params=True,
                  online=False, max_nfev=60, verbose=0)
        saved = dict(frame_ids=[123], estimate_kwargs=kw)
        original = source.copy()
        problem = OfflineProblem(saved)
        geom = WidthGeometry(problem, 103.)
        geom.set_width(64.8)
        base = problem.residual(problem.x0)
        geom.set_width(64.801)
        delta = (problem.residual(problem.x0) - base) / .001
        np.testing.assert_array_equal(geom.width_rows, np.repeat(np.isin(ids, TANGENT_IDS), 2))
        self.assertTrue(np.all(abs(delta[geom.width_rows]) > 1.e-4))
        np.testing.assert_array_equal(delta[~geom.width_rows], 0.)
        geom.set_width(64.8)
        np.testing.assert_array_equal(problem.residual(problem.x0), base)
        fitted, report, rows = fit(saved, length_m=103.)
        self.assertAlmostEqual(report["width_m"], 64.8, places=5)
        self.assertEqual(report["parameter_count"], 2)
        self.assertEqual(report["width_jacobian_rows"], 8)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            write_fit(out, saved, fitted, report, rows)
            model = json.loads((out / "model.json").read_text())
            self.assertEqual(model["pitch_geometry_version"], PITCH_GEOMETRY_VERSION)
            self.assertEqual(model["length_m"], 103.)
            with np.load(out / "refined_result.npz") as result:
                self.assertEqual(result["pitch_geometry_version"].item(), model["pitch_geometry_version"])
                self.assertEqual(result["pitch_length_m"], 103.)
                np.testing.assert_array_equal(result["gb_frame_ids"], [123]*len(ids))
                np.testing.assert_array_equal(result["gb_kpidx"], ids)
                np.testing.assert_allclose(result["gb_world_xyz"], physical, atol=1.e-7)
        np.testing.assert_array_equal(source, original)


if __name__ == "__main__":
    unittest.main()
