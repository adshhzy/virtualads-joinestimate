import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize._numdiff import approx_derivative
from scipy.sparse import hstack

from joinestimate.solver.problem import OfflineProblem
from joinestimate.solver.partial_numeric_jacobian import PartialNumericJacobian
from joinestimate.solver.corner_constraints import make_tripod_prior
from joinestimate.geometry.pitch_geometry import LENGTH_BOUNDS, global_world
from joinestimate.solver.shared_pitch_width import WidthGeometry, fit, write_fit
from utils import keypoint_world_coords_2D, parse_params, project


def synthetic(width=64.5, length=111.):
    ids = np.array([0, 1, 2, 4, 11, 14, 25, 27, 28, 29, 37, 42, 44, 50, 51, 56])
    nominal = np.column_stack((np.asarray(keypoint_world_coords_2D)[ids], np.zeros(len(ids))))
    nominal[np.isin(ids, [11, 14]), 2] = -2.44
    world = nominal.copy()
    goal_side = abs(world[:, 0]) > 30.
    world[goal_side, 0] += np.sign(world[goal_side, 0]) * (length - 105.) / 2.
    boundary = abs(world[:, 1]) == 34.
    world[boundary, 1] = np.sign(world[boundary, 1]) * width / 2.
    tangent = np.isin(ids, [37, 42])
    y = 9.15**2 / (width / 2.)
    world[tangent, :2] = np.sign(world[tangent, :2]) * [np.sqrt(9.15**2 - y**2), y]

    cameras = np.array([[.51, -.2, 1.8], [.47, .14, 1.79]])
    tripod = np.array([.2, 92.5, -18.9, -.035])
    lens = np.zeros((1, 1))
    pixels, marks = [], []
    for camera in cameras:
        parsed = parse_params([1080, 1920], camera, tripod, lens)
        pixels.append(project(world, *parsed))
        frame = {}
        for side, sign in (("left", -1.), ("right", 1.)):
            x_end = sign * length / 2.
            for name, depth, half_span in [(f"Side line {side}", 0., 34.), (f"Big rect. {side} main", 16.5, 20.16)]:
                nominal_x = sign * (52.5 - depth)
                endpoints = np.array([[nominal_x, -half_span, 0.], [nominal_x, half_span, 0.]])
                samples = [[x_end - sign * depth, along, 0.] for along in (-4., 11.)]
                frame[name] = {"3d_line": endpoints, "2d_pts": project(np.array(samples), *parsed)}
            arc_points = [[x_end - sign * (11. + 9.15 * np.cos(a)), 9.15 * np.sin(a), 0.] for a in (.1, .4)]
            frame[f"{side.title()} circle"] = {"3d_circle": (np.array([sign*41.5, 0., 0.]), 9.15),
                                               "2d_pts": project(np.array(arc_points), *parsed)}
        frame["Middle circle"] = {"3d_circle": (np.zeros(3), 9.15), "2d_pts": pixels[-1][ids == 51]}
        frame["Middle line"] = {"3d_line": np.array([[0., -34., 0.], [0., 34., 0.]]),
                                "2d_pts": pixels[-1][ids == 50]}
        frame["Side line top"] = {"3d_line": np.array([[-52.5, -34., 0.], [52.5, -34., 0.]]),
                                  "2d_pts": pixels[-1][ids == 1]}
        marks.append(frame)
    kw = dict(gb_matching_dict=dict(pts3d=[nominal.copy(), nominal.copy()], pts2d=pixels, kpidx=[ids, ids]),
              loc_matching_dict={(0, 1): (pixels[0][ids == 50], pixels[1][ids == 50])},
              resolution=[1080, 1920], camera_params_init=cameras, tripod_params_init=tripod,
              distort_params_init=lens, update_camera_params=True, update_tripod_params=False,
              update_distort_params=True, paired_lines_lst=marks, online=False, max_nfev=80, verbose=0)
    return dict(frame_ids=[100, 220], estimate_kwargs=kw), world


class JointLengthTests(unittest.TestCase):
    def test_joint_arc_offsets_move_only_observed_sides_and_replay_final_world(self):
        width, length = 64.5, 111.
        offsets = (.36, -.21)
        saved, _ = synthetic(width, length)
        kw = saved["estimate_kwargs"]
        gb = kw["gb_matching_dict"]
        for i, marks in enumerate(kw["paired_lines_lst"]):
            cam = parse_params(kw["resolution"], kw["camera_params_init"][i],
                               kw["tripod_params_init"], kw["distort_params_init"])
            added = np.array([30, 33, 36, 40, 46, 32, 35, 39, 43, 54])
            nominal = np.column_stack((np.asarray(keypoint_world_coords_2D)[added], np.zeros(len(added))))
            gb["kpidx"][i] = np.r_[gb["kpidx"][i], added]
            gb["pts3d"][i] = np.vstack((gb["pts3d"][i], nominal))
            gb["pts2d"][i] = np.vstack((gb["pts2d"][i], project(global_world(nominal, added, width, length, offsets), *cam)))
            for side, name in enumerate(("left", "right")):
                sign = (-1, 1)[side]
                arc = marks.pop(f"{name.title()} circle")
                # Include the actual paint endpoints, whose angular limits change with offset.
                theta = np.linspace(-1, 1, 7) * np.arccos((5.5-offsets[side])/9.15)
                pts = np.column_stack((sign*(length/2-11-offsets[side]-9.15*np.cos(theta)),
                                       9.15*np.sin(theta), np.zeros_like(theta)))
                arc["2d_pts"] = project(pts, *cam)
                marks[f"Circle {name}"] = arc
        # Check that sparse grouping retains every nonzero derivative, including
        # landmark rows and the changing angular limit at the physical endpoints.
        problem = OfflineProblem(saved)
        geometry = WidthGeometry(problem, length, joint_length=True)
        pattern = hstack((problem.pattern, geometry.width_rows[:, None], geometry.length_rows[:, None],
                          geometry.arc_offset_rows), format="csr")
        vector = np.r_[problem.x0, width-.2, length+.3, .27, -.14]
        low, high = np.full_like(vector, -np.inf), np.full_like(vector, np.inf)

        def unpack(z):
            geometry.set_dimensions(z[-4], z[-3], z[-2:])
            return z[:-4]

        partial = PartialNumericJacobian(problem, pattern, np.ones(pattern.shape[0]), (low, high), unpack)
        dense = approx_derivative(partial.objective, vector, method="2-point")
        sparse = partial(vector).toarray()
        np.testing.assert_allclose(sparse[:, -2:], dense[:, -2:], atol=1.e-6, rtol=1.e-7)
        for side in (0, 1):
            np.testing.assert_array_equal(dense[~geometry.arc_offset_rows[:,side], side-2], 0.)
        for partial in (False, True):
            fitted, report, rows = fit(saved, mode="joint", width_m=width, length_mode="joint",
                                       length_m=length, partial_jacobian=partial)
            self.assertEqual(report["penalty_arc_center_offsets_active"], [True, True])
            np.testing.assert_allclose(report["penalty_arc_center_offsets_m"], offsets, atol=1e-5, rtol=0)
            self.assertAlmostEqual(report["width_m"], width, delta=1e-4)
            self.assertAlmostEqual(report["length_m"], length, delta=1e-4)
            with TemporaryDirectory() as folder:
                write_fit(folder, saved, fitted, report, rows)
                with np.load(Path(folder)/"refined_result.npz") as result:
                    np.testing.assert_equal(result["penalty_arc_center_offsets_m"], report["penalty_arc_center_offsets_m"])
                    physical = global_world(np.concatenate(gb["pts3d"]), np.concatenate(gb["kpidx"]),
                                            report["width_m"], report["length_m"], report["penalty_arc_center_offsets_m"])
                    np.testing.assert_equal(result["gb_world_xyz"], physical)
        _, fixed, _ = fit(saved, mode="fixed", width_m=width, length_m=length,
                          estimate_penalty_arc_center_offsets=False, partial_jacobian=True)
        self.assertEqual(fixed["penalty_arc_center_offsets_m"], [0., 0.])
        self.assertEqual(fixed["penalty_arc_center_offsets_active"], [False, False])
        for marks in kw["paired_lines_lst"]:
            del marks["Circle right"]
        _, one, _ = fit(saved, mode="fixed", width_m=width, length_m=length, partial_jacobian=True)
        self.assertEqual(one["penalty_arc_center_offsets_active"], [True, False])
        self.assertEqual(one["penalty_arc_center_offsets_m"][1], 0.)
        self.assertGreater(one["penalty_arc_center_offsets_m"][0], 0.2)
        self.assertEqual(one["parameter_count"], fixed["parameter_count"] + 1)

    def test_production_sparse_columns_and_trial_order(self):
        saved, _ = synthetic()
        kw = saved["estimate_kwargs"]
        kw.update(update_tripod_params=True, tripod_prior=make_tripod_prior(kw["tripod_params_init"], 1., 1.))
        problem = OfflineProblem(saved)
        geom = WidthGeometry(problem, joint_length=True)
        z = np.r_[problem.x0, 66., 102.]

        def residual(trial):
            geom.set_dimensions(*trial[-2:])
            return problem.residual(trial[:-2])

        pattern = hstack((problem.pattern, geom.width_rows[:, None], geom.length_rows[:, None]), format="csr")
        dense = approx_derivative(residual, z, method="2-point")
        sparse = approx_derivative(residual, z, method="2-point", sparsity=pattern)
        np.testing.assert_allclose(sparse.toarray(), dense, atol=1.e-6, rtol=1.e-7)
        for mask, col in [(geom.width_rows, -2), (geom.length_rows, -1)]:
            np.testing.assert_array_equal(dense[~mask, col], 0.)
            self.assertFalse(mask[np.isin(problem.labels, ["local", "roll", "tripod_prior"])].any())
        self.assertTrue(np.any(abs(dense[problem.labels == "arc", -1]) > 1.))
        np.testing.assert_array_equal(dense[problem.labels == "arc", -2], 0.)
        before = residual(z)
        geom.set_dimensions(72., 116.)
        frame = problem.kwargs["paired_lines_lst"][0]
        for name, x in [("Side line left", -58.), ("Big rect. right main", 41.5)]:
            np.testing.assert_array_equal(frame[name]["3d_line"][:, 0], [x, x])
        np.testing.assert_array_equal(frame["Right circle"]["3d_circle"][0], [47., 0., 0.])
        np.testing.assert_array_equal(frame["Middle circle"]["3d_circle"][0], [0., 0., 0.])
        np.testing.assert_array_equal(frame["Middle line"]["3d_line"][:, 1], [-36., 36.])
        np.testing.assert_array_equal(problem.kwargs["gb_matching_dict"]["pts3d"][0][4], [-58., -3.66, -2.44])
        np.testing.assert_array_equal(residual(z), before)
        np.testing.assert_array_equal(kw["paired_lines_lst"][0]["Right circle"]["3d_circle"][0], [41.5, 0., 0.])

    def test_recovers_dimensions_with_ptz_and_lens_and_exports_final_world(self):
        saved, _ = synthetic()
        for width_mode, start_w, start_l in [("joint", 73., 96.), ("joint", 61., 118.), ("fixed", 64.5, 102.)]:
            with self.subTest(width_mode=width_mode, start=(start_w, start_l)):
                fitted, report, rows = fit(saved, mode=width_mode, width_m=start_w, length_mode="joint",
                                            length_m=start_l)
                self.assertAlmostEqual(report["length_m"], 111., delta=1.e-4)
                self.assertAlmostEqual(report["width_m"], 64.5, delta=1.e-4)
                self.assertEqual(report["length_active_bound"], 0)
                self.assertEqual(report["length_bounds_m"], list(LENGTH_BOUNDS))
                self.assertEqual(report["length_jacobian_rows_by_block"]["arc"], 8)
                self.assertEqual(report["parameter_count"], 8 + (width_mode == "joint"))
                self.assertLess(report["cost"], 1.e-6)
        with TemporaryDirectory() as folder:
            out = Path(folder)
            write_fit(out, saved, fitted, report, rows)
            model = json.loads((out / "model.json").read_text())
            with np.load(out / "refined_result.npz") as result:
                self.assertEqual(result["pitch_length_mode"].item(), model["length_mode"])
                self.assertEqual(result["pitch_length_start_m"], model["length_start_m"])
                np.testing.assert_array_equal(result["pitch_length_bounds_m"], LENGTH_BOUNDS)
                _, fitted_world = synthetic(model["width_m"], model["length_m"])
                np.testing.assert_allclose(result["gb_world_xyz"], np.tile(fitted_world, (2, 1)), atol=1.e-13, rtol=0.)

    def test_default_fixed_length_and_joint_bounds(self):
        saved, _ = synthetic(length=105.)
        implicit = fit(saved)[1]
        explicit = fit(saved, length_m=105., length_mode="fixed")[1]
        for field in ("width_m", "cost", "nfev", "length_m", "parameter_count"):
            self.assertEqual(implicit[field], explicit[field])
        self.assertEqual(implicit["length_mode"], "fixed")
        self.assertIsNone(implicit["length_bounds_m"])
        for length in (89.9, 120.1):
            with self.assertRaisesRegex(ValueError, "start"):
                fit(saved, length_m=length, length_mode="joint")
        long_pitch, _ = synthetic(length=126.)
        fixed = fit(long_pitch, length_m=126.)[1]
        self.assertEqual(fixed["length_m"], 126.)
        self.assertAlmostEqual(fixed["width_m"], 64.5, places=6)

    def test_along_touchline_extent_is_not_ground_distance_evidence(self):
        saved, _ = synthetic()
        kw = saved["estimate_kwargs"]
        for i, marks in enumerate(kw["paired_lines_lst"]):
            kw["paired_lines_lst"][i] = {"Side line top": marks["Side line top"]}
        kw["gb_matching_dict"]["observation_weights"] = [np.zeros(len(p)) for p in kw["gb_matching_dict"]["pts2d"]]
        with self.assertRaisesRegex(ValueError, "No goal-side"):
            fit(saved, mode="fixed", length_mode="joint")


if __name__ == "__main__":
    unittest.main()
