import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import cv2
import numpy as np

from joinestimate.solver.problem import OfflineProblem
from joinestimate.solver.shared_pitch_width import WidthGeometry, fit, frozen_near_rows, local_row_scales
from joint_refine_estimate import build_loc_residual_weights
import joint_refine_estimate as entry
from joinestimate.solver.calibration_cache import CACHE_PATH
from utils import parse_params, project, unproject
from utils import line_world_coords_3D, line_world_coords_3D_interpolated
from viz_compare_frames import width_anchors, width_wireframe


class SharedWidthTests(unittest.TestCase):
    def setUp(self):
        self.camera = np.array([[.32, -.2, 1.8]])
        self.tripod = np.array([.2, 92.5, -18.9, -.035])
        self.lens = np.array([[.02]])
        self.K, self.pose, self.dc = parse_params([1080, 1920], self.camera[0], self.tripod, self.lens)
        # Two width-sensitive keypoints and three fixed interior keypoints.
        self.xyz = np.array([[0., -34., 0.], [0., 34., 0.], [-36., 20.16, 0.], [0., 9.15, 0.], [36., -20.16, 0.]])
        moved = self.xyz.copy()
        moved[:2, 1] = [-32.4, 32.4]
        pix = project(moved, self.K, self.pose, self.dc)
        line = np.array([[-52.5, 34., 0.], [52.5, 34., 0.]])
        samples = np.array([[-8., 32.4, 0.], [-2., 32.4, 0.], [2., 32.4, 0.]])
        mark = dict(**{"3d_line": line, "2d_pts": project(samples, self.K, self.pose, self.dc)},
                    support_bin_count=3, paint_sigma_px=np.full(3, .8),
                    paint_contrast=np.full(3, 24.), independent_span_px=np.full(3, 50.))
        marks = {"Side line bottom": mark, "Middle line": {
            "3d_line": np.array([[0., -34., 0.], [0., 34., 0.]]), "2d_pts": pix[:1]},
            "Big rect. left bottom": {"3d_line": np.array([[-52.5, 20.16, 0.], [-36., 20.16, 0.]]),
                                     "2d_pts": pix[2:3]}}
        self.saved = dict(frame_ids=[230], lower_sampling="coherent",
                          estimate_kwargs=dict(gb_matching_dict=dict(pts3d=[self.xyz], pts2d=[pix],
                          kpidx=[np.array([1, 28, 24, 51, 6])]), loc_matching_dict={},
                          resolution=[1080, 1920], camera_params_init=self.camera, tripod_params_init=self.tripod,
                          distort_params_init=self.lens, update_camera_params=False, update_tripod_params=False,
                          update_distort_params=True, paired_lines_lst=[marks], line_points_total_weights=.25,
                          online=False, max_nfev=40, verbose=0))

    def test_width_column_and_immutable_source(self):
        p = OfflineProblem(self.saved)
        geometry = WidthGeometry(p)
        geometry.set_width(64.)
        self.assertEqual(p.kwargs["gb_matching_dict"]["pts3d"][0][:2, 1].tolist(), [-32., 32.])
        np.testing.assert_array_equal(p.kwargs["gb_matching_dict"]["pts3d"][0][2:], self.xyz[2:])
        np.testing.assert_array_equal(p.kwargs["paired_lines_lst"][0]["Middle line"]["3d_line"][:, 1], [-32., 32.])
        residual = p.residual(p.x0)
        geometry.set_width(64.0001)
        derivative = (p.residual(p.x0) - residual) / .0001
        self.assertTrue(np.any(abs(derivative[geometry.width_rows]) > .1))
        np.testing.assert_array_equal(derivative[~geometry.width_rows], 0.)
        np.testing.assert_array_equal(self.xyz[:2, 1], [-34., 34.])
        np.testing.assert_array_equal(self.saved["estimate_kwargs"]["paired_lines_lst"][0]["Middle line"]["3d_line"][:, 1],
                                      [-34., 34.])

    def test_joint_recovers_width_and_only_coherent_near_rows_gain_weight(self):
        reference = frozen_near_rows(self.saved)
        self.assertEqual(len(reference), 3)
        self.assertTrue(all(r["coherent_reliable"] for r in reference))
        _, report, rows = fit(self.saved, mode="joint", width_m=68., near_weight="strong", reference_rows=reference)
        self.assertAlmostEqual(report["width_m"], 64.8, places=5)
        self.assertEqual(report["parameter_count"], 2)
        self.assertEqual([r["residual_row"] for r in rows], [10, 11, 12])
        self.assertTrue(all(r["effective_units_per_m"] > 2. for r in rows))
        self.saved["lower_sampling"] = "legacy"
        self.assertTrue(all(not r["coherent_reliable"] and r["paint_weight"] == 0. for r in frozen_near_rows(self.saved)))

    def test_inconsistent_nominal_geometry_is_rejected(self):
        self.xyz[0, 1] = -33.
        with self.assertRaisesRegex(ValueError, "68 m"):
            WidthGeometry(OfflineProblem(self.saved))

    def test_zero_weight_boundaries_do_not_constrain_width(self):
        kw = self.saved["estimate_kwargs"]
        kw["paired_lines_lst"] = [{}]
        weights = np.array([0., 0., 1., 1., 1.])
        kw["gb_matching_dict"]["observation_weights"] = [weights]
        geometry = WidthGeometry(OfflineProblem(self.saved))
        self.assertFalse(geometry.global_counts)
        self.assertFalse(geometry.tangent_counts)
        self.assertFalse(geometry.width_rows.any())
        with self.assertRaisesRegex(ValueError, "No boundary or tangent observations"):
            fit(self.saved, mode="joint")

        weights[1] = .1
        geometry = WidthGeometry(OfflineProblem(self.saved))
        self.assertEqual(geometry.global_counts, {28: 1})
        np.testing.assert_array_equal(np.flatnonzero(geometry.width_rows), [2, 3])

    def test_visualizer_resizes_entire_boundary_and_keeps_interior_arcs(self):
        expected = []
        for nominal in np.asarray(line_world_coords_3D):
            count = min(30, max(1, int(np.linalg.norm(nominal[1] - nominal[0]) / 2)))
            ends = width_anchors(nominal, 64.)
            if (nominal[:, 1] < -34.).all():
                ends[:, 1] += 2.
            points = np.linspace(*ends, count + 1)
            expected.extend(np.stack((points[:-1], points[1:]), axis=1))
        actual = width_wireframe(64.)
        np.testing.assert_allclose(actual[:len(expected)], expected, atol=1.e-12)
        np.testing.assert_array_equal(actual[len(expected):], line_world_coords_3D_interpolated[len(expected):])

    def test_sift_scales_follow_edge_order_in_both_directions(self):
        xy = np.zeros((2, 2))
        graph = {(0, 1): (xy, xy), (1, 2): (xy[:1], xy[:1])}
        records = [dict(frame_id_i=24, frame_id_j=25), dict(frame_id_i=23, frame_id_j=24,
                                                             residual_weights=[.25, 1.])]
        indices = {23: 0, 24: 1, 25: 2}
        weights = build_loc_residual_weights(records, indices, graph)
        factors, counts = local_row_scales(graph, weights)
        expected = [.25, .25, 1., 1., .25, .25, 1., 1., 1., 1., 1., 1.]
        np.testing.assert_array_equal(factors, expected)
        self.assertEqual(counts, {1.: 2, .25: 1})
        records[1]["residual_weights"] = [1.]
        with self.assertRaises(ValueError):
            build_loc_residual_weights(records, indices, graph)

    def test_weighted_match_file_through_production_entry_and_filtered_holdout(self):
        # Two different camera views, with one intentionally displaced match.
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "warmup_frames_dir"
            data.mkdir()
            checkpoint = root / "tripod_params_checkpoint2.npy"
            np.save(checkpoint, self.tripod)
            cameras = []
            for fid, pan in ((39934, -.2), (40051, -.18)):
                args = dict(K=None, w2c=None, dist_coeffs=np.zeros(1))
                args["K"], args["w2c"], _ = parse_params([1080, 1920], [.32, pan, 1.8], self.tripod,
                                                          np.zeros((1, 1)))
                xy = project(self.xyz, **args)
                cameras.append((args["K"], args["w2c"], args["dist_coeffs"]))
                np.save(data / f"{fid:05d}.npy", dict(args, index=fid, pts3d=self.xyz, pts2d=xy,
                                                      kpidx=np.array([1, 28, 24, 51, 6])))
            p = np.array([[720., 430.], [1040., 670.]])
            q = project(unproject(p, *cameras[0])[0], *cameras[1])
            q[1] += [9., 6.]
            weights = np.array([1., .4])
            masked_p = np.array([820., 530.])
            masked_q = np.array([930., 580.])
            mask_dir = root / "manual_masks"
            mask_dir.mkdir()
            image = np.zeros((1080, 1920), np.uint8)
            image[580, 930] = 255
            self.assertTrue(cv2.imwrite(str(mask_dir / "40051.png"), image))
            match_file = root / "matches.npy"
            np.save(match_file, [dict(frame_id_i=39934, frame_id_j=40051, num_matches=3,
                                      pts_cur=[p[0], masked_p, p[1]], pts_nb=[q[0], masked_q, q[1]],
                                      residual_weights=[1., .2, .4]),
                                 dict(frame_id_i=40051, frame_id_j=39934, num_matches=2,
                                      pts_cur=[q[0], masked_q], pts_nb=[p[0], masked_p])])
            out = root / "fit"
            argv = ["joint_refine_estimate.py", "--data_dir", str(data), "--tripod_path", str(checkpoint),
                    "--match_result", str(match_file), "--min_matches", "2", "--fixed_tripod",
                    "--sift_mask_dir", str(mask_dir),
                    "--out_dir", str(out), "--max_nfev", "50"]
            with patch.object(sys, "argv", argv):
                entry.main()
            cache = np.load(out / CACHE_PATH, allow_pickle=True).item()
            graph = cache["estimate_kwargs"]["loc_matching_dict"]
            self.assertEqual(set(graph), {(0, 1)})
            np.testing.assert_array_equal(graph[0, 1], (p, q))
            np.testing.assert_array_equal(cache["loc_residual_weights"][0, 1], weights)
            a, b = np.load(out / "refined_frames.npy", allow_pickle=True)
            def intrinsic(camera):
                return camera["K"], camera["w2c"], camera["dist_coeffs"]
            e12 = project(unproject(p, *intrinsic(a))[0], *intrinsic(b)) - q
            e21 = project(unproject(q, *intrinsic(b))[0], *intrinsic(a)) - p
            individual_squared = (e12**2 + e21**2).sum(axis=1)
            expected = 0.5 * np.sum(weights**2 * individual_squared)
            report = json.loads((out / "model.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(report["block_costs"]["local"], expected, places=8)
            self.assertGreater(abs(expected - 0.5 * individual_squared.sum()), 1.)
            self.assertAlmostEqual(report["sift_information_mass"], 1.16)

            # Hold out one endpoint in frame 39934; the surviving correspondence
            # must retain its own .4 multiplier through the identical mask.
            from analysis.geometry import spatial_width_validation as validation
            cache["estimate_kwargs"]["paired_lines_lst"] = [{}, {}]
            sites = {39934: [[*p[0], "near"]]}
            with patch.object(validation, "frozen_refs", return_value=([], [], sites)):
                audit = validation.holdout(cache)
            np.testing.assert_array_equal(cache["loc_residual_weights"][0, 1], [.4])
            np.testing.assert_array_equal(cache["estimate_kwargs"]["loc_matching_dict"][0, 1][0], p[1:])
            self.assertAlmostEqual(audit["match_weight_audit"]["after_sum_sq"], .16)


if __name__ == "__main__":
    unittest.main()
