import json
import unittest

import numpy as np

from joinestimate.geometry.pitch_geometry import global_world
from joinestimate.solver.stage1_consensus import reweight_stage1_observations
from utils import project


def example(height=1080):
    scale = height / 1080.
    cams = []
    for f in (100., 200.):
        K = np.diag([f * scale, f * scale, 1.])
        K[:2, 2] = [960. * scale, 540. * scale]
        pose = np.eye(4)
        pose[2, 3] = 100.
        cams.append((K, pose, np.zeros(1)))
    ids = np.array([0, 53, 53, 53])
    nominal = np.array([[-52.5, -34., 0.], [0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    width, length = 61., 100.
    xy = project(global_world(nominal, ids, width, length), *cams[0])
    xy[:, 0] += scale * np.array([25., 100., 400., 0.])
    gb = dict(kpidx=[ids, np.empty(0, dtype=int)], pts3d=[nominal, np.empty((0, 3))],
              pts2d=[xy, np.empty((0, 2))], observation_weights=[np.array([2., 2., 0., 1.]), np.empty(0)])
    p = scale * np.array([[960., 540.], [963., 530.], [963., 530.]])
    q = scale * np.array([[960., 540.], [986., 520.], [1036., 520.]])
    graph = {(0, 1): (p, q)}
    saved = dict(estimate_kwargs=dict(gb_matching_dict=gb, resolution=(height, 1920*scale),
                                      loc_matching_dict=graph),
                 loc_residual_weights={(0, 1): np.array([1., .1, 0.])})
    return saved, tuple(zip(*cams)), dict(width_m=width, length_m=length)


def corner_example(height=1080):
    scale = height/1080.
    saved, first, report = example(height)
    saved["frame_ids"] = [73, 118]
    gb = saved["estimate_kwargs"]["gb_matching_dict"]
    ids = np.array([19, 53])
    world = np.array([[-52.5, 9.16, 0.], [0., 0., 0.]])
    camera = [v[0] for v in first]
    predicted = project(global_world(world, ids, report["width_m"], report["length_m"]), *camera)
    gb["kpidx"][0] = ids
    gb["pts3d"][0] = world
    gb["pts2d"][0] = predicted + [80.*scale, 0.]
    gb["observation_weights"][0] = np.ones(2)
    offsets = np.array([[0., -60.], [0., 0.], [0., 60.]])*scale
    marks = [{"Side line left": {"2d_pts": predicted[0] + offsets}}, {}]
    return saved, first, report, marks


class Stage1ConsensusTests(unittest.TestCase):
    def test_uses_fitted_geometry_prior_weights_and_two_transfer_directions(self):
        saved, first, report = example()
        result, stats = reweight_stage1_observations(saved, first, report, global_threshold_px=25.,
                                                     sift_threshold_px=12.)
        before = saved["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0]
        global_weights = result["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0]
        np.testing.assert_array_equal(before, [2., 2., 0., 1.])
        np.testing.assert_allclose(global_weights, [2., 1., 0., 1.])
        # A 20 px transfer error in the second camera is 10 px in the first.
        err = np.hypot(20., 10.) / np.sqrt(2.)
        np.testing.assert_allclose(result["loc_residual_weights"][0, 1], [1., .1 * np.sqrt(12./err), 0.])
        np.testing.assert_array_equal(saved["loc_residual_weights"][0, 1], [1., .1, 0.])
        self.assertIs(result["estimate_kwargs"]["loc_matching_dict"], saved["estimate_kwargs"]["loc_matching_dict"])
        self.assertEqual(stats["global"]["downweighted"], 1)
        self.assertEqual(stats["sift"]["downweighted"], 1)
        json.dumps(stats, allow_nan=False)

    def test_scales_with_resolution_and_handles_empty_edges_and_default_priors(self):
        full = example()
        half = example(540)
        for saved, _, _ in [full, half]:
            del saved["loc_residual_weights"]
            del saved["estimate_kwargs"]["gb_matching_dict"]["observation_weights"]
            saved["estimate_kwargs"]["loc_matching_dict"][1, 0] = (np.empty((0, 2)), np.empty((0, 2)))
        a, _ = reweight_stage1_observations(*full)
        b, stats = reweight_stage1_observations(*half)
        self.assertEqual(stats["global"]["threshold_px"], 4.)
        self.assertEqual(stats["sift"]["threshold_px"], 8.)
        for edge in a["loc_residual_weights"]:
            np.testing.assert_allclose(a["loc_residual_weights"][edge], b["loc_residual_weights"][edge])
        np.testing.assert_allclose(a["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0],
                                   b["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0])
        half[0]["estimate_kwargs"]["loc_matching_dict"] = {}
        _, stats = reweight_stage1_observations(*half)
        self.assertEqual(stats["sift"]["active_before"], 0)
        self.assertIsNone(stats["sift"]["p90_px"])

    def test_finite_behind_camera_projection_gets_zero_weight(self):
        saved, first, report = example()
        gb = saved["estimate_kwargs"]["gb_matching_dict"]
        gb["pts3d"][0][3, 2] = -200.
        result, stats = reweight_stage1_observations(saved, first, report)
        self.assertEqual(result["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0][3], 0.)
        self.assertEqual(stats["global"]["behind_camera"], 1)
        self.assertEqual(stats["global"]["active_after"], 2)

    def test_invalid_threshold_rejected(self):
        for t in (0., -1., float("nan"), float("inf")):
            with self.subTest(t=t), self.assertRaises(ValueError):
                reweight_stage1_observations(*example(), sift_threshold_px=t)

    def test_hard_rejection_requires_a_conflicting_incident_paint_line(self):
        for height in (540, 1080):
            with self.subTest(height=height):
                saved, first, report, marks = corner_example(height)
                soft, _ = reweight_stage1_observations(saved, first, report, global_reject_px=None, paint_marks=marks)
                result, audit = reweight_stage1_observations(saved, first, report, paint_marks=marks)
                weights = result["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0]
                self.assertEqual(weights[0], 0.)
                self.assertEqual(weights[1], soft["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0][1])
                self.assertEqual(audit["global"]["hard_rejected"], 1)
                rejected, arc = audit["global"]["candidates"]
                self.assertEqual((rejected["frame_id"], rejected["key_id"], rejected["reason"]), (73, 19, "paint_conflict"))
                self.assertEqual(arc["reason"], "not_straight_intersection")
                self.assertGreater(rejected["lines"]["Side line left"]["observed_normal_px"], 30.)
                self.assertEqual(audit["global"]["reject_threshold_px"], 65.*height/1080.)
                np.testing.assert_array_equal(saved["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0], [1., 1.])
                json.dumps(audit, allow_nan=False)

    def test_occluded_unobserved_reviewed_and_unrelated_marks_remain_soft(self):
        saved, first, report, marks = corner_example()
        xy = saved["estimate_kwargs"]["gb_matching_dict"]["pts2d"][0][0]
        pixels = marks[0]["Side line left"]["2d_pts"]
        mask = np.zeros((1080, 1920), dtype=np.uint8)
        for mode, expected in (("landmark", "masked_or_outside"), ("paint", "inconclusive"),
                               ("reviewed", "reviewed"), ("unrelated", "inconclusive"),
                               ("beyond_extent", "inconclusive"), ("no_paint", "inconclusive")):
            with self.subTest(mode=mode):
                values = mask.copy()
                known_marks = marks
                reviewed = ()
                if mode == "landmark":
                    u, v = np.rint(xy).astype(int)
                    values[v, u] = 255
                if mode == "paint":
                    u, v = np.rint(pixels[0]).astype(int)
                    values[v, u] = 255
                if mode == "reviewed":
                    reviewed = [{"frame": 73, "key_id": 19}]
                if mode == "unrelated":
                    known_marks = [{"Middle line": marks[0]["Side line left"]}, {}]
                if mode == "beyond_extent":
                    known_marks = [{"Side line left": {"2d_pts": pixels + [0., 230.]}}, {}]
                if mode == "no_paint":
                    known_marks = [{}, {}]
                result, audit = reweight_stage1_observations(saved, first, report, paint_marks=known_marks,
                        occlusion_masks={73: values, 118: values}, reviewed_corners=reviewed)
                w = result["estimate_kwargs"]["gb_matching_dict"]["observation_weights"][0][0]
                self.assertAlmostEqual(w, np.sqrt(8./80.))
                self.assertEqual(audit["global"]["candidates"][0]["reason"], expected)
                self.assertEqual(audit["global"]["hard_rejected"], 0)

    def test_real_intersection_at_detector_pixel_and_threshold_validation(self):
        saved, first, report, marks = corner_example()
        line = marks[0]["Side line left"]["2d_pts"]
        marks[0]["Side line left"]["2d_pts"] = line + [80., 0.]
        marks[0]["Small rect. left bottom"] = {"2d_pts": line[1] + [[0., 0.], [80., 0.], [120., 0.]]}
        _, audit = reweight_stage1_observations(saved, first, report, paint_marks=marks)
        self.assertEqual(audit["global"]["candidates"][0]["reason"], "paint_supported")
        self.assertEqual(audit["global"]["active_after"], 2)
        for t in (7., np.nan, np.inf):
            with self.subTest(t=t), self.assertRaises(ValueError):
                reweight_stage1_observations(saved, first, report, paint_marks=marks, global_reject_px=t)


if __name__ == "__main__":
    unittest.main()
