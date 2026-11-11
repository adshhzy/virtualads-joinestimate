import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from calibration_api import calibrate_keyframes, match_keyframes
from utils import keypoint_world_coords_2D, parse_params, project, unproject


def make_inputs():
    resolution = (240, 480)
    tripod = np.array([0., 92., -19., 0.])
    ids = np.array([0, 1, 2, 4, 5, 24, 25, 27, 28, 29])
    world = np.column_stack((np.asarray(keypoint_world_coords_2D)[ids], np.zeros(len(ids))))
    frames = []
    for fid, ptz in ((91000, [.60, .02, 1.37]), (71, [.62, -.01, 1.36])):
        K, pose, dc = parse_params(resolution, ptz, tripod, np.zeros((1, 1)))
        frames.append(dict(frame_id=fid, K=K, w2c=pose, dist_coeffs=dc, kpidx=ids,
                           gbpts_3d=world, gbpts_2d=project(world, K, pose, dc),
                           image_bgr=np.zeros((*resolution, 3), dtype=np.uint8)))
    p = np.column_stack((np.arange(14) * 15. + 100., np.full(14, 120.)))
    a, b = frames
    world_rays, _ = unproject(p, a["K"], a["w2c"], a["dist_coeffs"])
    q = project(world_rays, b["K"], b["w2c"], b["dist_coeffs"])
    a["bbox"] = [99, 119, 101, 121]
    b["sift_mask"] = np.zeros(resolution, np.uint8)
    x, y = np.rint(q[1]).astype(int)
    b["sift_mask"][y, x] = 255
    match = dict(frame_id_i=91000, frame_id_j=71, pts_cur=p, pts_nb=q,
                 residual_weights=np.arange(1, 15) / 14.)
    return frames, tripod, match


class InMemoryCalibrationTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("lightglue"), "cached SIFT matching uses the optional LightGlue package")
    def test_standalone_matches_both_branches_and_feeds_calibration(self):
        import torch

        frames, tripod, _ = make_inputs()
        x, y = np.meshgrid(np.arange(-28., 29., 7.), np.arange(-18., 19., 6.))
        world = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        # An identifiable descriptor per world point lets the real geometric filters run on CPU.
        descriptors = np.eye(128, dtype=np.float32)[:len(world)]
        central = (abs(world[:, 0]) <= 14.) & (abs(world[:, 1]) <= 12.)
        for row in frames:
            row["image_bgr"][:] = (40, 135, 65)
            xy = project(world, row["K"], row["w2c"], row["dist_coeffs"]).astype(np.float32)
            row["loc_feats"] = dict(keypoints=xy, descriptors=descriptors, scales=np.ones(len(xy)),
                                    oris=np.zeros(len(xy)), image_size=(480, 240),
                                    local_features_mask=central.copy())
        person = frames[0]["loc_feats"]["keypoints"][29]
        caption = frames[1]["loc_feats"]["keypoints"][31]
        frames[0]["bboxes"] = None
        frames[0]["bbox"] = [*person, *person]
        frames[1]["sift_mask"].fill(0)
        u, v = np.rint(caption).astype(int)
        frames[1]["sift_mask"][v, u] = 255
        minimal = [{k: v for k, v in r.items() if k not in ("kpidx", "gbpts_2d", "gbpts_3d")} for r in frames]

        def matcher(inputs):
            a, b = (inputs[k]["descriptors"][0].argmax(dim=1) for k in ("image0", "image1"))
            pairs = torch.nonzero(a[:, None] == b)
            return dict(matches=[pairs], scores=[torch.ones(len(pairs))])

        with ExitStack() as scope:
            for name in ("calibration_api.fit", "numpy.load", "numpy.save", "cv2.imread", "cv2.SIFT_create"):
                scope.enter_context(patch(name, side_effect=AssertionError(name)))
            matches = match_keyframes(minimal, device="cpu", matcher=matcher)
        edge, = matches
        self.assertEqual((edge["frame_id_i"], edge["frame_id_j"]), (71, 91000))
        self.assertEqual(set(edge["residual_weights"]), {1., .1})
        self.assertEqual(edge["num_matches"], len(edge["pts_cur"]))
        # The caption is on i. The expanded person box is on j.
        self.assertFalse(np.any((np.rint(edge["pts_cur"]) == [u, v]).all(axis=1)))
        near_person = np.abs(np.rint(edge["pts_nb"]) - np.rint(person)) <= 7.
        self.assertFalse(np.any(near_person.all(axis=1)))
        for row in frames:
            np.testing.assert_array_equal(row["loc_feats"]["local_features_mask"], central)
        with patch("calibration_api._match_features", side_effect=AssertionError("rematched")):
            result = calibrate_keyframes(frames, tripod_init=tripod, matches=matches,
                                         distort_init=[[0.]], detection_workers=1)
        used, = result.matches
        for key in edge:
            np.testing.assert_array_equal(used[key], edge[key])

    def test_standalone_requires_cached_features_even_without_global_points(self):
        frames, _, _ = make_inputs()
        for row in frames:
            del row["kpidx"], row["gbpts_2d"], row["gbpts_3d"]
        with self.assertRaisesRegex(ValueError, "loc_feats"):
            match_keyframes(frames, device="cpu")

    def test_real_two_stage_without_sample_io(self):
        frames, tripod, match = make_inputs()
        original_world = frames[0]["gbpts_3d"].copy()
        with ExitStack() as scope:
            for name in ("numpy.load", "numpy.save", "numpy.savez", "cv2.imread", "cv2.imwrite",
                         "calibration_api._match_features"):
                scope.enter_context(patch(name, side_effect=AssertionError(name)))
            result = calibrate_keyframes(frames, tripod_init=tripod, matches=[match],
                                         distort_init=[[0.]], detection_workers=1)
        self.assertEqual(list(result.cameras), [91000, 71])
        used, = result.matches
        for key in ("pts_cur", "pts_nb", "residual_weights"):
            np.testing.assert_array_equal(used[key], match[key][2:])
        self.assertEqual(result.stage2["observations"]["sift_matches"], 12)
        self.assertEqual(result.stage2["observations"]["line_points"], 0)
        for row in frames:
            cam = result.cameras[row["frame_id"]]
            np.testing.assert_allclose(cam["K"], row["K"], rtol=0, atol=1.e-6)
            np.testing.assert_allclose(cam["w2c"], row["w2c"], rtol=0, atol=1.e-6)
            np.testing.assert_allclose(cam["gbpts_3d"], original_world, rtol=0, atol=1.e-6)
        np.testing.assert_array_equal(frames[0]["gbpts_3d"], original_world)
        self.assertAlmostEqual(result.pitch_length_m, 105., places=6)
        self.assertAlmostEqual(result.pitch_width_m, 68., places=6)

    def test_reject_wrong_camera_mask_and_pair_ids(self):
        frames, tripod, match = make_inputs()
        reverse = dict(match, frame_id_i=71, frame_id_j=91000)
        for batch, records, message in (
            ([frames[0], frames[0]], [match], "duplicate ID"),
            ([frames[0], dict(frames[1], sift_mask=np.zeros((4, 4), bool))], [match], "sift_mask"),
            (frames, [dict(match, frame_id_j=91001)], "Unknown frame"),
            (frames, [match, reverse], "duplicate SIFT edge"),
            (frames, [], "10 valid correspondences"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                calibrate_keyframes(batch, tripod_init=tripod, matches=records, detection_workers=1)
