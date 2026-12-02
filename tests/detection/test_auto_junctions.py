import json
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from joinestimate.detection import auto_junctions
from joinestimate.detection.auto_junctions import detect_junctions


class AutomaticJunctionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((1080, 1920, 3), [53, 115, 62], dtype=np.uint8)
        self.world = np.array([36.0, 20.16, 0.0])
        self.center = np.array([960.0, 540.0])
        self.dir_x = np.array([1.0, 0.0])
        self.dir_y = np.array([0.0, 1.0])
        self.K = np.array([[600.0, 0.0, 960.0], [0.0, 600.0, 540.0], [0.0, 0.0, 1.0]])

    def paint(self, start, end):
        cv2.line(
            self.rgb,
            tuple(np.rint(start).astype(int)),
            tuple(np.rint(end).astype(int)),
            [210, 230, 218],
            3,
            cv2.LINE_AA,
        )

    def classify(self, network, kid=25, mask=None):
        pose = np.eye(4)
        pose[:2, :2] = np.column_stack([self.dir_x, self.dir_y])
        pose[:2, 3] = (self.center - self.K[:2, 2]) / 30 - pose[:2, :2] @ self.world[:2]
        pose[2, 3] = 20
        (row,) = detect_junctions(
            self.rgb,
            mask,
            np.array([kid]),
            np.array([network]),
            self.world[None],
            (self.K, pose, np.zeros(1)),
        )
        json.dumps(row, allow_nan=False)
        return row

    def test_two_terminating_rays_use_painted_intersection(self):
        self.paint(self.center, self.center + [130, 0])
        self.paint(self.center, self.center + [0, -130])
        r = self.classify(self.center + [4, 6])
        self.assertEqual(r["action"], "intersection", r)
        np.testing.assert_allclose([r["u"], r["v"]], self.center, atol=1.0)

    def test_uncut_stripe_beyond_corner_cannot_define_a_two_dimensional_corner(self):
        self.paint(self.center - [90, 0], self.center + [130, 0])
        self.paint(self.center, self.center + [0, -130])
        r = self.classify(self.center + [2, 3])
        self.assertEqual(r["action"], "normal", r)
        self.assertEqual(
            r["evidence"]["rejected_intersection"]["reason"],
            "stripe_continues_past_candidate",
        )
        self.assertAlmostEqual(np.hypot(r["nx"], r["ny"]), 1.0)

    def test_blank_patch_keeps_network_and_both_mask_encodings_exclude_paint(self):
        self.assertEqual(self.classify(self.center)["action"], "keep")
        self.paint(self.center, self.center + [130, 0])
        self.paint(self.center, self.center + [0, -130])
        for value in (1, 255):
            mask = np.zeros(self.rgb.shape[:2], np.uint8)
            mask[536:545, 956:965] = value
            r = self.classify(self.center, mask=mask)
            self.assertEqual((r["action"], r["reason"]), ("keep", "network_masked"))

    def test_outside_projection_needs_two_independent_arms_reaching_border(self):
        angle = -0.58
        self.dir_x = np.array([np.cos(angle), np.sin(angle)])
        self.dir_y = np.array([-np.sin(angle), np.cos(angle)])
        self.world = np.array([52.5, 20.16, 0.0])
        self.center = np.array([1970.0, 520.0])
        self.paint(self.center, self.center - 380 * self.dir_x)
        self.assertNotEqual(self.classify([1904.0, 530.0], kid=26)["action"], "drop")
        self.paint(self.center, self.center - 380 * self.dir_y)
        r = self.classify([1904.0, 530.0], kid=26)
        self.assertEqual(r["action"], "drop", r)
        self.assertIsNone(r["u"])
        self.assertGreater(r["evidence"]["crossing_xy"][0], 1920)

    def test_hough_ignores_out_of_range_votes_for_distant_visible_stations(self):
        # A 4-degree orientation error at the outside guide moves the true
        # intercept by >22 pixels. Multiple wrong slopes vote outside the
        # search window if their intercept is measured at the guide.
        d = np.arange(240.0, 421.0, 4.0)
        offset = 0.07 * (d - 330.0)
        values = np.full(d.shape, 45.0)
        seed = np.array([-150.0, 80.0])
        tangent = np.array([np.cos(0.31), np.sin(0.31)])
        normal = np.array([-tangent[1], tangent[0]])
        # Feed ideal, known samples to exercise only the accumulator and fit.
        with patch.object(
            auto_junctions,
            "_profiles",
            return_value=(np.arange(len(d)), offset, values),
        ):
            arm = auto_junctions._fit(None, None, seed, tangent, d, 1.0, 20)
        self.assertIsNotNone(arm)
        np.testing.assert_allclose(arm.anchor, seed - 23.1 * normal, atol=1e-7)
        self.assertAlmostEqual(
            float(arm.tangent @ normal / (arm.tangent @ tangent)), 0.07
        )

    def test_landmark_behind_camera_keeps_network(self):
        pose = np.eye(4)
        pose[2, 3] = -10.0
        (row,) = detect_junctions(
            self.rgb,
            None,
            [25],
            self.center[None],
            self.world[None],
            (self.K, pose, None),
        )
        self.assertEqual(
            (row["action"], row["reason"]), ("keep", "degenerate_projection")
        )
