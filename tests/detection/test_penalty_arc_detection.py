import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.spatial import cKDTree

from joinestimate.detection.parallel_paint_detection import TWO_STAGE_DETECTOR, measure_frames
from joinestimate.geometry.pitch_result import arc_angles
from joinestimate.soccer_lsd import SoccerLSD, project


class PenaltyArcDetectionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((500, 1360, 3), (56, 126, 67), dtype=np.uint8)
        self.K = np.array([[800., 0., 680.], [0., 800., 250.], [0., 0., 1.]])
        self.pose = np.eye(4)
        self.pose[2, 3] = 66.
        self.distortion = np.array([.044])
        self.detector = SoccerLSD(**TWO_STAGE_DETECTOR)

    def draw_arc(self, label, *, inside=False, length=105.):
        center, rad = self.detector.circle_dict_3d[label]
        center = center + [np.sign(center[0]) * (length - 105.) / 2., 0., 0.]
        lo, hi = arc_angles(center, rad)
        angles = np.linspace(hi if inside else lo, lo + 2*np.pi if inside else hi, 500)
        world = center + rad * np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
        pixels = project(world, self.K, self.pose, self.distortion)
        cv2.polylines(self.rgb, [np.rint(pixels).astype(np.int32)], False, (218, 225, 214), 4, cv2.LINE_AA)
        return pixels

    def draw_front(self, side):
        line = self.detector.lines_dict_3d[f"Big rect. {side} main"]
        uv = project(np.linspace(*line, 350), self.K, self.pose, self.distortion)
        cv2.polylines(self.rgb, [np.rint(uv).astype(np.int32)], False, (218, 225, 214), 4, cv2.LINE_AA)

    def detect(self, **kwargs):
        return self.detector(self.rgb, self.K, self.pose, self.distortion, **kwargs)

    def test_both_finite_arcs_from_native_paint(self):
        truth = {}
        for side in ("left", "right"):
            label = "Circle " + side
            truth[label] = self.draw_arc(label)
            self.draw_front(side)
        marks = self.detect()
        for label, native_line in truth.items():
            points = marks[label]["2d_pts"]
            self.assertGreaterEqual(len(points), 3)
            self.assertLessEqual(len(points), 12)
            self.assertLess(cKDTree(native_line).query(points)[0].max(), 1.5)

    def test_box_front_and_back_of_unpainted_circle_are_not_accepted(self):
        for side in ("left", "right"):
            self.draw_front(side)
            self.draw_arc("Circle " + side, inside=True)
        marks = self.detect()
        self.assertNotIn("Circle left", marks)
        self.assertNotIn("Circle right", marks)

    def test_exclusion_mask_and_boxes_remove_only_covered_arc_stations(self):
        self.draw_arc("Circle left")
        right = self.draw_arc("Circle right")
        mask = np.zeros(self.rgb.shape[:2], dtype=np.uint8)
        mask[:, :680] = 255
        y = self.rgb.shape[0] // 2
        marks = self.detect(arc_exclusion_mask=mask, invalid_bbox_lst=[[680, y, 1359, 499]])
        self.assertNotIn("Circle left", marks)
        points = marks["Circle right"]["2d_pts"]
        self.assertTrue(np.all(points[:, 1] < y))
        self.assertLess(cKDTree(right).query(points)[0].max(), 1.5)

    def test_worker_measures_resized_pitch_and_returns_nominal_circle(self):
        true_left = self.draw_arc("Circle left", length=95.)
        self.draw_arc("Circle right", length=95.)
        blocked = np.zeros(self.rgb.shape[:2], dtype=bool)
        blocked[:, 680:] = True
        job = (5, self.K, self.pose, self.distortion, [], self.rgb[:, :, ::-1], blocked)
        (marks, _, _), = measure_frames([job], None, TWO_STAGE_DETECTOR, 65., 95., workers=1)
        self.assertNotIn("Circle right", marks)
        center, radius = marks["Circle left"]["3d_circle"]
        np.testing.assert_array_equal(center, [-41.5, 0., 0.])
        self.assertEqual(radius, 9.15)
        self.assertLess(cKDTree(true_left).query(marks["Circle left"]["2d_pts"])[0].max(), 1.5)

    def test_disk_input_receives_arc_exclusions_and_preserves_existing_line_points(self):
        self.draw_arc("Circle left")
        self.draw_front("left")
        mask = np.ones(self.rgb.shape[:2], dtype=np.uint8)
        with TemporaryDirectory() as folder:
            self.assertTrue(cv2.imwrite(str(Path(folder) / "00005.png"), self.rgb[:, :, ::-1]))
            job = (5, self.K, self.pose, self.distortion, [])
            (base, _, _), = measure_frames([job], folder, TWO_STAGE_DETECTOR, 68., 105., workers=1)
            (masked, _, _), = measure_frames([(*job, mask)], folder, TWO_STAGE_DETECTOR, 68., 105., workers=1)
        self.assertIn("Circle left", base)
        self.assertNotIn("Circle left", masked)
        self.assertIn("Big rect. left main", base)
        np.testing.assert_array_equal(base["Big rect. left main"]["2d_pts"], masked["Big rect. left main"]["2d_pts"])
