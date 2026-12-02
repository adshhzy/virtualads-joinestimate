import unittest

import cv2
import numpy as np
from scipy.spatial import cKDTree

from joinestimate.detection.ordinary_line_sampling import distorted_visible_curves, measure_visible_line
from joinestimate.soccer_lsd import SoccerLSD


class OrdinaryPaintTests(unittest.TestCase):
    def setUp(self):
        self.height, self.width = 420, 640
        self.camera = np.array([[350., 0., 320.], [0., 350., 160.], [0., 0., 1.]])
        self.pose = np.eye(4)
        self.dist_coeffs = np.array([.34])
        self.line = np.array([[-.80, .43, 1.], [.80, .43, 1.]])
        self.curves = distorted_visible_curves(
            self.line, self.camera, self.pose, self.dist_coeffs, (self.height, self.width), 30.)
        self.lsd = cv2.createLineSegmentDetector(
            refine=cv2.LSD_REFINE_STD, sigma_scale=.6, scale=1.)
        self.image = np.full((self.height, self.width, 3), [49, 115, 43], np.uint8)

    def measure(self, *, boxes=None, allowed=None, boundary=False):
        return measure_visible_line(
            self.image, cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY), self.curves, self.lsd,
            boxes, allowed, 30., .005, 5, 12, boundary=boundary,
        )

    def test_clipped_lens_corridor_curves_in_original_pixels(self):
        self.assertEqual(len(self.curves), 1)
        curve = self.curves[0]
        self.assertGreater(curve[0, 1] - curve[len(curve) // 2, 1], 25.)
        np.testing.assert_array_less(np.linalg.norm(np.diff(curve, axis=0), axis=1), 1.001)
        behind = self.line.copy()
        behind[:, 2] = -1.
        self.assertEqual(distorted_visible_curves(
            behind, self.camera, self.pose, self.dist_coeffs, (self.height, self.width), 30.), [])

    def test_disjoint_native_paint_and_both_exclusion_types(self):
        curve = self.curves[0]
        shifted = curve + [0., 10.]
        fragments = [shifted[(shifted[:, 0] > a) & (shifted[:, 0] < b)]
                     for a, b in ((35, 235), (400, 605))]
        for fragment in fragments:
            cv2.polylines(self.image, [np.rint(fragment).astype(np.int32)], False,
                          (240, 240, 240), 7, cv2.LINE_AA)
        boxes = np.array([[114., 200., 195., 380.]])
        allowed = np.ones((self.height, self.width), dtype=bool)
        allowed[:, 466:537] = False
        result = self.measure(boxes=boxes, allowed=allowed)
        self.assertIsNotNone(result)
        points = result["2d_pts"]
        self.assertEqual(points.dtype, np.float64)
        self.assertGreaterEqual(len(points), 3)
        self.assertTrue(((points[:, 0] < 233) | (points[:, 0] > 401)).all())
        self.assertTrue(((points[:, 0] < 114) | (points[:, 0] > 195)).all())
        self.assertTrue(((points[:, 0] < 466) | (points[:, 0] >= 537)).all())
        self.assertTrue((points[:, 0] < 233).any() and (points[:, 0] > 401).any())
        self.assertLess(cKDTree(np.vstack(fragments)).query(points)[0].max(), 2.)

    def test_projected_corridor_is_not_itself_a_paint_measurement(self):
        self.assertIsNone(self.measure())

    def test_bright_track_border_lacks_native_bilateral_turf(self):
        curve = self.curves[0]
        row = np.interp(np.arange(self.width), curve[:, 0], curve[:, 1])
        above = np.arange(self.height)[:, None] < row
        self.image[above] = [142, 87, 65]
        cv2.polylines(self.image, [np.rint(curve).astype(np.int32)], False,
                      (225, 225, 225), 3, cv2.LINE_AA)
        self.assertIsNone(self.measure(boundary=True))

    def test_public_detector_respects_native_ordinary_exclusion_mask(self):
        detector = SoccerLSD()
        detector.effective_line_name_prefix = ["Side line left"]
        detector.lines_dict_3d = {"Side line left": self.line}
        pixels = np.rint(self.curves[0]).astype(np.int32)
        cv2.polylines(self.image, [pixels], False, (240, 240, 240), 4, cv2.LINE_AA)
        kwargs = dict(image=self.image, K=self.camera, w2c=self.pose, dist_coeffs=self.dist_coeffs)
        self.assertIn("Side line left", detector.measure_ordinary_lines(**kwargs))
        self.assertEqual(detector.measure_ordinary_lines(
            **kwargs, ordinary_exclusion_mask=np.ones((self.height, self.width), dtype=bool)), {})


if __name__ == "__main__":
    unittest.main()
