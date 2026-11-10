import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from pitch_geometry import PITCH_GEOMETRY_VERSION
from pitch_result import ResultPitch, physical_wireframe
from viz_compare_frames import fitted_anchors, fitted_wireframe, width_wireframe


class PitchResultTests(unittest.TestCase):
    def setUp(self):
        self.model = dict(width_m=64., length_m=102., pitch_geometry_version=PITCH_GEOMETRY_VERSION)
        self.pitch = ResultPitch.read(self.model)

    def test_metadata_and_versionless_replay(self):
        params = dict(pitch_width_m=np.array(64.), pitch_length_m=np.array(102.),
                      pitch_geometry_version=np.array(PITCH_GEOMETRY_VERSION))
        self.assertEqual(ResultPitch.read(params=params), self.pitch)
        self.assertEqual(ResultPitch.read(self.model, params), self.pitch)
        with self.assertRaisesRegex(ValueError, 'length_m'):
            ResultPitch.read(dict(self.model, length_m=104.), params)
        with self.assertRaisesRegex(ValueError, 'version'):
            ResultPitch.read(dict(self.model, pitch_geometry_version='unknown'))

        legacy = ResultPitch.read(dict(width_m=64., length_m=102.))
        self.assertEqual(legacy.length_m, 105.)
        points = np.array([[-52.5, -34., 0.], [-8.82, -2.47, 0.], [-36., 20.16, 0.]])
        expected = points.copy()
        expected[0, 1] = -32.
        np.testing.assert_array_equal(fitted_anchors(points, None, legacy), expected)
        np.testing.assert_array_equal(legacy.anchors(points, None), expected)
        np.testing.assert_array_equal(fitted_wireframe(legacy), width_wireframe(64.))
        with self.assertRaisesRegex(ValueError, 'keypoint'):
            fitted_anchors(points, None, self.pitch)

        actual = fitted_anchors(points, [0, 37, 24], self.pitch)
        np.testing.assert_array_equal(actual[[0, 2]], [[-51., -32., 0.], [-34.5, 20.16, 0.]])
        self.assertAlmostEqual(np.linalg.norm(actual[1, :2]), 9.15)
        self.assertAlmostEqual(actual[1, 1] * -32., 9.15**2)

    def test_penalty_arcs_box_and_guides_share_physical_dimensions(self):
        paint, guides = physical_wireframe(self.pitch)
        np.testing.assert_array_equal(np.unique(guides[:, :, 1]), [-38., -36., -34.])
        self.assertEqual(np.max(abs(guides[:, :, 0])), 51.)
        curved = np.abs(paint[:, 1, :2] - paint[:, 0, :2]).min(axis=1) > 1.e-10
        for side in (-1, 1):
            ring = paint[curved & (side * paint[:, 0, 0] > 12.)].reshape(-1, 3)
            center = [side * 40., 0., 0.]
            np.testing.assert_allclose(np.linalg.norm(ring - center, axis=1), 9.15, atol=1e-10)
            self.assertAlmostEqual((side * ring[:, 0]).max(), 51. - 16.5)
            self.assertAlmostEqual((side * ring[:, 0]).min(), 40. - 9.15, places=3)
            np.testing.assert_allclose(self.pitch.corner([side * 36., 20.16, 0.]),
                                       [[side * 34.5, 20.16, 0.]])

    def test_penalty_arc_scoring_uses_the_painted_part_of_the_translated_circle(self):
        with patch.object(sys, 'path', [str(Path(__file__).resolve().parents[1] / 'analysis'), *sys.path]):
            from analysis.score_geometry_probe import circle_curve
        pose = np.eye(4)
        pose[2, 3] = 50.
        K = np.diag([100., 100., 1.])
        camera = dict(K=K, w2c=pose, dist_coeffs=[0.])
        for side in (-1, 1):
            circle = circle_curve(camera, self.pitch, 'penalty', {'penalty': ([side * 41.5, 0., 0.], 9.15)})
            np.testing.assert_array_equal(circle.center, [side * 40., 0., 0.])
            # The back of the mathematical circle is unpainted. Its closest painted point is a box intersection.
            signed, x, y, _ = circle.nearest(np.array([2 * side * (40. + 9.15), 0.]))
            self.assertGreater(abs(signed), 20.)
            self.assertAlmostEqual(x, 2 * side * (51. - 16.5))
            self.assertAlmostEqual(abs(y), 2 * np.sqrt(9.15**2 - 5.5**2))


if __name__ == '__main__':
    unittest.main()
