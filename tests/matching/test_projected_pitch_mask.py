import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np

from joinestimate.utils import unproject


def camera(center, target, coeffs=(0.,), focal=230.):
    center = np.asarray(center, dtype=float)
    forward = np.asarray(target, dtype=float) - center
    forward /= np.linalg.norm(forward)
    right = np.cross([0., 0., 1.], forward)
    right /= np.linalg.norm(right)
    rotation = np.stack((right, np.cross(forward, right), forward))
    pose = np.eye(4)
    pose[:3, :3] = rotation
    pose[:3, 3] = -rotation @ center
    return dict(K=np.array([[focal, 0., 93.25], [0., focal * 1.03, 64.75], [0., 0., 1.]]),
                w2c=pose, dist_coeffs=np.array(coeffs))


@unittest.skipUnless(find_spec("torch"), "the spatial matching module uses torch")
class ProjectedPitchTests(unittest.TestCase):
    shape = (127, 191)

    def compare(self, frame, length=103.3, width=64.2):
        from joinestimate.matching.match_spatial_frames import projected_pitch_mask
        actual = projected_pitch_mask(frame, self.shape, length_m=length, width_m=width)
        h, w = self.shape
        raw = np.stack(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)), axis=-1)
        ground, front = unproject(raw.reshape(-1, 2), **frame, grounding=True)
        expected = front & (np.abs(ground[:, :2]) <= np.array([length, width]) / 2).all(axis=1)
        self.assertEqual(actual.dtype, np.bool_)
        np.testing.assert_array_equal(actual, expected.reshape(self.shape))
        return actual

    def test_clipped_curved_pitch_obeys_native_pixel_centers(self):
        frame = camera((5., -80., -20.), (28., -18., 0.), (.45, -.04, .012, -.006, .003))
        image = self.compare(frame)
        self.assertTrue(image.any() and not image.all())
        narrower = self.compare(frame, length=95.4, width=56.1)
        self.assertGreater(np.count_nonzero(image & ~narrower), 100)

    def test_horizon_crossing_shows_visible_ground(self):
        frame = camera((3., -8., -7.), (40., -2., 0.), (-.03,), focal=110.)
        image = self.compare(frame)
        self.assertTrue(image.any() and not image.all())

    def test_offscreen_all_behind_and_image_fully_contained(self):
        self.assertFalse(self.compare(camera((0., -90., -20.), (0., -120., -22.))).any())
        self.assertFalse(self.compare(camera((0., -90., -20.), (240., -5., 0.), focal=950.)).any())
        self.assertTrue(self.compare(camera((0., -90., -20.), (0., 0., 0.), focal=2500.)).all())

    def test_ill_conditioned_inverse_uses_native_ground_intersections(self):
        from joinestimate.matching import match_spatial_frames as spatial
        frame = camera((0., -85., -19.), (2., -6., 0.), (-.8, .02, .01, -.015), focal=90.)
        with patch.object(spatial, "_inverse_pitch_mask", wraps=spatial._inverse_pitch_mask) as fallback:
            self.compare(frame)
            self.assertTrue(fallback.called)
        with self.assertRaisesRegex(ValueError, "length and width"):
            spatial.projected_pitch_mask(frame, self.shape, length_m=0)
        for coeffs in ([np.nan], [0.] * 6):
            with self.assertRaisesRegex(ValueError, "distortion coefficients"):
                spatial.projected_pitch_mask(dict(frame, dist_coeffs=coeffs), self.shape)
