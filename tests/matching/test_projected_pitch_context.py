import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np


def overhead(shape, focal=100., xy=(0., 0.), distortion=()):
    h, w = shape
    K = np.array([[focal, 0., (w-1)/2], [0., focal, (h-1)/2], [0., 0., 1.]])
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = [-xy[0], xy[1], 100.]
    return dict(K=K, w2c=pose, dist_coeffs=np.asarray(distortion))


@unittest.skipUnless(find_spec("torch"), "spatial matching uses torch")
class ProjectedPitchContextTests(unittest.TestCase):
    def test_actual_template_enlargement_with_nondefault_size_and_radius(self):
        from joinestimate.matching import match_spatial_frames as sp
        for shape, focal, radius in [((193, 321), 100., 12), ((240, 350), 200., 17)]:
            frame = overhead(shape, focal)
            with patch.object(sp, "projected_pitch_mask", side_effect=AssertionError("unexpected fallback")):
                mask = sp.projected_pitch_context_mask(frame, shape, length_m=80., width_m=48., margin_px=radius)
            expected_half = np.array([40., 24.]) * focal / 100. + radius
            y, x = np.nonzero(mask)
            self.assertEqual(mask.dtype, np.bool_)
            self.assertEqual(mask.shape, shape)
            np.testing.assert_allclose([(x.max()-x.min())/2, (y.max()-y.min())/2], expected_half, atol=.6)
            self.assertEqual(mask.sum(), (x.max()-x.min()+1)*(y.max()-y.min()+1))

    def test_distorted_camera_and_clipped_edges(self):
        from joinestimate.matching import match_spatial_frames as sp
        shape = (240, 360)
        frame = overhead(shape, 220., xy=(35., -25.), distortion=(.08, -.01, .001, -.002))
        dims = dict(length_m=103., width_m=62.)
        field = sp.projected_pitch_mask(frame, shape, **dims)
        result = sp.projected_pitch_context_mask(frame, shape, margin_px=12, **dims)
        self.assertFalse((field & ~result).any())
        self.assertGreater(np.count_nonzero(result & ~field), 500)

    def test_exact_fallbacks_for_empty_full_horizon_and_unreliable_lens(self):
        from joinestimate.matching import match_spatial_frames as sp
        shape = (111, 183)
        horizon = overhead(shape)
        horizon["K"][1, 2] += .25
        horizon["w2c"][:3, :3] = [[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]]
        horizon["w2c"][:3, 3] = [0., 10., 15.]
        cameras = [overhead(shape, xy=(500., 100.)), overhead(shape, focal=800.), horizon,
                   overhead(shape, focal=70., distortion=(-.9, .01))]
        for cam in cameras:
            dims = dict(length_m=100., width_m=60.)
            expected = sp.pitch_context_mask(sp.projected_pitch_mask(cam, shape, **dims), 16)
            with patch.object(sp, "pitch_context_mask", wraps=sp.pitch_context_mask) as fallback:
                got = sp.projected_pitch_context_mask(cam, shape, margin_px=16, **dims)
                fallback.assert_called_once()
            np.testing.assert_array_equal(got, expected)

    def test_radius_validation_and_subpixel_only_intersection(self):
        from joinestimate.matching import match_spatial_frames as sp
        # This subpixel field is centered strictly between native pixel centers.
        shape = (80, 140)
        frame = overhead(shape)
        dims = dict(length_m=.05, width_m=.05)
        self.assertFalse(sp.projected_pitch_context_mask(frame, shape, margin_px=32, **dims).any())
        expected = sp.projected_pitch_mask(frame, shape)
        np.testing.assert_array_equal(sp.projected_pitch_context_mask(frame, shape, margin_px=0), expected)
        for radius in (-1, True, 4.5):
            with self.assertRaisesRegex(ValueError, "nonnegative integer"):
                sp.projected_pitch_context_mask(frame, shape, margin_px=radius)
        with self.assertRaisesRegex(ValueError, "positive native"):
            sp.projected_pitch_context_mask(frame, (0, 200), margin_px=4)
