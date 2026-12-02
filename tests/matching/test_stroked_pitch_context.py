import unittest
from importlib.util import find_spec

import cv2
import numpy as np


@unittest.skipUnless(find_spec("torch"), "the spatial matching module uses torch")
class StrokedPitchContextTests(unittest.TestCase):
    def test_clipped_pitch_hole_and_disconnected_patch_use_visible_pixel_centers(self):
        from joinestimate.matching.match_spatial_frames import stroked_pitch_context_mask

        field = np.zeros((180, 260), dtype=bool)
        field[:155, :160] = True
        field[15:115, 10:110] = False
        field[120:145, 230:] = True
        original = field.copy()
        distance = cv2.distanceTransform((~field).view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        for radius in (0, 5, np.int64(32), 74, 10**9):
            with self.subTest(radius=radius):
                context = stroked_pitch_context_mask(field, radius)
                self.assertEqual(context.dtype, np.bool_)
                np.testing.assert_array_equal(context, distance <= radius)
        np.testing.assert_array_equal(field, original)

    def test_rasterized_diagonal_can_round_to_an_extra_pixel(self):
        from joinestimate.matching.match_spatial_frames import stroked_pitch_context_mask

        field = np.eye(128, dtype=bool)
        delta = np.abs(np.arange(128)[:, None] - np.arange(128))
        context = stroked_pitch_context_mask(field, 32)
        self.assertTrue(np.all(context[delta <= 45]))
        self.assertFalse(np.any(context[delta > 46]))

    def test_uniform_masks_and_invalid_radii(self):
        from joinestimate.matching.match_spatial_frames import stroked_pitch_context_mask

        for value in (False, True):
            field = np.full((83, 111), value)
            for radius in (0, 32, 1000):
                np.testing.assert_array_equal(stroked_pitch_context_mask(field, radius), field)
        for invalid in (True, np.bool_(False), -1, 2.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "pitch_margin_px"):
                stroked_pitch_context_mask(field, invalid)
