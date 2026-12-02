"""Pixel-level regression checks for measurements on disconnected, visible circular paint."""

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from joinestimate.detection.center_circle_sampling import visible_circle_samples


class VisibleCircleSamplesTest(unittest.TestCase):
    center = (176, 126)
    axes = (138, 76)
    shape = (240, 360)
    painted_arcs = ((204, 251), (286, 328))

    def pixels(self, angles):
        theta = np.deg2rad(angles)
        return self.center + self.axes * np.column_stack((np.cos(theta), np.sin(theta)))

    def setUp(self):
        self.prior = self.pixels(np.arange(0, 360, 0.5))
        # The proposals also cross blank angular gaps. Only measured paint may produce output.
        segments = []
        for theta in range(182, 348, 10):
            endpoints = self.pixels([theta, theta + 16])
            tangent = endpoints[1] - endpoints[0]
            normal = np.array([-tangent[1], tangent[0]]) / np.linalg.norm(tangent)
            for side in (-1, 1):
                segments.append((endpoints + 2 * side * normal).ravel())
        # Duplicate proposals can come from overlapping search regions.
        self.segments = np.tile(np.asarray(segments), (2, 1))

    def field(self, fill=(69, 120, 61)):
        return np.full((*self.shape, 3), fill, dtype=np.uint8)

    def paint(self, image, color=(222, 225, 213)):
        for start, end in self.painted_arcs:
            cv2.ellipse(
                image, self.center, self.axes, 0, start, end, color, 5, cv2.LINE_AA
            )
        return image

    def measure(self, image, mask=None, boxes=None):
        points, _ = visible_circle_samples(
            image,
            self.segments,
            self.prior,
            boxes,
            mask,
            density=0.005,
            minimum=5,
            maximum=12,
            search_width=30,
        )
        self.assertEqual(points.dtype, np.dtype("float64"))
        self.assertEqual(points.shape[1], 2)
        self.assertTrue(np.isfinite(points).all())
        return points

    def test_only_actual_stripe_centers_on_both_partial_arcs(self):
        points = self.measure(self.paint(self.field()))
        self.assertGreaterEqual(len(points), 3)
        reference = [
            self.pixels(np.linspace(lo, hi, 4001)) for lo, hi in self.painted_arcs
        ]
        distance = np.stack(
            [
                np.linalg.norm(points[:, None, :] - arc[None, :, :], axis=2).min(axis=1)
                for arc in reference
            ],
            axis=1,
        )
        # Both painted pieces are represented, with no points in the unpainted gap.
        self.assertEqual(set(distance.argmin(axis=1)), {0, 1})
        self.assertLess(float(distance.min(axis=1).max()), 1.0)
        spacings = np.linalg.norm(points[:, None] - points[None, :], axis=2)
        np.fill_diagonal(spacings, np.inf)
        self.assertGreaterEqual(float(spacings.min()), 18.0)

    def test_no_points_on_blank_turf_or_a_weak_mowing_band(self):
        self.assertEqual(len(self.measure(self.field())), 0)
        subtle_band = self.paint(self.field((166, 177, 115)), (183, 195, 134))
        self.assertEqual(len(self.measure(subtle_band)), 0)

    def test_blue_graphic_on_one_flank_is_not_grass(self):
        image = self.field()
        yy, xx = np.indices(self.shape)
        outside = ((xx - self.center[0]) / self.axes[0]) ** 2 + (
            (yy - self.center[1]) / self.axes[1]
        ) ** 2 > 1
        image[outside] = (30, 165, 232)  # A cyan scoreboard measured in the real input.
        self.assertEqual(len(self.measure(self.paint(image))), 0)

    def test_native_mask_and_boxes_exclude_the_covered_arc(self):
        image = self.paint(self.field())
        left_half = np.full((*self.shape, 3), 255, np.uint8)
        left_half[:, self.center[0] :] = 0
        left = self.measure(image, mask=left_half)
        right = self.measure(image, boxes=[[0, 0, self.center[0], self.shape[0] - 1]])
        self.assertGreaterEqual(len(left), 2)
        self.assertGreaterEqual(len(right), 2)
        self.assertTrue((left[:, 0] < self.center[0]).all())
        self.assertTrue((right[:, 0] > self.center[0]).all())
        self.assertEqual(
            len(self.measure(image, mask=np.zeros(self.shape, np.uint8))), 0
        )
        self.assertEqual(
            len(
                self.measure(
                    image, boxes=[[0, 0, self.shape[1] - 1, self.shape[0] - 1]]
                )
            ),
            0,
        )


if __name__ == "__main__":
    unittest.main()
