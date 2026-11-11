import unittest

import cv2
import numpy as np

from joinestimate.solver.projected_circle import normal_pixel_distance


class ProjectedCircleTest(unittest.TestCase):
    def setUp(self):
        self.radius = 9.15
        self.geometry = (np.array([2., -1., 0.]), self.radius)
        self.camera = np.eye(4)
        self.camera[:3, :3] = cv2.Rodrigues(np.array([1.05, .13, -.09]))[0]
        self.camera[:3, 3] = [3., -2., 38.]
        self.K = np.array([[1900., 0., 960.], [0., 1860., 540.], [0., 0., 1.]])
        self.lens = np.array([.35, .08, .001, -.003, .005])

    def pixel(self, theta, radius):
        x, y, z = self.geometry[0]
        field = np.column_stack((x + radius*np.cos(theta), y + radius*np.sin(theta), np.full_like(theta, z)))
        return cv2.projectPoints(field, cv2.Rodrigues(self.camera[:3, :3])[0], self.camera[:3, 3],
                                 self.K, self.lens)[0].reshape(-1, 2)

    def test_normal_offsets_and_derivative_at_zero(self):
        # Include both sides of the 2π seam and offsets exactly on the curve.
        theta = np.array([-.012, .013, 2., 4.3, 5.65])
        xy = self.pixel(theta, self.radius)
        t = self.pixel(theta + 1e-5, self.radius) - self.pixel(theta - 1e-5, self.radius)
        normals = np.column_stack((-t[:, 1], t[:, 0])) / np.linalg.norm(t, axis=1)[:, None]
        outward = self.pixel(theta, self.radius + .001) - xy
        normals[np.sum(outward*normals, axis=1) < 0] *= -1
        gaps = np.array([-7., 3., 0., -1., 9.])
        pts = xy + gaps[:, None]*normals
        residual = normal_pixel_distance(pts, self.geometry, self.K, self.camera, self.lens)
        np.testing.assert_allclose(residual, gaps, atol=1e-8, rtol=0)
        # Translating the principal point horizontally changes signed distance
        # by the negative x projection of the unit normal, even exactly on paint.
        step = 1e-4
        k_plus, k_minus = self.K.copy(), self.K.copy()
        k_plus[0, 2] += step
        k_minus[0, 2] -= step
        d = (normal_pixel_distance(pts, self.geometry, k_plus, self.camera, self.lens) -
             normal_pixel_distance(pts, self.geometry, k_minus, self.camera, self.lens)) / (2 * step)
        np.testing.assert_allclose(d, -normals[:, 0], atol=5e-7, rtol=0)

    def test_behind_camera_keeps_fixed_high_cost(self):
        self.camera[2, 3] = -30.
        residual = normal_pixel_distance([[10., 20.], [130., 250.]], self.geometry,
                                         self.K, self.camera, self.lens)
        self.assertEqual(residual.shape, (2,))
        self.assertTrue(np.all(np.isfinite(residual) & (residual > 2000.)))


if __name__ == "__main__":
    unittest.main()
