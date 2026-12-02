import unittest

import cv2
import numpy as np

from joinestimate.geometry.pitch_geometry import arc_angles, circle_world
from joinestimate.solver.projected_circle import (apply_curve_keypoint_normals, normal_pixel_distance,
                                                 penalty_arc_pixel_residual)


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

    def test_only_requested_ids_slide_along_their_own_curve(self):
        ids = np.arange(57)
        residual = np.tile([3., 4.], (len(ids), 1))
        observed = np.zeros_like(residual)
        selected = np.zeros(len(ids), dtype=bool)
        curves = {}
        groups = [("Middle circle", 0., [37, 38, 41, 42, 47, 48, 49, 51, 52, 53]),
                  ("Circle left", -40., [30, 33, 36, 40, 46]),
                  ("Circle right", 40., [32, 35, 39, 43, 54])]
        for label, x, members in groups:
            self.geometry = np.array([x, 0., 0.]), self.radius
            interval = arc_angles(*self.geometry, offset_m=.25) if x else None
            curves[label] = self.geometry, interval
            lo, hi = interval or (0., 2*np.pi)
            observed[members] = self.pixel(np.linspace(lo+.1, hi-.1, len(members)), self.radius)
            selected[members] = True
        apply_curve_keypoint_normals(residual, ids, observed, curves, self.K, self.camera, self.lens)
        np.testing.assert_allclose(residual[selected], 0., rtol=0., atol=1.e-7)
        np.testing.assert_array_equal(residual[~selected], np.tile([3., 4.], ((~selected).sum(), 1)))

    def test_distorted_penalty_arcs_stop_at_penalty_area_endpoints(self):
        for side in (-1., 1.):
            with self.subTest(side=side):
                self.geometry = circle_world(([side*41.5, 0., 0.], self.radius), 62., 112.)
                lo, hi = arc_angles(*self.geometry)
                # Place this goal in view at the original oblique angle and lens distortion.
                self.camera[:3, 3] = [3., -2., 38.] - self.camera[:3, :3] @ self.geometry[0]
                theta = np.array([lo, (lo+hi)/2, hi])
                uv = self.pixel(theta, self.radius)
                np.testing.assert_allclose(self.geometry[0][0] + self.radius*np.cos([lo, hi]),
                                           side*(112./2 - 16.5), atol=1.e-12, rtol=0)
                t = self.pixel(theta+1.e-5, self.radius) - self.pixel(theta-1.e-5, self.radius)
                t /= np.linalg.norm(t, axis=1)[:, None]
                normal = np.array([-t[1, 1], t[1, 0]])
                delta = np.array([-4*t[0], 2*normal, 5*t[-1]])
                residual = penalty_arc_pixel_residual(uv+delta, self.geometry, self.K, self.camera, self.lens)
                np.testing.assert_allclose(residual, delta, atol=1.e-7, rtol=0)
                # A network landmark can slide along the arc even at the box front.
                # The paint observation above keeps its full endpoint displacement.
                keypoint_residual = normal_pixel_distance(uv+delta, self.geometry, self.K, self.camera,
                                                          self.lens, interval=(lo, hi))
                np.testing.assert_allclose(np.abs(keypoint_residual), [0., 2., 0.], atol=1.e-7, rtol=0)
                # Continuing the circle a little inside the box must incur endpoint distance.
                beyond = self.pixel([lo-.12, hi+.12], self.radius)
                residual = penalty_arc_pixel_residual(beyond, self.geometry, self.K, self.camera, self.lens)
                np.testing.assert_allclose(residual, beyond-uv[[0,2]], atol=1.e-7, rtol=0)
                np.testing.assert_allclose(penalty_arc_pixel_residual(uv, self.geometry, self.K, self.camera,
                                                                     self.lens), 0, atol=1.e-7, rtol=0)

    def test_only_unpainted_part_in_front_of_camera(self):
        # The whole D on the right faces towards negative X. Its unused half at
        # positive X would still be projectable; it cannot attract the measurements.
        self.geometry = (np.array([41.5, 0., 0.]), self.radius)
        pose = np.eye(4)
        pose[:3, :3] = cv2.Rodrigues(np.array([0., -np.pi/2, 0.]))[0]
        pose[2,3] = -41.5
        residual = penalty_arc_pixel_residual([[580.,410.]], self.geometry, self.K, pose, self.lens)
        self.assertEqual(residual.shape, (1,2))
        self.assertTrue(np.isfinite(residual).all())
        self.assertGreater(np.linalg.norm(residual), 2000.)
        self.assertEqual(penalty_arc_pixel_residual([], self.geometry, self.K, pose, self.lens).shape, (0,2))


if __name__ == "__main__":
    unittest.main()
