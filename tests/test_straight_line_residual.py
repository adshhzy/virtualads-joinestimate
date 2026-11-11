import unittest

import cv2
import numpy as np

from joinestimate.solver.straight_line_residual import signed_pixel_normal, support_weights


class StraightNormalTests(unittest.TestCase):
    def test_signed_native_distance_with_distortion_and_beyond_endpoints(self):
        K = np.array([[2400., 0, 960], [0, 2400., 540], [0, 0, 1.]])
        world = np.array([[-3., 1.5, 20.], [5., 3., 24.]])
        lens = np.array([.7, .1, .004, -.003, .02])
        def project(t):
            xyz = world[0] + np.asarray(t)[:, None]*(world[1]-world[0])
            return cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), K, lens)[0].reshape(-1, 2)
        t = np.array([-.1, .2, .7, 1.1])
        xy = project(t)
        tangent = project(t+1.e-5)-project(t-1.e-5)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
        zero = signed_pixel_normal(xy, world, K, np.eye(4), lens)
        np.testing.assert_allclose(zero, 0, atol=1.e-8)
        residual = signed_pixel_normal(xy+normal*.1, world, K, np.eye(4), lens)
        reverse = signed_pixel_normal(xy-normal*.1, world, K, np.eye(4), lens)
        np.testing.assert_allclose(abs(residual), .1, atol=1.e-5)
        np.testing.assert_allclose(residual, -reverse, atol=2.e-5)
        np.testing.assert_allclose(signed_pixel_normal(xy+normal*.1, world[::-1], K, np.eye(4), lens),
                                   -residual, atol=1.e-10)

    def test_information_cap_under_repeated_sampling(self):
        original = support_weights(np.ones(4), np.full(4, 60.))
        duplicate = support_weights(np.ones(40), np.full(40, 60.))
        self.assertAlmostEqual(original@original, duplicate@duplicate)
        self.assertEqual(support_weights([1.], [0.])[0], 0.)


if __name__ == '__main__':
    unittest.main()
