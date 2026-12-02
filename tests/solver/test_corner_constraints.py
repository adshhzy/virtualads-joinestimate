import unittest

import numpy as np

from joinestimate.solver.problem import OfflineProblem, residual_row_structure
from joinestimate.solver.corner_constraints import make_tripod_prior, replace_corner_observations, tripod_prior_residual
from utils import loss_func_offline


class CornerConstraintTests(unittest.TestCase):
    def setUp(self):
        self.world = np.array([[-36., 20.16, 0.], [0., -34., 0.]])
        self.xy = np.array([[500, 816], [970, 605]])
        self.gb = dict(pts3d=[self.world], pts2d=[self.xy], kpidx=[np.array([24, 1])])
        self.row = dict(frame=65567, key_id=24, target=self.world[0], paint=np.array([505.67, 819.2]))

    def test_substitute_one_pixel_without_changing_cached_labels(self):
        result = replace_corner_observations(self.gb, [65567], [self.row], (1080, 1920))
        self.assertIs(result["pts3d"], self.gb["pts3d"])
        self.assertIs(result["kpidx"], self.gb["kpidx"])
        np.testing.assert_array_equal(result["pts2d"][0], [self.row["paint"], self.xy[1]])
        np.testing.assert_array_equal(self.gb["pts2d"][0][0], [500, 816])
        self.assertNotIn("observation_weights", result)

    def test_information_multiplier_doubles_only_reviewed_point_cost(self):
        unit = replace_corner_observations(self.gb, [65567], [self.row])
        doubled = replace_corner_observations(unit, [65567], [self.row], information_multiplier=2.)
        repeated = replace_corner_observations(doubled, [65567], [self.row], information_multiplier=2.)
        np.testing.assert_array_equal(doubled["pts2d"][0], unit["pts2d"][0])
        np.testing.assert_allclose(doubled["observation_weights"], [[np.sqrt(2), 1]])
        np.testing.assert_array_equal(repeated["observation_weights"], doubled["observation_weights"])
        opts = dict(loc_matching_dict={}, resolution=[1080, 1920], camera_params_init=np.array([[.2, -.4, 1.8]]),
                    tripod_params_init=np.array([.2, 92.5, -18.9, -.09]), distort_params_init=np.array([[.03]]))
        state = np.concatenate([opts[name].ravel() for name in (
            "camera_params_init", "tripod_params_init", "distort_params_init")])
        original = loss_func_offline(state, gb_matching_dict=unit, **opts)
        revised = loss_func_offline(state, gb_matching_dict=doubled, **opts)
        np.testing.assert_allclose(revised[:2], original[:2] * np.sqrt(2.))
        np.testing.assert_array_equal(revised[2:], original[2:])
        np.testing.assert_allclose(revised[:2] @ revised[:2], 2 * (original[:2] @ original[:2]))

    def test_corner_information_must_be_finite_and_positive(self):
        for value in (0., -1., np.nan, np.inf):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace_corner_observations(self.gb, [65567], [self.row], information_multiplier=value)

    def test_reject_duplicate_old_or_new_anchor_wrong_template_and_invalid_pixel(self):
        with self.assertRaises(ValueError):
            replace_corner_observations(self.gb, [65567], [self.row, self.row])
        with self.assertRaises(ValueError):
            replace_corner_observations(dict(self.gb, kpidx=[np.array([24, 24])]), [65567], [self.row])
        for row in (dict(self.row, key_id=5), dict(self.row, target=[16., 20., 0.]),
                    dict(self.row, paint=[np.nan, 100.]), dict(self.row, paint=[1920., 100.])):
            with self.subTest(row=row), self.assertRaises(ValueError):
                replace_corner_observations(self.gb, [65567], [row], (1080, 1920))

    def test_prior_adds_four_signed_rows_to_the_same_pixel_objective(self):
        checkpoint = np.array([0.2, 92.5, -18.9, -.09])
        scales = [.5, .5, .25]
        prior = make_tripod_prior(checkpoint, scales, .15, 10.)
        camera = np.array([[.2, -.4, 1.8]])
        distortion = np.array([[.0, .0, .0, .03]])
        opts = dict(gb_matching_dict=self.gb, loc_matching_dict={}, paired_lines_lst=[{}],
                    resolution=[1080, 1920], camera_params_init=camera,
                    tripod_params_init=checkpoint, distort_params_init=distortion)
        shifted = checkpoint + [-.5, .25, -.5, .15]
        state = np.concatenate((camera.ravel(), shifted, distortion.ravel()))
        old = loss_func_offline(state, **opts)
        new = loss_func_offline(state, **opts, tripod_prior=prior)
        np.testing.assert_array_equal(new[:-4], old)
        np.testing.assert_allclose(new[-4:], [-10., 5., -20., 10.])
        np.testing.assert_array_equal(tripod_prior_residual(checkpoint, prior), np.zeros(4))
        pattern, labels = residual_row_structure(dict(opts, tripod_prior=prior))
        self.assertEqual(len(labels), len(new))
        self.assertTrue(np.all(labels[-4:] == "tripod_prior"))
        expected = np.zeros((4, len(state)), dtype=bool)
        expected[:, 3:7] = np.eye(4, dtype=bool)
        np.testing.assert_array_equal(pattern[-4:].toarray(), expected)
        np.testing.assert_allclose((new @ new - old @ old) / 2., 312.5, atol=1.e-8)

    def test_prior_units_and_positive_scales(self):
        self.assertEqual(make_tripod_prior([0., 1., 2., -.4], 2., .2)["sigma_m"], [2., 2., 2.])
        for scales in ([-1], [1, 2], [1, 2, float("nan")]):
            with self.subTest(scales=scales), self.assertRaises(ValueError):
                make_tripod_prior(np.zeros(4), scales, .2)

    def test_cached_fixed_blocks_and_absent_line_observations(self):
        checkpoint = np.array([0.2, 92.5, -18.9, -.09])
        opts = dict(gb_matching_dict=self.gb, loc_matching_dict={}, paired_lines_lst=None,
                    resolution=[1080, 1920], camera_params_init=np.array([[.2, -.4, 1.8]]),
                    tripod_params_init=checkpoint, distort_params_init=np.array([[.03]]),
                    update_tripod_params=True, update_distort_params=False,
                    online=False, max_nfev=10, verbose=0)
        prior = make_tripod_prior(checkpoint, .5, .15)
        soft = OfflineProblem(dict(estimate_kwargs=dict(opts, tripod_prior=prior), frame_ids=[65567]))
        fixed = OfflineProblem(dict(estimate_kwargs=dict(opts, update_tripod_params=False), frame_ids=[65567]))
        self.assertEqual(soft.pattern.shape, (9, 7))
        self.assertEqual(fixed.pattern.shape, (4, 3))
        np.testing.assert_array_equal(soft.residual(soft.x0)[:4], fixed.residual(fixed.x0))
        np.testing.assert_array_equal(fixed.cameras_at(fixed.x0)[1], checkpoint)
