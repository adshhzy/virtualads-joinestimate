import unittest
import json

import numpy as np

from joinestimate.geometry.pitch_geometry import PITCH_GEOMETRY_VERSION, arc_angles, global_world
from joinestimate.geometry.pitch_result import ResultPitch, physical_wireframe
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
        from analysis.geometry.score_geometry_probe import circle_curve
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

    def test_shifted_arcs_persist_clip_at_front_and_agree_with_wireframe_and_chords(self):
        offsets = [.31, -.24]
        pitch = ResultPitch.read(dict(self.model, penalty_arc_center_offsets_m=offsets))
        self.assertEqual(pitch.penalty_arc_center_offsets_m, tuple(offsets))
        self.assertEqual(ResultPitch.read(json.loads(json.dumps(pitch.as_model()))), pitch)
        self.assertEqual(ResultPitch.read(self.model, {'penalty_arc_center_offsets_m': np.array(offsets)}), pitch)
        with self.assertRaisesRegex(ValueError, 'differs'):
            ResultPitch.read(pitch.as_model(), {'penalty_arc_center_offsets_m': np.array(offsets[::-1])})
        for bad in ((.3,), (0., np.nan), (np.inf, 0.)):
            with self.assertRaisesRegex(ValueError, 'penalty_arc_center_offsets_m'):
                ResultPitch.read(dict(self.model, penalty_arc_center_offsets_m=bad))
        old = ResultPitch.read(dict(self.model, pitch_geometry_version='pnl-physical-v1'))
        np.testing.assert_array_equal(physical_wireframe(old)[0], physical_wireframe(self.pitch)[0])
        self.assertEqual(old.penalty_arc_center_offsets_m, (0., 0.))
        legacy = ResultPitch.read(dict(width_m=65., near_y=32., far_y=-33.))
        self.assertEqual(ResultPitch.read(legacy.as_model()), legacy)
        paint, _ = physical_wireframe(pitch)
        for sign, delta in zip((-1, 1), offsets):
            nominal = ([sign*41.5, 0., 0.], 9.15)
            center, radius = pitch.circle(nominal)
            self.assertAlmostEqual(center[0], sign*(pitch.length_m / 2. - 11. - delta))
            lo, hi = pitch.arc_angles(nominal)
            for angle in [lo, hi]:
                self.assertAlmostEqual(center[0] + radius*np.cos(angle), sign*(pitch.length_m/2. - 16.5))
            raw = np.linspace(*arc_angles(*nominal), 9)
            xy = nominal[0]+radius*np.column_stack((np.cos(raw),np.sin(raw),np.zeros(len(raw))))
            chords = pitch.segment(np.stack((xy[:-1],xy[1:]),axis=1))
            angles = np.linspace(lo, hi, len(xy))
            target = center+radius*np.column_stack((np.cos(angles),np.sin(angles),np.zeros(len(angles))))
            np.testing.assert_allclose(chords, np.stack((target[:-1],target[1:]),axis=1), atol=1.e-12)
            curved = (np.abs(paint[:, 1, :2] - paint[:, 0, :2]).min(axis=1) > 1.e-10)
            ring = paint[curved & (sign*paint[:, 0, 0] > 12.)].reshape(-1, 3)
            np.testing.assert_allclose(np.linalg.norm(ring-center,axis=1), radius, atol=1.e-12)
            self.assertAlmostEqual((sign*ring[:, 0]).max(), pitch.length_m / 2. - 16.5)
            front_line = [[sign*36., -20.16, 0.], [sign*36., 20.16, 0.]]
            np.testing.assert_array_equal(pitch.segment(front_line), self.pitch.segment(front_line))

    def test_only_arc_landmarks_follow_independent_centres_and_retain_fitted_tangent_angles(self):
        from utils import keypoint_world_coords_2D
        nominal = np.column_stack((keypoint_world_coords_2D, np.zeros(57)))
        ids = np.arange(57)
        offsets = (-.17, .29)
        pitch = ResultPitch(64.,102., PITCH_GEOMETRY_VERSION, penalty_arc_center_offsets_m=offsets)
        base = self.pitch.anchors(nominal, ids)
        adjusted = pitch.anchors(nominal, ids)
        changed = set(np.flatnonzero((adjusted != base).any(axis=1)))
        self.assertEqual(changed, {30,32,33,35,36,39,40,43,46,54})
        np.testing.assert_array_equal(adjusted, global_world(nominal, ids, 64., 102., offsets))
        for index, inward, end, tangent, apex, spot, delta in (
            (0, 1, 33, 40, 46, 44, offsets[0]), (1,-1,35,43,54,56,offsets[1])
        ):
            c = adjusted[spot,:2] + [inward*delta,0.]
            self.assertEqual(adjusted[end,0], base[end,0])
            self.assertAlmostEqual(np.linalg.norm(adjusted[end,:2]-c),9.15,delta=.01)
            self.assertAlmostEqual(adjusted[apex,0]-c[0],inward*9.15,places=11)
            # A frame-specific tangent follows the change of tangent angle, keeping its radial error and height.
            ray = nominal[tangent,:2]-nominal[spot,:2]
            rot = np.array([[np.cos(.2),-np.sin(.2)],[np.sin(.2),np.cos(.2)]])
            fitted = np.r_[nominal[spot,:2]+(rot @ ray)*1.02,.011][None, :]
            moved = pitch.anchors(fitted,[tangent])[0]
            np.testing.assert_allclose(moved[:2]-c,rot@(adjusted[tangent,:2]-c)*1.02,atol=1.e-12)
            self.assertEqual(moved[2],fitted[0,2])
            self.assertEqual(pitch.penalty_arc_center_offsets_m[index], delta)


if __name__ == '__main__':
    unittest.main()
