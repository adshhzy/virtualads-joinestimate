import unittest
from unittest.mock import patch

import numpy as np

from joinestimate import attach_pnlcalib_keypoints, calibrate_keyframes, pnlcalib_world_points

from .inputs import make_inputs


class RecordedDetector:
    def __init__(self, predictions):
        self.predictions = iter(predictions)
        self.calls = []

    def predict(self, images_bgr, *, confidence_threshold=0.3434):
        self.calls.append((list(images_bgr), confidence_threshold))
        return [next(self.predictions) for _ in images_bgr]


class PnLCalibKeypointTests(unittest.TestCase):
    def test_world_keeps_canonical_ids_center_spot_and_goal_heights(self):
        ids = [0, 11, 12, 14, 15, 18, 29, 50, 51]
        world = pnlcalib_world_points(ids)
        np.testing.assert_allclose(world, [[-52.5, -34., 0.], [-52.5, -3.66, -2.44], [-52.5, -3.66, 0.],
            [52.5, -3.66, -2.44], [-52.5, 3.66, -2.44], [52.5, 3.66, -2.44],
            [52.5, 34., 0.], [0., 0., 0.], [9.15, 0., 0.]])
        self.assertEqual(pnlcalib_world_points([]).shape, (0, 3))
        for bad_ids in ([57], [-1], [2.5]):
            with self.subTest(bad_ids=bad_ids), self.assertRaises(ValueError):
                pnlcalib_world_points(bad_ids)

    def test_batches_fill_empty_frames_and_preserve_manual_observations(self):
        images = [np.full((24, 48, 3), i, dtype=np.uint8) for i in range(4)]
        frames = [dict(index=91, image_bgr=images[0], kpidx=[1], pts2d=[[5., 6.]], pts3d=[[0., -34., 0.]],
                       observation_weights=[2.]),
                  dict(index=3, image_bgr=images[1], kpidx=[], gbpts_2d=np.empty((0, 2)),
                       gbpts_3d=np.empty((0, 3)), observation_weights=[]),
                  dict(index=75, image_bgr=images[2]), dict(index=8, image_bgr=images[3])]
        first = dict(kpidx=[51, 57, 11, 26], pts2d=[[7., 9.], [8., 8.], [9., 11.], [1., 2.]],
                     confidence=[.8, .92, .3434, .05])
        empty = dict(kpidx=[], pts2d=np.empty((0, 2)), confidence=[])
        last = dict(kpidx=[29], pts2d=[[17., 10.]], confidence=[.99])
        detector = RecordedDetector([first, empty, last])

        result = attach_pnlcalib_keypoints(frames, detector, batch_size=2)

        self.assertEqual([r["index"] for r in result], [91, 3, 75, 8])
        self.assertEqual([(len(group), threshold) for group, threshold in detector.calls], [(2, .3434), (1, .3434)])
        self.assertIs(detector.calls[0][0][0], images[1])
        self.assertIs(detector.calls[0][0][1], images[2])
        self.assertIs(detector.calls[1][0][0], images[3])
        self.assertIsNot(result[0], frames[0])
        self.assertIs(result[0]["pts2d"], frames[0]["pts2d"])
        self.assertIs(result[0]["observation_weights"], frames[0]["observation_weights"])
        self.assertNotIn("pnlcalib_confidence", result[0])
        self.assertNotIn("pts2d", frames[1])
        self.assertEqual(len(frames[1]["gbpts_2d"]), 0)
        self.assertNotIn("kpidx", frames[2])
        np.testing.assert_array_equal(result[1]["kpidx"], [51, 11])
        np.testing.assert_array_equal(result[1]["pts2d"], [[7., 9.], [9., 11.]])
        np.testing.assert_array_equal(result[1]["pnlcalib_unsupported_ids"], [57])
        np.testing.assert_allclose(result[1]["pnlcalib_confidence"], [.8, .3434])
        np.testing.assert_array_equal(result[1]["observation_weights"], [1., 1.])
        self.assertIs(result[1]["gbpts_2d"], result[1]["pts2d"])
        self.assertIs(result[1]["gbpts_3d"], result[1]["pts3d"])
        self.assertEqual(result[2]["pts2d"].shape, (0, 2))
        self.assertEqual(result[2]["pts3d"].shape, (0, 3))
        np.testing.assert_array_equal(result[3]["kpidx"], [29])

    def test_validation_and_explicit_replacement(self):
        image = np.zeros((24, 48, 3), dtype=np.uint8)
        frame = dict(index=91, image_bgr=image, kpidx=[1], pts2d=[[5., 6.]], pts3d=[[0., -34., 0.]])
        prediction = dict(kpidx=[51], pts2d=[[7., 9.]], confidence=[.9])
        item, = attach_pnlcalib_keypoints([frame], RecordedDetector([prediction]), replace_existing=True)
        np.testing.assert_array_equal(item["kpidx"], [51])
        self.assertEqual(frame["kpidx"], [1])
        for bad in (dict(prediction, kpidx=[51, 51], pts2d=[[7., 9.], [6., 8.]], confidence=[.9, .8]),
                    dict(prediction, pts2d=[[48., 9.]]), dict(prediction, pts2d=[[]]),
                    dict(prediction, confidence=[float("nan")])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                attach_pnlcalib_keypoints([dict(image_bgr=image)], RecordedDetector([bad]))
        with self.assertRaisesRegex(ValueError, "Existing observations"):
            attach_pnlcalib_keypoints([dict(image_bgr=image, kpidx=[1])], RecordedDetector([]))
        detector = RecordedDetector([])
        with patch.object(detector, "predict", return_value=[]), self.assertRaisesRegex(ValueError, "one prediction"):
            attach_pnlcalib_keypoints([dict(image_bgr=image)], detector)

    def test_predictions_pass_directly_into_both_calibration_stages(self):
        from joinestimate import calibration_api as api

        frames, tripod, match = make_inputs()
        base, inputs = [], []
        for row in frames:
            xy = row["gbpts_2d"]
            h, w = row["image_bgr"].shape[:2]
            visible = ((xy >= 0.) & (xy < [w, h])).all(axis=1)
            indices = row["kpidx"][visible]
            base.append(dict(kpidx=indices, pts2d=xy[visible], confidence=np.full(len(indices), .95)))
            inputs.append({key: value for key, value in row.items() if key not in ("kpidx", "gbpts_2d", "gbpts_3d")})

        fitted = attach_pnlcalib_keypoints(inputs, RecordedDetector(base))
        with patch.object(api, "fit", wraps=api.fit) as solve:
            result = calibrate_keyframes(fitted, tripod_init=tripod, matches=[match], distort_init=[[0.]],
                                         detection_workers=1)

        self.assertEqual(set(result.cameras), {91000, 71})
        for row, predicted in zip(fitted, base, strict=True):
            camera = result.cameras[row["frame_id"]]
            self.assertEqual(len(camera["gbpts_3d"]), len(predicted["kpidx"]))
        self.assertEqual(solve.call_count, 2)
        for call in solve.call_args_list:
            observations = call.args[0]["estimate_kwargs"]["gb_matching_dict"]
            for actual, predicted in zip(observations["pts2d"], base, strict=True):
                np.testing.assert_array_equal(actual, predicted["pts2d"])


if __name__ == "__main__":
    unittest.main()
