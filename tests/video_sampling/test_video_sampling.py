import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from joinestimate.video_sampling.masking import (UltralyticsPersons, exclusion_mask, grass_fraction,
                                                scene_audit, pitch_mask, large_field_objects)
from joinestimate.video_sampling.selection import coverage_summary, select_keyframes
from joinestimate.video_sampling import pipeline


def candidate(fid, zoom=4., pan=0., time=0., quality=1.):
    return dict(frame_id=fid, focal_over_height=zoom, pan_deg=pan, time_seconds=time, quality=quality)


class VideoSelectionTests(unittest.TestCase):
    def test_nested_quality_uses_explicit_selection_score(self):
        rows = [dict(candidate(i), quality={"unique_matches": i}, selection_score=float(i)) for i in range(10)]
        self.assertEqual([r["frame_id"] for r in select_keyframes(rows, max_frames=2)], [8, 9])
        with self.assertRaisesRegex(ValueError, "selection_score"):
            select_keyframes([dict(candidate(1), quality={"unique_matches": 10})])

    def test_sparse_extreme_zooms_survive_dense_high_quality_midrange(self):
        rows = [candidate(i, zoom=4.+i*.001, time=i, quality=100.) for i in range(100)]
        rows += [candidate(7001, zoom=2., time=1000.), candidate(9003, zoom=9., time=2000.)]
        selected = select_keyframes(rows, max_frames=8)
        ids = [r["frame_id"] for r in selected]
        self.assertEqual(len(ids), 8)
        self.assertEqual(ids, sorted(set(ids)))
        self.assertTrue({7001, 9003}.issubset(ids))
        self.assertEqual(coverage_summary(selected)["focal_over_height_range"], [2., 9.])
        self.assertEqual([r["frame_id"] for r in select_keyframes(rows[::-1], max_frames=8)], ids)

    def test_same_zoom_spreads_over_time_and_pan_before_quality_ties(self):
        rows = [candidate(i, time=0., quality=10.) for i in range(10)]
        rows += [candidate(100, pan=-25., time=1000.), candidate(200, pan=25., time=2000.)]
        self.assertEqual([r["frame_id"] for r in select_keyframes(rows, max_frames=3, time_bins=3)],
                         [0, 100, 200])

    def test_source_ids_empty_arrays_and_reference_exclusion(self):
        ptz = dict(frame_id=555, time_seconds=1., camera_params=np.array([.2, .3, 1.5]))
        rejected = dict(candidate(700), accepted=False)
        result = select_keyframes([candidate(1), candidate(99), ptz, rejected], excluded_frame_ids=[99])
        self.assertEqual([r["frame_id"] for r in result], [1, 555])
        self.assertIs(result[1], ptz)
        self.assertNotIn("selection_bin", ptz)
        self.assertEqual(select_keyframes([], max_frames=12), [])
        self.assertEqual(select_keyframes([candidate(1)], max_frames=0), [])
        self.assertEqual(coverage_summary([])["frames"], 0)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            select_keyframes([candidate(1), candidate(1)])
        with self.assertRaises(ValueError):
            select_keyframes([candidate(1, zoom=0)])
        with self.assertRaises(ValueError):
            select_keyframes([candidate(1)], zoom_bins=0)
        with self.assertRaises(ValueError):
            select_keyframes([dict(candidate(1), index=22)])


class VideoMaskTests(unittest.TestCase):
    @staticmethod
    def field_frame(focal=120., depth=10.):
        image = np.full((200, 300, 3), [40, 120, 40], np.uint8)
        pose = np.eye(4)
        pose[2, 3] = depth
        return dict(image_bgr=image, K=np.array([[focal, 0, 150], [0, focal, 100], [0, 0, 1.]]),
                    w2c=pose, dist_coeffs=np.array([0.]))

    def test_large_field_objects_preserve_thin_paint_and_exclude_thick_occluders(self):
        frame = self.field_frame()
        frame['image_bgr'][90:92] = 255
        frame['image_bgr'][:, 150:152] = 255
        frame['image_bgr'][30:70, 40:90] = 255
        frame['image_bgr'][135:175, 220:260] = [20, 20, 220]
        boxes, audit = large_field_objects(frame, 105., 68.)
        self.assertEqual(len(boxes), 2)
        self.assertIsNone(audit['rejected'])
        _, mask = exclusion_mask(frame['image_bgr'], (), boxes)
        self.assertTrue(mask[50, 60])
        self.assertTrue(mask[150, 240])
        self.assertFalse(mask[90, 150])
        self.assertFalse(mask[90, 10])

    def test_field_object_search_stays_inside_fitted_projection(self):
        frame = self.field_frame(focal=50., depth=20.)
        frame['image_bgr'][90:110, 140:160] = [20, 20, 220]
        frame['image_bgr'][80:110, 20:50] = 255
        field = pitch_mask(frame, 60., 30.)
        self.assertTrue(field[100, 150])
        self.assertFalse(field[100, 30])
        boxes, _ = large_field_objects(frame, 60., 30.)
        self.assertEqual(len(boxes), 1)
        self.assertGreater(boxes[0, 0], 100.)
        self.assertLess(pitch_mask(frame, 30., 15.).sum(), field.sum())
        frame['w2c'][2, 3] = -20.
        self.assertFalse(pitch_mask(frame, 60., 30.).any())

    def test_people_graphics_and_host_mask_share_native_coordinates(self):
        image = np.full((80, 120, 3), [40, 120, 40], np.uint8)
        host_mask = np.zeros(image.shape[:2], bool)
        host_mask[60, 90] = True
        boxes, mask = exclusion_mask(image, [[20, 20, 30, 35]], [[50, 2, 80, 7]], extra_mask=host_mask)
        np.testing.assert_array_equal(boxes, [[20, 20, 30, 35], [50, 2, 80, 7]])
        self.assertTrue(mask[15, 15])
        self.assertTrue(mask[12, 60])
        self.assertTrue(mask[60, 90])
        self.assertFalse(mask[60, 40])
        self.assertEqual(host_mask.sum(), 1)
        self.assertEqual(exclusion_mask(image)[0].shape, (0, 4))
        with self.assertRaises(ValueError):
            exclusion_mask(image, graphics_rectangles=[[30, 20, 10, 40]])
        with self.assertRaises(ValueError):
            exclusion_mask(image, extra_mask=np.zeros((40, 60), bool))

    def test_color_screen_audit_including_fully_masked_frame(self):
        image = np.full((80, 120, 3), [40, 120, 40], np.uint8)
        self.assertEqual(grass_fraction(image), 1.)
        image[:, 60:] = [150, 150, 150]
        self.assertEqual(grass_fraction(image), .5)
        self.assertFalse(scene_audit(image, min_grass_fraction=.6)["passed"])
        audit = scene_audit(image, exclusion=np.ones((80, 120), bool))
        self.assertEqual(audit["grass_fraction"], 0.)
        self.assertEqual(audit["method"], "hsv_color_fraction")

    def test_person_model_loads_once_and_returns_native_boxes(self):
        image = np.zeros((80, 120, 3), np.uint8)
        native = np.array([[1., 2., 40., 50.]], dtype=np.float32)
        tensor = Mock()
        tensor.detach.return_value.cpu.return_value.numpy.return_value = native
        model = Mock()
        model.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(xyxy=tensor))]
        loader = Mock(return_value=model)
        with tempfile.TemporaryDirectory() as directory:
            weights = Path(directory) / "person.pt"
            weights.write_bytes(b"stub")
            with patch.dict(sys.modules, ultralytics=SimpleNamespace(YOLO=loader)):
                detector = UltralyticsPersons(weights, device="cpu")
                loader.assert_not_called()
                np.testing.assert_array_equal(detector(image), native)
                detector(image)
                loader.assert_called_once_with(str(weights))
                self.assertIs(model.predict.call_args.kwargs["source"], image)
                self.assertEqual(model.predict.call_args.kwargs["classes"], [0])
                model.predict.return_value = [SimpleNamespace(boxes=None)]
                self.assertEqual(detector(image).shape, (0, 4))


class _Capture:
    """Native-index decoder stub: image blue channel identifies the recording ID."""
    instances = []

    def __init__(self, _):
        self.position = 0
        self.current = -1
        self.seeked, self.grabbed = [], []
        self.instances.append(self)

    def isOpened(self):
        return True

    def get(self, prop):
        return {pipeline.cv2.CAP_PROP_FPS: 2, pipeline.cv2.CAP_PROP_FRAME_COUNT: 6,
                pipeline.cv2.CAP_PROP_FRAME_WIDTH: 120, pipeline.cv2.CAP_PROP_FRAME_HEIGHT: 80}[prop]

    def set(self, prop, value):
        self.position = int(value)
        self.seeked.append(self.position)
        return True

    def grab(self):
        self.current = self.position
        self.grabbed.append(self.current)
        self.position += 1
        return self.current < 6

    def retrieve(self):
        return True, np.full((80, 120, 3), [self.current, 120, 40], np.uint8)

    def read(self):
        return self.retrieve() if self.grab() else (False, None)

    def release(self):
        pass


class VideoPipelineTests(unittest.TestCase):
    def setUp(self):
        _Capture.instances = []
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.video = Path(self.directory.name)/"recording.mp4"
        self.video.write_bytes(b"decoder fixture")
        self.out = Path(self.directory.name)/"scan"
        self.mask = np.zeros((80, 120), bool)
        self.mask[60, 90] = True
        self.provider = Mock(return_value=dict(bboxes=np.array([[10, 10, 20, 20]]), sift_mask=self.mask))
        self.provider.signature = {"rectangles": [], "model": "person-fixture"}
        self.matcher = Mock()
        self.matcher.signature = {"top_k": 6}
        self.matcher.match.return_value = ([], {}, {"references": []})
        self.reference = dict(index=5, K=np.eye(3), w2c=np.eye(4), dist_coeffs=np.zeros(1),
                              loc_feats={"keypoints": np.zeros((1, 2))})
        solution = SimpleNamespace(accepted=True, camera_params=np.array([.3, 0., 1.5]),
                                   K=np.diag([320., 320., 1.]), w2c=np.eye(4), dist_coeffs=np.zeros(1),
                                   quality={"unique_matches": 30, "spatial_cells": 5, "holdout_median_px": 2.},
                                   matches=[dict(ref_id=5, reference_xy=np.array([[10., 20.]]),
                                                 query_xy=np.array([[15., 20.]]))])
        decoder = patch.object(pipeline.cv2, "VideoCapture", _Capture)
        decoder.start()
        self.addCleanup(decoder.stop)
        fitter = patch.object(pipeline, "fit_candidate_ptz", return_value=solution)
        fitter.start()
        self.addCleanup(fitter.stop)

    def scan(self, config=None):
        return pipeline.scan_video(self.video, [self.reference], [0., 60., -20., 0.], [[0., 0.]],
                                   matcher=self.matcher, mask_provider=self.provider, output_dir=self.out,
                                   config=pipeline.ScanConfig(interval_seconds=1.) if config is None else config)

    def test_requested_indices_seek_only_targets_and_replay_native_masks(self):
        config = pipeline.ScanConfig(frame_indices=(4, 1))
        rows = self.scan(config)
        self.assertEqual([r["frame_id"] for r in rows], [1, 4])
        self.assertEqual(_Capture.instances[0].seeked, [1, 4])
        self.assertEqual(_Capture.instances[0].grabbed, [1, 4])
        self.assertEqual([call.args[2] for call in self.matcher.match.call_args_list], [1, 4])
        complete = json.loads((self.out/"scan_complete.json").read_text())
        self.assertEqual(complete["sampling_mode"], "frame_indices")
        self.assertEqual(complete["requested_frame_indices"], [1, 4])
        self.assertEqual(complete["requested_frame_count"], 2)
        self.assertEqual(complete["last_index"], 4)
        self.assertFalse(complete["full_recording_scan"])
        frames, edges = pipeline.load_selected_frames(self.video, self.out, rows[::-1])
        self.assertEqual([f["index"] for f in frames], [1, 4])
        self.assertEqual([(e["frame_id_i"], e["frame_id_j"]) for e in edges], [(5, 1), (5, 4)])
        for frame in frames:
            self.assertEqual(int(frame["image_bgr"][0, 0, 0]), frame["index"])
            self.assertTrue(frame["sift_mask"][60, 90])
        with self.assertRaisesRegex(ValueError, "outside.*subset"):
            pipeline.load_selected_frames(self.video, self.out, [dict(frame_id=2)])

    def test_requested_indices_resume_missing_candidate_without_scanning_gaps(self):
        self.scan(pipeline.ScanConfig(frame_indices=(4, 1)))
        (self.out/"candidates"/"000004.npy").unlink()
        self.matcher.match.reset_mock()
        rows = self.scan(pipeline.ScanConfig(frame_indices=(1, 4)))
        self.assertEqual([r["frame_id"] for r in rows], [1, 4])
        self.assertEqual(_Capture.instances[-1].seeked, [4])
        self.assertEqual(_Capture.instances[-1].grabbed, [4])
        self.assertEqual([call.args[2] for call in self.matcher.match.call_args_list], [4])
        self.matcher.match.reset_mock()
        self.scan(pipeline.ScanConfig(frame_indices=(1, 4)))
        self.matcher.match.assert_not_called()
        self.assertEqual(_Capture.instances[-1].seeked, [])
        with self.assertRaisesRegex(ValueError, "settings differ"):
            self.scan(pipeline.ScanConfig(frame_indices=(1, 3)))
        with (self.out/"candidates.jsonl").open("a", encoding="utf8") as log:
            log.write(json.dumps(dict(frame_id=2, accepted=False))+"\n")
        with self.assertRaisesRegex(ValueError, "invalid.*frame IDs"):
            self.scan(pipeline.ScanConfig(frame_indices=(1, 4)))

    def test_requested_indices_reject_invalid_ids_and_respect_time_window(self):
        for ids in ((), (1, 1), (-1,), (6,), (1.,), (True,), (np.nan,), "1", np.array(1), [[1]]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.scan(pipeline.ScanConfig(frame_indices=ids))
        with self.assertRaisesRegex(ValueError, "configured time interval"):
            self.scan(pipeline.ScanConfig(start_seconds=1., stop_seconds=2., frame_indices=(1,)))
        self.matcher.match.assert_not_called()

    def test_default_grid_manifest_retains_existing_v2_schema(self):
        self.scan()
        manifest = json.loads((self.out/"scan_input.json").read_text())
        self.assertEqual(manifest["format"], "joinestimate.video-scan.v2")
        self.assertNotIn("frame_indices", manifest["config"])
        self.assertEqual(_Capture.instances[0].seeked, [0])
        self.assertEqual(_Capture.instances[0].grabbed, [0, 1, 2, 3, 4, 5])
        self.matcher.match.reset_mock()
        self.scan(pipeline.ScanConfig(interval_seconds=1., frame_indices=None))
        self.matcher.match.assert_not_called()

    def test_exact_extra_mask_and_recording_ids_survive_materialization(self):
        rows = self.scan()
        self.assertEqual([r["frame_id"] for r in rows], [0, 2, 4])
        self.assertEqual(rows[0]["selection_score"], 35.)
        matched_masks = [call.args[1] for call in self.matcher.match.call_args_list]
        self.assertTrue(all(mask[60, 90] and mask[5, 5] for mask in matched_masks))
        frames, edges = pipeline.load_selected_frames(self.video, self.out, [rows[2], rows[0]])
        self.assertEqual([f["index"] for f in frames], [0, 4])
        self.assertEqual([(e["frame_id_i"], e["frame_id_j"]) for e in edges], [(5, 0), (5, 4)])
        for frame in frames:
            np.testing.assert_array_equal(frame["sift_mask"], matched_masks[0])
            self.assertEqual(int(frame["image_bgr"][0, 0, 0]), frame["index"])
            self.assertEqual(frame["pts2d"].shape, (0, 2))
        with self.assertRaisesRegex(ValueError, "distinct"):
            pipeline.load_selected_frames(self.video, self.out, [rows[0], rows[0]])

    def test_resume_recovers_missing_candidate_and_torn_final_audit_line(self):
        self.scan()
        (self.out/"candidates"/"000002.npy").unlink()
        with (self.out/"candidates.jsonl").open("a", encoding="utf8") as output:
            output.write('{"frame_id":')
        self.matcher.match.reset_mock()
        rows = self.scan()
        self.assertEqual([r["frame_id"] for r in rows], [0, 2, 4])
        self.assertEqual([call.args[2] for call in self.matcher.match.call_args_list], [2])
        complete = json.loads((self.out/"scan_complete.json").read_text())
        self.assertEqual(complete["recovered_candidate_ids"], [2])
        self.matcher.match.reset_mock()
        self.scan()
        self.matcher.match.assert_not_called()

    def test_resume_rejects_changed_matcher_masks_reference_features_or_video(self):
        rows = self.scan()
        self.matcher.signature["top_k"] = 12
        with self.assertRaisesRegex(ValueError, "settings differ"):
            self.scan()
        self.matcher.signature["top_k"] = 6
        self.provider.signature["rectangles"] = [[1, 2, 3, 4]]
        with self.assertRaisesRegex(ValueError, "settings differ"):
            self.scan()
        self.provider.signature["rectangles"] = []
        with patch.object(pipeline, "_geometry_signature", return_value={"changed_source": "revision"}):
            with self.assertRaisesRegex(ValueError, "settings differ"):
                self.scan()
        self.reference["loc_feats"]["keypoints"][0, 0] = 20.
        with self.assertRaisesRegex(ValueError, "settings differ"):
            self.scan()
        self.video.write_bytes(b"other recording")
        with self.assertRaisesRegex(ValueError, "original recording"):
            pipeline.load_selected_frames(self.video, self.out, rows)


if __name__ == "__main__":
    unittest.main()
