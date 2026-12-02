"""Exercise the public video coordinator without decoding or loading GPU models."""
from contextlib import ExitStack
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from joinestimate import CalibrationResult
from joinestimate.utils import parse_params
from joinestimate.video_sampling import calibrate_video_keyframes
from joinestimate.video_sampling import calibration as api


class VideoCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.tripod = np.array([1., 90., -18., .2])
        self.curve = np.array([[.01, -.02]])
        self.references, cameras = [], {}
        for fid, fov in ((17, .4), (31, .6)):
            K, w2c, dist = parse_params((40, 80), [fov, 0., 1.3], self.tripod, self.curve)
            global_points = np.array([[-52.5, -34., 0.], [0., -34., 0.]])
            cameras[fid] = dict(frame_id=fid, K=K, w2c=w2c, dist_coeffs=dist,
                                gbpts_3d=global_points+3.)
            self.references.append(dict(index=fid, K=K*.9, w2c=w2c.copy(), dist_coeffs=dist.copy(),
                                        image_bgr=np.zeros((40, 80, 3), np.uint8), kpidx=np.array([0, 1]),
                                        gbpts_3d=global_points, gbpts_2d=np.array([[15., 20.], [40., 10.]])))
        self.prior = CalibrationResult(cameras=cameras, pitch_length_m=103., pitch_width_m=66.,
                                       tripod_params=self.tripod, distort_params=self.curve, matches=[],
                                       stage1={}, stage2={}, timing={}, penalty_arc_center_offsets_m=(.1, .2))
        self.edge = dict(frame_id_i=17, frame_id_j=31, pts_cur=np.ones((12, 2))*20,
                         pts_nb=np.ones((12, 2))*21, residual_weights=np.linspace(.2, 1., 12))
        self.new_frame = dict(index=99, **{key: cameras[17][key] for key in ("K", "w2c", "dist_coeffs")},
                              image_bgr=np.zeros((40, 80, 3), np.uint8), kpidx=np.empty(0, dtype=int),
                              pts3d=np.empty((0, 3)), pts2d=np.empty((0, 2)))
        self.new_edge = dict(self.edge, frame_id_i=31, frame_id_j=99)
        self.rows = [dict(frame_id=99, time_seconds=4., focal_over_height=3., pan_deg=0.,
                          accepted=True, selection_score=20., quality={"unique_matches": 30})]
        self.scan = self.stack.enter_context(patch.object(api, "scan_video", return_value=self.rows))
        self.load = self.stack.enter_context(patch.object(api, "load_selected_frames",
                                                        return_value=([self.new_frame], [self.new_edge])))
        self.final_result = object()
        self.fit = self.stack.enter_context(patch.object(api, "calibrate_keyframes", return_value=self.final_result))
        self.write = self.stack.enter_context(patch.object(api, "_write_json"))
        self.matcher = object()

    def run_calibration(self, references=None, matches=None, prior=None, **kwargs):
        return calibrate_video_keyframes("recording.mp4", self.references if references is None else references,
                                         [self.edge] if matches is None else matches, self.prior if prior is None else prior,
                                         output_dir=self.directory.name, mask_provider=lambda image: None,
                                         matcher=self.matcher, **kwargs)

    def test_coordinator_preserves_nominal_landmarks_graph_and_shared_initial_values(self):
        old_intrinsics = self.references[0]["K"].copy()
        result = self.run_calibration(device="cpu", auto_junctions=True, curve_keypoint_normals=True,
                                      detection_workers=1, export_dir="exports", visualization_dir="gallery")
        self.assertIs(result.calibration, self.final_result)
        self.assertEqual(result.selected_frame_ids, [99])
        self.assertEqual(result.scan_directory, Path(self.directory.name))
        self.assertEqual(result.coverage["frames"], 1)
        scan = self.scan.call_args
        self.assertIs(scan.args[2], self.tripod)
        self.assertIs(scan.args[3], self.curve)
        self.assertIs(scan.kwargs["matcher"], self.matcher)
        fitted_frames = self.fit.call_args.args[0]
        self.assertEqual([f["index"] for f in fitted_frames], [17, 31, 99])
        self.assertIs(fitted_frames[0]["gbpts_3d"], self.references[0]["gbpts_3d"])
        self.assertIs(fitted_frames[0]["gbpts_2d"], self.references[0]["gbpts_2d"])
        self.assertIs(fitted_frames[0]["K"], self.prior.cameras[17]["K"])
        np.testing.assert_array_equal(self.references[0]["K"], old_intrinsics)
        kwargs = self.fit.call_args.kwargs
        self.assertIs(kwargs["matches"][0], self.edge)
        self.assertIs(kwargs["matches"][1], self.new_edge)
        self.assertIs(kwargs["tripod_init"], self.tripod)
        np.testing.assert_array_equal(kwargs["distort_init"], [[0., 0., .01, -.02]])
        self.assertEqual((kwargs["pitch_length_m"], kwargs["pitch_width_m"]), (103., 66.))
        self.assertEqual(kwargs["device"], "cpu")
        self.assertTrue(kwargs["curve_keypoint_normals"])
        self.assertTrue(kwargs["auto_junctions"])
        self.assertEqual(kwargs["visualization_dir"], "gallery")
        self.assertEqual(kwargs["export_dir"], "exports")

    def test_malformed_reference_inputs_fail_before_scan(self):
        changes = [
            lambda rows: rows[0].update(index=17.2),
            lambda rows: rows[0].update(frame_id=31),
            lambda rows: rows[1].update(index=17),
            lambda rows: rows[0].update(gbpts_2d=np.zeros((1, 2))),
            lambda rows: rows[0].update(image_bgr=np.zeros((30, 80, 3), np.uint8)),
        ]
        for change in changes:
            with self.subTest(change=change):
                rows = deepcopy(self.references)
                change(rows)
                with self.assertRaises(ValueError):
                    self.run_calibration(references=rows)
                self.scan.assert_not_called()
        for edge in (dict(self.edge, frame_id_j=100), dict(self.edge, pts_nb=np.zeros((1, 2))),
                     dict(self.edge, residual_weights=np.full(12, -1.))):
            with self.assertRaises(ValueError):
                self.run_calibration(matches=[edge])
            self.scan.assert_not_called()
        invalid = deepcopy(self.prior)
        invalid.distort_params = np.array([.1, .2])
        with self.assertRaisesRegex(ValueError, "distortion"):
            self.run_calibration(prior=invalid)
        self.scan.assert_not_called()

    def test_reloaded_identity_and_match_shapes_are_checked_before_final_fit(self):
        self.load.return_value = ([dict(self.new_frame, index=100)], [self.new_edge])
        with self.assertRaisesRegex(ValueError, "Reloaded frame IDs"):
            self.run_calibration()
        self.fit.assert_not_called()
        self.load.return_value = ([self.new_frame], [dict(self.new_edge, pts_cur=np.empty((0, 3)))])
        with self.assertRaisesRegex(ValueError, "Mx2"):
            self.run_calibration()
        self.fit.assert_not_called()

    def test_curve_degree_reduction_uses_real_image_height(self):
        prior = deepcopy(self.prior)
        prior.distort_params = np.array([[.02, .03, -.01]])
        for camera in prior.cameras.values():
            camera["K"][1, 2] = 7.  # Deliberately different from H/2.
        self.run_calibration(prior=prior, distortion_degree=1)
        z = np.array([camera["K"][0, 0]/40 for camera in prior.cameras.values()])
        polynomial = self.fit.call_args.kwargs["distort_init"][0]
        np.testing.assert_allclose(np.polyval(polynomial, z), np.polyval(prior.distort_params[0], z))

    def test_default_matcher_uses_calibrated_pitch_and_explicit_reference_mode(self):
        self.matcher = None
        for options, expected in (({}, "reextract"), ({"reference_mode": "cached"}, "cached")):
            with self.subTest(mode=expected), patch.object(api, "ReferenceMatcher", return_value=object()) as factory:
                self.run_calibration(device="cpu", **options)
            self.assertEqual(factory.call_args.kwargs["reference_mode"], expected)
            self.assertEqual(factory.call_args.kwargs["pitch_length_m"], 103.)
            self.assertEqual(factory.call_args.kwargs["pitch_width_m"], 66.)
            self.assertIs(factory.call_args.args[0][0]["K"], self.prior.cameras[17]["K"])

    def test_public_exports_work_with_renamed_embedded_package(self):
        package = Path(api.__file__).resolve().parents[1]
        name = "_video_calibration_embedded_test"
        spec = spec_from_file_location(name, package/"__init__.py", submodule_search_locations=[str(package)])
        module = module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
            imported = __import__(f"{name}.video_sampling", fromlist=["calibrate_video_keyframes", "select_keyframes"])
            self.assertEqual(imported.calibrate_video_keyframes.__module__, f"{name}.video_sampling.calibration")
            self.assertEqual(imported.select_keyframes.__module__, f"{name}.video_sampling.selection")
            self.assertEqual(imported.select_keyframes([]), [])
        finally:
            for key in list(sys.modules):
                if key == name or key.startswith(name+"."):
                    del sys.modules[key]


if __name__ == "__main__":
    unittest.main()
