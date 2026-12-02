"""Keep experimental distortion variables explicit at export and consumer boundaries."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from joinestimate.calibration_api import CalibrationResult
from joinestimate.utils import parse_params
from joinestimate.viz_export import ARCHIVE_NAME, write_viz_export
from joinestimate.visualization import render_joint_frames as renderer
from joinestimate.visualization.frame_gallery import _camera_parameters
from joinestimate.visualization.overlays import camera_readout, camera_text_lines, draw_frame_readout
from joinestimate.video_sampling import calibration as video


class DistortionVariableBoundaryTests(unittest.TestCase):
    def make_export(self, folder, *, initial_variable="focal_over_height", final_variable="fovy_rad"):
        resolution = (240, 480)
        tripod, curve = np.array([0., 92., -19., 0.]), np.array([[-.001, .001]])
        ptz = np.array([.6, 0., 1.37])
        camera = {}
        for name, variable in (("initial", initial_variable), ("final", final_variable)):
            K, pose, dist = parse_params(resolution, ptz, tripod, curve, distortion_variable=variable)
            camera[name] = dict(K=K, w2c=pose, dist_coeffs=dist, camera_params=ptz)
        gb = dict(pts3d=[np.empty((0, 3))], pts2d=[np.empty((0, 2))],
                  kpidx=[np.empty(0, dtype=int)], observation_weights=[np.empty(0)])
        original = dict(gb_matching_dict=gb, tripod_params_init=tripod,
                        distort_params_init=curve, camera_params_init=ptz[None],
                        distortion_variable=initial_variable)
        solve = dict(original, resolution=resolution, paired_lines_lst=[{}],
                     loc_matching_dict={}, distortion_variable=final_variable)
        initial = dict(estimate_kwargs=original, pitch_width_options=dict(width_m=68., length_m=105.),
                       loc_residual_weights={})
        warm = dict(estimate_kwargs=solve, frame_ids=[17], loc_residual_weights={})
        result = CalibrationResult(cameras={17:dict(camera["final"], gbpts_3d=np.empty((0, 3)))},
                                   pitch_length_m=105., pitch_width_m=68., tripod_params=tripod,
                                   distort_params=curve, matches=[], timing={},
                                   stage1=dict(distortion_variable=initial_variable),
                                   stage2=dict(post_stage1_filter={}, distortion_variable=final_variable))
        batch = [dict(index=17, image_bgr=np.zeros((*resolution, 3), np.uint8), **camera["initial"])]
        write_viz_export(folder, batch, initial, warm, result)
        return batch, initial, warm, result

    def test_export_and_render_preserve_initial_and_final_variable_labels(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_export(root)
            with ZipFile(root/ARCHIVE_NAME) as archive:
                payload = json.loads(archive.read("observations.json"))
            self.assertEqual(payload["initial_model"]["distortion_variable"], "focal_over_height")
            self.assertEqual(payload["final_model"]["distortion_variable"], "fovy_rad")
            renderer.render_exported_frames(root, root/"gallery")
            log = (root/"gallery/camera_parameters.txt").read_text(encoding="utf8")
            self.assertIn("shared k1(f/H)", log)
            self.assertIn("shared k1(fovy_rad)", log)
            rows = json.loads((root/"gallery/frames.json").read_text(encoding="utf8"))["frames"]
            self.assertEqual(rows[0]["camera_info"]["refined"]["distortion_variable"], "fovy_rad")
            html = (root/"gallery/index.html").read_text(encoding="utf8")
            self.assertRegex(html, r'"distortion_variable"\s*:\s*"fovy_rad"')

    def test_legacy_archive_without_labels_defaults_to_focal(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            self.make_export(root, final_variable="focal_over_height")
            with ZipFile(root/ARCHIVE_NAME) as archive:
                contents = {name: archive.read(name) for name in archive.namelist()}
            payload = json.loads(contents["observations.json"])
            for key in ("initial_model", "final_model"):
                del payload[key]["distortion_variable"]
            contents["observations.json"] = json.dumps(payload).encode()
            with ZipFile(root/ARCHIVE_NAME, "w") as archive:
                for name, data in contents.items():
                    archive.writestr(name, data)
            with patch.object(renderer, "_render_comparison") as draw:
                renderer.render_exported_frames(root, root/"gallery")
            self.assertEqual(draw.call_args.args[6][3], "focal_over_height")
            self.assertEqual(draw.call_args.args[7][3], "focal_over_height")

    def test_export_rejects_conflicting_curve_and_report_tags(self):
        with TemporaryDirectory() as directory:
            batch, initial, warm, result = self.make_export(directory)
            result.stage2["distortion_variable"] = "focal_over_height"
            with self.assertRaisesRegex(ValueError, "different distortion variables"):
                write_viz_export(directory, batch, initial, warm, result)

    def test_readouts_and_html_data_keep_axis_and_reject_unknown_units(self):
        info = camera_readout(np.eye(3), [.6, 0., 1.3], [.1], [0., 90., -20., 0.], [[.1, .2]],
                              distortion_variable="fovy_rad")
        self.assertIn("k1(fovy_rad)", camera_text_lines(info)[-1])
        self.assertEqual(_camera_parameters(info)["distortion_variable"], "fovy_rad")
        with patch("joinestimate.visualization.overlays.cv2.putText") as draw:
            draw_frame_readout(np.zeros((720, 1280, 3), np.uint8), "test", 1., info)
        self.assertTrue(any("distort poly(fovy_rad)" in call.args[1] for call in draw.call_args_list))
        with self.assertRaises(ValueError):
            _camera_parameters(dict(info, distortion_variable="fovy_deg"))

    def test_video_rejects_either_experimental_stage_before_loading_models(self):
        reference = CalibrationResult(cameras={}, pitch_length_m=105., pitch_width_m=68.,
                                      tripod_params=np.zeros(4), distort_params=np.zeros((1, 4)),
                                      matches=[], stage1={}, stage2={}, timing={})
        with patch.object(video, "scan_video") as scan, patch.object(video, "ReferenceMatcher") as matcher:
            for stage in ("stage1", "stage2"):
                candidate = copy.deepcopy(reference)
                getattr(candidate, stage)["distortion_variable"] = "fovy_rad"
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "does not support fovy_rad"):
                    video.calibrate_video_keyframes("missing.mp4", [], [], candidate,
                                                    output_dir="unused", mask_provider=lambda image: None)
                with self.assertRaisesRegex(ValueError, "does not support fovy_rad"):
                    video._initial_curve(candidate, [], 3)
            scan.assert_not_called()
            matcher.assert_not_called()


if __name__ == "__main__":
    unittest.main()
