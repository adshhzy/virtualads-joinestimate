import csv
import json
import sys
import unittest
from contextlib import ExitStack
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from calibration_api import calibrate_keyframes, match_keyframes
from utils import keypoint_world_coords_2D, project
from .inputs import make_inputs


class InMemoryCalibrationTests(unittest.TestCase):
    def test_curve_keypoint_normals_only_enter_second_fit(self):
        from joinestimate import calibration_api as api

        frames, tripod, match = make_inputs()
        ids = np.array([31, 34, 50, 51, 46, 54])
        world = np.column_stack((np.asarray(keypoint_world_coords_2D)[ids], np.zeros(len(ids))))
        for row in frames:
            row["kpidx"] = np.r_[row["kpidx"], ids]
            row["gbpts_3d"] = np.vstack((row["gbpts_3d"], world))
            xy = project(world, row["K"], row["w2c"], row["dist_coeffs"])
            row["gbpts_2d"] = np.vstack((row["gbpts_2d"], xy))
        with patch.object(api, "fit", wraps=api.fit) as fits:
            result = calibrate_keyframes(frames, tripod_init=tripod, matches=[match], distort_init=[[0.]],
                                         detection_workers=1, curve_keypoint_normals=True)
        first, second = fits.call_args_list
        self.assertFalse(first.kwargs.get("curve_keypoint_normals", False))
        self.assertTrue(second.kwargs["curve_keypoint_normals"])
        self.assertFalse(result.stage1["curve_keypoint_normals"])
        self.assertEqual(result.stage2["curve_keypoint_counts"],
                         {"Middle circle": 2, "Circle left": 2, "Circle right": 2})
        self.assertLess(result.stage2["global_active_residual_px"], 1e-5)

    def test_online_curve_point_correction_uses_fitted_centers_and_limits(self):
        from joinestimate import PITCH_GEOMETRY_VERSION, ResultPitch
        from joinestimate.geometry.pitch_result import NOMINAL_CIRCLES
        from utils import update_pts3d_for_curve_points

        pitch = ResultPitch(66., 103., PITCH_GEOMETRY_VERSION, penalty_arc_center_offsets_m=(.31, -.22))
        frame = make_inputs()[0][0]
        cam = frame["K"], frame["w2c"], frame["dist_coeffs"]
        for name, landmark_id, spot_id in (("Circle left", 46, 44), ("Circle right", 54, 56)):
            nominal = NOMINAL_CIRCLES[name]
            center, radius = pitch.circle(nominal)
            lo, hi = pitch.arc_angles(nominal)
            # An image point just past the painted arc must snap to the actual box-front endpoint.
            world = center + radius * np.array([np.cos(hi+.12), np.sin(hi+.12), 0.])
            pixels = np.repeat(project(world[None, :], *cam), 2, axis=0)
            anchor = pitch.anchors(np.array([nominal[0], nominal[0]]), [spot_id, spot_id])
            fitted = update_pts3d_for_curve_points(anchor.copy(), pixels, [landmark_id, spot_id], *cam, pitch=pitch)
            np.testing.assert_allclose(fitted[0], center + radius*np.array([np.cos(hi), np.sin(hi), 0.]), atol=1.e-6)
            np.testing.assert_array_equal(fitted[1], anchor[1])

    def test_stage2_automatic_junctions_keep_rows_and_use_only_the_normal(self):
        frames, tripod, match = make_inputs()
        original = [f["gbpts_2d"].copy() for f in frames]
        options = dict(matches=[match], tripod_init=tripod, distort_init=[[0.]], detection_workers=1,
                       post_stage1_filter=False)
        reviewed = dict(frame=91000, key_id=1, target=frames[0]["gbpts_3d"][1],
                        paint=original[0][1]+[.2, .2])
        shift = [0.]

        def decide(rgb, blocked, ids, observed, world, camera):
            self.assertTrue(blocked.any())
            entries = []
            for row, action in ((1, "drop"), (3, "normal"), (4, "intersection"), (5, "keep")):
                u, v = observed[row] + [.3, .2]
                entries.append(dict(row=row, kid=int(ids[row]), action=action, line="", support={},
                                    evidence={}, reason="test", nx=0., ny=1.,
                                    u=u + (shift[0] if action == "normal" else 0.), v=v))
            return entries

        with patch("joinestimate.solver.junction_observations.detect_junctions", side_effect=decide), TemporaryDirectory() as d:
            legacy = calibrate_keyframes(frames, **options)
            self.assertNotIn("auto_junctions", legacy.stage2)
            result = calibrate_keyframes(frames, auto_junctions=True, reviewed_corners=[reviewed],
                                         export_dir=d, visualization_dir=Path(d)/"view", **options)
            shift[0] = 50.
            other = calibrate_keyframes(frames, auto_junctions=True, reviewed_corners=[reviewed], **options)
            with ZipFile(Path(d)/"calibration_viz.zip") as archive:
                metadata = json.loads(archive.read("observations.json"))
            rendered = json.loads((Path(d)/"view"/"frames.json").read_text(encoding="utf8"))
        self.assertEqual(result.stage2["auto_junctions"]["counts"], dict(drop=1, intersection=2, normal=2, keep=3))
        decision = result.stage2["auto_junctions"]["frames"][91000][0]
        self.assertEqual((decision["action"], decision["reason"]), ("keep", "reviewed_corner"))
        self.assertEqual(result.cameras[71]["observation_weights"][1], 0.)
        np.testing.assert_array_equal(result.cameras[91000]["stage2_global_xy"][1], reviewed["paint"])
        for fid, current, src, snapshot in zip(result.cameras, frames, original, metadata["frames"], strict=True):
            np.testing.assert_array_equal(current["gbpts_2d"], src)
            np.testing.assert_allclose(result.cameras[fid]["K"], other.cameras[fid]["K"], atol=1.e-8, rtol=0)
            cam = result.cameras[fid]
            np.testing.assert_array_equal(snapshot["global"]["image_normals"], cam["stage2_global_normals"])
            np.testing.assert_array_equal(snapshot["auto_junctions"], result.stage2["auto_junctions"]["frames"][fid])
            np.testing.assert_array_equal(snapshot["initial_global_xy"][3], src[3])
            np.testing.assert_array_equal(cam["stage2_global_normals"][3], [0., 1.])
            delta = project(cam["gbpts_3d"], cam["K"], cam["w2c"], cam["dist_coeffs"]) - cam["stage2_global_xy"]
            errors = np.linalg.norm(delta, axis=1)
            errors[3] = abs(delta[3,1])
            row = next(r for r in rendered["frames"] if r["frame_id"]==fid)
            self.assertAlmostEqual(row["after_px"], errors[cam["observation_weights"]>0].mean(), places=9)

    @unittest.skipUnless(find_spec("lightglue"), "cached SIFT matching uses the optional LightGlue package")
    def test_standalone_matches_both_branches_and_feeds_calibration(self):
        self._match_both_branches("sift", 128)

    @unittest.skipUnless(find_spec("torch"), "cached feature matching uses torch")
    def test_superpoint_matches_both_branches_and_feeds_calibration(self):
        self._match_both_branches("superpoint", 256)

    @unittest.skipUnless(find_spec("torch"), "cached feature matching uses torch")
    def test_geometry_only_matching_rechecks_boxes_on_non_green_pitch_without_color(self):
        self._match_both_branches("superpoint", 256, geometry_only=True)

    def _match_both_branches(self, kind, dimension, geometry_only=False):
        import torch

        frames, tripod, _ = make_inputs()
        x, y = np.meshgrid(np.arange(-28., 29., 7.), np.arange(-18., 19., 6.))
        world = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size)))
        # An identifiable descriptor per world point lets the real geometric filters run on CPU.
        descriptors = np.eye(dimension, dtype=np.float32)[:len(world)]
        central = (abs(world[:, 0]) <= 14.) & (abs(world[:, 1]) <= 12.)
        for row in frames:
            row["image_bgr"][:] = (40, 40, 40) if geometry_only else (40, 135, 65)
            xy = project(world, row["K"], row["w2c"], row["dist_coeffs"]).astype(np.float32)
            row["loc_feats"] = dict(keypoints=xy, descriptors=descriptors, scales=np.ones(len(xy)),
                                    oris=np.zeros(len(xy)), image_size=(480, 240),
                                    local_features_mask=central.copy())
            if kind == "superpoint":
                row["loc_feats"]["feature_type"] = kind
                del row["loc_feats"]["scales"], row["loc_feats"]["oris"]
                if geometry_only:
                    row["loc_feats"]["pitch_filter"] = dict(pitch_raster="projected", require_color_support=False)
        person = frames[0]["loc_feats"]["keypoints"][29]
        caption = frames[1]["loc_feats"]["keypoints"][31]
        frames[0]["bboxes"] = None
        frames[0]["bbox"] = [*person, *person]
        frames[1]["sift_mask"].fill(0)
        u, v = np.rint(caption).astype(int)
        frames[1]["sift_mask"][v, u] = 255
        minimal = [{k: v for k, v in r.items() if k not in ("kpidx", "gbpts_2d", "gbpts_3d")} for r in frames]

        def matcher(inputs):
            self.assertEqual(inputs["image0"]["descriptors"].shape[-1], dimension)
            self.assertEqual("scales" in inputs["image0"], kind == "sift")
            a, b = (inputs[k]["descriptors"][0].argmax(dim=1) for k in ("image0", "image1"))
            pairs = torch.nonzero(a[:, None] == b)
            return dict(matches=[pairs], scores=[torch.ones(len(pairs))])

        with ExitStack() as scope:
            if geometry_only:
                scope.enter_context(patch("joinestimate.matching.match_spatial_frames.grass_or_white_support",
                                          side_effect=AssertionError("geometric matching computed a color mask")))
            for name in ("calibration_api.fit", "numpy.load", "numpy.save", "cv2.imread", "cv2.SIFT_create"):
                scope.enter_context(patch(name, side_effect=AssertionError(name)))
            matches = match_keyframes(minimal, device="cpu", matcher=matcher)
        edge, = matches
        self.assertEqual((edge["frame_id_i"], edge["frame_id_j"]), (71, 91000))
        self.assertEqual(set(edge["residual_weights"]), {1., .1})
        self.assertEqual(edge["num_matches"], len(edge["pts_cur"]))
        # The caption is on i. The expanded person box is on j.
        self.assertFalse(np.any((np.rint(edge["pts_cur"]) == [u, v]).all(axis=1)))
        near_person = np.abs(np.rint(edge["pts_nb"]) - np.rint(person)) <= 7.
        self.assertFalse(np.any(near_person.all(axis=1)))
        for row in frames:
            np.testing.assert_array_equal(row["loc_feats"]["local_features_mask"], central)
        with patch("calibration_api._match_features", side_effect=AssertionError("rematched")):
            result = calibrate_keyframes(frames, tripod_init=tripod, matches=matches,
                                         distort_init=[[0.]], detection_workers=1)
        used, = result.matches
        for key in edge:
            np.testing.assert_array_equal(used[key], edge[key])

    @unittest.skipUnless(find_spec("torch"), "cached feature matching uses torch")
    def test_rejects_mixed_families_and_mismatched_matcher(self):
        from types import SimpleNamespace
        from joinestimate.matching.match_frames import batch_matcher, saved_features
        sift = {"index": 0, "loc_feats": {}}
        sp = {"index": 1, "loc_feats": {"feature_type": "superpoint"}}
        with self.assertRaisesRegex(ValueError, "different feature families"):
            batch_matcher([sp, sift], "cpu")
        wrong = SimpleNamespace(conf=SimpleNamespace(input_dim=128, weights="sift_lightglue"))
        with self.assertRaisesRegex(ValueError, "incompatible with superpoint"):
            batch_matcher([sp], "cpu", wrong)
        sp["loc_feats"].update(keypoints=np.empty((0, 2)), descriptors=np.empty((0, 128)), image_size=[32, 32])
        with self.assertRaisesRegex(ValueError, "descriptors shape"):
            saved_features(sp, "cpu")

    @unittest.skipUnless(find_spec("torch"), "local feature matching uses torch")
    def test_native_superpoint_caps_after_pitch_boxes_and_graphics(self):
        from joinestimate import prepare_superpoint_features
        frame = make_inputs()[0][0]
        image = frame["image_bgr"]
        image[:] = (40, 135, 65)
        world = np.column_stack((np.arange(-15., 16., 5.), np.zeros((7, 2))))
        xy = project(world, frame["K"], frame["w2c"], frame["dist_coeffs"]).T
        text_xy = np.rint(xy[:, 1]).astype(int)
        frame["sift_mask"] = np.zeros(image.shape[:2], np.uint8)
        frame["sift_mask"][text_xy[1], text_xy[0]] = 1
        frame["bbox"] = [*xy[:, 0], *xy[:, 0]]
        points = np.vstack((xy, [1., .95, .6, .9, .3, .5, .2]))
        desc = np.eye(256, 7)
        features = prepare_superpoint_features(frame, points, desc, max_keypoints=2)
        self.assertEqual(features["feature_type"], "superpoint")
        np.testing.assert_allclose(features["keypoints"], xy[:, [3, 2]].T, atol=1.e-4)
        np.testing.assert_array_equal(features["descriptors"], desc[:, [3, 2]].T)
        empty = prepare_superpoint_features(frame, np.empty((3, 0)), None)
        self.assertEqual(empty["descriptors"].shape, (0, 256))

    @unittest.skipUnless(find_spec("torch"), "local feature matching uses torch")
    def test_geometric_extraction_filters_centers_and_carries_policy_without_color(self):
        from unittest.mock import Mock
        from joinestimate import extract_masked_superpoint_features, prepare_superpoint_features
        from joinestimate.matching import match_spatial_frames as spatial

        row = make_inputs()[0][0]
        row["image_bgr"][:] = (80, 80, 80)
        field = np.zeros(row["image_bgr"].shape[:2], bool)
        field[70:200, 50:300] = True
        row["bbox"] = [100, 100, 110, 110]
        row["sift_mask"] = np.zeros_like(field)
        row["sift_mask"][100, 130] = True
        points = np.array([[40., 106., 130., 160.], [100.]*4, [1., .99, .98, .97]])
        descriptors = np.eye(256, 4)
        frontend = Mock()
        frontend.run.return_value = points, descriptors, None
        options = dict(pitch_raster="projected", require_color_support=False, pitch_length_m=104., pitch_width_m=65.)
        with patch.object(spatial, "grass_or_white_support", side_effect=AssertionError("unexpected color mask")), \
                patch.object(spatial, "projected_pitch_mask", return_value=field) as project_mask:
            live = extract_masked_superpoint_features(row, frontend, blacken_occlusions=False, pitch_margin_px=16,
                                                       max_keypoints=1, **options)
            cached = prepare_superpoint_features(row, points, descriptors, max_keypoints=1, **options)
        self.assertEqual(project_mask.call_args.kwargs, dict(length_m=104., width_m=65.))
        for features in (live, cached):
            self.assertEqual(features["pitch_filter"], options)
            np.testing.assert_array_equal(features["keypoints"], [[160., 100.]])
        gray, = frontend.run.call_args.args
        self.assertEqual(gray[100, 40], 80)  # outside the original field, inside the texture band
        self.assertEqual(gray[100, 20], 0)
        self.assertEqual(gray[100, 106], 80)  # an occlusion is still excluded from the returned centers

    @unittest.skipUnless(find_spec("torch"), "local feature matching uses torch")
    def test_template_context_applies_occlusions_and_original_pitch_before_cap(self):
        from unittest.mock import Mock
        from joinestimate import extract_masked_superpoint_features, prepare_superpoint_features
        from joinestimate.matching import match_spatial_frames as spatial

        row = make_inputs()[0][0]
        row["image_bgr"][:] = (72, 72, 72)
        row["bbox"] = []
        row["sift_mask"] = np.zeros(row["image_bgr"].shape[:2], np.uint8)
        options = dict(pitch_raster="projected", require_color_support=False, pitch_length_m=104., pitch_width_m=65.)
        field = spatial.projected_pitch_mask(row, row["sift_mask"].shape, length_m=104., width_m=65.)
        inside = np.argwhere(field)[::max(1, np.count_nonzero(field)//8)]
        outside = np.argwhere(~field)[0]
        self.assertGreaterEqual(len(inside), 4)
        row["sift_mask"][tuple(inside[0])] = 1
        xy = np.array([outside, inside[0], inside[2], inside[3]])[:, ::-1]
        points = np.vstack([xy.T, [1., .99, .82, .75]])
        desc = np.eye(256, 4)
        frontend = Mock()
        frontend.run.return_value = points, desc, None
        dense = prepare_superpoint_features(row, points, desc, max_keypoints=1, **options)
        with patch.object(spatial, "projected_pitch_context_mask", return_value=np.ones_like(field)) as context, \
                patch.object(spatial, "projected_pitch_mask", side_effect=AssertionError("dense second raster")):
            result = extract_masked_superpoint_features(row, frontend, max_keypoints=1, blacken_occlusions=False,
                        pitch_context_method="projected_template", pitch_margin_px=32, **options)
        self.assertEqual(context.call_args.kwargs, dict(length_m=104., width_m=65., margin_px=32))
        self.assertEqual(result["pitch_filter"], dense["pitch_filter"])
        np.testing.assert_array_equal(result["keypoints"], xy[2:3])
        for k in ("keypoints", "descriptors", "keypoint_scores"):
            np.testing.assert_array_equal(result[k], dense[k])
        gray, = frontend.run.call_args.args
        self.assertEqual(gray[tuple(outside)], 72)
        self.assertEqual(gray[tuple(inside[0])], 72)
        with self.assertRaisesRegex(ValueError, "pitch_context_method"):
            extract_masked_superpoint_features(row, frontend, pitch_context_method="invalid")

    @unittest.skipUnless(find_spec("torch"), "local feature matching uses torch")
    def test_color_support_preserves_signed_color_differences_and_neighborhood_threshold(self):
        from joinestimate.matching.match_spatial_frames import grass_or_white_support
        rng = np.random.default_rng(7159)
        image = rng.integers(0, 256, (96, 130, 3), dtype=np.uint8)
        image[rng.random(image.shape[:2]) < .58] = [50, 130, 80]
        b, g, r = cv2.split(image.astype(np.int16))
        grass = (g-b >= 12) & (g-r >= -3) & (r-b >= 5)
        mn = np.minimum(np.minimum(b, g), r)
        white = (mn >= 110) & (np.maximum.reduce([b, g, r]) - mn < 35)
        reference = (cv2.blur(grass.astype(np.float32), (31, 31)) >= .65) & (grass | white)
        np.testing.assert_array_equal(grass_or_white_support(image), reference)

    @unittest.skipUnless(find_spec("torch"), "local feature matching uses torch")
    def test_black_input_and_output_share_occlusions_but_keep_pitch_texture(self):
        from unittest.mock import Mock
        from joinestimate import extract_masked_superpoint_features
        from joinestimate.matching import match_spatial_frames

        frame = make_inputs()[0][0]
        image = frame["image_bgr"]
        image[:] = (40, 135, 65)
        image[120, 175] = (22, 22, 22)
        original = image.copy()
        field = np.ones(image.shape[:2], dtype=bool)
        field[:, :25] = False
        frame["bbox"] = [70, 116, 80, 124]
        frame["sift_mask"] = np.zeros(field.shape, np.uint8)
        frame["sift_mask"][120, 140] = 255
        points = np.array([[10, 64, 140, 175, 200], [120] * 5, [1., .9, .8, .7, .6]])
        frontend = Mock()
        frontend.run.return_value = (points, np.eye(256, 5), None)
        original_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
        for options in ({}, {"blacken_occlusions": False}):
            with self.subTest(options=options), patch.object(match_spatial_frames, "visible_pitch_mask", return_value=field):
                features = extract_masked_superpoint_features(frame, frontend, max_keypoints=1, **options)
                detector_input, = frontend.run.call_args.args
                expected = original_gray.copy()
                expected[:, :25] = 0
                if options.get("blacken_occlusions", True):
                    expected[109:132, 63:88] = 0  # bbox padded by seven pixels
                    expected[120, 140] = 0
                np.testing.assert_array_equal(detector_input, expected)
                np.testing.assert_array_equal(features["keypoints"], [[200, 120]])
                np.testing.assert_array_equal(features["descriptors"], np.eye(256, 5)[:, [4]].T)
        np.testing.assert_array_equal(frame["image_bgr"], original)

    @unittest.skipUnless(find_spec("torch"), "local feature matching uses torch")
    def test_margin_keeps_context_but_excludes_exterior_points_before_cap(self):
        from unittest.mock import Mock
        from joinestimate import extract_masked_superpoint_features
        from joinestimate.matching import match_spatial_frames as spatial

        frame = make_inputs()[0][0]
        image = frame["image_bgr"]
        image[:] = (40, 135, 65)
        field = np.zeros(image.shape[:2], dtype=bool)
        field[100:140, 100:160] = True
        frame["sift_mask"] = np.zeros_like(field)
        frame["sift_mask"][120, 110] = True
        points = np.array([[97, 110, 125], [96, 120, 120], [.99, .96, .8]])
        frontend = Mock()
        frontend.run.return_value = (points, np.eye(256, 3), None)
        with patch.object(spatial, "visible_pitch_mask", return_value=field):
            features = extract_masked_superpoint_features(frame, frontend, max_keypoints=1,
                                                          blacken_occlusions=False, pitch_margin_px=5)
        gray, = frontend.run.call_args.args
        self.assertGreater(gray[96, 97], 0)  # 3-4-5 offset from the pitch corner
        self.assertEqual(gray[96, 96], 0)
        self.assertGreater(gray[120, 110], 0)
        np.testing.assert_array_equal(features["keypoints"], [[125, 120]])
        np.testing.assert_array_equal(features["descriptors"], np.eye(256, 3)[:, [2]].T)
        for invalid in (-1, True, 1.5):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "pitch_margin_px"):
                spatial.pitch_context_mask(field, invalid)
        for uniform in (np.ones_like(field), np.zeros_like(field)):
            np.testing.assert_array_equal(spatial.pitch_context_mask(uniform, 32), uniform)

    @unittest.skipUnless(find_spec("torch"), "local feature matching uses torch")
    def test_context_band_matches_euclidean_distance_at_corners_gaps_and_frame_edges(self):
        from joinestimate.matching.match_spatial_frames import pitch_context_mask
        grid = np.random.default_rng(193).random((7, 11)) > .6
        field = grid.repeat(8, axis=0).repeat(8, axis=1)
        field[3, 0] = True
        field[25:41, 30:59] = False
        field[-12:, -1] = True
        distance = cv2.distanceTransform((~field).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        for radius in (0, 1, 5, 16, 32, 65, 250):
            with self.subTest(radius=radius):
                np.testing.assert_array_equal(pitch_context_mask(field, radius), distance <= radius)

    def test_standalone_requires_cached_features_even_without_global_points(self):
        frames, _, _ = make_inputs()
        for row in frames:
            del row["kpidx"], row["gbpts_2d"], row["gbpts_3d"]
        with self.assertRaisesRegex(ValueError, "loc_feats"):
            match_keyframes(frames, device="cpu")

    def test_real_two_stage_without_sample_io(self):
        frames, tripod, match = make_inputs()
        original_world = frames[0]["gbpts_3d"].copy()
        with ExitStack() as scope:
            for name in ("numpy.load", "numpy.save", "numpy.savez", "cv2.imread", "cv2.imwrite", "cv2.imencode",
                         "calibration_api._match_features"):
                scope.enter_context(patch(name, side_effect=AssertionError(name)))
            result = calibrate_keyframes(frames, tripod_init=tripod, matches=[match],
                                         distort_init=[[0.]], detection_workers=1)
        self.assertEqual(list(result.cameras), [91000, 71])
        used, = result.matches
        for key in ("pts_cur", "pts_nb", "residual_weights"):
            np.testing.assert_array_equal(used[key], match[key][2:])
        self.assertEqual(result.stage2["observations"]["sift_matches"], 12)
        self.assertEqual(result.stage2["observations"]["line_points"], 0)
        for row in frames:
            cam = result.cameras[row["frame_id"]]
            np.testing.assert_allclose(cam["K"], row["K"], rtol=0, atol=1.e-6)
            np.testing.assert_allclose(cam["w2c"], row["w2c"], rtol=0, atol=1.e-6)
            np.testing.assert_allclose(cam["gbpts_3d"], original_world, rtol=0, atol=1.e-6)
        np.testing.assert_array_equal(frames[0]["gbpts_3d"], original_world)
        self.assertAlmostEqual(result.pitch_length_m, 105., places=6)
        self.assertAlmostEqual(result.pitch_width_m, 68., places=6)

    def test_reject_wrong_camera_mask_and_pair_ids(self):
        frames, tripod, match = make_inputs()
        reverse = dict(match, frame_id_i=71, frame_id_j=91000)
        for batch, records, message in (
            ([frames[0], frames[0]], [match], "duplicate ID"),
            ([frames[0], dict(frames[1], sift_mask=np.zeros((4, 4), bool))], [match], "sift_mask"),
            (frames, [dict(match, frame_id_j=91001)], "Unknown frame"),
            (frames, [match, reverse], "duplicate SIFT edge"),
            (frames, [], "10 valid correspondences"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                calibrate_keyframes(batch, tripod_init=tripod, matches=records, detection_workers=1)

    def test_stage2_uses_fresh_paint_respects_frame_mask_and_allows_soft_only(self):
        frames, tripod, match = make_inputs()
        row = frames[0]
        corner = list(row["kpidx"]).index(1)
        row["gbpts_2d"][corner] += [25., 0.]
        row["observation_weights"] = np.ones(len(row["kpidx"]))
        row["observation_weights"][corner] = .05
        line = np.array([[0., -34., 0.], [0., 34., 0.]])
        pixels = project(np.linspace(*line, 9), row["K"], row["w2c"], row["dist_coeffs"])
        detected = [({"Middle line": {"3d_line": line, "2d_pts": pixels}}, {}, {}), ({}, {}, {})]
        options = dict(matches=[match], tripod_init=tripod, distort_init=[[0.]], detection_workers=1)
        with patch("calibration_api.measure_frames", return_value=detected):
            hard = calibrate_keyframes(frames, **options)
            soft = calibrate_keyframes(frames, post_stage1_global_reject_px=None, **options)
            x, y = np.rint(row["gbpts_2d"][corner]).astype(int)
            row["sift_mask"] = np.zeros(row["image_bgr"].shape[:2], dtype=bool)
            row["sift_mask"][y, x] = True
            masked = calibrate_keyframes(frames, **options)

        global_report = hard.stage2["post_stage1_filter"]["global"]
        self.assertEqual(global_report["hard_rejected"], 1)
        rejected, = global_report["candidates"]
        self.assertEqual((rejected["frame_id"], rejected["key_id"], rejected["reason"]),
                         (91000, 1, "paint_conflict"))
        self.assertEqual(hard.cameras[91000]["observation_weights"][corner], 0.)
        self.assertIsNone(soft.stage2["post_stage1_filter"]["global"]["reject_threshold_px"])
        self.assertEqual(masked.stage2["post_stage1_filter"]["global"]["candidates"][0]["reason"],
                         "masked_or_outside")
        soft_weight = soft.cameras[91000]["observation_weights"][corner]
        self.assertGreater(soft_weight, 0.)
        self.assertLess(soft_weight, row["observation_weights"][corner])
        self.assertEqual(masked.cameras[91000]["observation_weights"][corner], soft_weight)
        np.testing.assert_array_equal(hard.matches[0]["stage2_residual_weights"],
                                      soft.matches[0]["stage2_residual_weights"])

    def test_consensus_keeps_replay_weights_and_exports_effective_weights(self):
        frames, tripod, match = make_inputs()
        frames[0]["gbpts_2d"][5] += [20., 4.]
        match["pts_nb"][-1] += [26., -4.]
        prior = match["residual_weights"].copy()
        args = dict(tripod_init=tripod, distort_init=[[0.]], detection_workers=1)
        with TemporaryDirectory() as folder:
            result = calibrate_keyframes(frames, matches=[match], export_dir=folder, **args)
            edge, = result.matches
            report = result.stage2["post_stage1_filter"]
            self.assertTrue(report["enabled"])
            self.assertGreater(report["global"]["downweighted"], 0)
            self.assertGreater(report["sift"]["downweighted"], 0)
            self.assertLess(edge["stage2_residual_weights"][-1], edge["residual_weights"][-1])
            reduced = result.cameras[91000]["observation_weights"]
            self.assertLess(reduced[5], 1.)
            self.assertNotIn("observation_weights", frames[0])
            np.testing.assert_array_equal(match["residual_weights"], prior)
            with ZipFile(Path(folder) / "calibration_viz.zip") as archive:
                snapshot = json.loads(archive.read("observations.json"))
            exported, = snapshot["matches"]
            np.testing.assert_array_equal(exported["residual_weights"], edge["stage2_residual_weights"])
            np.testing.assert_array_equal(exported["input_residual_weights"], edge["residual_weights"])
            np.testing.assert_array_equal(snapshot["frames"][0]["global"]["observation_weights"], reduced)
            self.assertEqual(snapshot["post_stage1_filter"], report)

        replay = calibrate_keyframes(frames, matches=result.matches, **args)
        np.testing.assert_array_equal(replay.matches[0]["stage2_residual_weights"], edge["stage2_residual_weights"])
        np.testing.assert_allclose(replay.tripod_params, result.tripod_params)
        original = calibrate_keyframes(frames, matches=result.matches, post_stage1_filter=False, **args)
        self.assertFalse(original.stage2["post_stage1_filter"]["enabled"])
        np.testing.assert_array_equal(original.matches[0]["stage2_residual_weights"], edge["residual_weights"])
        np.testing.assert_array_equal(original.cameras[91000]["observation_weights"], np.ones(len(reduced)))

    def test_export_replays_exact_solver_observations_without_source_files(self):
        from viz_compare_frames import main as render

        frames, tripod, match = make_inputs()
        frames[0]["image_bgr"][12:15, 24:31] = [17, 104, 223]
        for key in ("kpidx", "gbpts_3d", "gbpts_2d"):
            frames[1][key] = frames[1][key][:0]
        # A reviewed pixel distinguishes solver input from the detector's raw global prediction.
        i = list(frames[0]["kpidx"]).index(1)
        corner = dict(frame=91000, key_id=1, target=frames[0]["gbpts_3d"][i],
                      paint=frames[0]["gbpts_2d"][i] + [.25, -.125])
        line = np.array([[0., -34., 0.], [0., 34., 0.]])
        xyz = np.array([[0., -5., 0.], [0., 0., 0.], [0., 5., 0.]])
        pixels = project(xyz, frames[0]["K"], frames[0]["w2c"], frames[0]["dist_coeffs"])
        marks = {"Middle line": {"2d_pts": pixels, "3d_line": line}}
        from joinestimate import PITCH_GEOMETRY_VERSION, ResultPitch
        from joinestimate.geometry.pitch_result import NOMINAL_CIRCLES
        truth = ResultPitch(68., 105., PITCH_GEOMETRY_VERSION, penalty_arc_center_offsets_m=(.32, -.19))
        for name in ("Circle left", "Circle right"):
            center, radius = truth.circle(NOMINAL_CIRCLES[name])
            phases = np.linspace(*truth.arc_angles(NOMINAL_CIRCLES[name]), 5)[1:-1]
            world = center + radius * np.column_stack((np.cos(phases), np.sin(phases), np.zeros(len(phases))))
            measured = project(world, frames[0]["K"], frames[0]["w2c"], frames[0]["dist_coeffs"])
            marks[name] = {"2d_pts": measured, "3d_circle": NOMINAL_CIRCLES[name]}
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "capture"
            with patch("calibration_api.measure_frames", return_value=[(marks, {}, {}), ({}, {}, {})]):
                result = calibrate_keyframes(frames, matches=[match], tripod_init=tripod,
                                             distort_init=[[0.]], detection_workers=1,
                                             reviewed_corners=[corner], export_dir=folder)
            archive_path = folder / "calibration_viz.zip"
            with ZipFile(archive_path) as capture:
                obs = json.loads(capture.read("observations.json"))
                self.assertEqual(ResultPitch.read(obs["final_model"]), result.pitch)
                self.assertEqual(ResultPitch.read(obs["initial_model"]).penalty_arc_center_offsets_m, (0., 0.))
                self.assertEqual(result.stage2["penalty_arc_center_offsets_active"], [True, True])
                self.assertGreater(max(abs(x) for x in result.penalty_arc_center_offsets_m), .05)
                stored, other = obs["frames"]
                self.assertEqual([stored["frame_id"], other["frame_id"]], [91000, 71])
                np.testing.assert_array_equal(stored["global"]["pts2d"][i], corner["paint"])
                self.assertAlmostEqual(stored["global"]["observation_weights"][i], np.sqrt(2.))
                np.testing.assert_array_equal(stored["marks"]["Middle line"]["2d_pts"], pixels)
                for name in ("Circle left", "Circle right"):
                    np.testing.assert_array_equal(stored["marks"][name]["2d_pts"], marks[name]["2d_pts"])
                    np.testing.assert_array_equal(result.cameras[91000]["line_samples"][name], marks[name]["2d_pts"])
                np.testing.assert_array_equal(stored["gbpts_3d"], result.cameras[91000]["gbpts_3d"])
                saved_match, = obs["matches"]
                for key in ("frame_id_i", "frame_id_j", "pts_cur", "pts_nb", "residual_weights"):
                    np.testing.assert_array_equal(saved_match[key], result.matches[0][key])
                for frame, saved in zip(frames, obs["frames"]):
                    fid = frame["frame_id"]
                    image = cv2.imdecode(np.frombuffer(capture.read(f"frames/{fid:05d}.png"), np.uint8),
                                         cv2.IMREAD_COLOR)
                    np.testing.assert_array_equal(image, frame["image_bgr"])
                    for key in ("K", "w2c", "dist_coeffs"):
                        np.testing.assert_array_equal(saved["initial"][key], frame[key])
                        np.testing.assert_array_equal(saved["refined"][key], result.cameras[fid][key])

            relocated = Path(directory) / "moved"
            folder.rename(relocated)
            gallery = Path(directory) / "review"
            args = ["viz_compare_frames.py", "--export_dir", str(relocated), "--out_dir", str(gallery)]
            with patch.object(sys, "argv", args), patch("viz_compare_frames.SoccerLSD",
                                                       side_effect=AssertionError("re-detected lines")):
                render()
            rows = json.loads((gallery / "frames.json").read_text(encoding="utf-8"))["frames"]
            self.assertEqual([row["frame_id"] for row in rows], [71, 91000])
            self.assertEqual(rows[0]["global_count"], 0)
            self.assertIsNone(rows[0]["after_px"])
            self.assertEqual(rows[1]["markings"], {"Middle line": 3, "Circle left": 3, "Circle right": 3})
            self.assertEqual(rows[1]["arc"], 6)
            np.testing.assert_array_equal(rows[1]["penalty_arc_center_offsets_m"], result.penalty_arc_center_offsets_m)
            self.assertEqual(rows[1]["straight"], 3)
            self.assertEqual(rows[1]["sift_observations"], 12)
            self.assertTrue((gallery / "sift_pairs.html").is_file())
            for row in rows:
                self.assertTrue((gallery / row["distorted"]).is_file())
                self.assertTrue((gallery / row["undistorted"]).is_file())
            with (gallery / "line_observations.csv").open(encoding="utf-8-sig", newline="") as stream:
                records = list(csv.DictReader(stream))
            for name, mark in marks.items():
                observed = [[float(row["x_distorted_px"]), float(row["y_distorted_px"])]
                            for row in records if row["marking"] == name]
                np.testing.assert_array_equal(observed, mark["2d_pts"])

    def test_direct_visualization_with_and_without_retained_export(self):
        frames, tripod, match = make_inputs()
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for keep_archive in (False, True):
                with self.subTest(keep_archive=keep_archive):
                    gallery = root / str(keep_archive)
                    result = calibrate_keyframes(
                        frames, tripod_init=tripod, matches=[match], distort_init=[[0.]],
                        detection_workers=1, visualization_dir=gallery,
                        export_dir=root if keep_archive else None,
                    )
                    self.assertTrue((gallery / "index.html").is_file())
                    self.assertTrue((gallery / "sift_pairs.html").is_file())
                    self.assertEqual((root / "calibration_viz.zip").exists(), keep_archive)
                    self.assertGreater(result.timing["visualization_seconds"], 0)
                    rows = json.loads((gallery / "frames.json").read_text(encoding="utf-8"))["frames"]
                    self.assertEqual({r["frame_id"] for r in rows}, set(result.cameras))

    def test_failed_export_preserves_previous_bundle_and_unrelated_files(self):
        frames, tripod, match = make_inputs()
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            archive = folder / "calibration_viz.zip"
            archive.write_bytes(b"previous complete export")
            note = folder / "user.txt"
            note.write_bytes(b"keep")
            with patch("cv2.imencode", side_effect=OSError("encoder unavailable")), self.assertRaises(OSError):
                calibrate_keyframes(frames, matches=[match], tripod_init=tripod, distort_init=[[0.]],
                                    detection_workers=1, export_dir=folder)
            self.assertEqual(sorted(folder.iterdir()), sorted([archive, note]))
            self.assertEqual(archive.read_bytes(), b"previous complete export")
            self.assertEqual(note.read_bytes(), b"keep")
            calibrate_keyframes(frames, matches=[match], tripod_init=tripod, distort_init=[[0.]],
                                detection_workers=1, export_dir=folder)
            with ZipFile(archive) as completed:
                self.assertIsNone(completed.testzip())
                self.assertIn("observations.json", completed.namelist())
            self.assertEqual(note.read_bytes(), b"keep")
