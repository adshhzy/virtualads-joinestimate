import unittest

import numpy as np
import torch

from joinestimate.video_sampling.features import ReferenceMatcher


class _Extractor:
    def __init__(self, features):
        self.features = features

    def extract(self, image, **options):
        return {name: torch.as_tensor(value, device=image.device)[None] for name, value in self.features.items()
                if name != "local_features_mask"}


class _Matcher:
    def __call__(self, data):
        first, second = [data[name]["descriptors"][0].argmax(1) for name in ("image0", "image1")]
        pairs = torch.nonzero(first[:, None] == second[None])
        return dict(matches=[pairs], scores=[torch.ones(len(pairs), device=first.device)])


def fixture():
    x, y = np.meshgrid(np.arange(10., 71., 15.), np.arange(10., 51., 13.))
    xy = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
    features = dict(keypoints=xy, descriptors=np.eye(128, dtype=np.float32)[:len(xy)],
                    scales=np.ones(len(xy), np.float32), oris=np.zeros(len(xy), np.float32),
                    image_size=np.array([80., 60.], np.float32), local_features_mask=np.zeros(len(xy), bool))
    camera = np.eye(4)
    camera[2, 3] = 10.
    image = np.tile(np.array([50, 140, 75], np.uint8), (60, 80, 1))
    frame = dict(index=7, image_bgr=image, loc_feats=features,
                 K=np.array([[80., 0., 40.], [0., 80., 30.], [0., 0., 1.]]),
                 w2c=camera, dist_coeffs=np.zeros(1))
    return frame, features


class VideoFeatureTests(unittest.TestCase):
    def matcher(self, frame, features):
        return ReferenceMatcher([frame], device="cpu", min_matches=4, max_matches=40,
                                extractor=_Extractor(features), matcher=_Matcher())

    def test_cached_periphery_is_retained_and_both_masks_are_applied(self):
        frame, features = fixture()
        first, second, third = features["keypoints"][:3].astype(int)
        frame["bbox"] = [*first, *first]
        frame["sift_mask"] = np.zeros((60, 80), bool)
        frame["sift_mask"][second[1], second[0]] = True
        matcher = self.matcher(frame, features)
        blocked = np.zeros((60, 80), bool)
        blocked[third[1], third[0]] = True
        obs, fresh, audit = matcher.match(frame["image_bgr"], blocked, 9)
        self.assertEqual(audit["retrieved"][0]["ref_id"], 7)
        self.assertEqual(len(fresh["keypoints"]), len(features["keypoints"])-1)
        self.assertTrue(obs)
        for ignored in (first, second, third):
            self.assertFalse(np.any(np.all(obs[0]["query_xy"] == ignored, axis=1)))
            self.assertFalse(np.any(np.all(obs[0]["reference_xy"] == ignored, axis=1)))
        self.assertEqual(obs[0]["root_reference_ids"], (7,))
        self.assertFalse(features["local_features_mask"].any())

    def test_appended_reference_keeps_warmup_lineage_and_updates_retrieval(self):
        frame, features = fixture()
        matcher = self.matcher(frame, features)
        observations, fresh, _ = matcher.match(frame["image_bgr"], None, 9)
        appended = dict(frame, index=9, loc_feats=fresh)
        with self.assertRaisesRegex(ValueError, "valid links"):
            matcher.add_reference(appended, [])
        matcher.add_reference(appended, observations)
        self.assertEqual(matcher.references[9]["root_reference_ids"], (7,))
        self.assertEqual(matcher.reference_links[9][0]["ref_id"], 7)
        self.assertEqual(matcher.retrieve(fresh, query_id=7)[0]["ref_id"], 9)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            matcher.add_reference(appended, observations)

    def test_fully_blocked_query_has_no_matches(self):
        frame, features = fixture()
        matcher = self.matcher(frame, features)
        obs, fresh, audit = matcher.match(frame["image_bgr"], np.ones((60, 80), bool), 9)
        self.assertEqual(obs, [])
        self.assertEqual(fresh["descriptors"].shape, (0, 128))
        self.assertEqual(audit["retrieved"], [])

    def test_reference_features_outside_physical_pitch_are_excluded(self):
        frame, features = fixture()
        frame["w2c"][0, 3] = 200.
        matcher = self.matcher(frame, features)
        self.assertEqual(matcher.references[7]["features"]["keypoints"].shape[1], 0)
        self.assertEqual(matcher.retrieve(features), [])

    def test_explicit_reextraction_keeps_original_cache_intact(self):
        frame, features = fixture()
        new_features = dict(features, keypoints=features["keypoints"]+1.)
        matcher = ReferenceMatcher([frame], device="cpu", min_matches=4, max_matches=40,
                                   reference_mode="reextract", extractor=_Extractor(new_features), matcher=_Matcher())
        np.testing.assert_array_equal(matcher.references[7]["features"]["keypoints"][0].numpy(),
                                      new_features["keypoints"])
        self.assertIs(frame["loc_feats"], features)
        np.testing.assert_array_equal(frame["loc_feats"]["keypoints"], new_features["keypoints"]-1.)
        self.assertEqual(matcher.references[7]["reference_mode"], "reextract")

    def test_feature_budget_is_applied_after_exclusion(self):
        frame, features = fixture()
        features["keypoint_scores"] = np.arange(len(features["keypoints"]), dtype=np.float32)
        matcher = ReferenceMatcher([frame], device="cpu", min_matches=4, max_matches=40,
                                   max_keypoints=8, reference_mode="reextract",
                                   extractor=_Extractor(features), matcher=_Matcher())
        blocked = np.zeros((60, 80), bool)
        for x, y in features["keypoints"][-8:].astype(int):
            blocked[y, x] = True
        _, fresh, audit = matcher.match(frame["image_bgr"], blocked, 9)
        self.assertEqual(audit["detected_count"], len(features["keypoints"]))
        self.assertEqual(audit["eligible_count"], len(features["keypoints"])-8)
        self.assertEqual(len(fresh["keypoints"]), 8)
        xy = fresh["keypoints"].astype(int)
        self.assertFalse(blocked[xy[:, 1], xy[:, 0]].any())

    def test_reextraction_accepts_references_without_cached_features(self):
        frame, features = fixture()
        frame.pop("loc_feats")
        matcher = ReferenceMatcher([frame], device="cpu", min_matches=4, max_matches=40,
                                   reference_mode="reextract", extractor=_Extractor(features), matcher=_Matcher())
        self.assertEqual(matcher.references[7]["features"]["keypoints"].shape[1], len(features["keypoints"]))
        self.assertIsNone(matcher.references[7]["cached_eligible_count"])


if __name__ == "__main__":
    unittest.main()
