import hashlib
import subprocess
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from joinestimate.solver.calibration_cache import input_fingerprint
from joinestimate.sources import TWO_STAGE_SOURCES, freeze_sources
from analysis.run_shared_width import prepare


class SiftReplayTests(unittest.TestCase):
    def test_two_stage_snapshot_can_import_without_the_checkout(self):
        project = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as temporary:
            snapshot = Path(temporary)
            hashes = freeze_sources(project, snapshot, TWO_STAGE_SOURCES)
            self.assertEqual(set(hashes), set(TWO_STAGE_SOURCES))
            subprocess.run(
                [sys.executable, "-I", "-B", "-c",
                 "import sys; sys.path.insert(0, sys.argv[1]); "
                 "from analysis.run_two_stage import fit, measure_frames; "
                 "from joinestimate.solver.partial_numeric_jacobian import PartialNumericJacobian",
                 str(snapshot)],
                cwd=snapshot, check=True, capture_output=True, text=True,
            )

    def test_v4_cache_and_replacement_filter_both_endpoints_before_edge_threshold(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            warmup = root / "warmup_frames_dir"
            warmup.mkdir()
            masks = root / "sift_broadcast_masks"
            masks.mkdir()
            ids = list(range(699, 647, -1))
            K = np.array([[80., 0., 80.], [0., 80., 45.], [0., 0., 1.]])
            for i, fid in enumerate(ids):
                # The source indices, filenames and solver positions differ.
                np.save(warmup / f"{i:05d}.npy", dict(index=fid, K=K,
                        bboxes=[[97., 49., 102., 55.]] if i == 0 else []))
            extra = np.zeros((90, 160), np.uint8)
            extra[43, 62] = 255
            self.assertTrue(cv2.imwrite(str(masks / f"{ids[1]:05d}.png"), extra))
            p = np.array([[70., 46.], [100., 50.], [80., 60.], [65., 40.]])
            q = np.array([[72., 48.], [64., 54.], [62., 43.], [70., 44.]])
            weights = np.array([.3, .5, .7, .9])
            # First edge loses its middle rows, the reverse edge is now too
            # short, and an existing one-row prepared edge is unaffected.
            graph = {(0, 1): (p, q), (1, 0): (q[:2], p[:2]), (3, 2): (p[:1], q[:1])}
            source = dict(frame_ids=ids, estimate_kwargs=dict(loc_matching_dict=graph,
                          paired_lines_lst=[{} for _ in ids], gb_matching_dict=dict(pts2d=[[] for _ in ids])),
                          loc_residual_weights={(0, 1): weights, (1, 0): weights[:2], (3, 2): weights[:1]})
            cache = root / "cache.npy"
            np.save(cache, source)
            before = cache.read_bytes()
            args = Namespace(cache=cache, match_result=None, condition="prepared", min_matches=2,
                             width_mode="fixed", width_m=68., near_weight="base", max_nfev=1)
            saved, meta = prepare(args)
            clean = saved["estimate_kwargs"]["loc_matching_dict"]
            self.assertEqual(set(clean), {(0, 1), (3, 2)})
            np.testing.assert_array_equal(clean[0, 1], (p[[0, 3]], q[[0, 3]]))
            self.assertEqual(saved["loc_residual_weights"].keys(), clean.keys())
            np.testing.assert_array_equal(saved["loc_residual_weights"][0, 1], [.3, .9])
            self.assertEqual(meta["observations"]["sift_matches"], 3)
            self.assertEqual(Path(meta["sift_mask_dir"]), masks)
            self.assertEqual(before, cache.read_bytes())
            self.assertEqual(saved["pitch_width_options"]["length_mode"], "fixed")
            self.assertEqual(saved["pitch_width_options"]["length_m"], 105.)

            replacement = root / "matches.npy"
            np.save(replacement, [dict(frame_id_i=ids[i], frame_id_j=ids[j],
                    pts_cur=a, pts_nb=b, num_matches=len(a), residual_weights=weights[:len(a)])
                    for (i, j), (a, b) in graph.items()])
            args.match_result = replacement
            replaced, meta = prepare(args)
            self.assertEqual(set(replaced["estimate_kwargs"]["loc_matching_dict"]), {(0, 1)})
            np.testing.assert_array_equal(replaced["loc_residual_weights"][0, 1], [.3, .9])
            self.assertEqual(meta["observations"]["sift_matches"], 2)
            self.assertEqual(before, cache.read_bytes())

            # A cache prepared from a joint L / fixed W run carries its fit settings forward.
            options = dict(mode="fixed", width_m=64., length_mode="joint", length_m=99.,
                           near_weight="high", max_nfev=83)
            np.save(cache, dict(source, pitch_width_options=options))
            replay_args = Namespace(cache=cache, match_result=None, condition="prepared", min_matches=2)
            replay, _ = prepare(replay_args)
            self.assertEqual(replay["pitch_width_options"], options)
            replay_args.length_mode = "fixed"
            replay_args.length_m = 85.
            replay, _ = prepare(replay_args)
            self.assertEqual(replay["pitch_width_options"], dict(options, length_mode="fixed", length_m=85.))
            replay_args.length_mode = "joint"
            with self.assertRaisesRegex(ValueError, "joint length"):
                prepare(replay_args)

    def test_old_snapshot_fingerprint_ignores_new_mask_input(self):
        with TemporaryDirectory() as temporary:
            data = Path(temporary)
            source = data / "snapshot"
            source.mkdir()
            (source / "joint_refine_estimate.py").write_bytes(b"historical source")
            expected = hashlib.sha256(b"joinestimate/joint_refine_estimate.py\0" +
                                      hashlib.sha256(b"historical source").digest()).hexdigest()
            self.assertEqual(input_fingerprint(data, source), expected)
            masks = data / "sift_broadcast_masks"
            masks.mkdir()
            (masks / "00001.png").write_bytes(b"mask file")
            self.assertEqual(input_fingerprint(data, source), expected)
            (source / "sift_occlusions.py").write_bytes(b"new source")
            updated = input_fingerprint(data, source)
            (masks / "00001.png").write_bytes(b"changed mask file")
            self.assertNotEqual(input_fingerprint(data, source), updated)


if __name__ == "__main__":
    unittest.main()
