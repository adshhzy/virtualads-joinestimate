import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from joinestimate.matching.sift_occlusions import clean_match_records, frame_occlusions, resolve_mask_dir, valid_points


class SiftOcclusionsTest(unittest.TestCase):
    def test_reject_either_endpoint_before_min_matches_and_keep_weights_aligned(self):
        frames = [
            dict(index=1, width=100, height=80, bboxes=[[40,35,45,40]]),
            dict(index=2, width=100, height=80, bboxes=[]),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            extra = np.zeros((80,100),np.uint8)
            extra[52,66] = 255
            cv2.imwrite(str(Path(tmp)/"00002.png"),extra)
            masks = frame_occlusions(frames,tmp)
            pts = np.array([[10,40],[33,40],[12,40],[11,40],[10,40]],float)
            mates = np.array([[20,40],[25,40],[65.9,52],[30,79],[35,40]],float)
            rec = dict(frame_id_i=1,frame_id_j=2,num_matches=5,pts_cur=pts,pts_nb=mates,
                       scores=np.arange(5),residual_weights=np.arange(1,6)/5,
                       native_i=np.ones(5,bool),native_j=np.arange(5)%2==0,
                       symmetric_error_px=np.arange(5)*.2)
            out, = clean_match_records([rec],masks,min_matches=2)
            self.assertEqual(out["num_matches"],2)
            for k in ("pts_cur","pts_nb","scores","residual_weights","native_i","native_j","symmetric_error_px"):
                np.testing.assert_array_equal(out[k],np.asarray(rec[k])[[0,4]])
            self.assertEqual(clean_match_records([rec],masks,min_matches=3),[])
            # A graph used in a past fit must remain reproducible.
            self.assertEqual(rec["num_matches"],5)

    def test_native_coordinates_and_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            warmup=root/"warmup_frames_dir"
            warmup.mkdir()
            self.assertIsNone(resolve_mask_dir(warmup))
            folder=root/"sift_broadcast_masks"
            folder.mkdir()
            self.assertEqual(resolve_mask_dir(warmup),folder)
            with self.assertRaises(FileNotFoundError):
                resolve_mask_dir(warmup,root/"missing")
            np.testing.assert_array_equal(valid_points(
                np.array([[-.1,5],[1,np.nan],[1,5],[9.9,3]]),np.zeros((10,10),bool)),[False,False,True,True])
            cv2.imwrite(str(folder/"00001.png"),np.zeros((12,18),np.uint8))
            with self.assertRaises(ValueError):
                frame_occlusions([{"index":1,"width":100,"height":80}],folder)

    def test_bbox_compatibility_uses_npy_boxes_without_supplemental_files(self):
        f=dict(index=7,width=100,height=80)
        a=frame_occlusions([dict(f,bboxes=[[42,33,44,35]])])[7]
        b=frame_occlusions([dict(f,bbox=[42,33,44,35])])[7]
        np.testing.assert_array_equal(a,b)
        self.assertTrue(a[33,42])
        self.assertFalse(a[47,52])

    def test_reviewed_ticker_only_masks_frames_where_visible(self):
        frames=[dict(index=i,width=100,height=80,bboxes=[[40,40,44,44]]) for i in (1,2)]
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            for i in (1,2):
                image=np.zeros((80,100),np.uint8)
                if i==2:
                    image[73:]=255
                cv2.imwrite(str(folder/f"{i:05d}.png"),image)
            manifest={"ticker_review_complete":True,"frames":[{"frame_id":i} for i in (1,2)]}
            (folder/"manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
            masks=frame_occlusions(frames,folder)
            self.assertFalse(masks[1][77,50])
            self.assertTrue(masks[2][77,50])
            for m in masks.values():
                self.assertTrue(m[40,40])
