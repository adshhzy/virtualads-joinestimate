import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from joinestimate.detection.parallel_paint_detection import measure_frames, validate_workers
from soccer_lsd import SoccerLSD, project


class ParallelPaintTests(unittest.TestCase):
    def test_spawn_preserves_order_and_all_frame_measurements(self):
        K = np.array([[550., 0., 320.], [0., 550., 200.], [0., 0., 1.]])
        pose = np.eye(4)
        pose[2, 3] = 90.
        detector = SoccerLSD(lower_sampling="coherent")
        frame = np.full((400, 640, 3), [40, 130, 30], np.uint8)
        for key in ("Side line bottom", "Middle line", "Big rect. left main", "Big rect. right main"):
            coords = np.rint(project(detector.lines_dict_3d[key], K, pose)).astype(int)
            cv2.line(frame, tuple(coords[0]), tuple(coords[1]), (240,240,240), 4)
        with tempfile.TemporaryDirectory() as folder:
            jobs = []
            for fid, boxes in ((57, None), (11, [[308., 90., 330., 155.]]), (32, None)):
                self.assertTrue(cv2.imwrite(str(Path(folder)/f"{fid:05d}.png"),frame))
                jobs.append((fid,K,pose,np.zeros(1),boxes))
            args = (jobs,folder,{"lower_sampling":"coherent"},68.,105.)
            serial = list(measure_frames(*args,workers=1))
            parallel = list(measure_frames(*args,workers=2))
        self.assertEqual([a["frame_id"] for _,a,_ in parallel],[57,11,32])
        self.assertTrue(any(marks for marks,_,_ in serial))
        for (old,left,_), (new,right,info) in zip(serial,parallel,strict=True):
            self.assertEqual(left["counts"],right["counts"])
            self.assertEqual(info["opencv_threads"],1)
            self.assertEqual(old.keys(),new.keys())
            for k in old:
                self.assertEqual(old[k].keys(),new[k].keys())
                for key,value in old[k].items():
                    if key=="3d_circle":
                        for a,b in zip(value,new[k][key],strict=True):
                            np.testing.assert_array_equal(a,b)
                    else:
                        np.testing.assert_array_equal(value,new[k][key])

    def test_worker_failure_reaches_parent(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                list(measure_frames([(81,np.eye(3),np.eye(4),np.zeros(1),None)],
                                    folder,{},68.,105.,workers=2))

    def test_inconsistent_resource_requests(self):
        for workers,cpus in ((3,None),(True,None),(2,[0]),(2,[2,2]),(2,[5,-1])):
            with self.assertRaises(ValueError):
                validate_workers(workers,cpus)
