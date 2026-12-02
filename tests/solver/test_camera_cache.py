"""Regression checks for the camera cache scoped to one offline residual call."""
import copy
import unittest
from unittest.mock import patch

import numpy as np
import utils


class CameraCacheTests(unittest.TestCase):
    def setUp(self):
        self.camera = np.array([[.32, -.2, 1.8], [.35, .1, 1.75]])
        self.tripod = np.array([.2, 92.5, -18.9, -.035])
        self.lens = np.array([[.0001, -.001, .003, .02]])
        self.params = np.r_[self.camera.ravel(), self.tripod, self.lens.ravel()]
        self.parsed = [utils.parse_params([1080,1920], row, self.tripod, self.lens)
                       for row in self.camera]
        world = np.array([[0.,-20.,0.],[0.,10.,0.],[20.,20.,0.]])
        pixels = [utils.project(world,*camera)+[[1.,-2.],[-.5,1.],[2.,.5]]
                  for camera in self.parsed]
        source = np.array([[700.,600.],[1100.,650.]])
        target = utils.project(utils.unproject(source,*self.parsed[0])[0],*self.parsed[1])+[[1.,3.],[-2.,1.]]
        line = np.array([[-25.,20.16,0.],[25.,20.16,0.]])
        line_samples = np.array([[0.,20.18,0.],[8.,20.12,0.]])
        angle = np.array([2.2,2.5,2.8])
        circle_samples = np.column_stack((9.15*np.cos(angle),9.15*np.sin(angle),np.zeros(3)))
        marks = [{"Side line bottom": {"3d_line":line.copy(),"2d_pts":utils.project(line_samples,*camera)},
                  "Middle circle": {"3d_circle":(np.zeros(3),9.15),
                                    "2d_pts":utils.project(circle_samples,*camera)+[.4,-.3]}}
                 for camera in self.parsed]
        self.kw = dict(gb_matching_dict=dict(pts3d=[world.copy(),world.copy()],pts2d=pixels,
                                            kpidx=[np.array([1,28,51]),np.array([1,28,51])],
                                            observation_weights=[np.array([.8,.5,1.]),np.array([.8,.5,1.])]),
                       loc_matching_dict={(0,1):(source,target)},resolution=[1080,1920],
                       camera_params_init=self.camera,tripod_params_init=self.tripod,
                       distort_params_init=self.lens,paired_lines_lst=marks,
                       circle_residual="image_normal",line_points_total_weights=.25)

    def uncached_expected(self):
        # Independent residual assembly exercises global weighting, both SIFT
        # directions, straight markings, the middle circle, and roll penalty.
        pieces=[]
        gb=self.kw["gb_matching_dict"]
        for i,camera in enumerate(self.parsed):
            residual=(utils.project(gb["pts3d"][i],*camera)-gb["pts2d"][i])
            residual*=utils.loss_weights[gb["kpidx"][i]][:,None]
            residual*=gb["observation_weights"][i][:,None]
            pieces.append(residual.ravel())
        p,q=self.kw["loc_matching_dict"][0,1]
        pieces.append((utils.project(utils.unproject(p,*self.parsed[0])[0],*self.parsed[1])-q).ravel())
        pieces.append((utils.project(utils.unproject(q,*self.parsed[1])[0],*self.parsed[0])-p).ravel())
        for camera,marks in zip(self.parsed,self.kw["paired_lines_lst"]):
            line=marks["Side line bottom"]
            xyz=utils.unproject(line["2d_pts"],*camera,grounding=True)[0]
            pieces.append(utils.batch_point_line_distance_3d(*line["3d_line"],xyz)*2.)
            circle=marks["Middle circle"]
            pieces.append(utils.normal_pixel_distance(circle["2d_pts"],circle["3d_circle"],*camera))
        pieces.append(np.array([max(abs(self.tripod[3])-1.,0.)*10.]))
        return np.concatenate(pieces)

    def test_reuses_each_frame_across_global_sift_and_markings(self):
        with patch.object(utils,"parse_params",wraps=utils.parse_params) as parsed:
            actual=utils.loss_func_offline(self.params,**self.kw)
        self.assertEqual(parsed.call_count,2)
        np.testing.assert_array_equal(actual,self.uncached_expected())

    def test_next_call_rebuilds_cameras_for_changed_parameters(self):
        changed=self.params.copy()
        changed[1]+=.02
        changed[6]+=.1
        changed[-1]+=.001
        with patch.object(utils,"parse_params",wraps=utils.parse_params) as parsed:
            first=utils.loss_func_offline(self.params,**self.kw)
            second=utils.loss_func_offline(changed,**self.kw)
            restored=utils.loss_func_offline(self.params,**self.kw)
        self.assertEqual(parsed.call_count,6)
        self.assertFalse(np.array_equal(first,second))
        np.testing.assert_array_equal(restored,first)

    def test_leaves_parameters_and_all_observations_unchanged(self):
        original_params=self.params.copy()
        original=copy.deepcopy(self.kw)
        utils.loss_func_offline(self.params,**self.kw)
        np.testing.assert_array_equal(self.params,original_params)
        def same(left,right):
            if isinstance(left,dict):
                self.assertEqual(left.keys(),right.keys())
                for key in left:
                    same(left[key],right[key])
            elif isinstance(left,(list,tuple)):
                self.assertEqual(len(left),len(right))
                for a,b in zip(left,right):
                    same(a,b)
            else:
                np.testing.assert_array_equal(left,right)
        same(self.kw,original)


if __name__=="__main__":
    unittest.main()
