from dataclasses import replace
import unittest

import numpy as np

from joinestimate.utils import parse_params, project, unproject
from joinestimate.video_sampling.ptz import PTZFitConfig, fit_candidate_ptz


class CandidatePTZTests(unittest.TestCase):
    def setUp(self):
        self.resolution = (1080,1920)
        self.tripod = np.array([.12,88.,-18.8,-.04])
        self.lens = np.array([[.3,-.45]])

    def scene(self, fovy=.2, outliers=False):
        truth = np.array([fovy,.06,1.37])
        camera = parse_params(self.resolution, truth, self.tripod, self.lens)
        x,y = np.meshgrid(np.linspace(280.,1640.,11),np.linspace(180.,900.,8))
        pixels = np.column_stack((x.ravel(),y.ravel()))
        points,_ = unproject(pixels,*camera,grounding=False)
        rng=np.random.default_rng(71)
        rows=[]
        for fid,pan in ((41,.035),(731,.085)):
            reference = parse_params(self.resolution,[fovy*1.15,pan,1.37],self.tripod,self.lens)
            xy = project(points,*reference)
            target = pixels.copy()
            if outliers:
                target += rng.normal(0,.2,target.shape)
                target[:12] = rng.uniform([20.,20.],[1900.,1060.],(12,2))
            rows.append(dict(ref_id=fid,reference_xy=xy,query_xy=target,scores=np.ones(len(xy)),
                             K=reference[0],w2c=reference[1],dist_coeffs=reference[2]))
        return truth,rows

    def test_recovers_fixed_shared_ptz_with_false_matches(self):
        truth,rows=self.scene(outliers=True)
        saved_tripod,saved_lens=self.tripod.copy(),self.lens.copy()
        result=fit_candidate_ptz(self.resolution,rows,self.tripod,self.lens,[[.25,.01,1.4]])
        self.assertIsNotNone(result)
        self.assertTrue(result.accepted,result.quality)
        np.testing.assert_allclose(result.camera_params,truth,rtol=0,atol=8e-5)
        np.testing.assert_array_equal(self.tripod,saved_tripod)
        np.testing.assert_array_equal(self.lens,saved_lens)
        self.assertLess(result.quality['holdout_median_px'],.5)
        self.assertTrue(all(len(row['query_xy'])>=10 for row in result.matches))
        for row in result.matches:
            self.assertTrue(np.all(row['symmetric_error_px']<=6))
        np.testing.assert_allclose(np.linalg.inv(result.w2c)[:3,3],self.tripod[:3],atol=1e-12)

    def test_wide_fov_is_supported_with_a_narrow_initial_seed(self):
        truth,rows=self.scene(fovy=np.deg2rad(42.))
        result=fit_candidate_ptz(self.resolution,rows,self.tripod,self.lens,[[.2,.01,1.4]])
        self.assertIsNotNone(result)
        self.assertTrue(result.accepted,result.quality)
        np.testing.assert_allclose(result.camera_params,truth,rtol=0,atol=2e-5)
        self.assertAlmostEqual(result.quality['fov_deg'],42.,places=3)

    def test_narrow_patch_is_rejected_even_with_many_perfect_matches(self):
        truth,rows=self.scene()
        for row in rows:
            chosen=(row['query_xy'][:,0]<650)&(row['query_xy'][:,1]<600)
            for key in ('query_xy','reference_xy','scores'):
                row[key]=row[key][chosen]
        result=fit_candidate_ptz(self.resolution,rows,self.tripod,self.lens,[truth])
        if result is not None:
            self.assertFalse(result.accepted,result.quality)
            self.assertIn('limited_spatial_support',result.quality['rejection_reasons'])

    def test_empty_matches_do_not_produce_a_camera(self):
        self.assertIsNone(fit_candidate_ptz(self.resolution,[],self.tripod,self.lens,[[.2,0.,1.4]]))

    def test_reports_unique_holdout_tracks_separately_from_reference_rows(self):
        truth,rows=self.scene()
        result=fit_candidate_ptz(self.resolution,rows,self.tripod,self.lens,[truth])
        self.assertTrue(result.accepted,result.quality)
        self.assertGreater(result.quality['unique_holdout_count'],0)
        self.assertEqual(result.quality['holdout_count'],2*result.quality['unique_holdout_count'])

    def test_nonfinite_feature_rows_are_removed(self):
        truth,rows=self.scene()
        rows[0]['query_xy'][0]=np.nan
        rows[0]['reference_xy'][1]=np.inf
        rows[0]['scores'][2]=np.nan
        result=fit_candidate_ptz(self.resolution,rows,self.tripod,self.lens,[truth])
        self.assertTrue(result.accepted,result.quality)
        np.testing.assert_allclose(result.camera_params,truth,atol=2e-6)
        self.assertTrue(all(np.isfinite(row['query_xy']).all() and np.isfinite(row['reference_xy']).all()
                            and np.isfinite(row['scores']).all() for row in result.matches))

    def test_empty_seed_list_uses_geometric_initialization(self):
        truth,rows=self.scene()
        result=fit_candidate_ptz(self.resolution,rows,self.tripod,self.lens,[])
        self.assertTrue(result.accepted,result.quality)
        np.testing.assert_allclose(result.camera_params,truth,atol=2e-6)

    def test_invalid_reference_camera_reports_value_error(self):
        for field,value in (('K',np.eye(4)),('K',np.zeros((3,3))),
                            ('w2c',np.full((4,4),np.nan)),('w2c',np.zeros((4,4))),
                            ('dist_coeffs',np.array([np.inf])),('dist_coeffs',np.ones((2,2))),
                            ('dist_coeffs',np.zeros(6))):
            with self.subTest(field=field,shape=value.shape):
                truth,rows=self.scene()
                rows[0][field]=value
                with self.assertRaises(ValueError):
                    fit_candidate_ptz(self.resolution,rows,self.tripod,self.lens,[truth])

    def test_malformed_correspondence_shapes_report_value_error(self):
        for field,value in (('query_xy',np.ones(4)),('reference_xy',np.ones((4,3))),
                            ('scores',np.ones((88,1))),('scores',np.ones(3))):
            with self.subTest(field=field):
                truth,rows=self.scene()
                rows[0][field]=value
                with self.assertRaises(ValueError):
                    fit_candidate_ptz(self.resolution,rows,self.tripod,self.lens,[truth])

    def test_invalid_shared_inputs_seeds_and_dimensions_report_value_error(self):
        truth,rows=self.scene()
        base=dict(resolution=self.resolution,observations=rows,tripod_params=self.tripod,
                  distort_params=self.lens,seeds=[truth])
        invalid=(('resolution',[1080.5,1920]),('resolution',[1080,np.inf]),
                 ('resolution',[True,True]),('resolution',[1080]),
                 ('tripod_params',[0,0,np.nan,0]),('tripod_params',[0,0,0]),
                 ('distort_params',np.empty((1,0))),('distort_params',np.zeros((6,2))),
                 ('distort_params',np.array([[np.inf,0]])),('seeds',[[np.nan,0,1]]),
                 ('seeds',[[1,2]]))
        for field,value in invalid:
            with self.subTest(field=field,value=str(value)):
                with self.assertRaises(ValueError):
                    fit_candidate_ptz(**dict(base,**{field:value}))

    def test_invalid_configuration_reports_value_error(self):
        for field,value in (('max_starts',0),('min_per_reference',3),('inlier_px',np.nan),
                            ('min_inlier_fraction',2.),('min_fov_deg',70.),('min_cells',49)):
            with self.subTest(field=field):
                config=replace(PTZFitConfig(),**{field:value})
                with self.assertRaises(ValueError):
                    fit_candidate_ptz(self.resolution,[],self.tripod,self.lens,[],config=config)


if __name__=='__main__':
    unittest.main()
