import unittest

import cv2
import numpy as np

from joinestimate.solver.lower_line_residual import lower_normal_distance, paint_weights


class LowerLineResidualTests(unittest.TestCase):
    def test_signed_image_measurement_and_endpoint(self):
        K=np.array([[1800.,0,960],[0,1800,540],[0,0,1.]])
        W=np.eye(4)
        geometry=np.array([[-3.,1.8,15.],[6.,3.,24.]])
        lens=np.array([.7,.16,.012,-.008,.04])
        def project(t):
            xyz=geometry[:1]+np.atleast_1d(t)[:,None]*(geometry[1]-geometry[0])
            return cv2.projectPoints(xyz,np.zeros(3),np.zeros(3),K,lens)[0].reshape(-1,2)
        t=np.array([0.,.28,.65,1.])
        tangents=project(t+1e-5)-project(t-1e-5)
        tangents/=np.linalg.norm(tangents,axis=1)[:,None]
        normals=np.column_stack((-tangents[:,1],tangents[:,0]))
        expected=np.array([1.1,-6.2,3.5,-2.])
        xy=project(t)+normals*expected[:,None]
        # The residual accounts only for the normal component past a finite endpoint.
        xy[0]-=20*tangents[0]
        xy[-1]+=15*tangents[-1]
        np.testing.assert_allclose(lower_normal_distance(xy,geometry,K,W,lens),expected,atol=1e-6)

    def test_duplicating_same_support_does_not_double_information(self):
        def weights(sigmas, spans):
            return paint_weights(dict(paint_sigma_px=sigmas,independent_span_px=spans,**{"2d_pts":np.zeros((len(spans),2))}))
        a=weights([1.],[50.])
        b=weights([1.,1.],[25.,25.])
        self.assertAlmostEqual(float(a@a),float(b@b))
        self.assertLess(weights([2.],[50.])[0],a[0])
        self.assertEqual(weights([1.],[0.])[0],0.)


if __name__=="__main__":
    unittest.main()
