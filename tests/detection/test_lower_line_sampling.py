import unittest

import numpy as np
from joinestimate.detection.lower_line_sampling import TOUCHLINE, measured_lower_line


class LowerLineSamplingTests(unittest.TestCase):
    def measure(self, continuous, parallel, mask=None, boxes=None):
        image = np.full((240,760,3), [32,147,43], dtype=np.uint8)
        segments = []
        for y, parts in ((120,continuous),(155,parallel)):
            for left,right in parts:
                image[y-2:y+3, left:right+1] = [210,212,197]
                segments.extend([[left,y-2,right,y-2],[left,y+2,right,y+2]])
        x = np.linspace(3,756,1500)
        prior = np.column_stack((x,np.full_like(x,120)))
        return measured_lower_line(image, np.asarray(segments), prior, boxes, mask, TOUCHLINE,
                                   half_width=80, density=.005, minimum=5, maximum=12)

    solid = [(30,330),(405,732)]
    dashes = [(x,x+38) for x in range(45,715,95)]

    def test_continuous_white_border_wins_over_parallel_dashes(self):
        m = self.measure(self.solid, self.dashes)
        self.assertIsNotNone(m)
        np.testing.assert_allclose(m["2d_pts"][:,1],120.,atol=.25)
        self.assertEqual(m["2d_pts"].dtype, np.float64)
        self.assertTrue(np.all(m["independent_span_px"]>0))
        self.assertTrue(np.all((m["paint_sigma_px"]>=.65)&(m["paint_sigma_px"]<=2.5)))
        self.assertFalse(np.any((m["2d_pts"][:,0] > 330) & (m["2d_pts"][:,0] < 405)))

    def test_dashes_alone_and_equal_competing_continuous_lines_are_ambiguous(self):
        self.assertIsNone(self.measure([], self.dashes))
        self.assertIsNone(self.measure(self.solid, self.solid))

    def test_native_mask_and_player_boxes_exclude_points(self):
        mask=np.zeros((240,760),np.uint8)
        mask[:,400:]=255
        result = self.measure(self.solid, [], mask, [[690,0,759,239]])
        self.assertIsNotNone(result)
        self.assertTrue(np.all((result["2d_pts"][:,0] > 400)&(result["2d_pts"][:,0]<690)))
        self.assertIsNone(self.measure(self.solid, [], np.zeros_like(mask)))


if __name__ == "__main__":
    unittest.main()
