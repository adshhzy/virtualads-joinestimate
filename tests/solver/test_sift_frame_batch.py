import unittest
from unittest.mock import patch

import numpy as np

import utils


class SiftFrameBatchTests(unittest.TestCase):
    def setUp(self):
        self.params = np.array([[.34, -.22, 1.72], [.37, .14, 1.80], [.35, -.10, 1.65]])
        self.tripod = np.array([.2, 92.5, -18.9, -.035])
        self.lens = np.array([[.001, -.01, .02, .01]])
        self.p = np.array([[710.2, 521.4], [900.2, 440.1], [1010.3, 311.5], [630., 21.]])

    def cameras(self, params):
        return [utils.parse_params([1080, 1920], row, self.tripod, self.lens) for row in params]

    def per_edge(self, graph, cameras):
        rows = []
        for (i, j), (p, q) in graph.items():
            for source, destination, a, b in ((i, j, p, q), (j, i, q, p)):
                rays, _ = utils.unproject(a, *cameras[source])
                rows.append((utils.project(rays, *cameras[destination]) - b).ravel())
        return np.concatenate(rows)

    def test_order_precision_and_current_camera_state(self):
        for dtype in (np.float32, np.float64):
            p = self.p.astype(dtype)
            graph = {(2, 1): (p[[0, 2, 0]], p[[0, 1, 3]]),
                     (0, 2): (p[[3, 2]], p[[0, 3]]), (0, 1): (p[[0, 3]], p[[2, 0]])}
            plan = utils.prepare_sift_batch(graph)
            changed = self.params.copy()
            changed[1, 0] += .01
            for params in (self.params, changed, self.params):
                cameras = self.cameras(params)
                expected = self.per_edge(graph, cameras)
                with patch.object(utils, 'unproject', wraps=utils.unproject) as backward, \
                     patch.object(utils, 'project', wraps=utils.project) as forward:
                    actual = plan.residual(cameras.__getitem__)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(backward.call_count, 3)
                self.assertEqual(forward.call_count, 3)

    def test_repeated_single_position_keeps_transfer_math(self):
        repeated = self.p[[0, 0, 0]]
        graph = {(2, 0): (repeated, self.p[:3])}
        cameras = self.cameras(self.params)
        np.testing.assert_array_equal(utils.prepare_sift_batch(graph).residual(cameras.__getitem__),
                                      self.per_edge(graph, cameras))

    def test_heterogeneous_and_missing_graphs_use_per_edge_path(self):
        for graph in (None, {}, {(0, 1): (self.p, self.p.astype(np.float32))},
                      {(0, 1): (self.p[:1], self.p[:1])}, {(0, 1): (self.p, self.p[:2])}):
            self.assertIsNone(utils.prepare_sift_batch(graph))


if __name__ == '__main__':
    unittest.main()
