import sys
import unittest
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import DBSCAN

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'dicl'))
from sparse_cluster import sparse_jaccard, reliability_scores, apply_sparse_temporal_prior
from unittest.mock import patch
from scipy import sparse


class SparseDICLTests(unittest.TestCase):
    def test_sparse_jaccard_and_dbscan_match_original(self):
        from scipy.spatial.distance import cdist
        rng = np.random.RandomState(42)
        features = rng.normal(size=(30, 8)).astype('float32')
        features /= np.linalg.norm(features, axis=1, keepdims=True)
        rank = np.argsort(cdist(features, features), axis=1)[:, :8]
        sparse = sparse_jaccard(torch.from_numpy(features), rank, 8, 3, 0.9)
        # Independent dense implementation of the original reciprocal method.
        n = len(features)
        v = np.zeros((n, n), np.float32)
        def reciprocal(i, k):
            f = rank[i, :k + 1]
            return f[(rank[f, :k + 1] == i).any(axis=1)]
        for i in range(n):
            neighbors = reciprocal(i, 8)
            expansion = neighbors.copy()
            for candidate in neighbors:
                other = reciprocal(candidate, 4)
                if len(np.intersect1d(other, neighbors)) > 2 / 3 * len(other):
                    expansion = np.append(expansion, other)
            expansion = np.unique(expansion)
            x, y = torch.from_numpy(features[i:i+1]), torch.from_numpy(features[expansion])
            dist = (x*x).sum(1, keepdim=True) + (y*y).sum(1)[None, :] - 2 * x.mm(y.t())
            v[i, expansion] = torch.softmax(-dist, 1).numpy().ravel()
        v = np.stack([v[rank[i, :3]].mean(axis=0) for i in range(n)])
        dense = np.empty((n, n), np.float32)
        for i in range(n):
            minimum = np.minimum(v[i], v).sum(axis=1)
            dense[i] = np.maximum(0, 1 - minimum / (2 - minimum))
        present = sparse.toarray()
        expected = dense <= 0.9
        np.testing.assert_allclose(present[expected], dense[expected], atol=2e-6)
        for eps in (0.68, 0.7, 0.72):
            a = DBSCAN(eps=eps, min_samples=2, metric='precomputed').fit_predict(dense)
            b = DBSCAN(eps=eps, min_samples=2, metric='precomputed').fit_predict(sparse)
            np.testing.assert_array_equal(a[:, None] == a[None, :], b[:, None] == b[None, :])

    def test_osl_retains_pair_that_crosses_eps(self):
        distance = sparse.csr_matrix(np.array([[0, .74, 0], [.74, 0, 0], [0, 0, 0]], np.float32))
        rows = [(np.array([1, 2]), np.array([1., 1.])),
                (np.array([], dtype=int), np.array([])),
                (np.array([], dtype=int), np.array([]))]
        names = ['S1_20_000001.jpg', 'S1_20_000026.jpg', 'S2_20_000026.jpg']
        with patch('temporal_prior._load_cache', return_value=(rows, np.arange(3), names)):
            result = apply_sparse_temporal_prior(distance, np.zeros((3, 1)), np.arange(3),
                {'enabled': True, 'method': 'direct_distance', 'lambda_osl': .03, 'max_frame_gap': 50})
        self.assertAlmostEqual(float(result[0, 1]), .71, places=6)
        self.assertAlmostEqual(float(result[1, 0]), .71, places=6)
        self.assertEqual(float(result[0, 2]), 0.)

    def test_reliability_matches_dense_cluster_intersections(self):
        normal = torch.tensor([0, 0, 1, 1, 2, 3])
        tight = torch.tensor([0, 1, 2, 2, 3, 4])
        loose = torch.tensor([0, 0, 0, 1, 2, 3])
        comp, indep = reliability_scores(normal, tight, loose)
        def dense(a, b):
            x, y = a[:, None] == a, b[:, None] == b
            return 1 - (x & y).sum(1).float() / (x | y).sum(1).float()
        torch.testing.assert_close(comp, dense(normal, tight))
        torch.testing.assert_close(indep, dense(normal, loose))


if __name__ == '__main__':
    unittest.main()
