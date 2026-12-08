import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from osl.trajectory_prf import TrajectoryPixelPRF


class TrajectoryPixelPRFTests(unittest.TestCase):
    def test_micro_pixel_prf_uses_top_k_per_sample_and_horizon(self):
        metric = TrajectoryPixelPRF(area_fractions=(0.25,))
        logits = torch.tensor([[
            [[0.0, 0.0], [0.0, 0.0]],
            [[4.0, 3.0], [2.0, 1.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 4.0], [3.0, 2.0]],
        ]])
        targets = torch.tensor([[
            [[0.0, 0.0], [0.0, 0.0]],
            [[1.0, 1.0], [0.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0]],
            [[0.0, 0.0], [1.0, 0.0]],
        ]])

        metric.update(logits, targets)
        result = metric.result()

        one_second = result['1.0s']['0.25']
        self.assertEqual((one_second['tp_pixels'], one_second['fp_pixels'], one_second['fn_pixels']), (1, 0, 1))
        self.assertEqual(one_second['precision'], 1.0)
        self.assertEqual(one_second['recall'], 0.5)
        self.assertAlmostEqual(one_second['f1'], 2 / 3)

        two_seconds = result['2.0s']['0.25']
        self.assertEqual((two_seconds['tp_pixels'], two_seconds['fp_pixels'], two_seconds['fn_pixels']), (0, 1, 1))
        self.assertEqual(two_seconds['precision'], 0.0)
        self.assertEqual(two_seconds['recall'], 0.0)
        self.assertEqual(two_seconds['f1'], 0.0)


if __name__ == '__main__':
    unittest.main()
