import unittest

import torch

from integration.trajectory import horizon_probability


class HorizonProbabilityTests(unittest.TestCase):
    def setUp(self):
        self.logits = torch.full((1, 4, 1, 2), -8.0)
        self.logits[:, 1, 0, 0] = 8.0
        self.logits[:, 3, 0, 1] = 8.0

    def test_gaps_up_to_25_use_one_second_channel(self):
        result = horizon_probability(self.logits, 25)
        self.assertGreater(float(result[0, 0, 0]), .999)
        self.assertLess(float(result[0, 0, 1]), .001)

    def test_50_and_larger_gaps_use_two_second_channel(self):
        for gap in (50, 120):
            result = horizon_probability(self.logits, gap)
            self.assertLess(float(result[0, 0, 0]), .001)
            self.assertGreater(float(result[0, 0, 1]), .999)

    def test_intermediate_gaps_blend_the_endpoint_heatmaps(self):
        result = horizon_probability(self.logits, 37)
        expected_long_weight = (37 - 25) / 25
        self.assertAlmostEqual(float(result[0, 0, 0]), 1 - expected_long_weight, places=5)
        self.assertAlmostEqual(float(result[0, 0, 1]), expected_long_weight, places=5)

    def test_cumulative_trajectory_uses_bce_probability_maps(self):
        result = horizon_probability(self.logits, 25, task='trajectory')
        self.assertAlmostEqual(float(result[0, 0, 0]), torch.sigmoid(torch.tensor(8.)).item())
        self.assertAlmostEqual(float(result[0, 0, 1]), torch.sigmoid(torch.tensor(-8.)).item())


if __name__ == '__main__':
    unittest.main()
