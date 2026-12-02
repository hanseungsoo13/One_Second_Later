import numpy as np
import torch
import unittest

from osl.trajectory_fde import build_prw_pairs, one_second_channel, prw_annotation_rows


class TrajectoryFdeTests(unittest.TestCase):
    def test_one_second_channel_selects_the_one_second_map(self):
        logits = torch.arange(2 * 4 * 3 * 5).reshape(2, 4, 3, 5)

        result = one_second_channel(logits)

        self.assertEqual(result.shape, (2, 1, 3, 5))
        torch.testing.assert_close(result[:, 0], logits[:, 1])

    def test_one_second_channel_rejects_non_four_horizon_output(self):
        with self.assertRaisesRegex(ValueError, "four horizon"):
            one_second_channel(torch.zeros(1, 1, 3, 5))

    def test_prw_pairs_require_exact_gap_same_segment_and_known_same_identity(self):
        names = [
            "c1s1_000100",
            "c1s1_000125",
            "c1s1_000150",
            "c1s2_000125",
        ]
        boxes = {
            "c1s1_000100": np.array([[7, 10, 20, 5, 8], [-2, 1, 2, 3, 4]], dtype=float),
            "c1s1_000125": np.array([[7, 12, 22, 5, 8], [8, 30, 40, 5, 8]], dtype=float),
            "c1s1_000150": np.array([[7, 13, 22, 5, 8]], dtype=float),
            "c1s2_000125": np.array([[7, 100, 200, 5, 8]], dtype=float),
        }

        pairs = build_prw_pairs(names, boxes, frame_gap=25)

        self.assertEqual(len(pairs), 2)
        self.assertEqual(
            [(pair["source_frame"], pair["target_frame"]) for pair in pairs],
            [("c1s1_000100", "c1s1_000125"), ("c1s1_000125", "c1s1_000150")],
        )
        self.assertEqual(pairs[0]["person_id"], 7)
        self.assertEqual(pairs[0]["bbox_xywh"], [10.0, 20.0, 5.0, 8.0])
        self.assertEqual(pairs[0]["target_bottom_center_xy"], [14.5, 30.0])

    def test_prw_annotation_reader_supports_all_prw_mat_keys(self):
        rows = np.array([[7, 10, 20, 5, 8]], dtype=float)

        np.testing.assert_array_equal(prw_annotation_rows({"box_new": rows}), rows)
        np.testing.assert_array_equal(prw_annotation_rows({"anno_file": rows}), rows)
        np.testing.assert_array_equal(prw_annotation_rows({"anno_previous": rows}), rows)

    def test_prw_annotation_reader_reports_unknown_mat_layout(self):
        with self.assertRaisesRegex(ValueError, "no recognized annotation matrix"):
            prw_annotation_rows({"other": np.zeros((1, 5))})
