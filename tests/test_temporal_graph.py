import unittest
from unittest.mock import patch
import numpy as np
import torch

from osl.cucps_temporal import (
    build_temporal_graph, refine_temporal_positives,
    build_temporal_negative_rows, apply_temporal_negative_mask,
    refine_temporal_positives_1hop,
)
from cucps.experiment import (
    _attach_temporal_graph, _attach_temporal_propagation, _legacy_run_slug,
    _propagation_run_slug,
)
from integration.pseudo_metrics import PseudoLabelAudit, prw_identity_metadata


class TemporalGraphTests(unittest.TestCase):
    def test_mutual_matching_rejects_ambiguous_and_low_appearance_pairs(self):
        memory = torch.tensor([[1., 0.], [0., 1.], [.99, .01], [.01, .99]])
        rows = [([2, 3], [.9, .1]), ([2, 3], [.1, .9]), ([], []), ([], [])]
        graph = build_temporal_graph(rows, memory, .5, .5, .7, .1)
        self.assertEqual(set(graph[0]), {2})
        self.assertEqual(set(graph[1]), {3})
        self.assertEqual(set(graph[2]), {0})
        ambiguous = [([2, 3], [.9, .9]), ([2, 3], [.9, .9]), ([], []), ([], [])]
        graph = build_temporal_graph(ambiguous, torch.ones(4, 2), .5, .5, .7, .1)
        self.assertFalse(any(graph))

    def test_propagates_both_sides_preserving_original_and_scene_uniqueness(self):
        # 0--1--2 and 3--4; 2 and 5 share a scene. 1--3 is an original positive.
        graph = [{1: .9}, {0: .9, 2: .8}, {1: .8}, {4: .9}, {3: .9}, {}]
        memory = torch.tensor([[1., 0.]] * 6)
        scenes = torch.tensor([0, 1, 2, 3, 4, 2])
        targets = torch.tensor([0])
        # Original 0--5 blocks the proposed 0--2, but must survive.
        def predict(mem, ids):
            result = torch.zeros(len(ids), 6)
            for row, i in enumerate(ids.tolist()):
                result[row, i] = 1
                if i == 0: result[row, 5] = 1
                if i == 1: result[row, 3] = 1
            return result
        result = refine_temporal_positives(memory, targets, graph, scenes, predict,
                                           hops=2, alpha=1., min_confidence=.5,
                                           min_appearance=.5)
        self.assertEqual(result[0, 5], 1)
        self.assertEqual(result[0, 2], 0)
        self.assertEqual(result[0, 3], 1)
        self.assertEqual(result[0, 4], 1)

    def test_sparse_negative_propagation_matches_one_hop_formula(self):
        frames = [[0, 1], [2, 3], [4]]
        graph = [{2: .9}, {}, {0: .9}, {}, {}]
        rows = build_temporal_negative_rows(frames, graph, .9, .5)
        self.assertEqual(set(rows[0]), {1, 3})
        self.assertEqual(set(rows[2]), {1, 3})
        self.assertEqual(set(rows[1]), {0})

    def test_negative_mask_zeros_only_forbidden_sparse_entries(self):
        similarities = torch.tensor([[.8, .7, .6], [.5, .4, .3]])
        masked = apply_temporal_negative_mask(similarities, torch.tensor([0, 2]),
                                              [(1,), (), (0,)])
        self.assertTrue(torch.equal(masked, torch.tensor([[.8, 0., .6], [0., .4, .3]])))
        self.assertAlmostEqual(float(similarities[0, 1]), .7)

    def test_one_hop_positive_propagation_respects_negative_and_scene_constraints(self):
        graph = [{1: .9}, {0: .9}, {}]
        memory = torch.tensor([[1., 0.], [1., 0.], [1., 0.]])
        scenes = torch.tensor([0, 1, 2])
        def predict(mem, ids):
            result = torch.zeros(len(ids), 3)
            for row, target in enumerate(ids.tolist()):
                result[row, target] = 1
                if target == 1:
                    result[row, 2] = 1
            return result
        result = refine_temporal_positives_1hop(
            memory, torch.tensor([0]), graph, [(2,), (), ()], scenes, predict,
            beta=.9, min_confidence=.5, min_appearance=.5)
        self.assertEqual(result.tolist(), [[1., 1., 0.]])


class PseudoMetricTests(unittest.TestCase):
    def test_gt_metadata_is_analysis_only_and_counts_same_cross_camera(self):
        records = [
            {'im_name': 'c1s1_000001.jpg', 'cnt': [1, 2], 'gt_pids': np.array([7, 8])},
            {'im_name': 'c2s1_000001.jpg', 'cnt': [3], 'gt_pids': np.array([7])},
        ]
        identities, cameras = prw_identity_metadata(records, 3)
        audit = PseudoLabelAudit(identities, cameras)
        targets = torch.tensor([0, 1, 2])
        baseline = torch.eye(3)
        final = baseline.clone()
        final[0, 1] = 1
        final[0, 2] = 1
        audit.observe(targets, final, baseline)
        metrics = audit.summarize()
        self.assertAlmostEqual(metrics['overall']['precision'], .5)
        self.assertAlmostEqual(metrics['cross_camera']['precision'], 1.)
        self.assertEqual(metrics['new_positive_count'], 2)
        self.assertAlmostEqual(metrics['new_positive_precision'], .5)


class PropagationCheckpointNamingTests(unittest.TestCase):
    def test_checkpoint_run_names_identify_model_and_method(self):
        self.assertEqual(_propagation_run_slug('e2c', 'e2'),
                         'prw_e2c_e2_temporal_negative')
        self.assertEqual(_propagation_run_slug('osl_s', 'e3'),
                         'prw_osl_s_e3_temporal_positive_negative')
        self.assertEqual(_propagation_run_slug('osl', 'e0'),
                         'prw_cucps_e0_original_cucps')
        self.assertEqual(_propagation_run_slug('e2c', 'e4'),
                         'prw_e2c_e4_temporal_prior_negative')
        self.assertEqual(_legacy_run_slug('full_bbox_c'),
                         'prw_e2c_temporal_hnm')
        self.assertEqual(_legacy_run_slug('full_bbox_pose2'),
                         'prw_osl_temporal_hnm')

    def test_e4_adds_temporal_score_but_keeps_propagated_negative_mask(self):
        class Clustering:
            use_hnm = True
            cnt2snum = torch.tensor([0, 0, 1, 1])

            def hard_negative_mining(self, similarities, coapp, pids, memory, threshold):
                return similarities

            def predict(self, memory, targets):
                similarities = torch.full((len(targets), 4), .2)
                return self.hard_negative_mining(
                    similarities, torch.zeros_like(similarities), targets,
                    memory, .1)

        clustering = Clustering()
        fixed_graph = [{2: .9}, {3: .9}, {0: .9}, {1: .9}]
        prior_rows = [([2, 3], [.4, 1.]), ([], []), ([], []), ([], [])]
        cfg = {
            'location_weight': .5, 'min_edge_appearance': 0.,
            'min_edge_combined': 0., 'min_edge_margin': 0., 'alpha': 1.,
            'min_negative_confidence': .5, 'beta': 1.,
            'min_positive_confidence': .5, 'min_positive_appearance': 0.,
        }
        with patch('cucps.experiment.build_temporal_graph', return_value=fixed_graph):
            _attach_temporal_propagation(
                clustering, prior_rows, [[0, 1], [2, 3]], cfg,
                'negative_with_prior', temporal_prior_weight=.5)
            result = clustering.predict(torch.eye(4), torch.tensor([0]))
        self.assertAlmostEqual(float(result[0, 2]), .4)
        self.assertEqual(float(result[0, 3]), 0.)


class GraphIntegrationTests(unittest.TestCase):
    def test_wrapper_keeps_original_mining_result_and_expands_it(self):
        class Clustering:
            cnt2snum = torch.tensor([0, 1, 2])
            def predict(self, memory, targets):
                result = torch.zeros(len(targets), 3)
                for row, target in enumerate(targets.tolist()):
                    result[row, target] = 1
                    if target == 1:
                        result[row, 2] = 1
                return result
        clustering = Clustering()
        config = dict(location_weight=.5, min_edge_appearance=.5,
                      min_edge_combined=.5, min_edge_margin=.1, hops=1,
                      alpha=1., min_path_confidence=.5, min_positive_appearance=.5)
        _attach_temporal_graph(clustering, [([1], [1.]), ([], []), ([], [])], config)
        result = clustering.predict(torch.tensor([[1., 0.]] * 3), torch.tensor([0]))
        self.assertEqual(result.tolist(), [[1., 1., 1.]])
