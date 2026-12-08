import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from cucps.config import validate_cucps_config
from cucps.experiment import _motion_checkpoint_path
import integration.variants as variant_registry
from integration.variants import resolve_cucps_variant


class CUCPSBOnlyTrajectoryVariantTests(unittest.TestCase):
    def test_trajectory_registry_covers_endpoint_and_cumulative_predictors(self):
        resolve_trajectory_variant = getattr(variant_registry, 'resolve_trajectory_variant', None)
        self.assertTrue(callable(resolve_trajectory_variant))
        expected = {
            'osl_multi_horizon': 'endpoint',
            'e2b_cumulative_trajectory': 'trajectory',
            'osl_cumulative_trajectory': 'trajectory',
            'osl_s_cumulative_trajectory': 'trajectory',
            'osl_cumulative_trajectory_s_b': 'trajectory',
        }
        for name, task in expected.items():
            with self.subTest(name=name):
                spec = resolve_trajectory_variant(name)
                self.assertEqual(spec.task, task)
                self.assertEqual(spec.checkpoint_key, 'trajectory_checkpoint')
                self.assertEqual(spec.output_channels, 4)
        self.assertIsNone(resolve_trajectory_variant('pose_p2'))

    def test_all_registered_trajectory_variants_validate_task_and_checkpoint(self):
        variants = {
            'osl_multi_horizon': 'endpoint',
            'e2b_cumulative_trajectory': 'trajectory',
            'osl_cumulative_trajectory': 'trajectory',
            'osl_s_cumulative_trajectory': 'trajectory',
            'osl_cumulative_trajectory_s_b': 'trajectory',
        }
        for name, task in variants.items():
            with self.subTest(name=name):
                motion = {
                    'trajectory_checkpoint': '/tmp/trajectory-best.pt',
                    'trajectory_task': task,
                    'person_crop': {'size': [224, 224], 'scale': 2.0},
                }
                if name == 'osl_s_cumulative_trajectory':
                    motion['semantic'] = {'model': 'segformer', 'revision': 'test'}
                self.assertIsNotNone(validate_cucps_config({'motion': motion}, name))

    def test_multi_horizon_rejects_cumulative_task(self):
        config = {'motion': {
            'trajectory_checkpoint': '/tmp/multi-horizon-best.pt',
            'trajectory_task': 'trajectory',
            'person_crop': {'size': [224, 224], 'scale': 2.0},
        }}
        with self.assertRaisesRegex(ValueError, 'trajectory_task: endpoint'):
            validate_cucps_config(config, 'osl_multi_horizon')

    def test_all_trajectory_variants_select_trajectory_checkpoint(self):
        paths = {('motion', 'trajectory_checkpoint'): '/tmp/trajectory.pt'}
        for name in (
            'osl_multi_horizon', 'e2b_cumulative_trajectory', 'osl_cumulative_trajectory',
            'osl_s_cumulative_trajectory', 'osl_cumulative_trajectory_s_b',
        ):
            with self.subTest(name=name):
                self.assertEqual(_motion_checkpoint_path(paths, name, {}), '/tmp/trajectory.pt')

    def test_e2b_cumulative_uses_e2b_architecture_without_person_branch(self):
        variant = resolve_cucps_variant('e2b_cumulative_trajectory')
        self.assertEqual(variant.name, 'full_bbox_b')
        self.assertTrue(variant.transformer)
        self.assertFalse(variant.person_branch)
        self.assertIsNone(variant.pose_fusion)
        config = {'motion': {
            'trajectory_checkpoint': '/tmp/e2b-cumulative-best.pt',
            'trajectory_task': 'trajectory',
        }}
        self.assertEqual(validate_cucps_config(config, 'e2b_cumulative_trajectory'), variant)

    def test_resolves_to_pose_free_person_branch_and_requires_trajectory_checkpoint(self):
        variant = resolve_cucps_variant('osl_cumulative_trajectory_s_b')
        self.assertEqual(variant.name, 'full_bbox_c')
        self.assertTrue(variant.person_branch)
        self.assertIsNone(variant.pose_fusion)

        config = {'motion': {
            'trajectory_checkpoint': '/tmp/sb-cumulative-best.pt',
            'trajectory_task': 'trajectory',
            'person_crop': {'size': [224, 224], 'scale': 2.0},
        }}
        validated = validate_cucps_config(config, 'osl_cumulative_trajectory_s_b')
        self.assertEqual(validated, variant)

    def test_requires_cumulative_trajectory_task(self):
        config = {'motion': {
            'trajectory_checkpoint': '/tmp/sb-cumulative-best.pt',
            'trajectory_task': 'endpoint',
            'person_crop': {'size': [224, 224], 'scale': 2.0},
        }}
        with self.assertRaisesRegex(ValueError, 'trajectory_task: trajectory'):
            validate_cucps_config(config, 'osl_cumulative_trajectory_s_b')

    def test_osl_s_cumulative_resolves_to_semantic_pose_branch_and_validates(self):
        variant = resolve_cucps_variant('osl_s_cumulative_trajectory')
        self.assertEqual(variant.name, 'full_bbox_pose_seg')
        self.assertTrue(variant.pose_fusion)
        self.assertTrue(variant.semantic)

        config = {'motion': {
            'trajectory_checkpoint': '/tmp/osl-s-cumulative-best.pt',
            'trajectory_task': 'trajectory',
            'person_crop': {'size': [224, 224], 'scale': 2.0},
            'semantic': {'model': 'segformer', 'revision': 'revision'},
        }}
        self.assertEqual(validate_cucps_config(config, 'osl_s_cumulative_trajectory'), variant)

    def test_osl_s_cumulative_requires_trajectory_task(self):
        config = {'motion': {
            'trajectory_checkpoint': '/tmp/osl-s-cumulative-best.pt',
            'trajectory_task': 'endpoint',
            'person_crop': {'size': [224, 224], 'scale': 2.0},
            'semantic': {'model': 'segformer', 'revision': 'revision'},
        }}
        with self.assertRaisesRegex(ValueError, 'trajectory_task: trajectory'):
            validate_cucps_config(config, 'osl_s_cumulative_trajectory')


if __name__ == '__main__':
    unittest.main()
