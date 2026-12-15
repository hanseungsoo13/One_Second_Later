import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts.dicl.config import build_cfg_overrides, validate_prw


class DICLPRWTests(unittest.TestCase):
    def make_fixture(self, root, dicl_root):
        (root / 'frames').mkdir(parents=True)
        (root / 'annotations').mkdir()
        (root / 'annotations' / 'frame_a.jpg.mat').touch()
        (root / 'frames' / 'frame_a.jpg').touch()
        (root / 'frame_test.mat').touch()
        (root / 'query_info.txt').write_text('1 0 0 10 10 frame_a\n', encoding='utf-8')
        anno_dir = dicl_root / 'demo' / 'anno' / 'prw'
        anno_dir.mkdir(parents=True)
        payload = {
            'images': [{'id': 1, 'file_name': 'frame_a.jpg'}],
            'annotations': [{'image_id': 1, 'bbox': [0, 0, 10, 10]}],
            'categories': [{'id': 1, 'name': 'person'}],
        }
        for split in ('train', 'test'):
            (anno_dir / f'{split}_pid.json').write_text(json.dumps(payload), encoding='utf-8')

    def test_validate_prw_reports_annotations_and_frames(self):
        with tempfile.TemporaryDirectory() as temp:
            root, dicl_root = Path(temp) / 'prw', Path(temp) / 'dicl'
            self.make_fixture(root, dicl_root)

            counts = validate_prw(root, dicl_root)

        self.assertEqual(counts['train_images'], 1)
        self.assertEqual(counts['test_images'], 1)
        self.assertEqual(counts['train_annotations'], 1)
        self.assertEqual(counts['test_annotations'], 1)

    def test_validate_prw_rejects_missing_metadata(self):
        with tempfile.TemporaryDirectory() as temp:
            root, dicl_root = Path(temp) / 'prw', Path(temp) / 'dicl'
            self.make_fixture(root, dicl_root)
            (root / 'frame_test.mat').unlink()

            with self.assertRaisesRegex(ValueError, 'frame_test.mat'):
                validate_prw(root, dicl_root)

    def test_validate_prw_rejects_empty_annotation_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root, dicl_root = Path(temp) / 'prw', Path(temp) / 'dicl'
            self.make_fixture(root, dicl_root)
            (dicl_root / 'demo/anno/prw/train_pid.json').write_text('{}', encoding='utf-8')

            with self.assertRaisesRegex(ValueError, 'train_pid.json'):
                validate_prw(root, dicl_root)

    def test_validate_prw_rejects_missing_referenced_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root, dicl_root = Path(temp) / 'prw', Path(temp) / 'dicl'
            self.make_fixture(root, dicl_root)
            payload = {'images': [{'id': 2, 'file_name': 'absent.jpg'}], 'annotations': [1], 'categories': [1]}
            (dicl_root / 'demo/anno/prw/test_pid.json').write_text(json.dumps(payload), encoding='utf-8')

            with self.assertRaisesRegex(ValueError, 'absent.jpg'):
                validate_prw(root, dicl_root)

    def test_validate_prw_rejects_missing_query_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root, dicl_root = Path(temp) / 'prw', Path(temp) / 'dicl'
            self.make_fixture(root, dicl_root)
            (root / 'query_info.txt').write_text('1 0 0 10 10 absent_frame\n', encoding='utf-8')

            with self.assertRaisesRegex(ValueError, 'absent_frame.jpg'):
                validate_prw(root, dicl_root)

    def test_evaluation_does_not_require_training_prior_cache(self):
        from scripts.dicl import run

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / 'model.pth'
            checkpoint.touch()
            settings = {'prw_root': str(root), 'output_root': str(root / 'out'),
                        'temporal_prior': {'enabled': True, 'cache_path': str(root / 'missing.npz')}}
            args = SimpleNamespace(config=root / 'config.yaml', prw_root=None,
                                   dicl_root=str(root / 'dicl'), checkpoint=checkpoint,
                                   output_dir=str(root / 'evaluation'), conda_env='dicl', max_probes=None)
            with patch.object(run, 'read_config', return_value=settings), \
                 patch.object(run, 'validate_prw'), \
                 patch.object(run, 'environment_python', return_value=['python']), \
                 patch.object(run.subprocess, 'run') as child, \
                 patch.object(run, 'run_official_evaluator', return_value={'mAP': 0.35}):
                run.run_evaluate(args)
            command = child.call_args.args[0]
            self.assertFalse(any(arg.startswith('TEMPORAL_PRIOR.') for arg in command))
            self.assertEqual(settings['temporal_prior']['cache_path'], str(root / 'missing.npz'))

    def test_cfg_overrides_use_absolute_local_paths(self):
        with tempfile.TemporaryDirectory() as temp:
            root, dicl_root, output = (Path(temp) / name for name in ('prw', 'dicl', 'run'))
            overrides = build_cfg_overrides(root, dicl_root, output)

        self.assertIn(f'data.train.ann_file={dicl_root.resolve()}/demo/anno/prw/train_pid.json', overrides)
        self.assertIn(f'data.train.img_prefix={root.resolve()}/frames', overrides)
        self.assertIn(f'data.train_cluster.ann_file={dicl_root.resolve()}/demo/anno/prw/train_pid.json', overrides)
        self.assertIn(f'data.test.ann_file={dicl_root.resolve()}/demo/anno/prw/test_pid.json', overrides)
        self.assertIn(f'data.test.proposal_file={root.resolve()}/annotation/test/train_test/TestG50.mat', overrides)
        self.assertIn(f'work_dir={output.resolve()}', overrides)


if __name__ == '__main__':
    unittest.main()
