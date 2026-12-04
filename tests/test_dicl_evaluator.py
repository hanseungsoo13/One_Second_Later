import tempfile
import unittest
from pathlib import Path

from scripts.dicl.evaluate_prw import build_evaluator_command, materialize_evaluator


ROOT = Path(__file__).resolve().parents[1]


class DICLEvaluatorTests(unittest.TestCase):
    def test_local_patch_preserves_official_protocol_and_adds_paths_and_metrics(self):
        with tempfile.TemporaryDirectory() as temp:
            patched = materialize_evaluator(ROOT / 'external' / 'DICL', temp)
            source = patched.read_text(encoding='utf-8')

        self.assertIn("main(det_thresh=0.5", source)
        self.assertIn("if x['im_name'] != probe_imname", source)
        self.assertIn("ignore_cam_id=True", source)
        self.assertIn("'--prw-root'", source)
        self.assertIn("'rank_1': float(accs[0])", source)
        self.assertIn('metrics_path=args.metrics', source)

    def test_evaluator_command_supports_small_probe_smoke(self):
        command = build_evaluator_command('/tmp/evaluator.py', '/tmp/results', '/data/PRW',
                                          '/tmp/metrics.json', 'dicl-test', 3)

        self.assertIn('dicl-test', command)
        self.assertIn('--max-probes', command)
        self.assertEqual(command[command.index('--max-probes') + 1], '3')
        self.assertIn('/data/PRW', command)


if __name__ == '__main__':
    unittest.main()
