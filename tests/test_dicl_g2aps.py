import importlib.util
import unittest
import sys
from pathlib import Path

MODULE = Path(__file__).resolve().parents[1] / 'scripts' / 'dicl' / 'g2aps.py'
sys.path.insert(0, str(MODULE.parent))
spec = importlib.util.spec_from_file_location('dicl_g2aps', MODULE)
g2aps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g2aps)


class G2APSDiclTests(unittest.TestCase):
    def test_coco_ids_follow_record_order_and_are_contiguous(self):
        records = [
            ('S1_20_000001.jpg', 100, 80, [[1, 2, 3, 4], [8, 9, 10, 11]]),
            ('S1_20_000002.jpg', 100, 80, [[4, 5, 6, 7]]),
        ]
        data = g2aps.records_to_coco(records)
        self.assertEqual([a['id'] for a in data['annotations']], [0, 1, 2])
        self.assertEqual([a['image_id'] for a in data['annotations']], [0, 0, 1])
        self.assertEqual(data['annotations'][0]['bbox'], [1, 2, 3, 4])
        self.assertEqual(data['annotations'][0]['area'], 12)
        self.assertEqual([i['file_name'] for i in data['images']], [r[0] for r in records])

    def test_missing_images_only_skipped_for_train(self):
        self.assertTrue(g2aps.skip_missing_image('missing.jpg', train=True))
        with self.assertRaises(FileNotFoundError):
            g2aps.skip_missing_image('missing.jpg', train=False)


if __name__ == '__main__':
    unittest.main()
