import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageFile

from cucps.g2aps import (
    enable_truncated_image_recovery,
    make_g2aps_dataset,
    parse_g2aps_image_name,
    select_contiguous_g2aps_train_images,
)
from cucps.experiment import (
    _legacy_run_slug,
    _official_metrics_path,
    _paths,
    _validate_dataset_variant,
)
from integration.temporal import next_frame_indices


class _FakeCUHKDataset:
    names = [
        'S1_20_000021.jpg', 'D1_20_000030.jpg', 'S1_20_000007.jpg',
        'D1_20_000000.jpg', 'S1_20_000000.jpg', 'D1_20_000015.jpg',
        'S1_20_000014.jpg',
    ]

    def __init__(self, root, transforms, mode='train'):
        self.root = root
        self.data_path = str(Path(root) / 'Image' / 'SSM')
        self.transforms = transforms
        self.mode = mode
        self.imgs = self._load_image_set_index()
        self.record, self.data_info = self.gt_roidb()

    def _load_image_set_index(self):
        return list(self.names)

    def gt_roidb(self):
        records = []
        for index, name in enumerate(self.imgs, 1):
            records.append({
                'im_name': name,
                'boxes': np.asarray([[1, 2, 5, 8]], dtype=np.int32),
                'gt_pids': np.asarray([-1], dtype=np.int32),
                'cnt': [index],
                'imcnt': [index],
            })
        info = [
            tuple(range(1, len(records) + 1)),
            tuple(-1 for _ in records),
            tuple(record['im_name'] for record in records),
            tuple(range(1, len(records) + 1)),
        ]
        return records, info


class _IrregularFakeCUHKDataset(_FakeCUHKDataset):
    names = [
        'D1_20_000000.jpg', 'D1_20_000015.jpg',
        'D1_20_000600.jpg', 'D1_20_000615.jpg',
    ]


class G2APSDatasetTests(unittest.TestCase):
    def test_train_subset_is_reproducible_and_keeps_contiguous_sequence_blocks(self):
        names = [
            f'{sequence}_000{frame:03d}.jpg'
            for sequence in ('D1_20', 'S1_20')
            for frame in range(0, 150, 15)
        ]

        selected = select_contiguous_g2aps_train_images(names, fraction=0.4, seed=17)

        self.assertEqual(selected, select_contiguous_g2aps_train_images(
            names, fraction=0.4, seed=17))
        self.assertEqual(len(selected), 8)
        for sequence in ('D1_20', 'S1_20'):
            frames = [parse_g2aps_image_name(name)[1] for name in selected
                      if parse_g2aps_image_name(name)[0] == sequence]
            self.assertEqual(len(frames), 4)
            self.assertEqual(frames, list(range(frames[0], frames[0] + 60, 15)))

    def test_train_subset_rejects_invalid_fraction(self):
        with self.assertRaisesRegex(ValueError, 'fraction'):
            select_contiguous_g2aps_train_images(
                ['D1_20_000000.jpg', 'D1_20_000015.jpg'], fraction=0, seed=0)

    def test_truncated_jpeg_recovery_is_explicit(self):
        encoded = BytesIO()
        Image.new('RGB', (64, 64), (30, 90, 120)).save(encoded, format='JPEG')
        truncated = BytesIO(encoded.getvalue()[:-13])
        previous = ImageFile.LOAD_TRUNCATED_IMAGES
        try:
            ImageFile.LOAD_TRUNCATED_IMAGES = False
            with self.assertRaisesRegex(OSError, 'image file is truncated'):
                with Image.open(truncated) as image:
                    image.convert('RGB').load()

            enable_truncated_image_recovery()
            with Image.open(BytesIO(encoded.getvalue()[:-13])) as image:
                image.convert('RGB').load()
                self.assertEqual(image.size, (64, 64))
        finally:
            ImageFile.LOAD_TRUNCATED_IMAGES = previous

    def test_run_names_and_metrics_sidecars_are_dataset_specific(self):
        self.assertEqual(_legacy_run_slug('baseline', 'G2APS'), 'g2aps_cucps_baseline')
        self.assertEqual(_legacy_run_slug('osl', 'G2APS'), 'g2aps_osl_temporal_hnm')
        self.assertEqual(
            _legacy_run_slug('osl_cumulative_trajectory', 'G2APS'),
            'g2aps_osl_cumulative_trajectory_2s_temporal_hnm',
        )
        self.assertEqual(
            _official_metrics_path('/tmp/run/checkpoint_epoch_25.pth', 'G2APS'),
            Path('/tmp/run/checkpoint_epoch_25-gallery-50.json'),
        )
        self.assertEqual(
            _official_metrics_path('/tmp/run/checkpoint_epoch_25.pth', 'PRW'),
            Path('/tmp/run/checkpoint_epoch_25-regular.json'),
        )

    def test_g2aps_accepts_cumulative_osl_but_rejects_unimplemented_variants(self):
        self.assertIsNone(_validate_dataset_variant(
            'G2APS', 'osl_cumulative_trajectory', None))
        with self.assertRaisesRegex(ValueError, 'G2APS'):
            _validate_dataset_variant('G2APS', 'e2c', None)
        with self.assertRaisesRegex(ValueError, 'G2APS'):
            _validate_dataset_variant('G2APS', 'osl_cumulative_trajectory', 'e2')

    def test_paths_resolves_g2aps_root(self):
        paths = _paths({
            'g2aps': {'root': '/tmp/g2aps-root'},
            'cucps': {'repo': 'external/CUCPS_official'},
        })
        self.assertEqual(paths[('g2aps', 'root')], Path('/tmp/g2aps-root'))

    def test_parses_camera_sequence_and_frame_number(self):
        self.assertEqual(
            parse_g2aps_image_name('D7_30_000165.jpg'),
            ('D7_30', 165),
        )
        with self.assertRaisesRegex(ValueError, 'Invalid G2APS image name'):
            parse_g2aps_image_name('c3s1_000165.jpg')

    def test_adapter_keeps_official_rows_and_skips_missing_train_frames_safely(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image_root = root / 'Image' / 'SSM'
            image_root.mkdir(parents=True)
            for name in _FakeCUHKDataset.names:
                if name != 'S1_20_000007.jpg':
                    (image_root / name).touch()

            dataset_class = make_g2aps_dataset(_FakeCUHKDataset)
            dataset = dataset_class(str(root), transforms=None, mode='train')

            self.assertEqual(dataset.imgs, sorted(_FakeCUHKDataset.names))
            self.assertEqual(dataset.excluded_missing_images, ['S1_20_000007.jpg'])
            self.assertEqual(len(dataset.record), len(_FakeCUHKDataset.names) - 1)
            self.assertEqual(dataset.data_info[0], tuple(range(1, len(dataset.record) + 1)))
            self.assertEqual(dataset.data_info[3], tuple(range(1, len(dataset.record) + 1)))
            self.assertEqual(
                [record['imcnt'][0] for record in dataset.record],
                list(range(1, len(dataset.record) + 1)),
            )
            by_name = {record['im_name']: record for record in dataset.record}
            self.assertEqual(by_name['D1_20_000000.jpg']['sequence_id'], 'D1_20')
            self.assertEqual(by_name['D1_20_000000.jpg']['frame_interval'], 15)
            self.assertEqual(by_name['S1_20_000014.jpg']['frame_interval'], 7)

            pairs = next_frame_indices(dataset.record)
            named_pairs = {
                (dataset.record[source]['im_name'], dataset.record[destination]['im_name'])
                for source, destination in pairs.items()
            }
            self.assertEqual(named_pairs, {
                ('D1_20_000000.jpg', 'D1_20_000015.jpg'),
                ('D1_20_000015.jpg', 'D1_20_000030.jpg'),
                ('S1_20_000014.jpg', 'S1_20_000021.jpg'),
            })

    def test_train_subset_does_not_reduce_official_test_or_probe_records(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image_root = root / 'Image' / 'SSM'
            image_root.mkdir(parents=True)
            for name in _FakeCUHKDataset.names:
                (image_root / name).touch()

            dataset_class = make_g2aps_dataset(
                _FakeCUHKDataset, train_subset_fraction=0.5, train_subset_seed=17)
            train = dataset_class(str(root), transforms=None, mode='train')
            test = dataset_class(str(root), transforms=None, mode='test')
            probe = dataset_class(str(root), transforms=None, mode='probe')

            self.assertEqual(len(train.record), 4)
            self.assertEqual(len(train.data_info[0]), 4)
            self.assertEqual(len(test.record), len(_FakeCUHKDataset.names))
            self.assertEqual(len(probe.record), len(_FakeCUHKDataset.names))

    def test_subset_uses_full_sequence_cadence_not_sampled_gap(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image_root = root / 'Image' / 'SSM'
            image_root.mkdir(parents=True)
            for name in _IrregularFakeCUHKDataset.names:
                (image_root / name).touch()

            dataset_class = make_g2aps_dataset(
                _IrregularFakeCUHKDataset, train_subset_fraction=0.5,
                train_subset_seed=1)
            dataset = dataset_class(str(root), transforms=None, mode='train')

            self.assertEqual(
                [record['im_name'] for record in dataset.record],
                ['D1_20_000015.jpg', 'D1_20_000600.jpg'],
            )
            self.assertEqual(
                {record['frame_interval'] for record in dataset.record}, {15})
            self.assertEqual(next_frame_indices(dataset.record), {})

    def test_adapter_does_not_silently_drop_missing_test_images(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image_root = root / 'Image' / 'SSM'
            image_root.mkdir(parents=True)
            dataset_class = make_g2aps_dataset(_FakeCUHKDataset)

            with self.assertRaisesRegex(FileNotFoundError, 'G2APS test image is missing'):
                dataset_class(str(root), transforms=None, mode='test')


if __name__ == '__main__':
    unittest.main()
