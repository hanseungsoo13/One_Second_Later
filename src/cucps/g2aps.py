"""G2APS adapter for the official CUHK-SYSU-style CUCPS data interface."""

from collections import Counter, defaultdict
from pathlib import Path
import re

import numpy as np


_G2APS_IMAGE = re.compile(r"([DS]\d+_\d+)_(\d+)\.jpg$")


def _sequence_frame_intervals(image_names):
    """Infer each sequence's modal cadence from the complete image list."""
    by_sequence = defaultdict(list)
    for name in image_names:
        sequence, frame_number = parse_g2aps_image_name(name)
        by_sequence[sequence].append(frame_number)

    intervals = {}
    for sequence, frame_numbers in by_sequence.items():
        frames = sorted(frame_numbers)
        gaps = [right - left for left, right in zip(frames, frames[1:])]
        if gaps:
            counts = Counter(gaps)
            max_count = max(counts.values())
            intervals[sequence] = min(
                gap for gap, count in counts.items() if count == max_count)
        else:
            intervals[sequence] = 0
    return intervals


def enable_truncated_image_recovery():
    """Allow Pillow to decode G2APS JPEGs with a short truncated tail."""
    from PIL import ImageFile

    ImageFile.LOAD_TRUNCATED_IMAGES = True


def parse_g2aps_image_name(name):
    """Return ``(camera/scenario stream, frame number)`` from a G2APS image name."""
    match = _G2APS_IMAGE.fullmatch(Path(name).name)
    if not match:
        raise ValueError(f"Invalid G2APS image name: {name}")
    return match.group(1), int(match.group(2))


def select_contiguous_g2aps_train_images(image_names, fraction=1.0, seed=0):
    """Select one deterministic contiguous training block from each sequence."""
    if not np.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('G2APS train subset fraction must be in (0, 1]')
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError('G2APS train subset seed must be a nonnegative integer')

    by_sequence = defaultdict(list)
    for name in image_names:
        sequence, frame_number = parse_g2aps_image_name(name)
        by_sequence[sequence].append((frame_number, name))

    rng = np.random.default_rng(int(seed))
    selected = []
    for sequence in sorted(by_sequence):
        frames = sorted(by_sequence[sequence])
        count = len(frames)
        if fraction == 1 or count <= 1:
            selected.extend(name for _, name in frames)
            continue

        selected_count = min(count, max(2, int(round(count * fraction))))
        start = int(rng.integers(0, count - selected_count + 1))
        selected.extend(name for _, name in frames[start:start + selected_count])

    return sorted(selected)


def make_g2aps_dataset(cuhk_sysu_dataset_class, train_subset_fraction=1.0,
                       train_subset_seed=0):
    """Bind G2APS split and sequence handling to CUCPS's CUHK-SYSU loader.

    G2APS uses the same ``Image/SSM`` and MAT annotation layout as CUHK-SYSU.
    Train images absent from a partially damaged archive are excluded and the
    per-instance memory indices are rebuilt. Missing official test/probe images
    are errors because silently dropping them would change TestG50.
    """

    class G2APS(cuhk_sysu_dataset_class):
        def _load_image_set_index(self):
            # The upstream CUHK loader subtracts pool images via set arithmetic.
            # Stable order makes training, frame pairing, and cache keys repeatable.
            names = sorted(super()._load_image_set_index())
            # Infer cadence before subsampling. Otherwise two retained frames that
            # straddle a missing-frame gap could be mistaken for adjacent frames.
            self.full_frame_intervals = _sequence_frame_intervals(names)
            selected = (select_contiguous_g2aps_train_images(
                names, train_subset_fraction, train_subset_seed)
                if self.mode == 'train' else names)
            self.train_subset_info = {
                'fraction': float(train_subset_fraction) if self.mode == 'train' else 1.0,
                'seed': int(train_subset_seed) if self.mode == 'train' else None,
                'policy': 'one_contiguous_block_per_sequence' if self.mode == 'train' else 'official_full_split',
                'source_image_count': len(names) if self.mode == 'train' else None,
                'selected_image_count': len(selected) if self.mode == 'train' else None,
            }
            if self.mode == 'train' and len(selected) != len(names):
                print(
                    f'G2APS train subset: {len(selected)}/{len(names)} images '
                    f'({train_subset_fraction:.0%}), seed={train_subset_seed}, '
                    'one contiguous block per sequence',
                    flush=True,
                )
            return selected

        def gt_roidb(self):
            records, data_info = super().gt_roidb()
            for record in records:
                sequence, frame_number = parse_g2aps_image_name(record['im_name'])
                record['sequence_id'] = sequence
                record['frame_number'] = frame_number
                record['frame_interval'] = self.full_frame_intervals[sequence]

            image_root = Path(self.data_path)
            missing = [record['im_name'] for record in records
                       if not (image_root / record['im_name']).is_file()]
            self.excluded_missing_images = []
            if missing and self.mode != 'train':
                raise FileNotFoundError(
                    f"G2APS test image is missing: {image_root / missing[0]}"
                )
            if not missing:
                return records, data_info

            self.excluded_missing_images = missing
            missing_set = set(missing)
            kept_records = [record for record in records
                            if record['im_name'] not in missing_set]
            rebuilt = [[], [], [], []]
            next_instance = 1
            for image_id, record in enumerate(kept_records, start=1):
                num_boxes = len(record['boxes'])
                record['cnt'] = list(range(next_instance, next_instance + num_boxes))
                record['imcnt'] = [image_id]
                next_instance += num_boxes
                rebuilt[0].extend(record['cnt'])
                rebuilt[1].extend(np.asarray(record['gt_pids'], dtype=np.int32).tolist())
                rebuilt[2].extend([record['im_name']] * num_boxes)
                rebuilt[3].extend([image_id] * num_boxes)

            print(
                f"G2APS: excluding {len(missing)} missing training image(s) from the supplied archive; "
                f"first missing: {', '.join(missing[:5])}",
                flush=True,
            )
            return kept_records, [tuple(values) for values in rebuilt]

        def load_probes(self):
            probes = super().load_probes()
            image_root = Path(self.data_path)
            for probe in probes:
                image_path = image_root / probe['im_name']
                if not image_path.is_file():
                    raise FileNotFoundError(f"G2APS test image is missing: {image_path}")
            return probes

    G2APS.__name__ = 'G2APS'
    return G2APS
