"""Load the supplied per-sequence JSONL annotations without re-splitting."""
import json
import math
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from .pose import load_cache, pose_key
from .segmentation import SegmentationCache, image_key

class AnnotationDataset(Dataset):
    def __init__(self, root, sequences, split, size=(384, 640), person_crop=None, sample_fps=None, pose_cache=None, shuffle_pose=False, semantic_cache=None, semantic_metadata=None):
        if split not in ('train', 'val'):
            raise ValueError(f'Invalid split: {split}')
        if sample_fps is not None and (split != 'train' or sample_fps <= 0):
            raise ValueError('sample_fps must be positive and applies only to training')
        self.size = size
        self.person_crop = person_crop
        self.records = []
        for sequence in sequences:
            path = Path(root) / sequence / f'{split}.jsonl'
            with path.open() as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip(): continue
                    record = json.loads(line)
                    if record['sequence'] != sequence:
                        raise ValueError(f'{path}:{line_number}: unexpected sequence')
                    if sample_fps is not None:
                        seconds = record['time_delta_seconds']
                        fps = (record['target_frame'] - record['frame']) / seconds if seconds > 0 else 0
                        if fps < sample_fps:
                            raise ValueError(f'{path}:{line_number}: invalid time delta or sample FPS exceeds source FPS')
                        frame = record['frame']
                        if math.floor((frame - 1) * sample_fps / fps) == math.floor((frame - 2) * sample_fps / fps):
                            continue
                    self.records.append(record)
        self.poses = load_cache(pose_cache) if pose_cache else None
        self.pose_keys = [pose_key(record) for record in self.records] if self.poses is not None else None
        if self.pose_keys is not None:
            missing = sum(key not in self.poses for key in self.pose_keys)
            if missing: raise ValueError(f'Pose cache is missing {missing} records: {pose_cache}')
            if shuffle_pose:
                self.pose_keys = list(np.random.default_rng(42).permutation(self.pose_keys))
        self.semantic_cache = semantic_cache
        self.semantic_metadata = semantic_metadata
        self._semantic_reader = None
        self._semantic_pid = None
        if semantic_cache:
            cache = SegmentationCache(semantic_cache, semantic_metadata)
            missing = {image_key(record) for record in self.records} - cache.keys()
            cache.close()
            if missing: raise ValueError(f'Semantic cache missing {len(missing)} images: {semantic_cache}')
        if not self.records:
            raise ValueError(f'No records in {split} annotations')

    def __len__(self): return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        w, h = record['image_size']; oh, ow = self.size
        scale = min(ow / w, oh / h); nw, nh = round(w * scale), round(h * scale)
        px, py = (ow - nw) // 2, (oh - nh) // 2; sx, sy = nw / w, nh / h
        image = Image.open(record['image_path']).convert('RGB')
        if image.size != (w, h): raise ValueError(f'Image size mismatch: {record["image_path"]}')
        person_tensor = None
        if self.person_crop is not None:
            x, y, bw, bh = record['bbox_xywh']; factor = self.person_crop['scale']
            cx, cy = x + bw / 2, y + bh / 2
            left, top = math.floor(cx-bw*factor/2), math.floor(cy-bh*factor/2)
            right, bottom = math.ceil(cx+bw*factor/2), math.ceil(cy+bh*factor/2)
            crop = image.crop((left, top, right, bottom))
            ch, cw = self.person_crop['size']; ratio = min(cw/crop.width, ch/crop.height)
            rw, rh = max(1, round(crop.width*ratio)), max(1, round(crop.height*ratio))
            crop = crop.resize((rw, rh), Image.Resampling.BILINEAR)
            crop_canvas = Image.new('RGB', (cw, ch)); crop_canvas.paste(crop, ((cw-rw)//2, (ch-rh)//2))
            person = np.asarray(crop_canvas, dtype=np.float32) / 255
            person = (person - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
            person_tensor = torch.from_numpy(person.transpose(2, 0, 1).copy())
        image = image.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new('RGB', (ow, oh)); canvas.paste(image, (px, py))
        a = np.asarray(canvas, dtype=np.float32) / 255
        a = (a - np.array([.485, .456, .406], np.float32)) / np.array([.229, .224, .225], np.float32)
        x, y, bw, bh = record['bbox_xywh']; tx, ty = record['target_bottom_center_xy']
        # The image heatmap cannot represent a point outside the image: train and
        # NLL at its nearest image boundary, but retain the true point for FDE.
        clipped_x = min(max(tx, 0), w - 1); clipped_y = min(max(ty, 0), h - 1)
        result = {'image': torch.from_numpy(a.transpose(2, 0, 1).copy()),
                'bbox': torch.tensor([x*sx+px, y*sy+py, (x+bw)*sx+px, (y+bh)*sy+py]),
                'target': torch.tensor([clipped_x*sx+px, clipped_y*sy+py]),
                'original_target': torch.tensor([tx, ty]),
                'original_foot': torch.tensor([x+bw/2, y+bh]), 'height': torch.tensor(bh),
                'scale': torch.tensor([sx, sy]), 'offset': torch.tensor([px, py]),
                'sequence': record['sequence'], 'frame': record['frame'],
                'person': record['person_id'], 'path': record['image_path'],
                'mid': torch.tensor([float('nan'), float('nan')])}
        if 'trajectory_xy' in record:
            points = np.asarray(record['trajectory_xy'], dtype=np.float32)
            times = np.asarray(record['trajectory_times_ms'], dtype=np.int64)
            if points.shape != (11, 2) or times.shape != (11,) or not np.isfinite(points).all():
                raise ValueError('Expected 11 valid trajectory points and timestamps')
            clipped = points.copy()
            clipped[:, 0] = clipped[:, 0].clip(0, w-1)
            clipped[:, 1] = clipped[:, 1].clip(0, h-1)
            clipped = clipped * np.array([sx, sy], np.float32) + np.array([px, py], np.float32)
            original = points * np.array([sx, sy], np.float32) + np.array([px, py], np.float32)
            result['trajectory'] = torch.from_numpy(clipped)
            result['trajectory_unclipped'] = torch.from_numpy(original)
            result['trajectory_original'] = torch.from_numpy(points.copy())
            result['trajectory_visible'] = torch.from_numpy((points[:,0] >= 0) & (points[:,0] < w) & (points[:,1] >= 0) & (points[:,1] < h))
            result['trajectory_times_ms'] = torch.from_numpy(times.copy())
        if person_tensor is not None: result['person_crop'] = person_tensor
        if self.semantic_cache:
            import os
            if self._semantic_pid != os.getpid():
                self._semantic_reader = SegmentationCache(self.semantic_cache, self.semantic_metadata)
                self._semantic_pid = os.getpid()
            result['semantic'] = torch.from_numpy(self._semantic_reader.get(image_key(record)))
        if self.poses is not None: result['pose'] = torch.from_numpy(self.poses[self.pose_keys[index]].copy())
        return result
