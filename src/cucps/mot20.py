"""MOT20 adapter for the CUCPS person-search data interface."""

from collections import defaultdict
from pathlib import Path

import numpy as np


def make_mot20_dataset(prw_dataset_class, root, train_sequences, holdout_sequences):
    """Create a PRW-compatible MOT20 dataset class bound to one split config.

    MOT20 identities are local to a sequence. This adapter maps each
    ``(sequence, track_id)`` pair to a contiguous positive identity and samples
    one frame per second, starting at frame 1 in each sequence.
    """
    root = Path(root).expanduser().resolve()
    train_sequences = tuple(train_sequences)
    holdout_sequences = tuple(holdout_sequences)

    class MOT20(prw_dataset_class):
        def __init__(self, _root, transforms, mode="train"):
            if mode not in ("train", "test", "probe"):
                raise ValueError(f"Unsupported MOT20 mode: {mode}")
            self.mot20_root = root
            self.sequence_names = train_sequences if mode == "train" else holdout_sequences
            self._sequence_data = {}
            self._records_by_name = None
            super().__init__(str(root), transforms, mode=mode)

        def get_data_path(self):
            return str(self.mot20_root / "MOT20" / "train")

        def _read_sequence(self, sequence):
            if sequence in self._sequence_data:
                return self._sequence_data[sequence]

            image_sequence = self.mot20_root / "MOT20" / "train" / sequence
            label_sequence = self.mot20_root / "MOT20Labels" / "train" / sequence
            seqinfo = image_sequence / "seqinfo.ini"
            gt_path = label_sequence / "gt" / "gt.txt"
            if not seqinfo.is_file() or not gt_path.is_file():
                raise FileNotFoundError(
                    f"Missing MOT20 sequence metadata or GT for {sequence}: "
                    f"{seqinfo}, {gt_path}"
                )

            info = {}
            for line in seqinfo.read_text().splitlines():
                if "=" in line:
                    key, value = line.split("=", 1)
                    info[key.strip()] = value.strip()
            fps = int(info["frameRate"])
            length = int(info["seqLength"])
            width, height = int(info["imWidth"]), int(info["imHeight"])

            by_frame = defaultdict(list)
            for line_number, line in enumerate(gt_path.read_text().splitlines(), 1):
                fields = line.split(",")
                if len(fields) < 8:
                    raise ValueError(f"Malformed MOT20 GT row {gt_path}:{line_number}")
                frame, track_id = int(float(fields[0])), int(float(fields[1]))
                x, y, box_width, box_height = map(float, fields[2:6])
                confidence, category = float(fields[6]), int(float(fields[7]))
                if category != 1 or confidence <= 0 or box_width <= 0 or box_height <= 0:
                    continue
                x1 = max(0.0, min(float(width), x))
                y1 = max(0.0, min(float(height), y))
                x2 = max(0.0, min(float(width), x + box_width))
                y2 = max(0.0, min(float(height), y + box_height))
                if x2 <= x1 or y2 <= y1:
                    continue
                by_frame[frame].append((track_id, (x1, y1, x2, y2)))

            sampled_frames = range(1, length + 1, fps)
            selected_ids = sorted({
                track_id
                for frame in sampled_frames
                for track_id, _ in by_frame.get(frame, ())
            })
            pid_map = {track_id: index + 1 for index, track_id in enumerate(selected_ids)}
            self._sequence_data[sequence] = {
                "fps": fps,
                "length": length,
                "by_frame": by_frame,
                "pid_map": pid_map,
            }
            return self._sequence_data[sequence]

        def _load_image_set_index(self):
            self._records_by_name = {}
            image_names = []
            next_instance_id = 1
            image_count = 1
            identity_offset = 0
            for sequence in self.sequence_names:
                data = self._read_sequence(sequence)
                image_dir = Path(self.get_data_path()) / sequence / "img1"
                for frame in range(1, data["length"] + 1, data["fps"]):
                    # CUCPS joins ``data_path`` and ``im_name`` directly. MOT20
                    # stores frames under each sequence's ``img1`` directory.
                    im_name = f"{sequence}/img1/{frame:06d}.jpg"
                    image_path = image_dir / f"{frame:06d}.jpg"
                    if not image_path.is_file():
                        raise FileNotFoundError(f"Missing sampled MOT20 frame: {image_path}")

                    boxes, pids = [], []
                    for track_id, box in data["by_frame"].get(frame, ()):
                        boxes.append(box)
                        pids.append(identity_offset + data["pid_map"][track_id])
                    if not boxes:
                        continue

                    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
                    pids = np.asarray(pids, dtype=np.int32)
                    count = len(pids)
                    record = {
                        "im_name": im_name,
                        "sequence_id": sequence,
                        "frame_number": frame,
                        "frame_interval": data["fps"],
                        "imcnt": [image_count],
                        "boxes": boxes,
                        "gt_pids": pids,
                        "cnt": list(range(next_instance_id, next_instance_id + count)),
                        "flipped": False,
                        "cam_id": 0,
                    }
                    self._records_by_name[im_name] = record
                    image_names.append(im_name)
                    next_instance_id += count
                    image_count += 1
                identity_offset += len(data["pid_map"])
            return image_names

        def gt_roidb(self):
            records = [self._records_by_name[name] for name in self.imgs]
            total_cnt, total_pid, total_imid, total_imcnt = [], [], [], []
            for record in records:
                total_cnt.extend(record["cnt"])
                total_pid.extend(record["gt_pids"].tolist())
                total_imid.extend([record["im_name"]] * len(record["cnt"]))
                total_imcnt.extend(record["imcnt"] * len(record["cnt"]))
            data_info = (
                tuple(total_cnt), tuple(total_pid), tuple(total_imid), tuple(total_imcnt)
            )
            return records, data_info

        def _adapt_pid_to_cls(self, label_pids, upid=5555):
            return label_pids

        def load_probes(self):
            first_by_identity = {}
            sampled_frame_counts = defaultdict(int)
            for record in self._records_by_name.values():
                for box, pid in zip(record["boxes"], record["gt_pids"]):
                    pid = int(pid)
                    first_by_identity.setdefault(pid, (record["im_name"], box))
                    sampled_frame_counts[pid] += 1
            return [
                {
                    "im_name": im_name,
                    "boxes": box[np.newaxis, :],
                    "gt_pids": np.asarray([pid], dtype=np.int32),
                    "flipped": False,
                    "cam_id": 0,
                }
                for pid, (im_name, box) in sorted(first_by_identity.items())
                # PRW's evaluator assumes every probe identity has at least
                # one positive in the gallery after its own image is removed.
                # At 1 FPS, MOT20 can contain identities visible in only one
                # sampled frame, so those cannot form a valid search query.
                if sampled_frame_counts[pid] >= 2
            ]

        def _get_cam_id(self, im_name):
            return 0

    return MOT20
