"""Helpers for scoring the one-second channel of multi-horizon OSL maps."""
import re

import numpy as np


ONE_SECOND_CHANNEL = 1  # Horizons are 0.6s, 1.0s, 1.4s, and 2.0s.
_PRW_FRAME = re.compile(r"^(c\d+s\d+)_(\d+)$")


def one_second_channel(logits):
    """Return the 1.0s map while preserving the channel dimension."""
    if logits.ndim != 4 or logits.shape[1] != 4:
        raise ValueError("Expected four horizon heatmaps")
    return logits[:, ONE_SECOND_CHANNEL:ONE_SECOND_CHANNEL + 1]


def _parse_frame_name(name):
    name = str(name)
    if name.endswith(".jpg"):
        name = name[:-4]
    match = _PRW_FRAME.fullmatch(name)
    if not match:
        raise ValueError(f"Invalid PRW frame name: {name}")
    return match.group(1), int(match.group(2))


def build_prw_pairs(frame_names, boxes_by_frame, frame_gap=25):
    """Build exact-gap same-ID pairs from PRW boxes in the supplied split.

    PRW annotation rows are ``[person_id, x, y, width, height]``. Unknown IDs
    (negative values) and invalid boxes are excluded. A pair is emitted only
    when both frames belong to the supplied frame split and differ by exactly
    ``frame_gap`` video frames within the same camera segment.
    """
    if frame_gap <= 0:
        raise ValueError("frame_gap must be positive")

    normalized = {}
    by_position = {}
    for raw_name in frame_names:
        name = str(raw_name)
        if name.endswith(".jpg"):
            name = name[:-4]
        segment, number = _parse_frame_name(name)
        normalized[name] = (segment, number)
        by_position[(segment, number)] = name

    pairs = []
    for source_name in normalized:
        segment, number = normalized[source_name]
        target_name = by_position.get((segment, number + frame_gap))
        if target_name is None:
            continue
        source_rows = _rows(boxes_by_frame.get(source_name, ()))
        target_rows = _rows(boxes_by_frame.get(target_name, ()))
        target_by_id = {}
        for row in target_rows:
            person_id, x, y, width, height = map(float, row)
            if person_id <= 0 or width <= 0 or height <= 0 or not np.isfinite(row).all():
                continue
            target_by_id.setdefault(int(person_id), []).append(
                [x, y, width, height]
            )
        for row in source_rows:
            person_id, x, y, width, height = map(float, row)
            if person_id <= 0 or width <= 0 or height <= 0 or not np.isfinite(row).all():
                continue
            for target_box in target_by_id.get(int(person_id), ()):
                tx, ty, tw, th = target_box
                pairs.append({
                    "source_frame": source_name,
                    "target_frame": target_name,
                    "person_id": int(person_id),
                    "bbox_xywh": [x, y, width, height],
                    "target_bbox_xywh": target_box,
                    "target_bottom_center_xy": [tx + tw / 2, ty + th],
                })
    return pairs


def prw_annotation_rows(annotation):
    """Read the box matrix key used by either PRW annotation export."""
    for key in ("box_new", "anno_file", "anno_previous"):
        if key in annotation:
            return _rows(annotation[key])
    raise ValueError("PRW MAT file has no recognized annotation matrix")


def _rows(boxes):
    rows = np.asarray(boxes, dtype=np.float64)
    if rows.size == 0:
        return np.empty((0, 5), dtype=np.float64)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    if rows.ndim != 2 or rows.shape[1] != 5:
        raise ValueError("Expected PRW annotation rows with five columns")
    return rows
