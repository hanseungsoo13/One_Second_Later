"""Python 3.7 compatible sparse OSL prior adapter for pinned DICL."""

from __future__ import print_function

import hashlib
import json
import os
import re

import numpy as np
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment


_FRAME_RE = re.compile(r"^((?:c\d+s\d+)|(?:[DS]\d+_\d+))_(\d+)\.jpg$")
_CACHE = {}


def _frame_name(value):
    value = value[0][0] if isinstance(value, np.ndarray) else value
    if isinstance(value, bytes):
        value = value.decode('utf-8')
    return str(value) + ('' if str(value).endswith('.jpg') else '.jpg')


def _load_prw_records(prw_root):
    """Recreate the exact CUCPS train-record layout used to make the cache."""
    names = loadmat(os.path.join(prw_root, 'frame_train.mat'))['img_index_train']
    records, next_id = [], 1
    for raw_name in names:
        name = _frame_name(raw_name)
        annotation = loadmat(os.path.join(prw_root, 'annotations', name + '.mat'))
        key = next((candidate for candidate in ('box_new', 'anno_file', 'anno_previous')
                    if candidate in annotation), None)
        if key is None:
            raise ValueError('No PRW boxes found for {}'.format(name))
        rois = np.asarray(annotation[key][:, 1:], dtype=np.float64).copy()
        np.clip(rois, 0, None, out=rois)
        rois[:, 2:] += rois[:, :2]
        boxes = rois.astype(np.int32)
        if not len(boxes):
            continue
        ids = list(range(next_id, next_id + len(boxes)))
        records.append({'name': name, 'boxes': boxes, 'cnt': ids})
        next_id += len(boxes)
    layout = '\n'.join('{}|{}|{}'.format(record['name'], record['boxes'].tolist(), record['cnt'])
                        for record in records)
    return records, hashlib.sha256(layout.encode('utf-8')).hexdigest()



def _load_g2aps_records(annotation_path):
    """Recreate the ordered CUCPS layout from prepared full-split boxes."""
    with open(annotation_path, 'r') as stream:
        payload = json.load(stream)
    images = payload['images']
    annotations = payload['annotations']
    if [int(a['id']) for a in annotations] != list(range(len(annotations))):
        raise ValueError('G2APS DICL annotation IDs must be contiguous and ordered')
    grouped = {int(image['id']): [] for image in images}
    for ann in annotations:
        grouped[int(ann['image_id'])].append(ann)
    records = []
    for image in images:
        items = grouped[int(image['id'])]
        boxes, ids = [], []
        for ann in items:
            x, y, w, h = [int(v) for v in ann['bbox']]
            boxes.append([x, y, x + w, y + h])
            ids.append(int(ann['id']) + 1)
        records.append({'name': image['file_name'],
                        'boxes': np.asarray(boxes, dtype=np.int32).reshape(-1, 4), 'cnt': ids})
    layout = '\n'.join('{}|{}|{}'.format(record['name'], record['boxes'].tolist(), record['cnt'])
                       for record in records)
    return records, hashlib.sha256(layout.encode('utf-8')).hexdigest()

def _box_iou(boxes_a, boxes_b):
    left_top = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    right_bottom = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(right_bottom - left_top, 0)
    intersection = wh[:, :, 0] * wh[:, :, 1]
    area_a = np.maximum(boxes_a[:, 2] - boxes_a[:, 0], 0) * np.maximum(
        boxes_a[:, 3] - boxes_a[:, 1], 0)
    area_b = np.maximum(boxes_b[:, 2] - boxes_b[:, 0], 0) * np.maximum(
        boxes_b[:, 3] - boxes_b[:, 1], 0)
    union = area_a[:, None] + area_b[None, :] - intersection
    return intersection / np.maximum(union, 1e-12)


def _load_cache(config):
    cache_path = os.path.realpath(config['cache_path'])
    dataset = str(config.get('dataset', 'prw')).lower()
    dataset_root = os.path.realpath(config['g2aps_root'] if dataset == 'g2aps' else config['prw_root'])
    annotation_path = os.path.realpath(config['annotation_file'])
    key = (cache_path, dataset, dataset_root, annotation_path)
    if key in _CACHE:
        return _CACHE[key]

    with np.load(cache_path, allow_pickle=False) as cache:
        row_ptr = np.asarray(cache['row_ptr'], dtype=np.int64)
        columns = np.asarray(cache['columns'], dtype=np.int64)
        scores = np.asarray(cache['scores'], dtype=np.float32)
        metadata = json.loads(str(cache['metadata'].item()))
    if row_ptr.ndim != 1 or len(row_ptr) < 2 or row_ptr[0] != 0:
        raise ValueError('Malformed temporal-prior row_ptr: {}'.format(cache_path))
    if row_ptr[-1] != len(columns) or len(columns) != len(scores):
        raise ValueError('Temporal-prior sparse arrays have inconsistent lengths')
    if np.any(np.diff(row_ptr) < 0) or np.any(columns < 0) or np.any(columns >= len(row_ptr) - 1):
        raise ValueError('Temporal-prior cache contains invalid row or column indices')
    if not np.all(np.isfinite(scores)) or np.any(scores < 0) or np.any(scores > 1):
        raise ValueError('Temporal-prior scores must be finite and in [0, 1]')

    if dataset == 'g2aps':
        if os.path.realpath(metadata.get('g2aps_root', '')) != dataset_root:
            raise ValueError('Temporal-prior cache belongs to a different G2APS root')
        records, layout_hash = _load_g2aps_records(annotation_path)
    elif dataset == 'prw':
        records, layout_hash = _load_prw_records(dataset_root)
    else:
        raise ValueError('Unsupported temporal-prior dataset: {}'.format(dataset))
    count = len(row_ptr) - 1
    if count != int(metadata.get('train_record_count', -1)) or count != sum(
            len(record['boxes']) for record in records):
        raise ValueError('Temporal-prior row count does not match train records')
    if layout_hash != metadata.get('train_layout_sha256'):
        raise ValueError('Temporal-prior cache was generated from a different train layout')

    with open(annotation_path, 'r') as stream:
        payload = json.load(stream)
    images = {int(image['id']): image['file_name'] for image in payload['images']}
    annotations = sorted(payload['annotations'], key=lambda annotation: int(annotation['id']))
    if len(annotations) != count or [int(a['id']) for a in annotations] != list(range(count)):
        raise ValueError('DICL train annotation ids must map contiguously to temporal-prior rows')

    rows_by_name = {}
    for instance_id, annotation in enumerate(annotations):
        name = images[int(annotation['image_id'])]
        x, y, width, height = [float(v) for v in annotation['bbox']]
        box = np.asarray([x, y, x + width, y + height], dtype=np.float64)
        rows_by_name.setdefault(name, []).append((instance_id, box))

    cache_to_dicl = np.full(count, -1, dtype=np.int64)
    image_id_by_instance = np.full(count, -1, dtype=np.int64)
    frame_by_instance = [None] * count
    image_ids_by_name = {name: image_id for image_id, name in images.items()}
    for record in records:
        candidates = rows_by_name.get(record['name'], [])
        if len(candidates) != len(record['boxes']):
            raise ValueError('DICL and OSL annotation counts differ for {}'.format(record['name']))
        if record['name'] not in image_ids_by_name:
            raise ValueError('DICL train JSON is missing frame {}'.format(record['name']))
        candidate_boxes = np.asarray([item[1] for item in candidates], dtype=np.float64)
        iou = _box_iou(np.asarray(record['boxes'], dtype=np.float64), candidate_boxes)
        source_indices, target_indices = linear_sum_assignment(1.0 - iou)
        if len(source_indices) != len(record['boxes']) or np.min(iou[source_indices, target_indices]) < 0.85:
            raise ValueError('Cannot align DICL annotations to OSL cache rows for {}'.format(record['name']))
        for source_index, target_index in zip(source_indices, target_indices):
            prior_id = int(record['cnt'][source_index]) - 1
            dicl_id = int(candidates[target_index][0])
            cache_to_dicl[prior_id] = dicl_id
            image_id_by_instance[dicl_id] = image_ids_by_name[record['name']]
            frame_by_instance[dicl_id] = record['name']
    if np.any(cache_to_dicl < 0) or len(set(cache_to_dicl.tolist())) != count:
        raise ValueError('Temporal-prior cache rows do not map one-to-one to DICL instances')

    prior_rows = [None] * count
    for source in range(count):
        begin, end = int(row_ptr[source]), int(row_ptr[source + 1])
        source_dicl = int(cache_to_dicl[source])
        mapped_columns = cache_to_dicl[columns[begin:end]]
        prior_rows[source_dicl] = (mapped_columns, scores[begin:end].copy())
    result = (prior_rows, image_id_by_instance, frame_by_instance)
    _CACHE[key] = result
    return result


def _build_mutual_graph(prior_rows, features, frame_names, config):
    location_weight = float(config.get('location_weight', 0.25))
    min_appearance = float(config.get('min_appearance', 0.25))
    min_combined = float(config.get('min_combined', 0.35))
    min_margin = float(config.get('min_margin', 0.03))
    max_gap = int(config.get('max_frame_gap', 50))
    if not 0 <= location_weight <= 1 or min_margin < 0 or max_gap < 1:
        raise ValueError('Invalid temporal-prior matching settings')

    pair_groups = {}
    for source, (destinations, scores) in enumerate(prior_rows):
        if len(destinations) != len(scores):
            raise ValueError('Prior columns and scores do not align')
        source_match = _FRAME_RE.match(frame_names[source])
        if not source_match:
            raise ValueError('Invalid temporal frame name: {}'.format(frame_names[source]))
        kept = []
        for destination, score in zip(destinations, scores):
            destination = int(destination)
            target_match = _FRAME_RE.match(frame_names[destination])
            if not target_match or target_match.group(1) != source_match.group(1):
                continue
            gap = int(target_match.group(2)) - int(source_match.group(2))
            if 0 < gap <= max_gap and float(score) > 0:
                kept.append((destination, float(score)))
        if not kept:
            continue
        by_target_frame = {}
        for destination, score in kept:
            by_target_frame.setdefault(frame_names[destination], []).append((destination, score))
        for target_frame, frame_edges in by_target_frame.items():
            destinations = np.asarray([item[0] for item in frame_edges], dtype=np.int64)
            scores = np.asarray([item[1] for item in frame_edges], dtype=np.float32)
            pair = (frame_names[source], target_frame)
            pair_groups.setdefault(pair, []).append((source, destinations, scores))

    graph = [dict() for _ in prior_rows]
    for entries in pair_groups.values():
        reverse_candidates = {}
        row_values = []
        for source, destinations, locations in entries:
            appearance = np.dot(features[destinations], features[source]).astype(np.float32)
            combined = (1.0 - location_weight) * appearance + location_weight * locations
            best = int(np.argmax(combined))
            row_values.append((source, destinations, appearance, combined, best))
            for index, destination in enumerate(destinations):
                reverse_candidates.setdefault(int(destination), []).append(
                    (source, float(combined[index]), index))
        for source, destinations, appearance, combined, best in row_values:
            destination = int(destinations[best])
            options = reverse_candidates[destination]
            reverse_best = max(options, key=lambda item: item[1])[0]
            if reverse_best != source:
                continue
            row_margin = (float('inf') if len(combined) < 2 else
                          float(combined[best] - np.partition(combined, -2)[-2]))
            source_options = [item[1] for item in options]
            reverse_margin = (float('inf') if len(source_options) < 2 else
                              float(combined[best] - np.partition(np.asarray(source_options), -2)[-2]))
            if (appearance[best] < min_appearance or combined[best] < min_combined or
                    row_margin < min_margin or reverse_margin < min_margin):
                continue
            weight = float(np.clip(combined[best], 0.0, 1.0))
            graph[source][destination] = weight
            graph[destination][source] = weight
    return graph


def _apply_direct_distance(distance, prior_rows, frame_names, config):
    """Subtract cached location scores from valid same-segment pairs symmetrically."""
    weight = float(config.get('lambda_osl', 0.03))
    max_gap = int(config.get('max_frame_gap', 50))
    if weight < 0 or max_gap < 1:
        raise ValueError('lambda_osl must be nonnegative and max_frame_gap positive')

    pair_totals = {}
    for source, (destinations, scores) in enumerate(prior_rows):
        source_match = _FRAME_RE.match(frame_names[source])
        if not source_match:
            raise ValueError('Invalid temporal frame name: {}'.format(frame_names[source]))
        for destination, score in zip(destinations, scores):
            destination = int(destination)
            target_match = _FRAME_RE.match(frame_names[destination])
            if not target_match or target_match.group(1) != source_match.group(1):
                continue
            gap = int(target_match.group(2)) - int(source_match.group(2))
            score = float(score)
            if gap <= 0 or gap > max_gap or score <= 0:
                continue
            pair = (min(source, destination), max(source, destination))
            total, count = pair_totals.get(pair, (0.0, 0))
            pair_totals[pair] = (total + score, count + 1)

    for (left, right), (total, count) in pair_totals.items():
        location_score = total / count
        base_distance = 0.5 * (float(distance[left, right]) + float(distance[right, left]))
        corrected = max(0.0, base_distance - weight * location_score)
        distance[left, right] = corrected
        distance[right, left] = corrected
    np.fill_diagonal(distance, 0.0)
    print('OSL direct distance: pairs={}, lambda_osl={}, max_frame_gap={}'.format(
        len(pair_totals), weight, max_gap))
    return distance


def apply_temporal_prior(distance, features, image_ids, config):
    """Apply sparse, symmetric OSL positive/negative adjustments in place."""
    if not config or not config.get('enabled', False):
        return distance
    prior_rows, expected_image_ids, frame_names = _load_cache(config)
    size = len(prior_rows)
    if distance.shape != (size, size) or features.shape[0] != size:
        raise ValueError('DICL feature/distance rows do not match the prior cache')
    memory_image_ids = np.asarray(image_ids).reshape(-1)
    if len(memory_image_ids) != size:
        raise ValueError('DICL memory image IDs do not align with temporal-prior rows')
    method = str(config.get('method', 'mutual_graph'))
    if method == 'direct_distance':
        return _apply_direct_distance(distance, prior_rows, frame_names, config)
    if method != 'mutual_graph':
        raise ValueError('Temporal-prior method must be direct_distance or mutual_graph')
    mode = str(config.get('mode', 'both'))
    if mode not in ('positive', 'negative', 'both'):
        raise ValueError('Temporal-prior mode must be positive, negative, or both')
    positive_weight = float(config.get('positive_weight', 0.03))
    negative_weight = float(config.get('negative_weight', 0.03))
    min_negative_confidence = float(config.get('min_negative_confidence', 0.45))
    if positive_weight < 0 or negative_weight < 0 or min_negative_confidence < 0:
        raise ValueError('Temporal-prior distance weights must be nonnegative')

    features = features.detach().cpu().numpy() if hasattr(features, 'detach') else np.asarray(features)
    graph = _build_mutual_graph(prior_rows, features, frame_names, config)
    positives = set()
    negatives = {}
    image_groups = {}
    for instance, image_id in enumerate(expected_image_ids):
        image_groups.setdefault(int(image_id), []).append(instance)
    if mode in ('positive', 'both'):
        for source, neighbors in enumerate(graph):
            for destination, confidence in neighbors.items():
                if source < destination:
                    positives.add((source, destination))
                    distance[source, destination] = max(
                        0.0, float(distance[source, destination]) - positive_weight * confidence)
                    distance[destination, source] = distance[source, destination]
    if mode in ('negative', 'both'):
        for source, neighbors in enumerate(graph):
            for destination, confidence in neighbors.items():
                if confidence < min_negative_confidence:
                    continue
                source_peers = image_groups[int(expected_image_ids[source])]
                dest_peers = image_groups[int(expected_image_ids[destination])]
                for peer in dest_peers:
                    if peer != destination and peer != source:
                        pair = (min(source, peer), max(source, peer))
                        negatives[pair] = max(negatives.get(pair, 0.0), confidence)
                for peer in source_peers:
                    if peer != source and peer != destination:
                        pair = (min(destination, peer), max(destination, peer))
                        negatives[pair] = max(negatives.get(pair, 0.0), confidence)
        for (left, right), confidence in negatives.items():
            if (left, right) in positives:
                continue
            distance[left, right] = min(
                1.0, float(distance[left, right]) + negative_weight * confidence)
            distance[right, left] = distance[left, right]
    print('OSL prior: mode={}, mutual_pairs={}, negative_pairs={}, max_frame_gap={}'.format(
        mode, len(positives), len(negatives), int(config.get('max_frame_gap', 50))))
    return distance
