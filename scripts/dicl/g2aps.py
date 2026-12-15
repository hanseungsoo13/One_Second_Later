#!/usr/bin/env python
"""Prepare G2APS COCO annotations and run DICL using the TestG50 protocol."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile
from scipy.io import loadmat
import yaml

from run import environment_python

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from cucps.g2aps import select_contiguous_g2aps_train_images


def skip_missing_image(path, train):
    if train:
        return True
    raise FileNotFoundError('G2APS test image is missing: {}'.format(path))


def records_to_coco(records):
    images, annotations = [], []
    for image_id, (name, width, height, boxes) in enumerate(records):
        images.append(dict(id=image_id, file_name=name, width=int(width), height=int(height)))
        for box in boxes:
            x, y, w, h = [int(v) for v in box]
            if w <= 0 or h <= 0:
                continue
            annotations.append(dict(id=len(annotations), image_id=image_id, category_id=1,
                                    bbox=[x, y, w, h], area=w * h, iscrowd=0))
    return dict(images=images, annotations=annotations,
                categories=[dict(id=1, name='person', supercategory='object')])


def prepare(root, destination, subset_fraction=1.0, subset_seed=0):
    root, destination = Path(root).resolve(), Path(destination).resolve()
    image_root = root / 'Image' / 'SSM'
    annotation_root = root / 'annotation'
    pool = [str(item[0]) for item in loadmat(str(annotation_root / 'pool.mat'))['pool'].squeeze()]
    entries = loadmat(str(annotation_root / 'Images.mat'))['Img'].squeeze()
    boxes_by_name = {}
    for name, _, boxes in entries:
        name = str(name[0])
        boxes = np.asarray([b[0] for b in boxes[0]]).reshape(-1, 4)
        boxes_by_name[name] = boxes[(boxes[:, 2] > 0) & (boxes[:, 3] > 0)].astype(np.int32)
    pool_set = set(pool)
    if len(pool_set) != len(pool) or not pool_set.issubset(boxes_by_name):
        raise ValueError('G2APS pool has duplicate or unknown images')
    train_names = sorted(set(boxes_by_name) - pool_set)
    train_names = select_contiguous_g2aps_train_images(train_names, subset_fraction, subset_seed)
    splits = {'train': train_names, 'test': pool}
    ImageFile.LOAD_TRUNCATED_IMAGES = True
    results, excluded = {}, []
    for split, names in splits.items():
        records = []
        for name in names:
            path = image_root / name
            if not path.is_file():
                if skip_missing_image(path, split == 'train'):
                    excluded.append(name)
                    continue
            with Image.open(str(path)) as image:
                width, height = image.size
            records.append((name, width, height, boxes_by_name[name]))
        results[split] = records_to_coco(records)
        if not results[split]['images'] or not results[split]['annotations']:
            raise ValueError('G2APS {} split has no usable annotations'.format(split))
    destination.mkdir(parents=True, exist_ok=True)
    for split, payload in results.items():
        (destination / (split + '.json')).write_text(json.dumps(payload), encoding='utf-8')
    report = {'root': str(root), 'train_subset_fraction': subset_fraction,
              'train_subset_seed': subset_seed, 'excluded_train_images': excluded,
              'counts': {s: {'images': len(p['images']), 'annotations': len(p['annotations'])}
                         for s, p in results.items()}}
    (destination / 'manifest.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'counts': report['counts'], 'excluded_train_images': len(excluded)}, indent=2))


def overrides(settings, output):
    root = Path(settings['g2aps_root']).expanduser().resolve()
    anns = Path(settings['annotation_dir']).expanduser().resolve()
    image_root = root / 'Image' / 'SSM'
    manifest_path = anns / 'manifest.json'
    if not manifest_path.is_file():
        raise ValueError('Missing G2APS manifest; run prepare first')
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('root') != str(root) or
            manifest.get('train_subset_fraction') != settings.get('subset_fraction', 1.0) or
            manifest.get('train_subset_seed') != settings.get('subset_seed', 0)):
        raise ValueError('G2APS annotations do not match config; run prepare again')
    values = []
    for split in ('train', 'train_cluster', 'val', 'test'):
        annotation = anns / ('train.json' if split in ('train', 'train_cluster') else 'test.json')
        if not annotation.is_file():
            raise ValueError('Missing annotation {}; run prepare first'.format(annotation))
        values += ['data.{}.ann_file={}'.format(split, annotation),
                   'data.{}.img_prefix={}'.format(split, image_root)]
    with (anns / 'train.json').open(encoding='utf-8') as stream:
        train_annotations = json.load(stream)['annotations']
    count = len(train_annotations)
    if count != manifest.get('counts', {}).get('train', {}).get('annotations'):
        raise ValueError('G2APS train annotation count does not match manifest; run prepare again')
    if any(int(annotation['id']) != index for index, annotation in enumerate(train_annotations)):
        raise ValueError('G2APS train annotation IDs must be contiguous and ordered')
    values += ['model.roi_head.bbox_head.id_num={}'.format(count),
               'data.test.proposal_file={}'.format(root / 'annotation/test/train_test/TestG50.mat'),
               'data_root={}'.format(root), 'work_dir={}'.format(output),
               'data.samples_per_gpu={}'.format(settings['samples_per_gpu']),
               'data.workers_per_gpu={}'.format(settings['workers_per_gpu'])]
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'train', 'evaluate'))
    parser.add_argument('--config', default=str(ROOT / 'configs/dicl/g2aps_evaluate.yaml'))
    parser.add_argument('--checkpoint')
    args = parser.parse_args()
    with open(args.config) as f:
        settings = yaml.safe_load(f)
    if args.action == 'prepare':
        prepare(settings['g2aps_root'], settings['annotation_dir'],
                settings.get('subset_fraction', 1.0), settings.get('subset_seed', 0))
        return
    dicl_root = (ROOT / settings['dicl_root']).resolve()
    config = dicl_root / 'configs/dicl/cuhk_dicl.py'
    output = Path(settings['output_root']).expanduser().resolve() / datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    output.mkdir(parents=True, exist_ok=False)
    options = overrides(settings, output)
    python = environment_python('dicl')
    env = os.environ.copy()
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT / 'scripts/dicl'), str(dicl_root / 'mmcv'),
                                       str(dicl_root), env.get('PYTHONPATH', '')])
    if args.action == 'train':
        if settings.get('temporal_prior', {}).get('enabled', False):
            ann_file = Path(settings['annotation_dir']).expanduser().resolve() / 'train.json'
            from temporal_prior import _load_cache
            prior = dict(settings['temporal_prior'])
            prior.update({'dataset': 'g2aps', 'g2aps_root': str(Path(settings['g2aps_root']).expanduser().resolve()),
                          'annotation_file': str(ann_file),
                          'cache_path': str(Path(prior['cache_path']).expanduser().resolve())})
            _load_cache(prior)
            print('G2APS OSL cache and annotation layout verified', flush=True)
            options.extend('TEMPORAL_PRIOR.{}={}'.format(key, value) for key, value in prior.items())
        command = python + [str(ROOT / 'scripts/dicl/sparse_train.py'), str(config), '--cfg-options'] + options
        command += ['total_epochs={}'.format(settings['epochs']),
                    'PSEUDO_LABELS.min_samples={}'.format(settings.get('min_samples', 4))]
        cwd = dicl_root
        print('Run output: {}'.format(output), flush=True)
        (output / 'run.json').write_text(json.dumps({'command': command, 'settings': settings}, indent=2))
        subprocess.run(command, cwd=str(cwd), env=env, check=True)
    else:
        if not args.checkpoint or not Path(args.checkpoint).is_file():
            raise ValueError('A valid --checkpoint is required')
        source = (dicl_root / 'tools/test_personsearch.py').read_text()
        old = 'threshold=args.reid_threshold, gallery_size=100)'
        if source.count(old) != 1:
            raise ValueError('Unexpected upstream DICL evaluation code; cannot select TestG50')
        source = source.replace(old, 'threshold=args.reid_threshold, gallery_size=50)')
        with tempfile.TemporaryDirectory(prefix='dicl-g2aps-eval-') as tmp:
            evaluator = Path(tmp) / 'test_personsearch.py'
            evaluator.write_text(source)
            command = python + [str(evaluator), str(config), str(Path(args.checkpoint).resolve()),
                                '--out', str(output / 'results.pkl'), '--cfg-options'] + options
            (output / 'evaluation-command.json').write_text(json.dumps(command, indent=2))
            print('Evaluation output: {}'.format(output), flush=True)
            with (output / 'evaluation.log').open('w', encoding='utf-8') as log:
                process = subprocess.Popen(command, cwd=str(output), env=env,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           universal_newlines=True, bufsize=1)
                for line in process.stdout:
                    print(line, end='', flush=True)
                    log.write(line)
                    log.flush()
                return_code = process.wait()
                if return_code:
                    raise subprocess.CalledProcessError(return_code, command)


if __name__ == '__main__':
    main()
