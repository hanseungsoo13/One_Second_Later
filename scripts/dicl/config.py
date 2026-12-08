"""PRW path validation and MMDetection overrides for the pinned DICL config."""

import json
from pathlib import Path


DEFAULT_PRW_ROOT = Path('/root/dataset/PersonSearch/PRW-v16.04.20')


def _load_annotations(path):
    try:
        with path.open(encoding='utf-8') as stream:
            payload = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('Cannot read DICL annotation file {}: {}'.format(path, exc)) from exc
    if not isinstance(payload, dict) or not payload.get('images') or not payload.get('annotations'):
        raise ValueError('DICL annotation file is empty or malformed: {}'.format(path))
    images = payload['images']
    if not all(isinstance(image, dict) and image.get('file_name') for image in images):
        raise ValueError('DICL annotation images lack file_name values: {}'.format(path))
    return payload


def validate_prw(root, dicl_root):
    """Validate local PRW metadata and every frame referenced by DICL's official JSON."""
    root, dicl_root = Path(root).expanduser().resolve(), Path(dicl_root).expanduser().resolve()
    required = [root / 'frames', root / 'annotations', root / 'frame_test.mat', root / 'query_info.txt']
    for path in required:
        if not path.exists():
            raise ValueError('Required PRW input is missing: {}'.format(path))
    if not any((root / 'annotations').glob('*.jpg.mat')):
        raise ValueError('PRW annotations directory has no *.jpg.mat files: {}'.format(root / 'annotations'))
    query_lines = [line.split() for line in (root / 'query_info.txt').read_text(encoding='utf-8').splitlines()
                   if line.strip()]
    if not query_lines:
        raise ValueError('PRW query_info.txt is empty')
    for fields in query_lines:
        if len(fields) < 6:
            raise ValueError('Malformed PRW query_info.txt line: {}'.format(' '.join(fields)))
        query_image = root / 'frames' / (fields[5] + '.jpg')
        if not query_image.is_file():
            raise ValueError('PRW query references missing frame: {}'.format(query_image))

    counts = {}
    for split in ('train', 'test'):
        ann_path = dicl_root / 'demo' / 'anno' / 'prw' / '{}_pid.json'.format(split)
        payload = _load_annotations(ann_path)
        missing = [image['file_name'] for image in payload['images']
                   if not (root / 'frames' / image['file_name']).is_file()]
        if missing:
            raise ValueError('{} references missing PRW frame(s), e.g. {}'.format(ann_path.name, missing[0]))
        counts['{}_images'.format(split)] = len(payload['images'])
        counts['{}_annotations'.format(split)] = len(payload['annotations'])
    return counts


def build_cfg_overrides(root, dicl_root, output):
    """Return `--cfg-options` values for upstream configs/dicl/prw_dicl.py."""
    root = Path(root).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    return [
        'data.train.ann_file={}'.format(Path(dicl_root).expanduser().resolve() / 'demo' / 'anno' / 'prw' / 'train_pid.json'),
        'data.train.img_prefix={}'.format(root / 'frames'),
        'data.train_cluster.ann_file={}'.format(Path(dicl_root).expanduser().resolve() / 'demo' / 'anno' / 'prw' / 'train_pid.json'),
        'data.train_cluster.img_prefix={}'.format(root / 'frames'),
        'data.val.ann_file={}'.format(Path(dicl_root).expanduser().resolve() / 'demo' / 'anno' / 'prw' / 'test_pid.json'),
        'data.val.img_prefix={}'.format(root / 'frames'),
        'data.test.ann_file={}'.format(Path(dicl_root).expanduser().resolve() / 'demo' / 'anno' / 'prw' / 'test_pid.json'),
        'data.test.img_prefix={}'.format(root / 'frames'),
        'data.test.proposal_file={}'.format(root / 'annotation' / 'test' / 'train_test' / 'TestG50.mat'),
        'work_dir={}'.format(output),
    ]
