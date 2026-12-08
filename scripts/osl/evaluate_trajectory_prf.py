#!/usr/bin/env python3
"""Evaluate cumulative path heatmaps with micro pixel precision/recall/F1."""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from osl.config import validate_osl_config
from osl.runner import device_batch, make_dataset, make_model
from osl.trajectory import trajectory_targets
from osl.trajectory_prf import DEFAULT_AREA_FRACTIONS, TrajectoryPixelPRF


def evaluate(config_path, checkpoint_path, split='val', model_name='E2B cumulative'):
    config_path = Path(config_path).resolve()
    checkpoint_path = Path(checkpoint_path).resolve()
    config = yaml.safe_load(config_path.read_text())
    if config.get('prediction', {}).get('task') != 'trajectory':
        raise ValueError('The OSL config must define prediction.task: trajectory')

    variant = validate_osl_config(config)
    if split not in config['data']:
        raise ValueError(f'The OSL config has no data split named {split!r}')
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f'OSL checkpoint not found: {checkpoint_path}')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dataset = make_dataset(config['data'], config['model'], variant, split)
    loader = DataLoader(
        dataset,
        batch_size=int(config['training']['batch_size']),
        shuffle=False,
        num_workers=int(config['training'].get('workers', 0)),
    )
    model = make_model(config['model'], variant, device, task='trajectory')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.eval()

    metric = TrajectoryPixelPRF(DEFAULT_AREA_FRACTIONS, target_threshold=0.5)
    image_size = tuple(config['data']['size'])
    sigma = float(config['training']['sigma'])
    amp = device.type == 'cuda'
    dtype = torch.bfloat16 if amp and torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode():
        for raw_batch in loader:
            batch = device_batch(raw_batch, device)
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
                logits = model(
                    batch['image'], batch['bbox'], batch.get('person_crop'),
                    batch.get('pose'), batch.get('semantic'))
            targets = trajectory_targets(
                logits, batch['trajectory'], image_size, sigma)
            metric.update(logits, targets)

    epoch = checkpoint.get('epoch')
    report = {
        'metric': 'micro pixel precision/recall/F1',
        'split': f'PersonPath22 {split}',
        'ground_truth_positive': f'trajectory target >= 0.5 (sigma={sigma:g} feature-map cells)',
        'prediction_positive': 'top-k logits per sample/horizon at each listed area fraction',
        'area_fractions': list(DEFAULT_AREA_FRACTIONS),
        'horizons': {},
        'models': {
            model_name: {
                'checkpoint': str(checkpoint_path),
                'checkpoint_epoch': epoch,
                'sample_count': metric.sample_count,
                'micro': metric.result(),
            }
        },
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', default='val')
    parser.add_argument('--model-name', default='E2B cumulative')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()

    report = evaluate(args.config, args.checkpoint, args.split, args.model_name)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')

    model = report['models'][args.model_name]
    print(f"checkpoint epoch: {model['checkpoint_epoch']}; val samples: {model['sample_count']}", flush=True)
    print('horizon | area | precision | recall | F1', flush=True)
    for horizon, areas in model['micro'].items():
        for area, row in areas.items():
            print(f"{horizon:7s} | {float(area)*100:>4.0f}% | "
                  f"{row['precision']*100:9.2f}% | {row['recall']*100:6.2f}% | "
                  f"{row['f1']*100:6.2f}%", flush=True)
    print(f'saved: {output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
