#!/usr/bin/env python
"""Evaluate selected or all epoch checkpoints from a DICL PRW training run."""

import argparse
import csv
import json
import re
import subprocess
from datetime import datetime
from pathlib import Path

try:
    from .run import environment_python
except ImportError:
    from run import environment_python


ROOT = Path(__file__).resolve().parents[2]
RUN_SCRIPT = ROOT / 'scripts' / 'dicl' / 'run.py'
CHECKPOINT_PATTERN = re.compile(r'^epoch_(\d+)\.pth$')
CSV_FIELDS = ('epoch', 'checkpoint', 'mAP', 'rank_1', 'rank_5', 'rank_10', 'num_probes', 'metrics_file')


def find_checkpoints(run_dir, epochs=None):
    run_dir = Path(run_dir).expanduser().resolve()
    found = {}
    for checkpoint in run_dir.glob('epoch_*.pth'):
        match = CHECKPOINT_PATTERN.match(checkpoint.name)
        if match:
            found[int(match.group(1))] = checkpoint.resolve()

    selected_epochs = sorted(set(epochs)) if epochs else sorted(found)
    if not selected_epochs:
        raise ValueError('No epoch_*.pth checkpoints found in {}'.format(run_dir))
    missing = [epoch for epoch in selected_epochs if epoch not in found]
    if missing:
        raise ValueError('Missing checkpoint(s) for epoch(s) {} in {}'.format(missing, run_dir))
    return [(epoch, found[epoch]) for epoch in selected_epochs]


def create_output_dir(run_dir, requested=None):
    if requested:
        output_dir = Path(requested).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    base = Path(run_dir) / 'evaluations' / datetime.now().strftime('%Y%m%d-%H%M%S')
    output_dir = base
    suffix = 1
    while output_dir.exists():
        output_dir = Path('{}-{}'.format(base, suffix))
        suffix += 1
    output_dir.mkdir(parents=True)
    return output_dir


def write_summaries(output_dir, rows):
    (output_dir / 'summary.json').write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
    with (output_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def evaluate(run_dir, epochs=None, max_probes=None, output_dir=None, conda_env='dicl'):
    run_dir = Path(run_dir).expanduser().resolve()
    checkpoints = find_checkpoints(run_dir, epochs)
    output_dir = create_output_dir(run_dir, output_dir)
    rows = []

    for epoch, checkpoint in checkpoints:
        epoch_output = output_dir / 'epoch_{}'.format(epoch)
        command = environment_python(conda_env) + [
            str(RUN_SCRIPT), 'evaluate', '--checkpoint', str(checkpoint),
            '--output-dir', str(epoch_output), '--conda-env', conda_env,
        ]
        if max_probes is not None:
            command.extend(['--max-probes', str(max_probes)])
        print('Evaluating epoch {}: {}'.format(epoch, checkpoint), flush=True)
        subprocess.run(command, cwd=ROOT, check=True)

        metrics_file = epoch_output / 'metrics.json'
        metrics = json.loads(metrics_file.read_text(encoding='utf-8'))
        rows.append({
            'epoch': epoch,
            'checkpoint': str(checkpoint),
            'mAP': metrics.get('mAP'),
            'rank_1': metrics.get('rank_1'),
            'rank_5': metrics.get('rank_5'),
            'rank_10': metrics.get('rank_10'),
            'num_probes': metrics.get('num_probes'),
            'metrics_file': str(metrics_file),
        })
        write_summaries(output_dir, rows)
        print('epoch {}: mAP={} Rank-1={} Rank-5={} Rank-10={}'.format(
            epoch, rows[-1]['mAP'], rows[-1]['rank_1'], rows[-1]['rank_5'], rows[-1]['rank_10']),
            flush=True)

    best = max(rows, key=lambda row: row['mAP'] if row['mAP'] is not None else float('-inf'))
    print('Best mAP: epoch {} ({})'.format(best['epoch'], best['mAP']), flush=True)
    print('Summary: {}'.format(output_dir / 'summary.csv'), flush=True)
    return output_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True,
                        help='training output directory containing epoch_N.pth checkpoints')
    parser.add_argument('--epochs', type=int, nargs='+',
                        help='specific epoch numbers; defaults to all saved epoch checkpoints')
    parser.add_argument('--max-probes', type=int,
                        help='evaluate only this many probes for a quick metric smoke check')
    parser.add_argument('--output-dir', type=Path,
                        help='summary and per-epoch evaluation output directory')
    parser.add_argument('--conda-env', default='dicl')
    args = parser.parse_args()
    evaluate(args.run_dir, args.epochs, args.max_probes, args.output_dir, args.conda_env)


if __name__ == '__main__':
    main()
