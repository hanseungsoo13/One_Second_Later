#!/usr/bin/env python
"""Run the official DICL PRW search evaluator with an explicit local data root."""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PATCH = Path(__file__).resolve().parent / 'patches' / 'prw-root.patch'


def materialize_evaluator(dicl_root, destination):
    """Copy upstream evaluator and apply the small tracked path/metrics patch."""
    dicl_root, destination = Path(dicl_root).resolve(), Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / 'test_results_prw.py'
    shutil.copy2(dicl_root / 'tools' / 'test_results_prw.py', target)
    subprocess.run(['patch', '--batch', '-p1', '-i', str(PATCH)], cwd=destination, check=True)
    return target


def build_evaluator_command(evaluator, results_dir, prw_root, metrics_path, conda_env='dicl', max_probes=None):
    prefix = os.environ.get('DICL_ENV_PREFIX')
    active_prefix = os.environ.get('CONDA_PREFIX')
    if not prefix and active_prefix and Path(active_prefix).name == conda_env:
        prefix = active_prefix
    if not prefix and conda_env == 'dicl':
        prefix = '/root/workplace/miniconda3/envs/dicl'
    python = Path(prefix) / 'bin' / 'python' if prefix else None
    if python is not None and python.is_file():
        command = [str(python)]
    else:
        conda = os.environ.get('CONDA_EXE') or shutil.which('conda') or 'conda'
        command = [conda, 'run', '-n', conda_env, 'python']
    command += [str(Path(evaluator).resolve()),
               '--results-dir', str(Path(results_dir).resolve()), '--prw-root', str(Path(prw_root).resolve()),
               '--metrics', str(Path(metrics_path).resolve())]
    if max_probes is not None:
        command.extend(['--max-probes', str(max_probes)])
    return command


def run_official_evaluator(dicl_root, prw_root, results_dir, metrics_path, max_probes=None, conda_env='dicl'):
    dicl_root, prw_root = Path(dicl_root).resolve(), Path(prw_root).resolve()
    results_dir, metrics_path = Path(results_dir).resolve(), Path(metrics_path).resolve()
    with tempfile.TemporaryDirectory(prefix='dicl-prw-evaluator-') as temp:
        evaluator = materialize_evaluator(dicl_root, temp)
        command = build_evaluator_command(evaluator, results_dir, prw_root, metrics_path,
                                          conda_env, max_probes)
        env = dict(__import__('os').environ)
        env['PYTHONPATH'] = str(dicl_root / 'tools') + os.pathsep + env.get('PYTHONPATH', '')
        subprocess.run(command, cwd=dicl_root, env=env, check=True)
    return json.loads(metrics_path.read_text(encoding='utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dicl-root', type=Path, default=ROOT / 'external' / 'DICL')
    parser.add_argument('--prw-root', type=Path, required=True)
    parser.add_argument('--results-dir', type=Path, required=True)
    parser.add_argument('--metrics', type=Path, required=True)
    parser.add_argument('--conda-env', default='dicl')
    parser.add_argument('--max-probes', type=int)
    args = parser.parse_args()
    metrics = run_official_evaluator(args.dicl_root, args.prw_root, args.results_dir,
                                     args.metrics, args.max_probes, args.conda_env)
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
