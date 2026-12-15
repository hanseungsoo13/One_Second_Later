#!/usr/bin/env python
"""Train or evaluate the pinned DICL implementation on PRW."""

import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

try:
    import yaml
except ImportError as exc:
    raise SystemExit('PyYAML is required to read configs/dicl/prw_baseline.yaml') from exc

try:
    from .config import DEFAULT_PRW_ROOT, build_cfg_overrides, validate_prw
    from .evaluate_prw import run_official_evaluator
except ImportError:
    from config import DEFAULT_PRW_ROOT, build_cfg_overrides, validate_prw
    from evaluate_prw import run_official_evaluator


ROOT = Path(__file__).resolve().parents[2]
DICL_ROOT = ROOT / 'external' / 'DICL'
REVISION = '6da6012ec0101ad02047ca7cba7b3eeb70d21d8c'
CONFIG = ROOT / 'configs' / 'dicl' / 'prw_baseline.yaml'


def unique_run_dir(base):
    stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
    path = Path(base).expanduser().resolve() / stamp
    suffix = 1
    while path.exists():
        path = Path(base).expanduser().resolve() / '{}-{}'.format(stamp, suffix)
        suffix += 1
    path.mkdir(parents=True)
    return path


def read_config(path):
    with Path(path).open(encoding='utf-8') as stream:
        return yaml.safe_load(stream)


def conda_prefix():
    return os.environ.get('CONDA_EXE') or shutil.which('conda') or 'conda'


def environment_python(conda_env):
    """Prefer the requested environment prefix over ambiguous Conda env names."""
    prefix = os.environ.get('DICL_ENV_PREFIX')
    active_prefix = os.environ.get('CONDA_PREFIX')
    if not prefix and active_prefix and Path(active_prefix).name == conda_env:
        prefix = active_prefix
    if not prefix and conda_env == 'dicl':
        prefix = '/root/workplace/miniconda3/envs/dicl'
    if prefix:
        python = Path(prefix) / 'bin' / 'python'
        if python.is_file():
            return [str(python)]
    # Keep the named-environment fallback for installations outside this host.
    return [conda_prefix(), 'run', '-n', conda_env, 'python']


def prepare_temporal_integration(dicl_root, settings, prw_root, dataset="prw", annotation_file=None):
    """Apply the pinned DICL hook and return child env plus cfg overrides."""
    prior = settings.get('temporal_prior')
    if not prior or not prior.get('enabled', True):
        env = os.environ.copy()
        paths = [str(ROOT / 'scripts' / 'dicl'), str(dicl_root / 'mmcv'), str(dicl_root)]
        if env.get('PYTHONPATH'):
            paths.append(env['PYTHONPATH'])
        env['PYTHONPATH'] = os.pathsep.join(paths)
        return env, []

    patch_path = ROOT / 'scripts' / 'dicl' / 'patches' / 'temporal-prior.patch'
    check = subprocess.run(['git', 'apply', '--check', str(patch_path)], cwd=dicl_root,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if check.returncode == 0:
        subprocess.run(['git', 'apply', str(patch_path)], cwd=dicl_root, check=True)
    else:
        reverse = subprocess.run(['git', 'apply', '--reverse', '--check', str(patch_path)],
                                 cwd=dicl_root, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if reverse.returncode != 0:
            raise RuntimeError('Pinned DICL temporal-prior patch cannot be applied cleanly: {}'.format(
                check.stderr.decode('utf-8', errors='replace').strip()))

    overrides = []
    cache = Path(prior['cache_path']).expanduser().resolve()
    if not cache.is_file():
        raise ValueError('Temporal-prior cache does not exist: {}'.format(cache))
    values = dict(prior)
    values.update({'enabled': True, 'cache_path': str(cache), 'dataset': dataset,
                   dataset + '_root': str(prw_root),
                   'annotation_file': str(annotation_file or (dicl_root / 'demo' / 'anno' / 'prw' / 'train_pid.json'))})
    overrides.extend('TEMPORAL_PRIOR.{}={}'.format(key, value)
                     for key, value in values.items())

    env = os.environ.copy()
    pythonpath_entries = [
        str(ROOT / 'scripts' / 'dicl'),
        str(dicl_root / 'mmcv'),
        str(dicl_root),
    ]
    pythonpath = env.get('PYTHONPATH', '')
    if pythonpath:
        pythonpath_entries.append(pythonpath)
    env['PYTHONPATH'] = os.pathsep.join(pythonpath_entries)
    return env, overrides


def run_train(args):
    settings = read_config(args.config)
    prw_root = Path(args.prw_root or settings['prw_root']).expanduser().resolve()
    dicl_root = Path(args.dicl_root or DICL_ROOT).expanduser().resolve()
    validate_prw(prw_root, dicl_root)
    epochs = args.epochs or int(settings.get('epochs', 26))
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else unique_run_dir(settings['output_root'])
    output.mkdir(parents=True, exist_ok=True)
    upstream_config = dicl_root / settings.get('upstream_config', 'configs/dicl/prw_dicl.py')
    overrides = build_cfg_overrides(prw_root, dicl_root, output)
    child_env, prior_overrides = prepare_temporal_integration(dicl_root, settings, prw_root)
    overrides.extend(prior_overrides)
    overrides.extend(['total_epochs={}'.format(epochs),
                      'data.samples_per_gpu={}'.format(settings.get('samples_per_gpu', 4)),
                      'data.workers_per_gpu={}'.format(settings.get('workers_per_gpu', 4))])
    command = environment_python(args.conda_env) + ['tools/train.py', str(upstream_config),
                                                     '--cfg-options'] + overrides
    metadata = {'command': command, 'dicl_revision': REVISION, 'prw_root': str(prw_root),
                'config': str(Path(args.config).resolve()), 'epochs': epochs,
                'environment': args.conda_env, 'output_dir': str(output),
                'temporal_prior': settings.get('temporal_prior')}
    (output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print('Training command: {}'.format(' '.join(command)), flush=True)
    print('Run output: {}'.format(output), flush=True)
    subprocess.run(command, cwd=dicl_root, env=child_env, check=True)
    return output


def run_evaluate(args):
    settings = read_config(args.config)
    prw_root = Path(args.prw_root or settings['prw_root']).expanduser().resolve()
    dicl_root = Path(args.dicl_root or DICL_ROOT).expanduser().resolve()
    validate_prw(prw_root, dicl_root)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError('Checkpoint does not exist: {}'.format(checkpoint))
    output = Path(args.output_dir).expanduser().resolve() if args.output_dir else unique_run_dir(settings['output_root'] + '/eval')
    output.mkdir(parents=True, exist_ok=True)
    upstream_config = dicl_root / settings.get('upstream_config', 'configs/dicl/prw_dicl.py')
    result_pickle = output / 'results_1000.pkl'
    overrides = build_cfg_overrides(prw_root, dicl_root, output)
    # Temporal priors affect training-time clustering, not inference.
    child_env, _ = prepare_temporal_integration(dicl_root, {}, prw_root)
    command = environment_python(args.conda_env) + ['tools/test.py', str(upstream_config),
                                                    str(checkpoint), '--eval', 'bbox', '--out',
                                                    str(result_pickle), '--cfg-options'] + overrides
    (output / 'evaluation-command.json').write_text(json.dumps(command, indent=2) + '\n', encoding='utf-8')
    print('Detection command: {}'.format(' '.join(command)), flush=True)
    print('Evaluation output: {}'.format(output), flush=True)
    subprocess.run(command, cwd=dicl_root, env=child_env, check=True)
    evaluator_metrics = output / 'official-metrics.json'
    metrics = run_official_evaluator(dicl_root, prw_root, output, evaluator_metrics,
                                    args.max_probes, args.conda_env)
    metrics.update({'checkpoint': str(checkpoint), 'dicl_revision': REVISION,
                    'protocol': 'official DICL PRW person search, det_thresh=0.5, ignore_cam_id=True',
                    'prw_root': str(prw_root)})
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(metrics, indent=2))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='action', required=True)
    train = subparsers.add_parser('train', help='train the official DICL PRW config')
    train.add_argument('--config', type=Path, default=CONFIG)
    train.add_argument('--prw-root', type=Path)
    train.add_argument('--dicl-root', type=Path)
    train.add_argument('--conda-env', default='dicl')
    train.add_argument('--epochs', type=int, help='short smoke run override; defaults to the official 26')
    train.add_argument('--output-dir', type=Path)
    evaluate = subparsers.add_parser('evaluate', help='run official PRW detection and search evaluation')
    evaluate.add_argument('--config', type=Path, default=CONFIG)
    evaluate.add_argument('--checkpoint', type=Path, required=True)
    evaluate.add_argument('--prw-root', type=Path)
    evaluate.add_argument('--dicl-root', type=Path)
    evaluate.add_argument('--conda-env', default='dicl')
    evaluate.add_argument('--max-probes', type=int, help='small official-protocol metric smoke slice')
    evaluate.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    if args.action == 'train':
        result = run_train(args)
    else:
        result = run_evaluate(args)
    print('DICL {} outputs: {}'.format(args.action, result))


if __name__ == '__main__':
    main()
