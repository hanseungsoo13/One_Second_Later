"""Train and evaluate CUCPS with an OSL next-frame prior in HNM clustering."""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import yaml

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE / 'src'))


from cucps.compat import (
    ModernMemoryLayer, _install_memory_compatibility,
    _install_numpy_detection_compatibility, _install_numpy_search_compatibility,
    _load_prw_probes_utf8,
)
from integration.temporal import (
    add_temporal_prior, next_frame_indices, frame_number_gap, build_temporal_graph,
    refine_temporal_positives, frame_instance_ids,
    build_temporal_negative_rows, apply_temporal_negative_mask,
    refine_temporal_positives_1hop,
)
from integration.pseudo_metrics import PseudoLabelAudit, prw_identity_metadata
from cucps.config import validate_cucps_config
from osl.model import DinoBackbone, Model
from integration.variants import resolve_cucps_variant, resolve_trajectory_variant
from osl.segmentation import SegFormerPredictor
from integration.motion_inputs import _motion_sample, _predict_relative_poses
from integration import prior as _prior
from integration import predictor as _predictor
from integration.prior import _cache_metadata, _read_prior_cache


def _paths(cfg):
    base = HERE
    resolved = {}
    for group, keys in {
        'cucps': ('repo',),
        'prw': ('root',),
        'g2aps': ('root',),
        'mot20': ('root',),
        'motion': ('repo', 'weights', 'checkpoint', 'pose_checkpoint', 'trajectory_checkpoint'),
        'temporal_prior': ('cache',),
        'training': ('output_root',),
    }.items():
        for key in keys:
            if key not in cfg.get(group, {}):
                continue
            path = Path(cfg[group][key]).expanduser()
            resolved[(group, key)] = (path if path.is_absolute() else base / path).resolve()
    return resolved


def _load_cucps(cfg):
    paths = _paths(cfg)
    repo = paths[('cucps', 'repo')]
    if not (repo / 'lib/model/faster_rcnn.py').is_file():
        raise FileNotFoundError(f'CUCPS source not found: {repo}')
    sys.path.insert(0, str(HERE / 'external/python-deps'))
    sys.path.insert(0, str(repo))

    import lib.datasets as datasets
    from lib.datasets import CUHK_SYSU, PRW
    PRW.load_probes = _load_prw_probes_utf8
    import lib.datasets.prw as prw_module
    from lib.utils.transforms import get_transform
    prw_module.xrange = range

    dataset_name = cfg.get('dataset', {}).get('name', 'PRW')
    prw_root = paths.get(('prw', 'root'))
    if dataset_name == 'G2APS':
        _install_numpy_search_compatibility(datasets)
        from cucps.g2aps import enable_truncated_image_recovery, make_g2aps_dataset
        enable_truncated_image_recovery()
        training_subset = cfg.get('training', {})
        g2aps_class = make_g2aps_dataset(
            CUHK_SYSU,
            train_subset_fraction=float(training_subset.get('subset_fraction', 1.0)),
            train_subset_seed=int(training_subset.get('subset_seed', 0)),
        )
        g2aps_root = paths[('g2aps', 'root')]
    if dataset_name == 'MOT20':
        from cucps.mot20 import make_mot20_dataset
        mot20 = cfg['mot20']
        mot20_class = make_mot20_dataset(
            PRW, paths[('mot20', 'root')], mot20['train_sequences'],
            mot20['holdout_sequences'])

    def configured_dataset(args, train=True):
        if args.dataset != dataset_name:
            raise ValueError(f'Configured for {dataset_name}, received {args.dataset}')
        if dataset_name == 'MOT20':
            if train:
                return mot20_class(
                    str(paths[('mot20', 'root')]),
                    get_transform(args.train.use_flipped), mode='train')
            return (
                mot20_class(str(paths[('mot20', 'root')]), get_transform(False), mode='test'),
                mot20_class(str(paths[('mot20', 'root')]), get_transform(False), mode='probe'),
            )
        if dataset_name == 'G2APS':
            if train:
                return g2aps_class(
                    str(g2aps_root), get_transform(args.train.use_flipped), mode='train')
            return (
                g2aps_class(str(g2aps_root), get_transform(False), mode='test'),
                g2aps_class(str(g2aps_root), get_transform(False), mode='probe'),
            )
        if train:
            return PRW(str(prw_root), get_transform(args.train.use_flipped), mode='train')
        return (
            PRW(str(prw_root), get_transform(False), mode='test'),
            PRW(str(prw_root), get_transform(False), mode='probe'),
        )

    # The official checkout hard-codes a different machine's PRW location.
    # Replacing this factory keeps its dataset and loader behavior intact.
    datasets.get_dataset = configured_dataset
    from lib.model.faster_rcnn import get_model
    import lib.model.reID.regressor as regressor_module
    _install_memory_compatibility(regressor_module)
    return datasets, get_model, paths


def _motion_model(cfg, device, paths, variant='temporal'):
    """Compatibility wrapper for constructing the fixed OSL predictor."""
    return _predictor.build_motion_model(
        cfg, device, paths, variant, backbone_class=DinoBackbone, model_class=Model)


def _make_pose_estimator(cfg, device):
    return _predictor.make_pose_estimator(cfg, device)


def prepare_temporal_prior(cfg, dataset, device, paths, variant='temporal'):
    """Build or reuse the OSL location prior for CUCPS training."""
    return _prior.prepare_temporal_prior(
        cfg, dataset, device, paths, variant,
        motion_model=_motion_model, make_pose_estimator=_make_pose_estimator,
        predict_relative_poses=_predict_relative_poses,
        semantic_predictor_factory=SegFormerPredictor, metadata_factory=_cache_metadata,
    )


def _attach_temporal_prior(clustering, prior_rows, weight):
    if not clustering.use_hnm:
        raise ValueError('Temporal CUCPS requires HNM to remain enabled')
    original = clustering.hard_negative_mining

    def temporal_hnm(self, similarities, coapp, pids, memory, threshold):
        adjusted = add_temporal_prior(similarities, pids, prior_rows, weight)
        return original(adjusted, coapp, pids, memory, threshold)

    clustering.hard_negative_mining = MethodType(temporal_hnm, clustering)


def _attach_temporal_graph(clustering, prior_rows, cfg):
    original = clustering.predict

    def graph_predict(self, memory, targets):
        graph = build_temporal_graph(
            prior_rows, memory, float(cfg['location_weight']),
            float(cfg['min_edge_appearance']), float(cfg['min_edge_combined']),
            float(cfg['min_edge_margin']))
        return refine_temporal_positives(
            memory, targets, graph, self.cnt2snum, original,
            hops=int(cfg['hops']), alpha=float(cfg['alpha']),
            min_confidence=float(cfg['min_path_confidence']),
            min_appearance=float(cfg['min_positive_appearance']))

    clustering.predict = MethodType(graph_predict, clustering)


def _attach_temporal_propagation(clustering, prior_rows, frames, cfg, mode,
                                 graph_refresh_interval=1, audit=None,
                                 temporal_prior_weight=0.0):
    """Install sparse 1-hop positive/negative propagation around official CAC."""
    if mode not in ('positive', 'negative', 'both', 'negative_with_prior'):
        raise ValueError(f'Unknown temporal propagation mode: {mode}')
    if not clustering.use_hnm:
        raise ValueError('Temporal propagation requires the official HNM path')
    original_hnm = clustering.hard_negative_mining
    original_predict = clustering.predict
    cache = {'graph': None, 'negative_rows': None, 'calls': 0}
    cfg = dict(cfg)

    def ensure_graph(memory):
        if cache['graph'] is None or cache['calls'] % graph_refresh_interval == 0:
            cache['graph'] = build_temporal_graph(
                prior_rows, memory, float(cfg['location_weight']),
                float(cfg['min_edge_appearance']), float(cfg['min_edge_combined']),
                float(cfg['min_edge_margin']))
            cache['negative_rows'] = build_temporal_negative_rows(
                frames, cache['graph'], float(cfg['alpha']),
                float(cfg['min_negative_confidence']))
        cache['calls'] += 1
        return cache['graph'], cache['negative_rows']

    def temporal_hnm(self, similarities, coapp, pids, memory, threshold):
        if mode not in ('negative', 'both', 'negative_with_prior'):
            return original_hnm(similarities, coapp, pids, memory, threshold)
        _, negative_rows = ensure_graph(memory)
        # E4 reproduces the existing additive temporal score, then reapplies
        # the propagated cannot-link mask so no temporal score can revive it.
        scored = (add_temporal_prior(similarities, pids, prior_rows,
                                     temporal_prior_weight)
                  if mode == 'negative_with_prior' else similarities)
        masked = apply_temporal_negative_mask(scored, pids, negative_rows)
        coapp_masked = coapp.clone()
        for row, query in enumerate(pids.detach().cpu().tolist()):
            columns = negative_rows[int(query)]
            if columns:
                coapp_masked[row, torch.as_tensor(columns, dtype=torch.long, device=coapp.device)] = 0
        return original_hnm(masked, coapp_masked, pids, memory, threshold)

    def temporal_predict(self, memory, targets):
        graph, negative_rows = ensure_graph(memory)
        if mode == 'positive':
            baseline = original_predict(memory, targets)
            # E1 uses positive expansion only; no propagated negatives are applied.
            empty_negatives = [()] * len(negative_rows)
            result = refine_temporal_positives_1hop(
                memory, targets, graph, empty_negatives, self.cnt2snum,
                original_predict, beta=float(cfg['beta']),
                min_confidence=float(cfg['min_positive_confidence']),
                min_appearance=float(cfg['min_positive_appearance']),
                base_labels=baseline)
        elif mode == 'both':
            saved_hnm = self.hard_negative_mining
            self.hard_negative_mining = original_hnm
            try:
                baseline = original_predict(memory, targets)
            finally:
                self.hard_negative_mining = saved_hnm
            base = original_predict(memory, targets)
            result = refine_temporal_positives_1hop(
                memory, targets, graph, negative_rows, self.cnt2snum,
                original_predict, beta=float(cfg['beta']),
                min_confidence=float(cfg['min_positive_confidence']),
                min_appearance=float(cfg['min_positive_appearance']),
                base_labels=base)
        else:
            saved_hnm = self.hard_negative_mining
            self.hard_negative_mining = original_hnm
            try:
                baseline = original_predict(memory, targets)
            finally:
                self.hard_negative_mining = saved_hnm
            result = original_predict(memory, targets)
        if audit is not None:
            audit.observe(targets, result, baseline)
        return result

    clustering.hard_negative_mining = MethodType(temporal_hnm, clustering)
    clustering.predict = MethodType(temporal_predict, clustering)


def _attach_pseudo_audit(clustering, audit):
    """Observe unchanged E0 CUCPS pseudo labels for GT-only analysis."""
    original = clustering.predict

    def audited_predict(self, memory, targets):
        result = original(memory, targets)
        audit.observe(targets, result, result)
        return result

    clustering.predict = MethodType(audited_predict, clustering)


def _resolve_device(value):
    """Resolve CUDA's implicit device to the first visible GPU."""
    device = torch.device(value)
    if device.type == 'cuda' and device.index is None:
        return torch.device('cuda', 0)
    return device


def _exclusive_epoch_end(epochs, start_epoch=1):
    """Official CUCPS trainer uses an exclusive upper bound in range()."""
    epochs = int(epochs)
    start_epoch = int(start_epoch)
    if epochs <= 0 or start_epoch <= 0:
        raise ValueError('epochs and start_epoch must be positive')
    return start_epoch + epochs


def _evaluate_prw_model(model, datasets, args, device):
    """Run the official full-gallery PRW protocol on the in-memory model."""
    import lib.utils.evaluator as evaluator_module
    if not getattr(evaluator_module, '_cucps_numpy_detection_patched', False):
        _install_numpy_detection_compatibility(evaluator_module)
        evaluator_module._cucps_numpy_detection_patched = True
    inference = evaluator_module.inference
    detection_performance_calc = evaluator_module.detection_performance_calc

    gallery_loader, probe_loader = datasets.get_data_loader(args, train=False)
    was_training = model.training
    try:
        name_to_boxes, all_feats, probe_feats = inference(
            model, gallery_loader, probe_loader, device)
        precision, recall = detection_performance_calc(
            gallery_loader.dataset, name_to_boxes.values(), det_thresh=0.01)
        result = gallery_loader.dataset.search_performance_calc(
            gallery_loader.dataset, probe_loader.dataset,
            name_to_boxes.values(), all_feats, probe_feats,
            det_thresh=0.9, gallery_size=-1,
            ignore_cam_id=True, remove_unlabel=True)
        return {'mAP': float(result['mAP']),
                'top_k': [float(x) for x in result['accs'].tolist()],
                'detection_precision': float(precision),
                'detection_recall': float(recall)}
    finally:
        if was_training:
            model.train()


def _propagation_run_slug(predictor, experiment):
    """Stable human-readable identifier shared by run and checkpoint names."""
    methods = {'e0': 'original_cucps', 'e1': 'temporal_positive',
               'e2': 'temporal_negative', 'e3': 'temporal_positive_negative',
               'e4': 'temporal_prior_negative'}
    if experiment == 'e0':
        return 'prw_cucps_e0_original_cucps'
    return f'prw_{predictor}_{experiment}_{methods[experiment]}'


def _legacy_run_slug(variant, dataset_name='PRW'):
    """Identify the existing CUCPS HNM-prior runs in saved artifact names."""
    dataset_slug = 'g2aps' if dataset_name == 'G2APS' else 'prw'
    if variant == 'baseline':
        return f'{dataset_slug}_cucps_baseline'
    if variant == 'graph':
        return 'prw_e2c_temporal_graph'
    specification = resolve_cucps_variant(variant)
    names = {'full_bbox_a': 'e2a', 'full_bbox_b': 'e2b',
             'full_bbox_c': 'e2c', 'full_bbox_pose1': 'osl_p1',
             'full_bbox_pose2': 'osl', 'full_bbox_pose_seg': 'osl_s',
             'osl_multi_horizon': 'osl_multi_horizon_2s',
             'e2b_cumulative_trajectory': 'e2b_cumulative_trajectory_2s',
             'osl_cumulative_trajectory': 'osl_cumulative_trajectory_2s',
             'osl_s_cumulative_trajectory': 'osl_s_cumulative_trajectory_2s',
             'osl_cumulative_trajectory_s_b': 'osl_cumulative_trajectory_s_b_2s'}
    if variant in names:
        return f'{dataset_slug}_{names[variant]}_temporal_hnm'
    return f"{dataset_slug}_{names.get(specification.name, specification.name)}_temporal_hnm"


def _official_metrics_path(checkpoint, dataset_name):
    """Return the sidecar used by the selected dataset's official search protocol."""
    checkpoint = Path(checkpoint)
    suffix = '-gallery-50.json' if dataset_name == 'G2APS' else '-regular.json'
    return checkpoint.with_name(checkpoint.stem + suffix)


def _motion_checkpoint_path(paths, variant, cfg):
    trajectory_variant = resolve_trajectory_variant(variant)
    if trajectory_variant:
        return str(paths[('motion', trajectory_variant.checkpoint_key)])
    specification = resolve_cucps_variant(variant)
    if specification is None:
        return None
    key = 'pose_checkpoint' if specification.pose_fusion else 'checkpoint'
    return str(paths[('motion', key)])


def train_propagation(cfg, predictor, experiment):
    """Run one E0-E3 experiment with an unchanged official CUCPS model/loss."""
    predictor_aliases = {'e2c': 'temporal', 'osl': 'pose_p2',
                         'osl_s': 'full_bbox_pose_seg'}
    modes = {'e0': None, 'e1': 'positive', 'e2': 'negative', 'e3': 'both',
             'e4': 'negative_with_prior'}
    if predictor not in predictor_aliases:
        raise ValueError('predictor must be e2c, osl, or osl_s')
    if experiment not in modes:
        raise ValueError('experiment must be e0, e1, e2, e3, or e4')
    predictor_variant = predictor_aliases[predictor]
    specification = validate_cucps_config(cfg, predictor_variant)
    datasets, get_model, paths = _load_cucps(cfg)
    from configs import args_faster_rcnn
    from lib.utils.misc import Nestedspace, get_lr_scheduler, get_optimizer, ship_data_to_cuda, warmup_lr_scheduler
    from torch.nn.utils import clip_grad_norm_
    from lib.utils.logger import MetricLogger
    import lib.utils.trainer as trainer_module

    trainer_module.time = time
    training = cfg['training']
    run_slug = _propagation_run_slug(predictor, experiment)
    run_dir = (paths[('training', 'output_root')] / 'temporal_propagation'
               / run_slug / datetime.now().strftime('%Y%m%d_%H%M%S'))
    run_dir.mkdir(parents=True, exist_ok=False)
    cli = ['--dataset', 'PRW', '--num_pids', str(training['num_pids']),
           '--num_cq_size', str(training['num_cq_size']),
           '--lr_decay_step', str(training['lr_decay_step']),
           '--batch_size', str(training['batch_size']), '--nw', str(training['workers']),
           '--epochs', str(_exclusive_epoch_end(training['epochs'])),
           '--path', str(run_dir), '--seed', str(training['seed']),
           '--device', cfg['runtime']['device']]
    args = args_faster_rcnn().parse_args(cli, namespace=Nestedspace())
    args.train.checkpoint_prefix = run_slug
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = _resolve_device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    if device.type == 'cuda':
        torch.cuda.set_device(device)

    train_loader, train_info = datasets.get_data_loader(args, train=True)
    dataset = train_loader.dataset
    audit = None
    frame_pairs = next_frame_indices(dataset.record)
    frame_gaps = [int(dataset.record[n]['im_name'].rsplit('_', 1)[1][:-4])
                  - int(dataset.record[s]['im_name'].rsplit('_', 1)[1][:-4])
                  for s, n in frame_pairs.items()]
    prior_rows = None
    if experiment != 'e0':
        prior_rows = prepare_temporal_prior(cfg, dataset, device, paths, predictor_variant)

    model = get_model(args, training=True, pretrained_backbone=True)
    model.roi_heads.reid_regressor.set_scene_vector(train_info)
    num_instances = model.roi_heads.reid_regressor.clustering.cnt2snum.numel()
    audit = PseudoLabelAudit(*prw_identity_metadata(dataset.record, num_instances))
    if experiment != 'e0':
        clustering = model.roi_heads.reid_regressor.clustering
        if len(prior_rows) != num_instances:
            raise ValueError(f'Prior rows {len(prior_rows)} do not match CUCPS memory {num_instances}')
        _attach_temporal_propagation(
            clustering, prior_rows, frame_instance_ids(dataset.record, num_instances),
            cfg['temporal_propagation'], modes[experiment],
            graph_refresh_interval=max(1, len(train_loader) * 4), audit=audit,
            temporal_prior_weight=(float(cfg['temporal_prior']['weight'])
                                   if experiment == 'e4' else 0.0))
    else:
        _attach_pseudo_audit(model.roi_heads.reid_regressor.clustering, audit)
    model.to(device)
    optimizer = get_optimizer(args, model)
    scheduler = get_lr_scheduler(args, optimizer)
    args.export_to_json(str(run_dir / 'args.json'))
    metadata = {
        'variant': run_slug, 'run_name': run_slug, 'checkpoint_prefix': run_slug,
        'predictor': predictor if experiment != 'e0' else None,
        'experiment': experiment,
        'method': {'e0': 'original_cucps', 'e1': 'temporal_positive',
                   'e2': 'temporal_negative', 'e3': 'temporal_positive_negative',
                   'e4': 'temporal_prior_negative'}[experiment],
        'motion_model_variant': predictor_variant if experiment != 'e0' else None,
        'temporal_propagation': cfg.get('temporal_propagation') if experiment != 'e0' else None,
        'requested_epochs': int(training['epochs']),
        'trainer_epoch_end_exclusive': int(args.train.epochs),
        'train_image_count': len(train_loader.dataset),
        'train_memory_instance_count': len(train_info[0]),
        'temporal_prior_cache': str(paths[('temporal_prior', 'cache')]) if experiment != 'e0' else None,
        'temporal_prior_weight': float(cfg['temporal_prior']['weight']) if experiment == 'e4' else 0.0,
        'temporal_weight': float(cfg['temporal_prior']['weight']) if experiment == 'e4' else 0.0,
        'motion_checkpoint': _motion_checkpoint_path(paths, predictor_variant, cfg) if experiment != 'e0' else None,
        'prw_identity_labels_used_for_training': False,
        'prw_identity_labels_used_for_analysis': True,
        'next_frame_pairs': len(frame_pairs),
        'temporal_pairs_within_frame_gap_limit': (
            sum(gap <= int(cfg['temporal_prior']['max_frame_gap']) for gap in frame_gaps)
            if experiment != 'e0' and cfg['temporal_prior'].get('max_frame_gap') is not None
            else None),
        'frame_number_gap': {'min': int(min(frame_gaps)), 'median': float(np.median(frame_gaps)),
                             'p90': float(np.percentile(frame_gaps, 90)), 'max': int(max(frame_gaps))},
    }
    (run_dir / 'experiment.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'experiment={run_slug} output={run_dir}', flush=True)
    evaluate_every = max(1, int(cfg.get('evaluation', {}).get('every_epochs', 1)))
    metrics_path = run_dir / 'epoch_metrics.jsonl'

    class PropagationTrainer:
        def run(self):
            best_map = -1.0
            for epoch in range(args.train.start_epoch, args.train.epochs):
                audit.reset()
                if epoch == 1 and args.train.lr_warm_up:
                    sub_scheduler = warmup_lr_scheduler(optimizer, len(train_loader) - 1, 1. / 1000)
                logger = MetricLogger()
                for iteration, data in enumerate(train_loader):
                    start = time.time()
                    images, targets = ship_data_to_cuda(data, device)
                    loss_dict = model(epoch, images, targets)
                    losses = (args.train.w_RPN_loss_cls * loss_dict['loss_objectness']
                              + args.train.w_RPN_loss_box * loss_dict['loss_rpn_box_reg']
                              + args.train.w_RCNN_loss_bbox * loss_dict['loss_box_reg']
                              + args.train.w_RCNN_loss_cls * loss_dict['loss_detection']
                              + args.train.w_OIM_loss_oim * loss_dict['loss_reid'])
                    optimizer.zero_grad()
                    losses.backward()
                    if args.train.clip_gradient > 0:
                        clip_grad_norm_(model.parameters(), args.train.clip_gradient)
                    optimizer.step()
                    if epoch == 1 and args.train.lr_warm_up:
                        sub_scheduler.step()
                    logger.update(loss_value=losses, lr=optimizer.param_groups[0]['lr'],
                                  batch_time=time.time() - start, **loss_dict)
                    step = epoch * len(train_loader) + iteration
                    if step % args.train.disp_interval == 0:
                        logger.print_log(epoch, iteration, len(train_loader))
                scheduler.step()
                is_final_epoch = epoch == args.train.epochs - 1
                checkpoint = run_dir / f'{run_slug}_epoch_{epoch:02d}.pth'
                state = {'epoch': epoch, 'model': model.state_dict(),
                         'optimizer': optimizer.state_dict(),
                         'lr_scheduler': scheduler.state_dict()}
                if epoch % 2 == 0 or is_final_epoch:
                    torch.save(state, checkpoint)
                row = {'epoch': epoch, 'loss': logger.loss_value.global_avg,
                       'detection_loss': logger.loss_detection.global_avg,
                       'reid_loss': logger.loss_reid.global_avg, 'mAP': None, 'rank1': None}
                row['pseudo_label_metrics'] = audit.summarize()
                if epoch % evaluate_every == 0 or epoch == args.train.epochs - 1:
                    result = _evaluate_prw_model(model, datasets, args, device)
                    row.update(mAP=result['mAP'], rank1=result['top_k'][0],
                               top_k=result['top_k'],
                               detection_precision=result['detection_precision'],
                               detection_recall=result['detection_recall'])
                    if result['mAP'] > best_map:
                        best_map = result['mAP']
                        best_path = run_dir / f'{run_slug}_best_mAP_epoch_{epoch:02d}.pth'
                        for previous_best in run_dir.glob(f'{run_slug}_best_mAP_epoch_*.pth'):
                            previous_best.unlink()
                        torch.save(state, best_path)
                        row['best_checkpoint'] = str(best_path)
                    row['best_mAP_so_far'] = best_map
                    row['mAP_drop_from_best'] = max(0.0, best_map - result['mAP'])
                with metrics_path.open('a') as stream:
                    stream.write(json.dumps(row) + '\n')
                print('EPOCH_METRICS ' + json.dumps(row), flush=True)

    PropagationTrainer().run()
    print(f'TRAINING_COMPLETE output={run_dir}', flush=True)


def _validate_dataset_variant(dataset_name, variant, experiment=None):
    """Reject combinations that do not have a dataset-specific training path."""
    if dataset_name == 'MOT20' and (variant not in ('baseline', 'osl') or experiment is not None):
        raise ValueError('MOT20 currently supports the CUCPS baseline and OSL variants only')
    if dataset_name == 'G2APS' and (
            variant not in ('baseline', 'osl', 'osl_cumulative_trajectory')
            or experiment is not None):
        raise ValueError(
            'G2APS currently supports the CUCPS baseline, OSL, and OSL cumulative trajectory variants only'
        )


def train(cfg, variant, experiment=None):
    dataset_name = cfg.get('dataset', {}).get('name', 'PRW')
    _validate_dataset_variant(dataset_name, variant, experiment)
    if experiment is not None:
        return train_propagation(cfg, variant, experiment)
    specification = validate_cucps_config(cfg, variant)
    datasets, get_model, paths = _load_cucps(cfg)
    from configs import args_faster_rcnn
    from lib.utils.misc import Nestedspace, get_lr_scheduler, get_optimizer
    import lib.utils.trainer as trainer_module
    from lib.utils.trainer import Trainer

    # The upstream trainer references time.time() without importing time.
    trainer_module.time = time
    training = cfg['training']
    checkpoint_prefix = (f'mot20_cucps_{variant}' if dataset_name == 'MOT20'
                         else _legacy_run_slug(variant, dataset_name))
    subset_fraction = float(training.get('subset_fraction', 1.0))
    subset_seed = int(training.get('subset_seed', 0))
    if dataset_name == 'G2APS' and subset_fraction < 1:
        checkpoint_prefix += f'_subset{int(round(100 * subset_fraction)):02d}pct'
    run_root = paths[('training', 'output_root')] / variant
    run_dir = run_root / datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir.mkdir(parents=True, exist_ok=False)
    cli = [
        '--dataset', dataset_name, '--num_pids', str(training['num_pids']),
        '--num_cq_size', str(training['num_cq_size']),
        '--lr_decay_step', str(training['lr_decay_step']),
        '--batch_size', str(training['batch_size']), '--nw', str(training['workers']),
        '--epochs', str(_exclusive_epoch_end(training['epochs'])),
        '--path', str(run_dir), '--seed', str(training['seed']), '--device', cfg['runtime']['device'],
    ]
    parser = args_faster_rcnn()
    if dataset_name in ('MOT20', 'G2APS'):
        # The upstream parser only permits the two identity counts used by
        # PRW and CUHK-SYSU. Other datasets have their own training identity counts.
        for action in parser._actions:
            if action.dest in ('dataset', 'num_pids'):
                action.choices = None
    args = parser.parse_args(cli, namespace=Nestedspace())
    args.train.checkpoint_prefix = checkpoint_prefix
    if args.dataset != dataset_name:
        raise ValueError(f'Expected dataset {dataset_name}, received {args.dataset}')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = _resolve_device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is not available')
    if device.type == 'cuda':
        torch.cuda.set_device(device)

    train_loader, train_info = datasets.get_data_loader(args, train=True)
    print(f'{dataset_name} train images: {len(train_loader.dataset)}; memory instances: {len(train_info[0])}', flush=True)
    frame_pairs = next_frame_indices(train_loader.dataset.record)
    frame_gaps = ([
        frame_number_gap(train_loader.dataset.record[source_index],
                         train_loader.dataset.record[next_index])
        for source_index, next_index in frame_pairs.items()
    ] if frame_pairs else [])
    if variant != 'baseline':
        prior_rows = prepare_temporal_prior(cfg, train_loader.dataset, device, paths, variant)
    else:
        prior_rows = None

    model = get_model(args, training=True, pretrained_backbone=True)
    model.roi_heads.reid_regressor.set_scene_vector(train_info)
    if prior_rows is not None:
        expected = model.roi_heads.reid_regressor.clustering.cnt2snum.numel()
        if len(prior_rows) != expected:
            raise ValueError(f'Temporal-prior rows ({len(prior_rows)}) do not match CUCPS memory ({expected})')
        if variant == 'graph':
            _attach_temporal_graph(model.roi_heads.reid_regressor.clustering, prior_rows, cfg['temporal_graph'])
        else:
            _attach_temporal_prior(model.roi_heads.reid_regressor.clustering, prior_rows,
                                   float(cfg['temporal_prior']['weight']))
    model.to(device)
    optimizer = get_optimizer(args, model)
    scheduler = get_lr_scheduler(args, optimizer)
    if args.resume is not None:
        from lib.utils.misc import resume_from_checkpoint
        args, model, optimizer, scheduler = resume_from_checkpoint(args, model, optimizer, scheduler)

    args.export_to_json(str(run_dir / 'args.json'))
    trajectory_variant = resolve_trajectory_variant(variant)
    metadata = {
        'dataset': dataset_name,
        'evaluation_protocol': ('G2APS official TestG50 (50 gallery images per query)'
                                if dataset_name == 'G2APS' else None),
        'train_sequences': cfg.get('mot20', {}).get('train_sequences'),
        'holdout_sequences': cfg.get('mot20', {}).get('holdout_sequences'),
        'sample_rate': ('1 FPS (frame 1, then each sequence frameRate)'
                        if dataset_name == 'MOT20' else None),
        'variant': variant,
        'checkpoint_prefix': checkpoint_prefix,
        'train_subset': (getattr(train_loader.dataset, 'train_subset_info', None)
                         if dataset_name == 'G2APS' else None),
        'execution_host': os.uname().nodename,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
        'temporal_graph': cfg.get('temporal_graph') if variant == 'graph' else None,
        'requested_epochs': int(training['epochs']),
        'trainer_epoch_end_exclusive': int(args.train.epochs),
        'train_image_count': len(train_loader.dataset),
        'train_memory_instance_count': len(train_info[0]),
        'train_subset_fraction': subset_fraction if dataset_name == 'G2APS' else None,
        'train_subset_seed': subset_seed if dataset_name == 'G2APS' else None,
        'temporal_weight': float(cfg['temporal_prior']['weight']) if variant not in ('baseline', 'graph') else 0.0,
        'temporal_prior_cache': str(paths[('temporal_prior', 'cache')]) if variant != 'baseline' else None,
        'motion_checkpoint': _motion_checkpoint_path(paths, variant, cfg),
        'trajectory_task': trajectory_variant.task if trajectory_variant else None,
        'horizon_policy': (cfg.get('temporal_prior', {}).get('horizon_policy')
                           if trajectory_variant else None),
        'temporal_propagation_enabled': variant == 'graph',
        'pose_checkpoint': (str(paths[('motion', 'pose_checkpoint')])
                            if specification and specification.pose_fusion
                                and trajectory_variant is None
                            else None),
        'pose_model': cfg['motion'].get('pose', {}).get('model') if specification and specification.pose_fusion else None,
        'pose_annotations_used': False,
        'prw_identity_labels_used_for_training': False,
        'next_frame_pairs': len(frame_pairs),
        'excluded_missing_train_images': getattr(
            train_loader.dataset, 'excluded_missing_images', []),
        'frame_number_gap': ({
            'min': int(min(frame_gaps)),
            'median': float(np.median(frame_gaps)),
            'p90': float(np.percentile(frame_gaps, 90)),
            'max': int(max(frame_gaps)),
        } if frame_gaps else None),
    }
    (run_dir / 'experiment.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'variant={variant} output={run_dir} temporal_weight={metadata["temporal_weight"]}', flush=True)
    Trainer(args, model, train_loader, optimizer, scheduler, device).run()
    checkpoints = sorted(run_dir.glob(f'{checkpoint_prefix}_epoch_*.pth'))
    print('TRAINING_COMPLETE checkpoints=' + ','.join(str(path) for path in checkpoints), flush=True)


def evaluate(cfg, checkpoint):
    _, get_model, _ = _load_cucps(cfg)
    from lib.utils.misc import Nestedspace
    import lib.utils.evaluator as evaluator_module
    _install_numpy_detection_compatibility(evaluator_module)
    from runs.test import main as official_test

    # Build the same test arguments used by CUCPS and let it read run args.json.
    new_args = Nestedspace()
    new_args.test = Nestedspace()
    new_args.test.checkpoint_name = str(Path(checkpoint).resolve())
    result = official_test(new_args, get_model)
    dataset_name = cfg.get('dataset', {}).get('name', 'PRW')
    sidecar = _official_metrics_path(checkpoint, dataset_name)
    if not sidecar.is_file():
        raise RuntimeError(f'Official CUCPS evaluation did not write {sidecar}; result={result}')
    print(f'OFFICIAL_EVALUATION_COMPLETE metrics={sidecar}', flush=True)


def compare(checkpoints, output):
    """Compare any trained variants against the required baseline."""
    if 'baseline' not in checkpoints:
        raise ValueError('A baseline checkpoint is required')
    variants, metrics = {}, {}
    for variant, checkpoint in checkpoints.items():
        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(f'{variant} checkpoint does not exist: {path}')
        experiment_path = path.parent / 'experiment.json'
        metric_path = path.with_name(path.name.replace('.pth', '-regular.json'))
        if not experiment_path.is_file() or not metric_path.is_file():
            raise FileNotFoundError(f'Run official test for {variant} first: {metric_path}')
        experiment = json.loads(experiment_path.read_text())
        stored_variant = experiment.get('variant')
        same_variant = stored_variant == variant
        if not same_variant and stored_variant not in (None, 'baseline', 'graph') and variant not in ('baseline', 'graph'):
            same_variant = resolve_cucps_variant(stored_variant) == resolve_cucps_variant(variant)
        if not same_variant:
            raise ValueError(f'{path} is tagged {experiment.get("variant")}, expected {variant}')
        variants[variant] = {
            'checkpoint': str(path.resolve()),
            'temporal_weight': experiment['temporal_weight'],
            'metrics': json.loads(metric_path.read_text()),
        }
        metrics[variant] = variants[variant]['metrics']
    base = metrics['baseline']
    for variant, row in variants.items():
        row['delta'] = {
            'mAP_percentage_points': 100 * (row['metrics']['mAP'] - base['mAP']),
            'rank1_percentage_points': 100 * (row['metrics']['top_k'][0] - base['top_k'][0]),
        }
    report = {
        'protocol': 'Official CUCPS PRW regular full-gallery evaluation',
        'variants': variants,
    }
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: v['delta'] for k, v in variants.items()}, indent=2), flush=True)
    print(f'Saved comparison: {output}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='action', required=True)
    for action in ('train', 'test'):
        sub = subparsers.add_parser(action)
        sub.add_argument('--config', required=True)
        if action == 'train':
            sub.add_argument('--variant', required=True, choices=('baseline', 'temporal', 'pose_p1', 'pose_p2', 'graph', 'full_bbox_a', 'full_bbox_b', 'full_bbox_c', 'full_bbox_pose1', 'full_bbox_pose2', 'full_bbox_pose_seg', 'e2c', 'osl', 'osl_s', 'osl_multi_horizon', 'e2b_cumulative_trajectory', 'osl_cumulative_trajectory', 'osl_s_cumulative_trajectory', 'osl_cumulative_trajectory_s_b'))
            sub.add_argument('--experiment', choices=('e0', 'e1', 'e2', 'e3', 'e4'),
                             help='Run temporal propagation ablation for predictor e2c/osl/osl_s')
        else:
            sub.add_argument('--checkpoint', required=True)
    sub = subparsers.add_parser('compare')
    sub.add_argument('--baseline-checkpoint', required=True)
    sub.add_argument('--temporal-checkpoint')
    sub.add_argument('--pose-p1-checkpoint')
    sub.add_argument('--pose-p2-checkpoint')
    sub.add_argument('--model-checkpoint', action='append', default=[], metavar='VARIANT=PATH',
                     help='Additional named model checkpoint; repeat for each variant')
    sub.add_argument('--output', required=True)
    args = parser.parse_args()
    if args.action == 'compare':
        checkpoints = {'baseline': args.baseline_checkpoint}
        checkpoints.update({variant: path for variant, path in (
            ('temporal', args.temporal_checkpoint), ('pose_p1', args.pose_p1_checkpoint),
            ('pose_p2', args.pose_p2_checkpoint),
        ) if path})
        for item in args.model_checkpoint:
            name, separator, path = item.partition('=')
            if not separator or not path or name in checkpoints or name in ('baseline', 'graph'):
                parser.error('--model-checkpoint requires a unique model VARIANT=PATH')
            resolve_cucps_variant(name)
            checkpoints[name] = path
        compare(checkpoints, args.output)
        return
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text())
    if args.action == 'train':
        train(cfg, args.variant, args.experiment)
    else:
        evaluate(cfg, args.checkpoint)


if __name__ == '__main__':
    main()
