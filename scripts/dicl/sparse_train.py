#!/usr/bin/env python
"""Run pinned DICL training with memory bounded equivalent clustering."""
import importlib
import inspect
import runpy
import sys
from pathlib import Path

from sparse_cluster import sparse_build_dist, apply_sparse_temporal_prior, reliability_scores


def install_sparse_clustering():
    module = importlib.import_module('mmdet.core.label_generators.dbscan_context')
    package = importlib.import_module('mmdet.core.label_generators')
    source = inspect.getsource(module.label_generator_dbscan_context)
    old_dist = '        dist = build_dist(cfg.PSEUDO_LABELS, features, verbose=True)'
    if source.count(old_dist) != 1:
        raise RuntimeError('Unexpected DICL clustering code: cannot install sparse adapter')
    source = source.replace(old_dist, '''        dist = sparse_build_dist(cfg, features)
        temporal_cfg = cfg.get('TEMPORAL_PRIOR', None)
        if temporal_cfg and temporal_cfg.get('enabled', False):
            dist = apply_sparse_temporal_prior(dist, features, all_inds, temporal_cfg)''')
    # A prior PRW run may already have installed the dense temporal hook.
    old_hook = '''        temporal_cfg = cfg.get('TEMPORAL_PRIOR', None)
        if temporal_cfg and temporal_cfg.get('enabled', False):
            dist = apply_temporal_prior(dist, features, all_inds, temporal_cfg)
'''
    source = source.replace(old_hook, '')
    begin = source.index('        # compute R_indep and R_comp')
    end = source.index('        assert (R_comp.min()', begin)
    source = source[:begin] + '''        # Same cluster intersections without materializing N x N label matrices.
        R_comp, R_indep = reliability_scores(labels_normal, labels_tight, labels_loose)
''' + source[end:]
    module.__dict__.update(sparse_build_dist=sparse_build_dist,
                           apply_sparse_temporal_prior=apply_sparse_temporal_prior,
                           reliability_scores=reliability_scores)
    exec(compile(source, '<dicl-sparse-clustering>', 'exec'), module.__dict__)
    package.LabelGenerator._LabelGenerator__factory['dbscan_context'] = module.label_generator_dbscan_context


def main():
    install_sparse_clustering()
    train = Path(__file__).resolve().parents[2] / 'external/DICL/tools/train.py'
    sys.argv[0] = str(train)
    runpy.run_path(str(train), run_name='__main__')


if __name__ == '__main__':
    main()
