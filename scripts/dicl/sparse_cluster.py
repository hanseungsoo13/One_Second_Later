"""Memory bounded DICL clustering helpers for large datasets."""
import numpy as np
import torch
import torch.nn.functional as F
from scipy import sparse


def reliability_scores(normal, tight, loose):
    """Compute the original per-instance cluster IoUs using contingency counts."""
    a = normal.detach().cpu().numpy()
    def score(other):
        b = other.detach().cpu().numpy()
        _, ia, ca = np.unique(a, return_inverse=True, return_counts=True)
        _, ib, cb = np.unique(b, return_inverse=True, return_counts=True)
        _, pair, counts = np.unique(np.stack((ia, ib), axis=1), axis=0,
                                     return_inverse=True, return_counts=True)
        intersection = counts[pair].astype(np.float32)
        union = (ca[ia] + cb[ib] - counts[pair]).astype(np.float32)
        return torch.from_numpy(1 - intersection / union)
    return score(tight), score(loose)


def sparse_jaccard(features, rank, k1, k2, threshold):
    """Return only Jaccard distances <= threshold, preserving explicit zeros."""
    n = len(rank)
    if not 0 < threshold < 1:
        raise ValueError('Sparse distance threshold must be between 0 and 1')
    rank = np.asarray(rank)
    def reciprocal(i, k):
        forward = rank[i, :k + 1]
        return forward[(rank[forward, :k + 1] == i).any(axis=1)]
    nn = [reciprocal(i, k1) for i in range(n)]
    half = [reciprocal(i, int(np.around(k1 / 2))) for i in range(n)]
    indptr = [0]
    indices, values = [], []
    for i in range(n):
        neighbors = nn[i]
        expanded = neighbors.copy()
        for candidate in neighbors:
            group = half[candidate]
            if len(np.intersect1d(group, neighbors)) > 2 / 3 * len(group):
                expanded = np.append(expanded, group)
        expanded = np.unique(expanded)
        x, y = features[i].unsqueeze(0).contiguous(), features[expanded]
        dist = ((x ** 2).sum(1, keepdim=True).expand(1, len(expanded)) +
                (y ** 2).sum(1, keepdim=True).expand(len(expanded), 1).t())
        dist.addmm_(x, y.t(), beta=1, alpha=-2)
        weights = F.softmax(-dist, dim=1).reshape(-1).cpu().numpy()
        indices.extend(expanded.tolist())
        values.extend(weights.tolist())
        indptr.append(len(indices))
    v = sparse.csr_matrix((np.asarray(values, np.float32), np.asarray(indices, np.int32),
                           np.asarray(indptr, np.int64)), shape=(n, n))
    del nn, half, indices, values, indptr
    if k2 != 1:
        selection = sparse.csr_matrix((np.full(n*k2, 1.0/k2, np.float32),
                                       rank[:, :k2].reshape(-1),
                                       np.arange(0, (n+1)*k2, k2)), shape=(n, n))
        v = (selection @ v).tocsr()
        v.sort_indices()
    inverted = v.tocsc()
    rows, cols, data = [], [], []
    for i in range(n):
        sums = np.zeros(n, dtype=np.float32)
        start, end = v.indptr[i:i+2]
        for column, value in zip(v.indices[start:end], v.data[start:end]):
            left, right = inverted.indptr[column:column+2]
            matches = inverted.indices[left:right]
            sums[matches] += np.minimum(value, inverted.data[left:right])
        candidates = np.flatnonzero(sums > 0)
        distances = np.maximum(0, 1 - sums[candidates] / (2 - sums[candidates]))
        selected = distances <= threshold
        rows.extend([i] * int(selected.sum()))
        cols.extend(candidates[selected].tolist())
        data.extend(distances[selected].tolist())
        if len(data) > 150000000:
            raise MemoryError('Sparse DICL neighborhood exceeds safety limit; stop before exhausting shared RAM')
        if i and i % 10000 == 0:
            print('Sparse Jaccard rows: {}/{}; edges: {}'.format(i, n, len(data)), flush=True)
    result = sparse.csr_matrix((np.asarray(data, np.float32), (rows, cols)), shape=(n, n))
    # The DBSCAN precomputed sparse interface requires explicit self-neighbors.
    result.setdiag(0)
    return result


def sparse_build_dist(cfg, features):
    from mmdet.core.label_generators.utils.faiss_utils import search_raw_array_pytorch
    import faiss
    settings = cfg.PSEUDO_LABELS
    if settings.dist_metric != 'jaccard' or int(settings.search_type) != 0:
        raise ValueError('Sparse DICL requires the official GPU Jaccard search')
    features = features.cuda().contiguous()
    resource = faiss.StandardGpuResources()
    resource.setDefaultNullStreamAllDevices()
    _, initial_rank = search_raw_array_pytorch(resource, features, features, int(settings.k1))
    threshold = float(max(settings.eps))
    prior = cfg.get('TEMPORAL_PRIOR', None)
    if prior and prior.get('enabled', False):
        if prior.get('method') != 'direct_distance':
            raise ValueError('Sparse DICL supports direct_distance OSL only')
        threshold += float(prior.get('lambda_osl', 0.03))
    return sparse_jaccard(features, initial_rank.cpu().numpy(), int(settings.k1), int(settings.k2), threshold)


def apply_sparse_temporal_prior(distance, features, image_ids, config):
    """Apply the established symmetric direct-distance prior to sparse candidates."""
    from temporal_prior import _load_cache, _FRAME_RE
    if not config or not config.get('enabled', False):
        return distance
    if config.get('method') != 'direct_distance':
        raise ValueError('Only direct_distance is supported for sparse clustering')
    rows, _, names = _load_cache(config)
    n = len(rows)
    if distance.shape != (n, n) or features.shape[0] != n or len(image_ids) != n:
        raise ValueError('G2APS prior and DICL memory dimensions do not match')
    weight = float(config.get('lambda_osl', 0.03))
    gap_limit = int(config.get('max_frame_gap', 50))
    if weight < 0 or gap_limit < 1:
        raise ValueError('Invalid OSL distance settings')
    # Cache rows point only forward in time, so each pair is represented once.
    pairs = {}
    for source, (destinations, scores) in enumerate(rows):
        a = _FRAME_RE.match(names[source])
        if not a:
            raise ValueError('Invalid temporal frame name: {}'.format(names[source]))
        for target, score in zip(destinations, scores):
            target = int(target)
            b = _FRAME_RE.match(names[target])
            if b and b.group(1) == a.group(1) and 0 < int(b.group(2)) - int(a.group(2)) <= gap_limit and score > 0:
                pair = (min(source, target), max(source, target))
                total, count = pairs.get(pair, (0.0, 0))
                pairs[pair] = (total + float(score), count + 1)
    # CSR indexing returns zero for absent edges; adding 1 makes absence distinct
    # from a stored zero distance. Distances above eps + lambda cannot enter DBSCAN.
    lookup = distance.copy()
    lookup.data += 1
    result = distance.tolil()
    changed = 0
    for (left, right), (total, count) in pairs.items():
        a, b = float(lookup[left, right]), float(lookup[right, left])
        if a == 0 and b == 0:
            continue
        # A missing direction lies above the retained threshold. Symmetry of the
        # Jaccard formula should make such a boundary case impossible to resolve.
        if a == 0 or b == 0:
            raise ValueError('Asymmetric sparse Jaccard edge at the retention boundary')
        corrected = max(0.0, (a + b - 2.0) * 0.5 - weight * total / count)
        result[left, right] = corrected
        result[right, left] = corrected
        changed += 1
    result = result.tocsr()
    result.setdiag(0)
    print('Sparse OSL direct distance: corrected {} pairs'.format(changed), flush=True)
    return result
