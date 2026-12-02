"""Analysis-only PRW pseudo-label metrics, isolated from the mining decisions."""

import re

import torch


_CAMERA = re.compile(r"c(\d+)s\d+_\d+\.jpg$")


def prw_identity_metadata(records, num_instances):
    """Create GT/camera lookup arrays for analysis, indexed by CUCPS memory id."""
    identities = [-1] * num_instances
    cameras = [-1] * num_instances
    seen = set()
    for record in records:
        name = record['im_name']
        match = _CAMERA.fullmatch(name)
        if not match:
            raise ValueError(f'Invalid PRW image name: {name}')
        ids = torch.as_tensor(record['cnt']).reshape(-1).tolist()
        labels = torch.as_tensor(record['gt_pids']).reshape(-1).tolist()
        if len(ids) != len(labels):
            raise ValueError(f'PRW GT and cnt length mismatch in {name}')
        for memory_id, identity in zip(ids, labels):
            index = int(memory_id) - 1
            if index < 0 or index >= num_instances or index in seen:
                raise ValueError('PRW identity metadata does not map uniquely to CUCPS memory')
            seen.add(index)
            identities[index] = int(identity)
            cameras[index] = int(match.group(1))
    if len(seen) != num_instances or any(camera < 0 for camera in cameras):
        raise ValueError('Incomplete camera metadata for CUCPS memory')
    return identities, cameras


class PseudoLabelAudit:
    """Accumulate observed training pseudo labels; GT is read only in summarize()."""

    def __init__(self, identities, cameras):
        self.identities = identities
        self.cameras = cameras
        self.identity_counts = {}
        self.identity_camera_counts = {}
        for identity, camera in zip(identities, cameras):
            if identity < 0:
                continue
            self.identity_counts[identity] = self.identity_counts.get(identity, 0) + 1
            key = (identity, camera)
            self.identity_camera_counts[key] = self.identity_camera_counts.get(key, 0) + 1
        self.final = {}
        self.baseline = {}

    @staticmethod
    def _rows(targets, labels):
        result = {}
        for row, target in enumerate(targets.detach().cpu().tolist()):
            target = int(target)
            if target in result:
                continue
            result[target] = set(torch.nonzero(labels[row] > 0).flatten().detach().cpu().tolist()) - {target}
        return result

    def observe(self, targets, final_labels, baseline_labels):
        self.final.update(self._rows(targets, final_labels))
        self.baseline.update(self._rows(targets, baseline_labels))

    def reset(self):
        self.final.clear()
        self.baseline.clear()

    def summarize(self):
        observed_queries = {q for q in self.final if self.identities[q] >= 0}

        def scores(pairs, camera_relation=None, queries=None):
            known = [(q, p) for q, p in pairs
                     if self.identities[q] >= 0 and self.identities[p] >= 0]
            tp = sum(self.identities[q] == self.identities[p] for q, p in known)
            precision = tp / len(known) if known else 0.0
            queries = ({q for q, _ in pairs if self.identities[q] >= 0}
                       if queries is None else queries)
            total = 0
            for query in queries:
                identity, camera = self.identities[query], self.cameras[query]
                all_same_id = self.identity_counts.get(identity, 0) - 1
                same_camera = self.identity_camera_counts.get((identity, camera), 0) - 1
                total += (same_camera if camera_relation is True else
                          all_same_id - same_camera if camera_relation is False else all_same_id)
            recall = tp / total if total else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            return {'precision': precision, 'recall': recall, 'f1': f1,
                    'true_positive': tp, 'predicted_pairs': len(known),
                    'ground_truth_pairs_for_observed_queries': total}

        final_pairs = {(q, p) for q, values in self.final.items() for p in values if p != q}
        base_pairs = {(q, p) for q, values in self.baseline.items() for p in values if p != q}
        same = {(q, p) for q, p in final_pairs if self.cameras[q] == self.cameras[p]}
        cross = final_pairs - same
        additions = final_pairs - base_pairs
        removals = base_pairs - final_pairs
        sizes = [len(self.final[q]) for q in self.final]
        removed_score = scores(removals)
        return {
            'overall': scores(final_pairs, queries=observed_queries),
            'same_camera': scores(same, True, observed_queries),
            'cross_camera': scores(cross, False, observed_queries),
            'new_positive_precision': scores(additions)['precision'],
            'new_positive_count': len(additions),
            'removed_positive_false_fraction': (1.0 - removed_score['precision']
                                                if removals and removed_score['predicted_pairs'] else None),
            'removed_positive_count': len(removals),
            'mean_positive_set_size': sum(sizes) / len(sizes) if sizes else 0.0,
            'observed_queries': len(self.final),
        }
