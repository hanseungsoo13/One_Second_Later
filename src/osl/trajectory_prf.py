"""Micro pixel precision, recall, and F1 for cumulative path heatmaps."""

import torch


HORIZON_CHANNELS = {'1.0s': 1, '2.0s': 3}
DEFAULT_AREA_FRACTIONS = (0.01, 0.02, 0.05)


class TrajectoryPixelPRF:
    """Accumulate micro pixel PR/F1 for per-sample top-area path predictions."""

    def __init__(self, area_fractions=DEFAULT_AREA_FRACTIONS, target_threshold=0.5):
        self.area_fractions = tuple(float(value) for value in area_fractions)
        if not self.area_fractions or any(not 0 < value <= 1 for value in self.area_fractions):
            raise ValueError('area_fractions must contain values in (0, 1]')
        if not 0 <= target_threshold <= 1:
            raise ValueError('target_threshold must be in [0, 1]')
        self.target_threshold = float(target_threshold)
        self.sample_count = 0
        self.counts = None

    def update(self, logits, targets):
        if logits.ndim != 4 or logits.shape[1] != 4:
            raise ValueError('logits must have shape [B, 4, H, W]')
        if targets.shape != logits.shape:
            raise ValueError('targets must have the same shape as logits')

        flat_logits = logits.detach().float().flatten(2)
        flat_targets = targets.detach().flatten(2) >= self.target_threshold
        if self.counts is None:
            self.counts = torch.zeros(
                (len(HORIZON_CHANNELS), len(self.area_fractions), 3),
                dtype=torch.int64, device=logits.device)
        elif self.counts.device != logits.device:
            raise ValueError('all batches must be evaluated on the same device')

        pixels = flat_logits.shape[-1]
        for horizon_index, channel in enumerate(HORIZON_CHANNELS.values()):
            target = flat_targets[:, channel]
            for area_index, area in enumerate(self.area_fractions):
                top_k = max(1, min(pixels, round(pixels * area)))
                indices = flat_logits[:, channel].topk(top_k, dim=1).indices
                prediction = torch.zeros_like(target)
                prediction.scatter_(1, indices, True)
                tp = (prediction & target).sum()
                fp = (prediction & ~target).sum()
                fn = (~prediction & target).sum()
                self.counts[horizon_index, area_index] += torch.stack((tp, fp, fn))
        self.sample_count += int(logits.shape[0])

    def result(self):
        if self.counts is None:
            return {}
        counts = self.counts.cpu().tolist()
        output = {}
        for horizon_index, horizon in enumerate(HORIZON_CHANNELS):
            output[horizon] = {}
            for area_index, area in enumerate(self.area_fractions):
                tp, fp, fn = counts[horizon_index][area_index]
                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
                output[horizon][f'{area:g}'] = {
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'tp_pixels': tp,
                    'fp_pixels': fp,
                    'fn_pixels': fn,
                    'gt_positive_pixels': tp + fn,
                    'predicted_positive_pixels': tp + fp,
                }
        return output
