"""Horizon selection for the frozen OSL two-second predictors."""

import torch


def horizon_probability(logits, frame_gap, short_max_gap=25, long_min_gap=50,
                        task='endpoint'):
    """Select/interpolate 1s and 2s spatial probabilities for a PRW frame gap.

    Both OSL trajectory heads return four channels ordered as 0.6s, 1.0s,
    1.4s, and 2.0s. Gaps up to 25 frames use 1.0s; gaps from 50 frames use
    2.0s; intermediate gaps linearly blend those endpoint heatmaps.
    Longer gaps remain capped at the model's 2.0s prediction.
    """
    if logits.ndim != 4 or logits.shape[1] != 4:
        raise ValueError('Expected four OSL horizon heatmaps [B, 4, H, W]')
    if frame_gap <= 0 or short_max_gap <= 0 or long_min_gap <= short_max_gap:
        raise ValueError('Expected positive frame gap and 0 < short_max_gap < long_min_gap')

    if task == 'endpoint':
        # endpoint_loss is a spatial cross-entropy for each horizon.
        probabilities = logits.float().flatten(2).softmax(2).reshape_as(logits)
    elif task == 'trajectory':
        # trajectory_loss is a per-pixel BCE for cumulative path coverage.
        probabilities = logits.float().sigmoid()
    else:
        raise ValueError(f'Unknown two-second OSL task: {task}')
    one_second = probabilities[:, 1]
    two_seconds = probabilities[:, 3]
    if frame_gap <= short_max_gap:
        return one_second
    if frame_gap >= long_min_gap:
        return two_seconds
    long_weight = (frame_gap - short_max_gap) / (long_min_gap - short_max_gap)
    return one_second * (1.0 - long_weight) + two_seconds * long_weight
