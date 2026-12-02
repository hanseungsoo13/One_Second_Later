"""Two-second trajectory targets, losses, and spatial coverage metrics."""
import torch
import torch.nn.functional as F

HORIZON_STEPS = (3, 5, 7, 10)
HORIZON_NAMES = ('0.6s', '1.0s', '1.4s', '2.0s')


def _grid(logits, image_size):
    h, w = logits.shape[-2:]; ih, iw = image_size
    y = (torch.arange(h, device=logits.device, dtype=torch.float32) + .5) * ih / h
    x = (torch.arange(w, device=logits.device, dtype=torch.float32) + .5) * iw / w
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    return xx[None], yy[None], iw / w, ih / h


def endpoint_loss(logits, points, image_size, sigma):
    if logits.shape[1] != 4 or points.shape[1:] != (4, 2):
        raise ValueError('Expected four horizon heatmaps and four target points')
    xx, yy, sx, sy = _grid(logits, image_size)
    dx = (xx[:, None] - points[:, :, 0, None, None]) / (sx * sigma)
    dy = (yy[:, None] - points[:, :, 1, None, None]) / (sy * sigma)
    q = torch.exp(-.5 * (dx.square() + dy.square()))
    q = q.flatten(2); q = q / q.sum(-1, keepdim=True).clamp_min(1e-12)
    return -(q * F.log_softmax(logits.float().flatten(2), dim=-1)).sum(-1).mean()


def trajectory_targets(logits, points, image_size, sigma):
    """Maximum Gaussian along connected line segments, cumulative per horizon."""
    if logits.shape[1] != 4 or points.shape[1:] != (11, 2):
        raise ValueError('Expected four heatmaps and 11 trajectory points')
    xx, yy, sx, sy = _grid(logits, image_size)
    xx, yy = xx / sx, yy / sy
    points = points.float() / points.new_tensor([sx, sy])
    target = torch.zeros_like(logits[:, 0], dtype=torch.float32)
    output = []
    for step in range(1, 11):
        a, b = points[:, step-1], points[:, step]
        ax, ay = a[:, 0, None, None], a[:, 1, None, None]
        vx, vy = (b-a)[:, 0, None, None], (b-a)[:, 1, None, None]
        t = (((xx-ax)*vx + (yy-ay)*vy) / (vx.square()+vy.square()).clamp_min(1e-12)).clamp(0, 1)
        dist2 = (xx-ax-t*vx).square() + (yy-ay-t*vy).square()
        target = torch.maximum(target, torch.exp(-.5 * dist2 / (sigma*sigma)))
        if step in HORIZON_STEPS: output.append(target)
    return torch.stack(output, dim=1)


def trajectory_loss(logits, targets):
    """Per sample/horizon balance of soft foreground and background BCE."""
    loss = F.binary_cross_entropy_with_logits(logits.float(), targets.float(), reduction='none')
    fg, bg = targets.flatten(2), (1-targets).flatten(2)
    loss = loss.flatten(2)
    return .5 * ((loss*fg).sum(-1)/fg.sum(-1).clamp_min(1e-12) + (loss*bg).sum(-1)/bg.sum(-1).clamp_min(1e-12)).mean()


def coverage(logits, points, image_size, mode, area_fraction, point_visible=None):
    """Coverage of visible GT points at exactly the same top-k spatial area."""
    if not 0 < area_fraction <= 1: raise ValueError('area_fraction must be in (0, 1]')
    b, channels, h, w = logits.shape
    if channels != 4: raise ValueError('Expected four heatmaps')
    k = max(1, min(h*w, round(h*w*area_fraction)))
    indices = logits.flatten(2).topk(k, dim=-1).indices
    mask = torch.zeros((b, 4, h*w), device=logits.device, dtype=torch.bool)
    mask.scatter_(2, indices, True)
    ih, iw = image_size
    output = {}
    for i, (step, name) in enumerate(zip(HORIZON_STEPS, HORIZON_NAMES)):
        p = points[:, step:step+1] if mode == 'endpoint' else points[:, :step+1]
        valid = (p[..., 0] >= 0) & (p[..., 0] < iw) & (p[..., 1] >= 0) & (p[..., 1] < ih)
        if point_visible is not None:
            valid = valid & (point_visible[:, step:step+1] if mode == 'endpoint' else point_visible[:, :step+1])
        ix = (p[..., 0] * w / iw).floor().long().clamp(0, w-1)
        iy = (p[..., 1] * h / ih).floor().long().clamp(0, h-1)
        hits = mask[:, i].gather(1, iy*w+ix) & valid
        output[name] = (hits.sum().item(), valid.sum().item(), valid.numel())
    return output, k / (h*w)
