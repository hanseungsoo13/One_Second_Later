"""Multi-horizon FDE, ADE and fixed-area coverage in original image coordinates."""
from collections import defaultdict
import torch
from .trajectory import HORIZON_NAMES, HORIZON_STEPS, coverage


class TrajectoryMetrics:
    def __init__(self, task, area_fraction):
        self.task, self.area_fraction = task, area_fraction
        self.stats = defaultdict(float)

    def update(self, batch, logits):
        b, _, h, w = logits.shape; ih, iw = batch['image'].shape[-2:]
        target = batch['trajectory_original'][:, list(HORIZON_STEPS)]
        if self.task == 'endpoint':
            idx = logits.float().flatten(2).argmax(-1)
            xy = torch.stack(((idx % w + .5) * iw / w, (idx // w + .5) * ih / h), -1)
            xy = (xy - batch['offset'][:, None, :]) / batch['scale'][:, None, :]
            error = (xy - target).norm(dim=-1)
            for i, name in enumerate(HORIZON_NAMES): self.stats[f'{name}/fde_px_sum'] += error[:,i].sum().item()
            self.stats['ade_sum'] += error.mean(dim=1).sum().item()
        endpoints, actual_area = coverage(logits, batch['trajectory_unclipped'], (ih,iw), 'endpoint', self.area_fraction, batch['trajectory_visible'])
        paths = coverage(logits, batch['trajectory_unclipped'], (ih,iw), 'trajectory', self.area_fraction, batch['trajectory_visible'])[0] if self.task == 'trajectory' else None
        for name in HORIZON_NAMES:
            for prefix, data in (('endpoint',endpoints), ('path',paths)):
                if data is None: continue
                hit, valid, total = data[name]
                for key, val in (('hits',hit),('visible',valid),('total',total)):
                    self.stats[f'{name}/{prefix}_{key}'] += val
        self.stats['count'] += b
        self.stats['area_fraction'] = actual_area

    def result(self):
        n = self.stats['count']; out = {'count':int(n), 'area_fraction':self.stats['area_fraction']}
        if not n: return out
        if self.task == 'endpoint':
            out['ade_4_horizons_px'] = self.stats['ade_sum'] / n
            for name in HORIZON_NAMES: out[f'{name}/fde_px'] = self.stats[f'{name}/fde_px_sum']/n
        for name in HORIZON_NAMES:
            for prefix in (('endpoint','path') if self.task == 'trajectory' else ('endpoint',)):
                valid = self.stats[f'{name}/{prefix}_visible']; total=self.stats[f'{name}/{prefix}_total']
                out[f'{name}/{prefix}_coverage'] = self.stats[f'{name}/{prefix}_hits']/valid if valid else None
                out[f'{name}/{prefix}_visible'] = int(valid)
                out[f'{name}/{prefix}_total'] = int(total)
        return out
