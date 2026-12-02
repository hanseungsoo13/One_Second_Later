# PersonPath22: two-second trajectory experiments

multi-horizon and cumulative trajectory use the same frozen DINOv3, person crop and P2 gated pose fusion,
optimizer, Gaussian sigma and chronological train/validation scene split as
`configs/personpath22_osl.yaml`. Only the last decoder layer has four output
channels. Existing single-horizon models and checkpoints retain one channel.

The input records are generated from the existing one-second dataset and its
original `summary.json` annotation paths. For each current example, the builder
requires the same person to have valid visible bounding boxes at each of the
next 10 annotation timestamps. It rejects gaps over 300 ms and timestamps more
than 100 ms from the ideal 200 ms grid. Every 2-second training trajectory ends
before the original 80% frame boundary; validation starts at or after it.
Same image, box and pose cache keys are retained. Current-image pixels and
current box/pose are the only model inputs; future points are labels only.
The four actual horizons use annotation steps 3, 5, 7 and 10 (approximately
0.6, 1.0, 1.4 and 2.0 seconds) and each record stores the actual timestamps.

multi-horizon minimizes mean spatial cross entropy for four normalized Gaussian endpoints.
cumulative trajectory uses the maximum Gaussian distance to each connected path segment for the
cumulative path to each horizon. BCE is weighted equally between soft
foreground and background for each sample and horizon. Gaussian sigma is in
heatmap cells, as in the existing model.

Validation reports multi-horizon per-horizon pixel FDE and four-horizon ADE; both models
report endpoint inclusion at a fixed top-5% heatmap area. cumulative trajectory also reports the
fraction of annotated path points included in that same fixed area. The actual
fraction after rounding and the number of visible and total points are reported;
points outside the visible heatmap do not count toward the inclusion denominator.
FDE retains the original, unclipped ground-truth position. Change
`prediction.area_fraction` in YAML to compare other common area budgets.
Checkpoint selection uses four-horizon ADE for multi-horizon and validation balanced BCE
for cumulative trajectory; early stopping uses the same patience as the baseline. No PRW integration
is included in these PersonPath22 experiments.

```bash
cd /root/workplace/assignment/principle_of_deeplearning/One_Second_Later
PY=/root/workplace/miniconda3/envs/flypose/bin/python
$PY scripts/osl/build_trajectory2s.py --source ../PersonPath22_ground_view --output outputs/personpath22-trajectory2s/data
CUDA_VISIBLE_DEVICES=<GPU> $PY -u scripts/osl/train.py --config configs/personpath22_trajectory_multi_horizon.yaml
CUDA_VISIBLE_DEVICES=<GPU> $PY -u scripts/osl/train.py --config configs/personpath22_trajectory_cumulative_trajectory.yaml
CUDA_VISIBLE_DEVICES=<GPU> $PY -u scripts/osl/evaluate.py --config configs/personpath22_trajectory_multi_horizon.yaml --checkpoint outputs/personpath22-trajectory2s/multi_horizon/best.pt
CUDA_VISIBLE_DEVICES=<GPU> $PY -u scripts/osl/evaluate.py --config configs/personpath22_trajectory_cumulative_trajectory.yaml --checkpoint outputs/personpath22-trajectory2s/cumulative_trajectory/best.pt
```

Dataset preparation refuses to overwrite its output directory. Change the output
path in the builder and both YAMLs to rebuild. Each training output must also
be unique. Pose caches in the baseline YAML must already exist. Source images
are referenced in place; no images, caches or experiment results belong in Git.
