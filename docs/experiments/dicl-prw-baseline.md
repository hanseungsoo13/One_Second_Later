# DICL PRW baseline

This workflow runs the official DICL implementation at revision `6da6012ec0101ad02047ca7cba7b3eeb70d21d8c` on the local PRW dataset. It keeps DICL's detector, clustering, schedule, and PRW search scoring in upstream code. The maintained adapter only supplies local paths, run directories, and machine-readable metrics.

## Environment and data

From the repository root, create the isolated `dicl` environment and install the pinned checkout under ignored `external/DICL/`:

```bash
bash scripts/dicl/setup.sh
```

The environment uses Python 3.7, PyTorch 1.10.1 with CUDA 11.3, torchvision 0.11.2, and compiled MMCV 1.2.6 operators. Its NVCC and development headers are from CUDA 11.4, with GCC 10 for the legacy CUDA compiler. This supplies the files omitted by NVIDIA's runtime-only CUDA 11.3 package. It does not modify the existing `flypose` environment, `requirements.txt`, or `src/osl/`.

Validate the PRW data and DICL's committed PRW annotations before training:

```bash
python scripts/dicl/prepare_prw.py
# or
python scripts/dicl/prepare_prw.py \
  --prw-root /path/to/PRW-v16.04.20 \
  --dicl-root external/DICL
```

Validation checks `frames/`, `annotations/`, `frame_test.mat`, `query_info.txt`, both upstream COCO JSON files, and each JSON image reference. By default PRW is `/root/dataset/PersonSearch/PRW-v16.04.20`.

## Training

The default command runs DICL's published 26-epoch PRW schedule:

```bash
python scripts/dicl/run.py train
```

For a short setup smoke run, reduce the epoch count explicitly:

```bash
python scripts/dicl/run.py train --epochs 1
```

Paths and base settings are in `configs/dicl/prw.yaml`. Use `--prw-root`, `--dicl-root`, `--conda-env`, or `--output-dir` to override them. Each automatic run gets a unique directory under `outputs/dicl/prw/`; it contains `run.json`, upstream logs, and epoch checkpoints.

## Evaluation

Evaluate the final checkpoint produced by a full run:

```bash
python scripts/dicl/run.py evaluate \
  --checkpoint outputs/dicl/prw/<run-id>/epoch_26.pth
```

For a metric-path smoke check, the detector still computes all gallery detections and the official search evaluator scores only the first three probes:

```bash
python scripts/dicl/run.py evaluate \
  --checkpoint outputs/dicl/prw/<smoke-run-id>/epoch_1.pth \
  --max-probes 3
```

Evaluation outputs include the detector's `results_1000.pkl`, the official evaluator's `official-metrics.json`, and an enriched `metrics.json` with checkpoint, source revision, protocol, mAP, Rank-1/5/10, and probe count. The standard protocol uses detector threshold 0.5, excludes the probe image from its gallery, and ignores camera ID, matching the upstream evaluator defaults.

To compare checkpoints and find the best epoch by PRW mAP, evaluate every saved epoch checkpoint:

```bash
python scripts/dicl/evaluate_checkpoints.py \
  --run-dir outputs/dicl/prw/<run-id>
```

For the official final-epoch result only, select epoch 26 explicitly:

```bash
python scripts/dicl/evaluate_checkpoints.py \
  --run-dir outputs/dicl/prw/<run-id> \
  --epochs 26
```

The script writes per-epoch evaluation files plus `summary.csv` and `summary.json` under a unique `evaluations/<timestamp>/` folder. Evaluating all checkpoints repeats the full PRW detector inference for each epoch and can take substantially longer than evaluating only `epoch_26.pth`.

## Continue OSL work

Use the existing environment for OSL and CUCPS commands. On the current workspace that environment is `flypose`; the repository's clean-install instructions use the `osl` environment name:

```bash
conda activate flypose
python scripts/osl/train.py --config configs/osl/personpath22_pose2.yaml
```

The DICL scripts prefer the interpreter at `/root/workplace/miniconda3/envs/dicl/bin/python` (override with `DICL_ENV_PREFIX`) and fall back to `conda run -n dicl` when that prefix is unavailable. DICL+OSL uses a serialized sparse prior, so it does not import OSL's Python 3.10 code into the Python 3.7 DICL environment. The training runner applies the pinned DICL hook patch idempotently and reads the cache through a Python 3.7-compatible adapter.

## DICL + temporal prior

Five experiment configs are provided:

| Config | Prior | Distance update |
| --- | --- | --- |
| `configs/dicl/prw_osl_direct_distance.yaml` | OSL-S | Direct sparse `max(0, D_Jaccard - lambda_osl * L)` correction |
| `configs/dicl/prw_osl_positive.yaml` | OSL-S | Mutual high-confidence temporal matches reduce distance |
| `configs/dicl/prw_osl_negative.yaml` | OSL-S | Same-frame co-occurrence around a mutual match increases distance |
| `configs/dicl/prw_osl_both.yaml` | OSL-S | Positive and negative updates |
| `configs/dicl/prw_sb_both.yaml` | S+B | Positive and negative control |

Run each experiment with the same 26-epoch schedule as the baseline:

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/dicl/run.py train --config configs/dicl/prw_osl_direct_distance.yaml
CUDA_VISIBLE_DEVICES=2 python scripts/dicl/run.py train --config configs/dicl/prw_osl_positive.yaml
CUDA_VISIBLE_DEVICES=2 python scripts/dicl/run.py train --config configs/dicl/prw_osl_negative.yaml
CUDA_VISIBLE_DEVICES=2 python scripts/dicl/run.py train --config configs/dicl/prw_osl_both.yaml
CUDA_VISIBLE_DEVICES=2 python scripts/dicl/run.py train --config configs/dicl/prw_sb_both.yaml
```

Change `CUDA_VISIBLE_DEVICES` to an available GPU. Each config writes to its own timestamped run directory. Evaluation uses the same config that trained the checkpoint:

```bash
CUDA_VISIBLE_DEVICES=2 python scripts/dicl/run.py evaluate \
  --config configs/dicl/prw_osl_both.yaml \
  --checkpoint outputs/dicl/prw-osl-both/<run-id>/epoch_26.pth
```

Before applying any distance update, the adapter verifies the cache layout fingerprint against `frame_train.mat` and PRW annotation files, aligns prior boxes one-to-one to DICL annotations by IoU, and checks the DICL memory row count. It derives frame groups from this verified annotation mapping rather than relying on the separate memory image-ID values. The direct-distance config keeps forward pairs in the same PRW camera segment with a frame gap no greater than 50, aggregates available scores per unordered pair, and applies `max(0, D_Jaccard - lambda_osl * L)` symmetrically. It does not allocate a second dense matrix. The other configs use the appearance-filtered mutual-match strategy. DICL's three-epsilon reliability clustering and same-image context processing remain in place.

The initial config uses `positive_weight=0.03`, `negative_weight=0.03`, `location_weight=0.25`, and the listed confidence thresholds. These are starting experiment settings, not tuned or validated gains; keep them fixed when comparing E0–E4. The baseline config remains unchanged.
