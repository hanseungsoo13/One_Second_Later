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

The DICL scripts prefer the interpreter at `/root/workplace/miniconda3/envs/dicl/bin/python` (override with `DICL_ENV_PREFIX`) and fall back to `conda run -n dicl` when that prefix is unavailable. They do not import OSL modules. A later DICL+OSL experiment can export a serialized OSL prior from the existing OSL environment and consume that file in a DICL-side adapter; score fusion is outside this baseline.
