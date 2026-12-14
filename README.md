# One Second Later: Training and Evaluation

This project trains One Second Later (OSL) on PersonPath22 to predict future pedestrian locations, then uses those predictions to train and evaluate CUCPS and DICL person search models on PRW and G2APS.

Run all commands below from the `One_Second_Later` directory. Use the supplied datasets and checkpoints; dataset download instructions are not included. The supplied proposed-model checkpoints are in `outputs/checkpoints/official_proposed/`. Checkpoints, datasets, and external dependencies are not included in Git. A new training run is not guaranteed to reproduce the recorded metrics exactly, even with the same settings.

## Environment setup

You need Linux, an NVIDIA GPU, a CUDA driver, Conda, and Git. Use the Python 3.11 `flypose` environment for CUCPS and OSL, and a separate `dicl` environment for DICL. The following example installs PyTorch for CUDA 12.4.

```bash
conda create -n flypose python=3.11 -y
conda activate flypose
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt onnxruntime

# Set up CUCPS and DINOv3
mkdir -p external
git clone https://github.com/VIP-Lab-UNIST/CUCPS_official.git external/CUCPS_official
git -C external/CUCPS_official checkout d6f1cf2d727300f655bbb871e6c45f5eaf4e45fb
git clone https://github.com/facebookresearch/dinov3.git external/dinov3
git -C external/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751

# Set up DICL and its separate Conda environment
bash scripts/dicl/setup.sh
```

If the external code already exists at these paths, check its version and environment instead of cloning it again. Obtain the DINOv3 ViT-B/16 weights separately and set `motion.weights` in the relevant YAML, or `model.weights` in the OSL training YAML. The DICL environment uses `environment-dicl.yml`. The complete fresh installation was not rerun when this document was updated. GPU ONNX Runtime pose inference also requires a compatible GPU provider in the environment.

## Dataset preparation

Arrange the supplied files as described below and set the actual root paths in the YAML files identified in each training and evaluation section. Replace `/path/to/...` with the supplied file locations.

- **PRW:** A root containing `frames/`, `annotations/`, `frame_train.mat`, `frame_test.mat`, and `query_info.txt`. DICL also requires `train_pid.json` and `test_pid.json` in `external/DICL/demo/anno/prw/`. Run `python scripts/dicl/prepare_prw.py --prw-root /path/to/PRW` to **validate** the dataset and annotation paths.
- **G2APS:** A root containing `Image/SSM/` and `annotation/`. Generate the train/test annotations used by DICL with the `prepare` command in the G2APS DICL section below.
- **PersonPath22:** To train OSL, provide the ground-view images for each sequence, `train.jsonl`, `val.jsonl`, `summary.json`, and the original annotations. To use a supplied checkpoint without training OSL, prepare that checkpoint and the required prior cache.

If the supplied PersonPath22 data consists of raw videos and amodal annotations, generate the ground-view data and cumulative trajectory labels with the commands below. The output directories **must not already exist**. Skip these steps if the processed data is supplied.

```bash
conda activate flypose
python scripts/osl/build_personpath22.py \
  --video-dir /path/to/personpath22/videos \
  --annotation-dir /path/to/personpath22/amodal_annotations \
  --output /path/to/PersonPath22_ground_view

python scripts/osl/build_trajectory2s.py \
  --source /path/to/PersonPath22_ground_view \
  --output /path/to/PersonPath22_trajectory
```

## OSL training

The image paths in the generated JSONL files and the original annotation paths recorded in `summary.json` must be accessible in the execution environment. To train OSL cumulative, set `data.root` and `model.weights` in both `configs/personpath22_osl.yaml` and `configs/personpath22_trajectory_cumulative_trajectory.yaml`, check the pose cache path, and run:

```bash
python scripts/osl/cache_pose.py --config configs/personpath22_osl.yaml --split train
python scripts/osl/cache_pose.py --config configs/personpath22_osl.yaml --split val
CUDA_VISIBLE_DEVICES=0 python scripts/osl/train.py \
  --config configs/personpath22_trajectory_cumulative_trajectory.yaml
```

Set `motion.trajectory_checkpoint` in the CUCPS training configurations below to the resulting OSL checkpoint. The OSL-S prior cache required for PRW DICL must be supplied separately or prepared for the corresponding model and dataset. Replace `CUDA_VISIBLE_DEVICES=0` with an available GPU number.

## PRW: OSL-based CUCPS training and evaluation

**Configuration:** Set `prw.root` in `configs/experiments/prw_osl_seed0_second20_gpu9_20261214.yaml` to the supplied PRW dataset path. For training, set `motion.trajectory_checkpoint` to the supplied PersonPath OSL cumulative checkpoint and `motion.weights` to the DINOv3 weights. Set separate output paths for `temporal_prior.cache` and `training.output_root`, and check `training.seed` and `training.epochs`. Generate a new cache if you use different data or an OSL checkpoint.

```bash
# Train: checkpoints are saved under training.output_root in the YAML
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n flypose \
  python -u scripts/cucps/train.py \
  --config configs/experiments/prw_osl_seed0_second20_gpu9_20261214.yaml \
  --variant osl_cumulative_trajectory

# Evaluate the supplied 18-epoch checkpoint
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n flypose \
  python -u scripts/cucps/evaluate.py \
  --config configs/experiments/prw_osl_seed0_second20_gpu9_20261214.yaml \
  --checkpoint outputs/checkpoints/official_proposed/prw_cucps_osl_epoch18/prw_cucps_osl_epoch18.pth
```

The recorded full-gallery results are mAP **40.87%**, Rank-1 **87.17%**, Rank-5 **93.44%**, and Rank-10 **94.75%**. To evaluate a newly trained model, set `--checkpoint` to that run’s checkpoint.

## PRW: OSL-based DICL training and evaluation

**Configuration:** Set `prw_root` in `configs/dicl/prw_osl_direct_distance.yaml` and `configs/dicl/prw_osl_both.yaml` to the supplied PRW dataset path. In both YAML files, set `temporal_prior.cache_path` to the supplied prior cache for PRW and the corresponding OSL-S model. The DICL PRW annotation JSON files and `external/DICL` must also be available. Training uses the direct-distance configuration.

```bash
# Check the PRW dataset and DICL annotation paths
python scripts/dicl/prepare_prw.py --prw-root /path/to/PRW

# Train
CUDA_VISIBLE_DEVICES=0 python scripts/dicl/run.py train \
  --config configs/dicl/prw_osl_direct_distance.yaml

# Evaluate the supplied 25-epoch checkpoint
CUDA_VISIBLE_DEVICES=0 python scripts/dicl/run.py evaluate \
  --config configs/dicl/prw_osl_both.yaml \
  --checkpoint outputs/checkpoints/official_proposed/prw_dicl_osl_epoch25/prw_dicl_osl_epoch25.pth
```

Evaluation uses `prw_osl_both.yaml` to match the **configuration recorded for the supplied checkpoint’s 35.04% result**. The recorded results are mAP **35.04%**, Rank-1 **80.70%**, Rank-5 **90.37%**, and Rank-10 **92.61%**. It has not been verified whether the currently available prior cache is identical to the one used for that result. When evaluating a newly trained checkpoint, check the training configuration and checkpoint path.

## G2APS: OSL-based CUCPS training and evaluation

**Configuration:** Set `g2aps.root` in `configs/cucps_temporal_g2aps_osl_cumulative_trajectory.yaml` to the G2APS root containing `Image/SSM/` and `annotation/`. For training, set `motion.trajectory_checkpoint` and `motion.weights` to the supplied PersonPath OSL cumulative checkpoint and DINOv3 weights, respectively. Also check `temporal_prior.cache`, `training.output_root`, `training.seed`, and `training.epochs`.

```bash
# Train: the required prior cache is generated if it does not exist
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n flypose \
  python -u scripts/cucps/train.py \
  --config configs/cucps_temporal_g2aps_osl_cumulative_trajectory.yaml \
  --variant osl_cumulative_trajectory

# Evaluate the supplied 13-epoch checkpoint
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n flypose \
  python -u scripts/cucps/evaluate.py \
  --config configs/cucps_temporal_g2aps_osl_cumulative_trajectory.yaml \
  --checkpoint outputs/checkpoints/official_proposed/g2aps_cucps_osl_epoch13/g2aps_cucps_osl_epoch13.pth
```

The recorded G2APS **TestG50** results are mAP **15.44%**, Rank-1 **19.61%**, Rank-5 **40.64%**, and Rank-10 **50.35%**. To evaluate a newly trained model, set `--checkpoint` to that run’s checkpoint.

## G2APS: OSL-based DICL training and evaluation

**Configuration:** Set `g2aps_root` in `configs/dicl/g2aps.yaml` and `configs/dicl/g2aps_osl_cumulative_direct_distance.yaml` to the same G2APS root. The `annotation_dir` values must also match. Set `temporal_prior.cache_path` in the training configuration to the supplied cumulative prior cache, or the cache generated during G2APS CUCPS training above, for the same data and model. Check `output_root` for a new experiment.

```bash
# Prepare G2APS annotations
conda run --no-capture-output -n dicl python scripts/dicl/g2aps.py prepare \
  --config configs/dicl/g2aps.yaml

# Train
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n dicl \
  python -u scripts/dicl/g2aps.py train \
  --config configs/dicl/g2aps_osl_cumulative_direct_distance.yaml

# Evaluate the supplied 25-epoch checkpoint on TestG50
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n dicl \
  python -u scripts/dicl/g2aps.py evaluate \
  --config configs/dicl/g2aps.yaml \
  --checkpoint outputs/checkpoints/official_proposed/g2aps_dicl_osl_epoch25/g2aps_dicl_osl_epoch25.pth
```

The recorded TestG50 results are mAP **17.51%**, Rank-1 **26.33%**, Rank-5 **42.40%**, and Rank-10 **51.77%**. To evaluate a newly trained model, set `--checkpoint` to that run’s checkpoint.

CUCPS evaluation requires `args.json` in the same directory as the checkpoint. Results are saved next to the checkpoint as `-regular.json` (PRW) or `-gallery-50.json` (G2APS). Evaluation is skipped if the result file already exists, so archive the existing result or copy the checkpoint and `args.json` together into a new directory before rerunning it. DICL evaluation results are saved in a new evaluation directory under the configured `output_root`. The commands above were not all rerun on a GPU during this README update.
