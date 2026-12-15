# One Second Later

## Introduction

This project trains One Second Later (OSL) on PersonPath22 to predict future pedestrian locations, then uses those predictions to train and evaluate CUCPS and DICL person search models on PRW and G2APS.

![One Second Later overview](docs/osl-overview.png)

Run commands from `One_Second_Later`. Use the supplied datasets and checkpoints; proposed-model checkpoints are in `outputs/submission/checkpoints/official_proposed/`. Datasets, checkpoints, and external dependencies are not included in Git. Results from new training runs may vary.

## Environment setup

You need Linux, an NVIDIA GPU, a CUDA driver, Conda, and Git. Use the Python 3.11 `one-second-later` environment for CUCPS and OSL, and a separate `dicl` environment for DICL. The following example installs PyTorch for CUDA 12.4.

```bash
conda create -n one-second-later python=3.11 -y
conda activate one-second-later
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

If the external code is already present, check its version instead of cloning it again. Obtain DINOv3 ViT-B/16 weights separately and set `motion.weights` in the relevant YAML, or `model.weights` in the OSL training YAML. GPU ONNX Runtime pose inference requires a compatible GPU provider. The full fresh installation has not been verified.

## Dataset preparation

Prepare the supplied files below and set their paths in the YAML files used by each experiment. Replace `/path/to/...` with the actual locations.

- **PRW:** A root containing `frames/`, `annotations/`, `frame_train.mat`, `frame_test.mat`, and `query_info.txt`. DICL also requires `train_pid.json` and `test_pid.json` in `external/DICL/demo/anno/prw/`. Run `python scripts/dicl/prepare_prw.py --prw-root /path/to/PRW` to **validate** the dataset and annotation paths.
- **G2APS:** A root containing `Image/SSM/` and `annotation/`. Generate the train/test annotations used by DICL with the `prepare` command in the G2APS DICL section below.
- **PersonPath22:** To train OSL, provide the ground-view images for each sequence, `train.jsonl`, `val.jsonl`, `summary.json`, and the original annotations. To use a supplied OSL checkpoint, skip PersonPath22 data preparation and OSL training.

If the supplied PersonPath22 data consists of raw videos and amodal annotations, generate the ground-view data and cumulative trajectory labels with the commands below. The output directories **must not already exist**. Skip these steps if the processed data is supplied.

```bash
conda activate one-second-later
python scripts/osl/build_personpath22.py \
  --video-dir /path/to/personpath22/videos \
  --annotation-dir /path/to/personpath22/amodal_annotations \
  --output outputs/data/personpath22_ground_view

python scripts/osl/build_trajectory2s.py \
  --source outputs/data/personpath22_ground_view \
  --output outputs/data/personpath22_trajectory
```

## Training

Set the dataset and DINOv3 weights paths in the configurations below. Generated caches are saved under `outputs/cache/`, and training runs under `outputs/runs/`. Train OSL cumulative on PersonPath22, then train CUCPS or DICL on PRW or G2APS. Use an available GPU number in place of `0`.

Download the **DINOv3 ViT-B/16 LVD-1689M** pretrained weights from [Meta's official DINOv3 downloads](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/). Request access and use the download URL supplied by Meta to obtain `dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth`. Set `model.weights` in `configs/osl/personpath_osl_cumulative.yaml` and `motion.weights` in the CUCPS training YAMLs to the downloaded file. The PyTorch Hub `.pth` weights are required.

### OSL cumulative on PersonPath22

Set the ground-view data path in `configs/osl/personpath_pose_cache.yaml` and the trajectory data path and DINOv3 weights in `configs/osl/personpath_osl_cumulative.yaml`. Check that their pose cache paths match.

#### Generate pose caches

```bash
conda activate one-second-later
python scripts/osl/cache_pose.py --config configs/osl/personpath_pose_cache.yaml --split train
python scripts/osl/cache_pose.py --config configs/osl/personpath_pose_cache.yaml --split val
```

#### Train OSL

```bash
conda activate one-second-later
CUDA_VISIBLE_DEVICES=0 python scripts/osl/train.py \
  --config configs/osl/personpath_osl_cumulative.yaml
```

The trained checkpoint is saved under `outputs/runs/osl/personpath_osl_cumulative/`; set `motion.trajectory_checkpoint` in each CUCPS training configuration to that checkpoint. Alternatively, use the supplied checkpoint at `outputs/submission/checkpoints/official_predictors/osl_cumulative.pt`.

### PRW

Set `prw.root` in `configs/cucps/prw_osl_cumulative.yaml` and `prw_root` in `configs/dicl/prw_osl_s_train.yaml` to the same PRW dataset. Set `motion.weights` to the DINOv3 weights and `motion.trajectory_checkpoint` to the OSL cumulative checkpoint. CUCPS creates `outputs/cache/prw_osl_cumulative.npz` if needed; DICL uses the same file. Run CUCPS before DICL. The DICL PRW annotation JSON files must also be available.

```bash
# CUCPS + OSL cumulative
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n one-second-later \
  python -u scripts/cucps/train.py \
  --config configs/cucps/prw_osl_cumulative.yaml \
  --variant osl_cumulative_trajectory

# DICL + OSL cumulative
python scripts/dicl/prepare_prw.py --prw-root /path/to/PRW
CUDA_VISIBLE_DEVICES=0 python scripts/dicl/run.py train \
  --config configs/dicl/prw_osl_train.yaml
```

### G2APS

Set `g2aps.root` in `configs/cucps/g2aps_osl_cumulative.yaml` and `g2aps_root` in both DICL configurations to the same dataset. Set `motion.weights` to the DINOv3 weights and `motion.trajectory_checkpoint` to the OSL cumulative checkpoint. CUCPS creates `outputs/cache/g2aps_osl_cumulative.npz` if needed; DICL uses the same file. Run CUCPS before DICL. Both DICL configurations use `outputs/data/g2aps_annotations`.

```bash
# CUCPS + OSL cumulative
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n one-second-later \
  python -u scripts/cucps/train.py \
  --config configs/cucps/g2aps_osl_cumulative.yaml \
  --variant osl_cumulative_trajectory

# DICL + OSL cumulative
conda run --no-capture-output -n dicl python scripts/dicl/g2aps.py prepare \
  --config configs/dicl/g2aps_evaluate.yaml
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n dicl \
  python -u scripts/dicl/g2aps.py train \
  --config configs/dicl/g2aps_osl_train.yaml
```

## Evaluation

Evaluating CUCPS + OSL and DICL + OSL with the supplied checkpoints does not require the OSL predictor or DINOv3 weights.

Place the supplied `submission_checkpoints.zip` in the cloned repository root, then extract it:

```bash
python -m zipfile -e submission_checkpoints.zip outputs/submission
```

This creates `outputs/submission/checkpoints/` with the supplied checkpoints and evaluation files.

Set the dataset paths in each configuration and place the supplied checkpoints under `outputs/submission/checkpoints/` as shown below. Run the G2APS annotation preparation command above before G2APS DICL evaluation. Checkpoints and datasets are supplied separately from Git.

### PRW

```bash
# CUCPS + OSL cumulative, epoch 18
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n one-second-later \
  python -u scripts/cucps/evaluate.py \
  --config configs/cucps/prw_osl_cumulative.yaml \
  --checkpoint outputs/submission/checkpoints/official_proposed/prw_cucps_osl_epoch18/prw_cucps_osl_epoch18.pth

# DICL + OSL cumulative, epoch 25
CUDA_VISIBLE_DEVICES=0 python scripts/dicl/run.py evaluate \
  --config configs/dicl/prw_osl_s_evaluate.yaml \
  --checkpoint outputs/submission/checkpoints/official_proposed/prw_dicl_osl_epoch25/prw_dicl_osl_epoch25.pth
```

Recorded PRW full-gallery results:

| Model | mAP | Rank-1 | Rank-5 | Rank-10 |
| --- | ---: | ---: | ---: | ---: |
| CUCPS + OSL cumulative | 40.87% | 87.17% | 93.44% | 94.75% |
| DICL + OSL cumulative | 35.04% | 80.70% | 90.37% | 92.61% |

Evaluation does not require the prior cache.

### G2APS

```bash
# CUCPS + OSL cumulative, epoch 13
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n one-second-later \
  python -u scripts/cucps/evaluate.py \
  --config configs/cucps/g2aps_osl_cumulative.yaml \
  --checkpoint outputs/submission/checkpoints/official_proposed/g2aps_cucps_osl_epoch13/g2aps_cucps_osl_epoch13.pth

# DICL + OSL cumulative, epoch 25
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n dicl \
  python -u scripts/dicl/g2aps.py evaluate \
  --config configs/dicl/g2aps_evaluate.yaml \
  --checkpoint outputs/submission/checkpoints/official_proposed/g2aps_dicl_osl_epoch25/g2aps_dicl_osl_epoch25.pth
```

Recorded G2APS TestG50 results:

| Model | mAP | Rank-1 | Rank-5 | Rank-10 |
| --- | ---: | ---: | ---: | ---: |
| CUCPS + OSL cumulative | 15.44% | 19.61% | 40.64% | 50.35% |
| DICL + OSL cumulative | 17.51% | 26.33% | 42.40% | 51.77% |

To evaluate a newly trained model, change `--checkpoint` to its checkpoint path. CUCPS requires `args.json` beside the checkpoint and skips evaluation when a result file already exists; archive the result or copy both files to a new directory before rerunning. DICL saves results under the configured `output_root`. These commands have not all been rerun on a GPU.

## Contact

For questions about this project, please contact [hanseungsoo63@gmail.com](mailto:hanseungsoo63@gmail.com).
