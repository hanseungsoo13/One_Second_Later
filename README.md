# One Second Later: 학습과 평가

이 프로젝트는 사람의 미래 위치를 예측하는 OSL(One Second Later)을 PersonPath22로 학습하고, 그 위치 정보를 활용해 PRW와 G2APS에서 CUCPS 및 DICL 사람 검색 모델을 학습·평가합니다.

아래 명령은 모두 `One_Second_Later` 디렉터리에서 실행합니다. 데이터셋과 체크포인트는 제공받은 파일을 사용하며, 데이터 다운로드 절차는 포함하지 않습니다. 제공된 proposed 체크포인트는 `outputs/checkpoints/official_proposed/`에 있습니다. 체크포인트·데이터·외부 의존성은 Git에 포함되지 않습니다. 새 학습은 같은 설정이라도 기존 지표와 완전히 일치한다고 보장할 수 없습니다.

## 실행 환경 준비

Linux, NVIDIA GPU, CUDA 드라이버, Conda와 Git이 필요합니다. CUCPS와 OSL에는 Python 3.11의 `flypose` 환경을, DICL에는 별도의 `dicl` 환경을 사용합니다. 다음은 CUDA 12.4용 PyTorch 설치 예시입니다.

```bash
conda create -n flypose python=3.11 -y
conda activate flypose
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt onnxruntime

# CUCPS와 DINOv3 코드 준비
mkdir -p external
git clone https://github.com/VIP-Lab-UNIST/CUCPS_official.git external/CUCPS_official
git -C external/CUCPS_official checkout d6f1cf2d727300f655bbb871e6c45f5eaf4e45fb
git clone https://github.com/facebookresearch/dinov3.git external/dinov3
git -C external/dinov3 checkout 6876159a11b4df116f30f667f8c9888617df0751

# DICL 코드와 별도 Conda 환경 준비
bash scripts/dicl/setup.sh
```

이미 해당 경로에 외부 코드가 있다면 다시 clone하지 말고 버전과 환경을 확인하세요. DINOv3 ViT-B/16 가중치는 별도로 준비해 YAML의 `motion.weights` 또는 OSL 학습 YAML의 `model.weights`에 지정합니다. DICL 환경 생성은 `environment-dicl.yml`을 사용하며, 기존 환경을 포함한 전체 새 설치 과정은 이번 문서 수정에서 재실행하지 않았습니다. Pose 추론에서 GPU ONNX Runtime을 사용하려면 해당 환경에 호환되는 GPU provider도 필요합니다.

## 데이터셋 준비

제공받은 파일을 아래와 같이 준비하고, 각 학습·평가 섹션에 적힌 YAML에서 실제 루트 경로를 지정합니다. 예시의 `/path/to/...`는 제공받은 위치로 바꾸세요.

- **PRW:** `frames/`, `annotations/`, `frame_train.mat`, `frame_test.mat`, `query_info.txt`를 포함한 루트. DICL은 `external/DICL/demo/anno/prw/`의 `train_pid.json`, `test_pid.json`도 필요합니다. `python scripts/dicl/prepare_prw.py --prw-root /path/to/PRW`는 이 데이터와 annotation 경로를 **검증**합니다.
- **G2APS:** `Image/SSM/`과 `annotation/`이 들어 있는 루트. DICL에서 사용하는 train/test annotation은 아래 G2APS DICL 섹션의 `prepare` 명령으로 생성합니다.
- **PersonPath22:** OSL을 직접 학습하려면 ground-view 데이터의 시퀀스별 이미지·`train.jsonl`·`val.jsonl` 및 `summary.json`과 원본 annotation이 필요합니다. OSL 학습 없이 제공된 체크포인트를 사용한다면 해당 체크포인트와 필요한 prior cache를 준비합니다.

제공받은 PersonPath22가 원본 영상과 amodal annotation이라면 다음 명령으로 ground-view 데이터와 cumulative trajectory 레이블을 생성합니다. 출력 디렉터리는 **아직 존재하지 않아야** 합니다. 이미 처리된 데이터가 제공되었다면 해당 생성 단계는 생략합니다.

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

## OSL 학습

생성된 JSONL의 이미지 경로와 `summary.json`에 기록된 원본 annotation 경로는 실행 환경에서 읽을 수 있어야 합니다. OSL cumulative를 새로 학습하려면 `configs/personpath22_osl.yaml`의 `data.root`와 `model.weights`, `configs/personpath22_trajectory_cumulative_trajectory.yaml`의 `data.root`와 `model.weights`를 수정하고 pose cache 경로를 확인한 뒤 다음 명령을 실행합니다.

```bash
python scripts/osl/cache_pose.py --config configs/personpath22_osl.yaml --split train
python scripts/osl/cache_pose.py --config configs/personpath22_osl.yaml --split val
CUDA_VISIBLE_DEVICES=0 python scripts/osl/train.py \
  --config configs/personpath22_trajectory_cumulative_trajectory.yaml
```

생성된 OSL 체크포인트 경로는 아래 CUCPS 학습 설정의 `motion.trajectory_checkpoint`에 지정합니다. PRW DICL에 필요한 OSL-S prior cache는 별도로 제공받거나 해당 모델과 데이터에 맞게 준비해야 합니다. `CUDA_VISIBLE_DEVICES=0`은 사용 가능한 GPU 번호로 바꾸세요.

## PRW OSL 기반 CUCPS 학습·평가

**설정:** `configs/experiments/prw_osl_seed0_second20_gpu9_20261214.yaml`에서 `prw.root`를 제공받은 PRW 데이터셋 경로로 설정합니다. 학습하려면 `motion.trajectory_checkpoint`에 제공된 PersonPath OSL cumulative 체크포인트를, `motion.weights`에 DINOv3 가중치를 지정합니다. `temporal_prior.cache`와 `training.output_root`는 별도 출력 경로로 지정하고 `training.seed`, `training.epochs`를 확인합니다. 기존과 다른 데이터나 OSL 체크포인트를 사용하면 새 cache를 생성해야 합니다.

```bash
# 학습: 새 run의 체크포인트는 YAML의 training.output_root 아래에 저장
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n flypose \
  python -u scripts/cucps/train.py \
  --config configs/experiments/prw_osl_seed0_second20_gpu9_20261214.yaml \
  --variant osl_cumulative_trajectory

# 제공된 18 epoch 체크포인트 평가
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n flypose \
  python -u scripts/cucps/evaluate.py \
  --config configs/experiments/prw_osl_seed0_second20_gpu9_20261214.yaml \
  --checkpoint outputs/checkpoints/official_proposed/prw_cucps_osl_epoch18/prw_cucps_osl_epoch18.pth
```

기록된 전체 갤러리 평가 결과는 mAP **40.87%**, Rank-1 **87.17%**, Rank-5 **93.44%**, Rank-10 **94.75%**입니다. 새로 학습한 모델을 평가할 때는 `--checkpoint`를 해당 run의 체크포인트로 바꾸세요.

## PRW OSL 기반 DICL 학습·평가

**설정:** 제공된 PRW 데이터셋 경로를 `configs/dicl/prw_osl_direct_distance.yaml`과 `configs/dicl/prw_osl_both.yaml`의 `prw_root`에 설정합니다. 두 YAML의 `temporal_prior.cache_path`에는 PRW와 해당 OSL-S 모델에 맞는 제공된 prior cache 경로를 지정합니다. DICL의 PRW annotation JSON과 `external/DICL`도 준비되어 있어야 합니다. 학습은 direct-distance 설정을 사용합니다.

```bash
# PRW 데이터 및 DICL annotation 경로 확인
python scripts/dicl/prepare_prw.py --prw-root /path/to/PRW

# 학습
CUDA_VISIBLE_DEVICES=0 python scripts/dicl/run.py train \
  --config configs/dicl/prw_osl_direct_distance.yaml

# 제공된 25 epoch 체크포인트 평가
CUDA_VISIBLE_DEVICES=0 python scripts/dicl/run.py evaluate \
  --config configs/dicl/prw_osl_both.yaml \
  --checkpoint outputs/checkpoints/official_proposed/prw_dicl_osl_epoch25/prw_dicl_osl_epoch25.pth
```

평가에 `prw_osl_both.yaml`을 지정한 것은 제공 체크포인트의 **35.04% 평가 기록에 남은 설정**을 따르기 때문입니다. 기록된 결과는 mAP **35.04%**, Rank-1 **80.70%**, Rank-5 **90.37%**, Rank-10 **92.61%**입니다. 현재 보유한 prior cache가 당시 cache와 동일한지는 검증되지 않았습니다. 새로 학습한 체크포인트를 평가할 때는 학습 설정과 체크포인트 경로를 확인하세요.

## G2APS OSL 기반 CUCPS 학습·평가

**설정:** `configs/cucps_temporal_g2aps_osl_cumulative_trajectory.yaml`의 `g2aps.root`에 `Image/SSM/`과 `annotation/`이 있는 G2APS 루트를 지정합니다. 학습하려면 `motion.trajectory_checkpoint`와 `motion.weights`에 각각 제공된 PersonPath OSL cumulative 체크포인트와 DINOv3 가중치를 지정합니다. `temporal_prior.cache`, `training.output_root`, `training.seed`, `training.epochs`도 확인하세요.

```bash
# 학습: 필요한 prior cache가 없으면 생성
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n flypose \
  python -u scripts/cucps/train.py \
  --config configs/cucps_temporal_g2aps_osl_cumulative_trajectory.yaml \
  --variant osl_cumulative_trajectory

# 제공된 13 epoch 체크포인트 평가
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n flypose \
  python -u scripts/cucps/evaluate.py \
  --config configs/cucps_temporal_g2aps_osl_cumulative_trajectory.yaml \
  --checkpoint outputs/checkpoints/official_proposed/g2aps_cucps_osl_epoch13/g2aps_cucps_osl_epoch13.pth
```

G2APS **TestG50** 평가 기록은 mAP **15.44%**, Rank-1 **19.61%**, Rank-5 **40.64%**, Rank-10 **50.35%**입니다. 새로 학습한 모델을 평가할 때는 `--checkpoint`를 해당 run의 체크포인트로 바꾸세요.

## G2APS OSL 기반 DICL 학습·평가

**설정:** `configs/dicl/g2aps.yaml`과 `configs/dicl/g2aps_osl_cumulative_direct_distance.yaml`의 `g2aps_root`에 같은 G2APS 루트를 지정합니다. 두 YAML의 `annotation_dir`도 같아야 합니다. 학습 설정의 `temporal_prior.cache_path`에는 위 G2APS CUCPS 학습에서 생성했거나 제공받은 같은 데이터·모델용 cumulative prior cache를 지정합니다. 새 실험에는 `output_root`를 확인하세요.

```bash
# G2APS annotation 준비
conda run --no-capture-output -n dicl python scripts/dicl/g2aps.py prepare \
  --config configs/dicl/g2aps.yaml

# 학습
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n dicl \
  python -u scripts/dicl/g2aps.py train \
  --config configs/dicl/g2aps_osl_cumulative_direct_distance.yaml

# 제공된 25 epoch 체크포인트를 TestG50으로 평가
CUDA_VISIBLE_DEVICES=0 conda run --no-capture-output -n dicl \
  python -u scripts/dicl/g2aps.py evaluate \
  --config configs/dicl/g2aps.yaml \
  --checkpoint outputs/checkpoints/official_proposed/g2aps_dicl_osl_epoch25/g2aps_dicl_osl_epoch25.pth
```

기록된 TestG50 평가 결과는 mAP **17.51%**, Rank-1 **26.33%**, Rank-5 **42.40%**, Rank-10 **51.77%**입니다. 새로 학습한 모델을 평가할 때는 `--checkpoint`를 해당 run의 체크포인트로 바꾸세요.

CUCPS 평가에는 체크포인트와 같은 폴더의 `args.json`이 필요하며, 결과는 체크포인트 옆에 `-regular.json`(PRW) 또는 `-gallery-50.json`(G2APS)으로 저장됩니다. 결과 파일이 이미 있으면 평가를 건너뛰므로 재평가 시 기존 결과를 보관하거나 체크포인트와 `args.json`을 새 폴더에 함께 복사하세요. DICL 평가 결과는 설정된 `output_root` 아래의 새 평가 폴더에 저장됩니다. 위 명령 전체는 이번 README 정리에서 GPU로 재실행하지 않았습니다.
