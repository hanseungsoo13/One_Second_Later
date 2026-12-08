# DICL G2APS 전체 데이터 실험

CUCPS G2APS 설정과 동일하게 `Images.mat`과 `pool.mat`으로 전체 train/test 분할을 구성하고, `TestG50.mat` query 및 50-image gallery로 평가한다. 학습은 identity 없이 bbox만 사용한다. 데이터 압축본에 누락된 train 이미지는 제외하고 ID를 다시 부여하며, test 이미지가 없으면 준비 단계에서 중단한다. 제외 목록은 annotation 디렉터리의 `manifest.json`에 기록된다.

DICL+OSL 설정은 기존 CUCPS 전체 G2APS OSL prior 캐시를 읽어, 동일 stream의 시간적으로 유효한 후보에 대해 Jaccard 거리를 `max(0, distance - 0.03 * location_score)`로 대칭 보정한다. 학습 전에 캐시의 G2APS 경로와 전체 annotation 순서 및 박스가 일치하는지 검사한다. 캐시가 없다면 CUCPS의 전체 데이터 OSL 실험에서 먼저 생성해야 한다. baseline과 OSL은 동일한 annotation 및 원본 DICL CUHK 학습 설정(26 epoch)을 사용한다.

```bash
cd /root/workplace/assignment/principle_of_deeplearning/One_Second_Later
DICL_PY=/root/workplace/miniconda3/envs/dicl/bin/python
BASE=configs/dicl/g2aps.yaml
OSL=configs/dicl/g2aps_osl_direct_distance.yaml

# 전체 데이터 annotation은 두 설정이 공유한다.
$DICL_PY scripts/dicl/g2aps.py prepare --config "$BASE"

# GPU는 사용 가능한 번호로 변경한다.
CUDA_VISIBLE_DEVICES=5 $DICL_PY scripts/dicl/g2aps.py train --config "$BASE"
CUDA_VISIBLE_DEVICES=5 $DICL_PY scripts/dicl/g2aps.py train --config "$OSL"

# 각 명령에서 출력된 Run output의 체크포인트를 사용한다.
CUDA_VISIBLE_DEVICES=5 $DICL_PY scripts/dicl/g2aps.py evaluate --config "$BASE" \
  --checkpoint outputs/dicl/g2aps/runs/<baseline-run-id>/epoch_26.pth
CUDA_VISIBLE_DEVICES=5 $DICL_PY scripts/dicl/g2aps.py evaluate --config "$OSL" \
  --checkpoint outputs/dicl/g2aps-osl-direct-distance/runs/<osl-run-id>/epoch_26.pth
```

DICL 원본은 전체 인스턴스 간 거리 행렬을 계산한다. 현재 전체 train 인스턴스 186,378개에서는 float32 행렬 하나만 약 139 GB(약 129 GiB)이며, 원본 구현은 일부 단계에서 이 크기의 CPU 행렬 두 개를 동시에 보유하므로 최소 약 259 GiB와 추가 CPU/GPU 메모리가 필요하다. 따라서 충분한 메모리가 없는 환경에서는 학습이 실패할 수 있다. 평가 로그와 특징 파일은 각 평가 출력 폴더에 저장된다.
