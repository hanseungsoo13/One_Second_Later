# DICL G2APS baseline

G2APS의 `Images.mat`과 `pool.mat`에서 CUCPS와 같은 train/test 분할을 사용한다. `TestG50.mat`의 query와 50장 gallery를 이용해 DICL의 CUHK person-search 평가를 수행한다. 학습에는 bbox만 사용하며 identity는 사용하지 않는다. `g2aps_subset25.yaml`은 CUCPS subset25와 같은 sequence별 연속 구간, 비율 0.25, seed 17을 사용한다. DICL 설정은 원본 CUHK 설정의 26 epoch를 사용하므로 CUCPS의 epoch 수와는 다르다.

OSL 저장소 루트에서 실행한다. `prepare`는 누락된 학습 이미지를 제외하고 인스턴스 ID를 연속으로 재할당한다. 테스트 이미지가 누락되면 공식 평가 분할을 유지하기 위해 실패한다. 생성된 manifest에는 제외된 파일이 기록된다. 데이터가 바뀌면 prepare를 다시 실행한다.

```bash
cd /root/workplace/assignment/principle_of_deeplearning/One_Second_Later
DICL_PY=/root/workplace/miniconda3/envs/dicl/bin/python

# 전체 G2APS. subset25 실험은 아래 CONFIG를 configs/dicl/g2aps_subset25.yaml로 변경.
CONFIG=configs/dicl/g2aps.yaml
$DICL_PY scripts/dicl/g2aps.py prepare --config "$CONFIG"
CUDA_VISIBLE_DEVICES=5 $DICL_PY scripts/dicl/g2aps.py train --config "$CONFIG"

# 학습 시 출력된 Run output 경로의 체크포인트를 지정한다.
CUDA_VISIBLE_DEVICES=5 $DICL_PY scripts/dicl/g2aps.py evaluate --config "$CONFIG" \
  --checkpoint outputs/dicl/g2aps/runs/<run-id>/epoch_26.pth
```

평가 스크립트는 DICL 평가기의 출력과 특징 파일을 고유한 평가 디렉터리에 기록한다. `CUDA_VISIBLE_DEVICES`는 사용할 GPU에 맞게 설정한다. 이 설정은 DICL baseline이며 G2APS용 DICL+OSL temporal prior는 아직 연결하지 않았다.
