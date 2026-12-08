#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
DICL_ROOT="${DICL_ROOT:-${REPO_ROOT}/external/DICL}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-dicl}"
DICL_REVISION="6da6012ec0101ad02047ca7cba7b3eeb70d21d8c"
ENV_FILE="${REPO_ROOT}/environment-dicl.yml"
CONDA_EXE="${CONDA_EXE:-$(command -v conda || true)}"

fail() {
  printf 'DICL setup: %s\n' "$1" >&2
  exit 1
}

case "${1:-}" in
  --plan)
    printf 'DICL_ROOT=%s\nCONDA_ENV_NAME=%s\nDICL_REVISION=%s\nENV_FILE=%s\n' \
      "$DICL_ROOT" "$CONDA_ENV_NAME" "$DICL_REVISION" "$ENV_FILE"
    exit 0
    ;;
  --check)
    [[ -n "$CONDA_EXE" && -x "$CONDA_EXE" ]] || fail 'Conda executable not found'
    [[ -d "$DICL_ROOT/.git" ]] || fail "DICL checkout missing: $DICL_ROOT"
    actual_revision="$(git -C "$DICL_ROOT" rev-parse HEAD 2>/dev/null)" || fail "Not a git checkout: $DICL_ROOT"
    [[ "$actual_revision" == "$DICL_REVISION" ]] || fail "DICL checkout is $actual_revision; expected $DICL_REVISION"
    printf 'DICL checkout and Conda are ready (%s).\n' "$DICL_REVISION"
    exit 0
    ;;
  --verify)
    [[ -n "$CONDA_EXE" && -x "$CONDA_EXE" ]] || fail 'Conda executable not found'
    [[ -d "$DICL_ROOT/.git" ]] || fail "DICL checkout missing: $DICL_ROOT"
    actual_revision="$(git -C "$DICL_ROOT" rev-parse HEAD 2>/dev/null)" || fail "Not a git checkout: $DICL_ROOT"
    [[ "$actual_revision" == "$DICL_REVISION" ]] || fail "DICL checkout is $actual_revision; expected $DICL_REVISION"
    "$CONDA_EXE" run -n "$CONDA_ENV_NAME" python -c 'import torch, mmcv, mmdet, faiss, numba, pynndescent; from mmcv.ops import DeformRoIPoolPack; from yapf.yapflib.yapf_api import FormatCode; assert torch.cuda.is_available(), "CUDA unavailable"; FormatCode("value = 1", verify=True); print("python/torch/cuda/mmcv/mmdet/faiss/numba/pynndescent:", __import__("sys").version.split()[0], torch.__version__, torch.version.cuda, mmcv.__version__, mmdet.__version__, faiss.__version__, numba.__version__, pynndescent.__version__); print("DeformRoIPoolPack:", DeformRoIPoolPack.__name__)'
    exit 0
    ;;
  "" ) ;;
  *)
    fail "unknown option '$1' (use --plan, --check, or --verify)"
    ;;
esac

[[ -n "$CONDA_EXE" && -x "$CONDA_EXE" ]] || fail 'Conda executable not found'
[[ -f "$ENV_FILE" ]] || fail "Environment file missing: $ENV_FILE"

if [[ -e "$DICL_ROOT" ]]; then
  [[ -d "$DICL_ROOT/.git" ]] || fail "Refusing to replace non-git path: $DICL_ROOT"
  current_revision="$(git -C "$DICL_ROOT" rev-parse HEAD)"
  if [[ "$current_revision" != "$DICL_REVISION" ]]; then
    if [[ -n "$(git -C "$DICL_ROOT" status --porcelain)" ]]; then
      fail "DICL checkout has local changes; refusing to reset: $DICL_ROOT"
    fi
    git -C "$DICL_ROOT" fetch --depth=1 origin "$DICL_REVISION"
    git -C "$DICL_ROOT" checkout --detach "$DICL_REVISION"
  fi
else
  mkdir -p "$(dirname "$DICL_ROOT")"
  git clone --no-checkout https://github.com/jiabeiwangTJU/DICL.git "$DICL_ROOT"
  git -C "$DICL_ROOT" fetch --depth=1 origin "$DICL_REVISION"
  git -C "$DICL_ROOT" checkout --detach "$DICL_REVISION"
fi

if ! "$CONDA_EXE" env list | awk -v name="$CONDA_ENV_NAME" '$1 == name { found = 1 } END { exit !found }'; then
  "$CONDA_EXE" env create -n "$CONDA_ENV_NAME" -f "$ENV_FILE"
fi

"$CONDA_EXE" run -n "$CONDA_ENV_NAME" python -m pip install \
  'Cython<3' 'numpy<1.24' 'scipy<1.8' 'scikit-learn<1.1' 'matplotlib<3.6' \
  'opencv-python-headless==4.5.5.64' 'yapf==0.32.0' 'pynndescent==0.5.8' \
  terminaltables mmpycocotools
"$CONDA_EXE" install -n "$CONDA_ENV_NAME" -y -c conda-forge 'faiss=*=*_cuda' 'numba=0.56.4'
CC=x86_64-conda-linux-gnu-cc CXX=x86_64-conda-linux-gnu-c++ NVCC_CCBIN=x86_64-conda-linux-gnu-g++ MMCV_WITH_OPS=1 MAX_JOBS=4 "$CONDA_EXE" run -n "$CONDA_ENV_NAME" \
  python -m pip install --no-build-isolation -e "$DICL_ROOT/mmcv"
"$CONDA_EXE" run -n "$CONDA_ENV_NAME" python -m pip install -e "$DICL_ROOT"

"$CONDA_EXE" run -n "$CONDA_ENV_NAME" python -c \
  'import torch, mmcv, mmdet, faiss, numba, pynndescent; from mmcv.ops import DeformRoIPoolPack; from yapf.yapflib.yapf_api import FormatCode; assert torch.cuda.is_available(), "CUDA unavailable"; FormatCode("value = 1", verify=True); print("python/torch/cuda/mmcv/mmdet/faiss/numba/pynndescent:", __import__("sys").version.split()[0], torch.__version__, torch.version.cuda, mmcv.__version__, mmdet.__version__, faiss.__version__, numba.__version__, pynndescent.__version__); print("DeformRoIPoolPack:", DeformRoIPoolPack.__name__)'
printf 'DICL setup complete. Verify with: CONDA_ENV_NAME=%s scripts/dicl/setup.sh --verify\n' "$CONDA_ENV_NAME"
