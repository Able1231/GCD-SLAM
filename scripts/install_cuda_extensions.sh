#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

./scripts/fetch_thirdparty.sh

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "Activate the gcd-slam Conda environment first: conda activate gcd-slam" >&2
  exit 2
fi

if [[ -z "${CUDA_HOME:-}" ]]; then
  if [[ -x /usr/local/cuda-12.1/bin/nvcc ]]; then
    export CUDA_HOME=/usr/local/cuda-12.1
  elif [[ -x "$CONDA_PREFIX/bin/nvcc" ]]; then
    export CUDA_HOME="$CONDA_PREFIX"
  elif command -v nvcc >/dev/null 2>&1; then
    export CUDA_HOME="$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")"
  else
    echo "CUDA compiler not found; install CUDA 12.1 and set CUDA_HOME" >&2
    exit 2
  fi
fi
if [[ -d "$CUDA_HOME/targets/x86_64-linux/include" ]]; then
  export CPATH="$CUDA_HOME/targets/x86_64-linux/include${CPATH:+:$CPATH}"
fi

python -m pip install -e thirdparty/recognize-anything-main
python -m pip install -e thirdparty/sam3-main
python -m pip install --no-build-isolation thirdparty/DytanVO_main/Network/rigidmask/networks/DCNv2
python -m pip install --no-build-isolation thirdparty/simple-knn
python -m pip install --no-build-isolation thirdparty/diff-gaussian-rasterization
python -m pip install --no-build-isolation thirdparty/fused-ssim
