#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
THIRDPARTY="$ROOT/thirdparty"
mkdir -p "$THIRDPARTY"

clone_if_missing() {
  local url="$1"
  local destination="$2"
  if [[ -d "$destination/.git" ]]; then
    echo "[skip] $(basename "$destination") already cloned"
  elif [[ -e "$destination" ]]; then
    echo "Refusing to overwrite existing non-Git path: $destination" >&2
    exit 2
  else
    git clone --depth 1 "$url" "$destination"
  fi
}

clone_if_missing https://github.com/xinyu1205/recognize-anything.git \
  "$THIRDPARTY/recognize-anything-main"
cp -a "$THIRDPARTY/ram-overrides/." "$THIRDPARTY/recognize-anything-main/"
clone_if_missing https://github.com/facebookresearch/sam3.git \
  "$THIRDPARTY/sam3-main"
cp -a "$THIRDPARTY/sam3-overrides/." "$THIRDPARTY/sam3-main/"
if [[ -f "$THIRDPARTY/DytanVO_main/run_seg.py" ]]; then
  echo "[skip] bundled customized DytanVO source"
else
  clone_if_missing https://github.com/castacks/DytanVO.git \
    "$THIRDPARTY/DytanVO_main"
fi
cp -a "$THIRDPARTY/rigidseg/." "$THIRDPARTY/DytanVO_main/"
clone_if_missing https://github.com/camenduru/simple-knn.git \
  "$THIRDPARTY/simple-knn"
clone_if_missing https://github.com/graphdeco-inria/diff-gaussian-rasterization.git \
  "$THIRDPARTY/diff-gaussian-rasterization"
git -C "$THIRDPARTY/diff-gaussian-rasterization" submodule update --init --recursive
cp -a "$THIRDPARTY/gaussian-rasterizer-overrides/." \
  "$THIRDPARTY/diff-gaussian-rasterization/"
clone_if_missing https://github.com/rahul-goel/fused-ssim.git \
  "$THIRDPARTY/fused-ssim"
