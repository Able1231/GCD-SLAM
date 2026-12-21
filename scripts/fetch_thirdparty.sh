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
clone_if_missing https://github.com/facebookresearch/sam3.git \
  "$THIRDPARTY/sam3-main"
clone_if_missing https://github.com/castacks/DytanVO.git \
  "$THIRDPARTY/DytanVO_main"
if ! grep -q 'DytanVO requires the DA3 depth prior' \
    "$THIRDPARTY/DytanVO_main/Network/rigidmask/VCNplus.py"; then
  echo "Applying the GCD-SLAM DA3 depth-prior adapter to DytanVO"
  patch -d "$THIRDPARTY/DytanVO_main" -p1 \
    < "$ROOT/patches/dytanvo_da3_depth.patch"
else
  echo "[skip] DytanVO already uses the DA3 depth prior"
fi
clone_if_missing https://github.com/graphdeco-inria/simple-knn.git \
  "$THIRDPARTY/simple-knn"
clone_if_missing https://github.com/graphdeco-inria/diff-gaussian-rasterization.git \
  "$THIRDPARTY/diff-gaussian-rasterization"
clone_if_missing https://github.com/rahul-goel/fused-ssim.git \
  "$THIRDPARTY/fused-ssim"
