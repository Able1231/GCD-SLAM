#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ -n "${CONDA_PREFIX:-}" ]] || { echo "Run: conda activate gcd-slam" >&2; exit 2; }
DATA_ROOT=${TUM_STATIC_ROOT:-data/tum}
DA3_MODEL="$ROOT/checkpoint/DA3"
MEGALOC_MODEL="$ROOT/checkpoint/megaloc.torch"
OUT_ROOT=${GCD_SLAM_RESULTS:-results/static_tum}
MIN_DISPARITY=${TUM_MIN_DISPARITY:-25}
read -r -a SEQUENCES <<< "${TUM_STATIC_SEQUENCES:-360 desk desk2 floor plant room rpy teddy xyz}"
[[ -s "$DA3_MODEL/config.json" && -s "$DA3_MODEL/model.safetensors" ]] || {
  echo "Local DA3 weights not found: $DA3_MODEL" >&2
  exit 1
}
[[ -s "$MEGALOC_MODEL" ]] || {
  echo "MegaLoc checkpoint not found: $MEGALOC_MODEL" >&2
  exit 1
}

for seq in "${SEQUENCES[@]}"; do
  seq_root="$DATA_ROOT/rgbd_dataset_freiburg1_$seq"
  image_dir="$seq_root/rgb"
  out="$OUT_ROOT/tum/$seq"
  log="$OUT_ROOT/logs/tum_$seq.log"
  [[ -d "$image_dir" ]] || { echo "Missing images: $image_dir" >&2; exit 1; }
  if [[ -s "$out/metadata.json" && -s "$out/traj.txt" ]]; then
    echo "[skip] tum/$seq"
    continue
  fi
  mkdir -p "$(dirname "$log")"
  echo "[start] tum/$seq"
  python run_da3_slam.py \
    --image_folder "$image_dir" --ckpt "$DA3_MODEL" --num_frames -1 \
    --submap_size 50 --overlap_size 1 --min_disparity "$MIN_DISPARITY" \
    --num_iterations 100 --final_finetune_iterations 15000 \
    --enable_loop_closure --loop_detector sdf_megaloc \
    --save_path_parent "$OUT_ROOT" --save_path "tum/$seq" \
    --gt_dir "$DATA_ROOT" > "$log" 2>&1
  [[ -s "$out/traj.txt" ]] || { echo "Run failed; see $log" >&2; exit 1; }
  echo "[done] tum/$seq"
done
