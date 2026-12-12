#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ -n "${CONDA_PREFIX:-}" ]] || { echo "Run: conda activate gcd-slam" >&2; exit 2; }
DATA_ROOT=${TUM_DYNAMIC_ROOT:-data/tum}
DA3_MODEL="$ROOT/checkpoint/DA3"
OUT_ROOT=${GCD_SLAM_RESULTS:-results/dynamic_tum}
MIN_DISPARITY=${TUM_MIN_DISPARITY:-50}
unset GCD_SLAM_BERT_TOKENIZER HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
[[ -s "$DA3_MODEL/config.json" && -s "$DA3_MODEL/model.safetensors" ]] || {
  echo "Local DA3 weights not found: $DA3_MODEL" >&2
  exit 1
}
read -r -a SEQUENCES <<< "${TUM_DYNAMIC_SEQUENCES:-sitting_static sitting_xyz sitting_rpy sitting_halfsphere walking_static walking_xyz walking_rpy walking_halfsphere}"

for seq in "${SEQUENCES[@]}"; do
  seq_root="$DATA_ROOT/rgbd_dataset_freiburg3_$seq"
  image_dir="$seq_root/rgb"
  out="$OUT_ROOT/tum/$seq"
  log="$OUT_ROOT/logs/tum_$seq.log"
  [[ -d "$image_dir" ]] || { echo "Missing images: $image_dir" >&2; exit 1; }
  if [[ -s "$out/trajectory.txt" && -s "$out/keyframes.txt" ]]; then
    echo "[skip] tum/$seq"
    continue
  fi
  mkdir -p "$(dirname "$log")"
  echo "[start] tum/$seq"
  python run_da3_slam.py \
    --image_folder "$image_dir" --num_frames -1 --ckpt "$DA3_MODEL" \
    --submap_size 16 --overlap_size 1 --min_disparity "$MIN_DISPARITY" --tracking_only \
    --confidence_threshold_mode percentile --confidence_threshold 25 \
    --num_iterations 150 --final_finetune_iterations 0 \
    --enable_loop_closure --loop_detector sdf_megaloc \
    --enable_semantic_motion --semantic_output --semantic_memory_min_frames 2 \
    --save_path_parent "$OUT_ROOT" --save_path "tum/$seq" \
    > "$log" 2>&1
  [[ -s "$out/trajectory.txt" && -s "$out/keyframes.txt" ]] || {
    echo "Run failed; see $log" >&2; exit 1;
  }
  if [[ -s "$seq_root/groundtruth.txt" ]]; then
    evo_ape tum "$seq_root/groundtruth.txt" "$out/trajectory.txt" -as > "$out/ate.txt" 2>&1 || true
  fi
  echo "[done] tum/$seq"
done
#--no_loop_icp_pose_graph \