#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
GPU_ID="${1:-${GPU_ID:-0}}"
[[ "$GPU_ID" =~ ^[0-3]$ ]] || {
  echo "GPU_ID must be 0, 1, 2, or 3; got: $GPU_ID" >&2
  exit 2
}
export CUDA_VISIBLE_DEVICES="$GPU_ID"
[[ -n "${CONDA_PREFIX:-}" ]] || { echo "Run: conda activate gcd-slam" >&2; exit 2; }
DATA_ROOT=${WILDSLAM_ROOT:-data/wildgs}
DA3_MODEL="$ROOT/checkpoint/DA3"
MEGALOC_MODEL="$ROOT/checkpoint/megaloc.torch"
OUT_ROOT=${GCD_SLAM_RESULTS:-results/dynamic_wildslam}
SEMANTIC_STRIDE=${SEMANTIC_STRIDE:-1}
SEMANTIC_AGGREGATION_PERCENT=${SEMANTIC_AGGREGATION_PERCENT:-60}
unset GCD_SLAM_BERT_TOKENIZER HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
read -r -a SEQUENCES <<< "${WILDSLAM_SEQUENCES:-ANYmal1 ball crowd person_tracking racket stones table_tracking1 umbrella}"
#read -r -a SEQUENCES <<< "${WILDSLAM_SEQUENCES:-person_tracking racket stones}"
[[ -s "$DA3_MODEL/config.json" && -s "$DA3_MODEL/model.safetensors" ]] || {
  echo "Local DA3 weights not found: $DA3_MODEL" >&2
  exit 1
}
[[ -s "$MEGALOC_MODEL" ]] || {
  echo "MegaLoc checkpoint not found: $MEGALOC_MODEL" >&2
  exit 1
}

for seq in "${SEQUENCES[@]}"; do
  image_dir="$DATA_ROOT/$seq/rgb"
  gt_file="$DATA_ROOT/$seq/groundtruth.txt"
  out="$OUT_ROOT/wildgs/$seq"
  log="$OUT_ROOT/logs/wildgs_$seq.log"
  [[ -d "$image_dir" ]] || { echo "Missing images: $image_dir" >&2; exit 1; }
  if [[ -s "$out/metadata.json" && -s "$out/traj.txt" ]]; then
    echo "[skip] wildgs/$seq"
    continue
  fi
  mkdir -p "$(dirname "$log")"
  echo "[start] wildgs/$seq (SDF+MegaLoc loop closure)"
  python run_da3_slam.py \
    --image_folder "$image_dir" --num_frames -1 --ckpt "$DA3_MODEL" \
    --submap_size 32 --overlap_size 1 --min_disparity 25 \
    --num_iterations 50 --final_finetune_iterations 1000 --no_online_pose_optimization \
    --loop_sdf_voxel_size 0.02 --loop_sdf_truncation 0.08 \
    --sdf_init_points_per_submap 3000 \
    --enable_semantic_motion --semantic_output \
    --enable_loop_closure --loop_detector sdf_megaloc \
    --semantic_memory_min_frames 2 --semantic_stride "$SEMANTIC_STRIDE" \
    --semantic_aggregation_percent "$SEMANTIC_AGGREGATION_PERCENT" \
    --save_path_parent "$OUT_ROOT" --save_path "wildgs/$seq" \
    > "$log" 2>&1
  [[ -s "$out/traj.txt" ]] || { echo "Run failed; see $log" >&2; exit 1; }
  if [[ -s "$gt_file" ]]; then
    python eval_frame_index_ate.py "$gt_file" "$out/traj.txt" > "$out/ate.txt" 2>&1 || true
  fi
  echo "[done] wildgs/$seq"
done
#--no_online_pose_optimization
