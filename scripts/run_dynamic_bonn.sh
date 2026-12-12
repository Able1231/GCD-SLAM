#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ -n "${CONDA_PREFIX:-}" ]] || { echo "Run: conda activate gcd-slam" >&2; exit 2; }
DATA_ROOT=${BONN_ROOT:-data/bonn}
DA3_MODEL="$ROOT/checkpoint/DA3"
MEGALOC_MODEL="$ROOT/checkpoint/megaloc.torch"
OUT_ROOT=${GCD_SLAM_RESULTS:-results/dynamic_bonn}
SEMANTIC_STRIDE=${SEMANTIC_STRIDE:-1}
unset GCD_SLAM_BERT_TOKENIZER HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
read -r -a SEQUENCES <<< "${BONN_SEQUENCES:-balloon balloon2 crowd crowd2 person_tracking person_tracking2 moving_nonobstructing_box moving_nonobstructing_box2}"
[[ -s "$DA3_MODEL/config.json" && -s "$DA3_MODEL/model.safetensors" ]] || {
  echo "Local DA3 weights not found: $DA3_MODEL" >&2
  exit 1
}
[[ -s "$MEGALOC_MODEL" ]] || {
  echo "MegaLoc checkpoint not found: $MEGALOC_MODEL" >&2
  exit 1
}
LOOP_ARGS=(--enable_loop_closure --loop_detector sdf_megaloc)

for seq in "${SEQUENCES[@]}"; do
  seq_root="$DATA_ROOT/rgbd_bonn_$seq"
  image_dir="$seq_root/rgb"
  out="$OUT_ROOT/bonn/$seq"
  log="$OUT_ROOT/logs/bonn_$seq.log"
  [[ -d "$image_dir" ]] || { echo "Missing images: $image_dir" >&2; exit 1; }
  if [[ -s "$out/metadata.json" && -s "$out/traj.txt" ]]; then
    echo "[skip] bonn/$seq"
    continue
  fi
  mkdir -p "$(dirname "$log")"
  echo "[start] bonn/$seq (SDF+MegaLoc loop closure)"
  python run_da3_slam.py \
    --image_folder "$image_dir" --num_frames -1 \
    --ckpt "$DA3_MODEL" \
    --submap_size 50 --overlap_size 1 --min_disparity 20 \
    --num_iterations 40 --no_online_pose_optimization --final_finetune_iterations 1000\
    "${LOOP_ARGS[@]}" --enable_semantic_motion --semantic_output \
    --semantic_memory_min_frames 2 --semantic_stride "$SEMANTIC_STRIDE" \
    --semantic_aggregation_percent 50 \
    --save_path_parent "$OUT_ROOT" --save_path "bonn/$seq" \
    > "$log" 2>&1
  [[ -s "$out/traj.txt" ]] || { echo "Run failed; see $log" >&2; exit 1; }
  if [[ -s "$seq_root/groundtruth.txt" ]]; then
    evo_ape tum "$seq_root/groundtruth.txt" "$out/traj.txt" -as > "$out/ate.txt" 2>&1 || true
  fi
  echo "[done] bonn/$seq"
done
