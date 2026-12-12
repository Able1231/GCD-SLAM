#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON_BIN=${GCD_SLAM_PYTHON:-python}
EVO_ATE=${EVO_ATE:-evo_ape}
DATA_ROOT=${WAYMO_ROOT:-data/waymo/converted}
WAYMO_GT_ROOT=${WAYMO_GT_ROOT:-$DATA_ROOT/groundtruth}
DA3_MODEL="$ROOT/checkpoint/DA3"
MEGALOC_MODEL="$ROOT/checkpoint/megaloc.torch"
OUT_ROOT=${GCD_SLAM_RESULTS:-results/waymo_kf25_submap16_final15000}

SEQUENCES=(
  10061305430875486848_1080_000_1100_000
  segment-10676267326664322837_311_180_331_180_with_camera_labels
  segment-13238419657658219864_4630_850_4650_850_with_camera_labels
  segment-13476374534576730229_240_000_260_000_with_camera_labels
)

command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "GCD-SLAM Python not found: $PYTHON_BIN" >&2; exit 2; }
"$PYTHON_BIN" -c 'import cv2, torch' >/dev/null || {
  echo "Python environment is missing cv2 or torch: $PYTHON_BIN" >&2
  exit 2
}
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
  out="$OUT_ROOT/waymo/$seq"
  log="$OUT_ROOT/logs/waymo_$seq.log"
  [[ -d "$image_dir" ]] || { echo "Missing images: $image_dir" >&2; exit 1; }

  if [[ -s "$out/traj.txt" && -s "$out/metadata.json" && -d "$out/render_image" && -s "$out/point_cloud.ply" ]]; then
    echo "[skip] waymo/$seq (trajectory, renders, and Gaussian PLY already exist)"
  else
    mkdir -p "$(dirname "$log")"
    echo "[start] waymo/$seq (keyframe threshold 25; submap 16; 15000 final iterations; Gaussian pose optimization; SDF+MegaLoc loop closure; rendering; Gaussian PLY export)"
    "$PYTHON_BIN" run_da3_slam.py \
      --image_folder "$image_dir" --ckpt "$DA3_MODEL" --num_frames -1 \
      --submap_size 16 --overlap_size 1 --min_disparity 25 \
      --crop_border 0 --num_iterations 100 --final_finetune_iterations 15000 \
      --refine_pose_optimization \
      --enable_loop_closure --loop_detector sdf_megaloc \
      --save_gaussian_ply \
      --save_path_parent "$OUT_ROOT" --save_path "waymo/$seq" \
      > "$log" 2>&1
    [[ -s "$out/traj.txt" && -s "$out/metadata.json" && -d "$out/render_image" ]] || {
      echo "Run failed; see $log" >&2
      exit 1
    }
    echo "[done] waymo/$seq"
  fi

  gt="$WAYMO_GT_ROOT/$seq.txt"
  if [[ -s "$gt" ]] && command -v "$EVO_ATE" >/dev/null 2>&1; then
    "$EVO_ATE" tum "$gt" "$out/traj.txt" -as > "$out/ate.txt" 2>&1 || {
      echo "ATE evaluation failed; see $out/ate.txt" >&2
    }
  fi
done

echo "Waymo results: $OUT_ROOT/waymo"
