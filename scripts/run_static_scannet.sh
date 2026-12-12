#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON_BIN=${GCD_SLAM_PYTHON:-python}
command -v "$PYTHON_BIN" >/dev/null 2>&1 || { echo "gcd-slam Python not found: $PYTHON_BIN" >&2; exit 2; }
"$PYTHON_BIN" -c 'import cv2, torch' >/dev/null || {
  echo "Python environment is missing cv2 or torch: $PYTHON_BIN" >&2
  exit 2
}
DATA_ROOT=${SCANNET_ROOT:-data/scannet}
DA3_MODEL="$ROOT/checkpoint/DA3"
MEGALOC_MODEL="$ROOT/checkpoint/megaloc.torch"
OUT_ROOT=${GCD_SLAM_RESULTS:-results/static_scannet_kf50_submap50_uncropped_mappercrop10}
MIN_DISPARITY=${SCANNET_MIN_DISPARITY:-50}
#SEQUENCES=(scene0000_00 scene0059_00 scene0106_00 scene0169_00 scene0181_00 scene0207_00)
SEQUENCES=(scene0059_00 scene0106_00 scene0169_00 scene0181_00 scene0207_00)
[[ -s "$DA3_MODEL/config.json" && -s "$DA3_MODEL/model.safetensors" ]] || {
  echo "Local DA3 weights not found: $DA3_MODEL" >&2
  exit 1
}
[[ -s "$MEGALOC_MODEL" ]] || {
  echo "MegaLoc checkpoint not found: $MEGALOC_MODEL" >&2
  exit 1
}
[[ ${#SEQUENCES[@]} -gt 0 ]] || {
  echo "No ScanNet scene directories found in $DATA_ROOT" >&2
  exit 1
}

for seq in "${SEQUENCES[@]}"; do
  scene_root="$DATA_ROOT/$seq"
  image_dir="$scene_root/color"
  out="$OUT_ROOT/scannet/$seq"
  log="$OUT_ROOT/logs/scannet_$seq.log"
  trajectory="$out/traj.txt"
  [[ -d "$image_dir" ]] || { echo "Missing images: $image_dir" >&2; exit 1; }
  if [[ -s "$trajectory" && -s "$out/metadata.json" && -d "$out/render_image" ]]; then
    "$PYTHON_BIN" save_render_metrics.py --results-root "$OUT_ROOT" --seqs "$seq"
    echo "[skip] scannet/$seq"
    continue
  fi
  mkdir -p "$(dirname "$log")"
  echo "[start] scannet/$seq (Gaussian rendering; SDF+MegaLoc loop closure)"
  "$PYTHON_BIN" run_da3_slam.py \
    --image_folder "$image_dir" --ckpt "$DA3_MODEL" --num_frames -1 \
    --submap_size 50 --overlap_size 1 --min_disparity 50 \
    --crop_border 0 --mapper_crop_border 10 \
    --num_iterations 80 --final_finetune_iterations 15000 \
    --refine_pose_optimization \
    --enable_loop_closure --loop_detector sdf_megaloc \
    --save_path_parent "$OUT_ROOT" --save_path "scannet/$seq" \
    > "$log" 2>&1
  [[ -s "$trajectory" && -s "$out/metadata.json" && -d "$out/render_image" ]] || { echo "Run failed; see $log" >&2; exit 1; }
  grep -Eq 'num_loop_closures: [1-9][0-9]*' "$log" || {
    echo "No loop closures accepted for scannet/$seq; inspect $log" >&2
  }
  "$PYTHON_BIN" save_render_metrics.py --results-root "$OUT_ROOT" --seqs "$seq"
  echo "[done] scannet/$seq"
done

"$PYTHON_BIN" save_render_metrics.py --results-root "$OUT_ROOT" --seqs "${SEQUENCES[@]}"

echo "[evaluate] static ScanNet pose metrics"
"$PYTHON_BIN" evaluate_scannet_pose_comparison.py --ours-root "$OUT_ROOT" --mast3r-root "$OUT_ROOT/no_mast3r" --vggt1-root "$OUT_ROOT/no_vggt1" --vggt2-root "$OUT_ROOT/no_vggt2" --extra-ours-root "$OUT_ROOT" --extra-ours-label Ours-kf50-submap50-SDF-MegaLoc-Gaussian-pose-opt-uncropped-frontend-mappercrop10 --extra-ours-trajectory-name traj.txt --only-extra-ours --output-dir "$OUT_ROOT/metrics"
