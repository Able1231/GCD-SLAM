#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
[[ -n "${CONDA_PREFIX:-}" ]] || { echo "Run: conda activate gcd-slam" >&2; exit 2; }
DATA_ROOT=${DROIDW_ROOT:-data/DROID-W}
OUT_ROOT=${GCD_SLAM_RESULTS:-results/droidw}
MIN_DISPARITY=${DROIDW_MIN_DISPARITY:-50}
SUBMAP_SIZE=${DROIDW_SUBMAP_SIZE:-50}
ENABLE_LOOP_CLOSURE=${DROIDW_ENABLE_LOOP_CLOSURE:-1}
LOOP_ARGS=()
if [[ $ENABLE_LOOP_CLOSURE == 1 ]]; then
  LOOP_ARGS+=(--enable_loop_closure --loop_detector megaloc)
fi
found=0

for seq_root in "$DATA_ROOT"/downtown*; do
  [[ -d "$seq_root/images_anonymized" ]] || continue
  found=1
  seq=$(basename "$seq_root")
  out="$OUT_ROOT/$seq"
  log="$out/tracking.log"
  if [[ -s "$out/trajectory.txt" && -s "$out/keyframes.txt" ]]; then
    echo "[skip] $seq"
    continue
  fi
  mkdir -p "$out"
  echo "[start] $seq"
  python run_da3_slam.py \
    --image_folder "$seq_root/images_anonymized" --num_frames -1 \
    --submap_size "$SUBMAP_SIZE" --overlap_size 1 \
    --min_disparity "$MIN_DISPARITY" \
    --tracking_only --overlap_motion_masks \
    "${LOOP_ARGS[@]}" --save_path_parent "$OUT_ROOT" --save_path "$seq" \
    > "$log" 2>&1
  [[ -s "$out/trajectory.txt" && -s "$out/keyframes.txt" ]] || {
    echo "Tracking failed; see $log" >&2; exit 1;
  }
  echo "[done] $seq"
done

[[ $found == 1 ]] || { echo "No DROID-W downtown*/images_anonymized sequences found in $DATA_ROOT" >&2; exit 1; }
