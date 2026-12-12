#!/usr/bin/env python3
"""Compare ScanNet poses from GCD-SLAM, MASt3R-SLAM, and VGGT-SLAM."""
import argparse
import csv
import math
import os
import tempfile
from pathlib import Path

import numpy as np
from evo.core import metrics, sync, units
from evo.core.metrics import PoseRelation
from evo.tools import file_interface


SCANNET_ROOT = Path(os.environ.get("SCANNET_ROOT", "data/scannet"))
SCENES = [
    "scene0000_00", "scene0059_00", "scene0106_00",
    "scene0169_00", "scene0181_00", "scene0207_00",
]


def make_gt_tum(scene, output):
    pose_dir = SCANNET_ROOT / scene / "pose"
    rows = []
    for path in sorted(pose_dir.glob("*.txt"), key=lambda p: int(p.stem)):
        pose = np.loadtxt(path)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            continue
        from scipy.spatial.transform import Rotation
        qx, qy, qz, qw = Rotation.from_matrix(pose[:3, :3]).as_quat()
        x, y, z = pose[:3, 3]
        rows.append(f"{int(path.stem)} {x} {y} {z} {qx} {qy} {qz} {qw}")
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return len(rows)


def score(gt_path, estimate_path):
    reference = file_interface.read_tum_trajectory_file(str(gt_path))
    estimate = file_interface.read_tum_trajectory_file(str(estimate_path))
    reference, estimate = sync.associate_trajectories(
        reference, estimate, max_diff=0.01
    )
    n = len(reference.timestamps)
    if n < 2:
        return {
            "ate_rmse_m": math.nan,
            "rpe_translation_rmse_m": math.nan,
            "rpe_rotation_rmse_deg": math.nan,
            "scale_gt_over_est": math.nan,
            "matched_poses": n,
            "rpe_pairs": 0,
        }
    _, _, scale = estimate.align(reference, correct_scale=True)
    ape = metrics.APE(PoseRelation.translation_part)
    ape.process_data((reference, estimate))
    rpe_values = {}
    for key, relation in (
        ("rpe_translation_rmse_m", PoseRelation.translation_part),
        ("rpe_rotation_rmse_deg", PoseRelation.rotation_angle_deg),
    ):
        rpe = metrics.RPE(
            relation,
            delta=1,
            delta_unit=units.Unit.frames,
            rel_delta_tol=0.1,
            all_pairs=False,
        )
        rpe.process_data((reference, estimate))
        rpe_values[key] = rpe.get_statistic(metrics.StatisticsType.rmse)
    return {
        "ate_rmse_m": ape.get_statistic(metrics.StatisticsType.rmse),
        **rpe_values,
        "scale_gt_over_est": scale,
        "matched_poses": n,
        "rpe_pairs": n - 1,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ours-root", type=Path, required=True,
                        help="GCD-SLAM results root containing scannet/<scene>/traj.txt")
    parser.add_argument("--mast3r-root", type=Path, required=True,
                        help="MASt3R logs root containing <scene>/<scene>.txt")
    parser.add_argument("--vggt1-root", type=Path, required=True,
                        help="VGGT-SLAM 1.0 logs root containing <scene>.txt")
    parser.add_argument("--vggt2-root", type=Path, required=True,
                        help="VGGT-SLAM 2 logs root containing <scene>.txt")
    parser.add_argument("--extra-ours-root", type=Path,
                        help="Optional additional GCD-SLAM result root containing scannet/<scene>/traj.txt")
    parser.add_argument("--extra-ours-label", default="Ours-extra",
                        help="Label for --extra-ours-root")
    parser.add_argument("--extra-ours-trajectory-name", default="traj.txt",
                        help="Trajectory filename under scannet/<scene> for --extra-ours-root")
    parser.add_argument("--only-extra-ours", action="store_true",
                        help="Omit the two standard Ours rows, useful when their source results are unavailable")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    methods = [] if args.only_extra_ours else [
        ("Ours-kf25-submap50-GaussianPose", args.ours_root / "ours_kf25" / "scannet"),
        ("Ours-kf50-submap50-GaussianPose", args.ours_root / "ours_kf50" / "scannet"),
        ("MASt3R-SLAM", args.mast3r_root),
        ("VGGT-SLAM-1.0", args.vggt1_root),
        ("VGGT-SLAM-2", args.vggt2_root),
    ]
    if args.extra_ours_root is not None:
        methods.append((args.extra_ours_label, args.extra_ours_root / "scannet"))
    rows = []
    with tempfile.TemporaryDirectory(prefix="scannet_gt_") as temp:
        for scene in SCENES:
            gt = Path(temp) / f"{scene}.txt"
            make_gt_tum(scene, gt)
            for method, root in methods:
                if method.startswith("Ours"):
                    trajectory_name = (
                        args.extra_ours_trajectory_name
                        if method == args.extra_ours_label
                        else "traj.txt"
                    )
                    estimate = root / scene / trajectory_name
                elif method == "MASt3R-SLAM":
                    estimate = root / scene / "color.txt"
                elif method == "VGGT-SLAM-1.0":
                    estimate = root / f"vggt1_{scene}.txt"
                else:
                    estimate = root / f"vggt2_{scene}.txt"
                values = score(gt, estimate) if estimate.is_file() else {
                    "ate_rmse_m": math.nan,
                    "rpe_translation_rmse_m": math.nan,
                    "rpe_rotation_rmse_deg": math.nan,
                    "scale_gt_over_est": math.nan,
                    "matched_poses": 0,
                    "rpe_pairs": 0,
                }
                rows.append({"scene": scene, "method": method,
                             "estimate": str(estimate), **values})

    fields = ["scene", "method", "ate_rmse_m", "rpe_translation_rmse_m",
              "rpe_rotation_rmse_deg", "scale_gt_over_est", "matched_poses",
              "rpe_pairs", "estimate"]
    csv_path = args.output_dir / "pose_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# ScanNet Pose Comparison",
        "",
        "ATE is translation RMSE after Sim(3) alignment; RPE is between consecutive associated poses (delta=1 associated frame) after scale correction. Rotation RPE is degrees. Scale reports the GT/estimate alignment multiplier. Frame IDs are associated exactly (maximum difference 0.01 frame). NaN means the run is missing or fewer than two poses matched.",
        "",
        "## Mean over six scenes",
        "",
        "| Method | ATE RMSE (m) | RPE-T RMSE (m) | RPE-R RMSE (deg) | Mean scale | Mean matched poses |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        mean = lambda key: sum(float(row[key]) for row in group) / len(group)
        lines.append(
            f"| {method} | {mean('ate_rmse_m'):.6f} | {mean('rpe_translation_rmse_m'):.6f} | "
            f"{mean('rpe_rotation_rmse_deg'):.6f} | {mean('scale_gt_over_est'):.6f} | "
            f"{mean('matched_poses'):.1f} |"
        )
    lines += [
        "",
        "## Per-scene results",
        "",
        "| Scene | Method | ATE RMSE (m) | RPE-T RMSE (m) | RPE-R RMSE (deg) | Scale (GT/est) | Poses | RPE pairs |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        fmt = lambda value: "NaN" if not math.isfinite(float(value)) else f"{float(value):.6f}"
        lines.append(
            f"| {row['scene']} | {row['method']} | {fmt(row['ate_rmse_m'])} | "
            f"{fmt(row['rpe_translation_rmse_m'])} | {fmt(row['rpe_rotation_rmse_deg'])} | "
            f"{fmt(row['scale_gt_over_est'])} | {row['matched_poses']} | {row['rpe_pairs']} |"
        )
    md_path = args.output_dir / "pose_metrics.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(csv_path)
    print(md_path)


if __name__ == "__main__":
    main()
