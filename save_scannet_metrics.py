"""Evaluate rendered metrics and frame-index-aligned ATE for a ScanNet run."""

import argparse
import json
import os

import numpy as np

from save_metrics import load_tum, umeyama_sim3


def compute_scannet_ate(traj_path, pose_dir):
    estimated = load_tum(traj_path)
    est_positions = []
    gt_positions = []
    for frame_id, _, position in estimated:
        pose_path = os.path.join(pose_dir, f"{int(round(frame_id))}.txt")
        if not os.path.isfile(pose_path):
            continue
        pose = np.loadtxt(pose_path)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            continue
        est_positions.append(position)
        gt_positions.append(pose[:3, 3])
    if len(est_positions) < 3:
        return None
    estimated = np.asarray(est_positions)
    ground_truth = np.asarray(gt_positions)
    scale, rotation, translation = umeyama_sim3(estimated, ground_truth)
    aligned = scale * (rotation @ estimated.T).T + translation
    errors = np.linalg.norm(aligned - ground_truth, axis=1)
    return {
        "ate_rmse": float(np.sqrt(np.mean(errors**2))),
        "ate_mean": float(errors.mean()),
        "ate_median": float(np.median(errors)),
        "scale": float(scale),
        "n_pairs": int(len(errors)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--pose_dir", required=True)
    args = parser.parse_args()

    with open(os.path.join(args.result_dir, "metadata.json")) as stream:
        metadata = json.load(stream)
    psnr_values = []
    render_dir = os.path.join(args.result_dir, "render_image")
    for filename in os.listdir(render_dir):
        stem = os.path.splitext(filename)[0]
        if "_" not in stem:
            continue
        try:
            psnr_values.append(float(stem.rsplit("_", 1)[1]))
        except ValueError:
            continue
    result = {
        "PSNR": float(np.mean(psnr_values)) if psnr_values else float("nan"),
        "SSIM": float(metadata.get("SSIM", float("nan"))),
        "LPIPS": float(metadata.get("LPIPS", float("nan"))),
    }
    ate = compute_scannet_ate(
        os.path.join(args.result_dir, "traj.txt"), args.pose_dir
    )
    if ate is not None:
        result.update(ate)
    with open(os.path.join(args.result_dir, "metrics.txt"), "w") as stream:
        for key, value in result.items():
            stream.write(f"{key} {value}\n")
    print(" ".join(f"{key}={value}" for key, value in result.items()))


if __name__ == "__main__":
    main()
