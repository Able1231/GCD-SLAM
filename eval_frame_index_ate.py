#!/usr/bin/env python3
"""Compute Sim(3)-aligned ATE when estimates use image frame indices."""
import argparse

import numpy as np


def read_poses(path):
    poses = []
    with open(path) as stream:
        for line in stream:
            fields = line.split()
            if len(fields) < 8 or fields[0].startswith("#"):
                continue
            poses.append((fields[0], np.asarray([float(value) for value in fields[1:8]])))
    return poses


def frame_index(value):
    if value.startswith("frame_"):
        return int(value.rsplit("_", 1)[1])
    return int(float(value))


def align_sim3(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        correction[2, 2] = -1
    rotation = u @ correction @ vt
    variance = np.sum(source_centered ** 2) / len(source)
    if variance <= 0 or singular_values[1] < 1e-12:
        raise ValueError("Degenerate trajectory; Sim(3) alignment is undefined")
    scale = np.trace(np.diag(singular_values) @ correction) / variance
    return scale * (rotation @ source_centered.T).T + target_mean, scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("groundtruth")
    parser.add_argument("estimate")
    args = parser.parse_args()

    groundtruth = read_poses(args.groundtruth)
    estimates = read_poses(args.estimate)
    matched_estimates = []
    matched_groundtruth = []
    for frame_id, estimate in estimates:
        index = frame_index(frame_id)
        if 0 <= index < len(groundtruth):
            matched_estimates.append(estimate[:3])
            matched_groundtruth.append(groundtruth[index][1][:3])
    if len(matched_estimates) < 3:
        raise ValueError(f"Only {len(matched_estimates)} frame-index matches; at least 3 are required")

    estimate = np.asarray(matched_estimates)
    groundtruth = np.asarray(matched_groundtruth)
    aligned, scale = align_sim3(estimate, groundtruth)
    errors = np.linalg.norm(aligned - groundtruth, axis=1)
    print("APE w.r.t. translation part (m)")
    print("(Sim(3) Umeyama alignment; matched by frame index)")
    print(f"matched_poses {len(errors)}")
    print(f"rmse {np.sqrt(np.mean(errors ** 2)):.6f}")
    print(f"mean {np.mean(errors):.6f}")
    print(f"median {np.median(errors):.6f}")
    print(f"scale {scale:.6f}")


if __name__ == "__main__":
    main()
