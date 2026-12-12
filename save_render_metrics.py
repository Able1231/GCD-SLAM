"""Write per-scene rendered image metrics and a dataset summary."""

import argparse
import json
import re
from pathlib import Path

import numpy as np


def read_runtime(path):
    runtime_path = path / "runtime.txt"
    if not runtime_path.is_file():
        return float("nan")
    match = re.search(r"[-+]?(?:\d+\.?\d*|\.\d+)", runtime_path.read_text())
    return float(match.group()) if match else float("nan")


def read_frame_psnr(render_dir):
    values = []
    if render_dir.is_dir():
        for image_path in render_dir.glob("*.png"):
            match = re.fullmatch(r".+_([-+]?(?:\d+\.?\d*|\.\d+))", image_path.stem)
            if match:
                value = float(match.group(1))
                if np.isfinite(value):
                    values.append(value)
    return values


def collect(scene_dir):
    metadata_path = scene_dir / "metadata.json"
    if not metadata_path.is_file():
        return None
    metadata = json.loads(metadata_path.read_text())
    psnr_values = read_frame_psnr(scene_dir / "render_image")
    return {
        "scene": scene_dir.name,
        "PSNR": float(np.mean(psnr_values)) if psnr_values else float("nan"),
        "SSIM": float(metadata.get("SSIM", float("nan"))),
        "LPIPS": float(metadata.get("LPIPS", float("nan"))),
        "runtime_sec": read_runtime(scene_dir),
        "num_keyframes": int(metadata.get("num keyframes", 0)),
        "num_gaussians": int(metadata.get("num Gaussians", 0)),
        "num_rendered_frames": len(psnr_values),
    }


def format_value(value):
    return f"{value:.6f}" if np.isfinite(value) else "nan"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--seqs", nargs="+", required=True)
    args = parser.parse_args()

    rows = []
    for scene in args.seqs:
        scene_dir = args.results_root / "scannet" / scene
        row = collect(scene_dir)
        if row is None:
            print(f"[skip] {scene}: metadata.json missing")
            continue
        rows.append(row)
        with (scene_dir / "metrics.txt").open("w", encoding="utf-8") as stream:
            for key in ("PSNR", "SSIM", "LPIPS", "runtime_sec", "num_keyframes", "num_gaussians", "num_rendered_frames"):
                stream.write(f"{key} {format_value(row[key])}\n")
        print(
            f"[metrics] {scene}: PSNR={row['PSNR']:.4f} "
            f"SSIM={row['SSIM']:.4f} LPIPS={row['LPIPS']:.4f} "
            f"runtime={row['runtime_sec']:.0f}s Gaussians={row['num_gaussians']}"
        )

    summary_path = args.results_root / "render_metrics_summary.txt"
    keys = ("PSNR", "SSIM", "LPIPS", "runtime_sec", "num_keyframes", "num_gaussians", "num_rendered_frames")
    with summary_path.open("w", encoding="utf-8") as stream:
        stream.write("scene " + " ".join(keys) + "\n")
        for row in rows:
            stream.write(row["scene"] + " " + " ".join(format_value(row[key]) for key in keys) + "\n")
        if rows:
            stream.write("mean " + " ".join(format_value(float(np.mean([row[key] for row in rows]))) for key in keys) + "\n")
    print(f"[metrics] summary saved: {summary_path}")


if __name__ == "__main__":
    main()
