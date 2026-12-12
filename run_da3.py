"""Minimal DA3 + GCD-SLAM rendering (single multi-view DA3 window, no pose graph).

Replaces VGGT with DepthAnything3 (DA3) as the geometry frontend of the
standalone GCD-SLAM project. DA3 estimates metric depth, per-frame
world-to-camera extrinsics and intrinsics; GCD-SLAM's
``scene.scene_model.SceneModel`` (3D Gaussian) consumes them and renders the
reconstruction.

This is the first milestone ("先跑 da3+geogs 的渲染"): a single DA3 window ->
Gaussian map -> render. Submap pose graph / loop closure / optical-flow
keyframing are added later.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import torch

from depth_anything_3.api import DepthAnything3

from gcd_slam.model_paths import DA3_MODEL
from scene.scene_model import SceneModel
from scene.keyframe import Keyframe


# GCD-SLAM mapping config (== config/base.yaml -> mapping). Inlined so this
# runner does not depend on the vggt_slam/config plumbing yet.
MAPPING_CONFIG = {
    "pyr_levels": 2,
    "sh_degree": 1,
    "eval_poses": False,
    "use_colmap_poses": False,
    "lr_poses": 0.0001,
    "lr_exposure": 0.0005,
    "lr_depth_scale_offset": 0.0001,
    "position_lr_init": 0.00005,
    "position_lr_decay": 0.99998,
    "feature_lr": 0.005,
    "opacity_lr": 0.1,
    "scaling_lr": 0.01,
    "rotation_lr": 0.002,
    "num_iterations": 150,
    "lambda_dssim": 0.2,
    "depth_loss_weight_init": 0.01,
    "depth_loss_weight_decay": 0.9,
    "save_at_finetune_epoch": [],
    "use_last_frame_proba": 0.2,
    "init_proba_scaler": 8,
    "anchor_overlap": 0.3,
    "max_active_keyframes": 200,
    "n_kept_frames": 20,
    "test_hold": -1,
    "test_frequency": -1,
    "display_runtimes": False,
    "viewer_mode": "none",
    "ip": "0.0.0.0",
    "port": 6009,
}


def to_4x4(extrinsic):
    """[3, 4] world-to-camera -> [4, 4]."""
    T = np.eye(4, dtype=np.float32)
    T[:3, :4] = np.asarray(extrinsic, dtype=np.float32)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--ckpt", default=str(DA3_MODEL))
    ap.add_argument("--num_frames", type=int, default=-1,
                    help="-1 = all frames in one DA3 window")
    ap.add_argument("--num_iterations", type=int, default=150)
    ap.add_argument("--save_path_parent", default="results/da3")
    ap.add_argument("--save_path", default="tum/desk")
    args = ap.parse_args()

    torch.random.manual_seed(0)
    torch.cuda.manual_seed(0)
    np.random.seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---------------------------------------------------------------- images
    image_paths = sorted(glob.glob(os.path.join(args.image_folder, "*")))
    image_paths = [p for p in image_paths
                   if p.lower().endswith((".png", ".jpg", ".jpeg"))]
    if args.num_frames > 0:
        image_paths = image_paths[:args.num_frames]
    print(f"Loading {len(image_paths)} images from {args.image_folder}")
    rgbs = []
    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        rgbs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # uint8 [H, W, 3]
    print(f"Loaded {len(rgbs)} images")

    # ---------------------------------------------------------------- DA3
    print("Loading DA3 model...")
    model = DepthAnything3.from_pretrained(args.ckpt).to(device).eval()
    t0 = time.time()
    with torch.no_grad():
        pred = model.inference(rgbs)
    print(f"DA3 inference done in {time.time() - t0:.1f}s")

    depth = np.asarray(pred.depth)              # [N, H, W] metric
    conf = np.asarray(pred.conf)                # [N, H, W]
    extrinsics = np.asarray(pred.extrinsics)    # [N, 3, 4] world-to-camera
    intrinsics = np.asarray(pred.intrinsics)    # [N, 3, 3]

    N, H, W = depth.shape
    focal = float((intrinsics[0, 0, 0] + intrinsics[0, 1, 1]) / 2.0)
    print(f"DA3 output: N={N} depth={H}x{W} focal={focal:.2f} "
          f"is_metric={getattr(pred, 'is_metric', None)}")

    # RGB must live at the same resolution as DA3 depth for the Gaussian map.
    rgbs_resized = [cv2.resize(r, (W, H), interpolation=cv2.INTER_AREA)
                    for r in rgbs]

    # ---------------------------------------------------------------- save dir
    save_path = os.path.join(args.save_path_parent, args.save_path)
    os.makedirs(save_path, exist_ok=True)

    # ---------------------------------------------------------------- Gaussian map
    scene_model = SceneModel(
        width=W, height=H, config=MAPPING_CONFIG,
        save_path_parent=args.save_path_parent,
    )
    f = torch.tensor(focal)
    for i in range(N):
        img = torch.from_numpy(
            rgbs_resized[i].transpose(2, 0, 1).astype(np.float32) / 255.0
        ).cuda()  # [3, H, W] in [0, 1]

        keyframe = Keyframe(
            submap_id=0,
            frame_id=float(i),
            index=i,
            image=img,
            depth=depth[i][..., None],   # [H, W, 1]
            depth_conf=conf[i],          # [H, W]
            Rt=to_4x4(extrinsics[i]),    # world-to-camera [4, 4]
            f=f,
            config=MAPPING_CONFIG,
        )
        scene_model.add_keyframe(keyframe=keyframe, f=f if i == 0 else None)
        scene_model.add_new_gaussians()
        scene_model.optimization_loop(args.num_iterations)
        print(f"[{i + 1}/{N}] keyframes={scene_model.n_active_keyframes} "
              f"gaussians={scene_model.n_active_gaussians}", flush=True)

    # ---------------------------------------------------------------- save/render
    print("Saving model + render results + trajectory...")
    metrics = scene_model.save(
        path=save_path, reconstruction_time=0.0, n_frames=N)
    scene_model.save_render_results(path=save_path)
    scene_model.save_traj(path=save_path)
    print("DA3_RENDER_DONE")
    print("metrics:", metrics)


if __name__ == "__main__":
    main()
