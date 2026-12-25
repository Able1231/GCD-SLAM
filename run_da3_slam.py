"""GCD-SLAM DA3 pipeline (keyframe selection + submap factor graph).

Uses Depth Anything 3 (DA3) as the geometry frontend:

  1. ``FrameTracker`` (LK optical flow) picks keyframes from the video stream
     (only frames with enough disparity vs. the last keyframe are kept).
  2. Keyframes are accumulated into windows of ``submap_size + overlap_size``.
  3. Each window is fed to DA3 -> metric depth + world-to-camera extrinsics +
     intrinsics + confidence.
  4. ``DA3Solver`` (ported VGGT-SLAM factor graph) builds the submap pose graph
     and aligns consecutive submaps (Sim3 scale + relative pose).
  5. Each submap's keyframes are mapped into ``SceneModel`` (3D Gaussian) and
     rendered.

This is the "add the other components" step on top of the single-window smoke
test in run_da3.py: keyframe selection + submaps (submap_size=16).
"""
import argparse
import glob
import inspect
import json
import os
import sys
import time
import warnings

_local_model_deps = os.path.join(os.path.dirname(__file__), "thirdparty", "pydeps")
if os.path.isdir(_local_model_deps):
    sys.path.insert(0, _local_model_deps)

import cv2
import numpy as np
import torch
from gcd_slam.model_paths import DA3_MODEL, RAM_CHECKPOINT, SAM3_CHECKPOINT

# DytanVO calls Kornia's deprecated angle-axis conversion repeatedly during
# motion inference. Filter only that known deprecation so real warnings remain
# visible during runs.
warnings.filterwarnings(
    "ignore",
    message=r".*angle_axis_to_rotation_matrix.*deprecated.*",
    category=DeprecationWarning,
)

from depth_anything_3.api import DepthAnything3
from gcd_slam.da3_solver import DA3Solver
from frame_overlap import FrameTracker
from scene.scene_model import SceneModel
from scene.keyframe import Keyframe


# GCD-SLAM mapping config (== config/base.yaml -> mapping).
MAPPING_CONFIG = {
    "pyr_levels": 2,
    "sh_degree": 3,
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
    "depth_loss_weight_init": 0.02,
    "depth_loss_weight_decay": 0.9,
    "save_at_finetune_epoch": [],
    "use_last_frame_proba": 0.2,
    "init_proba_scaler": 4,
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


def save_dynamic_mask_and_json(directory, frame_index, frame_name, dynamic_mask,
                               metadata, motion_probability=None):
    """Save a binary mask, an optional red/blue motion map, and JSON metadata."""
    os.makedirs(directory, exist_ok=True)
    cv2.imwrite(
        os.path.join(directory, f"{frame_name}_dynamic.png"),
        np.asarray(dynamic_mask, dtype=np.uint8) * 255,
    )
    if motion_probability is not None:
        probability = np.squeeze(np.asarray(motion_probability, dtype=np.float32))
        probability = np.clip(
            np.nan_to_num(probability, nan=0.0, posinf=1.0, neginf=0.0),
            0.0, 1.0,
        )
        # Blue means low motion probability, white is the midpoint, and red
        # means high probability (a blue-white-red diverging color scale).
        probability_u8 = probability * 255.0
        blue = np.clip(510.0 - 2.0 * probability_u8, 0.0, 255.0)
        green = 255.0 - np.abs(510.0 * probability - 255.0)
        red = np.clip(2.0 * probability_u8, 0.0, 255.0)
        probability_bgr = np.stack((blue, green, red), axis=-1).astype(np.uint8)
        cv2.imwrite(
            os.path.join(directory, f"{frame_name}_probability.png"),
            probability_bgr,
        )
    payload = {
        "frame_index": int(frame_index),
        "frame_name": str(frame_name),
        **metadata,
    }
    if motion_probability is not None:
        payload["probability_colormap"] = "blue=low, red=high"
    with open(os.path.join(directory, f"{frame_name}_regions.json"), "w",
              encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)


def main():
    algorithm_start_time = time.perf_counter()
    ap = argparse.ArgumentParser()
    ap.add_argument("--image_folder", required=True)
    ap.add_argument("--ckpt", default=str(DA3_MODEL))
    ap.add_argument("--num_frames", type=int, default=-1, help="-1 = all frames")
    ap.add_argument("--num_iterations", type=int, default=150)
    ap.add_argument("--final_finetune_iterations", type=int, default=0,
                    help="additional random-keyframe optimization steps after mapping")
    ap.add_argument("--no_online_pose_optimization", action="store_true",
                    help="freeze keyframe poses during online Gaussian optimization")
    ap.add_argument("--refine_pose_optimization", action="store_true",
                    help="also optimize keyframe poses during final RGB-only refinement")
    ap.add_argument("--submap_size", type=int, default=16)
    ap.add_argument("--overlap_size", type=int, default=1)
    ap.add_argument("--min_disparity", type=float, default=25.0)
    ap.add_argument("--alignment_conf_threshold", type=float, default=None,
                    help="DA3 confidence threshold for adjacent-submap alignment; defaults to the submap threshold")
    ap.add_argument("--confidence_threshold_mode", choices=("absolute", "percentile"),
                    default="absolute",
                    help="confidence filtering mode: absolute value or percentile to discard")
    ap.add_argument("--confidence_threshold", type=float, default=1.5,
                    help="confidence value in absolute mode, or lowest percentage to discard in percentile mode")
    ap.add_argument("--max_keyframe_gap", type=int, default=0,
                    help="force a keyframe after more than this many consecutive rejected frames; 0 disables")
    ap.add_argument("--tracking_only", action="store_true",
                    help="run keyframe tracking and DA3 submap pose graph without Gaussian mapping/rendering")
    ap.add_argument("--crop_border", type=int, default=0,
                    help="crop this many pixels before keyframe selection and DA3 inference")
    ap.add_argument("--mapper_crop_border", type=int, default=0,
                    help="crop this many pixels from mapper keyframes only")
    ap.add_argument("--enable_loop_closure", action="store_true",
                    help="detect overlapping submaps online and refine loop edges with final ICP")
    ap.add_argument("--loop_detector", choices=("overlap", "megaloc", "sdf_megaloc"),
                    default="sdf_megaloc",
                    help="online loop candidate source; sdf_megaloc selects a submap by SDF overlap then selects its frame pair with MegaLoc")
    ap.add_argument("--no_loop_icp_pose_graph", action="store_true",
                    help="do not insert final ICP transforms into the pose graph; "
                         "keep native loop factors and skip ICP graph refinement")
    ap.add_argument("--loop_min_similarity", type=float, default=0.5)
    ap.add_argument("--loop_min_submap_gap", type=int, default=2)
    ap.add_argument("--loop_min_submap_frames", type=int, default=0,
                    help="minimum frames for a submap to participate in loop closure; "
                         "0 uses floor(submap_size/3)+1")
    ap.add_argument("--loop_overlap_distance", type=float, default=0.4)
    ap.add_argument("--loop_min_overlap", type=float, default=0.3)
    ap.add_argument("--loop_sdf_voxel_size", type=float, default=0.02)
    ap.add_argument("--loop_sdf_truncation", type=float, default=0.08)
    ap.add_argument("--loop_sdf_depth_trunc", type=float, default=10.0)
    ap.add_argument("--loop_icp_coarse_distance", type=float, default=0.3)
    ap.add_argument("--loop_icp_fine_distance", type=float, default=0.03)
    ap.add_argument("--loop_min_icp_fitness", type=float, default=0.15)
    ap.add_argument("--loop_max_icp_rmse", type=float, default=0.15)
    ap.add_argument("--sdf_init_points_per_submap", type=int, default=3000,
                    help="maximum colored TSDF surface Gaussians added per submap")
    ap.add_argument("--sdf_init_scale", type=float, default=0.01,
                    help="initial scale in meters for TSDF-seeded Gaussians")
    ap.add_argument("--no_keyframe_select", action="store_true")
    ap.add_argument("--frame_indices_file", default="",
                    help="optional newline-separated original numeric image indices")
    ap.add_argument("--gt_poses_npz", default="",
                    help="optional Waymo export NPZ with frame_ids, poses_c2w, "
                         "intrinsics, and image_size")
    ap.add_argument("--use_gt_intrinsics", action="store_true",
                    help="override DA3-predicted intrinsics with real (fr1) intrinsics")
    ap.add_argument("--gt_fx", type=float, default=517.3)
    ap.add_argument("--gt_fy", type=float, default=516.5)
    ap.add_argument("--gt_cx", type=float, default=318.6)
    ap.add_argument("--gt_cy", type=float, default=255.3)
    ap.add_argument("--gt_H", type=int, default=480)
    ap.add_argument("--gt_W", type=int, default=640)
    ap.add_argument("--save_path_parent", default="results/da3_slam")
    ap.add_argument("--save_path", default="tum/desk")
    ap.add_argument("--save_gaussian_ply", action="store_true",
                    help="export optimized Gaussian parameters as a 3DGS PLY")
    ap.add_argument("--gt_dir", default="",
                    help="TUM dataset root (contains rgbd_dataset_freiburg1_<seq>/"
                         "groundtruth.txt); if set, auto-compute + save PSNR/SSIM/"
                         "LPIPS/ATE to metrics.txt when the pipeline finishes")
    ap.add_argument("--enable_semantic_motion", action="store_true",
                    help="fuse RAM tags, batched SAM3 masks, and DytanVO motion")
    ap.add_argument("--overlap_motion_masks", action="store_true",
                    help="in tracking-only mode, predict DytanVO masks only for each shared submap frame and use them to filter adjacent-submap alignment")
    ap.add_argument("--motion_probability_threshold", type=float, default=0.5,
                    help="legacy compatibility option; predicted seg_mask is used directly")
    ap.add_argument("--ram_repo", default="thirdparty/recognize-anything-main")
    ap.add_argument("--ram_checkpoint",
                    default=str(RAM_CHECKPOINT))
    ap.add_argument("--sam3_repo", default="thirdparty/sam3-main")
    ap.add_argument("--sam3_checkpoint", default=str(SAM3_CHECKPOINT))
    ap.add_argument("--dytan_repo",
                    default=os.path.join(os.path.dirname(__file__),
                                         "thirdparty", "DytanVO_main"))
    ap.add_argument("--dytan_seg_checkpoint", default="segnet-kitti.pth")
    ap.add_argument("--semantic_max_tags", type=int, default=32)
    ap.add_argument("--semantic_detection_threshold", type=float, default=0.35)
    ap.add_argument("--sam3_mask_nms_iou_threshold", type=float, default=0.7,
                    help="mask IoU threshold for class-agnostic SAM3 duplicate suppression")
    ap.add_argument("--semantic_memory_min_frames", type=int, default=2,
                    help="distinct frames needed to remember a dynamic category within a submap")
    ap.add_argument("--semantic_stride", type=int, default=1,
                    help="run semantic motion on every Nth keyframe and pair it with the next keyframe; skipped keyframes inherit the previous processed label")
    ap.add_argument("--semantic_aggregation_percent", type=float, default=70.0,
                    help="percent of a semantic region that must be moving to classify it as dynamic")
    ap.add_argument("--lambda", dest="semantic_lambda", type=float, default=0.25,
                    help="reprojection/angle mix in [0, 1] (default: 0.25)")
    ap.add_argument("--semantic_output", action="store_true",
                    help="save fused dynamic masks and region scores for inspection")
    args = ap.parse_args()
    if args.semantic_stride < 1:
        ap.error("--semantic_stride must be at least 1")
    if args.max_keyframe_gap < 0:
        ap.error("--max_keyframe_gap must be nonnegative")
    if args.alignment_conf_threshold is not None and args.alignment_conf_threshold < 0:
        ap.error("--alignment_conf_threshold must be nonnegative")
    if args.confidence_threshold_mode == "percentile":
        if not 0.0 <= args.confidence_threshold < 100.0:
            ap.error("--confidence_threshold must be in [0, 100) for percentile mode")
    elif args.confidence_threshold < 0:
        ap.error("--confidence_threshold must be nonnegative in absolute mode")
    if args.overlap_motion_masks and not args.tracking_only:
        ap.error("--overlap_motion_masks requires --tracking_only")
    if args.overlap_motion_masks and args.enable_semantic_motion:
        ap.error("--overlap_motion_masks cannot be combined with --enable_semantic_motion")
    if not 0.0 <= args.semantic_aggregation_percent <= 100.0:
        ap.error("--semantic_aggregation_percent must be between 0 and 100")
    if not 0.0 <= args.sam3_mask_nms_iou_threshold <= 1.0:
        ap.error("--sam3_mask_nms_iou_threshold must be between 0 and 1")
    excluded_output_time = 0.0
    excluded_model_load_time = 0.0
    excluded_final_finetune_time = 0.0

    gt_pose_by_id = {}
    gt_intrinsics_by_id = {}
    gt_image_size = None
    if args.gt_poses_npz:
        with np.load(args.gt_poses_npz) as gt_data:
            frame_ids = np.asarray(gt_data["frame_ids"], dtype=np.int64)
            poses_c2w = np.asarray(gt_data["poses_c2w"], dtype=np.float64)
            gt_intrinsics = np.asarray(gt_data["intrinsics"], dtype=np.float64)
            gt_image_size = tuple(np.asarray(gt_data["image_size"], dtype=np.int64))
        if poses_c2w.shape != (len(frame_ids), 4, 4):
            raise ValueError("poses_c2w in --gt_poses_npz must have shape (N, 4, 4)")
        if gt_intrinsics.shape != (len(frame_ids), 3, 3):
            raise ValueError("intrinsics in --gt_poses_npz must have shape (N, 3, 3)")
        gt_pose_by_id = dict(zip(frame_ids.tolist(), poses_c2w))
        gt_intrinsics_by_id = dict(zip(frame_ids.tolist(), gt_intrinsics))

    torch.random.manual_seed(0)
    torch.cuda.manual_seed(0)
    np.random.seed(0)
    device = os.environ.get(
        "GCD_SLAM_DA3_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"
    )
    semantic_device = os.environ.get("GCD_SLAM_SEMANTIC_DEVICE", device)
    if device.startswith("cuda"):
        torch.cuda.set_device(torch.device(device))
    semantic_pipeline = None
    overlap_motion_pipeline = None
    semantic_cache = {}
    if args.enable_semantic_motion:
        from scene.semantic_motion import SemanticMotionPipeline
        load_start_time = time.perf_counter()
        with torch.cuda.device(semantic_device):
            semantic_pipeline = SemanticMotionPipeline(
                ram_repo=args.ram_repo,
                ram_checkpoint=args.ram_checkpoint,
                sam3_checkpoint=args.sam3_checkpoint,
                sam3_repo=args.sam3_repo,
                dytan_repo=args.dytan_repo,
                dytan_seg_checkpoint=args.dytan_seg_checkpoint,
                max_tags=args.semantic_max_tags,
                detection_threshold=args.semantic_detection_threshold,
                device=semantic_device,
                reprojection_weight=0.5 * args.semantic_lambda,
                angle_weight=0.5 * (1.0 - args.semantic_lambda),
                sam3_mask_nms_iou_threshold=args.sam3_mask_nms_iou_threshold,
            )
        if semantic_device.startswith("cuda"):
            torch.cuda.synchronize(torch.device(semantic_device))
        excluded_model_load_time += time.perf_counter() - load_start_time
    if args.overlap_motion_masks:
        from scene.semantic_motion import SemanticMotionPipeline
        load_start_time = time.perf_counter()
        with torch.cuda.device(semantic_device):
            overlap_motion_pipeline = SemanticMotionPipeline(
                ram_repo=args.ram_repo,
                ram_checkpoint=args.ram_checkpoint,
                sam3_checkpoint=args.sam3_checkpoint,
                sam3_repo=args.sam3_repo,
                dytan_repo=args.dytan_repo,
                dytan_seg_checkpoint=args.dytan_seg_checkpoint,
                device=semantic_device,
                enable_semantic=False,
                enable_motion=True,
                reprojection_weight=0.5 * args.semantic_lambda,
                angle_weight=0.5 * (1.0 - args.semantic_lambda),
            )
        if semantic_device.startswith("cuda"):
            torch.cuda.synchronize(torch.device(semantic_device))
        excluded_model_load_time += time.perf_counter() - load_start_time

    # ---------------------------------------------------------------- images
    def frame_sort_key(path):
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            return (0, float(stem))
        except ValueError:
            return (1, stem)

    image_paths = sorted(glob.glob(os.path.join(args.image_folder, "*")),
                         key=frame_sort_key)
    image_paths = [p for p in image_paths
                   if p.lower().endswith((".png", ".jpg", ".jpeg"))]
    if args.frame_indices_file:
        with open(args.frame_indices_file) as f:
            wanted_indices = {int(line.strip()) for line in f if line.strip()}
        image_paths = [
            p for p in image_paths
            if os.path.splitext(os.path.basename(p))[0].isdigit()
            and int(os.path.splitext(os.path.basename(p))[0]) in wanted_indices
        ]
    if args.num_frames > 0:
        image_paths = image_paths[:args.num_frames]
    print(f"Found {len(image_paths)} images; "
          f"submap_size={args.submap_size} overlap={args.overlap_size} "
          f"min_disparity={args.min_disparity} "
          f"crop_border={args.crop_border}", flush=True)
    if not image_paths:
        raise FileNotFoundError(
            f"No PNG/JPEG images found in --image_folder: {args.image_folder}"
        )

    # ---------------------------------------------------------------- DA3
    print("Loading DA3 model...", flush=True)
    load_start_time = time.perf_counter()
    model = DepthAnything3.from_pretrained(args.ckpt).to(device).eval()
    if device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device))
    excluded_model_load_time += time.perf_counter() - load_start_time

    # ---------------------------------------------------------------- solver
    solver = DA3Solver(
        init_conf_threshold=args.confidence_threshold,
        confidence_threshold_mode=args.confidence_threshold_mode,
        alignment_conf_threshold=args.alignment_conf_threshold,
        use_sim3=True,
        enable_loop_closure=args.enable_loop_closure,
        loop_config={
            "detector": args.loop_detector,
            "min_similarity": args.loop_min_similarity,
            "min_submap_gap": args.loop_min_submap_gap,
            "min_loop_submap_frames": (
                args.submap_size // 3 + 1 if args.loop_min_submap_frames == 0
                else args.loop_min_submap_frames
            ),
            "overlap_distance": args.loop_overlap_distance,
            "min_overlap": args.loop_min_overlap,
            "sdf_voxel_size": args.loop_sdf_voxel_size,
            "sdf_truncation": args.loop_sdf_truncation,
            "sdf_depth_trunc": args.loop_sdf_depth_trunc,
            "icp_coarse_distance": args.loop_icp_coarse_distance,
            "icp_fine_distance": args.loop_icp_fine_distance,
            "min_icp_fitness": args.loop_min_icp_fitness,
            "max_icp_rmse": args.loop_max_icp_rmse,
        },
    )
    flow_tracker = FrameTracker()

    scene_model = None
    f = None
    n_keyframes = 0
    frames_without_keyframe = 0
    tracked_frame_ids = []
    mapped_frame_ids = []
    sdf_seeded_submaps = set()
    image_paths_subset = []  # list of (global_frame_index, bgr_image, image_path)

    # ---------------------------------------------------------------- main loop
    for frameID in range(len(image_paths)):
        torch.cuda.empty_cache()
        img_bgr = cv2.imread(image_paths[frameID])
        if img_bgr is None:
            continue
        if args.crop_border:
            b = args.crop_border
            if img_bgr.shape[0] <= 2 * b or img_bgr.shape[1] <= 2 * b:
                raise ValueError(f"crop_border={b} is too large for {image_paths[frameID]}")
            img_bgr = img_bgr[b:-b, b:-b]

        if args.no_keyframe_select or args.frame_indices_file:
            enough = True
        else:
            enough = flow_tracker.compute_disparity(
                img_bgr, args.min_disparity, visualize=False)
            if enough:
                frames_without_keyframe = 0
            else:
                frames_without_keyframe += 1
                if (args.max_keyframe_gap > 0
                        and frames_without_keyframe > args.max_keyframe_gap):
                    flow_tracker.initialize_keyframe(img_bgr)
                    enough = True
                    frames_without_keyframe = 0
                    print(f"[keyframe] forced at frame={frameID} after more than "
                          f"{args.max_keyframe_gap} skipped frames", flush=True)

        if enough:
            image_paths_subset.append((frameID, img_bgr, image_paths[frameID]))

        subset_ready = (
            len(image_paths_subset) == args.submap_size + args.overlap_size
            or frameID == len(image_paths) - 1
        )

        if not subset_ready:
            continue

        idxs = [i for i, _, _ in image_paths_subset]
        # Motion masks and top1 tag memory are scoped to this submap only.
        # Shared overlap frames are inferred again using the current submap's tags.
        semantic_cache = {}
        print(f"submap window: {len(image_paths_subset)} frames {idxs}", flush=True)

        # ---- DA3 inference on this window ----
        rgbs = [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) for _, bgr, _ in image_paths_subset]
        with torch.no_grad():
            inference_kwargs = {}
            if "ref_view_strategy" in inspect.signature(model.inference).parameters:
                inference_kwargs["ref_view_strategy"] = "first"
            pred = model.inference(rgbs, **inference_kwargs)
        depth = np.asarray(pred.depth)          # [N, H, W] metric
        conf = np.asarray(pred.conf)            # [N, H, W]
        extrinsics = np.array(pred.extrinsics, copy=True)  # [N, 3, 4] w2c
        intrinsics = np.array(pred.intrinsics, copy=True)  # [N, 3, 3]
        kf_indices = idxs
        # Original image basenames (timestamps) -> trajectory / filename prefix.
        frame_names = [os.path.splitext(os.path.basename(p))[0]
                       for _, _, p in image_paths_subset]

        if gt_pose_by_id:
            H0, W0 = gt_image_size
            sx, sy = depth.shape[2] / W0, depth.shape[1] / H0
            for local_i, frame_name in enumerate(frame_names):
                frame_id = int(frame_name)
                if frame_id not in gt_pose_by_id:
                    raise KeyError(f"No GT pose for image frame id {frame_id}")
                w2c = np.linalg.inv(gt_pose_by_id[frame_id])
                extrinsics[local_i] = w2c[:3, :4]
                k = gt_intrinsics_by_id[frame_id].copy()
                k[0, :] *= sx
                k[1, :] *= sy
                intrinsics[local_i] = k.astype(intrinsics.dtype)

        # ---- optional: override DA3 intrinsics with the real fr1 intrinsics ----
        if args.use_gt_intrinsics:
            # Keep DA3 depth at its native resolution; scale the GT intrinsics
            # from (gt_H, gt_W) down to DA3's output resolution instead.
            H0, W0 = depth.shape[1], depth.shape[2]
            sx = W0 / args.gt_W
            sy = H0 / args.gt_H
            K_gt = np.array([[args.gt_fx * sx, 0.0, args.gt_cx * sx],
                             [0.0, args.gt_fy * sy, args.gt_cy * sy],
                             [0.0, 0.0, 1.0]], dtype=np.float32)
            intrinsics = np.tile(K_gt[None], (depth.shape[0], 1, 1))

        result = {
            "gt_color": rgbs,
            "depth": depth,
            "poses": extrinsics,
            "intrinsics": intrinsics,
            "conf": conf,
            "kf_indices": kf_indices,
        }

        if overlap_motion_pipeline is not None and solver.map.get_num_submaps() > 0:
            if len(image_paths_subset) < 2:
                raise RuntimeError("Need two frames to infer the shared-frame motion mask")
            current_bgr = image_paths_subset[0][1]
            neighbor_bgr = image_paths_subset[1][1]
            current_w2c = np.eye(4, dtype=np.float32)
            current_w2c[:3, :4] = extrinsics[0]
            neighbor_w2c = np.eye(4, dtype=np.float32)
            neighbor_w2c[:3, :4] = extrinsics[1]
            current_c2w = np.linalg.inv(current_w2c)
            neighbor_c2w = np.linalg.inv(neighbor_w2c)
            sx = 640.0 / depth.shape[2]
            sy = 448.0 / depth.shape[1]
            k = intrinsics[0]
            with torch.cuda.device(semantic_device):
                dynamic, motion = overlap_motion_pipeline.infer_motion_mask(
                    current_bgr,
                    neighbor_bgr,
                    (float(k[0, 0] * sx), float(k[1, 1] * sy),
                     float(k[0, 2] * sx), float(k[1, 2] * sy)),
                    current_c2w,
                    neighbor_c2w,
                    motion_cache_keys=(
                        (args.image_folder, idxs[0]),
                        (args.image_folder, idxs[1]),
                    ),
                    depth_prior=depth[0],
                )
            dynamic = cv2.resize(
                dynamic.astype(np.uint8), (depth.shape[2], depth.shape[1]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
            static_masks = np.ones(depth.shape, dtype=bool)
            static_masks[0] = ~dynamic
            result["static_masks"] = static_masks
            result["shared_overlap_mask"] = True
            if args.semantic_output:
                output_start_time = time.perf_counter()
                semantic_dir = os.path.join(
                    args.save_path_parent, args.save_path, "semantic_motion")
                frame_stem = os.path.splitext(
                    os.path.basename(image_paths_subset[0][2]))[0]
                save_dynamic_mask_and_json(
                    semantic_dir, idxs[0], frame_stem, dynamic,
                    {
                        "source": "motion_seg_mask",
                        "neighbor_frame_index": int(idxs[1]),
                        "dynamic_pixels": int(dynamic.sum()),
                        "total_pixels": int(dynamic.size),
                    },
                    motion_probability=motion,
                )
                excluded_output_time += time.perf_counter() - output_start_time
            print(
                f"[overlap-motion] frame={idxs[0]} "
                "source=motion_seg_mask "
                f"dynamic_px={int(dynamic.sum())}/{dynamic.size}",
                flush=True,
            )

        # Run image tagging, all SAM3 text queries, and motion scoring before mapping.
        if semantic_pipeline is not None:
            semantic_pipeline.dytan_model.clear_motion_input_cache()
            from scene.semantic_motion import (
                apply_dynamic_tag_memory,
                build_dynamic_tag_memory,
            )
            c2w_poses = []
            for extrinsic in extrinsics:
                w2c = np.eye(4, dtype=np.float32)
                w2c[:3, :4] = extrinsic
                c2w_poses.append(np.linalg.inv(w2c))
            semantic_inputs = [
                (global_i, image_bgr, local_i)
                for local_i, (global_i, image_bgr, _) in enumerate(image_paths_subset)
                if (local_i % args.semantic_stride == 0
                    and (args.semantic_stride == 1 or local_i + 1 < len(idxs)))
            ]

            if semantic_inputs:
                with torch.cuda.device(semantic_device):
                    shared_tags, sampled_ram_tags = semantic_pipeline.collect_shared_tags(
                        [image_bgr for _, image_bgr, _ in semantic_inputs]
                    )
                frame_ram_tags = {
                    global_i: sampled_ram_tags[sample_i]
                    for sample_i, (global_i, _, _) in enumerate(semantic_inputs)
                }
            else:
                shared_tags, frame_ram_tags = [], {}

            def camera_at_frame(frame_index):
                right = int(np.searchsorted(idxs, frame_index))
                if right == 0:
                    return c2w_poses[0], intrinsics[0]
                if right == len(idxs):
                    return c2w_poses[-1], intrinsics[-1]
                if idxs[right] == frame_index:
                    return c2w_poses[right], intrinsics[right]
                left = right - 1
                alpha = (frame_index - idxs[left]) / (idxs[right] - idxs[left])
                from scipy.spatial.transform import Rotation, Slerp
                rotations = Rotation.from_matrix(np.stack((
                    c2w_poses[left][:3, :3], c2w_poses[right][:3, :3],
                )))
                rotation = Slerp(
                    [float(idxs[left]), float(idxs[right])], rotations
                )([float(frame_index)]).as_matrix()[0]
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :3] = rotation
                pose[:3, 3] = (
                    c2w_poses[left][:3, 3] * (1.0 - alpha)
                    + c2w_poses[right][:3, 3] * alpha
                )
                k = intrinsics[left] * (1.0 - alpha) + intrinsics[right] * alpha
                return pose, k

            input_indices = [item[0] for item in semantic_inputs]
            input_images = {item[0]: item[1] for item in semantic_inputs}
            submap_records = []
            for sample_i, (global_i, current_bgr, local_i) in enumerate(semantic_inputs):
                if args.semantic_stride == 1:
                    query_i = local_i + 1 if local_i + 1 < len(idxs) else local_i - 1
                    query_global_i = idxs[query_i]
                    neighbor_bgr = image_paths_subset[query_i][1]
                    current_pose, k = c2w_poses[local_i], intrinsics[local_i]
                    neighbor_pose = c2w_poses[query_i]
                else:
                    query_i = local_i + 1
                    if query_i >= len(idxs):
                        query_i = max(0, local_i - 1)
                    query_global_i = idxs[query_i]
                    neighbor_bgr = image_paths_subset[query_i][1]
                    current_pose, k = c2w_poses[local_i], intrinsics[local_i]
                    neighbor_pose = c2w_poses[query_i]

                if len(image_paths_subset) < 2 and len(image_paths) < 2:
                    motion = np.zeros(current_bgr.shape[:2], dtype=np.float32)
                    dynamic = np.zeros(current_bgr.shape[:2], dtype=bool)
                    semantic_mask = np.zeros(current_bgr.shape[:2], dtype=bool)
                    region_scores, region_masks = [], []
                    instance_id_map = np.zeros(current_bgr.shape[:2], dtype=np.uint16)
                else:
                    k = np.asarray(k, dtype=np.float32)
                    sx = 640.0 / depth.shape[2]
                    sy = 448.0 / depth.shape[1]
                    dytan_intrinsics = (
                        float(k[0, 0] * sx), float(k[1, 1] * sy),
                        float(k[0, 2] * sx), float(k[1, 2] * sy),
                    )
                    with torch.cuda.device(semantic_device):
                        motion_mask, motion = semantic_pipeline.infer_motion_mask(
                            current_bgr, neighbor_bgr, dytan_intrinsics,
                            current_pose, neighbor_pose,
                            motion_cache_keys=(
                                (args.image_folder, global_i),
                                (args.image_folder, query_global_i),
                            ),
                            depth_prior=depth[local_i],
                        )
                        (dynamic, motion, semantic_mask, _, region_scores, region_masks,
                         instance_id_map) = (
                            semantic_pipeline.infer_with_motion_mask(
                                current_bgr, motion_mask, motion_probability=motion,
                                query_tags=shared_tags,
                                aggregation_percent=args.semantic_aggregation_percent,
                            )
                        )
                submap_records.append({
                    "global_i": global_i,
                    "local_i": local_i,
                    "dynamic": dynamic,
                    "motion": motion,
                    "semantic": semantic_mask,
                    "region_scores": region_scores,
                    "region_masks": region_masks,
                    "instance_id_map": instance_id_map,
                    "query_i": query_global_i,
                })

            dynamic_tag_memory = build_dynamic_tag_memory(
                [(record["global_i"], record["region_scores"])
                 for record in submap_records],
                min_frames=max(1, args.semantic_memory_min_frames),
            )
            for record in submap_records:
                dynamic = apply_dynamic_tag_memory(
                    record["dynamic"], record["region_masks"],
                    set(dynamic_tag_memory),
                )
                record["dynamic"] = dynamic
                for region in record["region_scores"]:
                    memory_dynamic = region["category"] in dynamic_tag_memory
                    region["memory_dynamic"] = memory_dynamic
                    region["dynamic"] = region["dynamic"] or memory_dynamic
                dynamic_instance_ids = sorted(
                    int(region["instance_id"])
                    for region in record["region_scores"]
                    if region["dynamic"]
                )
                record["dynamic_instance_ids"] = dynamic_instance_ids
                global_i = record["global_i"]
                semantic_cache[global_i] = (record["dynamic"], None, None, None)

            processed_submap_indices = {record["global_i"] for record in submap_records}
            for global_i in idxs:
                if global_i in semantic_cache:
                    continue
                if processed_submap_indices:
                    source_i = min(
                        processed_submap_indices,
                        key=lambda candidate: (abs(candidate - global_i), candidate > global_i),
                    )
                    semantic_cache[global_i] = (
                        semantic_cache.get(source_i, (submap_records[0]["dynamic"],))[0].copy(),
                        None, None, None,
                    )
                else:
                    local_i = idxs.index(global_i)
                    semantic_cache[global_i] = (
                        np.zeros(image_paths_subset[local_i][1].shape[:2], dtype=bool),
                        None, None, None,
                    )

            if args.semantic_output and args.semantic_stride > 1:
                semantic_dir = os.path.join(
                    args.save_path_parent, args.save_path, "semantic_motion")
                for global_i in idxs:
                    if global_i in processed_submap_indices:
                        continue
                    frame_stem = os.path.splitext(
                        os.path.basename(image_paths[global_i]))[0]
                    inherited_from = min(
                        processed_submap_indices,
                        key=lambda candidate: (abs(candidate - global_i),
                                               candidate > global_i),
                    )
                    save_dynamic_mask_and_json(
                        semantic_dir, global_i, frame_stem,
                        semantic_cache[global_i][0],
                        {
                            "inherited": True,
                            "inherited_from_frame_index": int(inherited_from),
                            "semantic_stride": int(args.semantic_stride),
                            "regions": [],
                        },
                    )

            for record in submap_records:
                global_i = record["global_i"]
                dynamic = record["dynamic"]
                if args.semantic_output:
                    output_start_time = time.perf_counter()
                    semantic_dir = os.path.join(
                        args.save_path_parent, args.save_path, "semantic_motion")
                    frame_stem = os.path.splitext(os.path.basename(image_paths[global_i]))[0]
                    save_dynamic_mask_and_json(
                        semantic_dir, global_i, frame_stem, dynamic,
                        {
                            "ram_tags": frame_ram_tags.get(global_i, []),
                            "shared_tags": shared_tags,
                            "dynamic_tag_memory": dynamic_tag_memory,
                            "dynamic_instance_ids": record["dynamic_instance_ids"],
                            "sam3_mask_nms_iou_threshold": (
                                args.sam3_mask_nms_iou_threshold
                            ),
                            "regions": record["region_scores"],
                        },
                        motion_probability=record["motion"],
                    )
                    excluded_output_time += time.perf_counter() - output_start_time
                print(f"[semantic] frame={global_i} query={record['query_i']} "
                      f"tags={len(shared_tags)} regions={len(record['region_scores'])} "
                      f"memory_tags={len(dynamic_tag_memory)} "
                      f"dynamic_px={int(dynamic.sum())}", flush=True)
            print(f"[semantic-memory] shared_tags={shared_tags} "
                  f"dynamic_tags={dynamic_tag_memory}", flush=True)

            static_masks = np.stack([
                ~cv2.resize(
                    semantic_cache[global_i][0].astype(np.uint8),
                    (depth.shape[2], depth.shape[1]),
                    interpolation=cv2.INTER_NEAREST,
                ).astype(bool)
                for global_i, _, _ in image_paths_subset
            ])
            conf = np.where(static_masks, conf, 0.0).astype(conf.dtype, copy=False)
            result["conf"] = conf
            result["static_masks"] = static_masks
        elif "static_masks" not in result:
            result["static_masks"] = np.ones(depth.shape, dtype=bool)

        # ---- build / optimize submap pose graph ----
        predictions = solver.run_da3(result, max_loops=1, min_sim_thres=0.5)
        solver.add_points(predictions)
        solver.graph.optimize()
        solver.update_submap_homographies()

        if args.tracking_only:
            tracked_frame_ids.extend(frame_names)
            print(f"[tracking submap {solver.map.get_latest_submap().get_id()}] "
                  f"tracked_frames={len(set(tracked_frame_ids))} "
                  f"submaps={solver.map.get_num_submaps()}", flush=True)
            image_paths_subset = image_paths_subset[-args.overlap_size:]
            torch.cuda.empty_cache()
            continue

        # ---- extract latest submap and map into SceneModel ----
        submap = solver.map.get_latest_submap()
        submap_id = submap.get_id()
        num_kfs = submap.get_len_frames()
        frames = submap.get_all_frames(ignore_loop_closure_frames=True)
        depths, conf = submap.get_all_depths_confs(ignore_loop_closure_frames=True)
        poses = submap.get_all_poses_world2(ignore_loop_closure_frames=True).astype(np.float32)

        if scene_model is None:
            H = depths.shape[1] - 2 * args.mapper_crop_border
            W = depths.shape[2] - 2 * args.mapper_crop_border
            if H <= 0 or W <= 0:
                raise ValueError(
                    f"mapper_crop_border={args.mapper_crop_border} is too large "
                    f"for DA3 output {depths.shape[2]}x{depths.shape[1]}"
                )
            intrs = submap.get_all_intrinsics(ignore_loop_closure_frames=True)
            f = torch.tensor((intrs[0, 0, 0] + intrs[0, 1, 1]) / 2.0)
            mapping_config = {**MAPPING_CONFIG}
            scene_model = SceneModel(width=W, height=H, config=mapping_config,
                                     save_path_parent=args.save_path_parent)
            print(f"SceneModel created: {W}x{H} f={f.item():.2f}", flush=True)

        for i in range(num_kfs):
            if frame_names[i] in mapped_frame_ids:
                continue
            dynamic_mask = None
            if semantic_pipeline is not None:
                dynamic_mask = semantic_cache.get(idxs[i], (None,))[0]
            keyframe = Keyframe(
                submap_id=submap_id,
                frame_id=frame_names[i],
                index=n_keyframes,
                image=frames[i].cuda(),
                depth=depths[i],
                depth_conf=conf[i],
                Rt=np.linalg.inv(poses[i]),  # c2w -> w2c
                f=f,
                config=MAPPING_CONFIG,
                dynamic_mask=dynamic_mask,
                mapper_crop_border=args.mapper_crop_border,
            )
            n_keyframes += 1
            mapped_frame_ids.append(frame_names[i])
            scene_model.add_keyframe(
                keyframe=keyframe, f=f if keyframe.index == 0 else None)
            sdf_seed_points = sdf_seed_colors = None
            if (
                args.enable_loop_closure
                and args.sdf_init_points_per_submap > 0
                and submap_id not in sdf_seeded_submaps
            ):
                sdf_seed_points, sdf_seed_colors = solver.loop_closure.get_sdf_initial_points(
                    submap, max_points=args.sdf_init_points_per_submap
                )
                sdf_seeded_submaps.add(submap_id)
            scene_model.add_new_gaussians(
                keyframe_id=n_keyframes - 1,
                sdf_points=sdf_seed_points,
                sdf_colors=sdf_seed_colors,
                sdf_scale=args.sdf_init_scale,
            )
            scene_model.optimization_loop(
                args.num_iterations,
                optimize_pose=not args.no_online_pose_optimization,
            )

        print(f"[submap {submap_id}] keyframes={n_keyframes} "
              f"gaussians={scene_model.n_active_gaussians} "
              f"anchors={len(scene_model.anchors)}", flush=True)

        del frames, depths, conf, poses
        image_paths_subset = image_paths_subset[-args.overlap_size:]
        torch.cuda.empty_cache()

    if args.enable_loop_closure:
        if args.loop_detector == "megaloc":
            print("Finalizing MegaLoc visual loop factors (no point-cloud refinement)...",
                  flush=True)
        else:
            print("Running final ICP loop refinement...", flush=True)
        solver.finalize_loop_closures(
            scene_model=scene_model,
            sdf_pair_output_dir=None,
            add_icp_to_pose_graph=not args.no_loop_icp_pose_graph,
        )

    if args.tracking_only:
        save_path = os.path.join(args.save_path_parent, args.save_path)
        os.makedirs(save_path, exist_ok=True)
        unique_frame_ids = list(dict.fromkeys(tracked_frame_ids))
        trajectory_path = os.path.join(save_path, "trajectory.txt")
        solver.map.write_poses_to_file2(trajectory_path)
        with open(trajectory_path, "r", encoding="utf-8") as f_in:
            trajectory_lines = f_in.readlines()
        if len(trajectory_lines) == len(unique_frame_ids):
            try:
                timestamps = [float(frame_id) for frame_id in unique_frame_ids]
            except ValueError:
                timestamps = None
            if timestamps is not None:
                with open(trajectory_path, "w", encoding="utf-8") as f_out:
                    for timestamp, line in zip(timestamps, trajectory_lines):
                        f_out.write(f"{timestamp:.8f} {line.split(maxsplit=1)[1]}")
        with open(os.path.join(save_path, "keyframes.txt"), "w") as f_out:
            f_out.write("\n".join(unique_frame_ids) + "\n")
        print(f"DA3_SLAM_TRACKING_DONE frames={len(unique_frame_ids)} "
              f"submaps={solver.map.get_num_submaps()} "
              f"loop_closures={solver.graph.get_num_loops()} output={save_path}",
              flush=True)
        return

    if scene_model is None or n_keyframes == 0:
        raise RuntimeError(
            "No keyframes were selected; check the input sequence and keyframe settings."
        )

    # Use each anchor for its own views when evaluating and exporting renders.
    for anchor in scene_model.anchors:
        if anchor.keyframe_ids:
            ids = anchor.keyframe_ids
            anchor.position = scene_model.approx_cam_centres[ids].mean(dim=0)
    scene_model.inference_mode = True

    # Optimize across the complete mapped sequence after the streaming updates.
    if args.final_finetune_iterations > 0:
        print(f"Running global finetune: {args.final_finetune_iterations} steps",
              flush=True)
        if device.startswith("cuda"):
            torch.cuda.synchronize(torch.device(device))
        finetune_start_time = time.perf_counter()
        scene_model.optimization_loop(
            args.final_finetune_iterations,
            finetuning=True,
            optimize_pose=args.refine_pose_optimization,
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize(torch.device(device))
        excluded_final_finetune_time = time.perf_counter() - finetune_start_time
        print(f"DA3_SLAM_FINAL_FINETUNE_RUNTIME {excluded_final_finetune_time:.3f}s",
              flush=True)

    if device.startswith("cuda"):
        torch.cuda.synchronize(torch.device(device))
    algorithm_elapsed = (
        time.perf_counter() - algorithm_start_time - excluded_output_time
        - excluded_model_load_time - excluded_final_finetune_time
    )

    # ---------------------------------------------------------------- save/render
    save_path = os.path.join(args.save_path_parent, args.save_path)
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, "runtime.txt"), "w", encoding="utf-8") as f_out:
        f_out.write(f"{round(algorithm_elapsed)} 秒\n")
    print(f"DA3_SLAM_ALGORITHM_RUNTIME {algorithm_elapsed:.3f}s", flush=True)
    if args.save_gaussian_ply:
        ply_path = os.path.join(save_path, "point_cloud.ply")
        scene_model.save_gaussian_ply(ply_path)
        print(f"Saved Gaussian PLY: {ply_path}", flush=True)
    print("Saving model + render results + trajectory...", flush=True)
    metrics = scene_model.save(path=save_path, reconstruction_time=0.0,
                               n_frames=n_keyframes)
    scene_model.save_render_results(path=save_path)
    scene_model.save_traj(path=save_path)
    print("DA3_SLAM_RENDER_DONE", flush=True)
    print("num_submaps:", solver.map.get_num_submaps())
    print("num_loop_closures:", solver.graph.get_num_loops())
    print("metrics:", {k: (float(v) if isinstance(v, (float, int)) else v)
                       for k, v in metrics.items()})

    # ---- auto-save PSNR / SSIM / LPIPS / ATE to metrics.txt ----
    if args.gt_dir:
        try:
            from save_metrics import save_metrics_for_seq
            seq_name = os.path.basename(args.save_path)
            save_metrics_for_seq(args.save_path_parent, seq_name, args.gt_dir)
        except Exception as e:  # metrics are best-effort, never crash the pipeline
            print(f"[metrics] auto-save failed: {e}", flush=True)


if __name__ == "__main__":
    main()
