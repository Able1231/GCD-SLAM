"""DA3-backed port of the VGGT-SLAM factor-graph solver (geogs-slam's vggt_slam).

VGGT-SLAM builds an SE(3) pose graph over submaps: each submap contributes one
node, consecutive submaps are linked by an inter-submap relative pose (with a
Sim(3) scale alignment), and detected loop closures add extra between-factors.
This module keeps that machinery verbatim but replaces the VGGT geometry frontend
(``run_predictions`` + ``pose_encoding_to_extri_intri``) with DepthAnything3.

The DA3 ``result`` dict (from FAstGO's motion_filter) carries exactly what the
graph needs:

    gt_color    : list of uint8 [H, W, 3]
    depth       : np.ndarray [N, H, W]  (metric)
    poses       : np.ndarray [N, 3, 4]  world-to-camera (DA3 extrinsics)
    intrinsics  : np.ndarray [N, 3, 3]
    conf        : np.ndarray [N, H, W]
    kf_indices  : list[int]
"""

import numpy as np
import torch
import cv2

from .geometry import unproject_depth_map_to_point_map, closed_form_inverse_se3
from .graph_se3 import PoseGraph
from .map import GraphMap
from .submap import Submap
from .h_solve import ransac_projective
from .geometric_loop_closure import PointCloudLoopClosure
from .loop_closure import ImageRetrieval


class DA3Solver:
    def __init__(
        self,
        init_conf_threshold=1.5,
        confidence_threshold_mode="absolute",
        alignment_conf_threshold=None,
        use_sim3=True,
        enable_loop_closure=False,
        loop_config=None,
    ):
        self.init_conf_threshold = init_conf_threshold
        self.confidence_threshold_mode = confidence_threshold_mode
        self.alignment_conf_threshold = alignment_conf_threshold
        self.use_sim3 = use_sim3
        self.map = GraphMap()
        self.graph = PoseGraph()
        self.current_working_submap = None

        self.first_edge = True
        self.prior_pcd = None
        self.prior_conf = None
        self.prior_static = None

        self.enable_loop_closure = enable_loop_closure
        self.loop_closure = None
        loop_config = loop_config or {}
        self.loop_detector = loop_config.get("detector", "overlap")
        self.loop_min_similarity = loop_config.get("min_similarity", 0.7)
        self.min_loop_submap_frames = loop_config.get("min_loop_submap_frames", 0)
        self.image_retrieval = None
        if self.enable_loop_closure:
            pointcloud_config = {
                key: value for key, value in loop_config.items()
                if key not in ("detector", "min_similarity", "min_loop_submap_frames")
            }
            self.loop_closure = PointCloudLoopClosure(**pointcloud_config)
            if self.loop_detector in ("megaloc", "sdf_megaloc"):
                self.image_retrieval = ImageRetrieval()

        print(
            "[DA3Solver] initialized "
            f"(factor graph, geometric loop closure={self.enable_loop_closure})"
        )

    # ------------------------------------------------------------------ #
    # DA3 frontend (replaces VGGT-SLAM's run_predictions)                #
    # ------------------------------------------------------------------ #
    def run_da3(self, result, max_loops=1, min_sim_thres=0.5):
        rgb_list = result["gt_color"]
        depth = np.asarray(result["depth"])
        extrinsics = np.asarray(result["poses"])
        intrinsics = np.asarray(result["intrinsics"])
        conf = result.get("conf")
        if conf is None:
            conf = np.ones_like(depth)
        conf = np.asarray(conf)
        kf_indices = result.get("kf_indices")
        static_masks = np.asarray(
            result.get("static_masks", np.ones_like(depth, dtype=bool)), dtype=bool
        )
        shared_overlap_mask = bool(result.get("shared_overlap_mask", False))

        N = len(rgb_list)
        H, W = depth.shape[1], depth.shape[2]

        # (N, 3, H, W) float in [0, 1], resized to the depth resolution.
        imgs = np.zeros((N, 3, H, W), dtype=np.float32)
        for i in range(N):
            rgb = np.asarray(rgb_list[i])
            if rgb.shape[0] != H or rgb.shape[1] != W:
                rgb = cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA)
            imgs[i] = rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        images = torch.from_numpy(imgs)  # (N, 3, H, W)

        new_pcd_num = self.map.get_largest_key() + 1
        new_submap = Submap(submap_id=new_pcd_num)
        new_submap.add_all_frames(images)
        if kf_indices is not None and len(kf_indices) == N:
            new_submap.frame_ids = [float(k) for k in kf_indices]
        else:
            new_submap.frame_ids = [float(i) for i in range(N)]
        new_submap.set_last_non_loop_frame_index(N - 1)

        megaloc_matches = []
        if self.enable_loop_closure and self.loop_detector in ("megaloc", "sdf_megaloc"):
            new_submap.set_all_retrieval_vectors(
                self.image_retrieval.get_all_submap_embeddings(new_submap)
            )
            if self.map.get_num_submaps() > 0:
                megaloc_matches = self.image_retrieval.find_loop_closures(
                    self.map,
                    new_submap,
                    min_sim_thres=self.loop_min_similarity,
                    max_loops=1,
                    min_submap_frames=self.min_loop_submap_frames,
                )

        self.current_working_submap = new_submap

        predictions = {
            "images": imgs,                # (N, 3, H, W) float [0,1]
            "depth": depth[..., None],     # (N, H, W, 1)
            "depth_conf": conf,            # (N, H, W)
            "static_masks": static_masks,  # (N, H, W), excludes dynamic pixels
            "extrinsic": extrinsics,       # (N, 3, 4) w2c
            "intrinsic": intrinsics,       # (N, 3, 3)
            "megaloc_matches": megaloc_matches,
            "shared_overlap_mask": shared_overlap_mask,
        }
        return predictions

    # ------------------------------------------------------------------ #
    # Graph construction (verbatim VGGT-SLAM add_points)                 #
    # ------------------------------------------------------------------ #
    def add_points(self, predictions):
        images = predictions["images"]
        extrinsics_cam = predictions["extrinsic"]
        intrinsics_cam = predictions["intrinsic"]

        depth_map = predictions["depth"]
        conf = predictions["depth_conf"]
        static_masks = predictions["static_masks"]
        shared_overlap_mask = bool(predictions.get("shared_overlap_mask", False))
        world_points = unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam)

        colors = (images.transpose(0, 2, 3, 1) * 255).astype(np.uint8)  # (N, H, W, 3)
        cam_from_world = closed_form_inverse_se3(extrinsics_cam)  # (N, 4, 4) c2w within submap

        new_pcd_num = self.current_working_submap.get_id()

        if self.first_edge:
            self.first_edge = False
            self.prior_pcd = world_points[-1, ...].reshape(-1, 3)
            self.prior_conf = conf[-1, ...].reshape(-1)
            self.prior_static = static_masks[-1, ...].reshape(-1)
            H_w_submap = np.eye(4)
            self.graph.add_homography(new_pcd_num, H_w_submap)
            self.graph.add_prior_factor(new_pcd_num, H_w_submap, self.graph.anchor_noise)
        else:
            prior_pcd_num = self.map.get_largest_key()
            prior_submap = self.map.get_submap(prior_pcd_num)
            current_pts = world_points[0, ...].reshape(-1, 3)

            if shared_overlap_mask:
                prior_frame_ids = prior_submap.get_frame_ids()
                current_frame_ids = self.current_working_submap.get_frame_ids()
                prior_last = prior_submap.get_last_non_loop_frame_index()
                if (
                    prior_frame_ids
                    and current_frame_ids
                    and prior_frame_ids[prior_last] == current_frame_ids[0]
                ):
                    # Both point maps represent the same shared image. Use its
                    # newly inferred motion mask on both sides of alignment.
                    self.prior_static = static_masks[0].reshape(-1)
                else:
                    raise RuntimeError(
                        "Overlap motion mask does not match the prior submap's "
                        "last frame"
                    )

            alignment_conf_threshold = (
                self.alignment_conf_threshold
                if self.alignment_conf_threshold is not None
                else prior_submap.get_conf_threshold()
            )
            good_mask = (
                (self.prior_conf > alignment_conf_threshold)
                & (conf[0, ...].reshape(-1) > alignment_conf_threshold)
                & self.prior_static
                & static_masks[0, ...].reshape(-1)
                & np.isfinite(self.prior_pcd).all(axis=1)
                & np.isfinite(current_pts).all(axis=1)
                & (np.linalg.norm(self.prior_pcd, axis=1) > 1e-6)
                & (np.linalg.norm(current_pts, axis=1) > 1e-6)
            )
            if good_mask.sum() < 100:  # too few overlapping points -> relax
                good_mask = (
                    self.prior_static
                    & static_masks[0, ...].reshape(-1)
                    & np.isfinite(self.prior_pcd).all(axis=1)
                    & np.isfinite(current_pts).all(axis=1)
                    & (np.linalg.norm(self.prior_pcd, axis=1) > 1e-6)
                    & (np.linalg.norm(current_pts, axis=1) > 1e-6)
                )
                print(f"[alignment] relaxed confidence threshold; "
                      f"static correspondences={int(good_mask.sum())}", flush=True)
            if good_mask.sum() < 3:
                if shared_overlap_mask:
                    raise RuntimeError(
                        "Overlap motion mask left too few static points for "
                        "adjacent-submap alignment"
                    )
                # Legacy runs without a motion mask keep the finite fallback.
                good_mask = (
                    np.isfinite(self.prior_pcd).all(axis=1)
                    & np.isfinite(current_pts).all(axis=1)
                    & (np.linalg.norm(self.prior_pcd, axis=1) > 1e-6)
                    & (np.linalg.norm(current_pts, axis=1) > 1e-6)
                )
                print(f"[alignment] no static overlap; using finite fallback "
                      f"correspondences={int(good_mask.sum())}", flush=True)
            if good_mask.sum() < 3:
                raise RuntimeError("Too few finite points to align adjacent submaps")

            if self.use_sim3:
                # Relative rigid transform between the prior submap's last frame and
                # the current submap's first frame, plus a scale factor to reconcile
                # the two metric-depth point clouds.
                prior_pose = prior_submap.poses[prior_submap.get_last_non_loop_frame_index()]
                R_temp = prior_pose[0:3, 0:3]
                t_temp = prior_pose[0:3, 3]

                T_temp = np.eye(4)
                T_temp[0:3, 0:3] = R_temp
                T_temp[0:3, 3] = t_temp
                T_temp = np.linalg.inv(T_temp)

                scale_factor = np.mean(
                    np.linalg.norm(
                        (T_temp[0:3, 0:3] @ self.prior_pcd[good_mask].T).T + T_temp[0:3, 3],
                        axis=1,
                    ) / np.linalg.norm(current_pts[good_mask], axis=1)
                )
                H_relative = np.eye(4)
                H_relative[0:3, 0:3] = R_temp
                H_relative[0:3, 3] = t_temp

                depth_map = depth_map * scale_factor
                world_points = world_points * scale_factor
                cam_from_world[:, 0:3, 3] = cam_from_world[:, 0:3, 3] * scale_factor
            else:
                H_relative = ransac_projective(current_pts[good_mask], self.prior_pcd[good_mask])

            H_w_submap = prior_submap.get_reference_homography() @ H_relative

            non_lc_frame = self.current_working_submap.get_last_non_loop_frame_index()
            self.prior_pcd = world_points[non_lc_frame, ...].reshape(-1, 3)
            self.prior_conf = conf[non_lc_frame, ...].reshape(-1)
            self.prior_static = static_masks[non_lc_frame, ...].reshape(-1)

            self.graph.add_homography(new_pcd_num, H_w_submap)
            self.graph.add_between_factor(
                prior_pcd_num, new_pcd_num, H_relative, self.graph.relative_noise
            )

        self.current_working_submap.set_reference_homography(H_w_submap)
        self.current_working_submap.add_all_poses(cam_from_world)
        self.current_working_submap.add_all_points(
            points=world_points,
            colors=colors,
            depths=depth_map,
            conf=conf,
            conf_threshold=(
                float(np.percentile(conf, self.init_conf_threshold))
                if self.confidence_threshold_mode == "percentile"
                else self.init_conf_threshold
            ),
            intrinsics=intrinsics_cam,
        )
        self.current_working_submap.set_conf_masks(conf)
        self.current_working_submap.set_static_masks(static_masks)

        self.map.add_submap(self.current_working_submap)

        if self.enable_loop_closure:
            if self.loop_detector == "megaloc":
                loops = []
                for match in predictions.get("megaloc_matches", []):
                    if (self.min_loop_submap_frames <= 0
                            or len(self.current_working_submap.get_frame_ids())
                            >= self.min_loop_submap_frames):
                        detected = self.map.get_submap(
                            int(match.detected_submap_id)
                        )
                        if (len(detected.get_frame_ids())
                                >= self.min_loop_submap_frames):
                            loops.extend(
                                self.loop_closure.detect_megaloc_match(
                                    self.map, self.current_working_submap, match
                                )
                            )
            elif self.loop_detector == "sdf_megaloc":
                loops = self.loop_closure.detect_overlap(
                    self.map,
                    self.current_working_submap,
                    frame_matcher=self.image_retrieval,
                    min_similarity=self.loop_min_similarity,
                    min_submap_frames=self.min_loop_submap_frames,
                )
            else:
                loops = self.loop_closure.detect_overlap(
                    self.map, self.current_working_submap,
                    min_submap_frames=self.min_loop_submap_frames,
                )
            for loop in loops:
                factor_index = self.graph.add_between_factor(
                    loop.detected_submap_id,
                    loop.query_submap_id,
                    loop.relative_pose,
                    self.graph.native_loop_noise(),
                )
                loop.native_factor_index = factor_index
                self.graph.increment_loop_closure()
                print(
                    f"[DA3Solver] added native loop factor "
                    f"{loop.detected_submap_id}<->{loop.query_submap_id} "
                    f"detector={loop.detector} overlap={loop.overlap:.3f} "
                    f"megaloc={loop.similarity if loop.similarity is not None else float('nan'):.3f} "
                    f"rmse={loop.rmse:.3f}"
                )

    # ------------------------------------------------------------------ #
    # Optimization (mirrors geogs-slam run.py)                           #
    # ------------------------------------------------------------------ #
    def optimize(self):
        self.graph.optimize()

    def update_submap_homographies(self):
        self.map.update_submap_homographies(self.graph)

    def finalize_loop_closures(
        self, scene_model=None, sdf_pair_output_dir=None,
        add_icp_to_pose_graph=True,
    ):
        if not self.enable_loop_closure:
            return
        if self.loop_detector == "megaloc":
            print(
                "[DA3Solver] keeping MegaLoc visual loop factors; "
                "skipping point-cloud overlap and ICP refinement"
            )
            return
        if not add_icp_to_pose_graph:
            print(
                "[DA3Solver] keeping native loop factors; "
                "ICP transforms are not inserted into the pose graph"
            )
            return
        pending_loops = list(self.loop_closure.pending_final_loops)
        self.loop_closure.save_sdf_loop_pairs(
            self.map, pending_loops, sdf_pair_output_dir, "before"
        )
        refined_loops = self.loop_closure.finalize(self.map)

        # Keep the native SDF/MegaLoc factor and add the accepted ICP factor
        # as a second measurement.  GTSAM fuses both constraints according to
        # their respective noise models; a failed ICP refinement leaves the
        # native factor untouched.
        for loop in refined_loops:
            self.graph.add_between_factor(
                loop.detected_submap_id,
                loop.query_submap_id,
                loop.relative_pose,
                self.graph.loop_noise,
            )
            self.graph.increment_loop_closure()
            print(
                f"[DA3Solver] added additional ICP factor "
                f"{loop.detected_submap_id}<->{loop.query_submap_id} "
                f"fitness={loop.fitness:.3f} rmse={loop.rmse:.3f}"
            )
        if refined_loops:
            old_submap_poses = {
                submap.get_id(): self.graph.get_homography(
                    submap.get_id()
                ).matrix().copy()
                for submap in self.map.ordered_submaps_by_key()
            }
            self.graph.optimize()
            self.update_submap_homographies()
            self.loop_closure.save_sdf_loop_pairs(
                self.map, refined_loops, sdf_pair_output_dir, "after"
            )
            if refined_loops and scene_model is not None:
                scene_model.adjust_for_loop_closure(old_submap_poses, self.graph)
