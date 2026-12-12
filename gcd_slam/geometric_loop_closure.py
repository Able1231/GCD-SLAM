"""Submap overlap detection and final point-to-plane loop refinement."""

import time
from dataclasses import dataclass

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

try:
    import faiss
except ImportError:
    faiss = None


@dataclass
class GeometricLoop:
    query_submap_id: int
    detected_submap_id: int
    overlap: float
    fitness: float
    rmse: float
    relative_pose: np.ndarray
    query_frame: int
    detected_frame: int
    detector: str = "overlap"
    similarity: float | None = None
    native_factor_index: int | None = None


class PointCloudLoopClosure:
    def __init__(
        self,
        min_submap_gap=2,
        overlap_distance=0.4,
        min_overlap=0.3,
        sdf_voxel_size=0.02,
        sdf_truncation=0.05,
        sdf_depth_trunc=8.0,
        voxel_size=0.005,
        icp_coarse_distance=0.3,
        icp_fine_distance=0.03,
        min_icp_fitness=0.15,
        max_icp_rmse=0.15,
    ):
        self.min_submap_gap = min_submap_gap
        self.overlap_distance = overlap_distance
        self.min_overlap = min_overlap
        self.sdf_voxel_size = sdf_voxel_size
        self.sdf_truncation = sdf_truncation
        self.sdf_depth_trunc = sdf_depth_trunc
        self.voxel_size = voxel_size
        self.icp_coarse_distance = icp_coarse_distance
        self.icp_fine_distance = icp_fine_distance
        self.min_icp_fitness = min_icp_fitness
        self.max_icp_rmse = max_icp_rmse
        self.sdf_point_cache = {}
        self.sdf_color_cache = {}
        self.used_submaps = set()
        self.pending_final_loops = []
        self.faiss_resources = None
        self.faiss_index = None
        self.faiss_gpu = False
        self.overlap_backend_logged = False
        if faiss is None:
            print("[loop] FAISS unavailable; using CPU KDTree")
        else:
            try:
                if faiss.get_num_gpus() > 0:
                    self.faiss_resources = faiss.StandardGpuResources()
                    self.faiss_index = faiss.GpuIndexFlatL2(
                        self.faiss_resources, 3
                    )
                    self.faiss_gpu = True
                else:
                    self.faiss_index = faiss.IndexFlatL2(3)
            except Exception as exc:
                print(f"[loop] GPU FAISS unavailable; trying CPU FAISS: {exc}")
                try:
                    self.faiss_resources = None
                    self.faiss_index = faiss.IndexFlatL2(3)
                except Exception as cpu_exc:
                    self.faiss_index = None
                    print(f"[loop] CPU FAISS unavailable; using CPU KDTree: {cpu_exc}")

    def _sdf_points(self, submap):
        submap_id = submap.get_id()
        if submap_id in self.sdf_point_cache:
            return self.sdf_point_cache[submap_id]

        start_time = time.perf_counter()
        frame_count, height, width = submap.depths.shape[:3]
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width,
            height,
            float(submap.intrinsics[0, 0, 0]),
            float(submap.intrinsics[0, 1, 1]),
            float(submap.intrinsics[0, 0, 2]),
            float(submap.intrinsics[0, 1, 2]),
        )
        volume = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=self.sdf_voxel_size,
            sdf_trunc=self.sdf_truncation,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        for frame_index in range(frame_count):
            # Work on a private buffer: masking invalid pixels below must not
            # mutate the DA3 depth array shared with the Gaussian mapper.
            depth = np.array(
                np.asarray(submap.depths[frame_index]).squeeze(),
                dtype=np.float32,
                copy=True,
                order="C",
            )
            confidence = np.asarray(submap.conf_masks[frame_index])
            static_mask = (
                True if submap.static_masks is None
                else submap.static_masks[frame_index]
            )
            valid = (
                (confidence >= submap.get_conf_threshold())
                & static_mask
                & np.isfinite(depth)
                & (depth > 0.05)
                & (depth < self.sdf_depth_trunc)
            )
            depth[~valid] = 0.0
            color = np.ascontiguousarray(submap.colors[frame_index], dtype=np.uint8)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(color),
                o3d.geometry.Image(depth),
                depth_scale=1.0,
                depth_trunc=self.sdf_depth_trunc,
                convert_rgb_to_intensity=False,
            )
            volume.integrate(
                rgbd,
                intrinsic,
                np.linalg.inv(submap.poses[frame_index]),
            )

        cloud = volume.extract_point_cloud()
        if len(cloud.points):
            cloud = cloud.voxel_down_sample(self.voxel_size)
        points = np.asarray(cloud.points).copy()
        colors = np.asarray(cloud.colors).copy()
        if colors.shape != points.shape:
            colors = np.zeros_like(points)
        self.sdf_point_cache[submap_id] = points
        self.sdf_color_cache[submap_id] = colors
        print(
            f"[loop] submap={submap_id} SDF surface points={len(points)} "
            f"build_s={time.perf_counter() - start_time:.3f}"
        )
        return points

    def get_sdf_initial_points(self, submap, max_points=3000):
        """Return capped, colored TSDF surface samples in the world frame."""
        points = self._sdf_points(submap)
        colors = self.sdf_color_cache[submap.get_id()]
        if len(points) == 0:
            return np.empty((0, 3), np.float32), np.empty((0, 3), np.float32)
        if len(points) > max_points:
            indices = np.random.choice(len(points), max_points, replace=False)
            points = points[indices]
            colors = colors[indices]
        points_world = self._to_world(
            points, submap.get_reference_homography()
        )
        return points_world.astype(np.float32), np.clip(
            colors, 0.0, 1.0
        ).astype(np.float32)

    def save_sdf_loop_pairs(self, map_, loops, output_dir, stage):
        """Save each loop pair's SDF clouds in the current world coordinates."""
        import os

        if not output_dir:
            return
        os.makedirs(output_dir, exist_ok=True)
        for loop_index, loop in enumerate(loops):
            detected = map_.get_submap(loop.detected_submap_id)
            query = map_.get_submap(loop.query_submap_id)
            detected_points = self._sdf_points(detected)
            query_points = self._sdf_points(query)
            detected_world = self._to_world(
                detected_points, detected.get_reference_homography()
            )
            query_world = self._to_world(
                query_points, query.get_reference_homography()
            )

            # Distinct colors make the two members of each loop pair easy to
            # distinguish in a point-cloud viewer while keeping before/after
            # files directly comparable.
            points = np.concatenate((detected_world, query_world), axis=0)
            colors = np.concatenate((
                np.tile(np.array([[0.15, 0.55, 1.0]]), (len(detected_world), 1)),
                np.tile(np.array([[1.0, 0.45, 0.1]]), (len(query_world), 1)),
            ), axis=0)
            cloud = o3d.geometry.PointCloud()
            cloud.points = o3d.utility.Vector3dVector(points)
            cloud.colors = o3d.utility.Vector3dVector(colors)
            filename = (
                f"loop_{loop_index:02d}_submap_"
                f"{loop.detected_submap_id}_to_{loop.query_submap_id}_{stage}.ply"
            )
            path = os.path.join(output_dir, filename)
            o3d.io.write_point_cloud(path, cloud)
            print(
                f"[loop] saved {stage} SDF pair points: {path} "
                f"({len(detected_world)} + {len(query_world)})",
                flush=True,
            )

    @staticmethod
    def _to_world(points, pose):
        return (pose[:3, :3] @ points.T).T + pose[:3, 3]

    def _overlap(self, query_points_world, detected_points_world):
        if self.faiss_index is not None:
            try:
                query = np.ascontiguousarray(query_points_world, dtype=np.float32)
                detected = np.ascontiguousarray(
                    detected_points_world, dtype=np.float32
                )
                self.faiss_index.reset()
                self.faiss_index.add(detected)
                query_dist_sq, _ = self.faiss_index.search(query, 1)
                self.faiss_index.reset()
                self.faiss_index.add(query)
                detected_dist_sq, _ = self.faiss_index.search(detected, 1)
                if not self.overlap_backend_logged:
                    backend = "GPU FAISS" if self.faiss_gpu else "CPU FAISS"
                    print(f"[loop] overlap nearest-neighbor backend={backend}")
                    self.overlap_backend_logged = True
                query_ratio = float(
                    (query_dist_sq[:, 0] <= self.overlap_distance**2).mean()
                )
                detected_ratio = float(
                    (detected_dist_sq[:, 0] <= self.overlap_distance**2).mean()
                )
                return min(query_ratio, detected_ratio)
            except Exception as exc:
                print(f"[loop] FAISS search failed; using CPU KDTree: {exc}")
                self.faiss_index = None

        if not self.overlap_backend_logged:
            print("[loop] overlap nearest-neighbor backend=CPU KDTree")
            self.overlap_backend_logged = True
        query_tree = cKDTree(query_points_world)
        detected_tree = cKDTree(detected_points_world)
        q_dist, _ = detected_tree.query(
            query_points_world, k=1, distance_upper_bound=self.overlap_distance
        )
        d_dist, _ = query_tree.query(
            detected_points_world, k=1, distance_upper_bound=self.overlap_distance
        )
        return min(float(np.isfinite(q_dist).mean()), float(np.isfinite(d_dist).mean()))

    @staticmethod
    def _native_measurement(query_submap, detected_submap, query_frame=None,
                            detected_frame=None):
        query_poses = np.asarray(query_submap.poses)
        detected_poses = np.asarray(detected_submap.poses)
        if query_frame is None or detected_frame is None:
            query_world_poses = query_submap.get_reference_homography()[None] @ query_poses
            detected_world_poses = detected_submap.get_reference_homography()[None] @ detected_poses
            distances = np.linalg.norm(
                query_world_poses[:, None, :3, 3]
                - detected_world_poses[None, :, :3, 3],
                axis=-1,
            )
            query_frame, detected_frame = np.unravel_index(
                np.argmin(distances), distances.shape
            )
            camera_gap = float(distances[query_frame, detected_frame])
        else:
            query_frame = int(query_frame)
            detected_frame = int(detected_frame)
            q_pose = query_submap.get_reference_homography() @ query_poses[query_frame]
            d_pose = detected_submap.get_reference_homography() @ detected_poses[detected_frame]
            camera_gap = float(np.linalg.norm(q_pose[:3, 3] - d_pose[:3, 3]))
        relative = detected_poses[detected_frame] @ np.linalg.inv(query_poses[query_frame])
        return int(query_frame), int(detected_frame), relative, camera_gap

    def _candidate(self, map_, query_submap, detected_id, overlap,
                   query_frame=None, detected_frame=None, source="overlap",
                   similarity=None):
        query_id = query_submap.get_id()
        detected = map_.get_submap(detected_id)
        q_frame, d_frame, relative, camera_gap = self._native_measurement(
            query_submap, detected, query_frame, detected_frame
        )
        loop = GeometricLoop(
            query_submap_id=query_id,
            detected_submap_id=detected_id,
            overlap=float(overlap),
            fitness=float(overlap),
            rmse=0.1,
            relative_pose=np.asarray(relative),
            query_frame=q_frame,
            detected_frame=d_frame,
            detector=source,
            similarity=similarity,
        )
        self.pending_final_loops.append(loop)
        self.used_submaps.update((detected_id, query_id))
        refinement = (
            "point-cloud refinement disabled"
            if source == "MegaLoc"
            else "ICP deferred to final stage"
        )
        print(
            f"[loop] {source} native factor {detected_id}->{query_id} "
            f"overlap={overlap:.3f}"
            + (f" megaloc={similarity:.3f}" if similarity is not None else "")
            + f" camera_gap={camera_gap:.3f}; {refinement}"
        )
        return [loop]

    def detect_overlap(self, map_, query_submap, frame_matcher=None,
                       min_similarity=0.5, min_submap_frames=0):
        query_id = query_submap.get_id()
        if query_id in self.used_submaps:
            return []
        query_frame_count = len(query_submap.get_frame_ids())
        if min_submap_frames > 0 and query_frame_count < min_submap_frames:
            print(f"[loop] query_submap={query_id} skipped: short tail "
                  f"({query_frame_count} frames < {min_submap_frames})")
            return []
        query_points = self._sdf_points(query_submap)
        if len(query_points) < 100:
            print(f"[loop] submap={query_id} skipped: too few SDF points")
            return []
        query_world = self._to_world(
            query_points, query_submap.get_reference_homography()
        )
        checked = 0
        for detected in reversed(list(map_.ordered_submaps_by_key())):
            detected_id = detected.get_id()
            if query_id - detected_id < self.min_submap_gap:
                continue
            if detected_id in self.used_submaps:
                continue
            detected_frame_count = len(detected.get_frame_ids())
            if (min_submap_frames > 0
                    and detected_frame_count < min_submap_frames):
                continue
            detected_points = self._sdf_points(detected)
            if len(detected_points) < 100:
                continue
            detected_world = self._to_world(
                detected_points, detected.get_reference_homography()
            )
            started = time.perf_counter()
            overlap = self._overlap(query_world, detected_world)
            elapsed = time.perf_counter() - started
            checked += 1
            print(
                f"[loop] overlap query={query_id} candidate={detected_id} "
                f"rate={overlap:.6f} threshold={self.min_overlap:.3f} "
                f"compute_s={elapsed:.3f}"
            )
            if overlap < self.min_overlap:
                continue
            query_frame = detected_frame = similarity = None
            source = "overlap"
            if frame_matcher is not None:
                match = frame_matcher.find_best_frame_match(query_submap, detected)
                if match is None:
                    print(
                        f"[loop] SDF candidate={detected_id} accepted by overlap "
                        f"({overlap:.3f}) but MegaLoc returned no frame pair"
                    )
                    return []
                query_frame = match.query_submap_frame
                detected_frame = match.detected_submap_frame
                similarity = float(match.similarity_score)
                source = "SDF+MegaLoc"
            print(
                f"[loop] overlap checked={checked} query={query_id} "
                f"candidate={detected_id} overlap_s={elapsed:.3f}"
            )
            return self._candidate(
                map_, query_submap, detected_id, overlap,
                query_frame, detected_frame, source, similarity,
            )
        print(f"[loop] query_submap={query_id} checked={checked} accepted=0")
        return []

    def detect_megaloc_match(self, map_, query_submap, match):
        query_id = query_submap.get_id()
        detected_id = int(match.detected_submap_id)
        if (
            query_id in self.used_submaps
            or detected_id in self.used_submaps
            or query_id - detected_id < self.min_submap_gap
        ):
            return []
        return self._candidate(
            map_,
            query_submap,
            detected_id,
            float(match.similarity_score),
            int(match.query_submap_frame),
            int(match.detected_submap_frame),
            source="MegaLoc",
        )

    def refine_loop(self, map_, loop):
        query_submap = map_.get_submap(loop.query_submap_id)
        detected_submap = map_.get_submap(loop.detected_submap_id)
        query_local = self._sdf_points(query_submap)
        detected_local = self._sdf_points(detected_submap)
        query_pose = query_submap.get_reference_homography()
        detected_pose = detected_submap.get_reference_homography()
        query_world = self._to_world(query_local, query_pose)
        detected_world = self._to_world(detected_local, detected_pose)
        source = o3d.geometry.PointCloud()
        source.points = o3d.utility.Vector3dVector(query_world)
        target = o3d.geometry.PointCloud()
        target.points = o3d.utility.Vector3dVector(detected_world)
        query_camera_pose = query_pose @ query_submap.poses[loop.query_frame]
        detected_camera_pose = detected_pose @ detected_submap.poses[loop.detected_frame]
        normal_search = o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=50)
        source.estimate_normals(normal_search)
        source.orient_normals_towards_camera_location(query_camera_pose[:3, 3])
        target.estimate_normals(normal_search)
        target.orient_normals_towards_camera_location(detected_camera_pose[:3, 3])
        coarse = o3d.pipelines.registration.registration_icp(
            source, target, self.icp_coarse_distance, np.eye(4),
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        )
        fine = o3d.pipelines.registration.registration_icp(
            source, target, self.icp_fine_distance, coarse.transformation,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        )
        relative = np.linalg.inv(detected_pose) @ np.asarray(fine.transformation) @ query_pose
        print(
            f"[loop-final] ICP {loop.detected_submap_id}->{loop.query_submap_id} "
            f"fitness={fine.fitness:.3f} rmse={fine.inlier_rmse:.3f}"
        )
        if (
            fine.fitness < self.min_icp_fitness
            or not np.isfinite(fine.inlier_rmse)
            or fine.inlier_rmse > self.max_icp_rmse
        ):
            print("[loop-final] reject ICP-refined factor")
            return None
        return GeometricLoop(
            query_submap_id=loop.query_submap_id,
            detected_submap_id=loop.detected_submap_id,
            overlap=loop.overlap,
            fitness=float(fine.fitness),
            rmse=float(fine.inlier_rmse),
            relative_pose=relative,
            query_frame=loop.query_frame,
            detected_frame=loop.detected_frame,
            detector=loop.detector,
            similarity=loop.similarity,
        )

    def finalize(self, map_):
        refined = []
        for loop in self.pending_final_loops:
            result = self.refine_loop(map_, loop)
            if result is not None:
                refined.append(result)
        return refined
