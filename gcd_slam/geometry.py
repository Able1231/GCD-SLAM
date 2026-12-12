"""Minimal geometry helpers ported from VGGT (vggt/utils/geometry.py).

Kept self-contained so the DA3-backed solver does not depend on the VGGT model
package. Only the functions the factor-graph solver needs are provided:

    unproject_depth_map_to_point_map(depth, extrinsics, intrinsics)
    closed_form_inverse_se3(se3)
"""

import numpy as np


def depth_to_cam_coords_points(depth_map, intrinsic):
    """Unproject a (H, W) depth map to camera coordinates (H, W, 3)."""
    H, W = depth_map.shape
    fu, fv = intrinsic[0, 0], intrinsic[1, 1]
    cu, cv = intrinsic[0, 2], intrinsic[1, 2]
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x_cam = (u - cu) * depth_map / fu
    y_cam = (v - cv) * depth_map / fv
    z_cam = depth_map
    return np.stack((x_cam, y_cam, z_cam), axis=-1).astype(np.float32)


def closed_form_inverse_se3(se3, R=None, T=None):
    """Closed-form inverse of a batch of (N, 3, 4) or (N, 4, 4) SE3 matrices.

    Input convention: world-to-camera (w2c); output: camera-to-world (c2w).
    """
    se3 = np.asarray(se3)
    if se3.ndim == 2:
        se3 = se3[None]
    if se3.shape[-2:] not in ((4, 4), (3, 4)):
        raise ValueError(f"se3 must be (N,3,4) or (N,4,4), got {se3.shape}")
    R = se3[:, :3, :3]
    T = se3[:, :3, 3:4]
    R_T = np.transpose(R, (0, 2, 1))
    top_right = -np.matmul(R_T, T)
    inv = np.tile(np.eye(4), (se3.shape[0], 1, 1))
    inv[:, :3, :3] = R_T
    inv[:, :3, 3:4] = top_right
    return inv


def depth_to_world_coords_points(depth_map, extrinsic, intrinsic, eps=1e-8):
    """Unproject a (H, W) depth map to world coordinates (H, W, 3)."""
    if depth_map is None:
        return None, None, None
    point_mask = depth_map > eps
    cam_coords = depth_to_cam_coords_points(depth_map, intrinsic)
    cam_to_world = closed_form_inverse_se3(extrinsic)[0]
    R = cam_to_world[:3, :3]
    t = cam_to_world[:3, 3]
    world_coords = np.dot(cam_coords, R.T) + t
    return world_coords, cam_coords, point_mask


def unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam):
    """Unproject a batch of depth maps to 3D world coordinates.

    Args:
        depth_map (np.ndarray): (S, H, W, 1) or (S, H, W) depth.
        extrinsics_cam (np.ndarray): (S, 3, 4) world-to-camera.
        intrinsics_cam (np.ndarray): (S, 3, 3).
    Returns:
        np.ndarray: (S, H, W, 3) world coordinates.
    """
    depth_map = np.asarray(depth_map)
    extrinsics_cam = np.asarray(extrinsics_cam)
    intrinsics_cam = np.asarray(intrinsics_cam)
    world_points_list = []
    for i in range(depth_map.shape[0]):
        cur, _, _ = depth_to_world_coords_points(
            depth_map[i].squeeze(-1), extrinsics_cam[i], intrinsics_cam[i]
        )
        world_points_list.append(cur)
    return np.stack(world_points_list, axis=0)
