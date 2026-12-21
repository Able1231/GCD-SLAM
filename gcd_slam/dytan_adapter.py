import cv2
import torch
import numpy as np
from thirdparty.DytanVO_main.Datasets.utils import make_intrinsics_layer, ToTensor, Compose, CropCenter, DownscaleFlow
import time

def run_dytan_vo(
    vo,
    img1,
    img2,
    T1=None,
    T2=None,
    intrinsics=(0.0, 0.0, 0.0, 0.0),  # fx, fy, cx, cy
    image_height=448,
    image_width=640,
    seg_thresh=0.75,
    iter_num=1,
    motion_only=False,
    motion_cache_keys=None,
    depth_prior=None,
):
    """
    Run DytanVO on a pair of images.

    Args:
        vo: Initialized DytanVO model
        img1, img2: Input images (BGR, np.ndarray, HxWx3)
        T1, T2: Optional initial poses (reserved, not mandatory)
        intrinsics: (fx, fy, cx, cy)
        image_height, image_width: Network input resolution
        seg_thresh: Segmentation threshold
        iter_num: Iterations for pose refinement

    Returns:
        pose: Estimated relative pose
        flow: Optical flow
        seg_mask: Dynamic segmentation mask
        pb: Probability map
    """

    fx, fy, cx, cy = intrinsics
    bl = 0.1  # dummy baseline for monocular setup

    # ---------- resize ----------
    img1 = cv2.resize(img1, (image_width, image_height), interpolation=cv2.INTER_CUBIC)
    img2 = cv2.resize(img2, (image_width, image_height), interpolation=cv2.INTER_CUBIC)

    # ---------- intrinsics layer ----------
    intrinsics_layer = make_intrinsics_layer(
        image_width, image_height, fx, fy, cx, cy
    )

    if motion_only:
        sample = {
            "img1_raw": torch.from_numpy(img1).unsqueeze(0).float(),
            "img2_raw": torch.from_numpy(img2).unsqueeze(0).float(),
        }
    else:
        transform = Compose([
            CropCenter((image_height, image_width)),
            DownscaleFlow(),
            ToTensor()
        ])
        sample = {"img1": img1, "img2": img2, "intrinsic": intrinsics_layer}
        transform(sample)
        sample["img1"] = sample["img1"].unsqueeze(0).float() / 255.
        sample["img2"] = sample["img2"].unsqueeze(0).float() / 255.
        sample["intrinsic"] = sample["intrinsic"].unsqueeze(0).float()
        sample['img1_raw'] = torch.from_numpy(img1).unsqueeze(0).float()
        sample['img2_raw'] = torch.from_numpy(img2).unsqueeze(0).float()

    if depth_prior is not None:
        if torch.is_tensor(depth_prior):
            depth_prior = depth_prior.detach().float().cpu().numpy()
        depth_prior = np.squeeze(np.asarray(depth_prior, dtype=np.float32))
        if depth_prior.ndim != 2:
            raise ValueError(f"DA3 depth prior must be HxW, got {depth_prior.shape}")
        valid = np.isfinite(depth_prior) & (depth_prior > 1e-4)
        if not valid.any():
            raise ValueError("DA3 depth prior contains no finite positive values")
        median_depth = float(np.median(depth_prior[valid]))
        depth_prior = np.nan_to_num(
            depth_prior, nan=median_depth, posinf=median_depth, neginf=median_depth
        )
        depth_prior[depth_prior <= 1e-4] = median_depth
        depth_prior = cv2.resize(
            depth_prior, (image_width, image_height), interpolation=cv2.INTER_LINEAR
        ).astype(np.float32)
        sample["depth_prior"] = torch.from_numpy(depth_prior).unsqueeze(0).unsqueeze(0)
    else:
        sample["depth_prior"] = None

    # ---------- run model ----------
    start_time = time.time()
    pose, flow, seg_mask, pb = vo.test_batch(
        sample,
        T1,
        T2,
        [fx, cx, cy, bl],
        seg_thresh=seg_thresh,
        iter_num=iter_num,
        motion_only=motion_only,
        cache_keys=motion_cache_keys,
    )
    end_time = time.time()

    return pose, flow, seg_mask, pb
