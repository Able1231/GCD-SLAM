"""RAM/SAM3 semantic regions fused with DytanVO motion scores."""
from __future__ import annotations

import os
import sys
import importlib
from pathlib import Path

_model_deps = str(Path(__file__).resolve().parents[1] / "thirdparty" / "pydeps")
if os.path.isdir(_model_deps) and _model_deps not in sys.path:
    sys.path.insert(0, _model_deps)

import cv2
import numpy as np
import torch
from PIL import Image


def compute_dynamic_class_mask(color_masks: np.ndarray,
                               dynamic_mask: np.ndarray,
                               threshold: float = 0.50) -> np.ndarray:
    """Mark semantic color classes dynamic by their binary motion-pixel ratio."""
    colors = np.asarray(color_masks)
    if colors.ndim != 3 or colors.shape[2] != 3:
        raise ValueError("color_masks must have shape (H, W, 3)")
    moving = np.asarray(dynamic_mask).squeeze().astype(bool)
    if moving.shape != colors.shape[:2]:
        moving = cv2.resize(moving.astype(np.uint8),
                            (colors.shape[1], colors.shape[0]),
                            interpolation=cv2.INTER_NEAREST).astype(bool)

    output = np.zeros(colors.shape[:2], dtype=bool)
    flat_colors = colors.reshape(-1, 3).astype(np.uint32)
    flat_moving = moving.reshape(-1)
    color_codes = ((flat_colors[:, 0] << 16) |
                   (flat_colors[:, 1] << 8) | flat_colors[:, 2])
    classes, inverse = np.unique(color_codes, return_inverse=True)
    class_sizes = np.bincount(inverse)
    dynamic_sizes = np.bincount(inverse, weights=flat_moving.astype(np.uint8))
    dynamic_classes = (classes != 0) & (dynamic_sizes / class_sizes > threshold)
    output.reshape(-1)[:] = dynamic_classes[inverse]
    return output


def _instance_color(instance_id: int) -> np.ndarray:
    """Encode each 24-bit instance id as a unique, visible BGR color."""
    color = [0, 0, 0]
    for bit in range(8):
        color[2] |= ((instance_id >> (3 * bit)) & 1) << (7 - bit)
        color[1] |= ((instance_id >> (3 * bit + 1)) & 1) << (7 - bit)
        color[0] |= ((instance_id >> (3 * bit + 2)) & 1) << (7 - bit)
    return np.asarray(color, dtype=np.uint8)


def _labeled_regions(regions):
    counts = {}
    for instance_id, (tag, mask, score) in enumerate(regions, start=1):
        counts[tag] = counts.get(tag, 0) + 1
        yield instance_id, f"{tag}#{counts[tag]}", mask, score


def mask_nms(regions, iou_threshold: float = 0.7):
    """Suppress near-duplicate SAM masks across text prompts using mask IoU."""
    if len(regions) < 2:
        return list(regions)

    h, w = regions[0][1].shape
    nms_w, nms_h = min(w, 320), min(h, 180)
    reduced_masks = []
    for _, mask, _ in regions:
        reduced = cv2.resize(
            np.asarray(mask, dtype=np.uint8), (nms_w, nms_h),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)
        reduced_masks.append(reduced)
    areas = np.asarray([mask.sum() for mask in reduced_masks], dtype=np.float32)
    scores = np.asarray([
        float(score) if np.isfinite(score) else 0.0
        for _, _, score in regions
    ], dtype=np.float32)
    order = np.argsort(-scores, kind="stable")
    kept = []
    for candidate in order:
        if kept:
            candidate_mask = reduced_masks[candidate]
            kept_masks = np.stack([reduced_masks[index] for index in kept])
            intersections = np.count_nonzero(
                kept_masks & candidate_mask[None, ...], axis=(1, 2)
            ).astype(np.float32)
            unions = areas[kept] + areas[candidate] - intersections
            ious = intersections / np.maximum(unions, 1.0)
            if np.any(ious > iou_threshold):
                continue
        kept.append(int(candidate))
    kept_set = set(kept)
    return [region for index, region in enumerate(regions) if index in kept_set]


def build_dynamic_tag_memory(frame_region_scores, min_frames: int = 2):
    """Remember the top dynamic category, counting each category once per frame."""
    frame_ids_by_tag = {}
    dynamic_hits = {}
    for frame_id, region_scores in frame_region_scores:
        dynamic_tags_in_frame = set()
        for region in region_scores:
            tag = str(region.get("category", "")).strip().casefold()
            if not region.get("dynamic") or not tag:
                continue
            dynamic_tags_in_frame.add(tag)
        for tag in dynamic_tags_in_frame:
            frame_ids_by_tag.setdefault(tag, set()).add(frame_id)
            dynamic_hits[tag] = dynamic_hits.get(tag, 0) + 1

    eligible_tags = [
        tag for tag, frame_ids in frame_ids_by_tag.items()
        if len(frame_ids) >= min_frames
    ]
    if not eligible_tags:
        return {}

    best_tag = max(
        eligible_tags,
        key=lambda tag: (dynamic_hits[tag], len(frame_ids_by_tag[tag])),
    )
    return {best_tag: len(frame_ids_by_tag[best_tag])}


def apply_dynamic_tag_memory(dynamic_mask, region_masks, remembered_tags):
    """Extend dynamic masks with detections of remembered categories."""
    output = np.asarray(dynamic_mask, dtype=bool).copy()
    for tag, mask in region_masks:
        if tag.casefold() in remembered_tags:
            output |= np.asarray(mask, dtype=bool)
    return output


class SemanticMotionPipeline:
    def __init__(
        self,
        ram_repo: str,
        ram_checkpoint: str,
        sam3_checkpoint: str,
        sam3_repo: str,
        dytan_repo: str,
        dytan_seg_checkpoint: str = "segnet-kitti.pth",
        min_tag_chars: int = 2,
        max_tags: int = 32,
        detection_threshold: float = 0.35,
        device: str = "cuda",
        enable_motion: bool = True,
        enable_semantic: bool = True,
        reprojection_weight: float = 0.125,
        angle_weight: float = 0.375,
        sam3_mask_nms_iou_threshold: float = 0.7,
    ):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise RuntimeError("RAM/SAM3/DytanVO inference requires CUDA")

        ram_repo = str(Path(ram_repo).resolve())
        sam3_repo = str(Path(sam3_repo).resolve())
        dytan_repo = str(Path(dytan_repo).resolve())
        required_repos = (ram_repo, sam3_repo, dytan_repo) if enable_semantic else (dytan_repo,)
        for path in required_repos:
            if not os.path.isdir(path):
                raise FileNotFoundError(f"Model source directory not found: {path}")
        if enable_semantic and not os.path.isfile(ram_checkpoint):
            raise FileNotFoundError(f"RAM checkpoint not found: {ram_checkpoint}")
        if enable_semantic and not os.path.isfile(sam3_checkpoint):
            raise FileNotFoundError(f"SAM3 checkpoint not found: {sam3_checkpoint}")

        if enable_semantic:
            sys.path.insert(0, ram_repo)
            from ram import get_transform, inference_ram
            from ram.models import ram_plus

            self.ram_model = ram_plus(
                pretrained=ram_checkpoint,
                image_size=384,
                vit="swin_l",
            ).eval().to(self.device)
            self.ram_transform = get_transform(image_size=384)
            self.ram_inference = inference_ram
            self.min_tag_chars = min_tag_chars
            self.max_tags = max_tags

            sys.path.insert(0, sam3_repo)
            from sam3 import build_sam3_image_model
            from sam3.eval.postprocessors import PostProcessImage
            from sam3.model.utils.misc import copy_data_to_device
            from sam3.train.data.collator import collate_fn_api
            from sam3.train.data.sam3_image_dataset import (
                Datapoint,
                FindQueryLoaded,
                Image as SAMImage,
                InferenceMetadata,
            )
            from sam3.train.transforms.basic_for_api import (
                ComposeAPI,
                NormalizeAPI,
                RandomResizeAPI,
                ToTensorAPI,
            )

            self.sam3_model = build_sam3_image_model(
                bpe_path=os.path.join(Path(sam3_checkpoint).parent,
                                      "bpe_simple_vocab_16e6.txt.gz"),
                checkpoint_path=sam3_checkpoint,
            ).eval().to(self.device)
            self.sam3_transform = ComposeAPI(transforms=[
                RandomResizeAPI(sizes=1008, max_size=1008, square=True,
                                consistent_transform=False),
                ToTensorAPI(),
                NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
            self.sam3_postprocess = PostProcessImage(
                max_dets_per_img=-1,
                iou_type="segm",
                use_original_sizes_box=True,
                use_original_sizes_mask=True,
                convert_mask_to_rle=False,
                detection_threshold=detection_threshold,
                to_cpu=False,
            )
            self.sam3_collate = collate_fn_api
            self.copy_to_device = copy_data_to_device
            self.SAMImage = SAMImage
            self.Datapoint = Datapoint
            self.FindQueryLoaded = FindQueryLoaded
            self.InferenceMetadata = InferenceMetadata
        self.detection_threshold = detection_threshold
        self.sam3_mask_nms_iou_threshold = float(sam3_mask_nms_iou_threshold)

        self.dytan_model = None
        self.run_dytan_vo = None
        if enable_motion:
            fastgo_root = str(Path(dytan_repo).resolve().parents[1])
            sys.path.insert(0, fastgo_root)
            import kornia
            if not hasattr(kornia, "angle_axis_to_rotation_matrix"):
                kornia.angle_axis_to_rotation_matrix = (
                    kornia.geometry.conversions.angle_axis_to_rotation_matrix
                )
            dytan_package = "thirdparty.DytanVO_main"
            DytanVO = importlib.import_module(f"{dytan_package}.DytanVO").DytanVO
            self.run_dytan_vo = importlib.import_module(
                f"{dytan_package}.run_seg"
            ).run_dytan_vo

            self.dytan_model = DytanVO(
                flow_model_name="flownet.pkl",
                vo_model_name=None,
                pose_model_name="posenet.pkl",
                seg_model_name=dytan_seg_checkpoint,
                image_height=448,
                image_width=640,
                is_kitti=False,
                motion_only=True,
            )
            self.dytan_model.segnet.module.reprojection_weight = float(reprojection_weight)
            self.dytan_model.segnet.module.angle_weight = float(angle_weight)
        self.counter = 0

    @torch.inference_mode()
    def _ram_tags(self, image_bgr: np.ndarray) -> list[str]:
        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        tensor = self.ram_transform(image).unsqueeze(0).to(self.device)
        tags, _ = self.ram_inference(tensor, self.ram_model)
        tag_string = tags if isinstance(tags, str) else tags[0]
        candidates = [tag.strip().lower() for tag in tag_string.split("|")]
        tags = []
        for tag in candidates:
            if len(tag) >= self.min_tag_chars and tag not in tags:
                tags.append(tag)
            if len(tags) >= self.max_tags:
                break
        return tags

    @torch.inference_mode()
    def collect_shared_tags(self, images_bgr: list[np.ndarray]):
        """Build one frequency-ranked RAM tag library for a submap."""
        frame_tags = [self._ram_tags(image) for image in images_bgr]
        counts = {}
        first_seen = {}
        for tags in frame_tags:
            for tag in tags:
                counts[tag] = counts.get(tag, 0) + 1
                first_seen.setdefault(tag, len(first_seen))
        shared_tags = sorted(
            counts,
            key=lambda tag: (-counts[tag], first_seen[tag]),
        )[:self.max_tags]
        return shared_tags, frame_tags

    @torch.inference_mode()
    def _sam3_regions(self, image_bgr: np.ndarray, tags: list[str]):
        h, w = image_bgr.shape[:2]
        if not tags:
            return []
        image = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        datapoint = self.Datapoint(find_queries=[], images=[])
        datapoint.images = [self.SAMImage(data=image, objects=[], size=[h, w])]
        query_ids = []
        self.counter += 1
        for query_order, tag in enumerate(tags):
            query_id = self.counter * 1000 + query_order
            datapoint.find_queries.append(self.FindQueryLoaded(
                query_text=tag,
                image_id=0,
                object_ids_output=[],
                is_exhaustive=True,
                query_processing_order=0,
                inference_metadata=self.InferenceMetadata(
                    coco_image_id=query_id,
                    original_image_id=query_id,
                    original_category_id=query_order + 1,
                    original_size=[w, h],
                    object_id=0,
                    frame_index=0,
                ),
            ))
            query_ids.append(query_id)
        transformed = self.sam3_transform(datapoint)
        batch = self.sam3_collate([transformed], dict_key="dummy")["dummy"]
        batch = self.copy_to_device(batch, self.device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.sam3_model(batch)
        results = self.sam3_postprocess.process_results(output, batch.find_metadatas)
        regions = []
        for tag, query_id in zip(tags, query_ids):
            result = results.get(query_id)
            if not result or result.get("masks") is None:
                continue
            masks = result["masks"]
            scores = result.get("scores")
            if torch.is_tensor(masks):
                masks = masks.float().detach().cpu().numpy()
            if torch.is_tensor(scores):
                scores = scores.float().detach().cpu().numpy()
            for j, mask in enumerate(np.asarray(masks)):
                mask = np.squeeze(mask) > 0.5
                if mask.shape != (h, w):
                    mask = cv2.resize(mask.astype(np.uint8), (w, h),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                if mask.any():
                    score = float(scores[j]) if scores is not None and j < len(scores) else 1.0
                    regions.append((tag, mask, score))
        return mask_nms(regions, self.sam3_mask_nms_iou_threshold)

    @torch.inference_mode()
    def segment_semantic(self, image_bgr: np.ndarray):
        """Return the union of RAM-prompted SAM3 regions and their tags."""
        semantic, probability, tags, regions = self._segment_semantic_maps(image_bgr)
        return semantic, tags, len(regions)

    @torch.inference_mode()
    def segment_semantic_with_probability(self, image_bgr: np.ndarray):
        """Return SAM3 semantic union plus a per-pixel detector confidence map.

        The probability map is based on SAM3 region scores, not DytanVO motion
        probability (DAVIS evaluation has no camera poses for DytanVO).
        """
        semantic, probability, tags, regions = self._segment_semantic_maps(image_bgr)
        return semantic, probability, tags, len(regions)

    @torch.inference_mode()
    def segment_semantic_color(self, image_bgr: np.ndarray):
        """Return a categorical visualization with one label per detected instance."""
        tags = self._ram_tags(image_bgr)
        regions = self._sam3_regions(image_bgr, tags)
        colors = np.zeros((*image_bgr.shape[:2], 3), dtype=np.uint8)
        instance_labels = []
        for instance_id, label, mask, _ in _labeled_regions(regions):
            color = _instance_color(instance_id)
            colors[mask] = color
            instance_labels.append(label)
        return colors, instance_labels, len(regions)

    @torch.inference_mode()
    def infer_motion_mask(self, image_bgr: np.ndarray,
                                 neighbor_bgr: np.ndarray,
                                 intrinsics: tuple[float, float, float, float],
                                 current_c2w: np.ndarray,
                                 neighbor_c2w: np.ndarray,
                                 motion_cache_keys=None,
                                 depth_prior: np.ndarray | torch.Tensor | None = None):
        """Run DytanVO and return its predicted binary motion mask and probability."""
        if self.dytan_model is None:
            raise RuntimeError("DytanVO motion inference is disabled")
        _, _, seg_mask, motion = self.run_dytan_vo(
            self.dytan_model,
            image_bgr,
            neighbor_bgr,
            T1=current_c2w,
            T2=neighbor_c2w,
            intrinsics=intrinsics,
            seg_thresh=0.70,
            iter_num=1,
            motion_only=True,
            motion_cache_keys=motion_cache_keys,
            depth_prior=depth_prior,
        )
        if hasattr(motion, "detach"):
            motion = motion.detach().cpu().numpy()
        motion = np.squeeze(np.asarray(motion, dtype=np.float32))
        motion = cv2.resize(motion, (image_bgr.shape[1], image_bgr.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
        motion = np.clip(np.nan_to_num(motion, nan=0.0, posinf=1.0, neginf=0.0),
                         0.0, 1.0)
        if hasattr(seg_mask, "detach"):
            seg_mask = seg_mask.detach().cpu().numpy()
        seg_mask = np.squeeze(np.asarray(seg_mask))
        if seg_mask.shape != image_bgr.shape[:2]:
            seg_mask = cv2.resize(
                seg_mask.astype(np.uint8),
                (image_bgr.shape[1], image_bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        return seg_mask.astype(bool), motion

    @torch.inference_mode()
    def infer_with_motion_mask(self, image_bgr: np.ndarray,
                               motion_mask: np.ndarray,
                               motion_probability: np.ndarray | None = None,
                               query_tags: list[str] | None = None,
                               aggregation_percent: float = 70.0):
        """Fuse DytanVO's binary mask with semantic regions using a pixel ratio."""
        moving = np.squeeze(np.asarray(motion_mask)).astype(bool)
        if moving.shape != image_bgr.shape[:2]:
            moving = cv2.resize(
                moving.astype(np.uint8),
                (image_bgr.shape[1], image_bgr.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)
        if motion_probability is None:
            motion = moving.astype(np.float32)
        else:
            motion = np.squeeze(np.asarray(motion_probability, dtype=np.float32))
            if motion.shape != image_bgr.shape[:2]:
                motion = cv2.resize(
                    motion, (image_bgr.shape[1], image_bgr.shape[0]),
                    interpolation=cv2.INTER_LINEAR,
                )
            motion = np.clip(np.nan_to_num(motion, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        tags = self._ram_tags(image_bgr) if query_tags is None else query_tags
        regions = self._sam3_regions(image_bgr, tags)
        semantic = np.zeros(moving.shape, dtype=bool)
        instance_id_map = np.zeros(moving.shape, dtype=np.uint16)
        labeled_regions = list(_labeled_regions(regions))
        for instance_id, _, mask, _ in labeled_regions:
            semantic |= mask
            instance_id_map[mask] = instance_id

        aggregation_threshold = float(np.clip(aggregation_percent, 0.0, 100.0)) / 100.0
        # Classify each SAM region independently, then union dynamic regions.
        # A single per-pixel instance-id image loses pixels where overlapping
        # regions overwrite one another (for example, a static room mask over a
        # dynamic person mask).
        dynamic = np.zeros(moving.shape, dtype=bool)
        region_scores = []
        region_masks = []
        for instance_id, label, mask, detector_score in labeled_regions:
            dynamic_pixel_ratio = float(moving[mask].mean())
            region_dynamic = dynamic_pixel_ratio > aggregation_threshold
            if region_dynamic:
                dynamic |= mask
            region_scores.append({
                "tag": label,
                "category": label.rsplit("#", 1)[0].casefold(),
                "instance_id": instance_id,
                "motion_probability": float(motion[mask].mean()),
                "dynamic_pixel_ratio": dynamic_pixel_ratio,
                "sam3_score": detector_score,
                "dynamic": region_dynamic,
            })
            region_masks.append((label.rsplit("#", 1)[0].casefold(), mask))
        return (dynamic, motion, semantic, tags, region_scores, region_masks,
                instance_id_map)

    @torch.inference_mode()
    def infer_with_motion_probability(self, image_bgr: np.ndarray,
                                      motion_probability: np.ndarray,
                                      probability_threshold: float = 0.50,
                                      query_tags: list[str] | None = None,
                                      aggregation_percent: float = 70.0):
        """Fuse motion with SAM3 regions queried from shared or frame tags."""
        motion = np.squeeze(np.asarray(motion_probability, dtype=np.float32))
        if motion.shape != image_bgr.shape[:2]:
            motion = cv2.resize(
                motion, (image_bgr.shape[1], image_bgr.shape[0]),
                interpolation=cv2.INTER_LINEAR,
            )
        motion = np.clip(np.nan_to_num(motion, nan=0.0, posinf=1.0, neginf=0.0),
                         0.0, 1.0)
        tags = self._ram_tags(image_bgr) if query_tags is None else query_tags
        regions = self._sam3_regions(image_bgr, tags)
        semantic = np.zeros(motion.shape, dtype=bool)
        instance_id_map = np.zeros(motion.shape, dtype=np.uint16)
        labeled_regions = list(_labeled_regions(regions))
        for instance_id, _, mask, _ in labeled_regions:
            semantic |= mask
            instance_id_map[mask] = instance_id

        aggregation_threshold = float(np.clip(aggregation_percent, 0.0, 100.0)) / 100.0
        moving = motion >= probability_threshold
        dynamic = np.zeros(motion.shape, dtype=bool)
        region_scores = []
        for instance_id, label, mask, detector_score in labeled_regions:
            dynamic_pixel_ratio = float(
                moving[mask].mean()
            )
            region_dynamic = dynamic_pixel_ratio > aggregation_threshold
            if region_dynamic:
                dynamic |= mask
            region_scores.append({
                "tag": label,
                "category": label.rsplit("#", 1)[0].casefold(),
                "instance_id": instance_id,
                "motion_probability": float(motion[mask].mean()),
                "dynamic_pixel_ratio": dynamic_pixel_ratio,
                "sam3_score": detector_score,
                "dynamic": region_dynamic,
            })
        region_masks = [
            (label.rsplit("#", 1)[0].casefold(), mask)
            for _, label, mask, _ in labeled_regions
        ]
        return (dynamic, motion, semantic, tags, region_scores, region_masks,
                instance_id_map)

    def _segment_semantic_maps(self, image_bgr: np.ndarray):
        """Build semantic union and max region-score map in one SAM3 pass."""
        tags = self._ram_tags(image_bgr)
        regions = self._sam3_regions(image_bgr, tags)
        semantic = np.zeros(image_bgr.shape[:2], dtype=bool)
        probability = np.zeros(image_bgr.shape[:2], dtype=np.float32)
        for _, mask, detector_score in regions:
            semantic |= mask
            probability[mask] = np.maximum(probability[mask],
                                            float(np.clip(detector_score, 0.0, 1.0)))
        return semantic, probability, tags, regions

    @torch.inference_mode()
    def infer(self, image_bgr: np.ndarray, neighbor_bgr: np.ndarray,
              intrinsics: tuple[float, float, float, float],
              current_c2w: np.ndarray,
              neighbor_c2w: np.ndarray,
              depth_prior: np.ndarray | torch.Tensor | None = None):
        """Return dynamic mask, motion map, tags, and per-region motion scores."""
        if self.dytan_model is None:
            raise RuntimeError("DytanVO motion inference is disabled")
        tags = self._ram_tags(image_bgr)
        regions = self._sam3_regions(image_bgr, tags)
        _, _, seg_mask, motion = self.run_dytan_vo(
            self.dytan_model,
            image_bgr,
            neighbor_bgr,
            T1=current_c2w,
            T2=neighbor_c2w,
            intrinsics=intrinsics,
            seg_thresh=0.5,
            iter_num=1,
            motion_only=True,
            depth_prior=depth_prior,
        )
        if hasattr(motion, "detach"):
            motion = motion.detach().cpu().numpy()
        motion = np.squeeze(np.asarray(motion, dtype=np.float32))
        motion = cv2.resize(motion, (image_bgr.shape[1], image_bgr.shape[0]),
                            interpolation=cv2.INTER_LINEAR)
        motion = np.nan_to_num(motion, nan=0.0, posinf=1.0, neginf=0.0)
        motion = np.clip(motion, 0.0, 1.0)
        if hasattr(seg_mask, "detach"):
            seg_mask = seg_mask.detach().cpu().numpy()
        seg_mask = np.squeeze(np.asarray(seg_mask, dtype=np.float32)) > 0.5
        if seg_mask.shape != motion.shape:
            seg_mask = cv2.resize(seg_mask.astype(np.uint8),
                                  (motion.shape[1], motion.shape[0]),
                                  interpolation=cv2.INTER_NEAREST).astype(bool)
        semantic = np.zeros(motion.shape, dtype=bool)
        scores = []
        colors = np.zeros((*motion.shape, 3), dtype=np.uint8)
        labeled_regions = list(_labeled_regions(regions))
        for instance_id, _, mask, _ in labeled_regions:
            semantic |= mask
            colors[mask] = _instance_color(instance_id)
        dynamic = compute_dynamic_class_mask(colors, seg_mask, threshold=0.50)
        for instance_id, label, mask, detector_score in labeled_regions:
            probability = float(motion[mask].mean())
            region_dynamic = bool(np.any(dynamic & mask))
            scores.append({"tag": label, "instance_id": instance_id,
                           "motion_probability": probability,
                           "dynamic_pixel_ratio": float(seg_mask[mask].mean()),
                           "sam3_score": detector_score,
                           "dynamic": region_dynamic})
        return dynamic, motion, semantic, tags, scores
