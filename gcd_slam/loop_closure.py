import torch
import numpy as np
from torchvision import transforms
from PIL import Image
import heapq
from typing import NamedTuple
import torchvision.transforms as T

# from salad.eval import load_model  # vggt_gs_recon/vggt_slam
# from vggt_slam.salad.eval import load_model  # vggt_gs_recon
from .MegaLoc.megaloc_model import MegaLocModel
from .model_paths import MEGALOC_CHECKPOINT

from .map import GraphMap
from .submap import Submap

device = 'cuda'

tensor_transform = T.ToPILImage()
denormalize = T.Normalize(mean=[-1, -1, -1], std=[2, 2, 2])


def input_transform(image_size=None):
    MEAN = [0.485, 0.456, 0.406]
    STD = [0.229, 0.224, 0.225]
    transform_list = [T.ToTensor(), T.Normalize(mean=MEAN, std=STD)]
    if image_size:
        transform_list.insert(0, T.Resize(image_size, interpolation=T.InterpolationMode.BILINEAR))
    return T.Compose(transform_list)


class LoopMatch(NamedTuple):
    similarity_score: float
    query_submap_id: int
    query_submap_frame: int
    detected_submap_id: int
    detected_submap_frame: int


class LoopMatchQueue:
    def __init__(self, max_size: int):
        self.max_size = max_size
        self.heap = []  # Simulated max-heap by negating scores

    def add(self, match: LoopMatch):
        ###### for norm: Negate similarity_score to turn min-heap into max-heap
        # item = (-match.similarity_score, match)
        # item = (-match.detected_submap_id, match)
        ###### for cosine similarity: original min-heap
        item = (match.similarity_score, match)
        
        if len(self.heap) < self.max_size:
            heapq.heappush(self.heap, item)
        else:
            # Push new element and remove the largest (i.e., smallest negated)
            # Push item on the heap, then pop and return the smallest item from the heap.
            heapq.heappushpop(self.heap, item)

    def get_matches(self):
        """Return sorted list of matches (lowest value first)"""
        # highest similarity first
        return [
            match for _, match in sorted(self.heap, reverse=True)
        ]
        

class ImageRetrieval:
    def __init__(self, input_size=224):
        ###### SALAD
        # torch.hub.load("serizba/salad", "dinov2_salad")
        # ckpt_pth = os.path.join(torch.hub.get_dir(), "checkpoints/dino_salad.ckpt")
        # print(f"Loading ImageRetrieval model from {ckpt_pth}...")
               
        # self.model = load_model(ckpt_pth)
        # self.model.eval()
        
        ###### MegaLoc
        ckpt_path = str(MEGALOC_CHECKPOINT)
        print(f"Loading ImageRetrieval model from {ckpt_path}...")
        
        self.megaloc_model = MegaLocModel()
        self.megaloc_model.load_state_dict(
            torch.load(ckpt_path, map_location="cuda", weights_only=True)
        )
        self.megaloc_model = self.megaloc_model.eval().to("cuda")

        self.transform = input_transform((input_size, input_size))


    # def get_single_embeding(self, cv_img):
    #     with torch.no_grad():
    #         pil_img = self.transform(tensor_transform(cv_img))
    #         return self.model(pil_img.to(device))


    def get_batch_descriptors(self, imgs):
        # Expecting imgs to be a batch of images (B, C, H, W)
        with torch.no_grad():
            # Convert each tensor to PIL Image
            pil_imgs = [tensor_transform(img) for img in imgs]
            # Apply transform and stack
            imgs = torch.stack([self.transform(img) for img in pil_imgs])
            
            # return self.model(imgs.to(device))
            return self.megaloc_model(imgs.to(device))
    
    
    def get_all_submap_embeddings(self, submap: Submap):
        # Frames is np array of shape (S, 3, H, W)
        frames = submap.get_all_frames()
        return self.get_batch_descriptors(frames)


    def find_loop_closures(
        self, 
        map: GraphMap, 
        submap: Submap, 
        # max_similarity_thres=0.80, 
        min_sim_thres=0.5,
        max_loops=1,
        min_submap_frames=0,
    ):
        if min_submap_frames > 0 and len(submap.get_frame_ids()) < min_submap_frames:
            print(f"[loop] query_submap={submap.get_id()} skipped: "
                  f"short tail ({len(submap.get_frame_ids())} frames < "
                  f"{min_submap_frames})")
            return []
        matches_queue = LoopMatchQueue(max_size=max_loops)
        query_id = 0
        best_sim_overall = float("-inf")
        best_pair = None
        
        for query_vector in submap.get_all_retrieval_vectors():
            (
                best_sim,  # best_score
                best_submap_id,
                best_frame_id
            ) = map.retrieve_best_sim_frame(  # retrieve_best_score_frame
                query_vector, 
                submap.get_id(), 
                ignore_last_submap=True,
                min_submap_frames=min_submap_frames,
            )
            
            # if best_score < max_similarity_thres:
            if best_sim > best_sim_overall:
                best_sim_overall = best_sim
                best_pair = (query_id, best_submap_id, best_frame_id)

            if best_sim >= min_sim_thres:
                new_match_data = LoopMatch(
                    similarity_score      = best_sim,  # best_score, 
                    query_submap_id       = submap.get_id(), 
                    query_submap_frame    = query_id, 
                    detected_submap_id    = best_submap_id, 
                    detected_submap_frame = best_frame_id
                )
                matches_queue.add(new_match_data)
                
            query_id += 1
        
        matches = matches_queue.get_matches()
        if not np.isfinite(best_sim_overall):
            best_sim_overall = 0.0
        print(f"[loop] query_submap={submap.get_id()} thres={min_sim_thres} "
              f"best_sim={best_sim_overall:.4f} best_pair={best_pair} n_matches={len(matches)}")
        return matches

    def find_best_frame_match(self, query_submap: Submap, detected_submap: Submap):
        """Choose the most similar frame pair inside an already selected submap."""
        query_vectors = query_submap.get_all_retrieval_vectors()
        detected_vectors = detected_submap.get_all_retrieval_vectors()
        if query_vectors is None or detected_vectors is None:
            return None
        query_vectors = torch.as_tensor(query_vectors, device="cuda")
        detected_vectors = torch.as_tensor(detected_vectors, device="cuda")
        if query_vectors.ndim == 1:
            query_vectors = query_vectors.unsqueeze(0)
        if detected_vectors.ndim == 1:
            detected_vectors = detected_vectors.unsqueeze(0)
        if query_vectors.numel() == 0 or detected_vectors.numel() == 0:
            return None
        scores = torch.nn.functional.normalize(query_vectors, dim=1) @ \
            torch.nn.functional.normalize(detected_vectors, dim=1).T
        flat_index = int(scores.argmax().item())
        query_frame, detected_frame = np.unravel_index(
            flat_index, tuple(scores.shape)
        )
        return LoopMatch(
            similarity_score=float(scores[query_frame, detected_frame].item()),
            query_submap_id=query_submap.get_id(),
            query_submap_frame=int(query_frame),
            detected_submap_id=detected_submap.get_id(),
            detected_submap_frame=int(detected_frame),
        )


def is_point_in_fov(K, T_wc, point_world, image_size, fov_padding=0.0):
    """
    Check if a 3D point is inside the camera frustum defined by K and T_wc.
    """
    T_cw = np.linalg.inv(T_wc)  # World to camera
    point_cam = T_cw[:3, :3] @ point_world + T_cw[:3, 3]

    if point_cam[2] <= 0:
        return False  # Point is behind the camera

    x = (K[0, 0] * point_cam[0]) / point_cam[2] + K[0, 2]
    y = (K[1, 1] * point_cam[1]) / point_cam[2] + K[1, 2]

    w, h = image_size
    return (0 - fov_padding) <= x <= (w + fov_padding) and (0 - fov_padding) <= y <= (h + fov_padding)

def frustums_overlap(K1, T1, K2, T2, image_size):
    """
    Check if the frustums of two cameras overlap by testing if their centers fall into each other's frustum.
    """
    center1 = T1[:3, 3]
    center2 = T2[:3, 3]

    in_fov1 = is_point_in_fov(K1, T1, center2, image_size)
    in_fov2 = is_point_in_fov(K2, T2, center1, image_size)

    return in_fov1 or in_fov2
