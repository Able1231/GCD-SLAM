#
# Copyright (C) 2025, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch

from diff_gaussian_rasterization import adamUpdate, adamUpdateBasic


class BaseAdam:
    """Adam optimizer for regular parameters. This is simpler than torch.optim.Adam and initializes faster."""
    @torch.no_grad()
    def __init__(
        self, 
        params, 
        betas=(0.9, 0.999), 
        eps=1e-15
    ):
        self.params = params
        self.betas = betas
        self.eps = eps
        
        # Initialize moments if not already done
        for param in self.params.values():
            if "exp_avg" not in param:
                param["exp_avg"] = torch.zeros_like(
                    param["val"], memory_format=torch.preserve_format
                )
                param["exp_avg_sq"] = torch.zeros_like(
                    param["val"], memory_format=torch.preserve_format
                )

    def zero_grad(self):
        for param in self.params.values():
            param["val"].grad = None

    @torch.no_grad()
    def step(self):
        for param_dict in self.params.values():
            lr = param_dict["lr"]
            param = param_dict["val"]
            if param.grad is None:
                continue

            exp_avg = param_dict["exp_avg"]
            exp_avg_sq = param_dict["exp_avg_sq"]
            adamUpdateBasic(
                param,
                param.grad,
                exp_avg,
                exp_avg_sq,
                lr,
                self.betas[0],
                self.betas[1],
                self.eps,
            )


class SparseGaussianAdam(BaseAdam):
    """Adam optimizer for primitive parameters that can be optimized with sparse updates."""
    def __init__(
        self, 
        submap_ids,
        params, 
        betas=(0.9, 0.999), 
        eps=1e-15, 
        lr_dict={}
    ):
        super().__init__(params=params, betas=betas, eps=eps)

        self.submap_ids = submap_ids

        self.lr_dict = lr_dict
        # Convert learning rates to tensors
        for key, param in self.params.items():
            if "lr" not in param or type(param["lr"]) is not torch.Tensor:
                if key not in self.lr_dict:
                    param["lr"] = torch.tensor(
                        param["lr"], dtype=torch.float, device="cuda"
                    )
                else:
                    param["lr"] = torch.empty(0, dtype=torch.float, device="cuda")

    @torch.no_grad()
    def step(self, visibility, N):
        if not bool(visibility.any()):
            return

        for key, param_dict in self.params.items():
            param = param_dict["val"]
            if param.grad is None:
                continue

            M = param.numel() // N
            adamUpdate(
                param,
                param.grad,
                param_dict["exp_avg"],
                param_dict["exp_avg_sq"],
                visibility,
                param_dict["lr"],
                self.betas[0],
                self.betas[1],
                self.eps,
                N,
                M,
            )

            if key in self.lr_dict:
                param_dict["lr"][visibility] *= self.lr_dict[key]["lr_decay"]
                param_dict["lr"].clamp_min_(self.lr_dict[key]["lr_init"] * 0.1)


    def add_and_prune(
        self, 
        submap_id,
        extension_tensors, 
        valid_mask
    ):
        for key, param in self.params.items():
            extension_tensor = extension_tensors[key]
            
            param["val"] = torch.cat(
                [
                    param["val"].detach()[valid_mask], 
                    extension_tensor
                ], 
                dim=0
            ).contiguous()
            param["val"].requires_grad = True
            
            param["exp_avg"] = torch.cat(
                [
                    param["exp_avg"][valid_mask], 
                    torch.zeros_like(extension_tensor)
                ],
                dim=0,
            ).contiguous()
            
            param["exp_avg_sq"] = torch.cat(
                [
                    param["exp_avg_sq"][valid_mask], 
                    torch.zeros_like(extension_tensor)
                ],
                dim=0,
            ).contiguous()

            if key in self.lr_dict:
                param["lr"] = torch.cat(
                    [
                        param["lr"][valid_mask],
                        torch.ones_like(extension_tensor) * self.lr_dict[key]["lr_init"],
                    ],
                    dim=0,
                ).contiguous()


        if torch.is_tensor(submap_id):
            new_submap_ids = submap_id.to(
                device="cuda", dtype=torch.int32
            ).reshape(-1)
            if new_submap_ids.numel() != extension_tensors["xyz"].shape[0]:
                raise ValueError("Per-Gaussian submap ids must match added points")
        elif submap_id is not None:
            new_submap_ids = torch.full(
                (extension_tensors["xyz"].shape[0], ), 
                submap_id, 
                dtype=torch.int32, device="cuda"
            )
        else:
            new_submap_ids = torch.zeros(
                extension_tensors["xyz"].shape[0],
                dtype=torch.int32, device="cuda"
            )
            
        self.submap_ids = torch.cat(
            [
                self.submap_ids[valid_mask],
                new_submap_ids
            ], 
            dim=0
        )
        
        # Return the updated submap_ids so SceneModel can update its reference
        return self.submap_ids
    
