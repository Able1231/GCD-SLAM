# Software License Agreement (BSD License)
#
# Copyright (c) 2020, Shihao Shen, CMU
# All rights reserved.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:
#
#  * Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.
#  * Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.
#  * Neither the name of CMU nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
# FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
# COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
# INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
# BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
# LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
# CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
# LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
# ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.

import cv2
import torch
import torch.nn as nn
import numpy as np
import time
from pathlib import Path

np.set_printoptions(precision=4, suppress=True, threshold=10000)

MODEL_DIR = Path(__file__).resolve().parent / "models"

from .Network.VONet import VONet
from .Network.rigidmask.VCNplus import SegNet, WarpModule, flow_reg
from .Datasets.utils import CropCenter, ResizeData
from .Datasets.cowmask import cow_masks
from .evaluator.transformation import se2SE

class DytanVO(object):
    def __init__(self, vo_model_name, seg_model_name, image_height, image_width, is_kitti=False, flow_model_name=None, pose_model_name=None, motion_only=False):
        # import ipdb;ipdb.set_trace()
        self.motion_only = motion_only
        self.vonet = None if motion_only else VONet()

        # load VO model separately (flow + pose) or at once
        if motion_only:
            pass
        elif flow_model_name.endswith('.pkl') and pose_model_name.endswith('.pkl'):
            modelname = MODEL_DIR / flow_model_name
            self.load_vo_model(self.vonet.flowNet, modelname)
            modelname = MODEL_DIR / pose_model_name
            self.load_vo_model(self.vonet.flowPoseNet, modelname)
        else:
            modelname = MODEL_DIR / vo_model_name
            self.load_vo_model(self.vonet, modelname)

        if self.vonet is not None:
            self.vonet.cuda()

        self.test_count = 0
        self.pose_norm = np.array([ 0.13,  0.13,  0.13,  0.013 ,  0.013,  0.013], dtype=np.float32) # the output scale factor
        self.flow_norm = 20 # scale factor for flow

        # load the segmentation model
        self.testres = 1.2
        if is_kitti:
            maxw, maxh = [int(self.testres * 1280), int(self.testres * 384)]
        else:
            maxw, maxh = [int(self.testres * 1024), int(self.testres * 448)]
        max_h = int(maxh // 64 * 64)
        max_w = int(maxw // 64 * 64)
        if max_h < maxh: max_h += 64
        if max_w < maxw: max_w += 64
        maxh = max_h
        maxw = max_w
        self.segnet = SegNet([1, maxw, maxh], md=[4, 4, 4, 4, 4], fac=1, exp_unc=not ('kitti' in seg_model_name))
        segmodelname = MODEL_DIR / seg_model_name
        self.segnet = self.load_seg_model(self.segnet, segmodelname)
        
        self.segnet.cuda()

        self.segnet_initialize = False
        self.motion_input_cache = {}

        # To resize/crop segmentation mask
        self.resizedata = ResizeData(size=(image_height,1226)) if is_kitti else None
        self.cropdata = CropCenter((image_height, image_width))

        # To transform coordinates from NED to Blender
        Ry90 = np.array([[0,0,1,0], [0,1,0,0], [-1,0,0,0], [0,0,0,1]])
        Rx90 = np.array([[1,0,0,0], [0,0,-1,0], [0,1,0,0], [0,0,0,1]])
        self.camT = Rx90.dot(Ry90)

        self.sigmoid = lambda x: 1/(1 + np.exp(-x))

    def load_vo_model(self, model, modelname):
        preTrainDict = torch.load(modelname)
        model_dict = model.state_dict()
        preTrainDictTemp = {k:v for k,v in preTrainDict.items() if k in model_dict}

        if( 0 == len(preTrainDictTemp) ):
            print("Does not find any module to load. Try DataParallel version.")
            for k, v in preTrainDict.items():
                kk = k[7:]
                if ( kk in model_dict ):
                    preTrainDictTemp[kk] = v

        if ( 0 == len(preTrainDictTemp) ):
            raise Exception("Could not load model from %s." % (modelname), "load_model")

        model_dict.update(preTrainDictTemp)
        model.load_state_dict(model_dict)
        #print('VO Model %s loaded...' % modelname)
        return model

    def load_seg_model(self, model, modelname):
        device_id = torch.cuda.current_device()
        model = nn.DataParallel(
            model, device_ids=[device_id], output_device=device_id
        )
        preTrainDict = torch.load(modelname, map_location='cpu')
        self.mean_L = preTrainDict['mean_L']
        self.mean_R = preTrainDict['mean_R']
        preTrainDict['state_dict'] = {k:v for k,v in preTrainDict['state_dict'].items()}
        model.load_state_dict(preTrainDict['state_dict'], strict=False)
        #print('Segmentation Model %s loaded...' % modelname)
        return model

    def test_batch(self, sample, T1, T2, intrinsics, seg_thresh, iter_num,
                   motion_only=False, cache_keys=None):

        import numpy as np

        def relative_pose_c2w(T_c2w_1, T_c2w_2):
            """
            Compute relative pose from frame 1 to frame 2,
            given two camera-to-world (c2w) poses.

            Args:
                T_c2w_1: (4, 4) numpy array, pose of frame 1 (c2w)
                T_c2w_2: (4, 4) numpy array, pose of frame 2 (c2w)

            Returns:
                T_1to2: (4, 4) numpy array, relative pose from frame 1 to frame 2
            """
            T_1to2 = np.linalg.inv(T_c2w_1) @ T_c2w_2
            return T_1to2

        self.test_count += 1
        
        # import ipdb;ipdb.set_trace()
        if not motion_only:
            img0 = sample['img1'].cuda()
            img1 = sample['img2'].cuda()
            intrinsic = sample['intrinsic'].cuda()

        img0_raw = sample['img1_raw'].detach().numpy().squeeze()
        img1_raw = sample['img2_raw'].detach().numpy().squeeze()

        pose_input = relative_pose_c2w(T1, T2)
        if not self.segnet_initialize:
            if not motion_only:
                self.vonet.eval()
            self.segnet.eval()
            self.initialize_segnet_input(img0_raw, intrinsics)
            self.segnet_initialize = True
        
        with torch.no_grad():
            if motion_only and cache_keys is not None:
                imgL_noaug, imgL, _ = self.get_cached_segnet_frame(
                    cache_keys[0], img0_raw
                )
                _, _, imgR = self.get_cached_segnet_frame(cache_keys[1], img1_raw)
                imgL_noaug = imgL_noaug.cuda()
                imgLR = torch.cat((imgL.cuda(), imgR.cuda()), dim=0)
            else:
                imgL_noaug, imgLR = self.transform_segnet_input(img0_raw, img1_raw)
            flowdc = self.segnet.module.forward_VCN(imgLR)
            
            total_time = 0
            start_time = time.time()
            flow_output = None
            if not motion_only:
                flow_output, _ = self.vonet([img0, img1], only_flow=True)
            flownet_time = time.time() - start_time
            total_time += flownet_time


            seg_thresholds = np.linspace(seg_thresh, 0.95, iter_num - 1)[::-1]

            flow = flow_output.clone() if flow_output is not None else None

            depth_prior = sample.get("depth_prior")
            if depth_prior is None:
                raise ValueError("DytanVO motion segmentation requires a DA3 depth prior")
            depth_prior = depth_prior.to(
                device=imgL_noaug.device, dtype=torch.float32
            )
            disc_aux = [self.intr_list, imgL_noaug, pose_input[:3, :], depth_prior]
            fgmask = self.segnet(imgLR, disc_aux, flowdc)
            segnet_time = time.time() - start_time
            total_time += segnet_time

            fgmask = cv2.resize(fgmask.cpu().numpy(), (self.input_size[1], self.input_size[0]),
                                interpolation=cv2.INTER_LINEAR).astype(np.float32)
            fg_probs = self.sigmoid(fgmask)
            fg_probs_np = fg_probs.astype(np.float32)

            segmask = np.zeros(fgmask.shape[:2])
            segmask[fg_probs > seg_thresh] = 1.0

            # Resize/Crop segmask (Resize + Crop + Downscale 1/4)
            dummysample = {'segmask': segmask}
            if self.resizedata is not None:
                dummysample = self.resizedata(dummysample)
            dummysample = self.cropdata(dummysample)
            segmask = dummysample['segmask']
            # Preserve the categorical mask labels while reducing resolution.
            segmask = cv2.resize(segmask, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
            segmask = segmask[None, None, ...].astype(np.float32)
            batch_size = 1 if motion_only else img0.shape[0]
            segmask = torch.from_numpy(
                np.concatenate((segmask,) * batch_size, axis=0)
            ).cuda()

            flownp = None
            if flow is not None:
                flownp = flow.data.cpu().detach().numpy().squeeze()
                flownp = flownp * self.flow_norm

            return None, flownp, segmask, fg_probs_np

        #     for iter in range(iter_num):
        #         flow = flow_output.clone()
        #         if iter == 0:
        #             cow_sigma_range = (20, 60)
        #             log_sigma_range = (np.log(cow_sigma_range[0]), np.log(cow_sigma_range[1]))
        #             cow_prop_range = (0.3, 0.6)
        #             segmask = cow_masks(flow.shape[-2:], log_sigma_range, cow_sigma_range[1], cow_prop_range).astype(np.float32)
        #             segmask = segmask[None,None,...]
        #             segmask = torch.from_numpy(np.concatenate((segmask,) * img0.shape[0], axis=0)).cuda()
        #
        #         start_time = time.time()
        #         _, pose_output = self.vonet([img0, img1, intrinsic, flow, segmask], only_pose=True)
        #         posenet_time = time.time() - start_time
        #         total_time += posenet_time
        #
        #         print("Iter %d, Posenet time: %.2f; " % (iter, posenet_time), end='')
        #
        #         # Do not pass segnet in the last iteration
        #         if iter == iter_num - 1:
        #             break
        #
        #         seg_thresh = seg_thresholds[iter] if iter < iter_num-1 else seg_thresh
        #         pose_input = pose_output.data.cpu().detach().numpy().squeeze()
        #
        #         pose_input = pose_input * self.pose_norm
        #         pose_input = self.camT.T.dot(se2SE(pose_input)).dot(self.camT)
        #
        #         start_time = time.time()
        #         disc_aux = [self.intr_list, imgL_noaug, pose_input[:3,:]]
        #         fgmask = self.segnet(imgLR, disc_aux, flowdc)
        #         segnet_time = time.time() - start_time
        #         total_time += segnet_time
        #
        #         fgmask = cv2.resize(fgmask.cpu().numpy(), (self.input_size[1], self.input_size[0]), interpolation=cv2.INTER_LINEAR).astype(np.float32)
        #         fg_probs = self.sigmoid(fgmask)
        #         fg_probs_np = fg_probs.astype(np.float32)
        #
        #         segmask = np.zeros(fgmask.shape[:2])
        #         segmask[fg_probs > seg_thresh] = 1.0
        #
        #         # Resize/Crop segmask (Resize + Crop + Downscale 1/4)
        #         dummysample = {'segmask': segmask}
        #         if self.resizedata is not None:
        #             dummysample = self.resizedata(dummysample)
        #         dummysample = self.cropdata(dummysample)
        #         segmask = dummysample['segmask']
        #         segmask = cv2.resize(segmask, (0,0), fx=0.25, fy=0.25, interpolation=cv2.INTER_LINEAR)
        #         segmask = segmask[None,None,...].astype(np.float32)
        #         segmask = torch.from_numpy(np.concatenate((segmask,) * img0.shape[0], axis=0)).cuda()
        #
        #         print("Segnet time: %.2f" % segnet_time)
        #
        #     posenp = pose_output.data.cpu().detach().numpy().squeeze()
        #     posenp = posenp * self.pose_norm  # The output is normalized during training, now scale it back
        #     flownp = flow.data.cpu().detach().numpy().squeeze()
        #     flownp = flownp * self.flow_norm
        #
        # # # calculate scale from GT posefile
        # # if 'motion' in sample:
        # #     motions_gt = sample['motion']
        # #     scale = np.linalg.norm(motions_gt[:,:3], axis=1)
        # #     trans_est = posenp[:,:3]
        # #     trans_est = trans_est/np.linalg.norm(trans_est,axis=1).reshape(-1,1)*scale.reshape(-1,1)
        # #     posenp[:,:3] = trans_est
        # # else:
        # #     print('    scale is not given, using 1 as the default scale value..')
        #
        # print("\n{} Pose inference using {}s: \n{}\n".format(self.test_count, total_time, posenp))
        #
        # return posenp, flownp, segmask, fg_probs_np

    def initialize_segnet_input(self, imgL_o, intrinsics):
        maxh = imgL_o.shape[0] * self.testres
        maxw = imgL_o.shape[1] * self.testres
        self.max_h = int(maxh // 64 * 64)
        self.max_w = int(maxw // 64 * 64)
        if self.max_h < maxh: self.max_h += 64
        if self.max_w < maxw: self.max_w += 64
        self.input_size = imgL_o.shape

        # modify module according to inputs
        for i in range(len(self.segnet.module.reg_modules)):
            self.segnet.module.reg_modules[i] = flow_reg([1, self.max_w//(2**(6-i)), self.max_h//(2**(6-i))], 
                            ent=getattr(self.segnet.module, 'flow_reg%d'%2**(6-i)).ent,\
                            maxdisp=getattr(self.segnet.module, 'flow_reg%d'%2**(6-i)).md,\
                            fac=getattr(self.segnet.module, 'flow_reg%d'%2**(6-i)).fac).cuda()
        for i in range(len(self.segnet.module.warp_modules)):
            self.segnet.module.warp_modules[i] = WarpModule([1, self.max_w//(2**(6-i)), self.max_h//(2**(6-i))]).cuda()

        # foramt intrinsics input
        fl, cx, cy, bl = intrinsics
        fl_next = fl  # assuming focal length remains the same across frames
        self.intr_list = [torch.Tensor(inxx).cuda() for inxx in [[fl],[cx],[cy],[bl],[1],[0],[0],[1],[0],[0]]]
        self.intr_list.append(torch.Tensor([self.input_size[1] / self.max_w]).cuda()) # delta fx
        self.intr_list.append(torch.Tensor([self.input_size[0] / self.max_h]).cuda()) # delta fy
        self.intr_list.append(torch.Tensor([fl_next]).cuda())

    def transform_segnet_input(self, imgL_o, imgR_o):
        imgL_noaug, imgL, _ = self.get_cached_segnet_frame(None, imgL_o)
        _, _, imgR = self.get_cached_segnet_frame(None, imgR_o)
        return imgL_noaug.cuda(), torch.cat((imgL.cuda(), imgR.cuda()), dim=0)

    def get_cached_segnet_frame(self, cache_key, image):
        if cache_key is not None and cache_key in self.motion_input_cache:
            return self.motion_input_cache[cache_key]
        resized = cv2.resize(image, (self.max_w, self.max_h))
        img_noaug = torch.from_numpy(resized / 255.).unsqueeze(0).float()
        rgb = resized[:, :, ::-1].copy() / 255.
        normalized_l = rgb - np.asarray(self.mean_L).mean(0)[None, None, :]
        normalized_r = rgb - np.asarray(self.mean_R).mean(0)[None, None, :]
        img_l = torch.from_numpy(normalized_l.transpose(2, 0, 1).copy())\
            .unsqueeze(0).float()
        img_r = torch.from_numpy(normalized_r.transpose(2, 0, 1).copy())\
            .unsqueeze(0).float()
        result = (img_noaug, img_l, img_r)
        if cache_key is not None:
            self.motion_input_cache[cache_key] = result
        return result

    def clear_motion_input_cache(self):
        self.motion_input_cache.clear()
