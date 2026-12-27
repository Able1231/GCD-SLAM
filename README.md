# GCD-SLAM

**Calibration-Free Dynamic SLAM with a 3D Foundation Model for Globally Consistent, Photorealistic Reconstruction**

GCD-SLAM is a monocular visual SLAM system for dynamic scenes. It uses feed-forward 3D foundation-model inference to estimate scene geometry and camera motion without requiring pre-calibrated camera intrinsics or metric depth priors. The system targets globally consistent tracking and photorealistic reconstruction in scenes containing moving objects.

## Overview

GCD-SLAM combines three components:

- A semantic-geometric motion evaluation method that compares foundation-model camera motion with optical-flow-derived 3D motion. Motion evidence is aggregated within open-vocabulary semantic regions, allowing dynamic regions to be identified without a predefined list of object categories.
- An overlapping-submap tracking and backend loop-closure strategy. Static scene structures are used to register revisited submaps, and pose-graph optimization reduces accumulated drift.
- A hybrid SDF and 3D Gaussian Splatting mapper. Fused SDF geometry provides surface-consistent Gaussian initialization, while motion masks suppress dynamic distractors during reconstruction and rendering.

The method is evaluated on TUM RGB-D, Bonn RGB-D Dynamic, WildGS-SLAM, DROID-W, Waymo, ScanNet, and DAVIS benchmarks. The paper reports evaluations of camera tracking, novel-view synthesis, motion segmentation, runtime, and component ablations.

## Code availability

The source code is being withheld while the paper is under review. We plan to make the code public after the paper is accepted.
