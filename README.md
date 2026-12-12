# GCD-SLAM: Calibration-Free Dynamic SLAM with 3D Foundation Model for Globally Consistent, Photorealistic Reconstruction

## Requirements

- Linux x86_64
- NVIDIA GPU and a driver compatible with CUDA 12.1 (525.60 or newer)
- Conda or Mamba
- CUDA Toolkit 12.1 and a CUDA-capable C++ toolchain
- Dataset files and model checkpoints (not redistributed with this repository)

```bash
conda env create -f environment.yml
conda activate gcd-slam
python -m pip install -r requirements.txt
./scripts/fetch_thirdparty.sh
./scripts/install_cuda_extensions.sh
```

The Conda environment installs PyTorch 2.3.1 with CUDA 12.1.
`requirements.txt` pins the matching xFormers release so installing the official
Depth Anything 3 package does not silently upgrade PyTorch, and keeps
`pkg_resources` available for SAM3, installs its required COCO mask utilities,
and includes the CUDA 12 CuPy 13.x package required by DytanVO while keeping
NumPy below 2 for compatibility.
The extension installer builds the Gaussian rasterizer,
simple-knn, fused SSIM, and DytanVO's DCNv2 against the active PyTorch/CUDA.
Compilation requires the CUDA toolkit and matching compiler to be available;
the extension installer uses `CUDA_HOME` when set, otherwise locating CUDA from
the active environment or `nvcc` on `PATH`, and builds extensions against the
active PyTorch without pip build isolation.

Model weight files are not included in this GitHub source tree: several are
multiple gigabytes, GitHub rejects regular Git files over 100 MB, and SAM3 has
separate access terms. Download the weights from their upstream model pages and
place them at these fixed paths. RAM is available from
[Recognize Anything](https://huggingface.co/xinyu1205/recognize-anything-plus-model),
DA3 from [Depth Anything 3](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE),
and SAM3 from [Meta's SAM3 model page](https://huggingface.co/facebook/sam3),
which requires accepting Meta's terms and authenticating with Hugging Face.
Obtain the MegaLoc checkpoint from the upstream project used by this
implementation; see [`thirdparty/README.md`](thirdparty/README.md) for the
repository link.

The runtime reads model files from these fixed paths:

```text
checkpoint/ram_plus_swin_large_14m.pth
checkpoint/sam3.pt
checkpoint/bpe_simple_vocab_16e6.txt.gz
checkpoint/DA3/config.json
checkpoint/DA3/model.safetensors
checkpoint/megaloc.torch
```

Dynamic semantic runs load the `bert-base-uncased` tokenizer online on first
use and let Hugging Face cache it in the current user's cache directory.

DA3 and MegaLoc are read from these local paths by the runners and loop
closure code. Third-party source repositories are fetched separately by
`scripts/fetch_thirdparty.sh`; only their official links are stored here.

For dynamic runs, download the DytanVO pretrained archive from its upstream
project and unpack it into `thirdparty/DytanVO_main/models/`. Expected files
include `flownet.pkl`, `posenet.pkl`, and `segnet-kitti.pth`. These weights are
not uploaded; see [`thirdparty/README.md`](thirdparty/README.md).

DytanVO uses MiDaS source under `thirdparty/MiDaS/`; its DPT-Large checkpoint
is fetched by Torch Hub on the first dynamic run. Bonn and DROID-W loop closure
use the MegaLoc checkpoint at `checkpoint/megaloc.torch`.

Loop closure excludes very short-tail submaps by default: a submap must contain
strictly more than one third of `submap_size` frames to participate as either a
loop query or a loop-map candidate. For example, a submap of 16 requires at
least 6 frames, while a submap of 50 requires at least 17 frames. Shorter final
submaps remain available for tracking and mapping.

When ICP refinement succeeds, its pose-graph factor is added alongside the
native SDF/MegaLoc loop factor. The two measurements are jointly fused during
GTSAM optimization; the native factor is not deleted. If ICP is rejected, the
native factor remains by itself.

Confidence filtering supports both an absolute threshold and a percentile:
`--confidence_threshold_mode absolute --confidence_threshold 1.5` keeps the
existing behavior, while `--confidence_threshold_mode percentile
--confidence_threshold 25` removes the lowest-confidence 25% independently in
each submap. Dynamic TUM uses the latter setting by default in its launcher.

## Run

```bash
conda activate gcd-slam
TUM_STATIC_ROOT=/datasets/tum ./scripts/run_static_tum.sh
SCANNET_ROOT=/datasets/scannet ./scripts/run_static_scannet.sh
TUM_DYNAMIC_ROOT=/datasets/tum ./scripts/run_dynamic_tum.sh
BONN_ROOT=/datasets/bonn ./scripts/run_dynamic_bonn.sh
WILDSLAM_ROOT=/datasets/wildgs ./scripts/run_dynamic_wildslam.sh
DROIDW_ROOT=/datasets/DROID-W ./scripts/run_dynamic_droidw.sh
WAYMO_ROOT=/datasets/waymo/converted ./scripts/run_waymo.sh
```

Download the model files separately before running. The repository keeps
`checkpoint/` in Git with a placeholder file, while ignoring the large model
weights themselves.

## References

1. R. Gao, L. Jin, and Y. Zhang, “GeoGS-SLAM: Online Monocular Reconstruction
   Using Gaussian Splatting with Geometric Priors,” in *Proc. IEEE Int. Conf.
   on Robotics and Automation (ICRA)*, 2026, pp. 9082–9089,
   doi: [10.1109/ICRA57385.2026.11697048](https://doi.org/10.1109/ICRA57385.2026.11697048).
   [Project page](https://rlgao.github.io/geogs_slam/) ·
   [Code](https://github.com/cyxstc/GeoGS_SLAM_code).

2. H. Lin, S. Chen, J. Liew, D. Y. Chen, Z. Li, G. Shi, J. Feng, and B.
   Kang, “Depth Anything 3: Recovering the Visual Space from Any Views,”
   arXiv:2511.10647, 2025.
   [Paper](https://arxiv.org/abs/2511.10647) ·
   [Code](https://github.com/ByteDance-Seed/Depth-Anything-3).

3. S. Shen, Y. Cai, W. Wang, and S. Scherer, “DytanVO: Joint Refinement of
   Visual Odometry and Motion Segmentation in Dynamic Environments,” in
   *Proc. IEEE Int. Conf. on Robotics and Automation (ICRA)*, 2023,
   pp. 4048–4055, doi:
   [10.1109/ICRA48891.2023.10161306](https://doi.org/10.1109/ICRA48891.2023.10161306).
   [Code](https://github.com/castacks/DytanVO).
