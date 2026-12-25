# Third-party source projects

GCD-SLAM includes the DytanVO-specific source customizations under
`thirdparty/DytanVO_custom/`. Fetch the remaining upstream projects into
the directory names expected by GCD-SLAM with:

```bash
./scripts/fetch_thirdparty.sh
```

The script clones DytanVO, applies the included source customizations, and
clones these other official repositories:

- RAM: <https://github.com/xinyu1205/recognize-anything>
- SAM3: <https://github.com/facebookresearch/sam3>
- DytanVO: <https://github.com/castacks/DytanVO>
- simple-knn: <https://github.com/graphdeco-inria/simple-knn>
- diff-gaussian-rasterization: <https://github.com/graphdeco-inria/diff-gaussian-rasterization>
- fused-ssim: <https://github.com/rahul-goel/fused-ssim>

For GCD-SLAM's motion-only path, place `segnet-kitti.pth` under
`thirdparty/DytanVO_main/models/`. DA3 supplies metric depth and the relative
pose. The customized segmentation network uses this depth directly for its
geometric motion cues.

Each project retains its own license and notices. Review upstream terms before
use or redistribution. Model checkpoints are separate downloads; see the main
README for expected paths and access requirements.
