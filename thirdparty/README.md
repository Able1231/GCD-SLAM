# Third-party source projects

Third-party implementations are not vendored in this repository. Fetch the
upstream projects into the directory names expected by GCD-SLAM with:

```bash
./scripts/fetch_thirdparty.sh
```

This script clones the following official repositories:

- RAM: <https://github.com/xinyu1205/recognize-anything>
- SAM3: <https://github.com/facebookresearch/sam3>
- DytanVO: <https://github.com/castacks/DytanVO>
- simple-knn: <https://github.com/graphdeco-inria/simple-knn>
- diff-gaussian-rasterization: <https://github.com/graphdeco-inria/diff-gaussian-rasterization>
- fused-ssim: <https://github.com/rahul-goel/fused-ssim>

After cloning DytanVO, the fetch script applies
[`patches/dytanvo_da3_depth.patch`](../patches/dytanvo_da3_depth.patch). This
adapter removes DytanVO's internal MiDaS inference and consumes the metric DA3
depth supplied by GCD-SLAM for its geometric motion cues. No MiDaS repository
or checkpoint is needed.

Each project retains its own license and notices. Review upstream terms before
use or redistribution. Model checkpoints are separate downloads; see the main
README for expected paths and access requirements.
