# CoDSSR

CoDSSR is a PyTorch network for photoacoustic microscopy image super-resolution. This repository contains the model architecture for ×2, ×4 and ×8 upscaling.

## Architecture

- **Dynamic cluster dual scanning (DCDS)** aggregates each 2 × 2 region into a cluster. It interleaves two image-dependent paths (CSH and RACS) at a 3:1 ratio, skipping previously visited clusters.
- **Connection-conditioned state modulation (CCSM)** uses the features, relative positions and path origins of consecutive clusters to adjust the state readout and step size.
- **Pixel-preserving context fusion (PPCF)** adds the upsampled cluster correction to the full-resolution pixel features.
- **Lightweight wavelet refinement (LWR)** processes the low-frequency and directional high-frequency Haar subbands before reconstruction.

The [model](codssr/model.py) defines the network and reconstruction head. [Scan kernels](codssr/scan.py) implement path construction and fusion on CUDA. [Reference paths](codssr/paths.py) provide the CPU ordering routines and scan weight head.

## Usage

The implementation uses Python 3.10, PyTorch 2.5.1, Triton 3.1.0, einops 0.8.1 and mamba-ssm 2.2.4. Install a build of mamba-ssm compatible with your PyTorch and CUDA versions. The CPU reference path also requires these packages to be importable.

From the repository root, check the output shape with a randomly initialized network.

```python
import torch
from codssr import CoDSSR

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CoDSSR(upscale=4).to(device).eval()
x = torch.rand(1, 3, 16, 16, device=device)
with torch.inference_mode():
    y = model(x)
assert y.shape == (1, 3, 64, 64)
```

Use a three-channel input in NCHW format. Set `upscale` to 2, 4 or 8. No pretrained weights are included.

## Acknowledgments

The backbone is adapted from [MambaIRv2](https://github.com/csguoh/MambaIR). The selective scan operator is provided by [Mamba](https://github.com/state-spaces/mamba). See the [Apache 2.0 license](LICENSE).
