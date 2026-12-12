# CoDSSR

CoDSSR is a PyTorch network for photoacoustic microscopy image super-resolution. This repository provides training, evaluation and single-image inference for ×2, ×4 and ×8 upscaling. Datasets, weights, logs and experimental outputs are excluded.

## Architecture

- **Dynamic cluster dual scanning (DCDS)** aggregates each 2 × 2 region into a cluster. It interleaves two image-dependent paths (CSH and RACS) at a 3:1 ratio, skipping previously visited clusters.
- **Connection-conditioned state modulation (CCSM)** uses the features, relative positions and path origins of consecutive clusters to adjust the state readout and step size.
- **Pixel-preserving context fusion (PPCF)** adds the upsampled cluster correction to the full-resolution pixel features.
- **Lightweight wavelet refinement (LWR)** processes the low-frequency and directional high-frequency Haar subbands before reconstruction.

The [model](codssr/model.py) defines the network and reconstruction head. [Scan kernels](codssr/scan.py) implement path construction and fusion on CUDA. [Reference paths](codssr/paths.py) provide the CPU ordering routines and scan weight head.

## Installation

Run the commands from the repository root in a clean Linux environment with Python 3.10. The example targets PyTorch 2.5.1 and CUDA 12.1. Building the extensions from source requires a compatible CUDA toolkit, compiler and GPU. Matching prebuilt wheels can also be used. The repository includes the BasicSR components it uses.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
python -m pip install --no-build-isolation causal-conv1d==1.5.0.post7
python -m pip install --no-build-isolation mamba-ssm==2.2.4
OMP_NUM_THREADS=2 python -m unittest discover -s tests -v
```

The tests use synthetic inputs and random initialization. They check all three scales, image pairing, metrics and tile stitching. The CPU reference implementation still imports Triton and the Mamba extensions. Use a CUDA GPU for training.

## Data preparation

Start with separate folders of training and validation projections, for example from the [Duke PAM dataset](https://zenodo.org/records/4042171). The script expects 8-bit grayscale or RGB PNG, BMP or TIFF images. Keep the splits separate and check for duplicate images before training. The original split and raw data are not distributed here.

```bash
python scripts/prepare_pairs.py raw/train datasets/Duke/train --scale 4
python scripts/prepare_pairs.py raw/valid datasets/Duke/valid --scale 4
```

The script crops the bottom and right edges to a multiple of the scale, then samples `hr[::scale, ::scale]` from the top left. This simulates sparse sampling on an existing projection. Run it once per split and scale. It refuses to overwrite files. If you have precomputed pairs, use the following layout or adjust the paths and filename template in the YAML files.

```text
datasets/Duke/
├── train/
│   ├── HR_x4/sample.png
│   └── LR_S4/sample_pam44.png
└── valid/
    ├── HR_x4/other.png
    └── LR_S4/other_pam44.png
```

Each LR dimension must be at least 8 pixels. Training images must also accommodate the crop sizes below. Grayscale files are decoded as three identical channels.

## Training

| Scale | LR / HR crop | Original initialization | Options |
|---|---|---|---|
| ×2 | 64 / 128 | MambaIRv2 Base ×2 | [Train](options/train/CoDSSR_x2.yml) · [Test](options/test/CoDSSR_x2.yml) |
| ×4 | 48 / 192 | MambaIRv2 Base ×4 | [Train](options/train/CoDSSR_x4.yml) · [Test](options/test/CoDSSR_x4.yml) |
| ×8 | 24 / 192 | Selected CoDSSR ×4 model | [Train](options/train/CoDSSR_x8.yml) · [Test](options/test/CoDSSR_x8.yml) |

The included configurations start from random initialization so they can run without external weights. To follow the original initialization, set `path.pretrain_network_g` in the training YAML or pass it on the command line. The ×2 and ×4 initializers come from [MambaIRv2](https://github.com/csguoh/MambaIR). Transfer initialization loads matching tensor names and shapes with `strict_load_g: false`. Training from scratch can change the final performance.

Choose one start command. Use a unique experiment name for each run. A fresh run archives an existing output directory with the same name.

```bash
# From scratch
python -m basicsr.train -opt options/train/CoDSSR_x4.yml

# With a local initializer
python -m basicsr.train -opt options/train/CoDSSR_x4.yml --force_yml path:pretrain_network_g=weights/mambairv2_classicSR_Base_x4.pth

# Resume the most recent saved training state for this experiment
python -m basicsr.train -opt options/train/CoDSSR_x4.yml --auto_resume
```

The default schedule uses L1 loss, Adam with learning rate 0.0001, batch size 4 and 250,000 updates. Validation and checkpointing run every 5,000 steps. Model files and optimizer states go to `experiments/<name>/`. Resuming restores the network, optimizer, scheduler and iteration count. Random augmentation and sampler position can differ after a restart.

## Evaluation and inference

The test configuration loads the final checkpoint by default. For the original model selection procedure, read the best validation PSNR iteration in the training log and supply its numbered checkpoint. Use the validation split only for selection and report held-out evaluation separately.

```bash
python -m basicsr.test -opt options/test/CoDSSR_x4.yml
python -m basicsr.test -opt options/test/CoDSSR_x4.yml --force_yml path:pretrain_network_g=weights/selected_x4.pth
python inference.py input.png output.png --scale 4 --weights experiments/CoDSSR_x4/models/net_g_latest.pth
```

Paired testing writes restored images and logs under `results/<name>/`. The single-image command uses the full model and requires only an LR image and matching weights. For CPU checks, append `--force_yml num_gpu=0` to a BasicSR command or `--device cpu` to single-image inference.

To evaluate other collections, copy the `test` dataset entry to `test_2` or `test_3` and change the name and paired roots. For a collection with manual masks, set `mask_root` to a folder of full-resolution binary PNGs named after the HR stems. Nonzero pixels mark the foreground. Leave it null for HR-derived proxy masks.

- Inference uses overlapping tiles with the original MambaIRv2 partition rule. Only tile cores contribute to the final image.
- Metrics use 8-bit restored images and discard a border equal to the scale on all sides. PSNR and SSIM use luminance. MAE and RMSE use luminance normalized by 255.
- Dice and clDice use an Otsu threshold computed on the cropped grayscale HR image. The threshold applies to the restored image and, when manual masks are absent, to the HR image. Scores are averaged per image.

## Ablations

Change the same `network_g` options in training and testing. Give each variant its own experiment name and point testing to its matching checkpoint. Each row starts from the full model.

| Variant | Settings under `network_g` |
|---|---|
| Uniform cluster pooling | `aggregation: uniform` |
| Fixed dual ordering | `scan_mode: fixed_dual` |
| Disable both state modulations | `modulate_c: false`, `modulate_delta: false` |
| Remove pixel bypass | `pixel_bypass: false` |
| Remove wavelet refinement | `wavelet_refinement: false` |
| CSH only | `scan_mode: csh_only` |
| RACS only | `scan_mode: racs_only` |
| Readout modulation only | `modulate_delta: false` |
| Step modulation only | `modulate_c: false` |
| Current structure only | `conditioning: current` |
| Pixel-level scanning | `cluster_size: 1`, `pixel_bypass: false` |

```bash
python -m basicsr.train -opt options/train/CoDSSR_x4.yml --force_yml name=CoDSSR_uniform_x4 network_g:aggregation=uniform
```

## Acknowledgments

The backbone is adapted from [MambaIRv2](https://github.com/csguoh/MambaIR). The training and evaluation code uses a subset of [BasicSR](https://github.com/XPixelGroup/BasicSR) adapted for paired PAM images, tiled inference and structure metrics. [Mamba](https://github.com/state-spaces/mamba) provides the selective scan operator. See [LICENSE](LICENSE).
