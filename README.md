# SEED: Semantic Embedding Elimination & Decoding

SEED is a physics-gated semantic Neural Radiance Field prototype. It compresses dense semantic feature streams by using a Bloch-sphere-inspired latent trajectory as a soft attention gate over semantic embeddings.

The core gate is:

```text
A_spatial = sigmoid(Z_NeRF * Z_Bloch)
Z_pruned = A_spatial * Z_semantic
```

This repository turns the original exploratory notebook into a small runnable project while preserving the notebook in `notebooks/NERF.ipynb`.

## Architecture

1. **Hull: NeRF Geometry Backbone**
   - Positional encodings map 3D coordinates into a high-frequency latent space.
   - An MLP produces the baseline spatial latent vector `Z_NeRF`.

2. **Embryo: Bloch Phase Encoder**
   - The geometry latent is projected to pseudo-Bloch angles `theta` and `phi`.
   - A continuous phase trajectory is decoded into `Z_Bloch`.

3. **Germination: Sigmoid Selection Gate**
   - `sigmoid(Z_NeRF * Z_Bloch)` forms a smooth spatial mask.
   - Dense semantic features are suppressed before reaching the semantic decoder.

4. **Bloom: Multi-Task Decoders**
   - RGB, depth, semantic features, and sparsity masks are integrated along rays.

## Quick Start

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run a short CPU/GPU smoke test:

```powershell
python .\src\seed_nerf.py --iters 2 --batch-rays 128 --samples 8 --skip-video
```

Run the default tiny NeRF experiment:

```powershell
python .\src\seed_nerf.py
```

The script downloads `tiny_nerf_data.npz` if needed, trains the gated model, writes a qualitative comparison image, and can render a short MP4 trajectory.

## Colab Notebook

Use [notebooks/SEED_Colab_Evaluation.ipynb](C:/Users/Asus/OneDrive/Documents/SEED/notebooks/SEED_Colab_Evaluation.ipynb) for a self-contained Google Colab run. It includes GPU-friendly defaults, mixed precision, visual evaluation, and metrics for PSNR, SSIM, perceptual distance, semantic mIoU proxy, boundary F-score proxy, mask sparsity, compression estimate, and FPS.

Use [notebooks/Bloch_NeRF_TinyNeRF_Metrics_Colab.ipynb](C:/Users/Asus/OneDrive/Documents/SEED/notebooks/Bloch_NeRF_TinyNeRF_Metrics_Colab.ipynb) when you want the direct experiment notebook: it trains **Vanilla TinyNeRF** and **Bloch+NeRF/SEED** on the same TinyNeRF split, compares PSNR, SSIM, LPIPS/perceptual distance, FPS, parameter count, and Bloch gate sparsity, then saves the results as CSV/JSON. The Bloch model includes an index-based sparse evaluation path that decodes only active semantic tokens and reports both dense-eval and sparse-eval FPS.

Use [notebooks/Bloch_Texture_NeRF_Full_Metrics_Colab.ipynb](C:/Users/Asus/OneDrive/Documents/SEED/notebooks/Bloch_Texture_NeRF_Full_Metrics_Colab.ipynb) for the stronger image-quality experiment. This notebook trains **Vanilla TinyNeRF** against a custom **BlochTextureNeRF** where the Bloch phase gate modulates the RGB texture path directly through a gated high-frequency residual. It saves PSNR, SSIM, LPIPS, gradient MAE, edge-region PSNR, gate-edge correlation, FPS, parameters, training histories, comparison panels, and checkpoints.

Use [notebooks/SEED_X_Bloch_Spectral_Router_NeRF_Colab.ipynb](C:/Users/Asus/OneDrive/Documents/SEED/notebooks/SEED_X_Bloch_Spectral_Router_NeRF_Colab.ipynb) for the newest architecture. **SEED-X** uses Bloch phase states as a spectral router over low-, mid-, and high-frequency radiance experts, with edge-aware route supervision. It evaluates whether the high-frequency route learns to align with structure using PSNR, SSIM, LPIPS, gradient MAE, edge-region PSNR, router entropy, high-route active rate, and route-edge correlation.

Use [notebooks/SEED_X_Blender_Full_Benchmark_Colab.ipynb](C:/Users/Asus/OneDrive/Documents/SEED/notebooks/SEED_X_Blender_Full_Benchmark_Colab.ipynb) for the publication benchmark. It verifies the full Blender synthetic dataset at `/content/data/nerf_synthetic`, runs all 8 scenes (`lego`, `drums`, `materials`, `chair`, `hotdog`, `ficus`, `mic`, `ship`), compares Vanilla TinyNeRF against SEED-X and ablations (`No-Bloch`, `No-Edge-Loss`, `Single-Expert`), and saves per-scene metrics, aggregate tables, checkpoints, training histories, heatmaps, route maps, error maps, and qualitative panels.

Recommended first Colab run:

- Runtime: GPU
- `N_ITERS = 500` for a quick sanity check
- `N_ITERS = 1500-3000`, `HIDDEN_DIM = 256`, and `N_SAMPLES = 64` for better qualitative results

## Evaluation Plan

SEED should be evaluated along three axes:

| Axis | Metrics |
| --- | --- |
| Novel view synthesis | PSNR, SSIM, LPIPS |
| Semantic fidelity | mIoU, boundary F-score |
| Bottleneck efficiency | compression ratio, mask sparsity rate, FPS |

Recommended baselines:

| Category | Baselines | SEED hypothesis |
| --- | --- | --- |
| Vanilla radiance fields | TinyNeRF, Instant-NGP | Similar geometry with added semantic rendering at low overhead |
| Dense semantic fields | Semantic-NeRF, LERF | Comparable semantic fidelity with lower memory and cleaner boundaries |
| Quantum/implicit fields | Q-NeRF, QIREN | Phase-space coordinate modeling plus explicit semantic pruning |

Recommended ablations:

- Replace the Bloch stream with a classical MLP projection.
- Compare sigmoid gating against direct latent multiplication.
- Sweep the sparsity regularizer weight `lambda_sparsity`.

## Notes

The original notebook had two issues that are fixed in the script:

- Ray tensors now follow the pose tensor device, avoiding CPU/CUDA mismatch.
- Per-ray semantic features are expanded across depth samples before model evaluation.
