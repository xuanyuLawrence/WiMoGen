# WiMoGen: Physics-Informed Wireless Signal Generation for Human Motion Perception

This repository contains the WM-DiT implementation of WiMoGen.

## Paper and Supplementary Material

**[Download the extended paper (PDF)](WiMoGen_Extended_Version.pdf)**

The extended version includes the main paper and the full technical appendix, covering implementation details, additional experiments, qualitative demonstrations, and a discussion of deployment considerations and limitations.

WiMoGen is a physics-informed framework that combines digital-twin simulation with diffusion-based generation for motion-conditioned WiFi Channel State Information (CSI) synthesis. Its multimodal Diffusion Transformer (WM-DiT) takes scene images, human pose/instruction vectors, and ray-derived wireless propagation states as conditions and generates the real and imaginary components of complex-valued CSI with an output tensor shape of `[2, 10, 56]`.

## Overview

The current implementation follows the `epsilon`-prediction formulation described in the paper and supports:

- Multimodal conditioning on images, poses, and propagation states.
- A Transformer with memory tokens and physics-aware FiLM modulation.
- 1,000-step DDPM sampling.
- Channel-wise CSI normalization and an optional output refiner.
- Evaluation using MSE, RMSE, MAE, R², SSIM, PSNR, and FID.
- Training from scratch, fine-tuning, CPU inference, multi-seed experiments, and ablation studies.

