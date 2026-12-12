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

## Repository Structure

```text
WiMoGen/
├── WiMoGen_Extended_Version.pdf # Full paper and technical appendix
├── main.py                    # Unified command-line entry point (recommended)
├── DitMiniPSNR_TD.py          # Training and validation implementation
├── inference_cpu.py           # CPU-based DDPM inference
├── wimogen/
│   ├── network.py             # DiT architecture and model registry
│   ├── diffusion.py           # Diffusion scheduler
│   ├── preprocessing.py       # Propagation-state and pose filtering
│   ├── normalization.py       # CSI normalization and denormalization
│   ├── physics.py             # Electromagnetic regularization
│   ├── finetune.py            # Checkpoint validation and fine-tuning utilities
│   └── pipeline.py            # CLI orchestration
├── tests/                     # Unit tests and paper-alignment tests
├── requirements.txt           # Runtime dependencies (install PyTorch separately)
├── requirements-dev.txt       # Development and testing dependencies
├── DiTs.yml                   # Original Conda environment specification
└── out/                       # Experiment outputs (generated locally)
```

## Installation

Python 3.10 is recommended. Clone the repository and create an isolated environment:

```bash
git clone https://github.com/xuanyuLawrence/WiMoGen.git
cd WiMoGen
conda create -n wimogen python=3.10 -y
conda activate wimogen
```

Install compatible versions of PyTorch and torchvision according to the CUDA version supported by your machine. For a CPU-only environment, use:

```bash
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

For development and testing, install:

```bash
pip install -r requirements-dev.txt
```

After installation, check the environment using the following command. It tests PyTorch in a separate subprocess to prevent import failures from blocking the main process:

```bash
python main.py doctor
```

> `DiTs.yml` records the original environment, which contains both CPU PyTorch and CUDA runtime libraries. For a new environment, select consistent PyTorch and torchvision builds for your hardware rather than mixing CPU and CUDA wheels.

## Data Format

The dataset root should contain `index.txt`, `images/`, and `json/`:

```text
datasss/
├── index.txt
├── images/
│   ├── sample_0001.png
│   └── sample_0002.png
└── json/
    ├── sample_0001.json
    └── sample_0002.json
```

Each line of `index.txt` contains a sample name, with or without a file extension. The program uses the file stem to locate the corresponding PNG and JSON files:

```text
sample_0001
sample_0002
```

The following abbreviated JSON example illustrates the required structure (the arrays are shortened for readability):

```json
{
  "instruction": [0.0, 0.0, 0.0],
  "state": {
    "rssi": [0.0],
    "phase": [0.0],
    "distance": [0.0],
    "rp": [0.0],
    "ip": [0.0]
  },
  "csi": [
    {"real0": 0.0, "imag0": 0.0}
  ],
  "meta": {
    "scene_id": "scene_1",
    "subject_id": "subject_1",
    "session_id": "session_1",
    "sequence_id": "sequence_1",
    "source": "dataset_name"
  }
}
```

The actual input dimensions and preprocessing requirements are:

- `instruction` must contain **39** elements after flattening.
- Each of the five sequences in `state` must contain **50** elements, giving a tensor shape of `[5, 50]`.
- `csi` must contain **10 × 56 = 560** valid entries, forming a real/imaginary tensor of shape `[2, 10, 56]`.
- Images are converted to RGB and resized to `256 × 256`.
- By default, Butterworth low-pass filtering is applied to propagation-state sequences, and Savitzky–Golay filtering is applied to poses within the same sequence identified by `meta`. Use `--no-filter` to disable filtering.

## Quick Start

View available commands and models:

```bash
python main.py --help
python main.py list-models
```

### Training

```bash
python main.py train \
  --data /path/to/datasss \
  --out ./out/experiment_01 \
  --epochs 250 \
  --batch-size 32 \
  --num-workers 4 \
  --seed 0
```

The default CLI training workflow splits the supplied data into 80% training and 20% validation subsets using a fixed random seed. The default model is `cnn_transformer`, trained with Adam and an exponentially decaying learning rate from `3e-4` to `3e-5`. Evaluation is performed every 50 epochs and at the final epoch. The best checkpoint is selected by validation SSIM.

**Note:** This default CLI split is distinct from the sequence-separated training, validation, and test protocol reported in the paper. Refer to the extended paper for the experimental protocol.

To run experiments with multiple random seeds:

```bash
python main.py train \
  --data /path/to/datasss \
  --out ./out/multi_seed \
  --seeds 0 1 2
```

Individual runs are saved in `seed_0/`, `seed_1/`, and `seed_2/`, with aggregated results in `seed_summary.json`.

### Fine-Tuning

```bash
python main.py finetune \
  --ckpt ./out/best_model_epoch250_ssim20.8806.pt \
  --data /path/to/datasss \
  --out ./out/finetune_01 \
  --epochs 50 \
  --batch-size 16 \
  --lr 3e-5 \
  --final-lr 3e-6 \
  --freeze-encoders
```

Fine-tuning reuses the CSI mean and standard deviation stored in the source checkpoint. The model type, normalization method, filtering settings, and ablation flags must match the checkpoint. Use `--freeze-encoders` to freeze the image, pose, and propagation-state encoders.

### CPU Inference

```bash
python main.py infer \
  --ckpt ./out/best_model_epoch250_ssim20.8806.pt \
  --data /path/to/datasss \
  --out ./out/infer_cpu \
  --batch-size 4 \
  --steps 1000 \
  --seed 0
```

Paper-aligned DDPM sampling requires all 1,000 steps; other values of `--steps` are rejected. This inference entry point runs exclusively on the CPU, so processing an entire dataset may take considerable time. Use the path to your own trained or fine-tuned checkpoint in the examples.

The inference output directory contains:

```text
out/infer_cpu/
├── images/
│   ├── <id>_pred_real.png
│   ├── <id>_pred_imag.png
│   ├── <id>_gt_real.png
│   └── <id>_gt_imag.png
└── json/
    └── <id>.json             # Flattened predictions and ground truth
```

The `validate` command currently uses the same CPU sampling and metric computation workflow as `infer`:

```bash
python main.py validate \
  --ckpt ./out/best_model_epoch250_ssim20.8806.pt \
  --data /path/to/datasss \
  --out ./out/validation
```

## Ablation Studies

Available model variants:

- `cnn_transformer`: the full model.
- `ablation_cnn_transformer`: allows the refiner or Physics FiLM Gate to be disabled.

Example:

```bash
python main.py train \
  --model ablation_cnn_transformer \
  --no-refiner \
  --no-physics-film-gate \
  --data /path/to/datasss \
  --out ./out/ablation
```

During inference or fine-tuning, the model and ablation arguments must match those used to produce the checkpoint.

## Training Outputs

Each training output directory typically contains:

- `best_model_epoch*_ssim2*.pt`: best checkpoints selected by validation SSIM.
- `run_config.json`: model configuration, random seed, learning rates, and data split indices.
- `metrics_log_mini_psnr_dit2.csv`: metrics from successive evaluations.
- `last_metrics.json`: most recent evaluation results.
- `best_metrics.json`: evaluation results corresponding to the best checkpoint.
- Visualizations and temporary evaluation files.

In a previously saved example run, the best checkpoint at epoch 250 achieved SSIM `0.8806`, PSNR `29.6649`, and R² `0.8587`. These values describe an individual experiment, not the aggregate results reported in the paper or guaranteed performance on other data splits or environments.

## Testing

```bash
pytest -q
```

To check the unified CLI without importing PyTorch first, run:

```bash
python main.py --help
python main.py list-models
```

## Troubleshooting

**Unable to load a checkpoint**  
Checkpoints must be generated using the current architecture version `paper_epsilon_v1` and the `epsilon`-prediction formulation. Older files containing only a `state_dict` are incompatible with the current inference format and require retraining with the updated implementation.

**Argument mismatch during fine-tuning or inference**  
Ensure that `--model`, `--norm`, `--no-filter`, `--no-refiner`, and `--no-physics-film-gate` match the training checkpoint.

**PyTorch import hangs or CUDA is unavailable**  
Run `python main.py doctor` and verify that torch and torchvision use compatible CPU or CUDA builds. Reinstall them in a new environment if necessary.

**Out of GPU memory**  
Reduce `--batch-size`. Training automatically uses CUDA when available and otherwise falls back to the CPU. CPU training is typically much slower.
