"""Utilities for safely fine-tuning a paper-aligned WiMoGen checkpoint."""

from pathlib import Path

import torch

from .network import ARCHITECTURE_VERSION


def load_finetune_checkpoint(path, model, model_config, norm_mode, use_filter):
    """Validate and load a checkpoint, returning its normalization statistics."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError("Fine-tune checkpoint must be a WiMoGen checkpoint dictionary")
    if checkpoint.get("architecture_version") != ARCHITECTURE_VERSION:
        raise ValueError(
            f"Checkpoint architecture must be {ARCHITECTURE_VERSION!r}"
        )
    if checkpoint.get("prediction_type") != "epsilon":
        raise ValueError("Fine-tuning requires an epsilon-prediction checkpoint")
    if checkpoint.get("model_config") != model_config:
        raise ValueError("Fine-tune model configuration must match the checkpoint")
    if checkpoint.get("norm_mode") != norm_mode:
        raise ValueError("Fine-tune normalization must match the checkpoint")
    if checkpoint.get("use_filter") != use_filter:
        raise ValueError("Fine-tune preprocessing must match the checkpoint")
    for name in ("state_dict", "csi_mean", "csi_std"):
        if name not in checkpoint:
            raise ValueError(f"Fine-tune checkpoint is missing {name!r}")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    mean = torch.as_tensor(checkpoint["csi_mean"]).float()
    std = torch.as_tensor(checkpoint["csi_std"]).float()
    if mean.shape != (2, 1, 1) or std.shape != (2, 1, 1):
        raise ValueError("Checkpoint CSI statistics must have shape [2, 1, 1]")
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Checkpoint CSI normalization statistics are invalid")
    return checkpoint, mean, std


def freeze_condition_encoders(model):
    """Freeze pretrained image/pose/state feature extraction during adaptation."""
    for name in ("image_enc", "pose_enc", "state_enc", "cond_proj"):
        module = getattr(model, name)
        module.requires_grad_(False)


def keep_condition_encoders_in_eval(model):
    """Prevent frozen BatchNorm layers from changing their running statistics."""
    for name in ("image_enc", "pose_enc", "state_enc", "cond_proj"):
        getattr(model, name).eval()


def trainable_parameters(model):
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("Fine-tuning has no trainable parameters")
    return parameters
