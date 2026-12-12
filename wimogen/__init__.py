"""WiMoGen package.

Torch-backed objects are loaded on first access.  Keeping package import light
is important because the CLI doctor must also work when PyTorch is broken.
"""
from __future__ import annotations

from importlib import import_module

__all__ = ["SimpleDiTMLP", "build_model", "normalize_csi", "denormalize_csi"]


def __getattr__(name: str):
    if name in ("SimpleDiTMLP", "build_model"):
        return getattr(import_module(".network", __name__), name)
    if name in ("normalize_csi", "denormalize_csi"):
        return getattr(import_module(".normalization", __name__), name)
    raise AttributeError(name)
