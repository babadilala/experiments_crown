#!/usr/bin/env python3
"""Unit tests for learned false-positive filter helpers."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "10_scripts" / "enhancements" / "learned_fp_filter.py"
spec = importlib.util.spec_from_file_location("learned_fp_filter", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
assert spec and spec.loader
try:
    spec.loader.exec_module(mod)
except ModuleNotFoundError as exc:
    if exc.name == "torch":
        print("learned_fp_filter tests skipped: PyTorch is not installed in this interpreter")
        sys.exit(0)
    raise


def test_mask_iou() -> None:
    a = np.zeros((10, 10), dtype=bool)
    b = np.zeros((10, 10), dtype=bool)
    a[:5, :5] = True
    b[:5, :5] = True
    assert mod.mask_iou(a, b) == 1.0


def test_crop_patch_shape() -> None:
    image = np.zeros((50, 60, 3), dtype=np.uint8)
    patch = mod.crop_patch(image, {"x1": 5, "y1": 4, "x2": 20, "y2": 30}, 64)
    assert patch.shape == (64, 64, 3)


def test_classifier_forward() -> None:
    model = mod.PatchClassifier()
    import torch

    y = model(torch.zeros(2, 3, 64, 64))
    assert tuple(y.shape) == (2,)


if __name__ == "__main__":
    test_mask_iou()
    test_crop_patch_shape()
    test_classifier_forward()
    print("learned_fp_filter tests passed")
