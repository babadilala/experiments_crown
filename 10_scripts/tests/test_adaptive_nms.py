#!/usr/bin/env python3
"""Unit tests for E28 adaptive NMS."""

from __future__ import annotations

import sys
from pathlib import Path
import importlib.util

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

MODULE_PATH = ROOT / "10_scripts" / "enhancements" / "adaptive_nms.py"
spec = importlib.util.spec_from_file_location("adaptive_nms", MODULE_PATH)
adaptive_nms = importlib.util.module_from_spec(spec)
assert spec and spec.loader
spec.loader.exec_module(adaptive_nms)
density_aware_soft_nms = adaptive_nms.density_aware_soft_nms
local_density = adaptive_nms.local_density
soft_nms = adaptive_nms.soft_nms


def test_soft_nms_keeps_neighboring_boxes() -> None:
    boxes = np.asarray([[0, 0, 20, 20], [2, 2, 22, 22], [100, 100, 120, 120]], dtype=np.float32)
    scores = np.asarray([0.9, 0.85, 0.8], dtype=np.float32)
    keep, updated = soft_nms(boxes, scores, iou_threshold=0.5, sigma=0.5, score_threshold=0.001)
    assert 0 in keep
    assert 2 in keep
    assert updated[1] < scores[1]


def test_local_density_counts_self_and_neighbors() -> None:
    boxes = np.asarray([[0, 0, 10, 10], [20, 20, 30, 30], [300, 300, 320, 320]], dtype=np.float32)
    counts = local_density(boxes, window_size=100)
    assert counts[0] == 2
    assert counts[2] == 1


def test_density_aware_soft_nms_returns_scores() -> None:
    boxes = np.asarray([[i, i, i + 20, i + 20] for i in range(12)], dtype=np.float32)
    scores = np.linspace(0.9, 0.3, len(boxes), dtype=np.float32)
    keep, updated, density = density_aware_soft_nms(boxes, scores, dense_count_threshold=4)
    assert len(keep) > 0
    assert updated.shape == scores.shape
    assert density.max() > 4


if __name__ == "__main__":
    test_soft_nms_keeps_neighboring_boxes()
    test_local_density_counts_self_and_neighbors()
    test_density_aware_soft_nms_returns_scores()
    print("adaptive_nms tests passed")
