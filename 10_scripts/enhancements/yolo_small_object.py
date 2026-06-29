#!/usr/bin/env python3
"""YOLO small-object enhancement helpers.

This module is intentionally non-invasive: it provides reusable CBAM blocks,
WIoU/Shape-IoU losses, and a YAML generator for a P2-head Ultralytics model.
The existing E13/E27 inference files are not modified.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """CBAM channel attention.

    This emphasizes informative crown texture channels, helping YOLO retain
    small-crown cues before the neck aggregates features.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        hidden = max(1, channels // reduction)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=(2, 3), keepdim=True)
        mx = torch.amax(x, dim=(2, 3), keepdim=True)
        return x * self.sigmoid(self.mlp(avg) + self.mlp(mx))


class SpatialAttention(nn.Module):
    """CBAM spatial attention for crown location saliency."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg = torch.mean(x, dim=1, keepdim=True)
        mx = torch.amax(x, dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    """Convolutional Block Attention Module."""

    def __init__(self, channels: int, reduction: int = 16, kernel_size: int = 7) -> None:
        super().__init__()
        self.channel = ChannelAttention(channels, reduction)
        self.spatial = SpatialAttention(kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spatial(self.channel(x))


def _xyxy_parts(boxes: torch.Tensor) -> tuple[torch.Tensor, ...]:
    x1, y1, x2, y2 = boxes.unbind(-1)
    w = (x2 - x1).clamp(min=1e-6)
    h = (y2 - y1).clamp(min=1e-6)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return x1, y1, x2, y2, w, h, cx, cy


def bbox_iou_xyxy(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Vectorized IoU for xyxy boxes."""

    px1, py1, px2, py2, _, _, _, _ = _xyxy_parts(pred)
    tx1, ty1, tx2, ty2, _, _, _, _ = _xyxy_parts(target)
    ix1 = torch.maximum(px1, tx1)
    iy1 = torch.maximum(py1, ty1)
    ix2 = torch.minimum(px2, tx2)
    iy2 = torch.minimum(py2, ty2)
    inter = (ix2 - ix1).clamp(min=0) * (iy2 - iy1).clamp(min=0)
    area_p = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
    area_t = (tx2 - tx1).clamp(min=0) * (ty2 - ty1).clamp(min=0)
    return inter / (area_p + area_t - inter + eps)


def wiou_loss_xyxy(pred: torch.Tensor, target: torch.Tensor, monotonic: bool = False) -> torch.Tensor:
    """Wise-IoU style regression loss.

    The center-distance attention makes small shifts on tiny crowns more costly,
    improving localization and downstream SAM2 boundary quality.
    """

    _, _, _, _, pw, ph, pcx, pcy = _xyxy_parts(pred)
    tx1, ty1, tx2, ty2, tw, th, tcx, tcy = _xyxy_parts(target)
    iou = bbox_iou_xyxy(pred, target)
    cw = (torch.maximum(pred[..., 2], tx2) - torch.minimum(pred[..., 0], tx1)).clamp(min=1e-6)
    ch = (torch.maximum(pred[..., 3], ty2) - torch.minimum(pred[..., 1], ty1)).clamp(min=1e-6)
    center_penalty = torch.exp(((pcx - tcx).pow(2) + (pcy - tcy).pow(2)) / (cw.pow(2) + ch.pow(2) + 1e-7))
    base = center_penalty * (1.0 - iou)
    if not monotonic:
        return base
    size_balance = ((pw / (tw + 1e-7)).log().abs() + (ph / (th + 1e-7)).log().abs()).detach()
    return base * (1.0 + size_balance)


def shape_iou_loss_xyxy(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Shape-IoU inspired loss for dense crown boxes.

    Besides overlap, it penalizes width/height mismatch. This helps SAM2 receive
    boxes whose shape better follows crown extent, usually improving mask IoU.
    """

    _, _, _, _, pw, ph, pcx, pcy = _xyxy_parts(pred)
    tx1, ty1, tx2, ty2, tw, th, tcx, tcy = _xyxy_parts(target)
    iou = bbox_iou_xyxy(pred, target)
    cw = (torch.maximum(pred[..., 2], tx2) - torch.minimum(pred[..., 0], tx1)).clamp(min=1e-6)
    ch = (torch.maximum(pred[..., 3], ty2) - torch.minimum(pred[..., 1], ty1)).clamp(min=1e-6)
    center = ((pcx - tcx).pow(2) / cw.pow(2)) + ((pcy - tcy).pow(2) / ch.pow(2))
    shape = (1.0 - torch.exp(-torch.abs(pw - tw) / torch.maximum(pw, tw))).pow(2)
    shape = shape + (1.0 - torch.exp(-torch.abs(ph - th) / torch.maximum(ph, th))).pow(2)
    return 1.0 - iou + 0.5 * center + 0.5 * shape


def make_p2_model_yaml(base_model: str, output_yaml: Path, nc: int = 1) -> Path:
    """Write a documented P2-head model YAML template.

    Ultralytics model YAML internals vary across YOLOv8/YOLO11/YOLO26 builds.
    This generated template is deliberately marked as a starting point and keeps
    the base model path for traceability. It is safe to edit before training.
    """

    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    text = f"""# E28 P2 small-crown detection model template
# Base model: {base_model}
# Purpose: add a 4x-downsampled P2 detection feature for small eucalyptus crowns.
# Note: adjust channel indices if your local YOLO26/YOLO11 YAML differs.
nc: {nc}
scales:
  n: [0.50, 0.25, 1024]
backbone:
  - [-1, 1, Conv, [64, 3, 2]]
  - [-1, 1, Conv, [128, 3, 2]]      # P2 / 4
  - [-1, 2, C2f, [128, True]]
  - [-1, 1, Conv, [256, 3, 2]]      # P3 / 8
  - [-1, 2, C2f, [256, True]]
  - [-1, 1, Conv, [512, 3, 2]]      # P4 / 16
  - [-1, 2, C2f, [512, True]]
  - [-1, 1, Conv, [1024, 3, 2]]     # P5 / 32
  - [-1, 2, C2f, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]]
head:
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 6], 1, Concat, [1]]
  - [-1, 2, C2f, [512]]
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 4], 1, Concat, [1]]
  - [-1, 2, C2f, [256]]
  - [-1, 1, nn.Upsample, [None, 2, nearest]]
  - [[-1, 2], 1, Concat, [1]]
  - [-1, 2, C2f, [128]]             # P2 small-object head
  - [-1, 1, Conv, [128, 3, 2]]
  - [[-1, 15], 1, Concat, [1]]
  - [-1, 2, C2f, [256]]             # P3
  - [-1, 1, Conv, [256, 3, 2]]
  - [[-1, 12], 1, Concat, [1]]
  - [-1, 2, C2f, [512]]             # P4
  - [-1, 1, Conv, [512, 3, 2]]
  - [[-1, 9], 1, Concat, [1]]
  - [-1, 2, C2f, [1024]]            # P5
  - [[18, 21, 24, 27], 1, Detect, [nc]]
"""
    output_yaml.write_text(text, encoding="utf-8")
    return output_yaml


def load_weights_compatible(model: nn.Module, checkpoint: str | Path) -> dict[str, Any]:
    """Load overlapping checkpoint weights with shape checking.

    This keeps old weights useful after adding P2/CBAM layers: matching tensors
    are loaded, new layers are randomly initialized, and skipped keys are logged.
    """

    ckpt = torch.load(checkpoint, map_location="cpu")
    state = ckpt.get("model", ckpt)
    if hasattr(state, "state_dict"):
        state = state.state_dict()
    model_state = model.state_dict()
    matched = {k: v for k, v in state.items() if k in model_state and tuple(v.shape) == tuple(model_state[k].shape)}
    skipped = sorted(k for k in state.keys() if k not in matched)
    model_state.update(matched)
    model.load_state_dict(model_state, strict=False)
    return {"loaded": len(matched), "skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate E28 YOLO small-object model assets.")
    parser.add_argument("--base-model", default="yolo11n.pt")
    parser.add_argument("--output-yaml", default="02_configs/E28_recall_iou_enhancement_modules/yolo_p2_cbam_template.yaml")
    parser.add_argument("--nc", type=int, default=1)
    parser.add_argument("--report", default="03_runs/crown_E28_recall_iou_enhancement_modules/yolo_small_object_assets.json")
    args = parser.parse_args()
    yaml_path = make_p2_model_yaml(args.base_model, Path(args.output_yaml), nc=args.nc)
    report = {
        "p2_yaml": str(yaml_path),
        "losses": ["wiou_loss_xyxy", "shape_iou_loss_xyxy"],
        "attention": "CBAM",
        "note": "Use this template after verifying local Ultralytics layer indices.",
    }
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
