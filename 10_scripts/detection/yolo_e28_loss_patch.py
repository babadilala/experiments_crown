#!/usr/bin/env python3
"""WIoU/Shape-IoU bbox loss patch for Ultralytics YOLO."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("yolo_small_object", ROOT / "10_scripts" / "enhancements" / "yolo_small_object.py")
yolo_small_object = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(yolo_small_object)

LOSS_KIND = "shape_iou"
WIOU_MONOTONIC = False


class BboxLossE28(nn.Module):
    """Ultralytics-compatible bbox loss with WIoU or Shape-IoU."""

    def __init__(self, reg_max: int = 16):
        super().__init__()
        from ultralytics.utils.loss import DFLoss

        self.dfl_loss = DFLoss(reg_max) if reg_max > 1 else None

    def forward(
        self,
        pred_dist: torch.Tensor,
        pred_bboxes: torch.Tensor,
        anchor_points: torch.Tensor,
        target_bboxes: torch.Tensor,
        target_scores: torch.Tensor,
        target_scores_sum: torch.Tensor,
        fg_mask: torch.Tensor,
        imgsz: torch.Tensor,
        stride: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from ultralytics.utils.tal import bbox2dist

        weight = target_scores.sum(-1)[fg_mask].view(-1, 1)
        pred_fg = pred_bboxes[fg_mask]
        target_fg = target_bboxes[fg_mask]
        if LOSS_KIND == "wiou":
            box_loss = yolo_small_object.wiou_loss_xyxy(pred_fg, target_fg, monotonic=WIOU_MONOTONIC).view(-1, 1)
        elif LOSS_KIND == "shape_iou":
            box_loss = yolo_small_object.shape_iou_loss_xyxy(pred_fg, target_fg).view(-1, 1)
        else:
            raise ValueError(f"Unsupported E28 bbox loss: {LOSS_KIND}")
        loss_iou = (box_loss * weight).sum() / target_scores_sum

        if self.dfl_loss:
            target_ltrb = bbox2dist(anchor_points, target_bboxes, self.dfl_loss.reg_max - 1)
            loss_dfl = self.dfl_loss(pred_dist[fg_mask].view(-1, self.dfl_loss.reg_max), target_ltrb[fg_mask]) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        else:
            target_ltrb = bbox2dist(anchor_points, target_bboxes)
            target_ltrb = target_ltrb * stride
            target_ltrb[..., 0::2] /= imgsz[1]
            target_ltrb[..., 1::2] /= imgsz[0]
            pred_dist = pred_dist * stride
            pred_dist[..., 0::2] /= imgsz[1]
            pred_dist[..., 1::2] /= imgsz[0]
            loss_dfl = F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True) * weight
            loss_dfl = loss_dfl.sum() / target_scores_sum
        return loss_iou, loss_dfl


def patch_ultralytics_e28_bbox_loss(loss_kind: str = "shape_iou", wiou_monotonic: bool = False) -> None:
    global LOSS_KIND, WIOU_MONOTONIC

    import ultralytics.utils.loss as loss_mod

    LOSS_KIND = loss_kind
    WIOU_MONOTONIC = wiou_monotonic
    loss_mod.BboxLoss = BboxLossE28
    print(f"[E28 loss patch] BboxLoss -> {loss_kind}, wiou_monotonic={wiou_monotonic}", flush=True)
