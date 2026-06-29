#!/usr/bin/env python3
"""NWD bbox regression loss patch for Ultralytics YOLO.

This module does not edit site-packages. It monkey-patches
`ultralytics.utils.loss.BboxLoss` before the YOLO trainer builds its criterion.

Target Ultralytics version tested locally: 8.4.37.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


NWD_CONSTANT = 12.8
CIOU_WEIGHT = 0.5
NWD_WEIGHT = 0.5


def nwd_loss_xyxy(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor, constant: float = 12.8) -> torch.Tensor:
    """Return 1 - NWD for xyxy boxes.

    Boxes are treated as 2D Gaussian distributions. For horizontal rectangles,
    a practical Wasserstein distance approximation is:

        W2^2 = (cx1-cx2)^2 + (cy1-cy2)^2 + ((w1-w2)^2 + (h1-h2)^2) / 4
        NWD = exp(-sqrt(W2^2) / C)

    The returned loss is `1 - NWD`, so lower is better.
    """
    px1, py1, px2, py2 = pred_xyxy.unbind(-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(-1)
    pw = (px2 - px1).clamp(min=1e-6)
    ph = (py2 - py1).clamp(min=1e-6)
    tw = (tx2 - tx1).clamp(min=1e-6)
    th = (ty2 - ty1).clamp(min=1e-6)
    pcx = px1 + 0.5 * pw
    pcy = py1 + 0.5 * ph
    tcx = tx1 + 0.5 * tw
    tcy = ty1 + 0.5 * th
    center_dist = (pcx - tcx).pow(2) + (pcy - tcy).pow(2)
    size_dist = ((pw - tw).pow(2) + (ph - th).pow(2)) / 4.0
    nwd = torch.exp(-torch.sqrt(center_dist + size_dist + 1e-7) / constant)
    return 1.0 - nwd


class BboxLossWithNWD(nn.Module):
    """Pickle-safe Ultralytics bbox loss with CIoU + NWD.

    This class must live at module top level. If it is defined inside the
    patch function, PyTorch fails when saving checkpoints because local classes
    are not pickleable.
    """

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
        from ultralytics.utils.metrics import bbox_iou
        from ultralytics.utils.tal import bbox2dist

        weight = target_scores.sum(-1)[fg_mask].view(-1, 1)
        pred_fg = pred_bboxes[fg_mask]
        target_fg = target_bboxes[fg_mask]

        iou = bbox_iou(pred_fg, target_fg, xywh=False, CIoU=True).view(-1, 1)
        ciou_loss = 1.0 - iou
        nwd_loss = nwd_loss_xyxy(pred_fg, target_fg, constant=NWD_CONSTANT).view(-1, 1)
        box_loss = CIOU_WEIGHT * ciou_loss + NWD_WEIGHT * nwd_loss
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
            loss_dfl = (
                F.l1_loss(pred_dist[fg_mask], target_ltrb[fg_mask], reduction="none").mean(-1, keepdim=True)
                * weight
            )
            loss_dfl = loss_dfl.sum() / target_scores_sum
        return loss_iou, loss_dfl


def patch_ultralytics_bbox_loss(nwd_constant: float = 12.8, ciou_weight: float = 0.5, nwd_weight: float = 0.5) -> None:
    """Patch Ultralytics BboxLoss to use CIoU+NWD.

    The original BboxLoss returns `(loss_iou, loss_dfl)`. This patched version
    keeps the DFL term unchanged and replaces the bbox regression part with:

        box_loss = ciou_weight * CIoU_loss + nwd_weight * NWD_loss

    Call this before constructing `YOLO(model_path)` for training.
    """
    global NWD_CONSTANT, CIOU_WEIGHT, NWD_WEIGHT

    import ultralytics.utils.loss as loss_mod

    NWD_CONSTANT = nwd_constant
    CIOU_WEIGHT = ciou_weight
    NWD_WEIGHT = nwd_weight
    loss_mod.BboxLoss = BboxLossWithNWD
    print(
        "[NWD patch] ultralytics.utils.loss.BboxLoss -> BboxLossWithNWD "
        f"(ciou_weight={ciou_weight}, nwd_weight={nwd_weight}, nwd_constant={nwd_constant})",
        flush=True,
    )
