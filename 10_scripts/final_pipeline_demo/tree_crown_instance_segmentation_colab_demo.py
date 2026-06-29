#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""单木树冠实例分割全流程 Colab/Jupyter 可运行示例。

本脚本展示论文主线：

UAV RGB 图像
-> 集成 NWD Loss 的 YOLO 检测框
-> E12 小树/密度感知自适应阈值保留
-> SAM2 Bbox + Positive/Negative Points 框内分割
-> E11 形貌学质检与精修
-> IoU/F1/Recall/Precision/Boundary-F1 自动评估
-> CSV 与可视化结果自动落盘

为了保证在没有真实 YOLO/SAM2 权重的 Jupyter Notebook / Google Colab 中也能一键跑通，
脚本内置 MockYOLO 和 MockSAM2。替换为真实模型时，只需要改 `predict_yolo_boxes`
和 `run_sam2_segmented_masks` 中标注的接口位置。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 0. 全局配置
# =============================================================================

SEED = 2026
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

OUTPUT_DIR = Path(__file__).resolve().parent / "demo_outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 1024
SMALL_BOX_AREA_THRESHOLD = 2860.0  # 来自 E12：预测 bbox_area 的 50th percentile
NORMAL_CONF = 0.20
SMALL_OR_DENSE_CONF = 0.15
SPARSE_CONF = 0.35
DENSITY_RADIUS = 95.0
DENSE_NEIGHBOR_THRESHOLD = 6


# =============================================================================
# 1. NWD Loss：将 bbox 近似为二维高斯后的 Normalized Wasserstein Distance
# =============================================================================


def xyxy_to_cxcywh(boxes: torch.Tensor) -> torch.Tensor:
    """xyxy 格式转 cxcywh。

    boxes: shape [N, 4], columns = x1, y1, x2, y2
    """
    x1, y1, x2, y2 = boxes.unbind(dim=-1)
    w = (x2 - x1).clamp(min=1e-6)
    h = (y2 - y1).clamp(min=1e-6)
    cx = x1 + 0.5 * w
    cy = y1 + 0.5 * h
    return torch.stack([cx, cy, w, h], dim=-1)


def nwd_similarity_loss(
    pred_xyxy: torch.Tensor,
    target_xyxy: torch.Tensor,
    constant: float = 12.8,
    eps: float = 1e-7,
) -> torch.Tensor:
    """计算 NWD Loss。

    文献中常用形式：
        NWD = exp(-sqrt(W2^2(A, B)) / C)

    对矩形框的二维高斯近似可写为：
        W2^2 = (cx1-cx2)^2 + (cy1-cy2)^2 + ((w1-w2)^2 + (h1-h2)^2) / 4

    这里返回 loss = 1 - NWD，越小表示预测框越接近真实框。
    """
    pred = xyxy_to_cxcywh(pred_xyxy.float())
    target = xyxy_to_cxcywh(target_xyxy.float())
    center_dist = (pred[:, 0] - target[:, 0]).pow(2) + (pred[:, 1] - target[:, 1]).pow(2)
    size_dist = ((pred[:, 2] - target[:, 2]).pow(2) + (pred[:, 3] - target[:, 3]).pow(2)) / 4.0
    w2 = center_dist + size_dist
    nwd = torch.exp(-torch.sqrt(w2 + eps) / constant)
    return 1.0 - nwd


def bbox_ciou_loss(pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """简化版 CIoU Loss，用于演示和一键运行。

    真实 Ultralytics 内部已有更完整的 bbox_iou / CIoU 实现。这里实现一个独立版本，
    方便在 Colab 中直接运行。
    """
    px1, py1, px2, py2 = pred_xyxy.unbind(dim=-1)
    tx1, ty1, tx2, ty2 = target_xyxy.unbind(dim=-1)

    inter_x1 = torch.maximum(px1, tx1)
    inter_y1 = torch.maximum(py1, ty1)
    inter_x2 = torch.minimum(px2, tx2)
    inter_y2 = torch.minimum(py2, ty2)
    inter = (inter_x2 - inter_x1).clamp(min=0) * (inter_y2 - inter_y1).clamp(min=0)

    p_area = (px2 - px1).clamp(min=0) * (py2 - py1).clamp(min=0)
    t_area = (tx2 - tx1).clamp(min=0) * (ty2 - ty1).clamp(min=0)
    union = p_area + t_area - inter + eps
    iou = inter / union

    pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
    tcx, tcy = (tx1 + tx2) / 2, (ty1 + ty2) / 2
    rho2 = (pcx - tcx).pow(2) + (pcy - tcy).pow(2)

    cx1 = torch.minimum(px1, tx1)
    cy1 = torch.minimum(py1, ty1)
    cx2 = torch.maximum(px2, tx2)
    cy2 = torch.maximum(py2, ty2)
    c2 = (cx2 - cx1).pow(2) + (cy2 - cy1).pow(2) + eps

    pw = (px2 - px1).clamp(min=eps)
    ph = (py2 - py1).clamp(min=eps)
    tw = (tx2 - tx1).clamp(min=eps)
    th = (ty2 - ty1).clamp(min=eps)
    v = (4 / math.pi**2) * torch.pow(torch.atan(tw / th) - torch.atan(pw / ph), 2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    ciou = iou - rho2 / c2 - alpha * v
    return 1.0 - ciou.clamp(min=-1.0, max=1.0)


class HybridCIoUNWDLoss(nn.Module):
    """YOLO bbox 回归损失融合：Loss = 0.5 * CIoU + 0.5 * NWD。"""

    def __init__(self, nwd_constant: float = 12.8, ciou_weight: float = 0.5, nwd_weight: float = 0.5):
        super().__init__()
        self.nwd_constant = nwd_constant
        self.ciou_weight = ciou_weight
        self.nwd_weight = nwd_weight

    def forward(self, pred_xyxy: torch.Tensor, target_xyxy: torch.Tensor) -> torch.Tensor:
        ciou = bbox_ciou_loss(pred_xyxy, target_xyxy)
        nwd = nwd_similarity_loss(pred_xyxy, target_xyxy, constant=self.nwd_constant)
        return (self.ciou_weight * ciou + self.nwd_weight * nwd).mean()


ULTRALYTICS_LOSS_PATCH_EXAMPLE = r'''
# 这是给真实 Ultralytics YOLOv8/v11 项目使用的示意补丁，不在 demo 中直接 monkey-patch。
# 实际工程中建议复制 Ultralytics 的 BboxLoss 类，在其 bbox 回归处加入 NWD：

from ultralytics.utils.loss import BboxLoss

class BboxLossWithNWD(BboxLoss):
    def __init__(self, reg_max=16, nwd_constant=12.8):
        super().__init__(reg_max=reg_max)
        self.nwd_constant = nwd_constant

    def forward(self, pred_dist, pred_bboxes, anchor_points, target_bboxes,
                target_scores, target_scores_sum, fg_mask):
        # 原 Ultralytics 会计算 CIoU / DFL 等，这里只示意 bbox loss 融合逻辑：
        ciou_loss, dfl_loss = super().forward(
            pred_dist, pred_bboxes, anchor_points, target_bboxes,
            target_scores, target_scores_sum, fg_mask
        )
        nwd_loss = nwd_similarity_loss(
            pred_bboxes[fg_mask],
            target_bboxes[fg_mask],
            constant=self.nwd_constant,
        ).mean()
        box_loss = 0.5 * ciou_loss + 0.5 * nwd_loss
        return box_loss, dfl_loss
'''


# =============================================================================
# 2. 数据结构与 Mock YOLO
# =============================================================================


@dataclass
class DetectionBox:
    """YOLO 检测框统一格式。"""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int = 0
    local_density: int = 0
    is_small_candidate: bool = False
    keep_reason: str = ""

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1 + 1.0) * max(0.0, self.y2 - self.y1 + 1.0)

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x1 + self.x2), 0.5 * (self.y1 + self.y2))

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1 + 1.0)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1 + 1.0)

    def clipped(self, width: int, height: int) -> "DetectionBox":
        self.x1 = float(np.clip(self.x1, 0, width - 1))
        self.x2 = float(np.clip(self.x2, 0, width - 1))
        self.y1 = float(np.clip(self.y1, 0, height - 1))
        self.y2 = float(np.clip(self.y2, 0, height - 1))
        return self


class MockYOLO:
    """没有真实 YOLO 权重时使用的模拟检测器。

    它会基于 mock GT 框生成带偏移和置信度的候选框，并额外加入少量假框。
    真实工程中替换为：
        from ultralytics import YOLO
        model = YOLO("best.pt")
    """

    def __init__(self, jitter: float = 8.0, false_boxes: int = 10):
        self.jitter = jitter
        self.false_boxes = false_boxes

    def predict(self, image: np.ndarray, gt_boxes: list[DetectionBox] | None = None) -> list[DetectionBox]:
        h, w = image.shape[:2]
        boxes: list[DetectionBox] = []
        gt_boxes = gt_boxes or []

        for gt in gt_boxes:
            # 小树更容易低置信，模拟真实场景。
            is_small = gt.area <= SMALL_BOX_AREA_THRESHOLD
            conf_base = 0.18 if is_small else 0.45
            conf = float(np.clip(np.random.normal(conf_base, 0.16), 0.03, 0.98))
            dx1, dy1, dx2, dy2 = np.random.normal(0, self.jitter, size=4)
            box = DetectionBox(gt.x1 + dx1, gt.y1 + dy1, gt.x2 + dx2, gt.y2 + dy2, conf).clipped(w, h)
            boxes.append(box)

        for _ in range(self.false_boxes):
            bw = np.random.uniform(18, 105)
            bh = np.random.uniform(18, 105)
            x1 = np.random.uniform(0, w - bw - 1)
            y1 = np.random.uniform(0, h - bh - 1)
            conf = float(np.random.uniform(0.06, 0.42))
            boxes.append(DetectionBox(x1, y1, x1 + bw, y1 + bh, conf).clipped(w, h))
        return boxes


def predict_yolo_boxes(model, image: np.ndarray, gt_boxes_for_mock: list[DetectionBox] | None = None) -> list[DetectionBox]:
    """YOLO 预测接口。

    真实 Ultralytics YOLO 用法示意：

        results = model.predict(image, conf=0.01, iou=0.70, verbose=False)
        boxes = []
        for b in results[0].boxes:
            x1, y1, x2, y2 = b.xyxy[0].cpu().numpy()
            conf = float(b.conf[0].cpu())
            cls = int(b.cls[0].cpu())
            boxes.append(DetectionBox(x1, y1, x2, y2, conf, cls))

    demo 中为了可运行，使用 MockYOLO.predict。
    """
    if isinstance(model, MockYOLO):
        return model.predict(image, gt_boxes_for_mock)

    # 真实 YOLO 模型接口。
    results = model.predict(image, conf=0.01, iou=0.70, verbose=False)
    boxes: list[DetectionBox] = []
    for b in results[0].boxes:
        x1, y1, x2, y2 = b.xyxy[0].detach().cpu().numpy().tolist()
        conf = float(b.conf[0].detach().cpu())
        cls = int(b.cls[0].detach().cpu())
        boxes.append(DetectionBox(x1, y1, x2, y2, conf, cls))
    return boxes


# =============================================================================
# 3. E12：局部密度感知与小树召回增强
# =============================================================================


class AdaptiveThresholdManager:
    """根据 bbox 大小和局部林分密度自适应调整置信度阈值。

    规则：
    - 小框 bbox_area <= 2860 px：阈值降到 0.15，保护小树召回。
    - 高密度区域：阈值降到 0.15，避免密集冠层中漏检。
    - 低密度空旷区：阈值提高到 0.35，减少噪声误检。
    - 其它普通框：阈值为 0.20。
    """

    def __init__(
        self,
        radius: float = DENSITY_RADIUS,
        dense_neighbor_threshold: int = DENSE_NEIGHBOR_THRESHOLD,
        small_area_threshold: float = SMALL_BOX_AREA_THRESHOLD,
        normal_conf: float = NORMAL_CONF,
        relaxed_conf: float = SMALL_OR_DENSE_CONF,
        sparse_conf: float = SPARSE_CONF,
    ):
        self.radius = radius
        self.dense_neighbor_threshold = dense_neighbor_threshold
        self.small_area_threshold = small_area_threshold
        self.normal_conf = normal_conf
        self.relaxed_conf = relaxed_conf
        self.sparse_conf = sparse_conf

    def compute_density(self, boxes: list[DetectionBox]) -> list[int]:
        centers = np.array([b.center for b in boxes], dtype=np.float32)
        if len(centers) == 0:
            return []

        try:
            from scipy.spatial import KDTree

            tree = KDTree(centers)
            # query_ball_point 包含自身，因此减 1。
            return [len(tree.query_ball_point(c, self.radius)) - 1 for c in centers]
        except Exception:
            # 没有 scipy 时使用朴素 O(N^2) 回退，保证 Colab/Jupyter 一键运行。
            densities = []
            for c in centers:
                dist = np.sqrt(((centers - c) ** 2).sum(axis=1))
                densities.append(int((dist <= self.radius).sum() - 1))
            return densities

    def filter(self, boxes: list[DetectionBox]) -> list[DetectionBox]:
        densities = self.compute_density(boxes)
        kept: list[DetectionBox] = []
        for box, density in zip(boxes, densities):
            box.local_density = int(density)
            box.is_small_candidate = bool(box.area <= self.small_area_threshold)

            if box.is_small_candidate:
                threshold = self.relaxed_conf
                reason = "small_box_relaxed_conf"
            elif density >= self.dense_neighbor_threshold:
                threshold = self.relaxed_conf
                reason = "dense_area_relaxed_conf"
            elif density <= 1:
                threshold = self.sparse_conf
                reason = "sparse_area_strict_conf"
            else:
                threshold = self.normal_conf
                reason = "normal_conf"

            if box.conf >= threshold:
                box.keep_reason = reason
                kept.append(box)
        return kept


# =============================================================================
# 4. SAM2 Bbox + Points 混合提示分割
# =============================================================================


def build_sam2_prompts(box: DetectionBox, image_shape: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """为每个 bbox 生成 SAM2 混合提示。

    - 正点：bbox 几何中心。
    - 负点：bbox 四个角外侧，向外偏移宽高各 10%，作为背景约束。
    """
    h, w = image_shape[:2]
    cx, cy = box.center
    dx = 0.10 * box.width
    dy = 0.10 * box.height
    neg_points = [
        (box.x1 - dx, box.y1 - dy),
        (box.x2 + dx, box.y1 - dy),
        (box.x1 - dx, box.y2 + dy),
        (box.x2 + dx, box.y2 + dy),
    ]
    points = [(cx, cy)] + neg_points
    points = np.array([[np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)] for x, y in points], dtype=np.float32)
    labels = np.array([1, 0, 0, 0, 0], dtype=np.int32)
    bbox = np.array([box.x1, box.y1, box.x2, box.y2], dtype=np.float32)
    return bbox, points, labels


class MockSAM2:
    """没有真实 SAM2 时的模拟分割器。

    它根据 bbox 生成近似椭圆树冠 mask，并用负点提示略微约束外溢。
    """

    def predict(self, image: np.ndarray, box: np.ndarray, point_coords: np.ndarray, point_labels: np.ndarray) -> np.ndarray:
        h, w = image.shape[:2]
        x1, y1, x2, y2 = box.astype(int).tolist()
        mask = np.zeros((h, w), dtype=np.uint8)
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)
        ax = max(4, int((x2 - x1 + 1) * np.random.uniform(0.34, 0.48)))
        ay = max(4, int((y2 - y1 + 1) * np.random.uniform(0.34, 0.48)))
        angle = float(np.random.uniform(0, 180))
        cv2.ellipse(mask, (cx, cy), (ax, ay), angle, 0, 360, 1, -1)

        # 用负点模拟“不要外溢到角外背景”的约束。
        for (px, py), label in zip(point_coords, point_labels):
            if label == 0:
                cv2.circle(mask, (int(px), int(py)), max(3, int(min(ax, ay) * 0.18)), 0, -1)
        return mask.astype(bool)


def run_sam2_segmented_masks(image: np.ndarray, adaptive_boxes: list[DetectionBox], sam2_predictor=None) -> list[np.ndarray]:
    """使用 SAM2 Bbox + Points 混合提示生成实例 mask。

    真实 SAM2 替换位置：

        predictor.set_image(image)
        masks, scores, logits = predictor.predict(
            box=bbox,
            point_coords=points,
            point_labels=labels,
            multimask_output=False,
        )
        mask = masks[0].astype(bool)
    """
    predictor = sam2_predictor or MockSAM2()
    masks: list[np.ndarray] = []
    for box in adaptive_boxes:
        bbox, points, labels = build_sam2_prompts(box, image.shape)
        mask = predictor.predict(image, bbox, points, labels)
        masks.append(mask.astype(bool))
    return masks


# =============================================================================
# 5. E11：二维特征空间质检与形貌学精修
# =============================================================================


def mask_features(mask: np.ndarray, box: DetectionBox) -> dict[str, float]:
    """提取 SAM2 mask 的几何形貌特征。"""
    mask_u8 = mask.astype(np.uint8)
    area = float(mask_u8.sum())
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    perimeter = float(sum(cv2.arcLength(c, True) for c in contours))
    circularity = 4.0 * math.pi * area / (perimeter * perimeter + 1e-7) if perimeter > 0 else 0.0
    box_ratio = area / (box.area + 1e-7)
    return {
        "area": area,
        "circularity": circularity,
        "box_ratio": box_ratio,
        "confidence": float(box.conf),
        "local_density": float(box.local_density),
    }


class MorphologyQualityController:
    """基于二维特征空间的异常检测与形态学精修。

    默认使用 IsolationForest；如果 sklearn 不可用，则退化为硬编码规则。
    """

    def __init__(
        self,
        min_area: float = 80,
        max_area: float = 25000,
        min_circularity: float = 0.08,
        min_box_ratio: float = 0.12,
        max_box_ratio: float = 0.98,
        contamination: float = 0.08,
    ):
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity
        self.min_box_ratio = min_box_ratio
        self.max_box_ratio = max_box_ratio
        self.contamination = contamination

    def _hard_rule_keep(self, feat: dict[str, float]) -> bool:
        if feat["area"] < self.min_area:
            return False
        if feat["area"] > self.max_area:
            return False
        if feat["circularity"] < self.min_circularity:
            return False
        if feat["box_ratio"] < self.min_box_ratio or feat["box_ratio"] > self.max_box_ratio:
            return False
        return True

    def filter_and_refine(self, masks: list[np.ndarray], boxes: list[DetectionBox]) -> tuple[list[np.ndarray], list[dict[str, float]]]:
        feats = [mask_features(m, b) for m, b in zip(masks, boxes)]
        hard_keep = np.array([self._hard_rule_keep(f) for f in feats], dtype=bool)

        if len(feats) >= 10:
            feature_matrix = np.array([[f["area"], f["circularity"]] for f in feats], dtype=np.float32)
            # 面积跨度大，取 log 更稳定。
            feature_matrix[:, 0] = np.log1p(feature_matrix[:, 0])
            try:
                from sklearn.ensemble import IsolationForest

                iso = IsolationForest(contamination=self.contamination, random_state=SEED)
                iso_keep = iso.fit_predict(feature_matrix) == 1
                keep = hard_keep & iso_keep
            except Exception:
                keep = hard_keep
        else:
            keep = hard_keep

        refined_masks: list[np.ndarray] = []
        kept_feats: list[dict[str, float]] = []
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for mask, feat, flag in zip(masks, feats, keep):
            if not flag:
                continue
            mask_u8 = mask.astype(np.uint8)
            # Closing 填补树冠内阴影孔洞，Opening 去除毛刺。
            closed = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, kernel, iterations=1)
            opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel, iterations=1)
            refined_masks.append(opened.astype(bool))
            kept_feats.append(feat)
        return refined_masks, kept_feats


# =============================================================================
# 6. 实例匹配与评测指标：Precision / Recall / F1 / BF1
# =============================================================================


def masks_to_instance_map(masks: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    instance = np.zeros(shape, dtype=np.uint16)
    for idx, mask in enumerate(masks, start=1):
        instance[mask.astype(bool)] = idx
    return instance


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union > 0 else 0.0


def match_instances(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray], iou_thr: float = 0.5) -> tuple[list[tuple[int, int, float]], int, int, int]:
    pairs = []
    for pi, pm in enumerate(pred_masks):
        for gi, gm in enumerate(gt_masks):
            pairs.append((mask_iou(pm, gm), pi, gi))
    pairs.sort(reverse=True, key=lambda x: x[0])
    used_p, used_g = set(), set()
    matches = []
    for iou, pi, gi in pairs:
        if iou < iou_thr or pi in used_p or gi in used_g:
            continue
        used_p.add(pi)
        used_g.add(gi)
        matches.append((pi, gi, iou))
    tp = len(matches)
    fp = len(pred_masks) - tp
    fn = len(gt_masks) - tp
    return matches, tp, fp, fn


def mask_boundary(mask: np.ndarray) -> np.ndarray:
    mask_u8 = mask.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    return (mask_u8 - eroded).astype(bool)


def boundary_f1_score(pred_mask: np.ndarray, gt_mask: np.ndarray, tolerance: int = 3) -> float:
    """Trimap-based Boundary F1。

    逻辑：
    - 提取 pred 与 gt 的边界。
    - 在对方边界周围膨胀 tolerance 像素形成容忍带。
    - pred 边界落在 gt 容忍带内算 boundary precision 命中。
    - gt 边界落在 pred 容忍带内算 boundary recall 命中。
    """
    pred_b = mask_boundary(pred_mask)
    gt_b = mask_boundary(gt_mask)
    if pred_b.sum() == 0 and gt_b.sum() == 0:
        return 1.0
    if pred_b.sum() == 0 or gt_b.sum() == 0:
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1))
    gt_band = cv2.dilate(gt_b.astype(np.uint8), kernel, iterations=1).astype(bool)
    pred_band = cv2.dilate(pred_b.astype(np.uint8), kernel, iterations=1).astype(bool)
    precision = np.logical_and(pred_b, gt_band).sum() / (pred_b.sum() + 1e-7)
    recall = np.logical_and(gt_b, pred_band).sum() / (gt_b.sum() + 1e-7)
    return float(2 * precision * recall / (precision + recall + 1e-7))


def evaluate_image(pred_masks: list[np.ndarray], gt_masks: list[np.ndarray]) -> dict[str, float]:
    matches, tp, fp, fn = match_instances(pred_masks, gt_masks, iou_thr=0.5)
    precision = tp / (tp + fp + 1e-7)
    recall = tp / (tp + fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    bf1_values = [boundary_f1_score(pred_masks[pi], gt_masks[gi]) for pi, gi, _ in matches]
    mean_bf1 = float(np.mean(bf1_values)) if bf1_values else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "BF1": mean_bf1,
    }


# =============================================================================
# 7. Mock 数据生成与可视化落盘
# =============================================================================


def generate_mock_image_and_gt(image_id: int, size: int = IMAGE_SIZE) -> tuple[np.ndarray, list[np.ndarray], list[DetectionBox]]:
    """生成虚拟 UAV RGB 图像、GT mask 和 GT bbox。

    图像里每棵树冠用绿色椭圆模拟，小树和密集树冠都会出现。
    """
    image = np.zeros((size, size, 3), dtype=np.uint8)
    image[:] = (35, 58, 42)
    gt_masks: list[np.ndarray] = []
    gt_boxes: list[DetectionBox] = []

    # 生成一个密集树冠区和一些稀疏树冠。
    centers = []
    for _ in range(42):
        if np.random.rand() < 0.72:
            cx = int(np.random.normal(size * 0.52, size * 0.16))
            cy = int(np.random.normal(size * 0.52, size * 0.16))
        else:
            cx = int(np.random.uniform(80, size - 80))
            cy = int(np.random.uniform(80, size - 80))
        centers.append((np.clip(cx, 35, size - 35), np.clip(cy, 35, size - 35)))

    for cx, cy in centers:
        small = np.random.rand() < 0.35
        ax = int(np.random.uniform(12, 24) if small else np.random.uniform(25, 55))
        ay = int(np.random.uniform(12, 24) if small else np.random.uniform(25, 55))
        angle = float(np.random.uniform(0, 180))
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2.ellipse(mask, (int(cx), int(cy)), (ax, ay), angle, 0, 360, 1, -1)
        color = (
            int(np.random.uniform(45, 85)),
            int(np.random.uniform(105, 175)),
            int(np.random.uniform(45, 85)),
        )
        image[mask.astype(bool)] = color
        gt_masks.append(mask.astype(bool))
        ys, xs = np.where(mask)
        gt_boxes.append(DetectionBox(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()), conf=1.0))

    # 加一点影像噪声，让可视化更像 UAV RGB。
    noise = np.random.normal(0, 8, image.shape).astype(np.int16)
    image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return image, gt_masks, gt_boxes


def overlay_masks(image: np.ndarray, masks: list[np.ndarray], boxes: list[DetectionBox], out_path: Path) -> None:
    overlay = image.copy()
    rng = np.random.default_rng(SEED)
    for mask in masks:
        color = rng.integers(50, 230, size=3, dtype=np.uint8)
        overlay[mask] = (0.55 * overlay[mask] + 0.45 * color).astype(np.uint8)
    for box in boxes:
        cv2.rectangle(
            overlay,
            (int(box.x1), int(box.y1)),
            (int(box.x2), int(box.y2)),
            (255, 80, 40),
            2,
        )
    cv2.imwrite(str(out_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


# =============================================================================
# 8. 主流程：一键自运行
# =============================================================================


def run_pipeline_on_mock_data(num_images: int = 4) -> pd.DataFrame:
    yolo_model = MockYOLO(jitter=9.0, false_boxes=14)
    sam2_model = MockSAM2()
    threshold_manager = AdaptiveThresholdManager()
    quality_controller = MorphologyQualityController()

    rows = []
    for image_idx in range(num_images):
        image, gt_masks, gt_boxes = generate_mock_image_and_gt(image_idx)

        # 1) YOLO 预测候选树冠框。
        raw_boxes = predict_yolo_boxes(yolo_model, image, gt_boxes_for_mock=gt_boxes)

        # 2) E12：局部密度 + 小框低 conf 自适应保留。
        adaptive_boxes = threshold_manager.filter(raw_boxes)

        # 3) SAM2：Bbox + 正负点混合提示分割。
        raw_pred_masks = run_sam2_segmented_masks(image, adaptive_boxes, sam2_model)

        # 4) E11：形貌学质检 + mask 平滑精修。
        refined_masks, kept_features = quality_controller.filter_and_refine(raw_pred_masks, adaptive_boxes)

        # 5) 自动评估。
        metric = evaluate_image(refined_masks, gt_masks)
        metric.update(
            {
                "image_id": f"mock_{image_idx:03d}",
                "raw_yolo_boxes": len(raw_boxes),
                "adaptive_boxes": len(adaptive_boxes),
                "refined_masks": len(refined_masks),
                "small_box_threshold": SMALL_BOX_AREA_THRESHOLD,
            }
        )
        rows.append(metric)

        # 6) 可视化落盘。
        overlay_masks(image, refined_masks, adaptive_boxes, OUTPUT_DIR / f"mock_{image_idx:03d}_refined_masks.png")

        print(
            f"[{image_idx + 1}/{num_images}] "
            f"raw_boxes={len(raw_boxes)} adaptive_boxes={len(adaptive_boxes)} "
            f"refined_masks={len(refined_masks)} F1={metric['F1']:.4f} "
            f"Recall={metric['Recall']:.4f} Precision={metric['Precision']:.4f} BF1={metric['BF1']:.4f}"
        )

    df = pd.DataFrame(rows)
    total_tp = df["TP"].sum()
    total_fp = df["FP"].sum()
    total_fn = df["FN"].sum()
    precision = total_tp / (total_tp + total_fp + 1e-7)
    recall = total_tp / (total_tp + total_fn + 1e-7)
    f1 = 2 * precision * recall / (precision + recall + 1e-7)
    summary = {
        "image_id": "ALL",
        "TP": total_tp,
        "FP": total_fp,
        "FN": total_fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "BF1": df["BF1"].mean(),
        "raw_yolo_boxes": df["raw_yolo_boxes"].sum(),
        "adaptive_boxes": df["adaptive_boxes"].sum(),
        "refined_masks": df["refined_masks"].sum(),
        "small_box_threshold": SMALL_BOX_AREA_THRESHOLD,
    }
    df = pd.concat([df, pd.DataFrame([summary])], ignore_index=True)
    return df


def demo_nwd_loss() -> None:
    """打印一个 NWD + CIoU 融合损失的最小示例，证明函数可运行。"""
    pred = torch.tensor([[10.0, 12.0, 50.0, 58.0], [100.0, 100.0, 150.0, 148.0]])
    gt = torch.tensor([[12.0, 11.0, 52.0, 60.0], [98.0, 102.0, 151.0, 149.0]])
    loss_fn = HybridCIoUNWDLoss()
    loss = loss_fn(pred, gt)
    print(f"NWD + CIoU hybrid bbox loss demo: {loss.item():.6f}")


if __name__ == "__main__":
    print("单木树冠实例分割全流程 demo 开始运行。")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"E12 小树 bbox 面积阈值: {SMALL_BOX_AREA_THRESHOLD}")
    print(f"普通框 conf={NORMAL_CONF}, 小框/密集框 conf={SMALL_OR_DENSE_CONF}, 空旷区 conf={SPARSE_CONF}")
    demo_nwd_loss()

    metrics_df = run_pipeline_on_mock_data(num_images=4)
    metrics_path = OUTPUT_DIR / "final_metrics_summary.csv"
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")

    print("\n最终指标表:")
    print(metrics_df)
    print(f"\n指标 CSV 已保存: {metrics_path}")
    print(f"精修 mask 可视化已保存到: {OUTPUT_DIR}")
