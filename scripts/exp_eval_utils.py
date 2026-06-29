#!/usr/bin/env python3
"""Shared utilities for Exp6/Exp7 evaluation and paper figures."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]


@dataclass
class Instance:
    mask: np.ndarray
    area: int
    bbox: tuple[int, int, int, int]


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def read_images(image_dir: Path) -> list[Path]:
    if not image_dir or not image_dir.exists():
        return []
    images: list[Path] = []
    for ext in IMAGE_EXTS:
        images.extend(image_dir.glob(f"*{ext}"))
        images.extend(image_dir.glob(f"*{ext.upper()}"))
    return sorted(set(images))


def fill_polygon(mask: np.ndarray, polygon: list[Any], value: int = 1) -> None:
    pts = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
    if len(pts) < 3:
        return
    h, w = mask.shape[:2]
    pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
    cv2.fillPoly(mask, [pts.astype(np.int32)], value)


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return (0, 0, -1, -1)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))


def make_instance(mask: np.ndarray) -> Instance | None:
    area = int(mask.sum())
    if area <= 0:
        return None
    return Instance(mask=mask.astype(bool), area=area, bbox=bbox_from_mask(mask))


def load_gt_instances(gt_path: Path, height: int, width: int) -> list[Instance]:
    if not gt_path.exists():
        return []
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    instances: list[Instance] = []
    for item in data.get("instances", []):
        poly = item.get("polygon", [])
        mask = np.zeros((height, width), dtype=np.uint8)
        fill_polygon(mask, poly, 1)
        inst = make_instance(mask)
        if inst is not None:
            instances.append(inst)
    return instances


def load_prediction_json(path: Path) -> dict[str, list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    id_to_stem: dict[int, str] = {}
    for image in data.get("images", []):
        stem = Path(image.get("source_path") or image.get("file_name", "")).stem
        id_to_stem[int(image["id"])] = stem
    by_stem: dict[str, list[dict[str, Any]]] = {}
    for ann in data.get("annotations", []):
        stem = id_to_stem.get(int(ann["image_id"]))
        if stem is not None:
            by_stem.setdefault(stem, []).append(ann)
    return by_stem


def anns_to_instances(anns: list[dict[str, Any]], height: int, width: int) -> list[Instance]:
    instances: list[Instance] = []
    for ann in anns:
        mask = np.zeros((height, width), dtype=np.uint8)
        for poly in ann.get("segmentation", []):
            fill_polygon(mask, poly, 1)
        inst = make_instance(mask)
        if inst is not None:
            instances.append(inst)
    return instances


def labels_from_mask_file(path: Path) -> np.ndarray:
    arr = np.asarray(Image.open(path))
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    arr = arr.astype(np.int32)
    unique = set(np.unique(arr).tolist())
    if unique.issubset({0, 1, 255}):
        binary = (arr > 0).astype(np.uint8)
        _, labels = cv2.connectedComponents(binary, connectivity=8)
        return labels.astype(np.int32)
    return arr


def labels_to_instances(labels: np.ndarray) -> list[Instance]:
    instances: list[Instance] = []
    for inst_id in [int(v) for v in np.unique(labels) if int(v) != 0]:
        inst = make_instance(labels == inst_id)
        if inst is not None:
            instances.append(inst)
    return instances


def load_pred_instances(pred_dir: Path, stem: str, height: int, width: int, pred_json_cache: dict[str, list[dict[str, Any]]] | None = None) -> list[Instance]:
    if pred_json_cache is not None:
        return anns_to_instances(pred_json_cache.get(stem, []), height, width)
    for folder in ["instance_masks", "masks", "binary_masks"]:
        path = pred_dir / folder / f"{stem}.png"
        if path.exists():
            labels = labels_from_mask_file(path)
            return labels_to_instances(labels)
    return []


def boxes_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def pair_iou_dice(a: Instance, b: Instance) -> tuple[float, float]:
    if not boxes_intersect(a.bbox, b.bbox):
        return 0.0, 0.0
    x1, y1 = max(a.bbox[0], b.bbox[0]), max(a.bbox[1], b.bbox[1])
    x2, y2 = min(a.bbox[2], b.bbox[2]), min(a.bbox[3], b.bbox[3])
    if x2 < x1 or y2 < y1:
        return 0.0, 0.0
    am = a.mask[y1 : y2 + 1, x1 : x2 + 1]
    bm = b.mask[y1 : y2 + 1, x1 : x2 + 1]
    inter = int(np.logical_and(am, bm).sum())
    if inter <= 0:
        return 0.0, 0.0
    union = a.area + b.area - inter
    return safe_div(inter, union), safe_div(2 * inter, a.area + b.area)


def match_instances(gt_instances: list[Instance], pred_instances: list[Instance], threshold: float) -> dict[str, Any]:
    candidates: list[tuple[float, float, int, int]] = []
    for gi, gt in enumerate(gt_instances):
        for pi, pred in enumerate(pred_instances):
            iou, dice = pair_iou_dice(gt, pred)
            if iou >= threshold:
                candidates.append((iou, dice, gi, pi))
    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    ious: list[float] = []
    dices: list[float] = []
    for iou, dice, gi, pi in candidates:
        if gi in matched_gt or pi in matched_pred:
            continue
        matched_gt.add(gi)
        matched_pred.add(pi)
        ious.append(iou)
        dices.append(dice)
    tp = len(ious)
    fp = max(0, len(pred_instances) - tp)
    fn = max(0, len(gt_instances) - tp)
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "IoU": float(np.mean(ious)) if ious else 0.0,
        "Dice": float(np.mean(dices)) if dices else 0.0,
        "Match Rate": recall,
    }


def summarize_rows(name: str, key: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = int(sum(r["TP"] for r in rows))
    fp = int(sum(r["FP"] for r in rows))
    fn = int(sum(r["FN"] for r in rows))
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "method": name,
        "method_key": key,
        "images": len(rows),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "IoU": safe_div(sum(r["IoU"] * r["TP"] for r in rows), tp),
        "Dice": safe_div(sum(r["Dice"] * r["TP"] for r in rows), tp),
        "Match Rate": recall,
        "mean_image_F1": float(np.mean([r["F1"] for r in rows])) if rows else 0.0,
        "gt_instances": int(sum(r["gt_count"] for r in rows)),
        "pred_instances": int(sum(r["pred_count"] for r in rows)),
    }


def evaluate_dataset(
    image_dir: Path,
    ann_dir: Path,
    pred_dir: Path,
    threshold: float,
    method_name: str,
    method_key: str,
    dataset_name: str = "source",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    images = read_images(image_dir)
    pred_json_cache = load_prediction_json(pred_dir / "predictions.json") if (pred_dir / "predictions.json").exists() else None
    rows: list[dict[str, Any]] = []
    for image_path in images:
        with Image.open(image_path) as im:
            width, height = im.size
        gt_instances = load_gt_instances(ann_dir / f"{image_path.stem}.json", height, width)
        pred_instances = load_pred_instances(pred_dir, image_path.stem, height, width, pred_json_cache)
        metrics = match_instances(gt_instances, pred_instances, threshold)
        gt_areas = [inst.area for inst in gt_instances]
        boundary_gt = sum(1 for inst in gt_instances if inst.bbox[0] <= 0 or inst.bbox[1] <= 0 or inst.bbox[2] >= width - 1 or inst.bbox[3] >= height - 1)
        rows.append(
            {
                "dataset": dataset_name,
                "method": method_name,
                "method_key": method_key,
                "image_id": image_path.stem,
                "image_path": str(image_path),
                "gt_count": len(gt_instances),
                "pred_count": len(pred_instances),
                "avg_gt_area": float(np.mean(gt_areas)) if gt_areas else 0.0,
                "boundary_gt_count": boundary_gt,
                **metrics,
            }
        )
    summary = summarize_rows(method_name, method_key, rows)
    summary["dataset"] = dataset_name
    return rows, summary


def gt_instance_mask(gt_path: Path, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint16)
    if not gt_path.exists():
        return mask
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    idx = 1
    for item in data.get("instances", []):
        before = mask.copy()
        fill_polygon(mask, item.get("polygon", []), idx)
        if np.any(mask != before):
            idx += 1
    return mask


def method_instance_mask(pred_dir: Path, stem: str, height: int, width: int) -> np.ndarray:
    for folder in ["instance_masks", "masks", "binary_masks"]:
        path = pred_dir / folder / f"{stem}.png"
        if path.exists():
            return labels_from_mask_file(path).astype(np.uint16)
    if (pred_dir / "predictions.json").exists():
        by_stem = load_prediction_json(pred_dir / "predictions.json")
        labels = np.zeros((height, width), dtype=np.uint16)
        for idx, ann in enumerate(by_stem.get(stem, []), start=1):
            temp = np.zeros((height, width), dtype=np.uint8)
            for poly in ann.get("segmentation", []):
                fill_polygon(temp, poly, 1)
            labels[temp > 0] = idx
        return labels
    return np.zeros((height, width), dtype=np.uint16)


def overlay_instances(image: np.ndarray, mask: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    out = image.copy().astype(np.float32)
    rng = np.random.default_rng(2026)
    for idx in [v for v in np.unique(mask) if v != 0]:
        color = rng.integers(30, 240, size=3).astype(np.float32)
        region = mask == idx
        out[region] = (1 - alpha) * out[region] + alpha * color
    return np.clip(out, 0, 255).astype(np.uint8)


def save_excel(path: Path, sheets: dict[str, pd.DataFrame]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path) as writer:
        for name, df in sheets.items():
            df.to_excel(writer, sheet_name=name[:31], index=False)
