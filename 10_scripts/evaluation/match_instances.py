#!/usr/bin/env python3
"""Utilities for matching predicted and ground-truth instance masks."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image


def load_instance_mask(path: Path) -> np.ndarray:
    return np.array(Image.open(path))


def instance_ids(mask: np.ndarray) -> list[int]:
    ids = np.unique(mask)
    return [int(item) for item in ids if int(item) != 0]


def binary_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    pred_sum = pred.sum()
    gt_sum = gt.sum()
    iou = float(inter / union) if union else 0.0
    dice = float((2 * inter) / (pred_sum + gt_sum)) if (pred_sum + gt_sum) else 0.0
    return iou, dice


def match_instance_masks(
    pred_mask: np.ndarray, gt_mask: np.ndarray, iou_threshold: float = 0.5
) -> tuple[list[dict[str, float | int | str]], dict[str, int]]:
    pred_ids = instance_ids(pred_mask)
    gt_ids = instance_ids(gt_mask)
    candidates: list[tuple[float, float, int, int]] = []
    if pred_ids and gt_ids:
        pred_area = dict(zip(*np.unique(pred_mask[pred_mask > 0], return_counts=True)))
        gt_area = dict(zip(*np.unique(gt_mask[gt_mask > 0], return_counts=True)))
        overlap_pixels = np.logical_and(pred_mask > 0, gt_mask > 0)
        pred_overlap = pred_mask[overlap_pixels].astype(np.int64)
        gt_overlap = gt_mask[overlap_pixels].astype(np.int64)
        if pred_overlap.size:
            base = int(max(gt_ids)) + 1
            pair_keys, intersections = np.unique(pred_overlap * base + gt_overlap, return_counts=True)
            for key, inter in zip(pair_keys, intersections):
                pred_id = int(key // base)
                gt_id = int(key % base)
                union = int(pred_area[pred_id]) + int(gt_area[gt_id]) - int(inter)
                iou = float(inter / union) if union else 0.0
                dice = float((2 * inter) / (int(pred_area[pred_id]) + int(gt_area[gt_id])))
                if iou > 0:
                    candidates.append((iou, dice, pred_id, gt_id))
    candidates.sort(reverse=True, key=lambda item: item[0])

    used_pred: set[int] = set()
    used_gt: set[int] = set()
    rows: list[dict[str, float | int | str]] = []
    for iou, dice, pred_id, gt_id in candidates:
        if iou < iou_threshold or pred_id in used_pred or gt_id in used_gt:
            continue
        used_pred.add(pred_id)
        used_gt.add(gt_id)
        rows.append(
            {
                "gt_instance_id": gt_id,
                "pred_instance_id": pred_id,
                "IoU": round(iou, 6),
                "Dice": round(dice, 6),
                "match_status": "matched",
            }
        )

    for gt_id in gt_ids:
        if gt_id not in used_gt:
            rows.append(
                {
                    "gt_instance_id": gt_id,
                    "pred_instance_id": "",
                    "IoU": 0.0,
                    "Dice": 0.0,
                    "match_status": "missed_gt",
                }
            )
    for pred_id in pred_ids:
        if pred_id not in used_pred:
            rows.append(
                {
                    "gt_instance_id": "",
                    "pred_instance_id": pred_id,
                    "IoU": 0.0,
                    "Dice": 0.0,
                    "match_status": "false_positive",
                }
            )

    counts = {
        "gt_count": len(gt_ids),
        "pred_count": len(pred_ids),
        "matched_count": len(used_gt),
        "missed_count": len(gt_ids) - len(used_gt),
        "false_positive_count": len(pred_ids) - len(used_pred),
    }
    return rows, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-mask", required=True)
    parser.add_argument("--gt-mask", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    args = parser.parse_args()

    rows, _ = match_instance_masks(
        load_instance_mask(Path(args.pred_mask)),
        load_instance_mask(Path(args.gt_mask)),
        iou_threshold=args.iou_threshold,
    )
    fieldnames = ["gt_instance_id", "pred_instance_id", "IoU", "Dice", "match_status"]
    Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output_csv).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
