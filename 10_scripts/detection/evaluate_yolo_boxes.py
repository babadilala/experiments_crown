#!/usr/bin/env python3
"""Evaluate YOLO predicted boxes against benchmark boxes and summarize box quality."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-bbox-dir", default="01_data/benchmark_v1/bboxes")
    parser.add_argument("--pred-bbox-dir", default="04_predictions/E04_yolo_detection_baseline/bboxes")
    parser.add_argument("--metrics-dir", default="05_metrics/E04_yolo_detection")
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--area-ratio-small", type=float, default=0.80)
    parser.add_argument("--area-ratio-large", type=float, default=1.25)
    parser.add_argument("--center-shift-threshold", type=float, default=0.20)
    parser.add_argument("--class-agnostic", action="store_true", help="Ignore class IDs during matching; useful for downstream SAM box prompts.")
    return parser.parse_args()


def class_id(item: dict) -> int:
    label = str(item.get("label", "")).lower()
    return 1 if int(item.get("class_id", -1)) == 1 or "truncated" in label or bool(item.get("is_truncated")) else 0


def box_xyxy(item: dict) -> np.ndarray:
    b = item["bbox"]
    return np.array([float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])], dtype=float)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1 + 1.0) * max(0.0, y2 - y1 + 1.0)
    area_a = max(0.0, a[2] - a[0] + 1.0) * max(0.0, a[3] - a[1] + 1.0)
    area_b = max(0.0, b[2] - b[0] + 1.0) * max(0.0, b[3] - b[1] + 1.0)
    denom = area_a + area_b - inter
    return inter / denom if denom > 0 else 0.0


def center_shift(pred: np.ndarray, gt: np.ndarray) -> float:
    pc = np.array([(pred[0] + pred[2]) / 2.0, (pred[1] + pred[3]) / 2.0])
    gc = np.array([(gt[0] + gt[2]) / 2.0, (gt[1] + gt[3]) / 2.0])
    diag = np.linalg.norm([gt[2] - gt[0] + 1.0, gt[3] - gt[1] + 1.0])
    return float(np.linalg.norm(pc - gc) / diag) if diag > 0 else 0.0


def area_ratio(pred: np.ndarray, gt: np.ndarray) -> float:
    pa = max(0.0, pred[2] - pred[0] + 1.0) * max(0.0, pred[3] - pred[1] + 1.0)
    ga = max(0.0, gt[2] - gt[0] + 1.0) * max(0.0, gt[3] - gt[1] + 1.0)
    return float(pa / ga) if ga > 0 else 0.0


def load_items(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("boxes", [])


def match_image(gt_items: list[dict], pred_items: list[dict], thr: float, class_agnostic: bool) -> tuple[list[dict], list[int], list[int]]:
    pairs = []
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    candidates = []
    for pi, pred in enumerate(pred_items):
        for gi, gt in enumerate(gt_items):
            if not class_agnostic and class_id(pred) != class_id(gt):
                continue
            candidates.append((iou(box_xyxy(pred), box_xyxy(gt)), pi, gi))
    for score, pi, gi in sorted(candidates, reverse=True):
        if score < thr or pi in used_pred or gi in used_gt:
            continue
        used_pred.add(pi)
        used_gt.add(gi)
        pred_box = box_xyxy(pred_items[pi])
        gt_box = box_xyxy(gt_items[gi])
        pairs.append(
            {
                "pred_index": pi,
                "gt_index": gi,
                "class_id": class_id(gt_items[gi]),
                "iou": score,
                "confidence": pred_items[pi].get("confidence", ""),
                "area_ratio": area_ratio(pred_box, gt_box),
                "center_shift": center_shift(pred_box, gt_box),
                "gt_truncated": int(class_id(gt_items[gi]) == 1),
            }
        )
    missed = [i for i in range(len(gt_items)) if i not in used_gt]
    false_pos = [i for i in range(len(pred_items)) if i not in used_pred]
    return pairs, missed, false_pos


def main() -> None:
    args = parse_args()
    gt_dir = Path(args.gt_bbox_dir)
    pred_dir = Path(args.pred_bbox_dir)
    metrics_dir = Path(args.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    per_image_rows = []
    per_instance_rows = []
    totals = defaultdict(float)
    suffix = "_agnostic" if args.class_agnostic else ""
    for gt_path in sorted(gt_dir.glob("*.json")):
        image_id = gt_path.stem
        gt_items = load_items(gt_path)
        pred_items = load_items(pred_dir / gt_path.name)
        pairs, missed, false_pos = match_image(gt_items, pred_items, args.iou_threshold, args.class_agnostic)
        tp = len(pairs)
        fp = len(false_pos)
        fn = len(missed)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        small = sum(1 for p in pairs if p["area_ratio"] < args.area_ratio_small)
        large = sum(1 for p in pairs if p["area_ratio"] > args.area_ratio_large)
        shifted = sum(1 for p in pairs if p["center_shift"] > args.center_shift_threshold)
        per_image_rows.append(
            {
                "image_id": image_id,
                "gt_count": len(gt_items),
                "pred_count": len(pred_items),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "Precision": precision,
                "Recall": recall,
                "F1": f1,
                "mean_iou": np.mean([p["iou"] for p in pairs]) if pairs else 0.0,
                "box_too_small": small,
                "box_too_large": large,
                "box_shifted": shifted,
            }
        )
        for p in pairs:
            p["image_id"] = image_id
            p["match_status"] = "matched"
            per_instance_rows.append(p)
        for gi in missed:
            per_instance_rows.append({"image_id": image_id, "gt_index": gi, "class_id": class_id(gt_items[gi]), "match_status": "missed"})
        for pi in false_pos:
            per_instance_rows.append({"image_id": image_id, "pred_index": pi, "class_id": class_id(pred_items[pi]), "match_status": "false_positive", "confidence": pred_items[pi].get("confidence", "")})
        totals["gt"] += len(gt_items)
        totals["pred"] += len(pred_items)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["small"] += small
        totals["large"] += large
        totals["shifted"] += shifted

    precision = totals["tp"] / (totals["tp"] + totals["fp"]) if totals["tp"] + totals["fp"] else 0.0
    recall = totals["tp"] / (totals["tp"] + totals["fn"]) if totals["tp"] + totals["fn"] else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    matched_ious = [float(r.get("iou", 0)) for r in per_instance_rows if r.get("match_status") == "matched"]
    summary_rows = [
        {
            "experiment_id": "E04_yolo_detection_baseline",
            "method": "YOLO detect",
            "dataset": "benchmark_v1",
            "matching": "class_agnostic" if args.class_agnostic else "class_aware",
            "gt_count": int(totals["gt"]),
            "pred_count": int(totals["pred"]),
            "tp": int(totals["tp"]),
            "fp": int(totals["fp"]),
            "fn": int(totals["fn"]),
            "Precision": precision,
            "Recall": recall,
            "F1": f1,
            "mean_matched_iou": np.mean(matched_ious) if matched_ious else 0.0,
            "box_too_small": int(totals["small"]),
            "box_too_large": int(totals["large"]),
            "box_shifted": int(totals["shifted"]),
            "note": "custom IoU matching against benchmark bbox JSON; mAP is produced by YOLO val in runtime_summary.csv when training runs",
        }
    ]

    outputs = [
        (metrics_dir / f"E04_yolo_detection_summary{suffix}.csv", summary_rows),
        (metrics_dir / f"E04_yolo_detection_per_image{suffix}.csv", per_image_rows),
        (metrics_dir / f"E04_yolo_detection_per_instance{suffix}.csv", per_instance_rows),
    ]
    for path, rows in outputs:
        with path.open("w", newline="", encoding="utf-8") as f:
            fieldnames = sorted({key for row in rows for key in row.keys()}) if rows else ["empty"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"summary: {metrics_dir / f'E04_yolo_detection_summary{suffix}.csv'}")
    print(f"precision: {precision:.6f}")
    print(f"recall: {recall:.6f}")
    print(f"f1: {f1:.6f}")


if __name__ == "__main__":
    main()
