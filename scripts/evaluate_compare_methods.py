#!/usr/bin/env python3
"""Evaluate all comparison methods with the same GT polygons and IoU matching rule."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image


DEFAULT_METHOD_ORDER = ["unet", "deeplabv3plus", "mask_rcnn", "yolo_seg", "sam2_box", "zstreeseg", "ours"]
METHOD_DISPLAY = {
    "unet": "U-Net",
    "deeplabv3plus": "DeepLabV3+",
    "mask_rcnn": "Mask R-CNN",
    "yolo_seg": "YOLO-seg",
    "sam2_box": "SAM2 box",
    "zstreeseg": "ZS-TreeSeg",
    "ours": "Ours",
}


@dataclass
class Instance:
    mask: np.ndarray
    area: int
    bbox: tuple[int, int, int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--iou-threshold", type=float, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def method_order(config: dict[str, Any]) -> list[str]:
    configured = config.get("method_order")
    if configured:
        return [m for m in configured if m in config.get("methods", {})]
    return [m for m in DEFAULT_METHOD_ORDER if m in config.get("methods", {})]


def read_test_images(config: dict[str, Any]) -> list[Path]:
    list_path = Path(config["output"]["dataset_dir"]) / "compare_yolo_seg" / "test.txt"
    if list_path.exists():
        return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = Path(config["test_image_dir"])
    return sorted(image_dir.glob("*.*"))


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
        if stem is None:
            continue
        by_stem.setdefault(stem, []).append(ann)
    return by_stem


def load_pred_instances(anns: list[dict[str, Any]], height: int, width: int) -> list[Instance]:
    instances: list[Instance] = []
    for ann in anns:
        mask = np.zeros((height, width), dtype=np.uint8)
        for poly in ann.get("segmentation", []):
            fill_polygon(mask, poly, 1)
        inst = make_instance(mask)
        if inst is not None:
            instances.append(inst)
    return instances


def boxes_intersect(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[2] < b[0] or b[2] < a[0] or a[3] < b[1] or b[3] < a[1])


def pair_iou_dice(a: Instance, b: Instance) -> tuple[float, float]:
    if not boxes_intersect(a.bbox, b.bbox):
        return 0.0, 0.0
    x1 = max(a.bbox[0], b.bbox[0])
    y1 = max(a.bbox[1], b.bbox[1])
    x2 = min(a.bbox[2], b.bbox[2])
    y2 = min(a.bbox[3], b.bbox[3])
    if x2 < x1 or y2 < y1:
        return 0.0, 0.0
    am = a.mask[y1 : y2 + 1, x1 : x2 + 1]
    bm = b.mask[y1 : y2 + 1, x1 : x2 + 1]
    inter = int(np.logical_and(am, bm).sum())
    if inter <= 0:
        return 0.0, 0.0
    union = a.area + b.area - inter
    iou = inter / union if union > 0 else 0.0
    dice = 2 * inter / (a.area + b.area) if (a.area + b.area) > 0 else 0.0
    return iou, dice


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
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "IoU": float(np.mean(ious)) if ious else 0.0,
        "Dice": float(np.mean(dices)) if dices else 0.0,
        "match_rate": recall,
    }


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def summarize(method: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    tp = int(sum(row["TP"] for row in rows))
    fp = int(sum(row["FP"] for row in rows))
    fn = int(sum(row["FN"] for row in rows))
    matched = [row for row in rows if row["TP"] > 0]
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    weighted_iou_num = sum(row["IoU"] * row["TP"] for row in rows)
    weighted_dice_num = sum(row["Dice"] * row["TP"] for row in rows)
    return {
        "method": METHOD_DISPLAY.get(method, method),
        "method_key": method,
        "images": len(rows),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision": precision,
        "Recall": recall,
        "F1": f1,
        "IoU": safe_div(weighted_iou_num, tp),
        "Dice": safe_div(weighted_dice_num, tp),
        "Match Rate": recall,
        "mean_image_F1": float(np.mean([row["F1"] for row in rows])) if rows else 0.0,
        "gt_instances": int(sum(row["gt_count"] for row in rows)),
        "pred_instances": int(sum(row["pred_count"] for row in rows)),
    }


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    threshold = args.iou_threshold if args.iou_threshold is not None else float(config.get("evaluation", {}).get("iou_threshold", 0.5))
    result_dir = Path(config["output"]["result_dir"])
    table_dir = result_dir / "tables"
    log_dir = result_dir / "logs"
    table_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "evaluate_compare_log.txt"
    logs: list[str] = [f"config={Path(args.config).resolve()}", f"iou_threshold={threshold}"]

    images = read_test_images(config)
    gt_dir = Path(config["test_ann_path"])
    gt_cache: dict[str, list[Instance]] = {}
    image_sizes: dict[str, tuple[int, int]] = {}
    for image_path in images:
        with Image.open(image_path) as im:
            width, height = im.size
        image_sizes[image_path.stem] = (width, height)
        gt_cache[image_path.stem] = load_gt_instances(gt_dir / f"{image_path.stem}.json", height, width)
    logs.append(f"test_images={len(images)}")
    logs.append(f"gt_instances={sum(len(v) for v in gt_cache.values())}")

    per_image_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []
    for method in method_order(config):
        method_cfg = config["methods"].get(method, {})
        pred_json = Path(method_cfg.get("pred_dir", "")) / "predictions.json"
        if not pred_json.exists():
            logs.append(f"SKIP {METHOD_DISPLAY.get(method, method)}: missing {pred_json}")
            continue
        pred_by_stem = load_prediction_json(pred_json)
        method_rows: list[dict[str, Any]] = []
        for image_path in images:
            stem = image_path.stem
            width, height = image_sizes[stem]
            gt_instances = gt_cache[stem]
            pred_instances = load_pred_instances(pred_by_stem.get(stem, []), height, width)
            metrics = match_instances(gt_instances, pred_instances, threshold)
            gt_areas = [inst.area for inst in gt_instances]
            boundary_gt = sum(
                1
                for inst in gt_instances
                if inst.bbox[0] <= 0 or inst.bbox[1] <= 0 or inst.bbox[2] >= width - 1 or inst.bbox[3] >= height - 1
            )
            row = {
                "method": METHOD_DISPLAY.get(method, method),
                "method_key": method,
                "image_id": stem,
                "image_path": str(image_path),
                "gt_count": len(gt_instances),
                "pred_count": len(pred_instances),
                "avg_gt_area": float(np.mean(gt_areas)) if gt_areas else 0.0,
                "min_gt_area": float(np.min(gt_areas)) if gt_areas else 0.0,
                "boundary_gt_count": boundary_gt,
                **metrics,
            }
            per_image_rows.append(row)
            method_rows.append(row)
        summary = summarize(method, method_rows)
        summary_rows.append(summary)
        error_rows.append(
            {
                "method": METHOD_DISPLAY[method],
                "method_key": method,
                "TP": summary["TP"],
                "FP": summary["FP"],
                "FN": summary["FN"],
                "false_positive_count": summary["FP"],
                "missed_gt_count": summary["FN"],
            }
        )
        logs.append(f"OK {METHOD_DISPLAY.get(method, method)}: {pred_json}, TP={summary['TP']}, FP={summary['FP']}, FN={summary['FN']}")

    per_image_df = pd.DataFrame(per_image_rows)
    summary_df = pd.DataFrame(summary_rows)
    error_df = pd.DataFrame(error_rows)
    per_image_path = table_dir / "compare_per_image.csv"
    summary_path = table_dir / "compare_summary.csv"
    xlsx_path = table_dir / "compare_summary.xlsx"
    error_path = table_dir / "compare_error_counts.csv"
    per_image_df.to_csv(per_image_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    error_df.to_csv(error_path, index=False)
    with pd.ExcelWriter(xlsx_path) as writer:
        summary_df.to_excel(writer, sheet_name="summary", index=False)
        error_df.to_excel(writer, sheet_name="error_counts", index=False)
    logs.extend(
        [
            f"per_image={per_image_path}",
            f"summary={summary_path}",
            f"summary_xlsx={xlsx_path}",
            f"error_counts={error_path}",
        ]
    )
    log_path.write_text("\n".join(logs) + "\n", encoding="utf-8")
    print("\n".join(logs))


if __name__ == "__main__":
    main()
