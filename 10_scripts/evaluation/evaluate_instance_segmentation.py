#!/usr/bin/env python3
"""Evaluate predicted instance masks against benchmark_v1 ground truth masks."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from match_instances import load_instance_mask, match_instance_masks


SUMMARY_FIELDS = [
    "experiment_id",
    "method",
    "dataset",
    "box_strategy",
    "model",
    "IoU",
    "Dice",
    "Precision",
    "Recall",
    "F1",
    "match_rate",
    "truncation_errors",
    "adhesion_errors",
    "note",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--dataset", default="benchmark_v1")
    parser.add_argument("--box-strategy", required=True)
    parser.add_argument("--model", default="sam2")
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--gt-mask-dir", default="01_data/benchmark_v1/gt_masks")
    parser.add_argument("--gt-polygon-dir", default="01_data/benchmark_v1/gt_polygons")
    parser.add_argument("--test-list", default="01_data/benchmark_v1/test_image_list.txt")
    parser.add_argument("--output-dir", default="05_metrics/E01_box_guidance")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    return parser.parse_args()


def read_test_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def gt_flags(gt_polygon_path: Path) -> dict[int, dict[str, bool]]:
    if not gt_polygon_path.exists():
        return {}
    data = json.loads(gt_polygon_path.read_text(encoding="utf-8"))
    flags = {}
    for item in data.get("instances", []):
        instance_id = int(item.get("instance_id"))
        label = str(item.get("label", item.get("normalized_label", ""))).lower()
        flags[instance_id] = {
            "is_truncated": bool(item.get("is_truncated")) or "truncated" in label,
            "is_adhesion": "adhesion" in label,
        }
    return flags


def safe_mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def main() -> None:
    args = parse_args()
    pred_mask_dir = Path(args.pred_dir) / "masks"
    gt_mask_dir = Path(args.gt_mask_dir)
    gt_polygon_dir = Path(args.gt_polygon_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_image_rows = []
    per_instance_rows = []
    total_tp = total_pred = total_gt = 0
    truncation_errors = 0
    adhesion_errors = 0
    matched_ious: list[float] = []
    matched_dices: list[float] = []

    for image_id in read_test_ids(Path(args.test_list)):
        pred_path = pred_mask_dir / f"{image_id}.png"
        gt_path = gt_mask_dir / f"{image_id}.png"
        if not pred_path.exists() or not gt_path.exists():
            per_image_rows.append(
                {
                    "experiment_id": args.experiment_id,
                    "image_id": image_id,
                    "gt_count": int(gt_path.exists()),
                    "pred_count": int(pred_path.exists()),
                    "matched_count": 0,
                    "IoU": 0.0,
                    "Dice": 0.0,
                    "Precision": 0.0,
                    "Recall": 0.0,
                    "F1": 0.0,
                    "match_rate": 0.0,
                    "truncation_errors": "",
                    "adhesion_errors": "",
                    "note": "missing_pred_or_gt_mask",
                }
            )
            continue
        pred_mask = load_instance_mask(pred_path)
        gt_mask = load_instance_mask(gt_path)
        matches, counts = match_instance_masks(pred_mask, gt_mask, args.iou_threshold)
        flags = gt_flags(gt_polygon_dir / f"{image_id}.json")

        tp = counts["matched_count"]
        pred_count = counts["pred_count"]
        gt_count = counts["gt_count"]
        precision = tp / pred_count if pred_count else 0.0
        recall = tp / gt_count if gt_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        image_ious = [float(row["IoU"]) for row in matches if row["match_status"] == "matched"]
        image_dices = [float(row["Dice"]) for row in matches if row["match_status"] == "matched"]
        image_trunc = 0
        image_adh = 0
        for row in matches:
            gt_id = row["gt_instance_id"]
            if gt_id != "" and row["match_status"] == "missed_gt":
                gt_flag = flags.get(int(gt_id), {})
                image_trunc += int(gt_flag.get("is_truncated", False))
                image_adh += int(gt_flag.get("is_adhesion", False))
            row_out = {
                "experiment_id": args.experiment_id,
                "image_id": image_id,
                **row,
            }
            per_instance_rows.append(row_out)

        truncation_errors += image_trunc
        adhesion_errors += image_adh
        total_tp += tp
        total_pred += pred_count
        total_gt += gt_count
        matched_ious.extend(image_ious)
        matched_dices.extend(image_dices)
        per_image_rows.append(
            {
                "experiment_id": args.experiment_id,
                "image_id": image_id,
                "gt_count": gt_count,
                "pred_count": pred_count,
                "matched_count": tp,
                "IoU": round(safe_mean(image_ious), 6),
                "Dice": round(safe_mean(image_dices), 6),
                "Precision": round(precision, 6),
                "Recall": round(recall, 6),
                "F1": round(f1, 6),
                "match_rate": round(recall, 6),
                "truncation_errors": image_trunc,
                "adhesion_errors": image_adh,
                "note": "",
            }
        )

    precision = total_tp / total_pred if total_pred else 0.0
    recall = total_tp / total_gt if total_gt else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    summary = {
        "experiment_id": args.experiment_id,
        "method": args.method,
        "dataset": args.dataset,
        "box_strategy": args.box_strategy,
        "model": args.model,
        "IoU": round(safe_mean(matched_ious), 6),
        "Dice": round(safe_mean(matched_dices), 6),
        "Precision": round(precision, 6),
        "Recall": round(recall, 6),
        "F1": round(f1, 6),
        "match_rate": round(recall, 6),
        "truncation_errors": truncation_errors,
        "adhesion_errors": adhesion_errors,
        "note": f"iou_threshold={args.iou_threshold}; gt={total_gt}; pred={total_pred}; matched={total_tp}",
    }

    per_image_path = output_dir / f"{args.experiment_id}_per_image_metrics.csv"
    per_instance_path = output_dir / f"{args.experiment_id}_per_instance_metrics.csv"
    summary_path = output_dir / f"{args.experiment_id}_summary.csv"
    with per_image_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()) if per_image_rows else [])
        writer.writeheader()
        writer.writerows(per_image_rows)
    with per_instance_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = ["experiment_id", "image_id", "gt_instance_id", "pred_instance_id", "IoU", "Dice", "match_status"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(per_instance_rows)
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        writer.writerow(summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
