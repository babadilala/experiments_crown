#!/usr/bin/env python3
"""Run the existing evaluator and append Boundary-F1/TP/FP/FN."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "10_scripts/evaluation"))
from match_instances import match_instance_masks  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--pred-dir", required=True)
    parser.add_argument("--test-list", default="01_data/yolo_detection_v2_single_class/test.txt")
    parser.add_argument("--output-dir", default="05_metrics/E25_iou_aware_candidate_selection/eval")
    parser.add_argument("--gt-mask-dir", default="01_data/benchmark_v1/gt_masks")
    parser.add_argument("--boundary-tolerance", type=int, default=3)
    return parser.parse_args()


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tolerance: int) -> float:
    kernel3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    pred_b = cv2.morphologyEx(pred.astype(np.uint8), cv2.MORPH_GRADIENT, kernel3).astype(bool)
    gt_b = cv2.morphologyEx(gt.astype(np.uint8), cv2.MORPH_GRADIENT, kernel3).astype(bool)
    if not pred_b.any() or not gt_b.any():
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1, 2 * tolerance + 1))
    gt_band = cv2.dilate(gt_b.astype(np.uint8), k).astype(bool)
    pred_band = cv2.dilate(pred_b.astype(np.uint8), k).astype(bool)
    precision = float(np.logical_and(pred_b, gt_band).sum() / pred_b.sum())
    recall = float(np.logical_and(gt_b, pred_band).sum() / gt_b.sum())
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "10_scripts/evaluation/evaluate_instance_segmentation.py",
        "--experiment-id", args.experiment_id, "--method", args.method,
        "--dataset", "benchmark_v1_region_blocked_test", "--box-strategy", "E10_E12_boxes",
        "--model", "sam2_iou_selector", "--pred-dir", args.pred_dir,
        "--gt-mask-dir", args.gt_mask_dir, "--test-list", args.test_list,
        "--output-dir", args.output_dir,
    ]
    subprocess.run(cmd, cwd=ROOT, check=True)
    ids = [x.strip() for x in Path(args.test_list).read_text(encoding="utf-8").splitlines() if x.strip()]
    per_image_path = out / f"{args.experiment_id}_per_image_metrics.csv"
    per_image = pd.read_csv(per_image_path)
    bf1_by_image, all_bf1 = {}, []
    tp = fp = fn = 0
    for image_id in ids:
        pred = np.array(Image.open(Path(args.pred_dir) / "masks" / f"{image_id}.png"))
        gt = np.array(Image.open(Path(args.gt_mask_dir) / f"{image_id}.png"))
        matches, counts = match_instance_masks(pred, gt, 0.5)
        scores = []
        for row in matches:
            if row["match_status"] == "matched":
                scores.append(boundary_f1(pred == int(row["pred_instance_id"]), gt == int(row["gt_instance_id"]), args.boundary_tolerance))
        bf1_by_image[image_id] = float(np.mean(scores)) if scores else 0.0
        all_bf1.extend(scores)
        tp += counts["matched_count"]; fp += counts["false_positive_count"]; fn += counts["missed_count"]
    per_image["Boundary_F1"] = per_image["image_id"].map(bf1_by_image).fillna(0.0)
    per_image.to_csv(per_image_path, index=False)
    summary_path = out / f"{args.experiment_id}_summary.csv"
    summary = pd.read_csv(summary_path)
    summary["Boundary_F1"] = float(np.mean(all_bf1)) if all_bf1 else 0.0
    summary["TP"] = tp; summary["FP"] = fp; summary["FN"] = fn
    summary.to_csv(summary_path, index=False)
    print(summary.to_json(orient="records", force_ascii=False, indent=2))


if __name__ == "__main__":
    main()
