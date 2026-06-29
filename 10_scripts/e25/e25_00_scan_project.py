#!/usr/bin/env python3
"""Scan project inputs required by E25 and write a reproducibility report."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--out", default="03_runs/crown_E25_iou_aware_candidate_selection/00_project_scan.txt")
    return parser.parse_args()


def count_lines(path: Path) -> int:
    return len([x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]) if path.exists() else 0


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    checks = {
        "images": root / "01_data/benchmark_v1/images",
        "gt_masks": root / "01_data/benchmark_v1/gt_masks",
        "gt_polygons": root / "01_data/benchmark_v1/gt_polygons",
        "e12_boxes": root / "04_predictions/E12_small_tree_recall_enhancement/E12_B_small_box_keep_strategy_yolo/bboxes",
        "e13_masks": root / "04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12/masks",
        "e23_masks": root / "04_predictions/E23_crown_boundary_refinement/masks",
        "sam2_script": root / "10_scripts/inference/run_sam2_with_boxes.py",
        "evaluation_script": root / "10_scripts/evaluation/evaluate_instance_segmentation.py",
        "e11_filter": root / "10_scripts/postprocess/filter_sam2_masks.py",
        "sam2_config": root / "configs/sam2/sam2_hiera_t.yaml",
        "sam2_checkpoint": Path("/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"),
        "region_train": root / "01_data/yolo_detection_v2_single_class/train.txt",
        "region_val": root / "01_data/yolo_detection_v2_single_class/val.txt",
        "region_test": root / "01_data/yolo_detection_v2_single_class/test.txt",
    }
    lines = [
        "E25 IoU-aware Candidate Mask Selection - Project Scan",
        f"time: {datetime.now().isoformat(timespec='seconds')}",
        f"root: {root}",
        "",
        "[Path checks]",
    ]
    for name, path in checks.items():
        lines.append(f"{name}: {'FOUND' if path.exists() else 'MISSING'} | {path}")
    lines.extend([
        "",
        "[Region-blocked split]",
        f"train_images: {count_lines(checks['region_train'])}",
        f"val_images: {count_lines(checks['region_val'])}",
        f"test_images: {count_lines(checks['region_test'])}",
        "selector_training_rule: train only; model selection: val only; final evaluation: test only",
        "",
        "[Project convention]",
        "configs: 02_configs/E25_iou_aware_candidate_selection/",
        "runs: 03_runs/crown_E25_iou_aware_candidate_selection/",
        "predictions: 04_predictions/E25_iou_aware_candidate_selection/",
        "metrics: 05_metrics/E25_iou_aware_candidate_selection/",
        "visualizations: 06_visualizations/E25_iou_aware_candidate_selection/",
        "error_analysis: 07_error_analysis/E25_iou_aware_candidate_selection/",
        "models: 08_weights/checkpoints/E25_iou_aware_candidate_selection/",
        "report: 09_reports/README_E25.md",
        "",
        "[Notes]",
        "E25 uses E10+E12 boxes and does not overwrite E09-E24.",
        "Historical E13_D/E23 metrics use 155 images; fair E25 comparison will recompute them on the 42-image region-blocked test split.",
        "Existing evaluator provides Precision/Recall/F1/IoU/Dice but not Boundary-F1; E25 adds a compatible Boundary-F1 implementation.",
    ])
    out = root / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
