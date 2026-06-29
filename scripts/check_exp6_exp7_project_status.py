#!/usr/bin/env python3
"""Check project status before running Exp6 ablation and Exp7 generalization."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/home/yongjian/treedeeplearning/jiajiang/experiment/experiments_crown")
    return parser.parse_args()


def count_files(path: Path, pattern: str) -> int:
    return len(list(path.glob(pattern))) if path.exists() else 0


def status_line(label: str, path: Path | str, kind: str = "path") -> str:
    raw = str(path).strip()
    if raw in {"", "."}:
        return f"{label}: MISSING | "
    p = Path(raw)
    exists = p.exists()
    if kind == "images":
        extra = f", images={sum(count_files(p, f'*{ext}') for ext in ['.jpg', '.jpeg', '.png', '.tif', '.tiff'])}" if exists else ""
    elif kind == "json":
        extra = f", json={count_files(p, '*.json')}" if exists else ""
    elif kind == "masks":
        mask_dir = p / "masks"
        inst_dir = p / "instance_masks"
        extra = f", masks={count_files(mask_dir, '*.png')}, instance_masks={count_files(inst_dir, '*.png')}" if exists else ""
    else:
        extra = ""
    return f"{label}: {'FOUND' if exists else 'MISSING'} | {path}{extra}"


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    result_log = root / "results" / "logs" / "exp6_exp7_project_status.txt"
    result_log.parent.mkdir(parents=True, exist_ok=True)

    paths = {
        "benchmark_images": root / "01_data" / "benchmark_v1" / "images",
        "benchmark_gt_polygons": root / "01_data" / "benchmark_v1" / "gt_polygons",
        "exp5_baseline_raw": root / "04_predictions" / "E05_B_yolo_raw_box_sam2",
        "exp5_box_expand": root / "04_predictions" / "E05_C_yolo_expand15_box_sam2",
        "exp6_split_candidate": Path(""),
        "full_method": root / "04_predictions" / "E13_combined_best_strategy" / "E13_D_best_E10_plus_E11_plus_E12",
        "error_analysis": root / "07_error_analysis" / "E04_error_analysis" / "error_summary.csv",
        "extra_region_images": Path(""),
        "extra_region_gt": Path(""),
        "extra_region_predictions": Path(""),
    }

    lines = [
        "Exp6/Exp7 project status",
        f"root={root}",
        "",
        status_line("benchmark test images", paths["benchmark_images"], "images"),
        status_line("benchmark polygon GT", paths["benchmark_gt_polygons"], "json"),
        status_line("Exp5 baseline raw YOLO box + SAM2", paths["exp5_baseline_raw"], "masks"),
        status_line("Exp5 box expand YOLO box + SAM2", paths["exp5_box_expand"], "masks"),
        status_line("Exp6 split/adhesion independent result", paths["exp6_split_candidate"], "masks"),
        status_line("Full method result", paths["full_method"], "masks"),
        status_line("E04 error analysis summary", paths["error_analysis"]),
        status_line("Extra target region images", paths["extra_region_images"], "images"),
        status_line("Extra target region polygon GT", paths["extra_region_gt"], "json"),
        status_line("Extra target region predictions", paths["extra_region_predictions"], "masks"),
        "",
        "Notes:",
        "- A2 split/adhesion separation result was not found as an independent prediction directory; exp6 config keeps it empty and evaluation will skip it.",
        "- Extra target-region data for Exp7 was not found; Exp7 will report source-test performance only until target data is added.",
        "- Existing experiment results are read-only sources; this check does not move, delete, or overwrite files.",
        "",
        "Recommended config paths:",
        f"exp6_ablation_config={root / 'configs' / 'exp6_ablation.yaml'}",
        f"exp7_generalization_config={root / 'configs' / 'exp7_generalization.yaml'}",
    ]
    result_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[check_exp6_exp7_project_status] report={result_log}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
