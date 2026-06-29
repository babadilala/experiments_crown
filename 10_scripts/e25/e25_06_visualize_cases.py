#!/usr/bin/env python3
"""Visualize E25 raw/selected/oracle candidates and final method comparisons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", default="05_metrics/E25_iou_aware_candidate_selection/selector/per_instance_selection.csv")
    parser.add_argument("--scored-table", default="05_metrics/E25_iou_aware_candidate_selection/selector/candidate_table_scored.csv")
    parser.add_argument("--candidate-dir", default="04_predictions/E25_iou_aware_candidate_selection/candidate_cache")
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--gt-dir", default="01_data/benchmark_v1/gt_masks")
    parser.add_argument("--output-dir", default="06_visualizations/E25_iou_aware_candidate_selection")
    parser.add_argument("--max-cases", type=int, default=20)
    return parser.parse_args()


def find_image(root: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"]:
        p = root / f"{image_id}{ext}"
        if p.exists(): return p
    raise FileNotFoundError(image_id)


def overlay(image: np.ndarray, mask: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    out = image.astype(np.float32).copy()
    out[mask] = 0.55 * out[mask] + 0.45 * np.asarray(color)
    return np.clip(out, 0, 255).astype(np.uint8)


def candidate_mask(scored: pd.DataFrame, cache: np.ndarray, image_id: str, bbox_id: int, candidate_type: str) -> tuple[np.ndarray, float]:
    row = scored[(scored.image_id == image_id) & (scored.bbox_id == bbox_id) & (scored.candidate_type == candidate_type)].iloc[0]
    return cache[int(row.candidate_id) - 1 + (bbox_id - 1) * 7].astype(bool), float(row.label_iou)


def save_candidate_case(row, scored: pd.DataFrame, args: argparse.Namespace, out_path: Path) -> None:
    image_id, bbox_id = row.image_id, int(row.bbox_id)
    image = np.array(Image.open(find_image(Path(args.image_dir), image_id)).convert("RGB"))
    gt = np.array(Image.open(Path(args.gt_dir) / f"{image_id}.png"))
    cache = np.load(Path(args.candidate_dir) / f"{image_id}.npz")["masks"]
    raw, raw_iou = candidate_mask(scored, cache, image_id, bbox_id, "raw_box")
    selected, selected_iou = candidate_mask(scored, cache, image_id, bbox_id, row.selected_candidate_type)
    oracle, oracle_iou = candidate_mask(scored, cache, image_id, bbox_id, row.oracle_candidate_type)
    gt_inst = gt == int(row.matched_gt_id) if int(row.matched_gt_id) > 0 else gt > 0
    panels = [image, overlay(image, gt_inst, (0, 255, 0)), overlay(image, raw, (255, 80, 30)), overlay(image, selected, (40, 140, 255)), overlay(image, oracle, (255, 0, 180))]
    titles = ["RGB", "GT", f"Raw {raw_iou:.3f}", f"Selected {selected_iou:.3f}\n{row.selected_candidate_type}", f"Oracle {oracle_iou:.3f}\n{row.oracle_candidate_type}"]
    fig, axes = plt.subplots(1, 5, figsize=(16, 3.4))
    for ax, panel, title in zip(axes, panels, titles): ax.imshow(panel); ax.set_title(title, fontsize=8); ax.axis("off")
    fig.suptitle(f"{image_id} bbox={bbox_id} gain={row.gain_over_raw:+.3f} regret={row.regret:.3f}", fontsize=10)
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out_path, dpi=180); plt.close(fig)


def final_compare(image_id: str, args: argparse.Namespace, out_path: Path) -> None:
    image = np.array(Image.open(find_image(Path(args.image_dir), image_id)).convert("RGB"))
    gt = np.array(Image.open(Path(args.gt_dir) / f"{image_id}.png")) > 0
    dirs = [
        ("E13_D", Path("04_predictions/E13_combined_best_strategy/E13_D_best_E10_plus_E11_plus_E12/masks")),
        ("E25_B", Path("04_predictions/E25_iou_aware_candidate_selection/E25_B_candidate_selection_plus_E11/masks")),
        ("E25_C", Path("04_predictions/E25_iou_aware_candidate_selection/E25_C_candidate_selection_plus_E11_plus_E23/masks")),
    ]
    panels, titles = [image, overlay(image, gt, (0,255,0))], ["RGB", "GT"]
    for title, root in dirs:
        p = root / f"{image_id}.png"
        if p.exists(): panels.append(overlay(image, np.array(Image.open(p)) > 0, (40,140,255))); titles.append(title)
    fig, axes = plt.subplots(1, len(panels), figsize=(3.4 * len(panels), 3.4))
    for ax, panel, title in zip(np.atleast_1d(axes), panels, titles): ax.imshow(panel); ax.set_title(title); ax.axis("off")
    fig.tight_layout(); out_path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out_path, dpi=180); plt.close(fig)


def main() -> None:
    args = parse_args(); out = Path(args.output_dir)
    selection = pd.read_csv(args.selection); selection = selection[selection.split == "test"]
    scored = pd.read_csv(args.scored_table)
    groups = {
        "selected_good_cases": selection.sort_values("gain_over_raw", ascending=False).head(args.max_cases),
        "selected_bad_cases": selection.sort_values("gain_over_raw", ascending=True).head(args.max_cases),
        "candidate_comparison_cases/small_tree": selection[selection.is_small_box > 0].sort_values("gain_over_raw", ascending=False).head(args.max_cases),
        "candidate_comparison_cases/high_density": selection[selection.is_high_density_region > 0].sort_values("gain_over_raw", ascending=False).head(args.max_cases),
    }
    for folder, frame in groups.items():
        for idx, row in enumerate(frame.itertuples(), start=1):
            save_candidate_case(row, scored, args, out/folder/f"{idx:02d}_{row.image_id}_b{int(row.bbox_id)}.png")
    image_ids = list(dict.fromkeys(selection.image_id.tolist()))[:args.max_cases]
    for idx, image_id in enumerate(image_ids, start=1):
        final_compare(image_id, args, out/"final_E13_E25_comparison"/f"{idx:02d}_{image_id}.png")
    print(json.dumps({"output_dir": str(out), "case_groups": {k: len(v) for k,v in groups.items()}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
