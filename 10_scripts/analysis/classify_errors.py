#!/usr/bin/env python3
"""Classify instance segmentation errors into fixed crown error types."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


ERROR_TYPES = [
    "E1_truncation",
    "E2_adhesion",
    "E3_missed_small_tree",
    "E4_boundary_error",
    "E5_false_positive",
]

IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary-candidates", nargs="*", default=[
        "05_metrics/E03_model_compare/E03_summary.csv",
        "05_metrics/E02_box_strategy/E02_summary.csv",
        "05_metrics/E01_box_guidance/E01_summary.csv",
    ])
    parser.add_argument("--prediction-root", default="04_predictions")
    parser.add_argument("--prediction-dir-override", default="")
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--gt-mask-dir", default="01_data/benchmark_v1/gt_masks")
    parser.add_argument("--gt-polygon-dir", default="01_data/benchmark_v1/gt_polygons")
    parser.add_argument("--test-list", default="01_data/benchmark_v1/test_image_list.txt")
    parser.add_argument("--output-dir", default="07_error_analysis/E04_error_analysis")
    parser.add_argument("--paper-vis-dir", default="06_visualizations/E04_error_analysis")
    parser.add_argument("--final-table", default="05_metrics/final_tables/table_4_4_error_analysis.csv")
    parser.add_argument("--small-tree-area", type=float, default=0.0, help="0 means use GT median area.")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--boundary-iou-threshold", type=float, default=0.75)
    parser.add_argument("--truncation-recall-threshold", type=float, default=0.80)
    parser.add_argument("--truncation-area-ratio-threshold", type=float, default=0.75)
    parser.add_argument("--adhesion-overlap-iou", type=float, default=0.10)
    parser.add_argument("--adhesion-gt-recall", type=float, default=0.25)
    parser.add_argument("--false-positive-iou", type=float, default=0.10)
    parser.add_argument("--max-cases-per-type", type=int, default=30)
    return parser.parse_args()


def read_test_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in IMAGE_EXTS:
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(image_id)


def load_mask(path: Path) -> np.ndarray:
    return np.array(Image.open(path))


def instance_ids(mask: np.ndarray) -> list[int]:
    return [int(x) for x in np.unique(mask) if int(x) != 0]


def safe_float(value: str) -> float:
    try:
        if value == "":
            return math.nan
        return float(value)
    except Exception:
        return math.nan


def choose_best_experiment(summary_paths: list[str], prediction_root: Path) -> tuple[dict[str, str], Path, Path]:
    for summary_path_str in summary_paths:
        summary_path = Path(summary_path_str)
        if not summary_path.exists():
            continue
        with summary_path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        valid_rows = []
        for row in rows:
            status = str(row.get("note", "") + row.get("status", "")).lower()
            if "planned" in status or "deprecated" in status:
                continue
            pred_dir = prediction_root / row["experiment_id"]
            if not (pred_dir / "masks").exists():
                continue
            f1 = safe_float(row.get("F1", ""))
            dice = safe_float(row.get("Dice", ""))
            valid_rows.append((row, f1, dice))
        if valid_rows:
            if any(not math.isnan(item[1]) for item in valid_rows):
                best = max(valid_rows, key=lambda item: -1 if math.isnan(item[1]) else item[1])
            elif any(not math.isnan(item[2]) for item in valid_rows):
                best = max(valid_rows, key=lambda item: -1 if math.isnan(item[2]) else item[2])
            else:
                raise RuntimeError("No F1 or Dice value found. Please specify the experiment manually.")
            return best[0], prediction_root / best[0]["experiment_id"], summary_path
    raise FileNotFoundError("No usable summary CSV found in candidates.")


def gt_flags(path: Path) -> dict[int, dict[str, bool | str]]:
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    flags = {}
    for item in data.get("instances", []):
        instance_id = int(item.get("instance_id"))
        label = str(item.get("label", item.get("normalized_label", ""))).lower()
        flags[instance_id] = {
            "label": label,
            "is_truncated": bool(item.get("is_truncated")) or "truncated" in label,
            "is_uncertain": bool(item.get("is_uncertain")) or "uncertain" in label,
        }
    return flags


def compute_gt_median_area(gt_mask_dir: Path, test_ids: list[str]) -> float:
    areas = []
    for image_id in test_ids:
        path = gt_mask_dir / f"{image_id}.png"
        if not path.exists():
            continue
        mask = load_mask(path)
        for gid in instance_ids(mask):
            areas.append(int((mask == gid).sum()))
    return float(np.median(areas)) if areas else 0.0


def pair_stats(pred_mask: np.ndarray, gt_mask: np.ndarray) -> tuple[dict[int, int], dict[int, int], dict[tuple[int, int], int]]:
    pred_ids = instance_ids(pred_mask)
    gt_ids = instance_ids(gt_mask)
    pred_area = {pid: int((pred_mask == pid).sum()) for pid in pred_ids}
    gt_area = {gid: int((gt_mask == gid).sum()) for gid in gt_ids}
    overlaps: dict[tuple[int, int], int] = {}
    both = np.logical_and(pred_mask > 0, gt_mask > 0)
    if both.any():
        pred_vals = pred_mask[both].astype(np.int64)
        gt_vals = gt_mask[both].astype(np.int64)
        base = int(max(gt_ids)) + 1 if gt_ids else 1
        keys, counts = np.unique(pred_vals * base + gt_vals, return_counts=True)
        for key, count in zip(keys, counts):
            overlaps[(int(key // base), int(key % base))] = int(count)
    return pred_area, gt_area, overlaps


def iou_from_inter(inter: int, pred_area: int, gt_area: int) -> float:
    union = pred_area + gt_area - inter
    return float(inter / union) if union > 0 else 0.0


def draw_case(
    image_path: Path,
    gt_mask: np.ndarray,
    pred_mask: np.ndarray,
    out_path: Path,
    title: str,
    gt_id: int | None = None,
    pred_id: int | None = None,
) -> None:
    image = Image.open(image_path).convert("RGB")
    overlay = image.convert("RGBA")
    arr = np.zeros((image.height, image.width, 4), dtype=np.uint8)
    if gt_id is not None:
        arr[gt_mask == gt_id] = (0, 220, 80, 105)
    else:
        arr[gt_mask > 0] = (0, 220, 80, 70)
    if pred_id is not None:
        arr[pred_mask == pred_id] = (255, 40, 40, 120)
    else:
        arr[pred_mask > 0] = (255, 40, 40, 80)
    overlap = np.logical_and(gt_mask > 0 if gt_id is None else gt_mask == gt_id, pred_mask > 0 if pred_id is None else pred_mask == pred_id)
    arr[overlap] = (255, 230, 0, 170)
    overlay = Image.alpha_composite(overlay, Image.fromarray(arr))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.rectangle([0, 0, image.width, 32], fill=(0, 0, 0, 180))
    draw.text((6, 8), title[:120], fill=(255, 255, 255, 255), font=ImageFont.load_default())
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.convert("RGB").save(out_path, quality=92)


def primary_error(error_types: list[str]) -> str:
    for item in ERROR_TYPES:
        if item in error_types:
            return item
    return ""


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    paper_vis_dir = Path(args.paper_vis_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paper_vis_dir.mkdir(parents=True, exist_ok=True)
    for error_type in ERROR_TYPES:
        (output_dir / error_type).mkdir(parents=True, exist_ok=True)
        (paper_vis_dir / error_type).mkdir(parents=True, exist_ok=True)

    test_ids = read_test_ids(Path(args.test_list))
    best_row, pred_dir, source_summary = choose_best_experiment(args.summary_candidates, Path(args.prediction_root))
    if args.prediction_dir_override:
        pred_dir = Path(args.prediction_dir_override)
    small_area = args.small_tree_area or compute_gt_median_area(Path(args.gt_mask_dir), test_ids)

    rows: list[dict[str, object]] = []
    case_counts = Counter()
    per_image_counts = defaultdict(Counter)

    for image_id in test_ids:
        gt_path = Path(args.gt_mask_dir) / f"{image_id}.png"
        pred_path = pred_dir / "masks" / f"{image_id}.png"
        if not gt_path.exists() or not pred_path.exists():
            continue
        gt_mask = load_mask(gt_path)
        pred_mask = load_mask(pred_path)
        pred_area, gt_area, overlaps = pair_stats(pred_mask, gt_mask)
        flags = gt_flags(Path(args.gt_polygon_dir) / f"{image_id}.json")

        candidates = []
        for (pid, gid), inter in overlaps.items():
            candidates.append((iou_from_inter(inter, pred_area[pid], gt_area[gid]), pid, gid, inter))
        candidates.sort(reverse=True, key=lambda item: item[0])
        used_pred: set[int] = set()
        used_gt: set[int] = set()
        matches = []
        for iou, pid, gid, inter in candidates:
            if iou < args.iou_threshold or pid in used_pred or gid in used_gt:
                continue
            used_pred.add(pid)
            used_gt.add(gid)
            matches.append((pid, gid, iou, inter))

        pred_to_gt_overlap = defaultdict(list)
        gt_to_pred_overlap = defaultdict(list)
        for (pid, gid), inter in overlaps.items():
            iou = iou_from_inter(inter, pred_area[pid], gt_area[gid])
            gt_recall = inter / gt_area[gid] if gt_area[gid] else 0.0
            pred_precision = inter / pred_area[pid] if pred_area[pid] else 0.0
            if iou >= args.adhesion_overlap_iou or gt_recall >= args.adhesion_gt_recall:
                pred_to_gt_overlap[pid].append(gid)
            gt_to_pred_overlap[gid].append((pid, iou, gt_recall, pred_precision, inter))

        def add_row(row: dict[str, object]) -> None:
            rows.append(row)
            for et in str(row["error_type"]).split(";"):
                if et:
                    per_image_counts[image_id][et] += 1
                    if case_counts[et] < args.max_cases_per_type:
                        title = f"{et} | {image_id} | gt={row.get('gt_instance_id','')} pred={row.get('pred_instance_id','')} IoU={row.get('IoU','')}"
                        out = output_dir / et / f"{image_id}_{row.get('gt_instance_id','NA')}_{row.get('pred_instance_id','NA')}.jpg"
                        draw_case(find_image(Path(args.image_dir), image_id), gt_mask, pred_mask, out, title, row.get("gt_instance_id") or None, row.get("pred_instance_id") or None)
                        shutil.copy2(out, paper_vis_dir / et / out.name)
                        case_counts[et] += 1

        for pid, gid, iou, inter in matches:
            gt_recall = inter / gt_area[gid] if gt_area[gid] else 0.0
            area_ratio = pred_area[pid] / gt_area[gid] if gt_area[gid] else 0.0
            e_types: list[str] = []
            if flags.get(gid, {}).get("is_truncated") and (gt_recall < 0.95 or area_ratio < 0.95):
                e_types.append("E1_truncation")
            elif gt_recall < args.truncation_recall_threshold or area_ratio < args.truncation_area_ratio_threshold:
                e_types.append("E1_truncation")
            if len(pred_to_gt_overlap.get(pid, [])) >= 2:
                e_types.append("E2_adhesion")
            if args.iou_threshold <= iou < args.boundary_iou_threshold and "E1_truncation" not in e_types and "E2_adhesion" not in e_types:
                e_types.append("E4_boundary_error")
            if not e_types:
                continue
            add_row(
                {
                    "selected_experiment_id": best_row["experiment_id"],
                    "image_id": image_id,
                    "gt_instance_id": gid,
                    "pred_instance_id": pid,
                    "match_status": "matched_error",
                    "error_type": ";".join(e_types),
                    "primary_error_type": primary_error(e_types),
                    "IoU": round(iou, 6),
                    "gt_recall": round(gt_recall, 6),
                    "pred_precision": round(inter / pred_area[pid] if pred_area[pid] else 0.0, 6),
                    "gt_area": gt_area[gid],
                    "pred_area": pred_area[pid],
                    "area_ratio_pred_gt": round(area_ratio, 6),
                    "is_small_tree": int(gt_area[gid] < small_area),
                    "is_truncated": int(bool(flags.get(gid, {}).get("is_truncated"))),
                    "reason": "matched instance violates truncation/adhesion/boundary rules",
                }
            )

        for gid in instance_ids(gt_mask):
            if gid in used_gt:
                continue
            max_iou = 0.0
            max_pid = ""
            max_inter = 0
            for pid, iou, gt_recall, pred_precision, inter in gt_to_pred_overlap.get(gid, []):
                if iou > max_iou:
                    max_iou, max_pid, max_inter = iou, pid, inter
            e_types = []
            if bool(flags.get(gid, {}).get("is_truncated")) or max_inter > 0:
                e_types.append("E1_truncation")
            if gt_area[gid] < small_area:
                e_types.append("E3_missed_small_tree")
            if not e_types:
                e_types.append("E4_boundary_error")
            add_row(
                {
                    "selected_experiment_id": best_row["experiment_id"],
                    "image_id": image_id,
                    "gt_instance_id": gid,
                    "pred_instance_id": max_pid,
                    "match_status": "missed_gt",
                    "error_type": ";".join(e_types),
                    "primary_error_type": primary_error(e_types),
                    "IoU": round(max_iou, 6),
                    "gt_recall": round(max_inter / gt_area[gid] if gt_area[gid] else 0.0, 6),
                    "pred_precision": "",
                    "gt_area": gt_area[gid],
                    "pred_area": pred_area.get(max_pid, "") if max_pid != "" else "",
                    "area_ratio_pred_gt": "",
                    "is_small_tree": int(gt_area[gid] < small_area),
                    "is_truncated": int(bool(flags.get(gid, {}).get("is_truncated"))),
                    "reason": "unmatched GT",
                }
            )

        for pid in instance_ids(pred_mask):
            if pid in used_pred:
                continue
            overlaps_for_pred = []
            for gid in instance_ids(gt_mask):
                inter = overlaps.get((pid, gid), 0)
                if inter <= 0:
                    continue
                iou = iou_from_inter(inter, pred_area[pid], gt_area[gid])
                gt_recall = inter / gt_area[gid] if gt_area[gid] else 0.0
                overlaps_for_pred.append((gid, iou, gt_recall, inter))
            max_iou = max([item[1] for item in overlaps_for_pred], default=0.0)
            e_types = []
            if len([item for item in overlaps_for_pred if item[1] >= args.adhesion_overlap_iou or item[2] >= args.adhesion_gt_recall]) >= 2:
                e_types.append("E2_adhesion")
            if max_iou < args.false_positive_iou:
                e_types.append("E5_false_positive")
            elif not e_types:
                e_types.append("E4_boundary_error")
            add_row(
                {
                    "selected_experiment_id": best_row["experiment_id"],
                    "image_id": image_id,
                    "gt_instance_id": "",
                    "pred_instance_id": pid,
                    "match_status": "unmatched_pred",
                    "error_type": ";".join(e_types),
                    "primary_error_type": primary_error(e_types),
                    "IoU": round(max_iou, 6),
                    "gt_recall": "",
                    "pred_precision": "",
                    "gt_area": "",
                    "pred_area": pred_area[pid],
                    "area_ratio_pred_gt": "",
                    "is_small_tree": "",
                    "is_truncated": "",
                    "reason": "unmatched prediction",
                }
            )

    error_labels_path = output_dir / "error_labels.csv"
    fieldnames = [
        "selected_experiment_id", "image_id", "gt_instance_id", "pred_instance_id", "match_status",
        "error_type", "primary_error_type", "IoU", "gt_recall", "pred_precision", "gt_area", "pred_area",
        "area_ratio_pred_gt", "is_small_tree", "is_truncated", "reason",
    ]
    with error_labels_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    primary_counts = Counter(str(row["primary_error_type"]) for row in rows)
    multi_counts = Counter()
    for row in rows:
        for et in str(row["error_type"]).split(";"):
            if et:
                multi_counts[et] += 1
    total_primary = sum(primary_counts.values())
    summary_rows = []
    for et in ERROR_TYPES:
        summary_rows.append(
            {
                "selected_experiment_id": best_row["experiment_id"],
                "selected_from": str(source_summary),
                "error_type": et,
                "primary_count": primary_counts[et],
                "multi_label_count": multi_counts[et],
                "primary_ratio": round(primary_counts[et] / total_primary, 6) if total_primary else 0.0,
                "small_tree_area_threshold": round(small_area, 3),
            }
        )
    summary_rows.append(
        {
            "selected_experiment_id": best_row["experiment_id"],
            "selected_from": str(source_summary),
            "error_type": "TOTAL",
            "primary_count": total_primary,
            "multi_label_count": sum(multi_counts.values()),
            "primary_ratio": 1.0 if total_primary else 0.0,
            "small_tree_area_threshold": round(small_area, 3),
        }
    )
    summary_path = output_dir / "error_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    final_table = Path(args.final_table)
    final_table.parent.mkdir(parents=True, exist_ok=True)
    with final_table.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["error_type", "primary_count", "primary_ratio", "multi_label_count", "recommended_action"])
        writer.writeheader()
        actions = {
            "E1_truncation": "Improve box coverage or truncation-aware postprocessing.",
            "E2_adhesion": "Add adhesion separation or stronger instance split module.",
            "E3_missed_small_tree": "Improve small-tree detection/segmentation recall.",
            "E4_boundary_error": "Refine boundaries with mask postprocessing or higher-resolution crops.",
            "E5_false_positive": "Tighten detection confidence/NMS or filter invalid masks.",
        }
        for row in summary_rows:
            if row["error_type"] == "TOTAL":
                continue
            writer.writerow({**{k: row[k] for k in ["error_type", "primary_count", "primary_ratio", "multi_label_count"]}, "recommended_action": actions[row["error_type"]]})

    print(json.dumps({
        "selected_experiment_id": best_row["experiment_id"],
        "prediction_dir": str(pred_dir),
        "error_labels": str(error_labels_path),
        "error_summary": str(summary_path),
        "total_errors": total_primary,
        "small_tree_area_threshold": small_area,
        "top_primary_error": primary_counts.most_common(1)[0] if primary_counts else ["", 0],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
