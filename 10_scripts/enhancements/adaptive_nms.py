#!/usr/bin/env python3
"""Soft-NMS and density-aware NMS for dense eucalyptus crown boxes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def box_iou_xyxy(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU between one xyxy box and an array of xyxy boxes."""

    if boxes.size == 0:
        return np.zeros((0,), dtype=np.float32)
    ix1 = np.maximum(box[0], boxes[:, 0])
    iy1 = np.maximum(box[1], boxes[:, 1])
    ix2 = np.minimum(box[2], boxes[:, 2])
    iy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, ix2 - ix1 + 1.0) * np.maximum(0.0, iy2 - iy1 + 1.0)
    area_a = max(0.0, box[2] - box[0] + 1.0) * max(0.0, box[3] - box[1] + 1.0)
    area_b = np.maximum(0.0, boxes[:, 2] - boxes[:, 0] + 1.0) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1] + 1.0)
    return inter / np.maximum(area_a + area_b - inter, 1e-7)


def local_density(boxes: np.ndarray, window_size: float = 100.0) -> np.ndarray:
    """Count neighboring detections in a window around each center.

    Dense areas receive stricter IoU thresholds to reduce duplicate crowns while
    Soft-NMS keeps close true trees from being fully deleted.
    """

    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int32)
    centers = np.column_stack(((boxes[:, 0] + boxes[:, 2]) / 2.0, (boxes[:, 1] + boxes[:, 3]) / 2.0))
    half = window_size / 2.0
    counts = []
    for cx, cy in centers:
        inside = (
            (centers[:, 0] >= cx - half)
            & (centers[:, 0] <= cx + half)
            & (centers[:, 1] >= cy - half)
            & (centers[:, 1] <= cy + half)
        )
        counts.append(int(inside.sum()))
    return np.asarray(counts, dtype=np.int32)


def soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.5,
    sigma: float = 0.5,
    score_threshold: float = 0.001,
    method: str = "gaussian",
) -> tuple[list[int], np.ndarray]:
    """Soft-NMS.

    Unlike hard NMS, overlapping boxes are down-weighted instead of immediately
    removed, which protects adjacent dense tree crowns and can improve Recall.
    """

    boxes = boxes.astype(np.float32).copy()
    scores = scores.astype(np.float32).copy()
    indices = np.arange(len(boxes))
    keep: list[int] = []
    final_scores = scores.copy()

    while len(indices) > 0:
        best_pos = int(np.argmax(scores[indices]))
        best_idx = int(indices[best_pos])
        keep.append(best_idx)
        rest = np.delete(indices, best_pos)
        if len(rest) == 0:
            break
        ious = box_iou_xyxy(boxes[best_idx], boxes[rest])
        if method == "linear":
            decay = np.ones_like(ious)
            decay[ious > iou_threshold] = 1.0 - ious[ious > iou_threshold]
        else:
            decay = np.exp(-(ious * ious) / max(sigma, 1e-7))
        scores[rest] *= decay
        final_scores[rest] = scores[rest]
        indices = rest[scores[rest] >= score_threshold]
    return keep, final_scores


def density_aware_soft_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    default_iou_threshold: float = 0.5,
    dense_iou_threshold: float = 0.3,
    dense_window_size: float = 100.0,
    dense_count_threshold: int = 8,
    sigma: float = 0.5,
    score_threshold: float = 0.001,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Run Soft-NMS with a stricter threshold if the image is locally dense."""

    densities = local_density(boxes, dense_window_size)
    dense_ratio = float((densities > dense_count_threshold).mean()) if len(densities) else 0.0
    threshold = dense_iou_threshold if dense_ratio > 0.30 else default_iou_threshold
    keep, updated = soft_nms(
        boxes,
        scores,
        iou_threshold=threshold,
        sigma=sigma,
        score_threshold=score_threshold,
        method="gaussian",
    )
    return keep, updated, densities


def _item_box(item: dict) -> list[float]:
    b = item["bbox"]
    return [float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])]


def run_on_prediction_dir(
    input_dir: Path,
    output_dir: Path,
    default_iou_threshold: float,
    dense_iou_threshold: float,
    dense_window_size: float,
    dense_count_threshold: int,
    sigma: float,
    score_threshold: float,
    log_path: Path,
) -> None:
    """Apply density-aware Soft-NMS to YOLO bbox JSON files."""

    in_bbox = input_dir / "bboxes"
    out_bbox = output_dir / "bboxes"
    out_bbox.mkdir(parents=True, exist_ok=True)
    log_rows = []
    for path in sorted(in_bbox.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        items = list(data.get("boxes", []))
        if not items:
            (out_bbox / path.name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            continue
        boxes = np.asarray([_item_box(item) for item in items], dtype=np.float32)
        scores = np.asarray([float(item.get("confidence", 0.0)) for item in items], dtype=np.float32)
        keep, updated, densities = density_aware_soft_nms(
            boxes,
            scores,
            default_iou_threshold,
            dense_iou_threshold,
            dense_window_size,
            dense_count_threshold,
            sigma,
            score_threshold,
        )
        keep_set = set(keep)
        new_items = []
        for old_idx, item in enumerate(items):
            keep_flag = old_idx in keep_set
            log_rows.append(
                {
                    "image_id": data.get("image_id", path.stem),
                    "source_instance_id": item.get("instance_id", old_idx + 1),
                    "old_confidence": round(float(item.get("confidence", 0.0)), 6),
                    "soft_confidence": round(float(updated[old_idx]), 6),
                    "local_density": int(densities[old_idx]),
                    "keep_or_remove": "keep" if keep_flag else "remove",
                }
            )
            if keep_flag:
                copied = dict(item)
                copied["instance_id"] = len(new_items) + 1
                copied["source_instance_id"] = item.get("instance_id", old_idx + 1)
                copied["confidence"] = float(updated[old_idx])
                new_items.append(copied)
        out = dict(data)
        out["boxes"] = new_items
        out["num_boxes"] = len(new_items)
        out["nms"] = {
            "method": "density_aware_soft_nms",
            "default_iou_threshold": default_iou_threshold,
            "dense_iou_threshold": dense_iou_threshold,
            "dense_window_size": dense_window_size,
            "dense_count_threshold": dense_count_threshold,
            "sigma": sigma,
            "score_threshold": score_threshold,
        }
        (out_bbox / path.name).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["image_id", "source_instance_id", "old_confidence", "soft_confidence", "local_density", "keep_or_remove"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-yolo-pred", required=True)
    parser.add_argument("--output-yolo-pred", required=True)
    parser.add_argument("--default-iou-threshold", type=float, default=0.5)
    parser.add_argument("--dense-iou-threshold", type=float, default=0.3)
    parser.add_argument("--dense-window-size", type=float, default=100.0)
    parser.add_argument("--dense-count-threshold", type=int, default=8)
    parser.add_argument("--sigma", type=float, default=0.5)
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument("--log-path", default="05_metrics/E28_recall_iou_enhancement_modules/adaptive_nms_log.csv")
    args = parser.parse_args()
    run_on_prediction_dir(
        Path(args.input_yolo_pred),
        Path(args.output_yolo_pred),
        args.default_iou_threshold,
        args.dense_iou_threshold,
        args.dense_window_size,
        args.dense_count_threshold,
        args.sigma,
        args.score_threshold,
        Path(args.log_path),
    )
    print(f"adaptive_nms_log: {args.log_path}")


if __name__ == "__main__":
    main()
