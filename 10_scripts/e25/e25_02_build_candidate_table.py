#!/usr/bin/env python3
"""Extract E25 candidate features and construct leakage-safe IoU labels."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


CANDIDATE_TYPES = [
    "raw_box", "micro_shrink_box_0.97", "micro_expand_box_1.03", "micro_expand_box_1.05",
    "box_plus_center_point", "box_plus_weak_negative_points", "raw_box_plus_E23_light_refine",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", default="04_predictions/E25_iou_aware_candidate_selection/candidate_cache")
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--gt-mask-dir", default="01_data/benchmark_v1/gt_masks")
    parser.add_argument("--output-csv", default="05_metrics/E25_iou_aware_candidate_selection/candidate_table.csv")
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(image_id)


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())) if len(xs) else (0, 0, 0, 0)


def bbox_iou(a: list[float] | tuple[int, int, int, int], b: list[float] | tuple[int, int, int, int]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1 + 1) * max(0.0, y2 - y1 + 1)
    area_a = max(0.0, a[2] - a[0] + 1) * max(0.0, a[3] - a[1] + 1)
    area_b = max(0.0, b[2] - b[0] + 1) * max(0.0, b[3] - b[1] + 1)
    return float(inter / (area_a + area_b - inter)) if area_a + area_b - inter > 0 else 0.0


def mask_iou(mask: np.ndarray, gt: np.ndarray) -> float:
    inter = np.logical_and(mask, gt).sum()
    union = np.logical_or(mask, gt).sum()
    return float(inter / union) if union else 0.0


def morphology(mask: np.ndarray) -> dict[str, float]:
    area = float(mask.sum())
    ys, xs = np.where(mask)
    if not len(xs):
        return {k: 0.0 for k in ["mask_area", "mask_bbox_area", "mask_aspect_ratio", "mask_perimeter", "mask_circularity", "mask_compactness", "mask_solidity", "extent", "major_axis_length", "minor_axis_length", "num_connected_components", "holes_area_ratio"]}
    width, height = float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1)
    bbox_area = width * height
    contours, hierarchy = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    external = [c for i, c in enumerate(contours) if hierarchy is None or hierarchy[0][i][3] < 0]
    holes = [c for i, c in enumerate(contours) if hierarchy is not None and hierarchy[0][i][3] >= 0]
    perimeter = sum(float(cv2.arcLength(c, True)) for c in external)
    hull_area = 0.0
    if external:
        pts = np.vstack(external)
        if len(pts) >= 3:
            hull_area = float(cv2.contourArea(cv2.convexHull(pts)))
    components = max(0, cv2.connectedComponents(mask.astype(np.uint8), 8)[0] - 1)
    cov = np.cov(np.vstack([xs, ys])) if len(xs) > 2 else np.zeros((2, 2))
    eig = np.maximum(np.linalg.eigvalsh(cov), 0)
    major, minor = 4.0 * math.sqrt(float(eig[-1])), 4.0 * math.sqrt(float(eig[0]))
    hole_area = sum(abs(float(cv2.contourArea(c))) for c in holes)
    circularity = 4 * math.pi * area / (perimeter ** 2) if perimeter > 0 else 0.0
    return {
        "mask_area": area,
        "mask_bbox_area": bbox_area,
        "mask_aspect_ratio": max(width / height, height / width),
        "mask_perimeter": perimeter,
        "mask_circularity": circularity,
        "mask_compactness": (perimeter ** 2) / (4 * math.pi * area) if area > 0 else 0.0,
        "mask_solidity": area / hull_area if hull_area > 0 else 1.0,
        "extent": area / bbox_area if bbox_area > 0 else 0.0,
        "major_axis_length": major,
        "minor_axis_length": minor,
        "num_connected_components": float(components),
        "holes_area_ratio": hole_area / area if area > 0 else 0.0,
    }


def rgb_features(image: np.ndarray, mask: np.ndarray, bbox: list[int]) -> dict[str, float]:
    pixels = image[mask].astype(np.float32)
    if not len(pixels):
        pixels = np.zeros((1, 3), dtype=np.float32)
    r, g, b = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    exg = 2 * g - r - b
    vari = (g - r) / (g + r - b + 1e-6)
    x1, y1, x2, y2 = bbox
    crop = image[max(0, y1):y2 + 1, max(0, x1):x2 + 1].astype(np.float32)
    crop_green = float(np.mean((crop[..., 1] > crop[..., 0]) & (crop[..., 1] > crop[..., 2]))) if crop.size else 0.0
    return {
        "mean_R": float(r.mean()), "mean_G": float(g.mean()), "mean_B": float(b.mean()),
        "std_R": float(r.std()), "std_G": float(g.std()), "std_B": float(b.std()),
        "ExG_mean": float(exg.mean()), "ExG_std": float(exg.std()),
        "VARI_mean": float(np.clip(vari, -2, 2).mean()), "VARI_std": float(np.clip(vari, -2, 2).std()),
        "green_ratio": float(np.mean((g > r) & (g > b))),
        "shadow_ratio": float(np.mean(pixels.mean(axis=1) < 45)),
        "mask_inside_green_ratio": float(np.mean((g > r) & (g > b))),
        "bbox_inside_green_ratio": crop_green,
    }


def boundary_features(image: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    boundary = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, kernel).astype(bool)
    outer = np.logical_and(cv2.dilate(mask.astype(np.uint8), kernel).astype(bool), ~mask)
    inner_rgb = image[mask].mean(axis=0) if mask.any() else np.zeros(3)
    outer_rgb = image[outer].mean(axis=0) if outer.any() else inner_rgb
    exg_image = 2 * image[..., 1].astype(np.float32) - image[..., 0] - image[..., 2]
    edges = cv2.Canny(gray.astype(np.uint8), 60, 140)
    return {
        "boundary_gradient_mean": float(grad[boundary].mean()) if boundary.any() else 0.0,
        "boundary_gradient_std": float(grad[boundary].std()) if boundary.any() else 0.0,
        "inside_outside_color_diff": float(np.linalg.norm(inner_rgb - outer_rgb)),
        "inside_outside_ExG_diff": float(exg_image[mask].mean() - exg_image[outer].mean()) if mask.any() and outer.any() else 0.0,
        "edge_density_on_boundary": float(np.mean(edges[boundary] > 0)) if boundary.any() else 0.0,
    }


def local_features(source_boxes: list[list[int]], bbox_index: int) -> dict[str, float]:
    box = source_boxes[bbox_index]
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    bw, bh = box[2] - box[0] + 1, box[3] - box[1] + 1
    scale = max(bw, bh)
    distances, overlaps = [], []
    for idx, other in enumerate(source_boxes):
        if idx == bbox_index:
            continue
        ocx, ocy = (other[0] + other[2]) / 2, (other[1] + other[3]) / 2
        distances.append(float(np.hypot(ocx - cx, ocy - cy)))
        overlaps.append(bbox_iou(box, other))
    return {
        "num_neighbor_boxes_within_1bbox": float(sum(d <= scale for d in distances)),
        "num_neighbor_boxes_within_2bbox": float(sum(d <= 2 * scale for d in distances)),
        "nearest_bbox_distance": min(distances) if distances else 9999.0,
        "mean_neighbor_distance": float(np.mean(distances)) if distances else 9999.0,
        "bbox_overlap_count": float(sum(iou > 0 for iou in overlaps)),
        "max_bbox_overlap_iou": max(overlaps) if overlaps else 0.0,
        "local_box_density": float(sum(d <= 2 * scale for d in distances) / max(1.0, math.pi * (2 * scale) ** 2)),
        "is_high_density_region": float(sum(d <= 2 * scale for d in distances) >= 4),
    }


def main() -> None:
    args = parse_args()
    out = Path(args.output_csv)
    if out.exists() and not args.force:
        print(f"cached: {out}")
        return
    candidate_dir, image_dir, gt_dir = Path(args.candidate_dir), Path(args.image_dir), Path(args.gt_mask_dir)
    meta_paths = sorted(p for p in candidate_dir.glob("*.json") if p.name != "generation_summary.json")
    if args.limit_images > 0:
        grouped = {"train": [], "val": [], "test": []}
        for path in meta_paths:
            split = json.loads(path.read_text(encoding="utf-8")).get("split")
            if split in grouped and len(grouped[split]) < args.limit_images:
                grouped[split].append(path)
        meta_paths = grouped["train"] + grouped["val"] + grouped["test"]
    rows = []
    for image_index, meta_path in enumerate(meta_paths, start=1):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        image_id = meta["image_id"]
        image = np.array(Image.open(find_image(image_dir, image_id)).convert("RGB"))
        gt_mask = np.array(Image.open(gt_dir / f"{image_id}.png"))
        gt_ids = [int(v) for v in np.unique(gt_mask) if int(v) != 0]
        gt_boxes = {gid: bbox_from_mask(gt_mask == gid) for gid in gt_ids}
        masks = np.load(candidate_dir / f"{image_id}.npz")["masks"].astype(bool)
        candidates = meta["candidates"]
        source_boxes = [candidates[i]["source_bbox_xyxy"] for i in range(0, len(candidates), len(CANDIDATE_TYPES))]
        bbox_matches = {}
        for idx, box in enumerate(source_boxes):
            scores = [(bbox_iou(box, gt_boxes[gid]), gid) for gid in gt_ids]
            bbox_matches[idx + 1] = max(scores) if scores else (0.0, 0)
        local_cache = {idx + 1: local_features(source_boxes, idx) for idx in range(len(source_boxes))}
        for c in candidates:
            mask = masks[int(c["cache_index"])]
            bbox = c["source_bbox_xyxy"]
            bbox_id = int(c["bbox_id"])
            match_bbox_iou, matched_gt_id = bbox_matches[bbox_id]
            label_iou = mask_iou(mask, gt_mask == matched_gt_id) if matched_gt_id else 0.0
            bw, bh = bbox[2] - bbox[0] + 1, bbox[3] - bbox[1] + 1
            row = {
                **{k: c.get(k, "") for k in ["image_id", "image_path", "split", "bbox_id", "candidate_id", "candidate_type", "yolo_conf", "sam_pred_iou", "sam_stability_score", "mask_threshold_value"]},
                "candidate_mask_path": f"{candidate_dir / (image_id + '.npz')}::masks[{c['cache_index']}]",
                "bbox_xyxy": json.dumps(bbox),
                "bbox_width": bw, "bbox_height": bh, "bbox_area": bw * bh,
                "bbox_aspect_ratio": max(bw / bh, bh / bw),
                "is_small_box": float(c.get("is_small_box", False)),
                "normalized_bbox_area": (bw * bh) / float(meta["width"] * meta["height"]),
                "bbox_center_x_norm": ((bbox[0] + bbox[2]) / 2) / meta["width"],
                "bbox_center_y_norm": ((bbox[1] + bbox[3]) / 2) / meta["height"],
                "matched_gt_id": matched_gt_id,
                "matched_gt_iou_or_bbox_iou": match_bbox_iou,
                "label_iou": label_iou,
                "box_scale_factor": {"micro_shrink_box_0.97": 0.97, "micro_expand_box_1.03": 1.03, "micro_expand_box_1.05": 1.05}.get(c["candidate_type"], 1.0),
                "has_center_point": float(c["candidate_type"] in {"box_plus_center_point", "box_plus_weak_negative_points"}),
                "has_negative_points": float(c["candidate_type"] == "box_plus_weak_negative_points"),
                "has_morph_refine": float(c["candidate_type"] == "raw_box_plus_E23_light_refine"),
            }
            row.update(morphology(mask))
            row["mask_bbox_area_ratio"] = row["mask_area"] / max(1.0, row["bbox_area"])
            row.update(rgb_features(image, mask, bbox))
            row.update(boundary_features(image, mask))
            row.update(local_cache[bbox_id])
            for kind in CANDIDATE_TYPES:
                row[f"candidate_type__{kind}"] = float(c["candidate_type"] == kind)
            rows.append(row)
        print(f"[{image_index}/{len(meta_paths)}] {image_id}: {len(candidates)} candidates", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    print(f"candidate_table: {out} rows={len(rows)}")


if __name__ == "__main__":
    main()
