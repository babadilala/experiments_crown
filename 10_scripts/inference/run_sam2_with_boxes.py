#!/usr/bin/env python3
"""Run SAM2 on benchmark images with full-image or box prompts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--bbox-dir", default="01_data/benchmark_v1/bboxes")
    parser.add_argument("--test-list", default="01_data/benchmark_v1/test_image_list.txt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sam2-config", required=True)
    parser.add_argument("--sam2-checkpoint", required=True)
    parser.add_argument("--mode", choices=["full_image", "box"], required=True)
    parser.add_argument("--box-expand-ratio", type=float, default=0.0)
    parser.add_argument("--adaptive-expand", action="store_true")
    parser.add_argument("--square-expand", action="store_true")
    parser.add_argument("--square-expand-ratio", type=float, default=0.15)
    parser.add_argument(
        "--prompt-strategy",
        choices=[
            "box_only",
            "center_positive",
            "center_positive_corner_negative",
            "density_negative",
            "small_tree_adaptive",
        ],
        default="box_only",
    )
    parser.add_argument("--negative-offset-ratio", type=float, default=0.10)
    parser.add_argument("--density-radius", type=float, default=96.0)
    parser.add_argument("--density-max-negatives", type=int, default=4)
    parser.add_argument("--small-tree-box-area", type=float, default=2860.0)
    parser.add_argument("--small-tree-shrink-ratio", type=float, default=0.05)
    parser.add_argument("--adaptive-small-area", type=float, default=2500.0)
    parser.add_argument("--adaptive-medium-area", type=float, default=5000.0)
    parser.add_argument("--adaptive-large-area", type=float, default=10000.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--points-per-side", type=int, default=16)
    parser.add_argument("--pred-iou-thresh", type=float, default=0.5)
    parser.add_argument("--stability-score-thresh", type=float, default=0.7)
    return parser.parse_args()


def read_test_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        candidate = image_dir / f"{image_id}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Image not found for {image_id} in {image_dir}")


def adaptive_ratio(area: float, small_area: float, medium_area: float, large_area: float) -> float:
    if area <= small_area:
        return 0.25
    if area <= medium_area:
        return 0.20
    if area <= large_area:
        return 0.15
    return 0.10


def expand_box(box: dict, width: int, height: int, ratio: float) -> list[int]:
    x1, y1, x2, y2 = [float(box[k]) for k in ("x1", "y1", "x2", "y2")]
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1
    dx = bw * ratio / 2.0
    dy = bh * ratio / 2.0
    return [
        max(0, int(np.floor(x1 - dx))),
        max(0, int(np.floor(y1 - dy))),
        min(width - 1, int(np.ceil(x2 + dx))),
        min(height - 1, int(np.ceil(y2 + dy))),
    ]


def square_expand_box(box: dict, width: int, height: int, ratio: float) -> list[int]:
    x1, y1, x2, y2 = [float(box[k]) for k in ("x1", "y1", "x2", "y2")]
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    side = max(bw, bh) * (1.0 + ratio)
    half = side / 2.0
    return [
        max(0, int(np.floor(cx - half))),
        max(0, int(np.floor(cy - half))),
        min(width - 1, int(np.ceil(cx + half))),
        min(height - 1, int(np.ceil(cy + half))),
    ]


def shrink_box_xyxy(box: list[int], width: int, height: int, ratio: float) -> list[int]:
    if ratio <= 0:
        return box
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1 + 1.0)
    bh = max(1.0, y2 - y1 + 1.0)
    dx = bw * ratio / 2.0
    dy = bh * ratio / 2.0
    return [
        max(0, int(np.floor(x1 + dx))),
        max(0, int(np.floor(y1 + dy))),
        min(width - 1, int(np.ceil(x2 - dx))),
        min(height - 1, int(np.ceil(y2 - dy))),
    ]


def prompt_box_for_item(item: dict, width: int, height: int, args: argparse.Namespace) -> list[int]:
    bbox = item["bbox"]
    if args.square_expand:
        return square_expand_box(bbox, width, height, args.square_expand_ratio)
    ratio = args.box_expand_ratio
    if args.adaptive_expand:
        area = float(bbox["w"] * bbox["h"])
        ratio = adaptive_ratio(
            area,
            args.adaptive_small_area,
            args.adaptive_medium_area,
            args.adaptive_large_area,
        )
    return expand_box(bbox, width, height, ratio)


def box_center(box: list[int]) -> tuple[float, float]:
    return ((float(box[0]) + float(box[2])) / 2.0, (float(box[1]) + float(box[3])) / 2.0)


def clip_point(x: float, y: float, width: int, height: int) -> tuple[float, float]:
    return (float(np.clip(x, 0, width - 1)), float(np.clip(y, 0, height - 1)))


def corner_negative_points(box: list[int], width: int, height: int, offset_ratio: float) -> list[tuple[float, float]]:
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1 + 1.0)
    bh = max(1.0, y2 - y1 + 1.0)
    dx = bw * offset_ratio
    dy = bh * offset_ratio
    return [
        clip_point(x1 - dx, y1 - dy, width, height),
        clip_point(x2 + dx, y1 - dy, width, height),
        clip_point(x1 - dx, y2 + dy, width, height),
        clip_point(x2 + dx, y2 + dy, width, height),
    ]


def density_negative_points(
    box: list[int],
    center: tuple[float, float],
    all_centers: list[tuple[float, float]],
    width: int,
    height: int,
    radius: float,
    max_negatives: int,
    offset_ratio: float,
) -> list[tuple[float, float]]:
    cx, cy = center
    x1, y1, x2, y2 = [float(v) for v in box]
    bw = max(1.0, x2 - x1 + 1.0)
    bh = max(1.0, y2 - y1 + 1.0)
    candidates: list[tuple[float, float, float]] = []
    for nx, ny in all_centers:
        dist = float(np.hypot(nx - cx, ny - cy))
        if 1e-6 < dist <= radius:
            candidates.append((dist, nx, ny))
    candidates.sort(key=lambda item: item[0])
    negatives: list[tuple[float, float]] = []
    for _, nx, ny in candidates[:max_negatives]:
        vx = nx - cx
        vy = ny - cy
        scale_x = (bw * (0.5 + offset_ratio)) / abs(vx) if abs(vx) > 1e-6 else float("inf")
        scale_y = (bh * (0.5 + offset_ratio)) / abs(vy) if abs(vy) > 1e-6 else float("inf")
        scale = min(scale_x, scale_y)
        if not np.isfinite(scale):
            scale = 0.6
        negatives.append(clip_point(cx + vx * scale, cy + vy * scale, width, height))
    return negatives


def prompt_points_for_item(
    item: dict,
    prompt_box: list[int],
    all_centers: list[tuple[float, float]],
    width: int,
    height: int,
    args: argparse.Namespace,
) -> tuple[np.ndarray | None, np.ndarray | None, list[dict[str, object]]]:
    if args.prompt_strategy == "box_only":
        return None, None, []

    center = box_center(prompt_box)
    points: list[tuple[float, float]] = [center]
    labels: list[int] = [1]

    if args.prompt_strategy == "center_positive_corner_negative":
        negatives = corner_negative_points(prompt_box, width, height, args.negative_offset_ratio)
        points.extend(negatives)
        labels.extend([0] * len(negatives))
    elif args.prompt_strategy == "density_negative":
        negatives = density_negative_points(
            prompt_box,
            center,
            all_centers,
            width,
            height,
            args.density_radius,
            args.density_max_negatives,
            args.negative_offset_ratio,
        )
        if not negatives:
            negatives = corner_negative_points(prompt_box, width, height, args.negative_offset_ratio)
        points.extend(negatives)
        labels.extend([0] * len(negatives))
    elif args.prompt_strategy == "small_tree_adaptive":
        area = float(item["bbox"]["w"] * item["bbox"]["h"])
        if area > args.small_tree_box_area:
            negatives = corner_negative_points(prompt_box, width, height, args.negative_offset_ratio)
            points.extend(negatives)
            labels.extend([0] * len(negatives))

    metadata = [
        {"x": round(float(x), 3), "y": round(float(y), 3), "label": int(label)}
        for (x, y), label in zip(points, labels)
    ]
    return np.asarray(points, dtype=np.float32), np.asarray(labels, dtype=np.int32), metadata


def masks_to_instance_mask(mask_items: list[np.ndarray], height: int, width: int) -> np.ndarray:
    instance = np.zeros((height, width), dtype=np.uint16)
    for idx, mask in enumerate(mask_items, start=1):
        instance[np.asarray(mask, dtype=bool)] = idx
    return instance


def mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[int]]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        polygons.append(contour.reshape(-1, 2).astype(int).tolist())
    return polygons


def save_outputs(
    image: np.ndarray,
    image_id: str,
    masks: list[np.ndarray],
    scores: list[float],
    output_dir: Path,
    prompt_boxes: list[list[int]] | None,
    prompt_points: list[list[dict[str, object]]] | None = None,
) -> dict[str, str | int]:
    height, width = image.shape[:2]
    mask_dir = output_dir / "masks"
    polygon_dir = output_dir / "polygons"
    overlay_dir = output_dir / "overlays"
    raw_dir = output_dir / "raw_outputs"
    for directory in [mask_dir, polygon_dir, overlay_dir, raw_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    instance_mask = masks_to_instance_mask(masks, height, width)
    mask_path = mask_dir / f"{image_id}.png"
    Image.fromarray(instance_mask).save(mask_path)

    instances = []
    for idx, mask in enumerate(masks, start=1):
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        bbox = {
            "x1": int(xs.min()),
            "y1": int(ys.min()),
            "x2": int(xs.max()),
            "y2": int(ys.max()),
            "w": int(xs.max() - xs.min() + 1),
            "h": int(ys.max() - ys.min() + 1),
        }
        instances.append(
            {
                "instance_id": idx,
                "score": float(scores[idx - 1]) if idx - 1 < len(scores) else "",
                "bbox": bbox,
                "polygons": mask_to_polygons(mask),
            }
        )
    polygon_path = polygon_dir / f"{image_id}.json"
    polygon_path.write_text(
        json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    raw_path = raw_dir / f"{image_id}.json"
    raw_path.write_text(
        json.dumps(
            {
                "image_id": image_id,
                "num_instances": len(instances),
                "scores": scores,
                "prompt_boxes": prompt_boxes or [],
                "prompt_points": prompt_points or [],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    overlay = Image.fromarray(image).convert("RGB")
    draw = ImageDraw.Draw(overlay, "RGBA")
    rng = np.random.default_rng(2026)
    for idx in range(1, int(instance_mask.max()) + 1):
        color = tuple(int(v) for v in rng.integers(30, 230, size=3)) + (80,)
        ys, xs = np.where(instance_mask == idx)
        if len(xs) == 0:
            continue
        mask_img = Image.new("RGBA", overlay.size, (0, 0, 0, 0))
        mask_arr = np.array(mask_img)
        mask_arr[instance_mask == idx] = color
        overlay = Image.alpha_composite(overlay.convert("RGBA"), Image.fromarray(mask_arr))
    draw = ImageDraw.Draw(overlay, "RGBA")
    if prompt_boxes:
        for box in prompt_boxes:
            draw.rectangle(box, outline=(255, 50, 50, 230), width=2)
    overlay_path = overlay_dir / f"{image_id}.png"
    overlay.convert("RGB").save(overlay_path)

    return {
        "image_id": image_id,
        "pred_mask_path": str(mask_path),
        "pred_polygon_path": str(polygon_path),
        "overlay_path": str(overlay_path),
        "raw_output_path": str(raw_path),
        "num_instances": len(instances),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    image_dir = Path(args.image_dir)
    bbox_dir = Path(args.bbox_dir)
    test_ids = read_test_ids(Path(args.test_list))
    if args.max_images > 0:
        test_ids = test_ids[: args.max_images]

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model = build_sam2(args.sam2_config, args.sam2_checkpoint, device=device)
    predictor = None
    mask_generator = None
    if args.mode == "box":
        predictor = SAM2ImagePredictor(model)
    else:
        mask_generator = SAM2AutomaticMaskGenerator(
            model,
            points_per_side=args.points_per_side,
            pred_iou_thresh=args.pred_iou_thresh,
            stability_score_thresh=args.stability_score_thresh,
        )

    rows = []
    start = time.time()
    with torch.inference_mode():
        for index, image_id in enumerate(test_ids, start=1):
            image_path = find_image(image_dir, image_id)
            image = np.array(Image.open(image_path).convert("RGB"))
            height, width = image.shape[:2]
            masks: list[np.ndarray] = []
            scores: list[float] = []
            prompt_boxes: list[list[int]] = []
            prompt_points: list[list[dict[str, object]]] = []
            if args.mode == "box":
                assert predictor is not None
                bbox_json = json.loads((bbox_dir / f"{image_id}.json").read_text(encoding="utf-8"))
                predictor.set_image(image)
                items = list(bbox_json.get("boxes", []))
                boxes = [prompt_box_for_item(item, width, height, args) for item in items]
                if args.prompt_strategy == "small_tree_adaptive":
                    boxes = [
                        shrink_box_xyxy(box, width, height, args.small_tree_shrink_ratio)
                        if float(item["bbox"]["w"] * item["bbox"]["h"]) <= args.small_tree_box_area
                        else box
                        for item, box in zip(items, boxes)
                    ]
                all_centers = [box_center(box) for box in boxes]
                for item, box in zip(items, boxes):
                    point_coords, point_labels, point_meta = prompt_points_for_item(
                        item,
                        box,
                        all_centers,
                        width,
                        height,
                        args,
                    )
                    pred_masks, pred_scores, _ = predictor.predict(
                        box=np.array(box, dtype=np.float32),
                        point_coords=point_coords,
                        point_labels=point_labels,
                        multimask_output=False,
                    )
                    if len(pred_masks) > 0:
                        masks.append(pred_masks[0].astype(bool))
                        scores.append(float(pred_scores[0]) if len(pred_scores) else 0.0)
                        prompt_boxes.append(box)
                        prompt_points.append(point_meta)
            else:
                assert mask_generator is not None
                generated = mask_generator.generate(image)
                generated = sorted(generated, key=lambda item: item.get("area", 0), reverse=True)
                for item in generated:
                    masks.append(np.asarray(item["segmentation"], dtype=bool))
                    scores.append(float(item.get("predicted_iou", 0.0)))
            row = save_outputs(image, image_id, masks, scores, output_dir, prompt_boxes, prompt_points)
            row["image_path"] = str(image_path)
            row["elapsed_sec_total"] = round(time.time() - start, 2)
            rows.append(row)
            print(f"[{index}/{len(test_ids)}] {image_id}: {len(masks)} masks", flush=True)

    index_path = output_dir / "prediction_index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "image_id",
            "image_path",
            "pred_mask_path",
            "pred_polygon_path",
            "overlay_path",
            "raw_output_path",
            "num_instances",
            "elapsed_sec_total",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"prediction_index: {index_path}")


if __name__ == "__main__":
    main()
