#!/usr/bin/env python3
"""Run SAM3 text-prompt segmentation on benchmark_v1 images."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--bbox-dir", default="04_predictions/E04_yolo_detection_baseline/bboxes")
    parser.add_argument("--test-list", default="01_data/benchmark_v1/test_image_list.txt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sam3-source-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--text-prompts", nargs="+", default=["tree crown", "eucalyptus crown", "eucalyptus tree crown"])
    parser.add_argument("--mode", choices=["full_image", "yolo_box_crop"], default="full_image")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16"], default="auto")
    parser.add_argument("--processor-confidence-threshold", type=float, default=0.0)
    parser.add_argument("--score-threshold", type=float, default=0.05)
    parser.add_argument("--dedup-iou-threshold", type=float, default=0.80)
    parser.add_argument("--min-mask-area", type=int, default=20)
    parser.add_argument("--max-images", type=int, default=5)
    parser.add_argument("--max-boxes-per-image", type=int, default=0, help="0 means all boxes; applies only to yolo_box_crop mode.")
    return parser.parse_args()


def read_test_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in IMAGE_EXTS:
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(f"Image not found for {image_id}")


def import_sam3(source_dir: Path) -> tuple[Any, Any]:
    sys.path.insert(0, str(source_dir))
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model_builder import build_sam3_image_model

    return Sam3Processor, build_sam3_image_model


def load_sam3(args: argparse.Namespace) -> Any:
    Sam3Processor, build_sam3_image_model = import_sam3(Path(args.sam3_source_dir))
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    model = build_sam3_image_model(
        checkpoint_path=str(Path(args.checkpoint)),
        load_from_HF=False,
        device=device,
    )
    precision = args.precision
    if precision == "auto":
        precision = "fp32"
    if precision == "fp32" or device == "cpu":
        model = model.float()
    args.runtime_device = device
    args.runtime_precision = precision
    return Sam3Processor(model, device=device, confidence_threshold=args.processor_confidence_threshold), device


def tensor_to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
        if value.dtype in {torch.bfloat16, torch.float16}:
            value = value.float()
        value = value.cpu().numpy()
    return np.asarray(value)


def normalize_masks(masks: np.ndarray) -> np.ndarray:
    if masks.size == 0:
        return np.zeros((0, 1, 1), dtype=bool)
    if masks.ndim == 4:
        masks = masks[:, 0, :, :]
    if masks.ndim == 2:
        masks = masks[None, :, :]
    return masks > 0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def add_mask_if_new(
    kept: list[dict[str, Any]],
    mask: np.ndarray,
    score: float,
    prompt: str,
    dedup_iou_threshold: float,
    min_mask_area: int,
) -> None:
    area = int(mask.sum())
    if area < min_mask_area:
        return
    for old in kept:
        if mask_iou(mask, old["mask"]) >= dedup_iou_threshold:
            if score > old["score"]:
                old.update({"mask": mask, "score": score, "prompt": prompt, "area": area})
            return
    kept.append({"mask": mask, "score": score, "prompt": prompt, "area": area})


def predict_full_image(processor: Any, image: Image.Image, prompts: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    use_autocast = str(getattr(args, "runtime_device", args.device)).startswith("cuda") and args.precision in {"auto", "bf16"}
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
        state = processor.set_image(image)
    kept: list[dict[str, Any]] = []
    for prompt in prompts:
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_autocast):
            output = processor.set_text_prompt(state=state, prompt=prompt)
        masks = normalize_masks(tensor_to_numpy(output.get("masks", [])))
        scores = tensor_to_numpy(output.get("scores", []))
        if scores.size == 0:
            scores = np.ones((masks.shape[0],), dtype=np.float32)
        for mask, score in zip(masks, scores):
            score = float(score)
            if score < args.score_threshold:
                continue
            add_mask_if_new(kept, mask, score, prompt, args.dedup_iou_threshold, args.min_mask_area)
    return sorted(kept, key=lambda item: item["score"], reverse=True)


def clip_box(box: dict[str, Any], width: int, height: int) -> tuple[int, int, int, int]:
    x1 = max(0, min(width - 1, int(round(float(box["x1"])))))
    y1 = max(0, min(height - 1, int(round(float(box["y1"])))))
    x2 = max(0, min(width - 1, int(round(float(box["x2"])))))
    y2 = max(0, min(height - 1, int(round(float(box["y2"])))))
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def predict_box_crops(processor: Any, image: Image.Image, bbox_path: Path, prompts: list[str], args: argparse.Namespace) -> list[dict[str, Any]]:
    width, height = image.size
    data = json.loads(bbox_path.read_text(encoding="utf-8")) if bbox_path.exists() else {"boxes": []}
    boxes = data.get("boxes", [])
    if args.max_boxes_per_image > 0:
        boxes = boxes[: args.max_boxes_per_image]
    kept: list[dict[str, Any]] = []
    for box_index, item in enumerate(boxes, start=1):
        x1, y1, x2, y2 = clip_box(item["bbox"], width, height)
        crop = image.crop((x1, y1, x2 + 1, y2 + 1))
        crop_items = predict_full_image(processor, crop, prompts, args)
        for crop_item in crop_items[:1]:
            mask = np.zeros((height, width), dtype=bool)
            crop_mask = crop_item["mask"]
            crop_h = min(crop_mask.shape[0], y2 - y1 + 1)
            crop_w = min(crop_mask.shape[1], x2 - x1 + 1)
            mask[y1 : y1 + crop_h, x1 : x1 + crop_w] = crop_mask[:crop_h, :crop_w]
            add_mask_if_new(
                kept,
                mask,
                float(crop_item["score"]),
                str(crop_item["prompt"]),
                args.dedup_iou_threshold,
                args.min_mask_area,
            )
            kept[-1]["source_box_index"] = box_index
    return sorted(kept, key=lambda item: item["score"], reverse=True)


def masks_to_instance_mask(items: list[dict[str, Any]], height: int, width: int) -> np.ndarray:
    instance = np.zeros((height, width), dtype=np.uint16)
    for idx, item in enumerate(items, start=1):
        instance[item["mask"]] = idx
    return instance


def mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[int]]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        polygons.append(contour.reshape(-1, 2).astype(int).tolist())
    return polygons


def save_outputs(image: np.ndarray, image_id: str, items: list[dict[str, Any]], output_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    height, width = image.shape[:2]
    mask_dir = output_dir / "masks"
    polygon_dir = output_dir / "polygons"
    overlay_dir = output_dir / "overlays"
    raw_dir = output_dir / "raw_outputs"
    for directory in [mask_dir, polygon_dir, overlay_dir, raw_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    instance_mask = masks_to_instance_mask(items, height, width)
    mask_path = mask_dir / f"{image_id}.png"
    Image.fromarray(instance_mask).save(mask_path)

    instances = []
    for idx, item in enumerate(items, start=1):
        ys, xs = np.where(item["mask"])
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
                "score": float(item["score"]),
                "prompt": item["prompt"],
                "area": int(item["area"]),
                "bbox": bbox,
                "polygons": mask_to_polygons(item["mask"]),
            }
        )

    polygon_path = polygon_dir / f"{image_id}.json"
    polygon_path.write_text(json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")

    raw_path = raw_dir / f"{image_id}.json"
    raw_path.write_text(
        json.dumps(
            {
                "image_id": image_id,
                "mode": args.mode,
                "text_prompts": args.text_prompts,
                "score_threshold": args.score_threshold,
                "dedup_iou_threshold": args.dedup_iou_threshold,
                "num_instances": len(instances),
                "instances": [{"score": row["score"], "prompt": row["prompt"], "area": row["area"]} for row in instances],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    overlay = Image.fromarray(image).convert("RGBA")
    rng = np.random.default_rng(2027)
    for idx in range(1, int(instance_mask.max()) + 1):
        color = tuple(int(v) for v in rng.integers(30, 230, size=3)) + (90,)
        mask_arr = np.zeros((height, width, 4), dtype=np.uint8)
        mask_arr[instance_mask == idx] = color
        overlay = Image.alpha_composite(overlay, Image.fromarray(mask_arr))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.rectangle([0, 0, width, 24], fill=(0, 0, 0, 170))
    draw.text((6, 5), f"{image_id} | {args.mode} | SAM3 instances={len(instances)}", fill=(255, 255, 255, 255))
    overlay_path = overlay_dir / f"{image_id}.png"
    overlay.convert("RGB").save(overlay_path)

    return {
        "image_id": image_id,
        "pred_mask_path": str(mask_path),
        "pred_polygon_path": str(polygon_path),
        "overlay_path": str(overlay_path),
        "raw_output_path": str(raw_path),
        "num_instances": len(instances),
        "best_score": max([float(item["score"]) for item in items], default=math.nan),
        "prompts": "|".join(args.text_prompts),
        "mode": args.mode,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    test_ids = read_test_ids(Path(args.test_list))
    if args.max_images > 0:
        test_ids = test_ids[: args.max_images]

    processor, used_device = load_sam3(args)
    rows = []
    start = time.time()
    for index, image_id in enumerate(test_ids, start=1):
        image_path = find_image(Path(args.image_dir), image_id)
        image_pil = Image.open(image_path).convert("RGB")
        image_np = np.array(image_pil)
        if args.mode == "full_image":
            items = predict_full_image(processor, image_pil, args.text_prompts, args)
        else:
            items = predict_box_crops(processor, image_pil, Path(args.bbox_dir) / f"{image_id}.json", args.text_prompts, args)
        row = save_outputs(image_np, image_id, items, output_dir, args)
        row["image_path"] = str(image_path)
        row["elapsed_sec_total"] = round(time.time() - start, 2)
        row["device"] = used_device
        rows.append(row)
        print(f"[{index}/{len(test_ids)}] {image_id}: {len(items)} SAM3 masks", flush=True)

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
            "best_score",
            "prompts",
            "mode",
            "device",
            "elapsed_sec_total",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"prediction_index: {index_path}")


if __name__ == "__main__":
    main()
