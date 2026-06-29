#!/usr/bin/env python3
"""Generate cached SAM2 mask candidates for every E10+E12 YOLO box."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


CANDIDATE_TYPES = [
    "raw_box",
    "micro_shrink_box_0.97",
    "micro_expand_box_1.03",
    "micro_expand_box_1.05",
    "box_plus_center_point",
    "box_plus_weak_negative_points",
    "raw_box_plus_E23_light_refine",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--bbox-dir", default="04_predictions/E12_small_tree_recall_enhancement/E12_B_small_box_keep_strategy_yolo/bboxes")
    parser.add_argument("--split-dir", default="01_data/yolo_detection_v2_single_class")
    parser.add_argument("--output-dir", default="04_predictions/E25_iou_aware_candidate_selection/candidate_cache")
    parser.add_argument("--sam2-config", default="configs/sam2/sam2_hiera_t.yaml")
    parser.add_argument("--sam2-checkpoint", default="/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit-images", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_split_ids(split_dir: Path) -> list[tuple[str, str]]:
    rows = []
    for split in ["train", "val", "test"]:
        path = split_dir / f"{split}.txt"
        rows.extend((line.strip(), split) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return rows


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(image_id)


def scale_box(bbox: dict, scale: float, width: int, height: int) -> list[int]:
    x1, y1, x2, y2 = [float(bbox[k]) for k in ["x1", "y1", "x2", "y2"]]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    bw = max(2.0, (x2 - x1 + 1.0) * scale)
    bh = max(2.0, (y2 - y1 + 1.0) * scale)
    return [
        max(0, int(np.floor(cx - bw / 2))),
        max(0, int(np.floor(cy - bh / 2))),
        min(width - 1, int(np.ceil(cx + bw / 2))),
        min(height - 1, int(np.ceil(cy + bh / 2))),
    ]


def prompt_points(box: list[int], kind: str, width: int, height: int) -> tuple[np.ndarray | None, np.ndarray | None]:
    if kind not in {"box_plus_center_point", "box_plus_weak_negative_points"}:
        return None, None
    x1, y1, x2, y2 = [float(v) for v in box]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    points = [[cx, cy]]
    labels = [1]
    if kind == "box_plus_weak_negative_points":
        bw, bh = max(1.0, x2 - x1 + 1), max(1.0, y2 - y1 + 1)
        points.extend([
            [float(np.clip(x1 - 0.03 * bw, 0, width - 1)), float(np.clip(y1 - 0.03 * bh, 0, height - 1))],
            [float(np.clip(x2 + 0.03 * bw, 0, width - 1)), float(np.clip(y2 + 0.03 * bh, 0, height - 1))],
        ])
        labels.extend([0, 0])
    return np.asarray(points, dtype=np.float32), np.asarray(labels, dtype=np.int32)


def light_refine(mask: np.ndarray) -> np.ndarray:
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    refined = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, close_kernel)
    refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, open_kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(refined, 8)
    if count > 1:
        keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        refined = (labels == keep).astype(np.uint8)
    return refined.astype(bool)


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    bbox_dir = Path(args.bbox_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_split_ids(Path(args.split_dir))
    if args.limit_images > 0:
        rows = [row for split in ["train", "val", "test"] for row in [r for r in rows if r[1] == split][: args.limit_images]]

    device = args.device if not args.device.startswith("cuda") or torch.cuda.is_available() else "cpu"
    model = build_sam2(args.sam2_config, args.sam2_checkpoint, device=device)
    predictor = SAM2ImagePredictor(model)
    started = time.time()
    failures = []
    with torch.inference_mode():
        for index, (image_id, split) in enumerate(rows, start=1):
            npz_path = output_dir / f"{image_id}.npz"
            meta_path = output_dir / f"{image_id}.json"
            if npz_path.exists() and meta_path.exists() and not args.force:
                print(f"[{index}/{len(rows)}] cached {image_id}", flush=True)
                continue
            try:
                image_path = find_image(image_dir, image_id)
                image = np.array(Image.open(image_path).convert("RGB"))
                height, width = image.shape[:2]
                box_data = json.loads((bbox_dir / f"{image_id}.json").read_text(encoding="utf-8"))
                boxes = list(box_data.get("boxes", []))
                predictor.set_image(image)
                masks = []
                candidates = []
                for bbox_index, item in enumerate(boxes, start=1):
                    raw_mask = None
                    raw_score = 0.0
                    for candidate_index, candidate_type in enumerate(CANDIDATE_TYPES, start=1):
                        if candidate_type == "raw_box_plus_E23_light_refine":
                            mask = light_refine(raw_mask) if raw_mask is not None else np.zeros((height, width), dtype=bool)
                            score = raw_score
                            box = scale_box(item["bbox"], 1.0, width, height)
                        else:
                            scale = {
                                "raw_box": 1.0,
                                "micro_shrink_box_0.97": 0.97,
                                "micro_expand_box_1.03": 1.03,
                                "micro_expand_box_1.05": 1.05,
                                "box_plus_center_point": 1.0,
                                "box_plus_weak_negative_points": 1.0,
                            }[candidate_type]
                            box = scale_box(item["bbox"], scale, width, height)
                            point_coords, point_labels = prompt_points(box, candidate_type, width, height)
                            pred_masks, pred_scores, _ = predictor.predict(
                                box=np.asarray(box, dtype=np.float32),
                                point_coords=point_coords,
                                point_labels=point_labels,
                                multimask_output=False,
                            )
                            mask = pred_masks[0].astype(bool) if len(pred_masks) else np.zeros((height, width), dtype=bool)
                            score = float(pred_scores[0]) if len(pred_scores) else 0.0
                            if candidate_type == "raw_box":
                                raw_mask, raw_score = mask.copy(), score
                        masks.append(mask.astype(np.uint8))
                        candidates.append({
                            "image_id": image_id,
                            "image_path": str(image_path),
                            "split": split,
                            "bbox_id": bbox_index,
                            "candidate_id": candidate_index,
                            "candidate_type": candidate_type,
                            "yolo_conf": float(item.get("confidence", 0.0)),
                            "bbox_xyxy": box,
                            "source_bbox_xyxy": [item["bbox"][k] for k in ["x1", "y1", "x2", "y2"]],
                            "is_small_box": bool(item.get("is_small_box_candidate", False)),
                            "sam_pred_iou": score,
                            "sam_stability_score": None,
                            "mask_threshold_value": None,
                            "cache_index": len(masks) - 1,
                        })
                np.savez_compressed(npz_path, masks=np.asarray(masks, dtype=np.uint8))
                meta_path.write_text(json.dumps({
                    "image_id": image_id,
                    "split": split,
                    "width": width,
                    "height": height,
                    "num_boxes": len(boxes),
                    "candidate_types": CANDIDATE_TYPES,
                    "candidates": candidates,
                    "notes": "SAM2 stability/logit-threshold candidates skipped: current predictor path exposes score but no stable full-resolution logit contract.",
                }, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"[{index}/{len(rows)}] {image_id}: {len(boxes)} boxes, {len(candidates)} candidates", flush=True)
            except Exception as exc:
                failures.append({"image_id": image_id, "split": split, "error": repr(exc)})
                print(f"[{index}/{len(rows)}] FAILED {image_id}: {exc!r}", flush=True)
    (output_dir / "generation_summary.json").write_text(json.dumps({
        "images_requested": len(rows),
        "candidate_types": CANDIDATE_TYPES,
        "elapsed_sec": round(time.time() - started, 2),
        "failures": failures,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    if failures:
        raise RuntimeError(f"Candidate generation failed for {len(failures)} images")


if __name__ == "__main__":
    main()
