#!/usr/bin/env python3
"""Run YOLO segmentation inference and export masks, polygons, and COCO predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

try:
    from ultralytics import YOLO
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "Ultralytics is required. Please use the crown-cuda environment: "
        "/home/yongjian/anaconda3/envs/crown-cuda/bin/python"
    ) from exc


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CATEGORY = {"id": 1, "name": "eucalyptus", "supercategory": "tree_crown"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--weights", default="models/yolo_seg/best.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--device", default="0")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_test_images(config: dict[str, Any]) -> list[Path]:
    dataset_dir = Path(config["output"]["dataset_dir"])
    list_path = dataset_dir / "compare_yolo_seg" / "test.txt"
    if list_path.exists():
        return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = Path(config["test_image_dir"])
    return sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))


def polygon_to_mask(polygons: list[np.ndarray], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in polygons:
        if poly.shape[0] < 3:
            continue
        pts = poly.copy()
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
    return mask


def mask_to_polygons(mask: np.ndarray) -> list[list[float]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        pts = contour.reshape(-1, 2).astype(float)
        flat: list[float] = []
        for x, y in pts:
            flat.extend([round(float(x), 3), round(float(y), 3)])
        if len(flat) >= 6:
            polygons.append(flat)
    return polygons


def bbox_from_mask(mask: np.ndarray) -> list[float]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    return [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]


def ensure_empty_or_allowed(pred_json: Path, overwrite: bool) -> None:
    if pred_json.exists() and not overwrite:
        raise SystemExit(f"Prediction JSON exists and will not be overwritten: {pred_json}\nUse --overwrite to regenerate.")


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"Missing YOLO-seg weights: {weights}")
    pred_dir = Path(config["methods"]["yolo_seg"]["pred_dir"])
    pred_json = pred_dir / "predictions.json"
    ensure_empty_or_allowed(pred_json, args.overwrite)

    mask_dir = pred_dir / "instance_masks"
    binary_dir = pred_dir / "binary_masks"
    polygon_dir = pred_dir / "polygons"
    overlay_dir = pred_dir / "overlays"
    for path in [pred_dir, mask_dir, binary_dir, polygon_dir, overlay_dir]:
        path.mkdir(parents=True, exist_ok=True)

    images = read_test_images(config)
    model = YOLO(str(weights))
    coco = {"images": [], "annotations": [], "categories": [CATEGORY]}
    ann_id = 1
    print(f"[infer_compare_yolo_seg] weights={weights}")
    print(f"[infer_compare_yolo_seg] images={len(images)}, conf={args.conf}, iou={args.iou}, imgsz={args.imgsz}")

    for image_idx, image_path in enumerate(images, start=1):
        with Image.open(image_path) as im:
            width, height = im.size
            rgb = np.asarray(im.convert("RGB"))
        result = model.predict(
            source=str(image_path),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
            task="segment",
        )[0]
        instance_mask = np.zeros((height, width), dtype=np.uint16)
        binary_mask = np.zeros((height, width), dtype=np.uint8)
        overlay = rgb.copy()
        image_polygons: list[dict[str, Any]] = []

        scores = result.boxes.conf.detach().cpu().numpy() if result.boxes is not None and result.boxes.conf is not None else np.array([])
        xy_polys = result.masks.xy if result.masks is not None else []
        kept_count = 0
        for det_idx, poly in enumerate(xy_polys):
            poly_arr = np.asarray(poly, dtype=np.float32)
            mask = polygon_to_mask([poly_arr], height, width)
            if int(mask.sum()) <= 0:
                continue
            kept_count += 1
            instance_mask[mask > 0] = kept_count
            binary_mask[mask > 0] = 255
            color = np.array([(37 * kept_count) % 255, (97 * kept_count) % 255, (173 * kept_count) % 255], dtype=np.uint8)
            overlay[mask > 0] = (0.55 * overlay[mask > 0] + 0.45 * color).astype(np.uint8)
            polygons = mask_to_polygons(mask)
            if not polygons:
                continue
            score = float(scores[det_idx]) if det_idx < len(scores) else 1.0
            bbox = bbox_from_mask(mask)
            image_polygons.append(
                {
                    "instance_id": kept_count,
                    "score": round(score, 6),
                    "segmentation": polygons,
                    "bbox": [round(v, 3) for v in bbox],
                    "area": int(mask.sum()),
                }
            )
            coco["annotations"].append(
                {
                    "id": ann_id,
                    "image_id": image_idx,
                    "category_id": 1,
                    "segmentation": polygons,
                    "area": int(mask.sum()),
                    "bbox": [round(v, 3) for v in bbox],
                    "score": round(score, 6),
                    "instance_id": kept_count,
                }
            )
            ann_id += 1

        stem = image_path.stem
        Image.fromarray(instance_mask).save(mask_dir / f"{stem}.png")
        Image.fromarray(binary_mask).save(binary_dir / f"{stem}.png")
        Image.fromarray(overlay).save(overlay_dir / f"{stem}.jpg")
        (polygon_dir / f"{stem}.json").write_text(
            json.dumps({"image": image_path.name, "instances": image_polygons}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        coco["images"].append({"id": image_idx, "file_name": image_path.name, "width": width, "height": height, "source_path": str(image_path)})
        print(f"[{image_idx}/{len(images)}] {stem}: instances={kept_count}")

    pred_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[infer_compare_yolo_seg] predictions_json={pred_json}")


if __name__ == "__main__":
    main()
