#!/usr/bin/env python3
"""Filter SAM2 instance masks with lightweight false-positive rules."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--input-pred", required=True)
    parser.add_argument("--output-pred", required=True)
    parser.add_argument("--bbox-dir", default="")
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--min-mask-area", type=float, default=0.0)
    parser.add_argument("--max-mask-area", type=float, default=0.0)
    parser.add_argument("--min-mask-box-ratio", type=float, default=0.0)
    parser.add_argument("--max-mask-box-ratio", type=float, default=0.0)
    parser.add_argument("--min-solidity", type=float, default=0.0)
    parser.add_argument("--max-aspect-ratio", type=float, default=0.0)
    parser.add_argument("--min-yolo-conf", type=float, default=0.0)
    parser.add_argument("--conf-area-joint", action="store_true")
    parser.add_argument("--save-filter-log", required=True)
    return parser.parse_args()


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def find_image(image_dir: Path, image_id: str) -> Path | None:
    for ext in IMAGE_EXTS:
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            return path
    return None


def load_yolo_boxes(bbox_dir: Path | None, image_id: str) -> list[dict]:
    if bbox_dir is None:
        return []
    path = bbox_dir / f"{image_id}.json"
    if not path.exists():
        return []
    data = json.loads(path.read_text(encoding="utf-8"))
    return list(data.get("boxes", []))


def bbox_area(box: dict | None) -> float:
    if not box:
        return 0.0
    bbox = box.get("bbox", box)
    if "w" in bbox and "h" in bbox:
        return float(bbox["w"]) * float(bbox["h"])
    return max(0.0, float(bbox.get("x2", 0)) - float(bbox.get("x1", 0)) + 1.0) * max(
        0.0,
        float(bbox.get("y2", 0)) - float(bbox.get("y1", 0)) + 1.0,
    )


def mask_geometry(mask: np.ndarray, box: dict | None) -> dict[str, float]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return {
            "mask_area": 0.0,
            "bbox_area": bbox_area(box),
            "mask_box_ratio": 0.0,
            "aspect_ratio": 0.0,
            "solidity": 0.0,
        }
    mask_area = float(len(xs))
    w = float(xs.max() - xs.min() + 1)
    h = float(ys.max() - ys.min() + 1)
    ref_bbox_area = bbox_area(box) or (w * h)
    aspect_ratio = max(w / h, h / w) if w > 0 and h > 0 else 0.0
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour_area = sum(float(cv2.contourArea(c)) for c in contours)
    hull_area = 0.0
    if contours:
        points = np.vstack(contours)
        if len(points) >= 3:
            hull = cv2.convexHull(points)
            hull_area = float(cv2.contourArea(hull))
    solidity = mask_area / hull_area if hull_area > 0 else (1.0 if contour_area > 0 else 0.0)
    return {
        "mask_area": mask_area,
        "bbox_area": ref_bbox_area,
        "mask_box_ratio": mask_area / ref_bbox_area if ref_bbox_area > 0 else 0.0,
        "aspect_ratio": aspect_ratio,
        "solidity": solidity,
    }


def remove_reasons(geom: dict[str, float], conf: float | None, args: argparse.Namespace) -> list[str]:
    reasons = []
    area_abnormal = False
    if args.min_mask_area > 0 and geom["mask_area"] < args.min_mask_area:
        reasons.append("mask_area_too_small")
        area_abnormal = True
    if args.max_mask_area > 0 and geom["mask_area"] > args.max_mask_area:
        reasons.append("mask_area_too_large")
        area_abnormal = True
    if args.min_mask_box_ratio > 0 and geom["mask_box_ratio"] < args.min_mask_box_ratio:
        reasons.append("mask_box_ratio_too_low")
        area_abnormal = True
    if args.max_mask_box_ratio > 0 and geom["mask_box_ratio"] > args.max_mask_box_ratio:
        reasons.append("mask_box_ratio_too_high")
        area_abnormal = True
    if args.min_solidity > 0 and geom["solidity"] < args.min_solidity:
        reasons.append("solidity_too_low")
    if args.max_aspect_ratio > 0 and geom["aspect_ratio"] > args.max_aspect_ratio:
        reasons.append("aspect_ratio_too_high")
    if args.min_yolo_conf > 0 and conf is not None and conf < args.min_yolo_conf:
        if args.conf_area_joint:
            if area_abnormal:
                reasons.append("low_conf_and_area_abnormal")
        else:
            reasons.append("yolo_conf_too_low")
    return reasons


def mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[list[int]]] = []
    for contour in contours:
        if len(contour) >= 3:
            polygons.append(contour.reshape(-1, 2).astype(int).tolist())
    return polygons


def save_overlay(image_path: Path | None, instance_mask: np.ndarray, out_path: Path) -> None:
    if image_path and image_path.exists():
        overlay = Image.open(image_path).convert("RGB").convert("RGBA")
    else:
        overlay = Image.new("RGBA", (instance_mask.shape[1], instance_mask.shape[0]), (0, 0, 0, 255))
    rng = np.random.default_rng(2026)
    for idx in [int(v) for v in np.unique(instance_mask) if int(v) != 0]:
        color = tuple(int(v) for v in rng.integers(30, 230, size=3)) + (90,)
        arr = np.zeros((instance_mask.shape[0], instance_mask.shape[1], 4), dtype=np.uint8)
        arr[instance_mask == idx] = color
        overlay = Image.alpha_composite(overlay, Image.fromarray(arr))
    draw = ImageDraw.Draw(overlay, "RGBA")
    draw.text((6, 6), f"kept={int(instance_mask.max())}", fill=(255, 255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    overlay.convert("RGB").save(out_path)


def write_prediction_index(rows: list[dict[str, object]], output_pred: Path) -> None:
    path = output_pred / "prediction_index.csv"
    fields = [
        "image_id",
        "image_path",
        "pred_mask_path",
        "pred_polygon_path",
        "overlay_path",
        "raw_output_path",
        "num_instances",
        "elapsed_sec_total",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    input_pred = Path(args.input_pred)
    output_pred = Path(args.output_pred)
    bbox_dir = Path(args.bbox_dir) if args.bbox_dir else None
    image_dir = Path(args.image_dir)
    for sub in ["masks", "polygons", "overlays", "raw_outputs"]:
        (output_pred / sub).mkdir(parents=True, exist_ok=True)

    rows = read_csv_rows(input_pred / "prediction_index.csv")
    log_rows: list[dict[str, object]] = []
    index_rows: list[dict[str, object]] = []
    total_removed = 0
    total_kept = 0

    for row in rows:
        image_id = row["image_id"]
        pred_mask_path = Path(row["pred_mask_path"])
        if not pred_mask_path.is_absolute():
            pred_mask_path = Path(pred_mask_path)
        if not pred_mask_path.exists():
            pred_mask_path = input_pred / "masks" / f"{image_id}.png"
        mask = np.array(Image.open(pred_mask_path))
        yolo_boxes = load_yolo_boxes(bbox_dir, image_id)
        new_mask = np.zeros_like(mask, dtype=np.uint16)
        instances = []
        filter_info = []
        next_id = 1
        for instance_id in [int(v) for v in np.unique(mask) if int(v) != 0]:
            instance = mask == instance_id
            yolo_box = yolo_boxes[instance_id - 1] if instance_id - 1 < len(yolo_boxes) else None
            conf = None
            if yolo_box is not None and yolo_box.get("confidence", "") != "":
                conf = float(yolo_box.get("confidence"))
            geom = mask_geometry(instance, yolo_box)
            reasons = remove_reasons(geom, conf, args)
            keep = len(reasons) == 0
            log_rows.append(
                {
                    "experiment_id": args.experiment_id,
                    "image_id": image_id,
                    "instance_id": instance_id,
                    "yolo_conf": "" if conf is None else round(conf, 6),
                    "bbox_area": round(geom["bbox_area"], 3),
                    "mask_area": round(geom["mask_area"], 3),
                    "mask_box_ratio": round(geom["mask_box_ratio"], 6),
                    "aspect_ratio": round(geom["aspect_ratio"], 6),
                    "solidity": round(geom["solidity"], 6),
                    "keep_or_remove": "keep" if keep else "remove",
                    "remove_reason": ";".join(reasons),
                }
            )
            filter_info.append({"old_instance_id": instance_id, "new_instance_id": next_id if keep else "", "keep": keep, "remove_reason": ";".join(reasons)})
            if keep:
                new_mask[instance] = next_id
                ys, xs = np.where(instance)
                inst = {
                    "instance_id": next_id,
                    "source_instance_id": instance_id,
                    "yolo_conf": "" if conf is None else conf,
                    "bbox": {
                        "x1": int(xs.min()),
                        "y1": int(ys.min()),
                        "x2": int(xs.max()),
                        "y2": int(ys.max()),
                        "w": int(xs.max() - xs.min() + 1),
                        "h": int(ys.max() - ys.min() + 1),
                    },
                    "polygons": mask_to_polygons(instance),
                }
                instances.append(inst)
                total_kept += 1
                next_id += 1
            else:
                total_removed += 1

        mask_out = output_pred / "masks" / f"{image_id}.png"
        polygon_out = output_pred / "polygons" / f"{image_id}.json"
        raw_out = output_pred / "raw_outputs" / f"{image_id}.json"
        overlay_out = output_pred / "overlays" / f"{image_id}.png"
        Image.fromarray(new_mask).save(mask_out)
        polygon_out.write_text(json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")
        raw_out.write_text(
            json.dumps(
                {
                    "image_id": image_id,
                    "source_prediction_dir": str(input_pred),
                    "num_instances": len(instances),
                    "filter_info": filter_info,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        save_overlay(find_image(image_dir, image_id), new_mask, overlay_out)
        index_rows.append(
            {
                "image_id": image_id,
                "image_path": row.get("image_path", ""),
                "pred_mask_path": str(mask_out),
                "pred_polygon_path": str(polygon_out),
                "overlay_path": str(overlay_out),
                "raw_output_path": str(raw_out),
                "num_instances": len(instances),
                "elapsed_sec_total": row.get("elapsed_sec_total", ""),
            }
        )

    write_prediction_index(index_rows, output_pred)
    log_path = Path(args.save_filter_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "experiment_id",
        "image_id",
        "instance_id",
        "yolo_conf",
        "bbox_area",
        "mask_area",
        "mask_box_ratio",
        "aspect_ratio",
        "solidity",
        "keep_or_remove",
        "remove_reason",
    ]
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log_rows)
    print(json.dumps({"experiment_id": args.experiment_id, "output_pred": str(output_pred), "kept": total_kept, "removed": total_removed, "filter_log": str(log_path)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
