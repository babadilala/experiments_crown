#!/usr/bin/env python3
"""Run Cellpose-SAM inside bbox prompts when cellpose is available."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--bbox-dir", default="01_data/benchmark_v1/bboxes")
    parser.add_argument("--test-list", default="01_data/benchmark_v1/test_image_list.txt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-path", default="")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-images", type=int, default=0)
    parser.add_argument("--diameter", type=float, default=0.0)
    parser.add_argument("--flow-threshold", type=float, default=0.4)
    parser.add_argument("--cellprob-threshold", type=float, default=0.0)
    return parser.parse_args()


def read_test_ids(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        candidate = image_dir / f"{image_id}{ext}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(image_id)


def mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [contour.reshape(-1, 2).astype(int).tolist() for contour in contours if len(contour) >= 3]


def main() -> None:
    args = parse_args()
    try:
        from cellpose import models
    except Exception as exc:
        raise RuntimeError(
            "Cellpose-SAM cannot run because the `cellpose` package is not installed in this environment."
        ) from exc

    output_dir = Path(args.output_dir)
    for name in ["masks", "polygons", "overlays", "raw_outputs"]:
        (output_dir / name).mkdir(parents=True, exist_ok=True)

    gpu = args.device.startswith("cuda")
    if args.model_path:
        model = models.CellposeModel(gpu=gpu, pretrained_model=args.model_path)
    else:
        model = models.CellposeModel(gpu=gpu)

    rows = []
    test_ids = read_test_ids(Path(args.test_list))
    if args.max_images > 0:
        test_ids = test_ids[: args.max_images]
    for image_id in test_ids:
        image_path = find_image(Path(args.image_dir), image_id)
        image = np.array(Image.open(image_path).convert("RGB"))
        bbox_data = json.loads((Path(args.bbox_dir) / f"{image_id}.json").read_text(encoding="utf-8"))
        instance_mask = np.zeros(image.shape[:2], dtype=np.uint16)
        instances = []
        next_id = 1
        for box_item in bbox_data.get("boxes", []):
            box = box_item["bbox"]
            crop = image[box["y1"] : box["y2"] + 1, box["x1"] : box["x2"] + 1]
            eval_result = model.eval(
                crop,
                diameter=args.diameter if args.diameter > 0 else None,
                flow_threshold=args.flow_threshold,
                cellprob_threshold=args.cellprob_threshold,
            )
            masks = eval_result[0]
            crop_ids = [int(v) for v in np.unique(masks) if int(v) != 0]
            if not crop_ids:
                continue
            largest = max(crop_ids, key=lambda v: int((masks == v).sum()))
            local = masks == largest
            target = instance_mask[box["y1"] : box["y2"] + 1, box["x1"] : box["x2"] + 1]
            target[local] = next_id
            ys, xs = np.where(instance_mask == next_id)
            instances.append(
                {
                    "instance_id": next_id,
                    "bbox": {
                        "x1": int(xs.min()),
                        "y1": int(ys.min()),
                        "x2": int(xs.max()),
                        "y2": int(ys.max()),
                        "w": int(xs.max() - xs.min() + 1),
                        "h": int(ys.max() - ys.min() + 1),
                    },
                    "polygons": mask_to_polygons(instance_mask == next_id),
                }
            )
            next_id += 1
        mask_path = output_dir / "masks" / f"{image_id}.png"
        Image.fromarray(instance_mask).save(mask_path)
        polygon_path = output_dir / "polygons" / f"{image_id}.json"
        polygon_path.write_text(json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")
        overlay = Image.fromarray(image).convert("RGBA")
        draw = ImageDraw.Draw(overlay, "RGBA")
        for box_item in bbox_data.get("boxes", []):
            b = box_item["bbox"]
            draw.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=(255, 0, 0, 220), width=2)
        overlay_path = output_dir / "overlays" / f"{image_id}.png"
        overlay.convert("RGB").save(overlay_path)
        raw_path = output_dir / "raw_outputs" / f"{image_id}.json"
        raw_path.write_text(json.dumps({"image_id": image_id, "num_instances": len(instances)}, ensure_ascii=False, indent=2), encoding="utf-8")
        rows.append(
            {
                "image_id": image_id,
                "image_path": str(image_path),
                "pred_mask_path": str(mask_path),
                "pred_polygon_path": str(polygon_path),
                "overlay_path": str(overlay_path),
                "raw_output_path": str(raw_path),
                "num_instances": len(instances),
            }
        )
        print(f"{image_id}: {len(instances)} masks", flush=True)

    with (output_dir / "prediction_index.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["image_id"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
