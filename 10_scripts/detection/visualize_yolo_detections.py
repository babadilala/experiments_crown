#!/usr/bin/env python3
"""Draw YOLO predicted boxes and GT boxes for preview."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--gt-bbox-dir", default="01_data/benchmark_v1/bboxes")
    parser.add_argument("--pred-bbox-dir", default="04_predictions/E04_yolo_detection_baseline/bboxes")
    parser.add_argument("--output-dir", default="06_visualizations/E04_yolo_detection/preview")
    parser.add_argument("--num-images", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def find_images(path: Path) -> list[Path]:
    return sorted(p for ext in IMAGE_EXTS for p in path.glob(f"*{ext}"))


def load_boxes(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("boxes", [])


def draw_boxes(draw: ImageDraw.ImageDraw, boxes: list[dict], color: str, prefix: str) -> None:
    for item in boxes:
        b = item["bbox"]
        draw.rectangle([b["x1"], b["y1"], b["x2"], b["y2"]], outline=color, width=2)
        label = prefix
        if "confidence" in item:
            label = f"{prefix} {float(item['confidence']):.2f}"
        draw.text((b["x1"] + 2, b["y1"] + 2), label, fill=color)


def main() -> None:
    args = parse_args()
    image_dir = Path(args.image_dir)
    gt_dir = Path(args.gt_bbox_dir)
    pred_dir = Path(args.pred_bbox_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    images = find_images(image_dir)
    sample = images if len(images) <= args.num_images else random.Random(args.seed).sample(images, args.num_images)
    font = ImageFont.load_default()
    for image_path in sample:
        image = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(image)
        gt_boxes = load_boxes(gt_dir / f"{image_path.stem}.json")
        pred_boxes = load_boxes(pred_dir / f"{image_path.stem}.json")
        draw_boxes(draw, gt_boxes, "lime", "GT")
        draw_boxes(draw, pred_boxes, "red", "YOLO")
        title = f"{image_path.stem} | GT {len(gt_boxes)} | YOLO {len(pred_boxes)}"
        draw.rectangle([0, 0, min(image.width, len(title) * 7 + 10), 18], fill=(0, 0, 0))
        draw.text((4, 3), title, fill="white", font=font)
        image.save(output_dir / f"{image_path.stem}.jpg", quality=92)
    print(f"preview_dir: {output_dir}")


if __name__ == "__main__":
    main()
