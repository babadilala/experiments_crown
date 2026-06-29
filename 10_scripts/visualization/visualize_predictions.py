#!/usr/bin/env python3
"""Create success/failure, comparison, and reusable prediction visualizations."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--prediction-dirs", nargs="+", required=True)
    parser.add_argument("--experiment-ids", nargs="+", required=True)
    parser.add_argument("--per-image-metrics", nargs="+", required=True)
    parser.add_argument("--output-dir", default="06_visualizations/E01_box_guidance")
    parser.add_argument("--top-k", type=int, default=12)
    return parser.parse_args()


def read_metric(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as f:
        return {row["image_id"]: row for row in csv.DictReader(f)}


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        path = image_dir / f"{image_id}{ext}"
        if path.exists():
            return path
    raise FileNotFoundError(image_id)


def font(size: int) -> ImageFont.ImageFont:
    path = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    if path.exists():
        return ImageFont.truetype(str(path), size=size)
    return ImageFont.load_default()


def labeled_panel(image: Image.Image, title: str, subtitle: str) -> Image.Image:
    header_h = 54
    panel = Image.new("RGB", (image.width, image.height + header_h), "white")
    panel.paste(image.convert("RGB"), (0, header_h))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 6), title, fill=(20, 20, 20), font=font(16))
    draw.text((8, 30), subtitle, fill=(40, 40, 40), font=font(13))
    return panel


def concat_h(images: list[Image.Image]) -> Image.Image:
    height = max(img.height for img in images)
    width = sum(img.width for img in images)
    out = Image.new("RGB", (width, height), "white")
    x = 0
    for img in images:
        out.paste(img, (x, 0))
        x += img.width
    return out


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    success_dir = output_dir / "success_cases"
    failure_dir = output_dir / "failure_cases"
    compare_dir = output_dir / "compare_full_raw_expand"
    for directory in [success_dir, failure_dir, compare_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    metric_maps = [read_metric(Path(path)) for path in args.per_image_metrics]
    first_metrics = metric_maps[0]
    ranked = sorted(first_metrics.values(), key=lambda row: float(row.get("F1", 0)), reverse=True)
    success_ids = [row["image_id"] for row in ranked[: args.top_k]]
    failure_ids = [row["image_id"] for row in ranked[-args.top_k :]]
    compare_ids = success_ids[: args.top_k // 2] + failure_ids[: args.top_k // 2]

    pred_dirs = [Path(path) for path in args.prediction_dirs]
    image_dir = Path(args.image_dir)

    for image_id in success_ids:
        overlay = Image.open(pred_dirs[0] / "overlays" / f"{image_id}.png")
        row = first_metrics[image_id]
        panel = labeled_panel(overlay, image_id, f"{args.experiment_ids[0]} F1={row['F1']} IoU={row['IoU']}")
        panel.save(success_dir / f"{image_id}_{args.experiment_ids[0]}_success.png")

    for image_id in failure_ids:
        overlay = Image.open(pred_dirs[0] / "overlays" / f"{image_id}.png")
        row = first_metrics[image_id]
        panel = labeled_panel(overlay, image_id, f"{args.experiment_ids[0]} F1={row['F1']} IoU={row['IoU']}")
        panel.save(failure_dir / f"{image_id}_{args.experiment_ids[0]}_failure.png")

    for image_id in compare_ids:
        panels = [labeled_panel(Image.open(find_image(image_dir, image_id)), "image", image_id)]
        for exp_id, pred_dir, metric_map in zip(args.experiment_ids, pred_dirs, metric_maps):
            overlay = Image.open(pred_dir / "overlays" / f"{image_id}.png")
            row = metric_map.get(image_id, {})
            panels.append(labeled_panel(overlay, exp_id, f"F1={row.get('F1','')} IoU={row.get('IoU','')}"))
        concat_h(panels).save(compare_dir / f"{image_id}_compare_E01.png")


if __name__ == "__main__":
    main()
