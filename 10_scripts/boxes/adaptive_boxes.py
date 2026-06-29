#!/usr/bin/env python3
"""Generate adaptively expanded bbox JSON files for crown segmentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from expand_boxes import expand_bbox


def adaptive_ratio(area: float, small_area: float, medium_area: float, large_area: float) -> float:
    if area <= small_area:
        return 0.25
    if area <= medium_area:
        return 0.20
    if area <= large_area:
        return 0.15
    return 0.10


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox-dir", default="01_data/benchmark_v1/bboxes")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--small-area", type=float, default=2500.0)
    parser.add_argument("--medium-area", type=float, default=5000.0)
    parser.add_argument("--large-area", type=float, default=10000.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bbox_dir = Path(args.bbox_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(bbox_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        width, height = int(data["width"]), int(data["height"])
        for item in data.get("boxes", []):
            bbox = item["bbox"]
            area = float(bbox["w"] * bbox["h"])
            ratio = adaptive_ratio(area, args.small_area, args.medium_area, args.large_area)
            item["source_bbox"] = bbox
            item["bbox"] = expand_bbox(bbox, width, height, ratio)
            item["expand_ratio"] = ratio
        (output_dir / path.name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"adaptive boxes written to {output_dir}")


if __name__ == "__main__":
    main()
