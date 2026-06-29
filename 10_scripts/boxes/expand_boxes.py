#!/usr/bin/env python3
"""Expand benchmark bbox JSON files by a fixed ratio."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def expand_bbox(bbox: dict, width: int, height: int, ratio: float) -> dict[str, int]:
    x1, y1, x2, y2 = [float(bbox[k]) for k in ("x1", "y1", "x2", "y2")]
    bw = x2 - x1 + 1
    bh = y2 - y1 + 1
    dx = bw * ratio / 2.0
    dy = bh * ratio / 2.0
    nx1 = max(0, int(np.floor(x1 - dx)))
    ny1 = max(0, int(np.floor(y1 - dy)))
    nx2 = min(width - 1, int(np.ceil(x2 + dx)))
    ny2 = min(height - 1, int(np.ceil(y2 + dy)))
    return {"x1": nx1, "y1": ny1, "x2": nx2, "y2": ny2, "w": nx2 - nx1 + 1, "h": ny2 - ny1 + 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox-dir", default="01_data/benchmark_v1/bboxes")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ratio", type=float, required=True)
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
            item["source_bbox"] = item["bbox"]
            item["bbox"] = expand_bbox(item["bbox"], width, height, args.ratio)
            item["expand_ratio"] = args.ratio
        (output_dir / path.name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"expanded boxes written to {output_dir}")


if __name__ == "__main__":
    main()
