#!/usr/bin/env python3
"""Keep low-confidence YOLO boxes only when they are small-tree candidates."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--input-yolo-pred", required=True)
    parser.add_argument("--output-yolo-pred", required=True)
    parser.add_argument("--normal-conf", type=float, required=True)
    parser.add_argument("--small-conf", type=float, required=True)
    parser.add_argument("--small-box-area-threshold", type=float, default=0.0)
    parser.add_argument("--small-box-percentile", type=float, default=50.0)
    parser.add_argument("--save-log", required=True)
    return parser.parse_args()


def box_area(item: dict) -> float:
    box = item.get("bbox", {})
    if "w" in box and "h" in box:
        return float(box["w"]) * float(box["h"])
    return max(0.0, float(box.get("x2", 0)) - float(box.get("x1", 0)) + 1.0) * max(
        0.0,
        float(box.get("y2", 0)) - float(box.get("y1", 0)) + 1.0,
    )


def collect_areas(bbox_dir: Path) -> list[float]:
    areas = []
    for path in sorted(bbox_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("boxes", []):
            areas.append(box_area(item))
    return areas


def copy_optional_dirs(input_pred: Path, output_pred: Path) -> None:
    for name in ["raw_outputs", "labels_yolo_txt"]:
        src = input_pred / name
        dst = output_pred / name
        if src.exists() and not dst.exists():
            shutil.copytree(src, dst)


def write_yolo_txt(path: Path, boxes: list[dict], width: int, height: int) -> None:
    lines = []
    for item in boxes:
        box = item["bbox"]
        x1, y1, x2, y2 = [float(box[k]) for k in ("x1", "y1", "x2", "y2")]
        cx = ((x1 + x2) / 2.0) / width
        cy = ((y1 + y2) / 2.0) / height
        w = (x2 - x1 + 1.0) / width
        h = (y2 - y1 + 1.0) / height
        lines.append(f"{int(item.get('class_id', 0))} {cx:.8f} {cy:.8f} {w:.8f} {h:.8f} {float(item.get('confidence', 0.0)):.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_pred = Path(args.input_yolo_pred)
    output_pred = Path(args.output_yolo_pred)
    input_bbox_dir = input_pred / "bboxes"
    output_bbox_dir = output_pred / "bboxes"
    output_label_dir = output_pred / "labels_yolo_txt"
    output_bbox_dir.mkdir(parents=True, exist_ok=True)
    output_label_dir.mkdir(parents=True, exist_ok=True)
    copy_optional_dirs(input_pred, output_pred)

    areas = collect_areas(input_bbox_dir)
    if not areas:
        raise RuntimeError(f"No YOLO boxes found in {input_bbox_dir}")
    threshold = args.small_box_area_threshold
    if threshold <= 0:
        threshold = float(np.percentile(areas, args.small_box_percentile))

    log_rows = []
    total_in = total_keep = total_small_keep = total_low_small_keep = 0
    for path in sorted(input_bbox_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        kept = []
        width = int(data.get("width", 512))
        height = int(data.get("height", 512))
        for old_idx, item in enumerate(data.get("boxes", []), start=1):
            total_in += 1
            conf = float(item.get("confidence", 0.0))
            area = box_area(item)
            is_small = area <= threshold
            keep = conf >= args.normal_conf or (is_small and conf >= args.small_conf)
            reason = "normal_conf" if conf >= args.normal_conf else ("small_low_conf" if keep else "below_threshold")
            if keep:
                new_item = dict(item)
                new_item["instance_id"] = len(kept) + 1
                new_item["source_instance_id"] = old_idx
                new_item["is_small_box_candidate"] = bool(is_small)
                kept.append(new_item)
                total_keep += 1
                total_small_keep += int(is_small)
                total_low_small_keep += int(reason == "small_low_conf")
            log_rows.append(
                {
                    "experiment_id": args.experiment_id,
                    "image_id": data.get("image_id", path.stem),
                    "source_instance_id": old_idx,
                    "new_instance_id": len(kept) if keep else "",
                    "confidence": round(conf, 6),
                    "bbox_area": round(area, 3),
                    "small_box_threshold": round(threshold, 3),
                    "is_small_box_candidate": int(is_small),
                    "keep_or_remove": "keep" if keep else "remove",
                    "keep_reason": reason,
                }
            )
        out_data = dict(data)
        out_data["boxes"] = kept
        out_data["num_boxes"] = len(kept)
        out_data["filter"] = {
            "experiment_id": args.experiment_id,
            "normal_conf": args.normal_conf,
            "small_conf": args.small_conf,
            "small_box_area_threshold": threshold,
            "small_box_percentile": args.small_box_percentile,
        }
        (output_bbox_dir / path.name).write_text(json.dumps(out_data, ensure_ascii=False, indent=2), encoding="utf-8")
        write_yolo_txt(output_label_dir / f"{path.stem}.txt", kept, width, height)

    log_path = Path(args.save_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "experiment_id",
        "image_id",
        "source_instance_id",
        "new_instance_id",
        "confidence",
        "bbox_area",
        "small_box_threshold",
        "is_small_box_candidate",
        "keep_or_remove",
        "keep_reason",
    ]
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(log_rows)

    summary_path = output_pred / "small_box_keep_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "experiment_id": args.experiment_id,
                "input_yolo_pred": str(input_pred),
                "output_yolo_pred": str(output_pred),
                "normal_conf": args.normal_conf,
                "small_conf": args.small_conf,
                "small_box_area_threshold": threshold,
                "small_box_percentile": args.small_box_percentile,
                "input_boxes": total_in,
                "kept_boxes": total_keep,
                "kept_small_boxes": total_small_keep,
                "kept_low_conf_small_boxes": total_low_small_keep,
                "filter_log": str(log_path),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
