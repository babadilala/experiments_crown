#!/usr/bin/env python3
"""Run or register ZS-TreeSeg predictions for the comparison benchmark.

This wrapper is intentionally conservative. ZS-TreeSeg is an external method, so
the script first checks whether the requested code, checkpoint and config exist.
If they are unavailable, it records a clear status log and writes an empty COCO
prediction file, allowing the remaining comparison pipeline to continue.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml
from PIL import Image


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CATEGORY = {"id": 1, "name": "eucalyptus", "supercategory": "tree_crown"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--zstreeseg_code_dir", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--config_file", default="")
    parser.add_argument("--entry", default="", help="Optional ZS-TreeSeg inference entry script inside code_dir.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing ZS-TreeSeg predictions.json.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_test_images(config: dict[str, Any]) -> list[Path]:
    list_path = Path(config["output"]["dataset_dir"]) / "compare_yolo_seg" / "test.txt"
    if list_path.exists():
        return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = Path(config["test_image_dir"])
    return sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))


def empty_coco(images: list[Path]) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    for idx, image_path in enumerate(images, start=1):
        with Image.open(image_path) as im:
            width, height = im.size
        records.append({"id": idx, "file_name": image_path.name, "width": width, "height": height, "source_path": str(image_path)})
    return {"images": records, "annotations": [], "categories": [CATEGORY]}


def write_status(path: Path, lines: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def find_entry(code_dir: Path, explicit_entry: str) -> Path | None:
    if explicit_entry:
        candidate = Path(explicit_entry)
        if not candidate.is_absolute():
            candidate = code_dir / explicit_entry
        return candidate if candidate.exists() else None
    for name in ["infer.py", "inference.py", "predict.py", "demo.py"]:
        candidate = code_dir / name
        if candidate.exists():
            return candidate
    return None


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    pred_dir = Path(config["methods"]["zstreeseg"]["pred_dir"])
    result_dir = Path(config["output"]["result_dir"])
    pred_dir.mkdir(parents=True, exist_ok=True)
    status_path = result_dir / "logs" / "zstreeseg_status.txt"
    pred_json = pred_dir / "predictions.json"
    images = read_test_images(config)

    if pred_json.exists() and not args.overwrite:
        write_status(status_path, [f"status=exists", f"predictions_json={pred_json}", "message=Existing ZS-TreeSeg predictions kept."])
        return

    missing: list[str] = []
    code_dir = Path(args.zstreeseg_code_dir) if args.zstreeseg_code_dir else Path(str(config["methods"]["zstreeseg"].get("model_dir", "")))
    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    config_file = Path(args.config_file) if args.config_file else None
    if not str(code_dir) or not code_dir.exists():
        missing.append(f"missing_code_dir={code_dir}")
    if checkpoint is None or not checkpoint.exists():
        missing.append(f"missing_checkpoint={checkpoint}")
    if config_file is None or not config_file.exists():
        missing.append(f"missing_config_file={config_file}")

    if missing:
        pred_json.write_text(json.dumps(empty_coco(images), ensure_ascii=False, indent=2), encoding="utf-8")
        write_status(
            status_path,
            [
                "status=not_run",
                "reason=ZS-TreeSeg code/checkpoint/config is unavailable.",
                *missing,
                f"empty_predictions_json={pred_json}",
                "message=This is an interface placeholder, not a real ZS-TreeSeg result.",
            ],
        )
        return

    entry = find_entry(code_dir, args.entry)
    if entry is None:
        pred_json.write_text(json.dumps(empty_coco(images), ensure_ascii=False, indent=2), encoding="utf-8")
        write_status(
            status_path,
            [
                "status=not_run",
                f"reason=No common inference entry script found in {code_dir}.",
                f"empty_predictions_json={pred_json}",
                "message=Please pass --entry when the official ZS-TreeSeg command is known.",
            ],
        )
        return

    raw_dir = pred_dir / "raw_outputs"
    raw_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(entry),
        "--config",
        str(config_file),
        "--checkpoint",
        str(checkpoint),
        "--image_dir",
        str(config["test_image_dir"]),
        "--output_dir",
        str(raw_dir),
    ]
    run_log = result_dir / "logs" / "zstreeseg_run_command.txt"
    run_log.write_text(" ".join(command) + "\n", encoding="utf-8")
    try:
        subprocess.run(command, cwd=str(code_dir), check=True)
        write_status(status_path, ["status=ran_external_command", f"command_log={run_log}", f"raw_output_dir={raw_dir}"])
    except Exception as exc:
        pred_json.write_text(json.dumps(empty_coco(images), ensure_ascii=False, indent=2), encoding="utf-8")
        write_status(
            status_path,
            [
                "status=failed",
                f"error={exc}",
                f"command_log={run_log}",
                f"empty_predictions_json={pred_json}",
                "message=External ZS-TreeSeg command failed; conversion can be retried after fixing the environment.",
            ],
        )


if __name__ == "__main__":
    main()
