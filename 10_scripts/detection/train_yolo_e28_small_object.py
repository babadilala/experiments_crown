#!/usr/bin/env python3
"""Train YOLO with E28 small-object options.

This script keeps the same Ultralytics interface used by earlier experiments,
but adds optional WIoU/Shape-IoU loss and emits a P2-head YAML template.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def load_yaml_module(path: Path):
    spec = importlib.util.spec_from_file_location("yolo_small_object", path)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-yaml", default="01_data/yolo_detection_v2_single_class/dataset.yaml")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", default="03_runs/crown_E28_recall_iou_enhancement_modules")
    p.add_argument("--name", default="train_yolo_e28")
    p.add_argument("--bbox-loss", choices=["ciou", "wiou", "shape_iou"], default="shape_iou")
    p.add_argument("--wiou-monotonic", action="store_true")
    p.add_argument("--emit-p2-template", action="store_true")
    p.add_argument("--p2-template", default="02_configs/E28_recall_iou_enhancement_modules/yolo_p2_cbam_template.yaml")
    args = p.parse_args()

    if args.emit_p2_template:
        mod = load_yaml_module(Path("10_scripts/enhancements/yolo_small_object.py"))
        mod.make_p2_model_yaml(args.model, Path(args.p2_template), nc=1)
        print(f"[E28] P2 template written: {args.p2_template}")

    if args.bbox_loss != "ciou":
        from yolo_e28_loss_patch import patch_ultralytics_e28_bbox_loss

        patch_ultralytics_e28_bbox_loss(args.bbox_loss, args.wiou_monotonic)

    from ultralytics import YOLO

    model = YOLO(args.model)
    result = model.train(
        data=args.data_yaml,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=False,
    )
    summary = {
        "save_dir": str(result.save_dir),
        "best": str(Path(result.save_dir) / "weights" / "best.pt"),
        "bbox_loss": args.bbox_loss,
        "p2_template": args.p2_template if args.emit_p2_template else "",
    }
    out = Path(args.project) / args.name / "e28_train_summary.json"
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
