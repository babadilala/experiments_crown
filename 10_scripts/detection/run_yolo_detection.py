#!/usr/bin/env python3
"""Train, validate, and predict YOLO detection boxes for crown experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import time
from pathlib import Path

from PIL import Image


IMAGE_EXTS = [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["train", "predict", "all"], default="all")
    parser.add_argument("--data-yaml", default="01_data/yolo_detection_v1/dataset.yaml")
    parser.add_argument("--model", default="/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/eucalyptus_obb_project/yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", default="03_runs/crown_E04_yolo_detection_baseline")
    parser.add_argument("--train-name", default="train")
    parser.add_argument("--prediction-dir", default="04_predictions/E04_yolo_detection_baseline")
    parser.add_argument("--benchmark-image-dir", default="01_data/benchmark_v1/images")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.70)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--bbox-loss", choices=["ciou", "ciou_nwd"], default="ciou")
    parser.add_argument("--nwd-constant", type=float, default=12.8)
    parser.add_argument("--ciou-weight", type=float, default=0.5)
    parser.add_argument("--nwd-weight", type=float, default=0.5)
    return parser.parse_args()


def find_images(path: Path) -> list[Path]:
    return sorted(p for ext in IMAGE_EXTS for p in path.glob(f"*{ext}"))


def write_predictions_json(label_dir: Path, image_dir: Path, output_json_dir: Path, index_path: Path) -> None:
    output_json_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_path in find_images(image_dir):
        width, height = Image.open(image_path).size
        label_path = label_dir / f"{image_path.stem}.txt"
        boxes = []
        if label_path.exists():
            for i, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
                parts = line.split()
                if len(parts) < 6:
                    continue
                cls_id = int(float(parts[0]))
                cx, cy, bw, bh, conf = map(float, parts[1:6])
                x1 = max(0, round((cx - bw / 2.0) * width))
                y1 = max(0, round((cy - bh / 2.0) * height))
                x2 = min(width - 1, round((cx + bw / 2.0) * width) - 1)
                y2 = min(height - 1, round((cy + bh / 2.0) * height) - 1)
                boxes.append(
                    {
                        "instance_id": i,
                        "label": "eucalyptus_truncated" if cls_id == 1 else "eucalyptus",
                        "class_id": cls_id,
                        "confidence": conf,
                        "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "w": x2 - x1 + 1, "h": y2 - y1 + 1},
                    }
                )
        out_path = output_json_dir / f"{image_path.stem}.json"
        out_path.write_text(
            json.dumps(
                {
                    "image_id": image_path.stem,
                    "image_path": str(image_path),
                    "width": width,
                    "height": height,
                    "boxes": boxes,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        rows.append({"image_id": image_path.stem, "num_predictions": len(boxes), "prediction_json": str(out_path)})

    with index_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "num_predictions", "prediction_json"])
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if str(args.device).lower() != "cpu":
        import torch

        print(
            "[cuda preflight] "
            f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
            f"available={torch.cuda.is_available()} "
            f"device_count={torch.cuda.device_count()}",
            flush=True,
        )
        if torch.cuda.is_available():
            torch.cuda.init()
            print(f"[cuda preflight] initialized {torch.cuda.get_device_name(0)}", flush=True)
    if args.bbox_loss == "ciou_nwd":
        from yolo_nwd_loss import patch_ultralytics_bbox_loss

        patch_ultralytics_bbox_loss(
            nwd_constant=args.nwd_constant,
            ciou_weight=args.ciou_weight,
            nwd_weight=args.nwd_weight,
        )
    from ultralytics import YOLO
    import torch

    print(
        "[cuda diagnostic] "
        f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} "
        f"available={torch.cuda.is_available()} "
        f"device_count={torch.cuda.device_count()}",
        flush=True,
    )

    project = Path(args.project).resolve()
    prediction_dir = Path(args.prediction_dir).resolve()
    prediction_dir.mkdir(parents=True, exist_ok=True)
    raw_outputs = prediction_dir / "raw_outputs"
    raw_outputs.mkdir(parents=True, exist_ok=True)

    start = time.time()
    model_path = args.model
    train_result_dir = ""
    best_model = model_path
    val_metrics = {}

    if args.mode in {"train", "all"}:
        model = YOLO(model_path)
        print(
            "[cuda diagnostic before train] "
            f"available={torch.cuda.is_available()} "
            f"device_count={torch.cuda.device_count()}",
            flush=True,
        )
        train_result = model.train(
            data=args.data_yaml,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            project=str(project),
            name=args.train_name,
            patience=args.patience,
            exist_ok=True,
        )
        train_result_dir = str(train_result.save_dir)
        candidate = Path(train_result.save_dir) / "weights" / "best.pt"
        if candidate.exists():
            best_model = str(candidate)

    model = YOLO(best_model)
    if args.mode in {"train", "all"}:
        metrics = model.val(data=args.data_yaml, split="test", imgsz=args.imgsz, batch=args.batch, device=args.device, project=str(project), name="val_test", exist_ok=True)
        val_metrics = {
            "precision": float(metrics.box.mp),
            "recall": float(metrics.box.mr),
            "mAP50": float(metrics.box.map50),
            "mAP50_95": float(metrics.box.map),
        }

    if args.mode in {"predict", "all"}:
        pred_result = model.predict(
            source=str(Path(args.benchmark_image_dir).resolve()),
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            device=args.device,
            save=True,
            save_txt=True,
            save_conf=True,
            project=str(raw_outputs),
            name="predict",
            exist_ok=True,
        )
        save_dir = Path(pred_result[0].save_dir) if pred_result else raw_outputs / "predict"
        label_dir = save_dir / "labels"
        dst_label_dir = prediction_dir / "labels_yolo_txt"
        if dst_label_dir.exists():
            shutil.rmtree(dst_label_dir)
        if label_dir.exists():
            shutil.copytree(label_dir, dst_label_dir)
        else:
            dst_label_dir.mkdir(parents=True, exist_ok=True)
        write_predictions_json(dst_label_dir, Path(args.benchmark_image_dir).resolve(), prediction_dir / "bboxes", prediction_dir / "prediction_index.csv")

    summary_path = prediction_dir / "runtime_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "model",
            "best_model",
            "train_result_dir",
            "seconds",
            "bbox_loss",
            "nwd_constant",
            "ciou_weight",
            "nwd_weight",
            "precision",
            "recall",
            "mAP50",
            "mAP50_95",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(
            {
                "model": args.model,
                "best_model": best_model,
                "train_result_dir": train_result_dir,
                "seconds": round(time.time() - start, 3),
                "bbox_loss": args.bbox_loss,
                "nwd_constant": args.nwd_constant if args.bbox_loss == "ciou_nwd" else "",
                "ciou_weight": args.ciou_weight if args.bbox_loss == "ciou_nwd" else "",
                "nwd_weight": args.nwd_weight if args.bbox_loss == "ciou_nwd" else "",
                **val_metrics,
            }
        )
    print(f"best_model: {best_model}")
    print(f"prediction_dir: {prediction_dir}")
    print(f"runtime_summary: {summary_path}")


if __name__ == "__main__":
    main()
