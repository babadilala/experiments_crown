#!/usr/bin/env python3
"""Learning-based false-positive filter for crown candidate patches."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0


def crop_patch(image: np.ndarray, bbox: dict, patch_size: int = 128) -> np.ndarray:
    """Crop and resize a YOLO candidate patch."""

    h, w = image.shape[:2]
    x1 = max(0, int(bbox["x1"]))
    y1 = max(0, int(bbox["y1"]))
    x2 = min(w - 1, int(bbox["x2"]))
    y2 = min(h - 1, int(bbox["y2"]))
    crop = image[y1 : y2 + 1, x1 : x2 + 1]
    if crop.size == 0:
        crop = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
    return cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_LINEAR)


class PatchClassifier(nn.Module):
    """MobileNetV3-Small classifier with a safe fallback tiny CNN."""

    def __init__(self, architecture: str = "mobilenet_v3_small") -> None:
        super().__init__()
        self.architecture = architecture
        try:
            from torchvision.models import mobilenet_v3_small

            # Use weights=None to keep the script offline-safe on lab machines.
            # A pretrained checkpoint can still be loaded by the caller.
            model = mobilenet_v3_small(weights=None)
            in_features = model.classifier[-1].in_features
            model.classifier[-1] = nn.Linear(in_features, 1)
            self.model = model
        except Exception:
            self.model = nn.Sequential(
                nn.Conv2d(3, 24, 3, stride=2, padding=1),
                nn.BatchNorm2d(24),
                nn.ReLU(inplace=True),
                nn.Conv2d(24, 48, 3, stride=2, padding=1),
                nn.BatchNorm2d(48),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(48, 1),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x).flatten()


class PatchCsvDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], patch_size: int = 128) -> None:
        self.rows = rows
        self.patch_size = patch_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.rows[index]
        patch = np.asarray(Image.open(row["patch_path"]).convert("RGB"))
        patch = cv2.resize(patch, (self.patch_size, self.patch_size), interpolation=cv2.INTER_LINEAR)
        x = torch.from_numpy(patch).permute(2, 0, 1).float() / 255.0
        y = torch.tensor(float(row["label"]), dtype=torch.float32)
        return x, y


def build_patch_dataset(
    image_dir: Path,
    prediction_dir: Path,
    gt_mask_dir: Path,
    output_dir: Path,
    positive_iou_threshold: float,
    negative_iou_threshold: float,
    patch_size: int,
) -> Path:
    """Create labeled patches from predictions and GT masks.

    A predicted candidate is positive if it overlaps a GT instance with IoU>=0.5,
    negative if IoU<=0.1. Ambiguous samples are skipped, reducing noisy labels.
    """

    patch_dir = output_dir / "patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    index_path = prediction_dir / "prediction_index.csv"
    with index_path.open(newline="", encoding="utf-8") as f:
        pred_rows = list(csv.DictReader(f))
    for row in pred_rows:
        image_id = row["image_id"]
        image_path = next((image_dir / f"{image_id}{ext}" for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"] if (image_dir / f"{image_id}{ext}").exists()), None)
        gt_path = gt_mask_dir / f"{image_id}.png"
        if image_path is None or not gt_path.exists():
            continue
        image = np.asarray(Image.open(image_path).convert("RGB"))
        pred_mask = np.asarray(Image.open(row["pred_mask_path"]))
        gt_mask = np.asarray(Image.open(gt_path))
        gt_ids = [int(v) for v in np.unique(gt_mask) if int(v) != 0]
        for pid in [int(v) for v in np.unique(pred_mask) if int(v) != 0]:
            inst = pred_mask == pid
            best = max([mask_iou(inst, gt_mask == gid) for gid in gt_ids], default=0.0)
            if best >= positive_iou_threshold:
                label = 1
            elif best <= negative_iou_threshold:
                label = 0
            else:
                continue
            ys, xs = np.where(inst)
            if len(xs) == 0:
                continue
            bbox = {"x1": int(xs.min()), "y1": int(ys.min()), "x2": int(xs.max()), "y2": int(ys.max())}
            patch = crop_patch(image, bbox, patch_size)
            patch_path = patch_dir / f"{image_id}_{pid:04d}.png"
            Image.fromarray(patch).save(patch_path)
            rows.append({"image_id": image_id, "instance_id": pid, "patch_path": str(patch_path), "label": label, "best_iou": round(best, 6)})
    csv_path = output_dir / "patch_labels.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "instance_id", "patch_path", "label", "best_iou"])
        writer.writeheader()
        writer.writerows(rows)
    return csv_path


def train_classifier(label_csv: Path, output_path: Path, epochs: int, batch_size: int, lr: float, patch_size: int, device: str) -> None:
    rows = list(csv.DictReader(label_csv.open(newline="", encoding="utf-8")))
    if not rows:
        raise RuntimeError(f"No patch labels found: {label_csv}")
    dataset = PatchCsvDataset(rows, patch_size)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    device_obj = torch.device(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = PatchClassifier().to(device_obj)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(1, epochs + 1):
        losses = []
        for x, y in loader:
            x = x.to(device_obj)
            y = y.to(device_obj)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        print(f"epoch={epoch} loss={np.mean(losses):.6f}", flush=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "architecture": model.architecture, "patch_size": patch_size}, output_path)


@torch.inference_mode()
def score_patch(model: PatchClassifier, patch: np.ndarray, device: torch.device) -> float:
    x = torch.from_numpy(patch).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    prob = torch.sigmoid(model(x.to(device))).item()
    return float(prob)


def filter_prediction_dir(
    input_pred: Path,
    output_pred: Path,
    image_dir: Path,
    checkpoint: Path,
    decision_threshold: float,
    patch_size: int,
    device: str,
    log_path: Path,
) -> None:
    ckpt = torch.load(checkpoint, map_location="cpu")
    device_obj = torch.device(device if device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    model = PatchClassifier(ckpt.get("architecture", "mobilenet_v3_small")).to(device_obj)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    for sub in ["masks", "polygons", "overlays", "raw_outputs"]:
        (output_pred / sub).mkdir(parents=True, exist_ok=True)
    logs = []
    rows_out = []
    with (input_pred / "prediction_index.csv").open(newline="", encoding="utf-8") as f:
        pred_rows = list(csv.DictReader(f))
    for row in pred_rows:
        image_id = row["image_id"]
        image_path = next((image_dir / f"{image_id}{ext}" for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff"] if (image_dir / f"{image_id}{ext}").exists()), None)
        image = np.asarray(Image.open(image_path).convert("RGB")) if image_path else np.zeros((1, 1, 3), dtype=np.uint8)
        mask = np.asarray(Image.open(row["pred_mask_path"]))
        out_mask = np.zeros_like(mask, dtype=np.uint16)
        instances = []
        next_id = 1
        for pid in [int(v) for v in np.unique(mask) if int(v) != 0]:
            inst = mask == pid
            ys, xs = np.where(inst)
            if len(xs) == 0:
                continue
            bbox = {"x1": int(xs.min()), "y1": int(ys.min()), "x2": int(xs.max()), "y2": int(ys.max()), "w": int(xs.max() - xs.min() + 1), "h": int(ys.max() - ys.min() + 1)}
            prob = score_patch(model, crop_patch(image, bbox, patch_size), device_obj)
            keep = prob >= decision_threshold
            logs.append({"image_id": image_id, "source_instance_id": pid, "tree_prob": round(prob, 6), "keep_or_remove": "keep" if keep else "remove"})
            if keep:
                out_mask[inst] = next_id
                instances.append({"instance_id": next_id, "source_instance_id": pid, "tree_prob": prob, "bbox": bbox})
                next_id += 1
        mask_path = output_pred / "masks" / f"{image_id}.png"
        raw_path = output_pred / "raw_outputs" / f"{image_id}.json"
        poly_path = output_pred / "polygons" / f"{image_id}.json"
        overlay_path = output_pred / "overlays" / f"{image_id}.png"
        Image.fromarray(out_mask).save(mask_path)
        raw_path.write_text(json.dumps({"image_id": image_id, "classifier_log": logs[-len(instances) :]}, ensure_ascii=False, indent=2), encoding="utf-8")
        poly_path.write_text(json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")
        Image.fromarray(image).save(overlay_path)
        rows_out.append({"image_id": image_id, "image_path": str(image_path or ""), "pred_mask_path": str(mask_path), "pred_polygon_path": str(poly_path), "overlay_path": str(overlay_path), "raw_output_path": str(raw_path), "num_instances": len(instances), "elapsed_sec_total": ""})
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "source_instance_id", "tree_prob", "keep_or_remove"])
        writer.writeheader()
        writer.writerows(logs)
    with (output_pred / "prediction_index.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["image_id", "image_path", "pred_mask_path", "pred_polygon_path", "overlay_path", "raw_output_path", "num_instances", "elapsed_sec_total"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows_out)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-patches")
    b.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    b.add_argument("--prediction-dir", required=True)
    b.add_argument("--gt-mask-dir", default="01_data/benchmark_v1/gt_masks")
    b.add_argument("--output-dir", default="05_metrics/E28_recall_iou_enhancement_modules/learned_fp_filter")
    b.add_argument("--positive-iou-threshold", type=float, default=0.5)
    b.add_argument("--negative-iou-threshold", type=float, default=0.1)
    b.add_argument("--patch-size", type=int, default=128)
    t = sub.add_parser("train")
    t.add_argument("--label-csv", required=True)
    t.add_argument("--checkpoint", default="08_weights/checkpoints/E28_recall_iou_enhancement_modules/learned_fp_filter.pt")
    t.add_argument("--epochs", type=int, default=30)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-4)
    t.add_argument("--patch-size", type=int, default=128)
    t.add_argument("--device", default="cuda:0")
    f = sub.add_parser("filter")
    f.add_argument("--input-pred", required=True)
    f.add_argument("--output-pred", required=True)
    f.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    f.add_argument("--checkpoint", required=True)
    f.add_argument("--decision-threshold", type=float, default=0.35)
    f.add_argument("--patch-size", type=int, default=128)
    f.add_argument("--device", default="cuda:0")
    f.add_argument("--log-path", default="05_metrics/E28_recall_iou_enhancement_modules/learned_fp_filter_log.csv")
    args = p.parse_args()
    if args.cmd == "build-patches":
        print(build_patch_dataset(Path(args.image_dir), Path(args.prediction_dir), Path(args.gt_mask_dir), Path(args.output_dir), args.positive_iou_threshold, args.negative_iou_threshold, args.patch_size))
    elif args.cmd == "train":
        train_classifier(Path(args.label_csv), Path(args.checkpoint), args.epochs, args.batch_size, args.lr, args.patch_size, args.device)
    elif args.cmd == "filter":
        filter_prediction_dir(Path(args.input_pred), Path(args.output_pred), Path(args.image_dir), Path(args.checkpoint), args.decision_threshold, args.patch_size, args.device, Path(args.log_path))


if __name__ == "__main__":
    main()
