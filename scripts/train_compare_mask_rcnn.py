#!/usr/bin/env python3
"""Train a torchvision Mask R-CNN comparison baseline."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_Weights, maskrcnn_resnet50_fpn
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "PyTorch/torchvision is required. Please use the crown-cuda environment: "
        "/home/yongjian/anaconda3/envs/crown-cuda/bin/python"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--no_pretrained", action="store_true", help="Disable COCO pretrained weights.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing Mask R-CNN outputs.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def log_print(message: str, file_handle=None) -> None:
    print(message, flush=True)
    if file_handle is not None:
        file_handle.write(message + "\n")
        file_handle.flush()


def polygon_to_mask(segmentation: list[list[float]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    for poly in segmentation:
        pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
        if len(pts) < 3:
            continue
        pts[:, 0] = np.clip(pts[:, 0], 0, width - 1)
        pts[:, 1] = np.clip(pts[:, 1], 0, height - 1)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 1)
    return mask


class CocoMaskDataset(Dataset):
    def __init__(self, ann_path: Path):
        self.ann_path = ann_path
        data = json.loads(ann_path.read_text(encoding="utf-8"))
        self.images = sorted(data.get("images", []), key=lambda x: int(x["id"]))
        self.ann_by_image: dict[int, list[dict[str, Any]]] = {int(img["id"]): [] for img in self.images}
        for ann in data.get("annotations", []):
            self.ann_by_image.setdefault(int(ann["image_id"]), []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        info = self.images[idx]
        path = Path(info.get("source_path", info["file_name"]))
        image = Image.open(path).convert("RGB")
        width, height = image.size
        image_tensor = torch.as_tensor(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)

        boxes = []
        labels = []
        masks = []
        areas = []
        iscrowd = []
        for ann in self.ann_by_image.get(int(info["id"]), []):
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if w <= 1 or h <= 1:
                continue
            mask = polygon_to_mask(ann.get("segmentation", []), height, width)
            if int(mask.sum()) <= 0:
                continue
            boxes.append([x, y, x + w, y + h])
            labels.append(1)
            masks.append(mask)
            areas.append(float(ann.get("area", mask.sum())))
            iscrowd.append(int(ann.get("iscrowd", 0)))

        if boxes:
            target = {
                "boxes": torch.as_tensor(boxes, dtype=torch.float32),
                "labels": torch.as_tensor(labels, dtype=torch.int64),
                "masks": torch.as_tensor(np.stack(masks, axis=0), dtype=torch.uint8),
                "image_id": torch.as_tensor([int(info["id"])]),
                "area": torch.as_tensor(areas, dtype=torch.float32),
                "iscrowd": torch.as_tensor(iscrowd, dtype=torch.int64),
            }
        else:
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "masks": torch.zeros((0, height, width), dtype=torch.uint8),
                "image_id": torch.as_tensor([int(info["id"])]),
                "area": torch.zeros((0,), dtype=torch.float32),
                "iscrowd": torch.zeros((0,), dtype=torch.int64),
            }
        return image_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(pretrained: bool):
    if pretrained:
        weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT
        model = maskrcnn_resnet50_fpn(weights=weights, weights_backbone=None)
    else:
        model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2)
    if pretrained:
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
        in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
        hidden_layer = 256
        model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, hidden_layer, 2)
    return model


def move_targets(targets, device: torch.device):
    return [{k: v.to(device) for k, v in target.items()} for target in targets]


def loss_sum(loss_dict: dict[str, torch.Tensor]) -> torch.Tensor:
    return sum(loss for loss in loss_dict.values())


def train_one_epoch(model, loader, optimizer, device: torch.device) -> float:
    model.train()
    total = 0.0
    count = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = move_targets(targets, device)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_sum(model(images, targets))
        loss.backward()
        optimizer.step()
        total += float(loss.detach().cpu()) * len(images)
        count += len(images)
    return total / max(count, 1)


@torch.no_grad()
def eval_loss(model, loader, device: torch.device) -> float:
    model.train()
    total = 0.0
    count = 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = move_targets(targets, device)
        loss = loss_sum(model(images, targets))
        total += float(loss.detach().cpu()) * len(images)
        count += len(images)
    model.eval()
    return total / max(count, 1)


def save_curve(rows: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt

        epochs = [row["epoch"] for row in rows]
        train = [row["train_loss"] for row in rows]
        val = [row["val_loss"] for row in rows]
        plt.figure(figsize=(7, 4))
        plt.plot(epochs, train, label="train")
        plt.plot(epochs, val, label="val")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title("Mask R-CNN training loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()
    except Exception as exc:
        path.with_suffix(".txt").write_text(f"Failed to draw curve: {exc}\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = load_config(Path(args.config))
    dataset_dir = Path(config["output"]["dataset_dir"])
    model_dir = Path(config["methods"]["mask_rcnn"]["model_dir"])
    result_dir = Path(config["output"]["result_dir"])
    best_path = model_dir / "best_mask_rcnn.pth"
    log_path = result_dir / "logs" / "mask_rcnn_train_log.txt"
    curve_path = result_dir / "figures" / "mask_rcnn_loss_curve.png"
    history_path = result_dir / "tables" / "mask_rcnn_loss_history.csv"
    for path in [model_dir, result_dir / "logs", result_dir / "figures", result_dir / "tables"]:
        path.mkdir(parents=True, exist_ok=True)

    existing = [p for p in [best_path, log_path, curve_path, history_path] if p.exists()]
    if existing and not args.overwrite:
        raise SystemExit(
            "Mask R-CNN training outputs already exist; not overwriting by default.\n"
            + "\n".join(f"- {p}" for p in existing)
            + "\nUse --overwrite to regenerate."
        )

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    train_set = CocoMaskDataset(dataset_dir / "compare_mask_rcnn" / "annotations" / "instances_train.json")
    val_set = CocoMaskDataset(dataset_dir / "compare_mask_rcnn" / "annotations" / "instances_val.json")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_fn)

    with log_path.open("w", encoding="utf-8") as log_f:
        log_print(f"config={Path(args.config).resolve()}", log_f)
        log_print(f"device={device}", log_f)
        log_print(f"epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}", log_f)
        log_print(f"train_images={len(train_set)}, val_images={len(val_set)}", log_f)

        model = build_model(pretrained=not args.no_pretrained).to(device)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

        best_val = float("inf")
        history: list[dict[str, float]] = []
        for epoch in range(1, args.epochs + 1):
            try:
                train_loss = train_one_epoch(model, train_loader, optimizer, device)
                val_loss = eval_loss(model, val_loader, device)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    log_print("CUDA out of memory. Please rerun with a smaller --batch_size, e.g. --batch_size 1.", log_f)
                    raise SystemExit(1) from exc
                raise
            scheduler.step()
            row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": optimizer.param_groups[0]["lr"]}
            history.append(row)
            log_print(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={row['lr']:.8f}", log_f)
            if val_loss < best_val:
                best_val = val_loss
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "best_val_loss": best_val,
                        "num_classes": 2,
                        "pretrained": not args.no_pretrained,
                        "config": str(Path(args.config).resolve()),
                    },
                    best_path,
                )
                log_print(f"saved_best={best_path} best_val_loss={best_val:.6f}", log_f)

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()
        writer.writerows(history)
    save_curve(history, curve_path)
    print(f"best_model={best_path}")
    print(f"history={history_path}")
    print(f"loss_curve={curve_path}")


if __name__ == "__main__":
    main()
