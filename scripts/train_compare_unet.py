#!/usr/bin/env python3
"""Train a lightweight U-Net semantic segmentation baseline for tree crowns."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
except ModuleNotFoundError as exc:  # pragma: no cover - user-facing environment hint
    raise SystemExit(
        "PyTorch is required. Please run this script in the dl-cuda13 environment, "
        "for example: /home/yongjian/anaconda3/envs/dl-cuda13/bin/python "
        "scripts/train_compare_unet.py --config configs/compare_methods.yaml"
    ) from exc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_size", type=int, default=512)
    parser.add_argument("--base_channels", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing U-Net training outputs.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def image_id(path: Path) -> str:
    return path.stem


class CrownSemanticDataset(Dataset):
    def __init__(self, list_path: Path, mask_dir: Path, img_size: int, augment: bool = False):
        self.image_paths = [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        img_path = self.image_paths[idx]
        mask_path = self.mask_dir / f"{image_id(img_path)}.png"
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        if image.size != (self.img_size, self.img_size):
            image = image.resize((self.img_size, self.img_size), Image.BILINEAR)
        if mask.size != (self.img_size, self.img_size):
            mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)

        image_np = np.asarray(image, dtype=np.float32) / 255.0
        mask_np = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)

        if self.augment:
            if np.random.rand() < 0.5:
                image_np = np.flip(image_np, axis=1).copy()
                mask_np = np.flip(mask_np, axis=1).copy()
            if np.random.rand() < 0.5:
                image_np = np.flip(image_np, axis=0).copy()
                mask_np = np.flip(mask_np, axis=0).copy()

        image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1))
        mask_tensor = torch.from_numpy(mask_np[None, :, :])
        return image_tensor, mask_tensor


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.net = nn.Sequential(nn.MaxPool2d(2), DoubleConv(in_channels, out_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.conv = DoubleConv(out_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        if diff_x or diff_y:
            x = F.pad(x, [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2])
        return self.conv(torch.cat([skip, x], dim=1))


class LightweightUNet(nn.Module):
    def __init__(self, base_channels: int = 32):
        super().__init__()
        c = base_channels
        self.inc = DoubleConv(3, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.up1 = Up(c * 8, c * 4, c * 4)
        self.up2 = Up(c * 4, c * 2, c * 2)
        self.up3 = Up(c * 2, c, c)
        self.outc = nn.Conv2d(c, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        return self.outc(x)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    inter = (prob * target).sum(dim=(1, 2, 3))
    denom = prob.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    dice = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return nn.BCEWithLogitsLoss()(logits, target) + dice_loss(logits, target)


def run_epoch(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer | None, device: torch.device) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total = 0.0
    count = 0
    for images, masks in loader:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = segmentation_loss(logits, masks)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total += float(loss.detach()) * images.size(0)
        count += images.size(0)
    return total / max(count, 1)


class TeeLogger:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.file = path.open("w", encoding="utf-8")

    def write(self, message: str) -> None:
        print(message, flush=True)
        self.file.write(message + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()


def save_loss_curve(rows: list[dict[str, float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt

        epochs = [r["epoch"] for r in rows]
        train = [r["train_loss"] for r in rows]
        val = [r["val_loss"] for r in rows]
        plt.figure(figsize=(7, 4))
        plt.plot(epochs, train, label="train")
        plt.plot(epochs, val, label="val")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.title("U-Net training loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=180)
        plt.close()
    except Exception as exc:
        path.with_suffix(".txt").write_text(f"Failed to draw loss curve: {exc}\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    config = load_config(Path(args.config))
    project_root = Path(config["project_root"])
    dataset_dir = Path(config["output"]["dataset_dir"])
    model_dir = Path(config["methods"]["unet"]["model_dir"])
    result_dir = Path(config["output"]["result_dir"])
    best_path = model_dir / "best_unet.pth"
    log_path = result_dir / "logs" / "unet_train_log.txt"
    curve_path = result_dir / "figures" / "unet_loss_curve.png"
    loss_csv_path = result_dir / "tables" / "unet_loss_history.csv"

    existing_outputs = [p for p in [best_path, log_path, curve_path, loss_csv_path] if p.exists()]
    if existing_outputs and not args.overwrite:
        joined = "\n".join(f"- {p}" for p in existing_outputs)
        raise SystemExit(
            "U-Net training outputs already exist. To protect existing results, this script will not overwrite them by default.\n"
            f"{joined}\n"
            "Re-run with --overwrite if you intentionally want to regenerate these outputs."
        )

    model_dir.mkdir(parents=True, exist_ok=True)
    (result_dir / "logs").mkdir(parents=True, exist_ok=True)
    (result_dir / "tables").mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    logger = TeeLogger(log_path)
    logger.write(f"config={Path(args.config).resolve()}")
    logger.write(f"device={device}")
    logger.write(f"epochs={args.epochs}, batch_size={args.batch_size}, lr={args.lr}, img_size={args.img_size}")

    train_ds = CrownSemanticDataset(dataset_dir / "compare_unet" / "train.txt", dataset_dir / "compare_unet" / "masks" / "train", args.img_size, augment=True)
    val_ds = CrownSemanticDataset(dataset_dir / "compare_unet" / "val.txt", dataset_dir / "compare_unet" / "masks" / "val", args.img_size, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=device.type == "cuda")

    model = LightweightUNet(base_channels=args.base_channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))

    best_val = float("inf")
    history: list[dict[str, float]] = []
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(model, train_loader, optimizer, device)
        val_loss = run_epoch(model, val_loader, None, device)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        logger.write(f"epoch={epoch:03d} train_loss={train_loss:.6f} val_loss={val_loss:.6f} lr={row['lr']:.8f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "base_channels": args.base_channels,
                    "img_size": args.img_size,
                    "best_val_loss": best_val,
                    "config": str(Path(args.config).resolve()),
                },
                best_path,
            )
            logger.write(f"saved_best={best_path} best_val_loss={best_val:.6f}")

    with loss_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "lr"])
        writer.writeheader()
        writer.writerows(history)
    save_loss_curve(history, curve_path)
    logger.write(f"loss_csv={loss_csv_path}")
    logger.write(f"loss_curve={curve_path}")
    logger.write(f"best_model={best_path}")
    logger.close()


if __name__ == "__main__":
    main()
