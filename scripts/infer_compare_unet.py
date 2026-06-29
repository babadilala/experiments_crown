#!/usr/bin/env python3
"""Run U-Net inference and convert semantic masks to instance predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "PyTorch is required. Please run this script in the dl-cuda13 environment, "
        "for example: /home/yongjian/anaconda3/envs/dl-cuda13/bin/python "
        "scripts/infer_compare_unet.py --config configs/compare_methods.yaml --checkpoint models/unet/best_unet.pth"
    ) from exc


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CATEGORY = {"id": 1, "name": "eucalyptus", "supercategory": "tree_crown"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--checkpoint", default="models/unet/best_unet.pth")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min_area", type=int, default=80)
    parser.add_argument("--method", choices=["connected", "watershed"], default="connected")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing U-Net prediction outputs.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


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


def read_test_images(config: dict[str, Any]) -> list[Path]:
    dataset_dir = Path(config["output"]["dataset_dir"])
    list_path = dataset_dir / "compare_unet" / "test.txt"
    if list_path.exists():
        return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = Path(config["test_image_dir"])
    return sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))


def image_id(path: Path) -> str:
    return path.stem


def preprocess(image: Image.Image, img_size: int) -> torch.Tensor:
    image = image.convert("RGB")
    if image.size != (img_size, img_size):
        image = image.resize((img_size, img_size), Image.BILINEAR)
    arr = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(arr.transpose(2, 0, 1))[None, :, :, :]


def connected_instances(binary: np.ndarray, min_area: int) -> np.ndarray:
    num, labels, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    instance = np.zeros_like(labels, dtype=np.uint16)
    next_id = 1
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        instance[labels == idx] = next_id
        next_id += 1
    return instance


def watershed_instances(binary: np.ndarray, min_area: int) -> np.ndarray:
    binary_u8 = binary.astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(binary_u8, cv2.MORPH_OPEN, kernel, iterations=1)
    sure_bg = cv2.dilate(opening, kernel, iterations=2)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.35 * dist.max(), 1, cv2.THRESH_BINARY)
    sure_fg = sure_fg.astype(np.uint8)
    unknown = cv2.subtract(sure_bg, sure_fg)
    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 1] = 0
    rgb = cv2.cvtColor((binary_u8 * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(rgb, markers)
    instance = np.zeros_like(binary_u8, dtype=np.uint16)
    next_id = 1
    for idx in sorted(v for v in np.unique(markers) if v > 1):
        comp = markers == idx
        if int(comp.sum()) < min_area:
            continue
        instance[comp] = next_id
        next_id += 1
    return instance


def mask_to_polygons(mask: np.ndarray) -> list[list[float]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons: list[list[float]] = []
    for contour in contours:
        if len(contour) < 3:
            continue
        pts = contour.reshape(-1, 2).astype(float)
        flat: list[float] = []
        for x, y in pts:
            flat.extend([round(float(x), 3), round(float(y), 3)])
        if len(flat) >= 6:
            polygons.append(flat)
    return polygons


def bbox_from_mask(mask: np.ndarray) -> list[float]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return [0, 0, 0, 0]
    x1, y1, x2, y2 = xs.min(), ys.min(), xs.max(), ys.max()
    return [float(x1), float(y1), float(x2 - x1 + 1), float(y2 - y1 + 1)]


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    checkpoint_path = Path(args.checkpoint)
    pred_dir = Path(config["methods"]["unet"]["pred_dir"])
    binary_dir = pred_dir / "binary_masks"
    instance_dir = pred_dir / "instance_masks"
    prob_dir = pred_dir / "probability_masks"
    pred_json = pred_dir / "predictions.json"
    if pred_json.exists() and not args.overwrite:
        raise SystemExit(
            "U-Net prediction JSON already exists. To protect existing results, this script will not overwrite it by default.\n"
            f"- {pred_json}\n"
            "Re-run with --overwrite if you intentionally want to regenerate predictions."
        )
    for path in [binary_dir, instance_dir, prob_dir]:
        path.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    base_channels = int(ckpt.get("base_channels", 32))
    img_size = int(ckpt.get("img_size", 512))
    model = LightweightUNet(base_channels=base_channels).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    images = read_test_images(config)
    coco = {"images": [], "annotations": [], "categories": [CATEGORY]}
    ann_id = 1
    print(f"[infer_compare_unet] checkpoint={checkpoint_path}")
    print(f"[infer_compare_unet] device={device}, images={len(images)}, threshold={args.threshold}, method={args.method}")

    with torch.inference_mode():
        for image_idx, image_path in enumerate(images, start=1):
            pil = Image.open(image_path).convert("RGB")
            width, height = pil.size
            tensor = preprocess(pil, img_size).to(device)
            prob = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
            if (width, height) != (img_size, img_size):
                prob = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
            binary = (prob >= args.threshold).astype(np.uint8)
            if args.method == "watershed":
                instance = watershed_instances(binary, args.min_area)
            else:
                instance = connected_instances(binary, args.min_area)

            stem = image_id(image_path)
            Image.fromarray((binary * 255).astype(np.uint8)).save(binary_dir / f"{stem}.png")
            Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8)).save(prob_dir / f"{stem}.png")
            Image.fromarray(instance.astype(np.uint16)).save(instance_dir / f"{stem}.png")

            coco["images"].append({"id": image_idx, "file_name": image_path.name, "width": width, "height": height, "source_path": str(image_path)})
            for inst_id in [int(v) for v in np.unique(instance) if int(v) != 0]:
                mask = instance == inst_id
                polygons = mask_to_polygons(mask)
                if not polygons:
                    continue
                area = int(mask.sum())
                score = float(prob[mask].mean()) if area else 0.0
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": image_idx,
                        "category_id": 1,
                        "segmentation": polygons,
                        "area": area,
                        "bbox": bbox_from_mask(mask),
                        "score": round(score, 6),
                        "instance_id": inst_id,
                    }
                )
                ann_id += 1
            print(f"[{image_idx}/{len(images)}] {stem}: instances={int(instance.max())}")

    pred_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[infer_compare_unet] predictions_json={pred_json}")


if __name__ == "__main__":
    main()
