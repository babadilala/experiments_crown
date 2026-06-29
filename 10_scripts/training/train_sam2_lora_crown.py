#!/usr/bin/env python3
"""LoRA fine-tuning scaffold for SAM2 image encoder on crown masks.

The script trains LoRA adapters inserted into SAM2 image-encoder Linear layers
plus a small segmentation head on union crown masks. It does not overwrite SAM2
checkpoints; it saves adapter weights for controlled follow-up experiments.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from sam2.build_sam import build_sam2


class LoRALinear(nn.Module):
    """Linear layer with frozen base weight and trainable low-rank update."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 16) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / max(rank, 1)
        for p in self.base.parameters():
            p.requires_grad = False
        self.lora_a = nn.Parameter(torch.zeros(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=np.sqrt(5))
        nn.init.zeros_(self.lora_b)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = self.base(x)
        update = F.linear(F.linear(x, self.lora_a), self.lora_b) * self.scale
        return base + update


def inject_lora_linear(module: nn.Module, rank: int, alpha: int, name_filter: tuple[str, ...] = ("attn", "mlp")) -> int:
    """Replace selected Linear layers with LoRA wrappers."""

    count = 0
    for name, child in list(module.named_children()):
        lower = name.lower()
        if isinstance(child, nn.Linear) and (not name_filter or any(key in lower for key in name_filter)):
            setattr(module, name, LoRALinear(child, rank=rank, alpha=alpha))
            count += 1
        else:
            count += inject_lora_linear(child, rank, alpha, name_filter)
    return count


class CrownUnionDataset(Dataset):
    def __init__(self, image_dir: Path, mask_dir: Path, split_path: Path, image_size: int = 512) -> None:
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.ids = [line.strip() for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.ids)

    def _find_image(self, image_id: str) -> Path:
        for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
            path = self.image_dir / f"{image_id}{ext}"
            if path.exists():
                return path
        raise FileNotFoundError(image_id)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_id = self.ids[index]
        image = np.asarray(Image.open(self._find_image(image_id)).convert("RGB"))
        mask = np.asarray(Image.open(self.mask_dir / f"{image_id}.png"))
        union = (mask > 0).astype(np.float32)
        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR)
        union = cv2.resize(union, (self.image_size, self.image_size), interpolation=cv2.INTER_NEAREST)
        x = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(union).unsqueeze(0).float()
        return x, y


class SimpleMaskHead(nn.Module):
    """Small head used to supervise the LoRA image encoder."""

    def __init__(self, in_channels: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 1, 1),
        )

    def forward(self, feats: torch.Tensor, out_size: tuple[int, int]) -> torch.Tensor:
        logits = self.net(feats)
        return F.interpolate(logits, size=out_size, mode="bilinear", align_corners=False)


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2, 3))
    denom = probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def extract_encoder_feature(sam_model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Return a 4D feature map from SAM2 image encoder."""

    out = sam_model.image_encoder(x)
    if isinstance(out, dict):
        for key in ["vision_features", "backbone_fpn", "image_embed"]:
            if key in out:
                value = out[key]
                if isinstance(value, (list, tuple)):
                    value = value[-1]
                if value.ndim == 4:
                    return value
    if isinstance(out, (list, tuple)):
        value = out[-1]
        if isinstance(value, (list, tuple)):
            value = value[-1]
        if value.ndim == 4:
            return value
    if torch.is_tensor(out) and out.ndim == 4:
        return out
    raise RuntimeError("Cannot infer SAM2 image encoder feature map. Please inspect local SAM2 output structure.")


@torch.inference_mode()
def validate(sam_model: nn.Module, head: nn.Module, loader: DataLoader, device: torch.device) -> float:
    sam_model.eval()
    head.eval()
    ious = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        feat = extract_encoder_feature(sam_model, x)
        pred = torch.sigmoid(head(feat, y.shape[-2:])) > 0.5
        gt = y > 0.5
        inter = (pred & gt).sum(dim=(1, 2, 3)).float()
        union = (pred | gt).sum(dim=(1, 2, 3)).float().clamp(min=1)
        ious.extend((inter / union).detach().cpu().tolist())
    return float(np.mean(ious)) if ious else 0.0


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sam2-config", required=True)
    p.add_argument("--sam2-checkpoint", required=True)
    p.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    p.add_argument("--mask-dir", default="01_data/benchmark_v1/gt_masks")
    p.add_argument("--train-split", default="01_data/yolo_detection_v2_single_class/train.txt")
    p.add_argument("--val-split", default="01_data/yolo_detection_v2_single_class/val.txt")
    p.add_argument("--output-dir", default="08_weights/checkpoints/E28_recall_iou_enhancement_modules/sam2_lora")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--image-size", type=int, default=512)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    sam = build_sam2(args.sam2_config, args.sam2_checkpoint, device=device)
    for param in sam.parameters():
        param.requires_grad = False
    count = inject_lora_linear(sam.image_encoder, args.rank, args.alpha, name_filter=())
    dummy = torch.zeros(1, 3, args.image_size, args.image_size, device=device)
    with torch.no_grad():
        in_channels = int(extract_encoder_feature(sam, dummy).shape[1])
    head = SimpleMaskHead(in_channels).to(device)
    train_ds = CrownUnionDataset(Path(args.image_dir), Path(args.mask_dir), Path(args.train_split), args.image_size)
    val_ds = CrownUnionDataset(Path(args.image_dir), Path(args.mask_dir), Path(args.val_split), args.image_size)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=1)
    params = [p for p in sam.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr)
    best_iou = -1.0
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_rows = []
    for epoch in range(1, args.epochs + 1):
        sam.train()
        head.train()
        losses = []
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            opt.zero_grad(set_to_none=True)
            feat = extract_encoder_feature(sam, x)
            logits = head(feat, y.shape[-2:])
            loss = 0.5 * F.binary_cross_entropy_with_logits(logits, y) + 0.5 * dice_loss(logits, y)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        val_iou = validate(sam, head, val_loader, device)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_iou": val_iou}
        log_rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(
                {
                    "sam_lora": {k: v.detach().cpu() for k, v in sam.state_dict().items() if "lora_" in k},
                    "mask_head": head.state_dict(),
                    "rank": args.rank,
                    "alpha": args.alpha,
                    "val_iou": val_iou,
                    "injected_lora_layers": count,
                },
                out / "best_sam2_lora_crown.pt",
            )
    (out / "train_log.json").write_text(json.dumps(log_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"best_checkpoint: {out / 'best_sam2_lora_crown.pt'}")


if __name__ == "__main__":
    main()
