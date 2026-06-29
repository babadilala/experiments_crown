#!/usr/bin/env python3
"""Run Mask R-CNN inference on benchmark images."""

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
    from torchvision.models.detection import maskrcnn_resnet50_fpn
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit("PyTorch/torchvision is required. Please use crown-cuda environment.") from exc


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CATEGORY = {"id": 1, "name": "eucalyptus", "supercategory": "tree_crown"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--checkpoint", default="models/mask_rcnn/best_mask_rcnn.pth")
    parser.add_argument("--score_thr", type=float, default=0.3)
    parser.add_argument("--mask_thr", type=float, default=0.5)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_model() -> torch.nn.Module:
    model = maskrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=2)
    return model


def read_test_images(config: dict[str, Any]) -> list[Path]:
    dataset_dir = Path(config["output"]["dataset_dir"])
    list_path = dataset_dir / "compare_unet" / "test.txt"
    if list_path.exists():
        return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = Path(config["test_image_dir"])
    return sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))


def image_tensor(path: Path) -> tuple[torch.Tensor, int, int]:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    arr = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.as_tensor(arr, dtype=torch.float32), width, height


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


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    checkpoint_path = Path(args.checkpoint)
    pred_dir = Path(config["methods"]["mask_rcnn"]["pred_dir"])
    pred_json = pred_dir / "predictions.json"
    if pred_json.exists() and not args.overwrite:
        raise SystemExit(f"Prediction JSON exists and will not be overwritten: {pred_json}\nUse --overwrite to regenerate.")
    mask_dir = pred_dir / "instance_masks"
    binary_dir = pred_dir / "binary_masks"
    for path in [pred_dir, mask_dir, binary_dir]:
        path.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    model = build_model().to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    images = read_test_images(config)
    coco = {"images": [], "annotations": [], "categories": [CATEGORY]}
    ann_id = 1
    print(f"[infer_compare_mask_rcnn] checkpoint={checkpoint_path}")
    print(f"[infer_compare_mask_rcnn] device={device}, images={len(images)}, score_thr={args.score_thr}, mask_thr={args.mask_thr}")

    with torch.inference_mode():
        for image_idx, path in enumerate(images, start=1):
            tensor, width, height = image_tensor(path)
            output = model([tensor.to(device)])[0]
            scores = output["scores"].detach().cpu().numpy()
            boxes = output["boxes"].detach().cpu().numpy()
            masks = output["masks"].detach().cpu().numpy()[:, 0] if len(scores) else np.zeros((0, height, width), dtype=np.float32)
            keep = np.where(scores >= args.score_thr)[0]
            instance_mask = np.zeros((height, width), dtype=np.uint16)
            binary_mask = np.zeros((height, width), dtype=np.uint8)
            kept_count = 0
            for idx in keep:
                mask = masks[idx] >= args.mask_thr
                if int(mask.sum()) <= 0:
                    continue
                kept_count += 1
                instance_mask[mask] = kept_count
                binary_mask[mask] = 255
                polygons = mask_to_polygons(mask)
                if not polygons:
                    continue
                x1, y1, x2, y2 = boxes[idx].tolist()
                coco["annotations"].append(
                    {
                        "id": ann_id,
                        "image_id": image_idx,
                        "category_id": 1,
                        "segmentation": polygons,
                        "area": int(mask.sum()),
                        "bbox": [round(float(x1), 3), round(float(y1), 3), round(float(x2 - x1), 3), round(float(y2 - y1), 3)],
                        "score": round(float(scores[idx]), 6),
                        "instance_id": kept_count,
                    }
                )
                ann_id += 1
            stem = path.stem
            Image.fromarray(instance_mask).save(mask_dir / f"{stem}.png")
            Image.fromarray(binary_mask).save(binary_dir / f"{stem}.png")
            coco["images"].append({"id": image_idx, "file_name": path.name, "width": width, "height": height, "source_path": str(path)})
            print(f"[{image_idx}/{len(images)}] {stem}: instances={kept_count}")

    pred_json.write_text(json.dumps(coco, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[infer_compare_mask_rcnn] predictions_json={pred_json}")


if __name__ == "__main__":
    main()
