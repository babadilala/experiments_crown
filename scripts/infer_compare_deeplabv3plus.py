#!/usr/bin/env python3
"""Run DeepLabV3+ inference and convert semantic masks to instance predictions."""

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
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "PyTorch is required. Please use the CUDA environment, for example:\n"
        "/home/yongjian/anaconda3/envs/crown-cuda/bin/python "
        "scripts/infer_compare_deeplabv3plus.py --config configs/compare_methods.yaml "
        "--checkpoint models/deeplabv3plus/best_deeplabv3plus.pth"
    ) from exc

try:
    import segmentation_models_pytorch as smp
except ModuleNotFoundError as exc:  # pragma: no cover
    raise SystemExit(
        "segmentation_models_pytorch is required for DeepLabV3+ inference.\n"
        "Install it with: pip install segmentation-models-pytorch"
    ) from exc


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"]
CATEGORY = {"id": 1, "name": "eucalyptus", "supercategory": "tree_crown"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/compare_methods.yaml")
    parser.add_argument("--checkpoint", default="models/deeplabv3plus/best_deeplabv3plus.pth")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--min_area", type=int, default=80)
    parser.add_argument("--method", choices=["connected", "watershed"], default="connected")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing DeepLabV3+ prediction outputs.")
    return parser.parse_args()


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_test_images(config: dict[str, Any]) -> list[Path]:
    dataset_dir = Path(config["output"]["dataset_dir"])
    list_path = dataset_dir / "compare_unet" / "test.txt"
    if list_path.exists():
        return [Path(line.strip()) for line in list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    image_dir = Path(config["test_image_dir"])
    return sorted(p for ext in IMAGE_EXTS for p in image_dir.glob(f"*{ext}"))


def image_id(path: Path) -> str:
    return path.stem


def build_model(encoder: str, encoder_weights: str | None) -> torch.nn.Module:
    return smp.DeepLabV3Plus(
        encoder_name=encoder,
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=1,
        activation=None,
    )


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


def overlay_binary(image: np.ndarray, binary: np.ndarray) -> np.ndarray:
    out = image.copy().astype(np.float32)
    color = np.array([40, 210, 90], dtype=np.float32)
    region = binary.astype(bool)
    out[region] = 0.55 * out[region] + 0.45 * color
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    args = parse_args()
    config = load_config(Path(args.config))
    checkpoint_path = Path(args.checkpoint)
    pred_dir = Path(config["methods"]["deeplabv3plus"]["pred_dir"])
    binary_dir = pred_dir / "binary_masks"
    instance_dir = pred_dir / "instance_masks"
    prob_dir = pred_dir / "probability_masks"
    pred_json = pred_dir / "predictions.json"
    preview_dir = Path(config["output"]["result_dir"]) / "previews" / "deeplabv3plus_infer_preview"
    if pred_json.exists() and not args.overwrite:
        raise SystemExit(
            "DeepLabV3+ prediction JSON already exists, so this script will not overwrite it by default.\n"
            f"- {pred_json}\n"
            "Re-run with --overwrite if you intentionally want to regenerate predictions."
        )
    for path in [binary_dir, instance_dir, prob_dir, preview_dir]:
        path.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    encoder = ckpt.get("encoder", "resnet34")
    img_size = int(ckpt.get("img_size", 512))
    model = build_model(encoder, None).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    images = read_test_images(config)
    coco = {"images": [], "annotations": [], "categories": [CATEGORY]}
    ann_id = 1
    print(f"[infer_compare_deeplabv3plus] checkpoint={checkpoint_path}")
    print(f"[infer_compare_deeplabv3plus] device={device}, encoder={encoder}, images={len(images)}, threshold={args.threshold}")

    with torch.inference_mode():
        for image_idx, image_path in enumerate(images, start=1):
            pil = Image.open(image_path).convert("RGB")
            width, height = pil.size
            tensor = preprocess(pil, img_size).to(device)
            prob = torch.sigmoid(model(tensor))[0, 0].cpu().numpy()
            if (width, height) != (img_size, img_size):
                prob = cv2.resize(prob, (width, height), interpolation=cv2.INTER_LINEAR)
            binary = (prob >= args.threshold).astype(np.uint8)
            instance = watershed_instances(binary, args.min_area) if args.method == "watershed" else connected_instances(binary, args.min_area)

            stem = image_id(image_path)
            Image.fromarray((binary * 255).astype(np.uint8)).save(binary_dir / f"{stem}.png")
            Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8)).save(prob_dir / f"{stem}.png")
            Image.fromarray(instance.astype(np.uint16)).save(instance_dir / f"{stem}.png")
            if image_idx <= 30:
                overlay = overlay_binary(np.asarray(pil), binary)
                Image.fromarray(overlay).save(preview_dir / f"{stem}.png")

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
    print(f"[infer_compare_deeplabv3plus] predictions_json={pred_json}")
    print(f"[infer_compare_deeplabv3plus] preview_dir={preview_dir}")


if __name__ == "__main__":
    main()
