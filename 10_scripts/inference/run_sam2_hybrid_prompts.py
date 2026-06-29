#!/usr/bin/env python3
"""Run SAM2 with E28 hybrid prompts and iterative centroid refinement."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "10_scripts" / "enhancements"))
from sam2_hybrid_prompts import PromptPolicy, predict_two_rounds  # noqa: E402

from sam2.build_sam import build_sam2  # noqa: E402
from sam2.sam2_image_predictor import SAM2ImagePredictor  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", default="E28_sam2_hybrid_prompts")
    p.add_argument("--image-dir", default="01_data/benchmark_v1/images")
    p.add_argument("--bbox-dir", required=True)
    p.add_argument("--test-list", default="01_data/benchmark_v1/test_image_list.txt")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--sam2-config", required=True)
    p.add_argument("--sam2-checkpoint", required=True)
    p.add_argument("--small-tree-area-threshold", type=float, default=2860.0)
    p.add_argument("--high-conf-threshold", type=float, default=0.60)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-images", type=int, default=0)
    return p.parse_args()


def read_ids(path: Path) -> list[str]:
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return ids


def find_image(image_dir: Path, image_id: str) -> Path:
    for ext in [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"]:
        p = image_dir / f"{image_id}{ext}"
        if p.exists():
            return p
    raise FileNotFoundError(image_id)


def mask_to_polygons(mask: np.ndarray) -> list[list[list[int]]]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(int).tolist() for c in contours if len(c) >= 3]


def save_image_outputs(image: np.ndarray, image_id: str, masks: list[np.ndarray], scores: list[float], meta: list[dict], out: Path) -> dict:
    h, w = image.shape[:2]
    for sub in ["masks", "polygons", "overlays", "raw_outputs"]:
        (out / sub).mkdir(parents=True, exist_ok=True)
    instance = np.zeros((h, w), dtype=np.uint16)
    instances = []
    for i, mask in enumerate(masks, start=1):
        instance[mask.astype(bool)] = i
        ys, xs = np.where(mask)
        if len(xs) == 0:
            continue
        instances.append(
            {
                "instance_id": i,
                "score": scores[i - 1],
                "bbox": {"x1": int(xs.min()), "y1": int(ys.min()), "x2": int(xs.max()), "y2": int(ys.max()), "w": int(xs.max() - xs.min() + 1), "h": int(ys.max() - ys.min() + 1)},
                "prompt_meta": meta[i - 1],
                "polygons": mask_to_polygons(mask),
            }
        )
    mask_path = out / "masks" / f"{image_id}.png"
    poly_path = out / "polygons" / f"{image_id}.json"
    raw_path = out / "raw_outputs" / f"{image_id}.json"
    overlay_path = out / "overlays" / f"{image_id}.png"
    Image.fromarray(instance).save(mask_path)
    poly_path.write_text(json.dumps({"image_id": image_id, "instances": instances}, ensure_ascii=False, indent=2), encoding="utf-8")
    raw_path.write_text(json.dumps({"image_id": image_id, "prompt_meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    overlay = Image.fromarray(image).convert("RGBA")
    rng = np.random.default_rng(2028)
    for idx in [int(v) for v in np.unique(instance) if int(v) != 0]:
        color = tuple(int(v) for v in rng.integers(20, 240, size=3)) + (90,)
        arr = np.zeros((h, w, 4), dtype=np.uint8)
        arr[instance == idx] = color
        overlay = Image.alpha_composite(overlay, Image.fromarray(arr))
    draw = ImageDraw.Draw(overlay)
    draw.text((8, 8), f"{image_id} masks={len(instances)}", fill=(255, 255, 255, 255))
    overlay.convert("RGB").save(overlay_path)
    return {"image_id": image_id, "pred_mask_path": str(mask_path), "pred_polygon_path": str(poly_path), "overlay_path": str(overlay_path), "raw_output_path": str(raw_path), "num_instances": len(instances)}


def main() -> None:
    args = parse_args()
    ids = read_ids(Path(args.test_list))
    if args.max_images:
        ids = ids[: args.max_images]
    device = args.device if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu"
    policy = PromptPolicy(args.small_tree_area_threshold, args.high_conf_threshold)
    model = build_sam2(args.sam2_config, args.sam2_checkpoint, device=device)
    predictor = SAM2ImagePredictor(model)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    start = time.time()
    with torch.inference_mode():
        for idx, image_id in enumerate(ids, start=1):
            image_path = find_image(Path(args.image_dir), image_id)
            image = np.array(Image.open(image_path).convert("RGB"))
            predictor.set_image(image)
            data = json.loads((Path(args.bbox_dir) / f"{image_id}.json").read_text(encoding="utf-8"))
            masks: list[np.ndarray] = []
            scores: list[float] = []
            meta: list[dict] = []
            for item in data.get("boxes", []):
                b = item["bbox"]
                box = [float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])]
                conf = float(item.get("confidence", 1.0))
                mask, score, info = predict_two_rounds(predictor, box, conf, policy)
                if mask.shape == image.shape[:2]:
                    masks.append(mask)
                    scores.append(score)
                    info.update({"source_instance_id": item.get("instance_id", len(masks)), "yolo_conf": conf, "box": box})
                    meta.append(info)
            row = save_image_outputs(image, image_id, masks, scores, meta, out)
            row["image_path"] = str(image_path)
            row["elapsed_sec_total"] = round(time.time() - start, 3)
            rows.append(row)
            print(f"[{idx}/{len(ids)}] {image_id}: {len(masks)} masks", flush=True)
    index_path = out / "prediction_index.csv"
    with index_path.open("w", newline="", encoding="utf-8") as f:
        fields = ["image_id", "image_path", "pred_mask_path", "pred_polygon_path", "overlay_path", "raw_output_path", "num_instances", "elapsed_sec_total"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"prediction_index: {index_path}")


if __name__ == "__main__":
    main()
