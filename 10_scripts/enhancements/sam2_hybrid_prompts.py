#!/usr/bin/env python3
"""SAM2 hybrid prompt utilities for eucalyptus crown masks."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PromptPolicy:
    small_tree_area_threshold: float = 2860.0
    high_conf_threshold: float = 0.60


def box_area_xyxy(box: list[float] | tuple[float, float, float, float]) -> float:
    x1, y1, x2, y2 = box
    return max(0.0, x2 - x1 + 1.0) * max(0.0, y2 - y1 + 1.0)


def box_center(box: list[float] | tuple[float, float, float, float]) -> tuple[float, float]:
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def mask_centroid(mask: np.ndarray, fallback: tuple[float, float]) -> tuple[float, float]:
    """Return mask centroid for the second SAM2 refinement round."""

    m = mask.astype(np.uint8)
    moments = cv2.moments(m)
    if abs(moments["m00"]) < 1e-6:
        return fallback
    return (float(moments["m10"] / moments["m00"]), float(moments["m01"] / moments["m00"]))


def prompt_for_box(
    box: list[float],
    confidence: float,
    policy: PromptPolicy,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str]:
    """Select prompt type from crown size and YOLO confidence.

    - Small trees use point-only prompts to avoid oversized boxes swallowing
      neighboring crowns.
    - High-confidence normal trees use box + center point for better boundary
      coverage.
    - Low-confidence boxes fall back to point-only to avoid over-trusting noisy
      detector geometry.
    """

    center = np.asarray([box_center(box)], dtype=np.float32)
    labels = np.asarray([1], dtype=np.int32)
    area = box_area_xyxy(box)
    if area <= policy.small_tree_area_threshold:
        return None, center, labels, "small_tree_point_only"
    if confidence < policy.high_conf_threshold:
        return None, center, labels, "low_conf_point_only"
    return np.asarray(box, dtype=np.float32), center, labels, "box_center_point"


def refine_prompt_from_mask(
    first_mask: np.ndarray,
    original_box: list[float],
    original_points: np.ndarray | None,
    original_labels: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Add first-round mask centroid as a positive point.

    This pulls the second-round SAM2 prediction toward the actual crown body,
    often improving IoU when the first mask is slightly off-center.
    """

    centroid = np.asarray([mask_centroid(first_mask, box_center(original_box))], dtype=np.float32)
    if original_points is None or original_labels is None:
        return centroid, np.asarray([1], dtype=np.int32)
    points = np.vstack([original_points.astype(np.float32), centroid])
    labels = np.concatenate([original_labels.astype(np.int32), np.asarray([1], dtype=np.int32)])
    return points, labels


def predict_two_rounds(predictor, box: list[float], confidence: float, policy: PromptPolicy) -> tuple[np.ndarray, float, dict]:
    """Run SAM2 with adaptive prompt and one optional centroid refinement."""

    prompt_box, points, labels, policy_name = prompt_for_box(box, confidence, policy)
    masks, scores, _ = predictor.predict(
        box=prompt_box,
        point_coords=points,
        point_labels=labels,
        multimask_output=False,
    )
    if len(masks) == 0:
        return np.zeros((1, 1), dtype=bool), 0.0, {"prompt_policy": policy_name, "refined": False}
    first_mask = masks[0].astype(bool)
    refine_points, refine_labels = refine_prompt_from_mask(first_mask, box, points, labels)
    masks2, scores2, _ = predictor.predict(
        box=prompt_box,
        point_coords=refine_points,
        point_labels=refine_labels,
        multimask_output=False,
    )
    if len(masks2) == 0:
        return first_mask, float(scores[0]) if len(scores) else 0.0, {"prompt_policy": policy_name, "refined": False}
    score1 = float(scores[0]) if len(scores) else 0.0
    score2 = float(scores2[0]) if len(scores2) else score1
    # Keep the refined mask when SAM2 itself does not strongly reject it.
    if score2 >= score1 - 0.03:
        return masks2[0].astype(bool), score2, {"prompt_policy": policy_name, "refined": True}
    return first_mask, score1, {"prompt_policy": policy_name, "refined": False}
