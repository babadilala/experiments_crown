# E29 YOLO Small-Tree Data Enhancement

## Purpose

Stop hard-tuning SAM2 point prompts and return to the YOLO training-data side. The goal is to improve small-tree detection recall with a more credible detector, then test whether the gain survives the full YOLO + SAM2 + E11/E23 pipeline.

## Dataset Change

- Source dataset: `01_data/yolo_detection_v2_single_class`
- New dataset: `01_data/yolo_detection_v3_small_tree_aug`
- Rule: keep val/test unchanged, only augment train.
- Small-tree proxy: YOLO bbox area <= `2860.0` pixels.
- Train images: `90 -> 343`
- Val images: `23`, unchanged.
- Test images: `42`, unchanged.
- Source train boxes: `5643`
- Augmented train boxes: `21897`

## Training

- Base checkpoint: `08_weights/checkpoints/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained_best.pt`
- New best checkpoint: `03_runs/crown_E29_yolo_small_tree_data_enhancement/E29_B_yolo26m_small_tree_aug_finetune/weights/best.pt`
- Archived checkpoint: `08_weights/checkpoints/E29_yolo_small_tree_data_enhancement/E29_B_yolo26m_small_tree_aug_best.pt`
- Best epoch: 30, early stopped at epoch 45.
- YOLO test metrics from Ultralytics:
  - Precision: `0.874`
  - Recall: `0.878`
  - mAP50: `0.933`
  - mAP50-95: `0.600`

## Downstream Results On 42 Region-Blocked Test Images

| method | Precision | Recall | F1 | IoU | Dice | Boundary-F1 |
|---|---:|---:|---:|---:|---:|---:|
| E27_D current best | 0.887953 | 0.854174 | 0.870736 | 0.800359 | 0.887203 | 0.766263 |
| E29_C conf0.20 + SAM2 | 0.815705 | 0.896442 | 0.854170 | 0.793160 | 0.882637 |  |
| E29_D conf0.20 + SAM2 + E11 | 0.849664 | 0.891863 | 0.870253 | 0.793782 | 0.883053 | 0.758272 |
| E29_E conf0.20 + SAM2 + E11 + E23 | 0.850000 | 0.892216 | 0.870596 | 0.795134 | 0.883870 | 0.755980 |
| E29_G conf0.25 + SAM2 | 0.834835 | 0.881296 | 0.857437 | 0.793866 | 0.883129 |  |
| E29_H conf0.25 + SAM2 + E11 | 0.862141 | 0.876717 | 0.869368 | 0.794520 | 0.883567 |  |
| E29_I conf0.25 + SAM2 + E11 + E23 | 0.862487 | 0.877069 | 0.869717 | 0.795886 | 0.884394 | 0.756176 |

## Conclusion

E29 validates the direction: small-tree training-data augmentation clearly improves YOLO detection recall and the final pipeline recall. The best E29 full chain is `E29_E_conf0.20 + SAM2 + E11 + E23`, with Recall `0.892216`, much higher than E27_D `0.854174`.

However, E29_E still does not exceed E27_D in F1, IoU, Dice, or Boundary-F1. The main bottleneck is not recall anymore; it is false positives from the high-recall detector and slightly weaker mask boundary quality.

## Decision

Keep `E27_D` as the current best reliable main method. Treat E29 as a promising high-recall detector branch.

## Next Action

Do not continue SAM2 point-prompt hard tuning. Next improvement should focus on a stronger learned false-positive filter or detector calibration for the high-recall E29 boxes.
