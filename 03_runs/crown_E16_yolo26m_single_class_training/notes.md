# E16_yolo26m_single_class_training

Purpose: train a stronger YOLO26m detector on a cleaner single-class, region-blocked dataset.

Dataset:
- `01_data/yolo_detection_v2_single_class`
- classes: `0: eucalyptus`
- truncated/uncertain are not YOLO classes.
- train/test direct neighboring tile pairs: 0.

Planned experiments:
- `E16_A_yolo26m_single_class_512_from_scratch`: train `yolo26m.yaml` from scratch.
- `E16_B_yolo26m_single_class_512_pretrained`: fine-tune horizontal-box `yolo26m.pt` after the checkpoint is provided.

Important note:
- `yolo26m-obb.pt` is available for OBB experiments only.
- Horizontal-box `yolo26m.pt` has been downloaded to `08_weights/pretrained/yolo/yolo26m.pt`.
- Do not use `yolo26m-obb.pt` directly with horizontal bbox YOLO labels; OBB labels and detect labels are different tasks/formats.

Recommended run:
- If no horizontal-box pretrained checkpoint is available, run:
  `sh 03_runs/crown_E16_yolo26m_single_class_training/command_E16_A_from_scratch.txt`
- For the preferred pretrained horizontal-box experiment, run:
  `sh 03_runs/crown_E16_yolo26m_single_class_training/command_E16_B_pretrained.txt`

Status: E16_B finished.

Finished run:
- `E16_B_yolo26m_single_class_512_pretrained`
- command: `sh 03_runs/crown_E16_yolo26m_single_class_training/command_E16_B_pretrained.txt`
- pretrained weight: `08_weights/pretrained/yolo/yolo26m.pt`
- best checkpoint: `03_runs/crown_E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained/weights/best.pt`
- archived checkpoint: `08_weights/checkpoints/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained_best.pt`

YOLO val metrics:
- Precision: 0.878573
- Recall: 0.863332
- mAP50: 0.933876
- mAP50-95: 0.600476

Benchmark box-prompt quality, class-agnostic:
- Precision: 0.823785
- Recall: 0.912421
- F1: 0.865840
- TP: 9116
- FP: 1950
- FN: 875

Important interpretation:
- The class-aware score is not the main score here because v2 deliberately uses one YOLO class only. `truncated` is no longer a YOLO class; it is retained for error analysis.
- Compared with `E10_B_conf020_iou070`, E16_B improves box Recall by +0.073866 and box F1 by +0.032167, with only a small Precision decrease of -0.005064.

Next action:
- Use the E16_B checkpoint boxes as the upstream detector for YOLO + SAM2, then apply the E13 final postprocess chain to verify whether the box-level gain becomes final instance segmentation gain.
