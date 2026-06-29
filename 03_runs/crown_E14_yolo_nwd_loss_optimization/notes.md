# E14_yolo_nwd_loss_optimization

Purpose: test whether replacing the YOLO bbox regression loss with a CIoU+NWD hybrid improves dense small crown box localization.

Rationale:
- E13 already improved the YOLO+SAM2 pipeline through postprocessing.
- Remaining improvements should target upstream YOLO box quality.
- NWD is designed to be more tolerant and informative for small-object localization, where tiny pixel shifts cause large IoU changes.

Planned groups:
- `E14_A_yolo_ciou_nwd_train`: train YOLO with `0.5 * CIoU + 0.5 * NWD`.
- `E14_B_yolo_ciou_nwd_final_pipeline`: use the new YOLO checkpoint in the E13 final pipeline.

Implemented files:
- `10_scripts/detection/yolo_nwd_loss.py`: local Ultralytics bbox loss patch, without editing site-packages.
- `10_scripts/detection/run_yolo_detection.py`: added `--bbox-loss ciou_nwd`, `--nwd-constant`, `--ciou-weight`, and `--nwd-weight`.
- `02_configs/E14_yolo_nwd_loss_optimization/E14_A_yolo_ciou_nwd_train.py`
- `02_configs/E14_yolo_nwd_loss_optimization/E14_B_yolo_ciou_nwd_final_pipeline.py`

Verification:
- NWD function unit check passed.
- Ultralytics `BboxLoss` patch check passed: class changed to `BboxLossWithNWD`.
- CPU smoke test reached YOLO trainer setup, dataset scan, model construction, and training loop start, which confirms the patched loss can be loaded by the trainer.
- User-side GPU run confirmed CUDA works and training can enter epoch 1 on RTX 3080.

Current blocker:
- The first GPU run failed when saving the checkpoint:
  `AttributeError: Can't pickle local object 'patch_ultralytics_bbox_loss.<locals>.BboxLossWithNWD'`.
- Cause: `BboxLossWithNWD` was defined inside the patch function, so PyTorch could not pickle it during checkpoint saving.
- Fix: moved `BboxLossWithNWD` to module top level and used module-level loss weights, making the class pickle-safe.
- Additional fix: reshaped CIoU/NWD/weight tensors to `[N, 1]` to avoid accidental broadcasting and abnormally large `box_loss`.

Validation after fix:
- `python -m py_compile` passed.
- `pickle.dumps(BboxLossWithNWD(16))` passed.
- Ultralytics patch still reports `yolo_nwd_loss.BboxLossWithNWD`.

Recommended next action:
- Rerun `03_runs/crown_E14_yolo_nwd_loss_optimization/command_full.txt` from a normal terminal in the `dl-cuda13` environment.
- To avoid overwriting the failed intermediate run, prefer:
  `sh 03_runs/crown_E14_yolo_nwd_loss_optimization/command_retry_picklefix.txt`.
- After training, compare detection metrics against E04 baseline and then feed the new checkpoint into the E13 final pipeline.

Training result:
- Full GPU training with `command_full.txt` completed successfully.
- Best checkpoint: `03_runs/crown_E14_yolo_nwd_loss_optimization/train_ciou_nwd/weights/best.pt`.
- Prediction output: `04_predictions/E14_A_yolo_ciou_nwd_train_yolo/`.
- YOLO test metrics: Precision=0.680898, Recall=0.755572, mAP50=0.756497, mAP50-95=0.478964.
- Compared with E04 baseline: Recall improved by +0.051231, mAP50-95 improved by +0.002066, but Precision decreased by -0.061658.
- Class-agnostic box matching at conf=0.20: Recall improved from 0.838555 to 0.878090, but Precision decreased from 0.828848 to 0.763334 and FP increased by 990.

Status: E14_A finished. E14_B downstream YOLO+SAM2 validation is pending.
