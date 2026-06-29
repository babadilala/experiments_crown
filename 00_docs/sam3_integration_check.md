# SAM3 Integration Check

Date: 2026-05-25

## Local Files Found

- SAM3 source: `/home/yongjian/treedeeplearning/jiajiang/数据标注外包/夹江桉树林正射202306_Clip2_tiles_512_jpg---OK/sam3_official_source/sam3-main`
- SAM3 checkpoint: `/home/yongjian/treedeeplearning/jiajiang/数据标注外包/夹江桉树林正射202306_Clip2_tiles_512_jpg---OK/sam3_modelscope_weights/sam3.pt`
- Previous one-image comparison script: `/home/yongjian/treedeeplearning/jiajiang/数据标注外包/夹江桉树林正射202306_Clip2_tiles_512_jpg---OK/sam3_eucalyptus_compare.py`

## Environment Check

- `import sam3` is not available by default in `dl-cuda13`.
- Import succeeds when `PYTHONPATH` includes the local SAM3 source directory.

## Existing External Trial

The external note reports one 512 image trial using text prompts including `tree crown`, `tree`, `canopy`, `eucalyptus tree crown`, `eucalyptus tree`, and `Eucalyptus`.

Reported pixel-level result for that one external image:

- IoU: 0.6339
- Precision: 0.8991
- Recall: 0.6825
- F1: 0.7759

## experiments_crown Status

Created planned experiment entry:

- Config: `02_configs/E07_sam3/E07_A_yolo_raw_box_sam3.py`
- Run notes: `03_runs/crown_E07_A_yolo_raw_box_sam3/notes.md`
- Prediction placeholder: `04_predictions/E07_A_yolo_raw_box_sam3/`
- Metrics placeholder: `05_metrics/E07_sam3/`
- Visualization placeholder: `06_visualizations/E07_sam3/`

## Next Action

Implement `10_scripts/inference/run_sam3_text_prompts.py` so SAM3 outputs benchmark-compatible instance masks/polygons. Start with 5 to 10 images and prompts `tree crown`, `eucalyptus crown`, and `eucalyptus tree crown`, then decide whether full-image text prompt or YOLO-box crop prompt is more stable.
