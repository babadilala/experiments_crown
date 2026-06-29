"""
Experiment: E17_C_e16_yolo26m_plus_E12_E11_sam2
Purpose: Validate the final method candidate using E16_B detector plus E12 recall and E11 false-positive filtering.
Dataset: benchmark_v1 images with yolo_detection_v2_single_class trained detector.
Compared with: current best E13_D_best_E10_plus_E11_plus_E12.
Main variable: replace old YOLO detector with E16_B while keeping the final E12 + E11 postprocess chain.
"""

experiment_id = "E17_C_e16_yolo26m_plus_E12_E11_sam2"
base_detector = "08_weights/checkpoints/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained_best.pt"
yolo_candidate_conf = 0.15
yolo_iou = 0.70
normal_conf = 0.20
small_conf = 0.15
small_box_percentile = 50
filter_rules = {
    "min_mask_area": 80,
    "max_mask_area": 25000,
    "min_mask_box_ratio": 0.12,
    "max_mask_box_ratio": 0.98,
    "min_solidity": 0.35,
    "max_aspect_ratio": 4.0,
    "min_yolo_conf": 0.25,
    "conf_area_joint": True,
}
