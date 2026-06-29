"""
Experiment: E05_B_yolo_raw_box_sam2
Purpose: Test whether YOLO predicted boxes can guide SAM2 crown segmentation.
Dataset: benchmark_v1
Compared with: E01_A_full_image_sam2 and E05_C_yolo_expand15_box_sam2
Main variable: YOLO raw predicted boxes as SAM2 prompts
"""

experiment_id = "E05_B_yolo_raw_box_sam2"
bbox_dir = "04_predictions/E04_yolo_detection_baseline/bboxes"
box_strategy = "yolo_raw_box"
model_name = "sam2"
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
