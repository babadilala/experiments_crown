"""
Experiment: E17_A_e16_yolo26m_conf020_sam2
Purpose: Validate E16_B single-class YOLO26m boxes in the YOLO + SAM2 main pipeline.
Dataset: benchmark_v1 images with yolo_detection_v2_single_class trained detector.
Compared with: E13_D_best_E10_plus_E11_plus_E12 and E10_B/E13_A.
Main variable: upstream YOLO detector is changed to E16_B; no E11/E12 postprocess.
"""

experiment_id = "E17_A_e16_yolo26m_conf020_sam2"
base_detector = "08_weights/checkpoints/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained_best.pt"
yolo_conf = 0.20
yolo_iou = 0.70
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
