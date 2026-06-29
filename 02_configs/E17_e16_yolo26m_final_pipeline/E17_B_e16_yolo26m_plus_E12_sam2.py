"""
Experiment: E17_B_e16_yolo26m_plus_E12_sam2
Purpose: Test whether E12 small-tree recall strategy remains useful with the stronger E16_B detector.
Dataset: benchmark_v1 images with yolo_detection_v2_single_class trained detector.
Compared with: E17_A and E13_C.
Main variable: apply E12 small-box keep strategy to E16_B conf=0.15 candidate boxes.
"""

experiment_id = "E17_B_e16_yolo26m_plus_E12_sam2"
base_detector = "08_weights/checkpoints/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained_best.pt"
yolo_candidate_conf = 0.15
yolo_iou = 0.70
normal_conf = 0.20
small_conf = 0.15
small_box_percentile = 50
sam2_config = "configs/sam2/sam2_hiera_t.yaml"
sam2_checkpoint = "/home/yongjian/treedeeplearning/jiajiang/scripts_jiajiang1/sam2_hiera_tiny.pt"
