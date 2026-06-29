"""
Experiment: E16_A_yolo26m_single_class_512_from_scratch
Purpose: Train YOLO26m on region-blocked single-class crown detection data.
Dataset: 01_data/yolo_detection_v2_single_class
Compared with: E04/E14 YOLO training on yolo_detection_v1
Main variable: clean single-class region-blocked split + YOLO26m architecture
Note: Uses yolo26m.yaml because local horizontal-box yolo26m.pt is not available.
"""

experiment_id = "E16_A_yolo26m_single_class_512_from_scratch"
dataset_yaml = "01_data/yolo_detection_v2_single_class/dataset.yaml"
model = "yolo26m.yaml"
epochs = 100
imgsz = 512
batch = 4
device = 0
workers = 4
conf = 0.20
iou = 0.70
project = "03_runs/crown_E16_yolo26m_single_class_training"
train_name = "E16_A_yolo26m_single_class_512_from_scratch"
prediction_dir = "04_predictions/E16_yolo26m_single_class_training/E16_A_yolo26m_single_class_512_from_scratch"
