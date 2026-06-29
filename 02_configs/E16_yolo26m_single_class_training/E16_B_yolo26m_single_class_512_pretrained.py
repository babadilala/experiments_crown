"""
Experiment: E16_B_yolo26m_single_class_512_pretrained
Purpose: Fine-tune pretrained horizontal-box YOLO26m on v2 single-class data.
Dataset: 01_data/yolo_detection_v2_single_class
Compared with: E16_A from-scratch and prior YOLO26n/NWD experiments
Main variable: pretrained YOLO26m horizontal-box checkpoint
Note: Requires 08_weights/pretrained/yolo/yolo26m.pt. Do not use yolo26m-obb.pt
      with horizontal bbox labels.
"""

experiment_id = "E16_B_yolo26m_single_class_512_pretrained"
dataset_yaml = "01_data/yolo_detection_v2_single_class/dataset.yaml"
model = "08_weights/pretrained/yolo/yolo26m.pt"
epochs = 100
imgsz = 512
batch = 4
device = 0
workers = 4
conf = 0.20
iou = 0.70
project = "03_runs/crown_E16_yolo26m_single_class_training"
train_name = "E16_B_yolo26m_single_class_512_pretrained"
prediction_dir = "04_predictions/E16_yolo26m_single_class_training/E16_B_yolo26m_single_class_512_pretrained"
