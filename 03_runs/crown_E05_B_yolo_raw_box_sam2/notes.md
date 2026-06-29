# E05_B YOLO Raw Box + SAM2

Purpose: evaluate SAM2 instance segmentation when prompted by YOLO predicted raw boxes.

Unique variable: YOLO raw detection boxes.

Status: finished.

Main result: IoU=0.801084, Dice=0.887530, Precision=0.885705, Recall=0.801221, F1=0.841347, truncation_errors=678.

Conclusion: YOLO raw boxes substantially improve over full-image SAM2 and are the current best YOLO-box prompt variant.
