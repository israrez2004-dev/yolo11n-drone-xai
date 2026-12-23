# Method

- Detector: YOLO11n, single class drone, imgsz=640, conf=0.25, NMS IoU=0.45, match IoU=0.30.
- Pyramid branch selection: winning anchor from argmax(IoU * confidence).
- ODAM-style: element-wise activation * gradient sum on the selected branch.
- Grad-CAM: spatially averaged gradients weighted activation sum.
- Modified D-RISE: 200 random 16x16 masks, score = IoU * confidence, saliency = E[score|visible] - E[score|hidden].
- Fallback: if ReLU(CAM) is empty, absolute CAM is used (flagged).
