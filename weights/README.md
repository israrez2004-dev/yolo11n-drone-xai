# Detector

`yolo11n_drone.pt`: YOLO11n, one class (drone), 640 × 640 input. It was trained on the visible images of [pathikg/drone-detection-dataset](https://huggingface.co/datasets/pathikg/drone-detection-dataset) (54,071 images) and reaches a mAP50 of 0.993 on its own validation images. It never saw the images in `data/`.

```python
from ultralytics import YOLO
YOLO("weights/yolo11n_drone.pt").predict("data/IR/images/night_12860.jpg", conf=0.25)
```

Licence: AGPL-3.0, because it was trained with Ultralytics. The YOLOv8n and fine-tuned models are not included; the notebook trains them again (parts 5, 10 and 11), and their detections are stored in `results/`.
