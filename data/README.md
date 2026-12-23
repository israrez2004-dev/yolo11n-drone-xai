# Evaluation Dataset

The evaluation dataset archive (`prepared.zip`) is available in the
**Releases → v1.0** section of this repository.

## Contents of `prepared.zip`

- `data/IR/images/`  : 1200 infrared positive images (`.jpg`)
- `data/IR/labels/`  : 1200 YOLO label files (`.txt`)
- `data/IR/neg/`     : 180 infrared negative images (`.jpg`, cropped-suspect)
- `data/RGB/images/` : 1200 RGB positive images (`.jpg`)
- `data/RGB/labels/` : 1200 YOLO label files (`.txt`)
- `data/RGB/neg/`    : 180 RGB negative images (`.jpg`, cropped-suspect)

## How to use in Google Colab

Upload `prepared.zip` to `/content/` or `MyDrive/DroneIR/` and run:

```python
import shutil
shutil.unpack_archive('/content/prepared.zip', '/content')
