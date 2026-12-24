# Data

Public part of **"Drone datasets"**, Jiayue Li, IEEE DataPort, 2025, [doi:10.21227/qwct-p555](https://doi.org/10.21227/qwct-p555), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The images show small drones filmed by day, at night, and with synthetic rain, snow and fog. According to the dataset page, the labels were drawn on the infrared images, then transferred to the visible images.

```
data/
  IR/   images/  1,200 JPG, 960 x 1080     labels/  1,200 YOLO files     neg/  180 JPG, 480 x 1080
  RGB/  images/  same names                labels/  same boxes           neg/  same names
```

- File names give the condition: `day_*`, `night_*`, `adverse_*` (400 pairs each).
- Labels: `class x_centre y_centre width height`, relative to the image size, with one drone per image (class 0).

**Differences from the original archive:** files are organized by modality, and the `neg/` folders were added. They contain half-width images without drone, which appear to be crops of the original images, not real negative scenes. The labels in `labels/` are not corrected for the shift between the two views. The corrected boxes are in `../results/positives_corrected.csv`.

To reuse the images, cite the dataset above and mention its licence.
