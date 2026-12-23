# Limitations

1. Cropped-suspect negatives: Negative images have 50% of the positive width (480 vs 960) and 100% of the height (1080), indicating they were cropped from positives. They are flagged cropped-suspect and cannot be considered genuine no-drone images.
2. Modified D-RISE: Uses 200 masks (vs 5000), nearest-neighbour upsampling (vs bilinear), and E[vis] - E[hid] saliency formula.
3. No image-hash verification of train/test overlap.
4. Small XAI sample: 30 items per case per modality.
5. Single model: YOLO11n only.
6. Low RGB performance: mAP50 = 0.054, interpreted as a stress test.
