# Data sources and leakage analysis

- **Training source** (best.pt): Patching Drone Detection dataset (Hugging Face), RGB

- **Evaluation source**: IEEE DataPort dual-spectrum drone dataset
- IR/RGB stem alignment: True
- Identical labels: 1200/1200
- IR: 1200 positive, 180 negative
- RGB: 1200 positive, 180 negative

The two sources are distinct, so the risk of train/test overlap is considered low.
This was **not** verified by image hashing, because the training images are not part of this study.
