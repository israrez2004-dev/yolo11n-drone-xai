# XAI Study of a YOLO11n Drone Detector on IR and RGB Images

**Authors:** Rezazgui Isra, Ben Ameur Amira  
**Date:** December 2026  
**Model:** YOLO11n (Ultralytics)  
**Evaluation data:** IEEE DataPort dual-spectrum drone dataset (1380 images/modality: 1200 positive, 180 negative)  
**XAI methods:** ODAM-style, Grad-CAM, modified D-RISE

---

## Objective
Compare three heatmap-based XAI methods for a YOLO11n drone detector and determine which one can be trusted in a real-time system. Both IR and RGB modalities are evaluated on TP, FP, FN, and TN cases.

## Repository Structure
- notebooks/XAI_Study_V4_FINAL.ipynb : Main reproducible study (Google Colab ready).
- results/audit/ : Data audit outputs (cropping check, leakage check).
- results/detection/ : TP/FP/FN/TN counts, FP split, mAP metrics.
- results/xai/ : XAI metrics (energy, pointing game, deletion, curves).
- results/figures/ : Qualitative prediction vs ground-truth montages.
- docs/ : Method details and limitations.
- configs/ : Configuration file.

## Data & Model Availability
- **Model weights (best.pt):** Available in the GitHub **Releases** section (v1.0).
- **Raw images:** Not redistributed due to the IEEE DataPort license.
- **Important limitation:** Negative images are cropped-suspect (50% width of positives). See docs/LIMITATIONS.md.

## Quick Start
1. Download best.pt from Releases.
2. Open notebooks/XAI_Study_V4_FINAL.ipynb in Google Colab (T4 GPU).
3. Run all cells. Results are saved to results_V4_FINAL/.

## Citation
@misc{rezazgui2026xai,
  title  = {XAI Study of a YOLO11n Drone Detector on IR and RGB Images},
  author = {Rezazgui, Isra and Ben Ameur, Amira},
  year   = {2026}
}
