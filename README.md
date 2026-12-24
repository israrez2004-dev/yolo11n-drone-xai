# Small-drone detection in infrared and visible images: explanations and modality selection

Images, detector, code and results of two companion papers on a YOLO11n drone detector trained on visible images only and applied, without retraining, to paired infrared and visible images.

| | Paper 1: explanations | Paper 2: modality selection |
|---|---|---|
| **Title** | *Explainable AI for Tiny-Drone Detection: Good Localization Is Not Faithfulness* | *One Pass per Pair: Brightness-Based Infrared–Visible Selection for Drone Detection Under Domain Shift* |
| **Question** | Do the usual scores show that a saliency map explains the detector? | How far can one go by choosing one view per pair, with no training on the new site? |
| **Main result** | A Gaussian drawn on the predicted box, which ignores the network, is perfect at the pointing game (1.00). | Choosing the view from the image brightness gives F1 = 0.779, against 0.733 for late fusion, in about half the time. |

**Authors:** Isra Rezazgui, Amira Ben Ameur, Nour El Houda Ben Chaabene, Laid Kahloul, Imane Youkana, Karim Djouani. Manuscripts prepared for ICICDC 2027.

## Contents

| Folder | Content |
|---|---|
| `data/` | 1,200 infrared–visible pairs with YOLO labels, and 180 cropped images without drone per modality ([details and licence](data/README.md)) |
| `weights/` | YOLO11n detector ([details and licence](weights/README.md)) |
| `notebooks/02_experiments.ipynb` | All experiments of both papers |
| `notebooks/01_first_study.ipynb` | Earlier study, kept for the record with its original Google Drive paths |
| `results/` | Detections, scores and intervals ([description of each file](results/README.md)) |
| `scripts/` | Tables and figures of the papers, computed from `results/` |
| `figures/` | Figures of the papers (PDF) |

## Reproduce the tables and figures (no GPU, a few minutes)

```bash
git clone https://github.com/israrez2004-dev/yolo11n-drone-xai
cd yolo11n-drone-xai
pip install -r requirements.txt
python scripts/check_repository.py
python scripts/paper1_tables.py
python scripts/paper2_tables.py
python scripts/paper1_figures.py
python scripts/paper2_figures.py
python scripts/paper2_extra.py
python scripts/paper2_checks.py
```

| Element | Script | Files used |
|---|---|---|
| Paper 1, Tables II–IV | `paper1_tables.py` | `xai_maps.csv` |
| Paper 1, Figs. 1–5 | `paper1_figures.py` | `detections.csv`, `xai_maps.csv`, `random_weights.csv`, `saliency_examples.npz` |
| Paper 2, Tables III, IV, V and VII | `paper2_tables.py` | `detections*.csv`, `p2_*.csv`, `time.csv` |
| Paper 2, Figs. 1, 3, 4 | `paper2_figures.py` | `annotation_shift.csv`, `detections*.csv` |
| Paper 2, Table VI and Figs. 5, 6 | `paper2_extra.py` | `detections.csv`, `detections_v8_source.csv` |
| Paper 2, calibration and original-annotation checks | `paper2_checks.py` | `detections.csv`, `detections_v8_source.csv` |

Table I of each paper summarizes the literature, Table II of paper 2 lists the parameters, and Fig. 2 of paper 2 is a diagram drawn in LaTeX. Intervals come from random resampling, so their last digit can change.

## Run the experiments again (GPU)

Open `notebooks/02_experiments.ipynb` in Google Colab with a T4 GPU and select *Run all*, or run it from a local clone. New results are written to `runs/`; the published files are never modified. Set `REUSE_RESULTS = True` in the first code cell to start from the published CSV files. Part 11 downloads the source dataset from Hugging Face. `python scripts/make_saliency_maps.py` recomputes the maps shown in paper 1. Training and timing results vary slightly between machines.

## Limits to keep in mind

- The pairs seem to come from about four recordings, and the night images are clearly darker than the others. Neighbouring frames are similar, so intervals resample blocks of 25 frame numbers.
- Fog, rain and snow are simulated.
- The boxes are shared by the two views although these are shifted by 6 to 14 pixels in the 640 × 640 input. `positives_corrected.csv` contains the corrected boxes.
- The images without drone appear to be crops of the other images, not real negative scenes. They are not used in the results of the two papers.
- With YOLOv8n, the gain of the brightness rule over infrared alone is not significant in F1. With an IoU criterion of 0.3, the rule is not better than fine-tuned infrared models.

## Licences

| Part | Licence |
|---|---|
| Code, results, figures | MIT ([LICENSE](LICENSE)) |
| Images and labels in `data/` | CC BY 4.0, Jiayue Li, [doi:10.21227/qwct-p555](https://doi.org/10.21227/qwct-p555). Figures showing these images carry the same attribution. |
| `weights/yolo11n_drone.pt` | AGPL-3.0, trained with [Ultralytics](https://github.com/ultralytics/ultralytics), which the notebooks also use |

## Citation

See [CITATION.cff](CITATION.cff). Please also cite the dataset:

> J. Li, "Drone datasets," IEEE DataPort, 2025, doi: 10.21227/qwct-p555.
