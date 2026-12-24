# Results

Coordinates are in pixels of the 640 × 640 network input (`x1, y1, x2, y2`). Images are resized to 569 × 640 and centred, so the content starts at x = 35. Confidences below 0.05 are not stored; the F1 scores use 0.25.

## Used by both papers

| File | Content |
|---|---|
| `images.csv` | One row per image and modality: condition (`scenario`), frame number (`num`), brightness of the central area (`bright`), original box (`gx1`…`gy2`) |
| `positives_corrected.csv` | Same for the annotated images, with the run, the recording (`rec`), the block of 25 frame numbers (`blk`) and the shift-corrected box (`cgx1`…`cgy2`) |
| `detections.csv` | Detections of YOLO11n |
| `annotation_shift.csv`, `annotation_shift_*.png` | Median shift between detections and labels, per run and modality |

## Paper 1: explanations

| File | Content |
|---|---|
| `xai_maps.csv` | Scores of every map. `case`: TP correct, FP false alarm. `point_v4`: pointing game. `hit_grid`: best cell of a common 16 × 16 grid. `energy`: share of the map in the box. `drop5`, `dropA`: score drop after deleting 5% of the image or the box area. `*_ref`: same area deleted elsewhere. `rho_masks`: rank correlation between two sets of masks. `ms`: time |
| `xai_summary.csv`, `xai_by_case.csv`, `xai_by_size.csv`, `xai_differences.csv` | Means and paired intervals |
| `random_weights.csv` | Hit rate when the weights of the head, or of the whole network, are random and the target box is kept |
| `saliency_examples.npz` | Maps shown in the figures |

Method names: `Model-free blob` is the *box prior* of the paper, `D-RISE modified, 200` is the *block-mask* variant, and `ODAM` is *ODAM-style*.

## Paper 2: modality selection

| File | Content |
|---|---|
| `p2_fusion.csv`, `p2_fusion_ci.csv` | Single modality, late fusion and brightness rule, with 95% intervals of the differences |
| `p2_threshold.csv` | F1 of the rule for several thresholds |
| `detections_v8_source.csv`, `p2_v8_source*.csv` | YOLOv8n trained on the source data: detections, scores, intervals, scores by recording, validation mAP |
| `detections_yolov8n.csv` | YOLOv8n trained on 200 target images per modality |
| `p2_ft_detections.csv`, `p2_ft_seeds.csv`, `p2_ft_seeds_ci.csv` | Fine-tuned YOLO11n: detections and scores for three seeds |
| `finetuning.csv`, `finetuning_summary.csv` | First fine-tuning run, one seed |
| `selection.csv`, `selection_ci.csv` | Selection results for several matching criteria |
| `time.csv` | Time per pair on a Tesla T4, from image preparation to non-maximum suppression |

`first_study/` contains the results of an earlier version of the project.
