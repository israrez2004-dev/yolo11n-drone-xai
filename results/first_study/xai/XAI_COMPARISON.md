# Comparison of ODAM-style, Grad-CAM and D-RISE

## Scorecard (TP and FP, IR and RGB together)
| method | drop_vs_random | pointing | energy | null_pct | insertion_auc | deletion_auc | stability_rho | median_ms |
|---|---|---|---|---|---|---|---|---|
| DRISE | 0.187 | 0.150 | 0.028 | 0.000 | 0.726 | 0.001 | 0.728 | 1833.600 |
| GradCAM | 0.070 | 0.367 | 0.054 | 0.000 | 0.032 | 0.109 | 0.301 | 44.300 |
| ODAM | 0.186 | 0.958 | 0.648 | 0.000 | 0.433 | 0.002 | 0.766 | 43.600 |

Higher is better for drop_vs_random, pointing, energy, insertion_auc, stability_rho; lower is better for null_pct, deletion_auc, median_ms.

Best method per criterion:

| criterion | best |
|---|---|
| drop_vs_random | DRISE |
| pointing | ODAM |
| energy | ODAM |
| insertion_auc | DRISE |
| stability_rho | ODAM |
| null_pct | DRISE, GradCAM, ODAM |
| deletion_auc | DRISE |
| median_ms | ODAM |

Criteria won alone: ODAM 4, DRISE 3; ties: 1, out of 8 criteria. The criteria do not have equal importance: for real-time use, weigh speed and faithfulness first.

## Real-time use
The detector alone takes 14.8 ms. One explanation takes: ODAM 44 ms, GradCAM 44 ms, DRISE 1834 ms.

## What the maps show for each case
| case | method | initial_score | abs_drop | pointing | energy | null_pct |
|---|---|---|---|---|---|---|
| FN | DRISE | 0.024 | 0.023 | 0.183 | 0.016 | 1.667 |
| FN | GradCAM | 0.032 | 0.029 | 0.233 | 0.034 | 26.667 |
| FN | ODAM | 0.023 | 0.017 | 0.833 | 0.667 | 0.000 |
| FP | DRISE | 0.504 | 0.503 | 0.083 | 0.022 | 0.000 |
| FP | GradCAM | 0.504 | 0.438 | 0.500 | 0.093 | 0.000 |
| FP | ODAM | 0.504 | 0.504 | 0.950 | 0.596 | 0.000 |
| TN | DRISE | 0.001 | 0.001 | 0.333 | 0.022 | 70.000 |
| TN | GradCAM | 0.006 | 0.006 | 0.000 | 0.017 | 96.667 |
| TN | ODAM | 0.000 | -0.013 | 0.383 | 0.365 | 48.333 |
| TP | DRISE | 0.665 | 0.665 | 0.217 | 0.033 | 0.000 |
| TP | GradCAM | 0.665 | 0.484 | 0.233 | 0.014 | 0.000 |
| TP | ODAM | 0.665 | 0.663 | 0.967 | 0.699 | 0.000 |

Reading guide:
- **TP / FP:** the map explains a detection the model really made. A large `abs_drop` means the highlighted pixels matter for that detection.
- **FN:** there is no detection; the target is the ground-truth box. A map inside that box does **not** show that the model recognised the drone (the initial score is near zero).
- **TN:** the target is an artificial central box on a cropped image; these maps are not interpretable.
- ODAM-style and Grad-CAM take gradients from one anchor, so part of their localization comes from how they are built.

## Parameters
| method | setting | median_ms | null_pct | drop_vs_random | pointing | energy | repeatability |
|---|---|---|---|---|---|---|---|
| DRISE | N=50, grid=16 | 480.445 | 0.000 | 0.167 | 0.100 | 0.014 | 0.117 |
| DRISE | N=100, grid=16 | 925.807 | 0.000 | 0.170 | 0.125 | 0.019 | 0.128 |
| DRISE | N=200, grid=16 | 1839.520 | 0.000 | 0.168 | 0.125 | 0.024 | 0.128 |
| DRISE | N=500, grid=16 | 4613.097 | 0.000 | 0.166 | 0.150 | 0.037 | 0.144 |
| DRISE | N=200, grid=8 | 1836.375 | 0.000 | 0.168 | 0.050 | 0.023 | 0.230 |
| DRISE | N=200, grid=32 | 1842.169 | 0.000 | 0.163 | 0.375 | 0.016 | 0.101 |
| ODAM | P3 | 33.363 | 0.000 | 0.170 | 0.975 | 0.640 | - |
| ODAM | P4 | 31.333 | 87.500 | 0.041 | 1.000 | 0.515 | - |
| ODAM | P5 | 32.211 | 100.000 | - | - | - | - |
| ODAM | auto (winning anchor) | 44.360 | 0.000 | 0.171 | 0.975 | 0.607 | - |
| GradCAM | P3 | 31.038 | 0.000 | 0.077 | 0.325 | 0.034 | - |
| GradCAM | P4 | 33.767 | 87.500 | -0.100 | 0.400 | 0.149 | - |
| GradCAM | P5 | 30.387 | 100.000 | - | - | - | - |
| GradCAM | auto (winning anchor) | 43.547 | 0.000 | 0.064 | 0.350 | 0.051 | - |

Choose the setting with a high `drop_vs_random` and few null maps at an acceptable `median_ms`. This study uses only 20 items per modality, so small differences are not meaningful.

## Scope of these conclusions
- "ODAM-style" and the modified D-RISE are not the original implementations.
- Faithfulness is measured by pixel deletion / insertion only; there is no human evaluation.
- Times depend on the GPU used and on code that was not optimized.
