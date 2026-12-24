"""Paper 2: threshold calibration without held-out brightness, and results on the original (uncorrected) annotations."""

import contextlib
import io

import numpy as np
import pandas as pd

from common import count as count_matches, f1, match, read

with contextlib.redirect_stdout(io.StringIO()):
    from paper2_extra import count, fuse, ir, offsets, rgb

brightness, recording = rgb.bright.values, ir.rec.values
blocks = pd.factorize(ir.blk)[0]
members = [np.where(blocks == b)[0] for b in range(blocks.max() + 1)]
rng = np.random.default_rng(0)
draws = [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(2000)]


def original(images):
    """Same table with the annotations before the shift correction."""
    images = images.copy()
    for c in ("gx1", "gy1", "gx2", "gy2"):
        images["c" + c] = images[c]
    return images


def calibrated(a, b, training_grid):
    """Counts of the rule; the threshold of each recording is tuned on the others."""
    use = np.zeros(len(brightness), bool)
    for r in np.unique(recording):
        train = recording != r
        grid = np.quantile(brightness[train] if training_grid else brightness, np.linspace(0, 1, 41))
        best = max(grid, key=lambda t: f1(np.where((brightness < t)[:, None], a, b)[train].sum(0)))
        use[~train] = brightness[~train] < best
    return np.where(use[:, None], a, b)


def report(title, a, b, others):
    for training_grid in (False, True):
        r = calibrated(a, b, training_grid)
        print(f"{title}, grid from {'training recordings' if training_grid else 'all pairs'}: F1 {f1(r.sum(0)):.3f}")
        for name, x in others.items():
            lo, hi = np.percentile([f1(r[i].sum(0)) - f1(x[i].sum(0)) for i in draws], [2.5, 97.5])
            print(f"   minus {name} ({f1(x.sum(0)):.3f}): {f1(r.sum(0)) - f1(x.sum(0)):+.3f} [{lo:.3f}, {hi:.3f}]")


for detector, file in (("YOLO11n", "detections"), ("YOLOv8n (source data)", "detections_v8_source")):
    d = read(file)
    a, b = offsets(d, ir), offsets(d, rgb)
    fusion = count([fuse(x, y) for x, y in zip(a, b)])
    a, b = count(a), count(b)
    report(f"{detector}, corrected, centre 12 px", a, b, {"infrared": a, "visible": b, "noisy-OR fusion": fusion})
    a, b = count(offsets(d, original(ir))), count(offsets(d, original(rgb)))
    report(f"{detector}, original annotations, centre 12 px", a, b, {"infrared": a, "visible": b})
    a, b = count_matches(match(d, original(ir)), 2), count_matches(match(d, original(rgb)), 2)
    report(f"{detector}, original annotations, IoU 0.3", a, b, {"infrared": a, "visible": b})
