"""Paths, plot style and matching functions shared by the scripts."""
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, FIGURES = ROOT / "data", ROOT / "results", ROOT / "figures"
THETA = 0.35  # brightness threshold of the selection rule
CONF = 0.25  # confidence threshold of the detectors
CENTRE = 12  # accepted centre distance, in pixels of the 640x640 input
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
BOX, MISSED = "#ff9a1f", "#00e5c0"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Nimbus Roman", "Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "axes.linewidth": 0.5, "pdf.fonttype": 42, "text.color": "#191919",
    "axes.labelcolor": "#191919", "xtick.color": "#555555", "ytick.color": "#191919",
})


def read(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def load_image(modality, name):
    """RGB image in the 640x640 network frame (letterbox, 960x1080 -> 569x640)."""
    image = cv2.imread(str(DATA / modality / "images" / name))
    if image is None:
        raise FileNotFoundError(DATA / modality / "images" / name)
    canvas = np.zeros((640, 640, 3), np.uint8)
    canvas[:, 35:604] = cv2.resize(image, (569, 640), interpolation=cv2.INTER_AREA)[..., ::-1]
    return canvas


def views():
    """Annotated pairs, sorted by image: infrared rows, visible rows (same order)."""
    p = read("positives_corrected")
    ir, rgb = (p[p.modality == m].sort_values("image").reset_index(drop=True) for m in ("IR", "RGB"))
    assert (ir.image == rgb.image).all()
    return ir, rgb


def match(detections, images):
    """One array per image with, for each detection: confidence, centre criterion, IoU >= 0.3."""
    groups = {k: v for k, v in detections.groupby(["modality", "image"])}
    out = []
    for r in images.itertuples():
        v = groups.get((r.modality, r.image))
        if v is None:
            out.append(np.zeros((0, 3)))
            continue
        b = v[["x1", "y1", "x2", "y2"]].values
        g = np.array([r.cgx1, r.cgy1, r.cgx2, r.cgy2])
        distance = np.hypot((b[:, 0] + b[:, 2] - g[0] - g[2]) / 2, (b[:, 1] + b[:, 3] - g[1] - g[3]) / 2)
        w = np.clip(np.minimum(b[:, 2], g[2]) - np.maximum(b[:, 0], g[0]), 0, None)
        h = np.clip(np.minimum(b[:, 3], g[3]) - np.maximum(b[:, 1], g[1]), 0, None)
        union = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) + (g[2] - g[0]) * (g[3] - g[1]) - w * h
        out.append(np.c_[v.conf.values, distance <= CENTRE, w * h / union >= 0.3])
    return out


def count(matched, column=1):
    """(true positives, false positives, missed) per image. Column 1: centre, column 2: IoU."""
    rows = []
    for x in matched:
        x = x[x[:, 0] >= CONF]
        hit = int(x[:, column].any())
        rows.append((hit, len(x) - hit, 1 - hit))
    return np.array(rows)


def f1(c):
    tp, fp, fn = np.asarray(c)
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def block_mean_interval(values, blocks, rng, draws=3000):
    """95% interval of a mean, resampling blocks of neighbouring frames."""
    groups = [g.values for _, g in pd.Series(np.asarray(values)).groupby(np.asarray(blocks))]
    n = len(groups)
    means = [np.concatenate([groups[j] for j in rng.integers(0, n, n)]).mean() for _ in range(draws)]
    return np.percentile(means, [2.5, 97.5])
