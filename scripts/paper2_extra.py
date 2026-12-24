"""Paper 2: error counts by condition, ideal selection, and the two additional figures (errors and sensitivity)."""

import numpy as np
from matplotlib.patches import Rectangle

from common import BLUE, BOX, CENTRE, CONF, FIGURES, GREEN, MISSED, ORANGE, THETA, f1, load_image, plt, read, views

OUT = FIGURES / "paper2"
RED = "#ff4d4d"
MERGE = 25  # two detections closer than this are the same object
ir, rgb = views()
dark = rgb.bright.values < THETA
condition = ir.scenario.values


def offsets(detections, images):
    """Per image: confidence and centre offset to the corrected annotation."""
    groups = {k: v for k, v in detections.groupby(["modality", "image"])}
    out = []
    for r in images.itertuples():
        v = groups.get((r.modality, r.image))
        if v is None:
            out.append(np.zeros((0, 3)))
            continue
        x = (v.x1 + v.x2 - r.cgx1 - r.cgx2).values / 2
        y = (v.y1 + v.y2 - r.cgy1 - r.cgy2).values / 2
        out.append(np.c_[v.conf.values, x, y])
    return out


def fuse(a, b):
    """Probabilistic late fusion of two views (same procedure as part 9 of the notebook)."""
    z = np.r_[a, b]
    source = np.r_[np.zeros(len(a)), np.ones(len(b))]
    used, out = np.zeros(len(z), bool), []
    for j in np.argsort(-z[:, 0]):
        if used[j]:
            continue
        near = (np.hypot(z[:, 1] - z[j, 1], z[:, 2] - z[j, 2]) < MERGE) & ~used
        used |= near
        other = near & (source != source[j])
        c = z[j, 0]
        if other.any():
            c = 1 - (1 - c) * (1 - z[other, 0].max())
        out.append((c, z[j, 1], z[j, 2]))
    return np.array(out).reshape(-1, 3)


def count(offs, confidence=CONF, tolerance=CENTRE):
    rows = []
    for x in offs:
        x = x[x[:, 0] >= confidence]
        hit = int(len(x) > 0 and np.hypot(x[:, 1], x[:, 2]).min() <= tolerance)
        rows.append((hit, len(x) - hit, 1 - hit))
    return np.array(rows)


STYLE = {"Infrared": (ORANGE, ":"), "Visible": (GREEN, "-."), "Fusion": ("#666666", "--"), "Rule": (BLUE, "-")}
confidences, tolerances = np.arange(0.1, 0.701, 0.025), np.arange(4, 26, 1)
fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.62), sharey=True)
for name, file in (("YOLO11n", "detections"), ("YOLOv8n", "detections_v8_source")):
    d = read(file)
    a, b = offsets(d, ir), offsets(d, rgb)
    strategies = {
        "Infrared": a,
        "Visible": b,
        "Fusion": [fuse(x, y) for x, y in zip(a, b)],
        "Rule": [x if u else y for x, y, u in zip(a, b, dark)],
    }
    counts = {k: count(v) for k, v in strategies.items()}
    print(f"\n{name}: correct detections / false alarms by condition")
    for s in ("day", "night", "adverse"):
        print("  ", s, {k: tuple(int(t) for t in c[condition == s].sum(0)[:2]) for k, c in counts.items()})
    print("   all", {k: tuple(int(t) for t in c.sum(0)) for k, c in counts.items()})
    A, B = counts["Infrared"], counts["Visible"]
    better = (A[:, 0] > B[:, 0]) | ((A[:, 0] == B[:, 0]) & (A[:, 1] < B[:, 1]))
    print("   ideal selection of the better view:", round(f1(np.where(better[:, None], A, B).sum(0)), 4))
    print("   rule:", round(f1(counts["Rule"].sum(0)), 4), " single views:", round(f1(A.sum(0)), 4), round(f1(B.sum(0)), 4))
    for k, v in strategies.items():
        by_conf = [f1(count(v, confidence=t).sum(0)) for t in confidences]
        by_tol = [f1(count(v, tolerance=t).sum(0)) for t in tolerances]
        j = int(np.argmax(by_conf))
        print(f"   {k:9s} best F1 {by_conf[j]:.3f} at confidence {confidences[j]:.3f};",
              "tolerance 6, 12, 25:", [round(by_tol[int(t) - 4], 3) for t in (6, 12, 25)])
        if name == "YOLO11n":
            axes[0].plot(confidences, by_conf, STYLE[k][1], color=STYLE[k][0], lw=1.5, label=k)
            axes[1].plot(tolerances, by_tol, STYLE[k][1], color=STYLE[k][0], lw=1.5)
for ax, x, label in zip(axes, (CONF, CENTRE), ("Confidence threshold", "Centre tolerance (pixels)")):
    ax.axvline(x, color="#999999", lw=0.6, zorder=0)
    ax.set_xlabel(label, fontsize=7.5, labelpad=2)
    ax.grid(axis="y", color="#e6e6e6", lw=0.5)
    ax.tick_params(length=0, labelsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("F1 (YOLO11n)", fontsize=7.5)
axes[0].set_ylim(0.5, 0.82)
fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, fontsize=7,
           handlelength=1.9, columnspacing=1, handletextpad=0.4, borderaxespad=0.1)
fig.subplots_adjust(0.125, 0.2, 0.99, 0.88, 0.08)
fig.savefig(OUT / "fig_sensitivity.pdf")

# image, title, view on whose false alarm the crop is centred (None: centred on the drone)
EXAMPLES = [
    ("night_12719", "Street lamp", "RGB"),
    ("night_7365", "Lit windows", "RGB"),
    ("day_12401", "Roof edge", "IR"),
    ("day_9822", "Parked car", "IR"),
    ("day_12500", "Warm wall", None),
    ("night_7337", "Foliage", None),
    ("day_9771", "White car", None),
    ("adverse_12332", "Rain", None),
]
d = read("detections")
groups = {k: v for k, v in d[d.conf >= CONF].groupby(["modality", "image"])}
boxes = {"IR": ir.set_index("image"), "RGB": rgb.set_index("image")}
size = 104
fig, axes = plt.subplots(2, 8, figsize=(7.16, 2.05))
for j, (image, title, false_view) in enumerate(EXAMPLES):
    image += ".jpg"
    g = boxes["RGB"].loc[image]
    selected = "IR" if g.bright < THETA else "RGB"
    distance = {}
    for m in ("IR", "RGB"):
        v, t = groups.get((m, image)), boxes[m].loc[image]
        distance[m] = None if v is None else np.hypot(
            (v.x1 + v.x2 - t.cgx1 - t.cgx2) / 2, (v.y1 + v.y2 - t.cgy1 - t.cgy2) / 2).values
    cx, cy = (g.gx1 + g.gx2) / 2, (g.gy1 + g.gy2) / 2
    if false_view:
        v = groups[(false_view, image)]
        v = v[distance[false_view] > 50].sort_values("conf").iloc[-1]
        cx, cy = (v.x1 + v.x2) / 2, (v.y1 + v.y2) / 2
    X, Y = int(np.clip(cx - size / 2, 36, 603 - size)), int(np.clip(cy - size / 2, 0, 640 - size))
    for r, m in enumerate(("RGB", "IR")):
        ax, t = axes[r, j], boxes[m].loc[image]
        ax.imshow(load_image(m, image)[Y : Y + size, X : X + size], interpolation="bicubic")
        ax.set(xticks=[], yticks=[], xlim=(-0.5, size - 0.5), ylim=(size - 0.5, -0.5))
        v, dist = groups.get((m, image)), distance[m]
        if v is not None:
            for z, q in zip(v.itertuples(), dist):
                ax.add_patch(Rectangle((z.x1 - X, z.y1 - Y), z.x2 - z.x1, z.y2 - z.y1, fill=False, lw=1.1,
                                       ec=BOX if q <= CENTRE else RED))
        if dist is None or dist.min() > CENTRE:
            ax.add_patch(Rectangle((t.cgx1 - X, t.cgy1 - Y), t.cgx2 - t.cgx1, t.cgy2 - t.cgy1, fill=False,
                                   ec=MISSED, lw=1, ls=(0, (3, 2))))
        for s in ax.spines.values():
            s.set_color(BLUE if m == selected else "#bbbbbb")
            s.set_linewidth(2.2 if m == selected else 0.5)
    axes[0, j].set_title(f"({chr(97 + j)}) {title}", fontsize=7.5, pad=3)
axes[0, 0].set_ylabel("Visible", fontsize=7.5, labelpad=3)
axes[1, 0].set_ylabel("Infrared", fontsize=7.5, labelpad=3)
fig.subplots_adjust(0.025, 0.012, 0.996, 0.91, 0.05, 0.05)
fig.savefig(OUT / "fig_errors.pdf", dpi=300)
