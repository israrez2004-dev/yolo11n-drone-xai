"""Figures of paper 1 (explanations), written to figures/paper1/."""

import numpy as np
from matplotlib.patches import Rectangle

from common import BLUE, BOX, CONF, FIGURES, GREEN, MISSED, ORANGE, load_image, plt, read

OUT = FIGURES / "paper1"
data = np.load(FIGURES.parent / "results" / "saliency_examples.npz")
M = [{k.split("/")[1]: data[k] for k in data.files if k.startswith(f"{i}/")} for i in range(5)]
for m in M:
    m["img"] = m["img"] / 255


def win(m, w=150, h=104):
    x1, y1, x2, y2 = m["box"]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X = int(np.clip(cx - w / 2, 36, 604 - w))
    Y = int(np.clip(cy - h / 2, 0, 640 - h))
    return X, Y, np.s_[Y : Y + h, X : X + w]


def show(a, m, k, box=MISSED, star=False, W=(150, 104)):
    X, Y, s = win(m, *W)
    a.set_xticks([])
    a.set_yticks([])
    if k is None:
        a.imshow(m["img"][s])
    else:
        a.imshow(m["img"][s].mean(-1), cmap="gray", vmin=0, vmax=1)
        a.imshow((m[k] / m[k].max())[s], cmap="inferno", alpha=0.72, vmin=0, vmax=1)
    x1, y1, x2, y2 = m["box"]
    a.add_patch(Rectangle((x1 - X, y1 - Y), x2 - x1, y2 - y1, fill=False, ec=box, lw=0.9))
    if star:
        iy, ix = np.unravel_index(m[k].argmax(), m[k].shape)
        a.plot(
            np.clip(ix - X, 2, W[0] - 3),
            np.clip(iy - Y, 2, W[1] - 3),
            marker="*",
            ms=8,
            color="white",
            mec="black",
            mew=0.6,
        )


# Fig. 2: maps
cols = [
    (None, "Input and box"),
    ("ODAM", "ODAM-style"),
    ("GradCAM", "Grad-CAM"),
    ("mod", "D-RISE, block masks"),
    ("orig", "D-RISE, original"),
    ("blob", "Box prior"),
]
lab = ["(a) RGB, day", "(b) IR, night", "(c) RGB, snow", "(d) RGB, false", "(e) IR, false"]
f, ax = plt.subplots(5, 6, figsize=(7.16, 4.15))
for i, m in enumerate(M):
    for j, (k, t) in enumerate(cols):
        show(ax[i, j], m, k)
        if i == 0:
            ax[i, j].set_title(t, fontsize=8, pad=3)
    ax[i, 0].set_ylabel(lab[i], fontsize=7.5, labelpad=3)
f.subplots_adjust(0.026, 0.004, 0.999, 0.951, 0.03, 0.035)
f.savefig(OUT / "fig_maps.pdf", dpi=260)
# Fig. 1: detection cases
d = read("detections")
d = d[d.conf >= CONF]
p = read("positives_corrected").set_index(["modality", "image"])
C = [
    ("day_12561", "Day, sky"),
    ("day_9820", "Day, trees"),
    ("night_7228", "Night, near"),
    ("night_12860", "Night, far"),
    ("adverse_12612", "Snow"),
    ("adverse_12223", "Fog"),
    ("adverse_12356", "Rain"),
    ("adverse_12209", "Fog, missed"),
    ("adverse_12626", "False alarm"),
]
f, ax = plt.subplots(2, 9, figsize=(7.16, 1.86))
for j, (i, t) in enumerate(C):
    i += ".jpg"
    g = p.loc[("RGB", i)]
    cx, cy = (g.gx1 + g.gx2) / 2, (g.gy1 + g.gy2) / 2
    if t == "False alarm":
        cx, cy = (M[3]["box"][0] + M[3]["box"][2]) / 2, (M[3]["box"][1] + M[3]["box"][3]) / 2
    h = 52
    X, Y = int(np.clip(cx - h, 36, 603 - 2 * h)), int(np.clip(cy - h, 0, 640 - 2 * h))
    for r, mod in enumerate(("RGB", "IR")):
        cv = load_image(mod, i)
        a = ax[r, j]
        a.imshow(cv[Y : Y + 2 * h, X : X + 2 * h], interpolation="bicubic")
        a.set_xticks([])
        a.set_yticks([])
        a.set_xlim(-0.5, 2 * h - 0.5)
        a.set_ylim(2 * h - 0.5, -0.5)
        q = d[(d.modality == mod) & (d.image == i)]
        b = p.loc[(mod, i)]
        hit = False
        for v in q.itertuples():
            dd = np.hypot((v.x1 + v.x2 - b.gx1 - b.gx2) / 2, (v.y1 + v.y2 - b.gy1 - b.gy2) / 2)
            hit |= dd <= 25
            a.add_patch(
                Rectangle(
                    (v.x1 - X, v.y1 - Y),
                    v.x2 - v.x1,
                    v.y2 - v.y1,
                    fill=False,
                    ec=BOX if dd <= 25 else "#ff4d4d",
                    lw=1.1,
                )
            )
        if not hit and t != "False alarm":
            a.add_patch(
                Rectangle(
                    (b.cgx1 - X, b.cgy1 - Y),
                    b.cgx2 - b.cgx1,
                    b.cgy2 - b.cgy1,
                    fill=False,
                    ec=MISSED,
                    lw=1,
                    ls=(0, (3, 2)),
                )
            )
    ax[0, j].set_title(t, fontsize=7.5, pad=3)
ax[0, 0].set_ylabel("Visible", fontsize=7.5, labelpad=3)
ax[1, 0].set_ylabel("Infrared", fontsize=7.5, labelpad=3)
f.subplots_adjust(0.025, 0.006, 0.999, 0.905, 0.035, 0.04)
f.savefig(OUT / "fig_cases.pdf", dpi=300)
# Fig. 4: ties inside a block
f, ax = plt.subplots(1, 3, figsize=(3.45, 0.98))
for a, k, t in zip(ax, (0, 2, 4), ("(a)", "(b)", "(c)")):
    show(a, M[k], "mod", star=True, W=(110, 86))
    a.set_title(f"{t} pointing: {'hit' if M[k]['pointing_block'] else 'miss'}", fontsize=7.5, pad=3)
f.subplots_adjust(0.004, 0.01, 0.996, 0.85, 0.04)
f.savefig(OUT / "fig_tie.pdf", dpi=300)
# Fig. 5: random weights
m = M[0]
w = read("random_weights")
rng = np.random.default_rng(0)
f = plt.figure(figsize=(3.45, 2.95))
gs = f.add_gridspec(
    3,
    3,
    height_ratios=[1, 1, 1.35],
    left=0.115,
    right=0.995,
    top=0.94,
    bottom=0.075,
    wspace=0.04,
    hspace=0.06,
)
for r, (k, n) in enumerate((("ODAM", "ODAM-style"), ("orig", "D-RISE"))):
    for c, (sf, t) in enumerate((("", "Trained"), ("_head", "Head conv."), ("_all", "Network conv."))):
        a = f.add_subplot(gs[r, c])
        show(a, m, k + sf, W=(150, 88))
        if r == 0:
            a.set_title(t, fontsize=7.5, pad=3)
        if c == 0:
            a.set_ylabel(n, fontsize=7.5, labelpad=3)
ax = f.add_subplot(gs[2, :])
pos = ax.get_position()
ax.set_position([pos.x0, pos.y0, pos.width, pos.height * 0.86])
for k, (mm, n, c) in enumerate(
    (
        ("ODAM", "ODAM-style", BLUE),
        ("GradCAM", "Grad-CAM", ORANGE),
        ("D-RISE original", "D-RISE, original", GREEN),
    )
):
    for j, wt in enumerate(("trained", "head", "all")):
        v = (
            w[(w.method == mm) & (w.weights == wt)]
            .groupby(["modality", "case", "image"])
            .hit_grid.mean()
            .values
        )
        z = np.percentile([rng.choice(v, len(v)).mean() for _ in range(3000)], [2.5, 97.5])
        x = j + (k - 1) * 0.27
        ax.bar(x, v.mean(), 0.25, color=c, label=n if j == 0 else None)
        ax.plot([x, x], z, color="#191919", lw=0.7)
        ax.text(x, max(z[1], v.mean()) + 0.04, f"{v.mean():.2f}", ha="center", fontsize=6.5)
ax.axhline(0.011, color="#666666", lw=0.6, ls=(0, (3, 2)))
ax.set_xticks([])
ax.set_ylim(0, 1.22)
ax.set_xlim(-0.5, 2.5)
ax.set_yticks([0, 0.5, 1])
ax.set_ylabel("Grid hit rate", fontsize=7.5, labelpad=1)
ax.tick_params(length=0, labelsize=7)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(
    frameon=False,
    fontsize=6.8,
    loc="upper right",
    bbox_to_anchor=(1.02, 1.1),
    handlelength=1,
    labelspacing=0.2,
)
f.savefig(OUT / "fig_random.pdf", dpi=300)

# Fig. 3: scores of the methods
d = read("xai_maps")
rng = np.random.default_rng(0)
names = [
    ("Model-free blob", "Box prior"),
    ("D-RISE original, 1000", "D-RISE, original"),
    ("ODAM", "ODAM-style"),
    ("D-RISE modified, 200", "D-RISE, block masks"),
    ("GradCAM", "Grad-CAM"),
]
f, ax = plt.subplots(1, 4, figsize=(7.16, 1.75), sharey=True)
for a, (c, t) in zip(
    ax,
    (
        ("point_v4", "(a) Pointing game"),
        ("energy", "(b) Energy in box"),
        ("drop5", "(c) Drop, 5% deleted"),
        ("dropA", "(d) Drop, box area deleted"),
    ),
):
    for q, (D, col, mk) in enumerate((("YOLO11n", BLUE, "o"), ("YOLOv8n", ORANGE, "s"))):
        for y, (n, _) in enumerate(names):
            e = d[(d.detector == D) & (d.method == n)].set_index("blk")[c]
            g = [v.values for _, v in e.groupby(level=0)]
            z = np.percentile(
                [np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))]).mean() for _ in range(1500)],
                [2.5, 97.5],
            )
            yy = y + (-0.16 if q == 0 else 0.16)
            a.plot(z, [yy, yy], color=col, lw=1.1, solid_capstyle="butt")
            a.plot(e.mean(), yy, mk, color=col, ms=4.6, mec="white", mew=0.5, label=D if y == 0 else None)
    a.set_title(t, fontsize=8, pad=3)
    a.set_xlim(-0.05, 1.05)
    a.set_xticks([0, 0.5, 1])
    a.set_xticklabels(["0", "0.5", "1"])
    a.grid(axis="x", color="#e3e3e3", lw=0.5)
    a.set_axisbelow(True)
    a.tick_params(length=0)
    for s in ("top", "right", "left"):
        a.spines[s].set_visible(False)
ax[0].set_yticks(range(5))
ax[0].set_yticklabels([n for _, n in names])
ax[0].invert_yaxis()
h, l = ax[0].get_legend_handles_labels()
f.legend(
    h,
    l,
    loc="lower center",
    ncol=2,
    frameon=False,
    fontsize=8,
    bbox_to_anchor=(0.56, -0.03),
    handletextpad=0.2,
)
f.subplots_adjust(0.155, 0.2, 0.995, 0.9, 0.09)
f.savefig(OUT / "fig_metrics.pdf")
