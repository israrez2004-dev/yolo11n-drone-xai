"""Figures of paper 2 (selection), written to figures/paper2/. The diagram of Fig. 2 is drawn in LaTeX."""

import numpy as np
from matplotlib.patches import Rectangle

from common import BLUE, BOX, CONF, FIGURES, GREEN, MISSED, ORANGE, load_image, plt, read

OUT = FIGURES / "paper2"
d = read("detections")
d = d[d.conf >= CONF]
p = read("positives_corrected")
P = p.set_index(["modality", "image"])
K = {k: v for k, v in d.groupby(["modality", "image"])}


def st(m, i):
    g = P.loc[(m, i)]
    v = K.get((m, i))
    if v is None:
        return 0
    return int(
        (np.hypot((v.x1 + v.x2 - g.cgx1 - g.cgx2) / 2, (v.y1 + v.y2 - g.cgy1 - g.cgy2) / 2) <= 12).any()
    )


q = p[p.modality == "RGB"].copy()
q["ir"] = [st("IR", i) for i in q.image]
q["vis"] = [st("RGB", i) for i in q.image]
q["sel"] = np.where(q.bright < 0.35, "IR", "RGB")
q["ok"] = np.where(q.sel == "IR", q.ir, q.vis)
bad = q[(q.ok == 0) & ((q.ir + q.vis) > 0)]
print("wrong choices", bad.groupby(["scenario"]).size().to_dict(), "total", len(bad))
ex = [
    ("day_12546", "Day"),
    ("day_9837", "Day, trees"),
    ("night_7258", "Night, near"),
    ("night_12763", "Night, far"),
    ("night_12846", "Night, roof"),
    ("adverse_12301", "Rain"),
    ("adverse_12213", "Fog"),
    (bad[bad.scenario == "adverse"].image.iloc[0][:-4], "Wrong choice"),
]
# Fig. 3: examples
f, ax = plt.subplots(2, 8, figsize=(7.16, 2.05))
for j, (i, t) in enumerate(ex):
    i += ".jpg"
    g = P.loc[("RGB", i)]
    cx, cy = (g.gx1 + g.gx2) / 2, (g.gy1 + g.gy2) / 2
    h = 52
    X, Y = int(np.clip(cx - h, 36, 603 - 2 * h)), int(np.clip(cy - h, 0, 640 - 2 * h))
    sel = "IR" if g.bright < 0.35 else "RGB"
    for r, m in enumerate(("RGB", "IR")):
        a = ax[r, j]
        a.imshow(load_image(m, i)[Y : Y + 2 * h, X : X + 2 * h], interpolation="bicubic")
        a.set_xticks([])
        a.set_yticks([])
        a.set_xlim(-0.5, 2 * h - 0.5)
        a.set_ylim(2 * h - 0.5, -0.5)
        b = P.loc[(m, i)]
        v = K.get((m, i))
        if v is not None:
            for z in v.itertuples():
                a.add_patch(
                    Rectangle((z.x1 - X, z.y1 - Y), z.x2 - z.x1, z.y2 - z.y1, fill=False, ec=BOX, lw=1.1)
                )
        if not st(m, i):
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
        for s in a.spines.values():
            s.set_color(BLUE if m == sel else "#bbbbbb")
            s.set_linewidth(2.2 if m == sel else 0.5)
    ax[0, j].set_title(f"{t}\n$\\beta$ = {g.bright:.2f}", fontsize=7.5, pad=3)
ax[0, 0].set_ylabel("Visible", fontsize=7.5, labelpad=3)
ax[1, 0].set_ylabel("Infrared", fontsize=7.5, labelpad=3)
f.subplots_adjust(0.025, 0.012, 0.996, 0.865, 0.05, 0.05)
f.savefig(OUT / "fig_examples.pdf", dpi=300)
# Fig. 1: annotation shift
s = read("annotation_shift")
runs = [
    ("night0", "Night A"),
    ("day0", "Day A"),
    ("day1", "Day B"),
    ("adverse0", "Adverse A"),
    ("day2", "Day C"),
    ("adverse1", "Adverse B"),
    ("night1", "Night B"),
]
f = plt.figure(figsize=(3.45, 1.95))
a = f.add_axes([0.2, 0.17, 0.44, 0.71])
for y, (r, n) in enumerate(runs):
    u = s[(s.run == r)].set_index("modality").dx
    a.plot([u["IR"], u["RGB"]], [y, y], color="#cccccc", lw=1)
    a.plot(u["IR"], y, "s", color=ORANGE, ms=4.8, mec="white", mew=0.5, label="Infrared" if y == 0 else None)
    a.plot(u["RGB"], y, "o", color=BLUE, ms=5, mec="white", mew=0.5, label="Visible" if y == 0 else None)
a.axvline(0, color="#555555", lw=0.6)
a.set_yticks(range(7))
a.set_yticklabels([n for _, n in runs], fontsize=7)
a.invert_yaxis()
a.set_xlabel("Horizontal shift (pixels)", fontsize=7.5, labelpad=1)
a.tick_params(length=0, labelsize=7)
a.set_xlim(-12, 17)
for z in ("top", "right", "left"):
    a.spines[z].set_visible(False)
a.legend(
    frameon=False,
    fontsize=6.8,
    ncol=2,
    loc="lower center",
    bbox_to_anchor=(0.45, 0.98),
    handletextpad=0.1,
    columnspacing=0.8,
)
for k, (m, i, t) in enumerate(
    (("RGB", "day_9820.jpg", "Visible, Day A"), ("IR", "day_12546.jpg", "Infrared, Day C"))
):
    a = f.add_axes([0.675, 0.515 - 0.485 * k, 0.32, 0.41])
    g = P.loc[(m, i)]
    X, Y = int((g.gx1 + g.gx2) / 2 - 34), int((g.gy1 + g.gy2) / 2 - 23)
    a.imshow(load_image(m, i)[Y : Y + 46, X : X + 68], interpolation="bicubic")
    a.set_xticks([])
    a.set_yticks([])
    a.add_patch(
        Rectangle(
            (g.gx1 - X, g.gy1 - Y), g.gx2 - g.gx1, g.gy2 - g.gy1, fill=False, ec=BOX, lw=1.1, ls=(0, (3, 2))
        )
    )
    a.add_patch(
        Rectangle((g.cgx1 - X, g.cgy1 - Y), g.cgx2 - g.cgx1, g.cgy2 - g.cgy1, fill=False, ec=MISSED, lw=1.1)
    )
    a.set_title(t, fontsize=6.8, pad=2)
f.savefig(OUT / "fig_shift.pdf", dpi=300)


# Fig. 4: threshold
def off(D):
    K2 = {k: v for k, v in D.groupby(["modality", "image"])}
    o = {}
    for m in ("IR", "RGB"):
        L = []
        for r in p[p.modality == m].sort_values("image").itertuples():
            v = K2.get((m, r.image))
            h = (
                0
                if v is None
                else int(
                    (
                        np.hypot((v.x1 + v.x2 - r.cgx1 - r.cgx2) / 2, (v.y1 + v.y2 - r.cgy1 - r.cgy2) / 2)
                        <= 12
                    ).any()
                )
            )
            n = 0 if v is None else len(v)
            L.append((h, n - h, 1 - h))
        o[m] = np.array(L)
    return o


w = p[p.modality == "RGB"].sort_values("image")
br = w.bright.values
ff = lambda a: 2 * a[0] / (2 * a[0] + a[1] + a[2])
rng = np.random.default_rng(0)
f, (a, b) = plt.subplots(2, 1, figsize=(3.45, 1.95), sharex=True, height_ratios=[1, 1.35])
for y, (r, n, c) in enumerate(
    (("night", "Night", BLUE), ("day", "Day", ORANGE), ("adverse", "Simulated weather", GREEN))
):
    v = br[(w.scenario == r).values]
    a.plot(v, y + rng.uniform(-0.27, 0.27, len(v)), ".", ms=1.7, color=c, alpha=0.55, mew=0)
a.set_yticks(range(3))
a.set_yticklabels(["Night", "Day", "Weather"], fontsize=7.5)
a.invert_yaxis()
T = np.arange(0.18, 0.681, 0.01)
for n, D, c, ls in (
    ("YOLO11n", d, BLUE, "-"),
    ("YOLOv8n", read("detections_v8_source").query("conf>=.25"), ORANGE, "--"),
):
    o = off(D)
    y = [ff(np.where((br < t)[:, None], o["IR"], o["RGB"]).sum(0)) for t in T]
    b.plot(T, y, ls, color=c, lw=1.6)
    b.text(0.655, y[-3] + (0.012 if n == "YOLO11n" else -0.034), n, fontsize=7.5, ha="right")
for x in (a, b):
    x.axvspan(0.30, 0.375, color="#e9e9e9", lw=0, zorder=0)
    x.axvline(0.35, color="#555555", lw=0.7, ls=(0, (3, 2)))
    for z in ("top", "right"):
        x.spines[z].set_visible(False)
    x.tick_params(length=0, labelsize=7)
b.set_ylabel("F1 of the rule", fontsize=7.5)
b.set_xlabel(r"Brightness $\beta$ of the visible image (top), threshold $\theta$ (bottom)", fontsize=7.5)
b.grid(axis="y", color="#e6e6e6", lw=0.5)
b.set_ylim(0.58, 0.8)
f.tight_layout(pad=0.25, h_pad=0.5)
f.savefig(OUT / "fig_threshold.pdf", dpi=400)
