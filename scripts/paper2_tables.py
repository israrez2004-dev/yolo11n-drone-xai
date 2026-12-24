"""Paper 2 (selection): Tables III, IV, V, VII and the counts quoted in the text, from the stored detections."""
import numpy as np
import pandas as pd

from common import THETA, count, f1, match, read, views

ir, rgb = views()
brightness, condition, recording = rgb.bright.values, ir.scenario.values, ir.rec.values
blocks = pd.factorize(ir.blk)[0]
members = [np.where(blocks == b)[0] for b in range(blocks.max() + 1)]
rng = np.random.default_rng(0)
draws = [np.concatenate([members[j] for j in rng.integers(0, len(members), len(members))]) for _ in range(2000)]


def select(a, b, infrared):
    return [x if u else y for x, y, u in zip(a, b, infrared)]


def held_out(a, b):
    """True where infrared is selected; the threshold is tuned on the other recordings."""
    ca, cb, use = count(a), count(b), np.zeros(len(ir), bool)
    for r in np.unique(recording):
        train = recording != r
        best = max(
            np.quantile(brightness, np.linspace(0, 1, 41)),
            key=lambda t: f1(np.where((brightness < t)[:, None], ca, cb)[train].sum(0)),
        )
        use[~train] = brightness[~train] < best
    return use


def interval(difference):
    return "[%.3f, %.3f]" % tuple(np.percentile([difference(i) for i in draws], [2.5, 97.5]))


print("TABLES III and IV (stored summaries; fusion and average precision are computed in the notebook, parts 9 and 11)")
for name in ("p2_fusion", "p2_fusion_ci", "p2_v8_source", "p2_v8_source_ci"):
    print(f"\n{name}.csv\n{read(name).round(3).to_string(index=False)}")
print("\nComputing time per pair (Table III)\n" + read("time").to_string(index=False))

print(f"\nRECOMPUTED FROM THE STORED DETECTIONS, theta = {THETA}")
fixed = brightness < THETA
DETECTORS = (
    ("YOLO11n", "detections"),
    ("YOLOv8n (source data)", "detections_v8_source"),
    ("YOLOv8n (200 target images per modality)", "detections_yolov8n"),
)
untrained = learned = None
for label, name in DETECTORS:
    d = read(name)
    a, b = match(d, ir), match(d, rgb)
    strategies = {"IR": a, "RGB": b, "rule": select(a, b, fixed)}
    if untrained is None:
        untrained, learned = strategies["rule"], held_out(a, b)
    for column, criterion in ((1, "centre within 12 px"), (2, "IoU >= 0.3")):
        c = {k: count(v, column) for k, v in strategies.items()}
        print(f"\n{label}, {criterion}: F1", {k: round(f1(v.sum(0)), 3) for k, v in c.items()})
        for other in ("IR", "RGB"):
            ci = interval(lambda i: f1(c["rule"][i].sum(0)) - f1(c[other][i].sum(0)))
            print(f"   rule - {other}: 95% interval {ci}")
        if column == 1:
            print("   Table V, F1 by condition")
            for s in ("day", "night", "adverse"):
                print("     ", s, {k: round(f1(v[condition == s].sum(0)), 3) for k, v in c.items()})
            i_, r_ = c["IR"][:, 0], c["RGB"][:, 0]
            found = [int(x.sum()) for x in (i_ + r_ == 2, i_ > r_, r_ > i_, i_ + r_ == 0)]
            print("   drones found in both views, IR only, RGB only, none:", found)

print("\nTABLE VII. Untrained rule against fine-tuned YOLO11n (mean of three seeds)")
print("The paper uses the held-out threshold for the centre criterion and 0.35 for the IoU criterion.")
ft = read("p2_ft_detections")
for n in (50, 200):
    models = {"IR": [], "RGB": [], "both + held-out rule": [], "both + rule 0.35": []}
    for seed in (0, 1, 2):
        d = ft[(ft.seed == seed) & (ft.n_train == n)]
        a, b = match(d, ir), match(d, rgb)
        for k, v in zip(models, (a, b, select(a, b, learned), select(a, b, fixed))):
            models[k].append(v)
    for k, runs in models.items():
        for column, criterion in ((1, "centre"), (2, "IoU 0.3")):
            base, c = count(untrained, column), [count(v, column) for v in runs]
            scores = [f1(x.sum(0)) for x in c]
            ci = interval(lambda i: f1(base[i].sum(0)) - np.mean([f1(x[i].sum(0)) for x in c]))
            print(
                f"{n:4d} images, {k:21s} {criterion:8s} F1 {np.mean(scores):.3f} +/- {np.std(scores, ddof=1):.3f}"
                f"   rule minus model {f1(base.sum(0)) - np.mean(scores):+.3f} {ci}"
            )
