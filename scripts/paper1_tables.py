"""Paper 1 (explanations): Tables II, III, IV and the random-weight rates of Fig. 5."""
import numpy as np
import pandas as pd

from common import block_mean_interval, read

NAMES = {
    "Model-free blob": "Box prior",
    "D-RISE original, 1000": "D-RISE, original",
    "ODAM": "ODAM-style",
    "D-RISE modified, 200": "D-RISE, block masks",
    "GradCAM": "Grad-CAM",
}
KEY = ["blk", "modality", "case", "image"]

every_map = read("xai_maps")
maps = every_map[every_map.method.isin(NAMES)]
rng = np.random.default_rng(0)

print("TABLE II. Mean scores per method")
cols = ["point_v4", "hit_grid", "energy", "drop5", "dropA", "rho_masks"]
table = maps.groupby(["detector", "method"])[cols].mean()
table["median_ms"] = maps.groupby(["detector", "method"]).ms.median()
print(table.rename(index=NAMES).round(3).to_string())
print("\nSame area removed elsewhere (control)")
print(maps.groupby("detector")[["drop5_ref", "dropA_ref"]].mean().round(3).to_string())
print("\nDetections explained:", maps.drop_duplicates(["detector"] + KEY).groupby("detector").size().to_dict())

print("\nTABLE III. Paired differences in drop, box area deleted")
drise, odam, prior, block = "D-RISE original, 1000", "ODAM", "Model-free blob", "D-RISE modified, 200"
for detector, d in maps.groupby("detector"):
    wide = d.pivot_table(index=KEY, columns="method", values="dropA")
    for a, b in ((drise, prior), (odam, prior), (drise, odam), (drise, block)):
        diff = wide[a] - wide[b]
        lo, hi = block_mean_interval(diff, wide.index.get_level_values("blk"), rng)
        print(f"{detector}  {NAMES[a]} - {NAMES[b]}: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")

print("\nTABLE IV. YOLO11n by box size (terciles) and by correctness (TP: correct, FP: false)")
y = every_map[every_map.detector == "YOLO11n"].copy()
y["size"] = pd.cut(y.area.rank(pct=True), [0, 1 / 3, 2 / 3, 1], labels=["1 small", "2 medium", "3 large"]).astype(str)
y = y[y.method.isin(NAMES)]
for group in ("size", "case"):
    print("\nMean box area\n" + y.drop_duplicates(KEY).groupby(group).area.mean().round(0).to_string())
    print(y.groupby(["method", group])[["point_v4", "dropA"]].mean().rename(index=NAMES).round(3).unstack().to_string())

print("\nFIG. 5. Grid hit rate with trained and random weights")
w = read("random_weights")
per_box = w.groupby(["method", "weights", "modality", "case", "image"]).hit_grid.mean()
print(per_box.groupby(["method", "weights"]).mean().unstack().round(3).to_string())
