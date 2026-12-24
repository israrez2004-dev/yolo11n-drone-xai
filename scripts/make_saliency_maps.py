"""Recompute results/saliency_examples.npz (maps of Figs. 2, 4 and 5 of paper 1).

Runs the definitions of notebooks/02_experiments.ipynb, then explains five detections (about 15 minutes on a CPU).
The new file goes to runs/; add --overwrite to replace the published one.
"""
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import torch

from common import CONF, RESULTS, ROOT

os.environ["DRONE_REPO"] = str(ROOT)
notebook = json.loads((ROOT / "notebooks" / "02_experiments.ipynb").read_text(encoding="utf-8"))
cells = ["".join(c["source"]) for c in notebook["cells"]]
STOP = {12: "@part('2.", 18: "@part('5a", 20: "def explain("}  # keep the definitions, not the long runs
g = {"__name__": "notebook"}
for i in (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 18, 20):
    source = cells[i].replace("%pip", "# %pip").replace("REUSE_RESULTS = False", "REUSE_RESULTS = True")
    if i in STOP:
        source = source[: source.index(STOP[i])]
    exec(compile(source, f"cell_{i}", "exec"), g)

detections = pd.read_csv(RESULTS / "detections.csv")
detections = detections[detections.conf >= CONF]
CASES = [  # modality, image, false alarm
    ("RGB", "day_9742.jpg", False),
    ("IR", "night_12860.jpg", False),
    ("RGB", "adverse_12612.jpg", False),
    ("RGB", "adverse_12626.jpg", True),
    ("IR", "adverse_12358.jpg", True),
]
net, head = g["net"], g["detect"]
state, out = copy.deepcopy(net.state_dict()), {}


def randomize(what):
    torch.manual_seed(0)
    for m in (head if what == "head" else net).modules():
        if isinstance(m, torch.nn.Conv2d) and m is not head.dfl.conv:
            m.reset_parameters()


for n, (modality, image, false_alarm) in enumerate(CASES):
    v = detections[(detections.modality == modality) & (detections.image == image)]
    boxes = v[["x1", "y1", "x2", "y2"]].values
    distance = np.hypot(*(g["centre"](boxes) - g["centre"](g["GT"][(modality, image)][0])).T)
    j = np.where(distance > 50, v.conf.values, -1).argmax() if false_alarm else distance.argmin()
    probe = g["Probe"](modality, image, boxes[j], 0)

    def cam(kind):
        return g["compute_cam_fixed"](probe.t, probe.tgt, kind, probe.meta)[0]

    def drise(seed):
        return g["drise_original"](probe.t, probe.tgt, probe.meta, (1000,), seed)[1000]

    r = dict(modality=modality, case="FP" if false_alarm else "TP", im=image, conf=v.conf.values[j], box=boxes[j])
    r["img"] = np.round(probe.t.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    r["ODAM"], r["GradCAM"], r["blob"] = cam("ODAM"), cam("GradCAM"), probe.blob()
    np.random.seed(0)
    r["mod"], r["orig"] = g["drise"](probe.t, probe.tgt, 200, 16, probe.meta), drise(0)
    r["pointing_block"] = g["cam_metrics_v4"](r["mod"], boxes[j])["pointing_pred"]
    if n == 0:
        for what in ("head", "all"):
            randomize(what)
            r[f"ODAM_{what}"], r[f"orig_{what}"] = cam("ODAM"), drise(1)
            net.load_state_dict(state)
    out.update({f"{n}/{k}": x for k, x in r.items()})
    print(modality, image, "done", flush=True)

target = (RESULTS if "--overwrite" in sys.argv else ROOT / "runs") / "saliency_examples.npz"
np.savez_compressed(target, **out)
print("saved:", target)
