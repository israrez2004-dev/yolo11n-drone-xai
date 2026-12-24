"""Check that every file needed by the notebook and the scripts is present and consistent."""
import numpy as np

from common import DATA, RESULTS, ROOT, f1, count, match, read, views

names = {}
for modality in ("IR", "RGB"):
    folder = DATA / modality
    names[modality] = {p.stem for p in (folder / "images").glob("*.jpg")}
    labels = {p.stem for p in (folder / "labels").glob("*.txt")}
    negatives = list((folder / "neg").glob("*.jpg"))
    print(f"{modality}: {len(names[modality])} images, {len(labels)} labels, {len(negatives)} cropped images without drone")
    assert len(names[modality]) == 1200 and labels == names[modality] and len(negatives) == 180
assert names["IR"] == names["RGB"], "the two modalities do not contain the same pairs"

ir, rgb = views()
assert set(ir.image.str[:-4]) == names["IR"]
d = read("detections")
a, b = count(match(d, ir)), count(match(d, rgb))
rule = np.where((rgb.bright.values < 0.35)[:, None], a, b)
scores = [round(f1(x.sum(0)), 3) for x in (a, b, rule)]
print("YOLO11n F1 (infrared, visible, rule):", scores)
assert scores == [0.688, 0.703, 0.779]
assert (ROOT / "weights" / "yolo11n_drone.pt").stat().st_size > 5e6 and (RESULTS / "saliency_examples.npz").exists()
print("Repository complete.")
