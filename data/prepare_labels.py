"""Convert the official DeepDarts labels.pkl into labels.json + splits.json.

Run once:  python data/prepare_labels.py
After this, every script reads data/labels.json only (never the pickle).

Source: reference/deepdarts/dataset/labels.pkl (wmcnally/deep-darts @ d064a823).
The pickle is loaded with an allow-listed Unpickler (numpy, pandas, builtins.slice only).
Split folder lists are copied verbatim from reference/deepdarts/dataloader.py.
"""
import json
import os
import pickle
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKL = os.path.join(ROOT, "reference", "deepdarts", "dataset", "labels.pkl")
IMG_ROOT = os.path.join(ROOT, "data", "cropped_images", "800")
OUT_LABELS = os.path.join(ROOT, "data", "labels.json")
OUT_SPLITS = os.path.join(ROOT, "data", "splits.json")

# --- verbatim from DeepDarts dataloader.py ---
d1_val = ['d1_02_06_2020', 'd1_02_16_2020', 'd1_02_22_2020']
d1_test = ['d1_03_03_2020', 'd1_03_19_2020', 'd1_03_23_2020', 'd1_03_27_2020', 'd1_03_28_2020', 'd1_03_30_2020', 'd1_03_31_2020']
d2_val = ['d2_02_03_2021', 'd2_02_05_2021']
d2_test = ['d2_03_03_2020', 'd2_02_10_2021', 'd2_02_03_2021_2']
# ---------------------------------------------


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.split(".")[0] in ("numpy", "pandas") or (module, name) == ("builtins", "slice"):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def split_of(folder):
    dataset = "d1" if folder.startswith("d1") else "d2"
    val, test = (d1_val, d1_test) if dataset == "d1" else (d2_val, d2_test)
    if folder in val:
        return dataset, "val"
    if folder in test:
        return dataset, "test"
    return dataset, "train"


def main():
    with open(PKL, "rb") as f:
        df = _SafeUnpickler(f).load()

    records = []
    for r in df.itertuples():
        xy = [[float(x), float(y)] for x, y in r.xy]
        dataset, split = split_of(r.img_folder)
        img_path = os.path.join(IMG_ROOT, r.img_folder, r.img_name)
        assert os.path.exists(img_path), img_path
        records.append({
            "id": f"{r.img_folder}/{r.img_name}",
            "folder": r.img_folder,
            "name": r.img_name,
            "dataset": dataset,
            "split": split,
            "cal": xy[:4],      # order: 5/20 top, 17/3 bottom, 8/11 left, 13/6 right
            "darts": xy[4:],    # 0-3 dart tips, label (throw) order
            "bbox_raw": [int(v) for v in r.bbox],  # crop box in raw image; unused
        })

    with open(OUT_LABELS, "w", encoding="utf-8") as f:
        json.dump(records, f)

    splits = {}
    for rec in records:
        splits.setdefault(f"{rec['dataset']}_{rec['split']}", []).append(rec["id"])
    for k in splits:
        splits[k].sort()
    with open(OUT_SPLITS, "w", encoding="utf-8") as f:
        json.dump({"source": "DeepDarts dataloader.py folder lists",
                   "folders": {"d1_val": d1_val, "d1_test": d1_test, "d2_val": d2_val, "d2_test": d2_test},
                   "ids": splits}, f, indent=1)

    print("images:", len(records))
    print("split sizes:", {k: len(v) for k, v in sorted(splits.items())})
    print("darts per image:", sorted(Counter(len(r["darts"]) for r in records).items()))


if __name__ == "__main__":
    main()
