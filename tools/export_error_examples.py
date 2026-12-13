"""One PNG per error category (E4; green = ground truth, red = prediction) -> figures/error_examples/.
  python tools/export_error_examples.py"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KR, IMG = os.path.join(ROOT, "kaggle_runs"), os.path.join(ROOT, "data", "cropped_images", "800")
OUT = os.path.join(ROOT, "figures", "error_examples")
RUN = "N4_lora_main/results/E4_test"
PICKS = [("d1_test", "ring", "ring error"), ("d1_test", "sector", "sector error (adjacent)"),
         ("d1_test", "ring+sector", "ring + sector error"), ("d1_test", "count_missing", "missing dart"),
         ("d1_test", "count_extra", "extra dart"), ("d2_test", "cal", "calibration error (D2)")]
S = 800
os.makedirs(OUT, exist_ok=True)
labels = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8"))}
P = {r["id"]: r for r in map(json.loads, open(os.path.join(KR, RUN, "predictions.jsonl"), encoding="utf-8"))}
ea = json.load(open(os.path.join(KR, RUN, "error_analysis.json")))
for k, (sp, cat, title) in enumerate(PICKS, 1):
    rid = ea[sp]["examples"][cat][0]; r, rec = P[rid], labels[rid]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(6, 3.3))
    im = Image.open(os.path.join(IMG, rec["folder"], rec["name"])).convert("RGB")
    for ax in (a0, a1):
        ax.imshow(im)
        for p in rec["cal"]: ax.plot(p[0]*S, p[1]*S, "s", mfc="none", mec="lime", ms=6, mew=1.2)
        if r["pred_cal"]:
            for p in r["pred_cal"]: ax.plot(p[0]*S, p[1]*S, "s", mfc="none", mec="red", ms=6, mew=1.2)
        for p in rec["darts"]: ax.plot(p[0]*S, p[1]*S, "o", mfc="none", mec="lime", ms=8, mew=1.4)
        for p in r["pred_darts"]: ax.plot(p[0]*S, p[1]*S, "x", color="red", ms=7, mew=1.6)
        ax.set_xticks([]); ax.set_yticks([])
    pts = rec["darts"] + r["pred_darts"] or rec["cal"]
    xs = [p[0]*S for p in pts]; ys = [p[1]*S for p in pts]
    cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
    h = max(90, max(max(xs)-min(xs), max(ys)-min(ys))/2 + 50)
    a1.set_xlim(cx-h, cx+h); a1.set_ylim(cy+h, cy-h)
    a0.set_title("full image", fontsize=8); a1.set_title("zoom", fontsize=8)
    fig.suptitle(f"{title} — {rid}\nGT: {', '.join(r['gt_regions']) or 'none'} ({r['gt_total']})   "
                 f"pred: {', '.join(r['pred_regions']) or 'none'} ({r['pred_total']})   "
                 "[green = ground truth, red = prediction; squares = calibration, o/x = dart tips]", fontsize=7.5)
    name = f"{k}_{cat.replace('+', '_')}.png"
    fig.savefig(os.path.join(OUT, name), dpi=150, bbox_inches="tight"); plt.close(fig); print("wrote", name)
