"""Paper figures -> figures/*.pdf (+ .png previews).
  python tools/make_figures.py
fig_errors      : example errors of the best Format-B models (green = ground truth, red = prediction)
fig_data_size   : A3 (PCS vs. #train images, D1 / D2) + A4 4B point
fig_train_curves: training loss of E3, E4, E5_A, E5_B
fig_wire        : dart region error vs. distance of the true tip to the nearest wire (E4 D1, E5_B D2)
"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
KR = os.path.join(ROOT, "kaggle_runs")
OUT = os.path.join(ROOT, "figures")
IMG = os.path.join(ROOT, "data", "cropped_images", "800")
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote figures/" + name)


def preds(path):
    return {r["id"]: r for r in map(json.loads, open(os.path.join(KR, path, "predictions.jsonl"), encoding="utf-8"))}


def fig_errors(labels):
    # (run, split, category, title)
    picks = [("N4_lora_main/results/E4_test", "d1_test", "ring", "ring error"),
             ("N4_lora_main/results/E4_test", "d1_test", "sector", "sector error"),
             ("N4_lora_main/results/E4_test", "d1_test", "count_missing", "missing dart"),
             ("N4_lora_main/results/E4_test", "d2_test", "cal", "calibration error (D2)")]
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.3))
    for ax, (run, sp, cat, title) in zip(axes, picks):
        ea = json.load(open(os.path.join(KR, run, "error_analysis.json")))
        P = preds(run)
        rid = ea[sp]["examples"][cat][0]
        r, rec = P[rid], labels[rid]
        im = Image.open(os.path.join(IMG, rec["folder"], rec["name"])).convert("RGB")
        ax.imshow(im)
        g = [p for p in rec["darts"]]
        S = 800
        if cat == "cal":
            box = (0, 0, S, S)
            for p in rec["cal"]:
                ax.plot(p[0] * S, p[1] * S, "s", mfc="none", mec="lime", ms=5, mew=1.2)
            for p in r["pred_cal"]:
                ax.plot(p[0] * S, p[1] * S, "s", mfc="none", mec="red", ms=5, mew=1.2)
        elif cat.startswith("count"):
            xs = [p[0] * S for p in g + r["pred_darts"]]; ys = [p[1] * S for p in g + r["pred_darts"]]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            h = max(110, max(max(xs) - min(xs), max(ys) - min(ys)) / 2 + 40)
            box = (cx - h, cy - h, cx + h, cy + h)
        else:  # zoom on the worst-matched dart
            i, j, _ = max(r["dart_matches"], key=lambda m: m[2])
            cx = (g[j][0] + r["pred_darts"][i][0]) / 2 * S; cy = (g[j][1] + r["pred_darts"][i][1]) / 2 * S
            h = 90
            box = (cx - h, cy - h, cx + h, cy + h)
        for p in g:
            ax.plot(p[0] * S, p[1] * S, "o", mfc="none", mec="lime", ms=7, mew=1.3)
        for p in r["pred_darts"]:
            ax.plot(p[0] * S, p[1] * S, "x", color="red", ms=6, mew=1.5)
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[3], box[1]); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
        gt = ", ".join(r["gt_regions"]) or "none"; pr = ", ".join(r["pred_regions"]) or "none"
        ax.set_title(f"{title}\nGT: {gt} ({r['gt_total']})\npred: {pr} ({r['pred_total']})", fontsize=6.5)
    save(fig, "fig_errors")


def fig_data_size():
    def m(p):
        return json.load(open(os.path.join(KR, p, "metrics.json")))["splits"]
    runs = [(1000, "N5_e5_a3/results/A3_B_1k_test"), (3000, "N5_e5_a3/results/A3_B_3k_test"), (12000, "N4_lora_main/results/E4_test")]
    fig, ax = plt.subplots(figsize=(3.4, 2.2))
    for sp, mk, lab in [("d1_test", "o-", "D1 test"), ("d2_test", "s--", "D2 test (unseen)")]:
        xs = [n for n, _ in runs]; ys = [m(p)[sp]["PCS"] for _, p in runs]
        lo = [y - m(p)[sp]["PCS_CI95_wilson"][0] for y, (_, p) in zip(ys, runs)]
        hi = [m(p)[sp]["PCS_CI95_wilson"][1] - y for y, (_, p) in zip(ys, runs)]
        ax.errorbar(xs, ys, yerr=[lo, hi], fmt=mk, ms=4, capsize=2, label=f"2B, {lab}")
    a4 = m("N6_ablations/results/A4_4B_B_3k_test")
    ax.plot([3000], [a4["d1_test"]["PCS"]], "^", color="C2", ms=6, label="4B, D1 test (A4)")
    a2 = m("N7_seed_oracle/results/A2_Boracle_3k_test")
    ax.plot([3000, 3000], [a2["d1_test"]["PCS"], a2["d2_test"]["PCS"]], "D", color="C3", ms=4, mfc="none",
            label="2B GT board (A2), D1/D2")
    zs = json.load(open(os.path.join(KR, "N3_zeroshot/results/E2_4B_B/metrics.json")))["splits"]["d1_test"]["PCS"]
    ax.axhline(zs, color="gray", lw=0.8, ls=":"); ax.text(1050, zs + 1.5, "best zero-shot (D1)", fontsize=6.5, color="gray")
    ax.set_xscale("log"); ax.set_xticks([1000, 3000, 12000]); ax.set_xticklabels(["1k", "3k", "12k"])
    ax.set_xlabel("D1 training images (Format B, 1 epoch)"); ax.set_ylabel("PCS (%)"); ax.set_ylim(0, 100)
    ax.legend(fontsize=6.5, frameon=False, loc="upper left", ncol=2)
    save(fig, "fig_data_size")


def fig_train_curves():
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    for run, lab in [("N4_lora_main/out/E3", "E3 (A, D1)"), ("N4_lora_main/out/E4", "E4 (B, D1)"),
                     ("N5_e5_a3/out/E5_A", "E5_A (A, D1→D2)"), ("N5_e5_a3/out/E5_B", "E5_B (B, D1→D2)")]:
        h = json.load(open(os.path.join(KR, run, "train_log.json")))
        h = h if isinstance(h, list) else h.get("log_history", h)
        ls = [x for x in h if "loss" in x]
        off = 750 if "E5" in run else 0
        ax.plot([x["step"] + off for x in ls], [x["loss"] for x in ls], label=lab, lw=1)
    ax.axvline(750, color="gray", lw=0.6, ls=":")
    ax.set_xlabel("optimizer step (E5 continues after step 750)"); ax.set_ylabel("training loss"); ax.set_yscale("log")
    ax.legend(fontsize=6.5, frameon=False)
    save(fig, "fig_train_curves")


def fig_wire():
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    for run, sp, lab in [("N4_lora_main/results/E4_test", "d1_test", "E4, D1 test"), ("N5_e5_a3/results/E5_B_test", "d2_test", "E5_B, D2 test")]:
        t = json.load(open(os.path.join(KR, run, "wire_distance.json")))[sp]["by_wire_distance"]
        ax.plot(range(len(t)), [b["err_pct"] for b in t], "o-", ms=4, label=lab)
    ax.set_xticks(range(len(t))); ax.set_xticklabels(["<1", "1–2", "2–4", "4–8", ">8"])
    ax.set_xlabel("distance of true tip to nearest wire (mm)"); ax.set_ylabel("dart region wrong (%)")
    ax.legend(fontsize=6.5, frameon=False)
    save(fig, "fig_wire")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    labels = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8"))}
    fig_errors(labels); fig_data_size(); fig_train_curves(); fig_wire()
