"""E0 - sanity check (guidelines §4). Must pass before any experiment.

1. Score every label with scoring.py; check plausibility (distribution, empty board -> 0).
2. Equivalence: our scoring.py vs the ORIGINAL DeepDarts get_dart_scores (imported from
   reference/deepdarts with a stub for the unused yacs import), and cv2 vs NumPy homography.
3. Perfect predictions: training targets fed back as model outputs through parse.py + evaluate.py.
   Format A must give PCS = 100%. Format B goes through the 0-1000 integer grid, so its PCS is the
   ceiling that the coordinate format allows.
Writes results/E0/*.json and results/E0_perfect_{A,B,B_oracle}/.
"""
import json
import os
import sys
import types
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import scoring  # noqa: E402
from prompts import build_target, PROMPT_VERSION  # noqa: E402
from evaluate import evaluate_dir  # noqa: E402

OUT = os.path.join(ROOT, "results", "E0")


def main():
    os.makedirs(OUT, exist_ok=True)
    labels = json.load(open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8"))
    report = {}

    # 1. plausibility
    totals, regions, empty_ok, invalid = [], Counter(), True, 0
    for r in labels:
        s = scoring.score_label(r)
        totals.append(s["total"])
        regions.update(s["regions"])
        if not r["darts"] and s["total"] != 0:
            empty_ok = False
        if r["darts"] and not s["valid"]:
            invalid += 1
    totals = np.array(totals)
    report["plausibility"] = {
        "n_images": len(labels), "invalid_calibration": invalid, "empty_boards_score_0": empty_ok,
        "total_min": int(totals.min()), "total_max": int(totals.max()),
        "total_mean": float(totals.mean()), "total_median": float(np.median(totals)),
        "n_distinct_totals": int(len(set(totals.tolist()))),
        "region_counts_top20": regions.most_common(20),
        "ring_counts": {
            "single": sum(v for k, v in regions.items() if k.isdigit() and k != "0"),
            "double": sum(v for k, v in regions.items() if k.startswith("D") and k != "DB"),
            "treble": sum(v for k, v in regions.items() if k.startswith("T")),
            "outer_bull": regions["B"], "bullseye": regions["DB"], "miss": regions["0"]},
    }

    # 2a. original DeepDarts code
    try:
        import cv2  # noqa: F401
        sys.modules.setdefault("yacs", types.ModuleType("yacs"))
        cfgmod = types.ModuleType("yacs.config")
        cfgmod.CfgNode = object
        sys.modules["yacs.config"] = cfgmod
        sys.path.insert(0, os.path.join(ROOT, "reference", "deepdarts"))
        from dataset.annotate import get_dart_scores as orig_scores
        board = types.SimpleNamespace(**scoring.BOARD)
        cfg = types.SimpleNamespace(board=board)
        mism = 0
        for r in labels:
            xy = np.array(r["cal"] + r["darts"], dtype=np.float64)
            a = orig_scores(xy.copy(), cfg, numeric=False)
            b = scoring.get_dart_scores(xy.copy(), numeric=False)
            mism += a != b
        report["equivalence_original_deepdarts"] = {"checked": len(labels), "mismatches": int(mism)}
        # 2b. cv2 vs numpy homography
        maxdiff, regdiff = 0.0, 0
        for r in labels:
            src = np.array(r["cal"], np.float32)
            c, rr = scoring.get_circle(src)
            dst = np.array([[c[0], c[1] - rr], [c[0], c[1] + rr], [c[0] - rr, c[1]], [c[0] + rr, c[1]]], np.float32)
            maxdiff = max(maxdiff, float(np.abs(cv2.getPerspectiveTransform(src, dst) - scoring._perspective_transform_np(src, dst)).max()))
        report["equivalence_cv2_vs_numpy_homography"] = {"max_abs_diff": maxdiff}
    except ImportError as e:
        report["equivalence_original_deepdarts"] = f"skipped: {e}"

    # 3. perfect predictions
    for fmt in ["A", "B", "B_oracle"]:
        d = os.path.join(ROOT, "results", f"E0_perfect_{fmt}")
        os.makedirs(d, exist_ok=True)
        json.dump({"exp_id": f"E0_perfect_{fmt}", "format": fmt, "coord_scale": 1000,
                   "prompt_version": PROMPT_VERSION, "model": "labels-as-predictions"},
                  open(os.path.join(d, "config.json"), "w"), indent=1)
        with open(os.path.join(d, "raw_outputs.jsonl"), "w", encoding="utf-8") as f:
            for r in labels:
                f.write(json.dumps({"id": r["id"], "raw_output": build_target(fmt, r)}) + "\n")
        m = evaluate_dir(d)
        report[f"perfect_{fmt}"] = {k: {"n": v["n"], "PCS": v["PCS"], "MASE": v["MASE"],
                                         "parse_error_rate": v["parse_error_rate"],
                                         **({"kp_err_cal_px_mean": v["kp_err_cal_px_mean"],
                                             "kp_err_dart_px_mean": v["kp_err_dart_px_mean"]}
                                            if "kp_err_dart_px_mean" in v else {})}
                                    for k, v in m["splits"].items()}
        wrong = [json.loads(l) for l in open(os.path.join(d, "predictions.jsonl"), encoding="utf-8")]
        wrong = [w for w in wrong if not w["correct"]]
        report[f"perfect_{fmt}_failures"] = [{"id": w["id"], "gt": w["gt_regions"], "pred": w.get("pred_regions")} for w in wrong[:30]]
        report[f"perfect_{fmt}_n_failures"] = len(wrong)

    # 3b. Format B with exact (unrounded) label coordinates: isolates the pipeline from grid rounding
    d = os.path.join(ROOT, "results", "E0_perfect_B_exact")
    os.makedirs(d, exist_ok=True)
    json.dump({"exp_id": "E0_perfect_B_exact", "format": "B", "coord_scale": 1.0,
               "prompt_version": PROMPT_VERSION, "model": "labels-as-predictions (float, no grid)"},
              open(os.path.join(d, "config.json"), "w"), indent=1)
    with open(os.path.join(d, "raw_outputs.jsonl"), "w", encoding="utf-8") as f:
        for r in labels:
            f.write(json.dumps({"id": r["id"], "raw_output": json.dumps({"cal": r["cal"], "darts": r["darts"]})}) + "\n")
    m = evaluate_dir(d)
    report["perfect_B_exact"] = {k: {"n": v["n"], "PCS": v["PCS"]} for k, v in m["splits"].items()}

    json.dump(report, open(os.path.join(OUT, "e0_report.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_failures")}, indent=1))
    print({k: v for k, v in report.items() if k.endswith("n_failures")})


if __name__ == "__main__":
    main()
