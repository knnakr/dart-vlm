"""A2 without training (spec §14): re-score a Format-B run's predicted dart tips with the GROUND-TRUTH
calibration points. Compared with the normal score (predicted calibration), this separates
"error from finding the board" from "error from finding the darts". No GPU needed.

  python tools/a2_rescore.py <results/exp_dir> [...]     (after evaluate.py has written predictions.jsonl)
Writes <exp_dir>/a2_rescore.json with PCS/MASE per split for: pred cal (normal) vs GT cal (oracle).
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from evaluate import wilson_ci  # noqa: E402
from scoring import score_label, score_sample  # noqa: E402


def rescore(exp_dir, labels):
    rows = [json.loads(l) for l in open(os.path.join(exp_dir, "predictions.jsonl"), encoding="utf-8") if l.strip()]
    out = {}
    key = lambda r: f'{str(r["dataset"]).lower()}_{r["split"]}'  # e.g. d1_test, d2_test
    for sp in sorted({key(r) for r in rows}):
        R = [r for r in rows if key(r) == sp]
        n = len(R)
        normal_ok, oracle_ok, normal_ae, oracle_ae = 0, 0, [], []
        for r in R:
            gt = score_label(labels[r["id"]])["total"]
            if r.get("parse_ok"):
                p_norm = r["pred_total"]
                p_orc = score_sample(labels[r["id"]]["cal"], r["pred_darts"])["total"]
            else:  # unparsed -> predicted 0, as in the main MASE
                p_norm = p_orc = None
            normal_ok += p_norm == gt
            oracle_ok += p_orc == gt
            normal_ae.append(abs((p_norm or 0) - gt))
            oracle_ae.append(abs((p_orc or 0) - gt))
        out[sp] = dict(n=n,
                       PCS_pred_cal=100 * normal_ok / n, PCS_pred_cal_CI95=wilson_ci(normal_ok, n),
                       PCS_gt_cal=100 * oracle_ok / n, PCS_gt_cal_CI95=wilson_ci(oracle_ok, n),
                       MASE_pred_cal=float(np.mean(normal_ae)), MASE_gt_cal=float(np.mean(oracle_ae)))
    json.dump(out, open(os.path.join(exp_dir, "a2_rescore.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    labels = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8"))}
    for d in sys.argv[1:]:
        for sp, v in rescore(d, labels).items():
            print(f"{os.path.basename(os.path.normpath(d))} [{sp}] n={v['n']}  PCS pred-cal {v['PCS_pred_cal']:.1f} -> GT-cal {v['PCS_gt_cal']:.1f}"
                  f"  | MASE {v['MASE_pred_cal']:.2f} -> {v['MASE_gt_cal']:.2f}")
