"""Paired McNemar exact test between two evaluated runs (same images).
  python tools/mcnemar.py <exp_dir_a> <exp_dir_b> [--gt_cal_a] [--gt_cal_b]
--gt_cal_X: use correctness after re-scoring that run's darts with the ground-truth calibration."""
import json, os, sys
from scipy.stats import binomtest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scoring import score_sample  # noqa: E402

def load(d, gt_cal, labels):
    out = {}
    for r in map(json.loads, open(os.path.join(d, "predictions.jsonl"), encoding="utf-8")):
        c = r["correct"]
        if gt_cal:
            c = r["parse_ok"] and score_sample(labels[r["id"]]["cal"], r["pred_darts"])["total"] == r["gt_total"]
        out[r["id"]] = (f'{r["dataset"]}_{r["split"]}'.lower(), bool(c))
    return out

if __name__ == "__main__":
    a, b = sys.argv[1], sys.argv[2]
    labels = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8"))}
    A, B = load(a, "--gt_cal_a" in sys.argv, labels), load(b, "--gt_cal_b" in sys.argv, labels)
    for sp in sorted({v[0] for v in A.values()}):
        ids = [i for i in A if A[i][0] == sp and i in B]
        ab = sum(A[i][1] and not B[i][1] for i in ids); ba = sum(B[i][1] and not A[i][1] for i in ids)
        both = sum(A[i][1] and B[i][1] for i in ids)
        p = binomtest(ab, ab + ba, 0.5).pvalue if ab + ba else 1.0
        print(f"[{sp}] n={len(ids)} A {100*sum(A[i][1] for i in ids)/len(ids):.1f} B {100*sum(B[i][1] for i in ids)/len(ids):.1f} | "
              f"both {both} A-only {ab} B-only {ba} p={p:.3g}")
