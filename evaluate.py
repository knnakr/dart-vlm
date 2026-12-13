"""Evaluation: PCS, MASE, parse error, keypoint error, speed (+ 95% confidence intervals).

Input : <exp_dir>/raw_outputs.jsonl  - one line per test image: {"id", "raw_output", "time_s"?}
        <exp_dir>/config.json       - must contain "format" (A | B | B_oracle); optional "coord_scale"
Output: <exp_dir>/predictions.jsonl - id, raw output, parsed score/points, true score, per-image metrics
        <exp_dir>/metrics.json      - per test split (d1_test / d2_test / ...)

Usage : python evaluate.py results/<exp_id>
Rules (guidelines §4): PCS = exact total match; a parse failure counts as wrong in PCS and is
reported separately. MASE is reported over all images (parse failure -> predicted total 0, the
same as DeepDarts when no score can be computed) and over parsed images only.
Keypoint error in pixels of the 800x800 image; darts matched with the Hungarian algorithm.
"""
import json
import math
import os
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from parse import parse_A, parse_B, parse_B_oracle  # noqa: E402
from scoring import score_sample, score_label  # noqa: E402

IMG_SIZE = 800


def load_labels():
    with open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8") as f:
        return {r["id"]: r for r in json.load(f)}


def wilson_ci(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (100 * max(0.0, c - h), 100 * min(1.0, c + h))


def bootstrap_ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return (float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)))


def match_darts(pred, gt):
    """Hungarian matching of dart tips (0-1 frame). Returns list of (i_pred, j_gt, dist_px)."""
    pred = np.asarray(pred, dtype=float).reshape(-1, 2) * IMG_SIZE
    gt = np.asarray(gt, dtype=float).reshape(-1, 2) * IMG_SIZE
    if len(pred) == 0 or len(gt) == 0:
        return []
    D = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=-1)
    ri, ci = linear_sum_assignment(D)
    return [(int(i), int(j), float(D[i, j])) for i, j in zip(ri, ci)]


def evaluate_one(rec, raw, fmt, coord_scale):
    gt = score_label(rec)
    out = {"id": rec["id"], "dataset": rec["dataset"], "split": rec["split"],
           "gt_total": gt["total"], "gt_regions": gt["regions"], "gt_n_darts": len(rec["darts"])}
    if fmt == "A":
        p = parse_A(raw)
        out.update(parse_ok=p["ok"], parse_error=p["error"], pred_total=p["total"], pred_regions=p["regions"])
    elif fmt in ("B", "B_oracle"):
        if fmt == "B":
            p = parse_B(raw, coord_scale)
            cal = p["cal"]
        else:
            p = parse_B_oracle(raw, coord_scale)
            cal = rec["cal"] if p["ok"] else None
        out.update(parse_ok=p["ok"], parse_error=p["error"])
        if p["ok"]:
            s = score_sample(cal, p["darts"])
            out.update(pred_total=s["total"], pred_regions=s["regions"], pred_cal_valid=s["valid"],
                       pred_cal=cal, pred_darts=p["darts"], pred_n_darts=len(p["darts"]))
            if fmt == "B":
                out["cal_err_px"] = [float(np.linalg.norm((np.array(a) - np.array(b)) * IMG_SIZE))
                                     for a, b in zip(cal, rec["cal"])]
            m = match_darts(p["darts"], rec["darts"])
            out["dart_matches"] = m
            out["dart_err_px"] = [d for _, _, d in m]
        else:
            out.update(pred_total=None)
    else:
        raise ValueError(fmt)
    pt = out["pred_total"]
    out["correct"] = bool(out["parse_ok"] and pt == gt["total"])
    out["abs_err"] = abs((pt if pt is not None else 0) - gt["total"])
    return out


def summarize(rows, times=None):
    n = len(rows)
    k = sum(r["correct"] for r in rows)
    parsed = [r for r in rows if r["parse_ok"]]
    ae_all = [r["abs_err"] for r in rows]
    ae_parsed = [r["abs_err"] for r in parsed]
    m = {
        "n": n,
        "PCS": 100 * k / n if n else float("nan"),
        "PCS_CI95_wilson": wilson_ci(k, n),
        "MASE": float(np.mean(ae_all)) if n else float("nan"),
        "MASE_CI95_bootstrap": bootstrap_ci(ae_all),
        "MASE_parsed_only": float(np.mean(ae_parsed)) if parsed else float("nan"),
        "parse_error_rate": 100 * (n - len(parsed)) / n if n else float("nan"),
    }
    cal_errs = [e for r in parsed for e in r.get("cal_err_px", [])]
    dart_errs = [e for r in parsed for e in r.get("dart_err_px", [])]
    if any("dart_err_px" in r for r in parsed):
        m["kp_err_cal_px_mean"] = float(np.mean(cal_errs)) if cal_errs else None
        m["kp_err_cal_px_median"] = float(np.median(cal_errs)) if cal_errs else None
        m["kp_err_dart_px_mean"] = float(np.mean(dart_errs)) if dart_errs else None
        m["kp_err_dart_px_median"] = float(np.median(dart_errs)) if dart_errs else None
        m["dart_count_accuracy"] = 100 * float(np.mean([r.get("pred_n_darts") == r["gt_n_darts"] for r in parsed]))
        # parsed answers whose predicted calibration cannot define a board (e.g. collinear points) -> total 0
        with_darts = [r for r in parsed if r.get("pred_n_darts")]
        m["invalid_cal_rate"] = (100 * float(np.mean([not r.get("pred_cal_valid", True) for r in with_darts]))
                                 if with_darts else None)
    if times:
        m["sec_per_image_mean"] = float(np.mean(times))
    return m


def evaluate_dir(exp_dir):
    cfg = json.load(open(os.path.join(exp_dir, "config.json"), encoding="utf-8"))
    fmt = cfg["format"]
    coord_scale = float(cfg.get("coord_scale", 1000))
    labels = load_labels()
    rows, times = [], {}
    with open(os.path.join(exp_dir, "raw_outputs.jsonl"), encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            r = evaluate_one(labels[o["id"]], o.get("raw_output", ""), fmt, coord_scale)
            r["raw_output"] = o.get("raw_output", "")
            if "time_s" in o:
                r["time_s"] = o["time_s"]
            rows.append(r)
    with open(os.path.join(exp_dir, "predictions.jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    metrics = {"format": fmt, "coord_scale": coord_scale, "prompt_version": cfg.get("prompt_version"), "splits": {}}
    for key in sorted({f"{r['dataset']}_{r['split']}" for r in rows}):
        sub = [r for r in rows if f"{r['dataset']}_{r['split']}" == key]
        metrics["splits"][key] = summarize(sub, [r["time_s"] for r in sub if "time_s" in r])
    with open(os.path.join(exp_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=1)
    return metrics


if __name__ == "__main__":
    for d in sys.argv[1:]:
        m = evaluate_dir(d)
        for k, v in m["splits"].items():
            print(f"{d} [{k}] n={v['n']} PCS={v['PCS']:.1f} CI={tuple(round(x, 1) for x in v['PCS_CI95_wilson'])} "
                  f"MASE={v['MASE']:.2f} parse_err={v['parse_error_rate']:.1f}%")
