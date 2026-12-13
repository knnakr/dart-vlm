"""Dart-level error vs. distance of the TRUE tip to the nearest wire (ring or sector boundary), in mm on the
real board (BDO dimensions), plus the ring-confusion table. Predicted tips are scored with the GT calibration,
matched to GT tips (Hungarian, from predictions.jsonl), so only dart localization is tested.
  python tools/wire_distance.py <results/exp_dir> [...]   -> <exp_dir>/wire_distance.json
"""
import json, os, sys
from collections import Counter
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scoring import BOARD, transform, get_circle, score_sample  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "tools"))
from error_analysis import ring_num  # noqa: E402

RADII_MM = [BOARD[k] * 1000 for k in ("r_inner_bull", "r_outer_bull")] + \
    [BOARD["r_treble"] * 1000 - BOARD["w_double_treble"] * 1000, BOARD["r_treble"] * 1000,
     BOARD["r_double"] * 1000 - BOARD["w_double_treble"] * 1000, BOARD["r_double"] * 1000]


def wire_mm(cal, dart):
    xy = np.concatenate([np.asarray(cal, float), np.asarray([dart], float)])
    t, _, _ = transform(xy.copy(), angle=0)
    c, r_d = get_circle(t)
    v = t[4] - c
    r = np.linalg.norm(v) / r_d * BOARD["r_double"] * 1000  # mm from centre
    radial = min(abs(r - R) for R in RADII_MM)
    ang = (np.degrees(np.arctan2(-v[1], v[0])) % 18)
    angular = r * np.sin(np.radians(min(ang, 18 - ang))) if r > BOARD["r_outer_bull"] * 1000 else np.inf
    return float(min(radial, angular))


def run(exp_dir, labels):
    rows = [json.loads(l) for l in open(os.path.join(exp_dir, "predictions.jsonl"), encoding="utf-8") if l.strip()]
    out = {}
    for sp in sorted({f'{r["dataset"]}_{r["split"]}'.lower() for r in rows}):
        d, wrong, conf = [], [], Counter()
        for r in rows:
            if f'{r["dataset"]}_{r["split"]}'.lower() != sp or not r["parse_ok"]:
                continue
            rec = labels[r["id"]]
            for i, j, _ in r.get("dart_matches", []):
                pg = score_sample(rec["cal"], [r["pred_darts"][i]])["regions"]
                g = r["gt_regions"][j]
                d.append(wire_mm(rec["cal"], rec["darts"][j]))
                wrong.append(bool(pg) and pg[0] != g)
                if pg and pg[0] != g:
                    (rp, np_), (rg, ng) = ring_num(pg[0]), ring_num(g)
                    if rp != rg:
                        conf[f"{rg}->{rp}"] += 1
        d, wrong = np.array(d), np.array(wrong)
        bins = [0, 1, 2, 4, 8, 1e9]
        tab = [dict(mm=f"{bins[k]}-{bins[k + 1] if bins[k + 1] < 1e9 else 'inf'}", n=int(((d >= bins[k]) & (d < bins[k + 1])).sum()),
                    err_pct=round(100 * float(wrong[(d >= bins[k]) & (d < bins[k + 1])].mean()), 1) if ((d >= bins[k]) & (d < bins[k + 1])).any() else None)
               for k in range(len(bins) - 1)]
        out[sp] = dict(n_darts=len(d), dart_region_err_pct=round(100 * float(wrong.mean()), 1),
                       by_wire_distance=tab, ring_confusions=dict(conf.most_common(8)))
    json.dump(out, open(os.path.join(exp_dir, "wire_distance.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    labels = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8"))}
    for e in sys.argv[1:]:
        for sp, v in run(e, labels).items():
            print(os.path.basename(os.path.normpath(e)), sp, v["n_darts"], "darts, region err", v["dart_region_err_pct"], "%")
            print("   ", [(b["mm"], b["n"], b["err_pct"]) for b in v["by_wire_distance"]])
            print("   ", v["ring_confusions"])
