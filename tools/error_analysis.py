"""Error analysis for Format-B runs (spec §9): why is a wrong image wrong?

  python tools/error_analysis.py <results/exp_dir> [...]      (after evaluate.py)
Writes <exp_dir>/error_analysis.json and prints a table per split.

Each WRONG image gets one primary cause, checked in this order:
  parse      - answer could not be parsed
  count      - wrong number of darts (missing / extra dart; DeepDarts: occlusion)
  cal        - correct when the predicted darts are scored with the GROUND-TRUTH calibration
               (so the board estimate alone made it wrong)
  ring       - a dart has the right sector number but the wrong ring (single/double/treble/bull/miss)
  sector     - a dart has the right ring but the wrong sector number (adjacent = neighbour on the board)
  ring+sector- both wrong for some dart
  other      - none of the above (e.g. errors that cancel only partly)
Dart regions for ring/sector are computed with the GT calibration, darts matched to GT by Hungarian matching,
so the dart-level error is separated from the board-level error.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from scoring import BOARD_DICT, score_sample  # noqa: E402

ORDER = [BOARD_DICT[i] for i in range(20)]  # sector numbers counter-clockwise from angle 0


def ring_num(region):
    r = str(region).upper()
    if r in ("DB", "B", "0"):
        return r, None
    if r[0] in "DT":
        return r[0], r[1:]
    return "S", r


def adjacent(a, b):
    i, j = ORDER.index(a), ORDER.index(b)
    return min((i - j) % 20, (j - i) % 20) == 1


def classify(r, rec):
    if not r["parse_ok"]:
        return "parse", {}
    if r["pred_n_darts"] != r["gt_n_darts"]:
        return ("count_missing" if r["pred_n_darts"] < r["gt_n_darts"] else "count_extra"), {}
    if score_sample(rec["cal"], r["pred_darts"])["total"] == r["gt_total"]:
        return "cal", {}
    pairs = sorted(r["dart_matches"], key=lambda m: m[1])
    pred = [r["pred_darts"][i] for i, _, _ in pairs]
    pr = score_sample(rec["cal"], pred)["regions"]
    gr = [r["gt_regions"][j] for _, j, _ in pairs]
    ring_bad = sector_bad = False
    adj = []
    for p, g in zip(pr, gr):
        if p == g:
            continue
        (rp, np_), (rg, ng) = ring_num(p), ring_num(g)
        if np_ is not None and ng is not None:
            if np_ == ng:
                ring_bad = True
            elif rp == rg:
                sector_bad = True
                adj.append(adjacent(np_, ng))
            else:
                ring_bad = sector_bad = True
        else:  # bull / miss involved: the radial position is wrong
            ring_bad = True
    extra = {"adjacent": adj}
    if ring_bad and sector_bad:
        return "ring+sector", extra
    if ring_bad:
        return "ring", extra
    if sector_bad:
        return "sector", extra
    return "other", extra


def analyse(exp_dir, labels):
    rows = [json.loads(l) for l in open(os.path.join(exp_dir, "predictions.jsonl"), encoding="utf-8") if l.strip()]
    out = {}
    for sp in sorted({f'{r["dataset"]}_{r["split"]}'.lower() for r in rows}):
        R = [r for r in rows if f'{r["dataset"]}_{r["split"]}'.lower() == sp]
        wrong = [r for r in R if not r["correct"]]
        cats, adj, ex = Counter(), [], {}
        for r in wrong:
            c, e = classify(r, labels[r["id"]])
            cats[c] += 1
            adj += e.get("adjacent", [])
            ex.setdefault(c, []).append(r["id"])
        out[sp] = dict(n=len(R), n_wrong=len(wrong),
                       causes={k: cats[k] for k in sorted(cats, key=lambda k: -cats[k])},
                       causes_pct_of_wrong={k: round(100 * v / len(wrong), 1) for k, v in cats.items()} if wrong else {},
                       sector_errors_adjacent_pct=round(100 * float(np.mean(adj)), 1) if adj else None,
                       examples={k: v[:20] for k, v in ex.items()})
    json.dump(out, open(os.path.join(exp_dir, "error_analysis.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    labels = {r["id"]: r for r in json.load(open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8"))}
    for d in sys.argv[1:]:
        for sp, v in analyse(d, labels).items():
            print(f"{os.path.basename(os.path.normpath(d))} [{sp}] wrong {v['n_wrong']}/{v['n']}: "
                  + ", ".join(f"{k} {v['causes_pct_of_wrong'][k]}%" for k in v["causes"])
                  + f" | adjacent sector errors {v['sector_errors_adjacent_pct']}%")
