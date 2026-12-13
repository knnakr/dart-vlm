"""Draw labels on images to verify label format (guidelines §2.3) and scoring geometry.

Draws: calibration points (green, numbered 1-4), dart tips (red, numbered by label order,
with the region from scoring.py), and the board model (rings + sector wires) projected back
into the image through the inverse homography used for scoring.

Usage: python tools/visual_check.py [--ids id1 id2 ...] [--n 16] [--out figures/visual_check]
"""
import argparse
import json
import os
import random
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import scoring  # noqa: E402

IMG_ROOT = os.path.join(ROOT, "data", "cropped_images", "800")


def board_overlay(cal_px):
    """Return polylines (in image px) of the board model implied by the 4 calibration points."""
    xy = np.asarray(cal_px, dtype=np.float64)
    xy_t, _, M = scoring.transform(xy.copy(), angle=0)
    c, r_d = scoring.get_circle(xy_t)
    r_t, r_ob, r_ib, w_dt = scoring.board_radii(r_d)
    Minv = np.linalg.inv(M)

    def back(pts):
        pts = np.asarray(pts)
        h = np.concatenate([pts, np.ones((len(pts), 1))], axis=1) @ Minv.T
        return h[:, :2] / h[:, 2:]

    lines = []
    th = np.linspace(0, 2 * np.pi, 180)
    for r in [r_d, r_d - w_dt, r_t, r_t - w_dt, r_ob, r_ib]:
        lines.append(back(np.stack([c[0] + r * np.cos(th), c[1] + r * np.sin(th)], 1)))
    for k in range(20):  # sector wires every 18 deg, from outer bull to double ring
        a = np.deg2rad(k * 18)
        p = [[c[0] + r_ob * np.cos(a), c[1] - r_ob * np.sin(a)], [c[0] + r_d * np.cos(a), c[1] - r_d * np.sin(a)]]
        lines.append(back(p))
    return lines


def draw_record(rec, pred=None):
    img = Image.open(os.path.join(IMG_ROOT, rec["folder"], rec["name"])).convert("RGB")
    W, H = img.size
    d = ImageDraw.Draw(img)
    cal = np.array(rec["cal"]) * [W, H]
    darts = np.array(rec["darts"]).reshape(-1, 2) * [W, H]
    for line in board_overlay(cal):
        d.line([tuple(p) for p in line], fill=(255, 255, 0), width=1)
    for i, (x, y) in enumerate(cal):
        d.ellipse([x - 5, y - 5, x + 5, y + 5], outline=(0, 255, 0), width=2)
        d.text((x + 7, y - 7), str(i + 1), fill=(0, 255, 0))
    sc = scoring.score_label(rec)
    for i, (x, y) in enumerate(darts):
        xc, yc = min(max(x, 3), W - 4), min(max(y, 3), H - 4)  # keep visible if outside crop
        d.ellipse([xc - 4, yc - 4, xc + 4, yc + 4], outline=(255, 0, 0), width=2)
        lab = sc["regions"][i] if i < len(sc["regions"]) else "?"
        d.text((xc + 7, yc), f"{i + 1}:{lab}", fill=(255, 60, 60))
    d.rectangle([0, 0, W, 16], fill=(0, 0, 0))
    d.text((4, 2), f"{rec['id']}  [{rec['dataset']}/{rec['split']}]  total={sc['total']}", fill=(255, 255, 255))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "visual_check"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    labels = json.load(open(os.path.join(ROOT, "data", "labels.json"), encoding="utf-8"))
    by_id = {r["id"]: r for r in labels}
    if args.ids:
        recs = [by_id[i] for i in args.ids]
    else:
        rng = random.Random(args.seed)
        d1 = [r for r in labels if r["dataset"] == "d1"]
        d2 = [r for r in labels if r["dataset"] == "d2"]
        outside = [r for r in labels if any(not (0 <= v <= 1) for p in r["darts"] for v in p)]
        empty = [r for r in labels if not r["darts"]]
        recs = rng.sample(d1, 6) + rng.sample(d2, 6) + rng.sample(outside, 3) + rng.sample(empty, 1)
        recs = recs[: args.n]
    os.makedirs(args.out, exist_ok=True)
    tiles = []
    for rec in recs:
        im = draw_record(rec)
        im.save(os.path.join(args.out, rec["id"].replace("/", "__")))
        tiles.append(im.resize((400, 400)))
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * 400, rows * 400))
    for i, t in enumerate(tiles):
        sheet.paste(t, ((i % cols) * 400, (i // cols) * 400))
    sheet.save(os.path.join(args.out, "contact_sheet.jpg"), quality=90)
    print("wrote", len(tiles), "images to", args.out)


if __name__ == "__main__":
    main()
