"""All prompt templates and training-target builders (single place, guidelines §6).

Zero-shot and fine-tuning use the same prompt text. Every result file records PROMPT_VERSION.
v1 = verbatim from the guidelines (§6.1 / §6.2).
v2 = the one allowed revision after the 20-image val probes (log N1): "at most 3 darts" + an explicit
     JSON example for B (zero-shot 2B/4B wrote flat number lists instead of [x, y] pairs).
"""
import json

import numpy as np

PROMPT_VERSION = "v2"  # default; v1 kept for the v1-vs-v2 comparison

PROMPT_A = (
    "This is a photo of a steel-tip dartboard. For every dart stuck in the board, give its region "
    "(e.g. T20 = treble 20, D6 = double 6, 20 = single 20, B = outer bull 25, DB = bullseye 50, "
    "0 = outside). Then give the total.\n"
    "Answer exactly in this format: darts: <r1>, <r2>, <r3> | total: <number>\n"
    "If there are no darts, answer: darts: none | total: 0"
)

PROMPT_B = (
    "This is a photo of a steel-tip dartboard. Return JSON with:\n"
    "\"cal\": the 4 calibration points on the outer edge of the double ring, in this order: "
    "[boundary 5/20 (top), boundary 17/3 (bottom), boundary 8/11 (left), boundary 13/6 (right)];\n"
    "\"darts\": the tip of every dart stuck in the board.\n"
    "Use integer coordinates in [0, 1000] relative to image width and height."
)

# A2 (oracle calibration): ground-truth calibration points are given, the model returns only dart tips.
PROMPT_B_ORACLE = (
    "This is a photo of a steel-tip dartboard. The 4 calibration points on the outer edge of the "
    "double ring are, in integer coordinates in [0, 1000] relative to image width and height: "
    "boundary 5/20 (top) {c0}, boundary 17/3 (bottom) {c1}, boundary 8/11 (left) {c2}, "
    "boundary 13/6 (right) {c3}.\n"
    "Return JSON with \"darts\": the tip of every dart stuck in the board, "
    "in the same integer coordinates."
)

# ---- v2 (frozen after the N2 check): same task text + output-format help
PROMPT_A_V2 = PROMPT_A.replace("For every dart stuck in the board,", "For every dart stuck in the board (at most 3),")

_B_FORMAT = ("\nEach point is [x, y]. Answer only with JSON in this form:\n"
             '{"cal": [[x, y], [x, y], [x, y], [x, y]], "darts": [[x, y], ...]}\n'
             'There are at most 3 darts; if there are none, use "darts": [].')
PROMPT_B_V2 = PROMPT_B + _B_FORMAT

PROMPT_B_ORACLE_V2 = PROMPT_B_ORACLE + (
    "\nEach point is [x, y]. Answer only with JSON in this form: "
    '{{"darts": [[x, y], ...]}} (at most 3 darts; if there are none, use "darts": []).')

PROMPT_SETS = {
    "v1": {"A": PROMPT_A, "B": PROMPT_B, "B_oracle": PROMPT_B_ORACLE},
    "v2": {"A": PROMPT_A_V2, "B": PROMPT_B_V2, "B_oracle": PROMPT_B_ORACLE_V2},
}
PROMPTS = PROMPT_SETS[PROMPT_VERSION]

COORD_SCALE = 1000  # fine-tune target grid: label (0-1) x 1000, rounded, clipped to [0, 1000]


def sort_darts(darts):
    """Deterministic visual order for targets: top-to-bottom (y), then left-to-right (x).
    Labels are stored in throw order, which is not visible in a single photo (see log S2)."""
    darts = [list(p) for p in darts]
    return sorted(darts, key=lambda p: (p[1], p[0]))


def to_grid(p, scale=COORD_SCALE):
    return [int(np.clip(round(p[0] * scale), 0, scale)), int(np.clip(round(p[1] * scale), 0, scale))]


def target_A(rec):
    from scoring import score_sample
    darts = sort_darts(rec["darts"])
    s = score_sample(rec["cal"], darts)
    if not darts:
        return "darts: none | total: 0"
    return f"darts: {', '.join(s['regions'])} | total: {s['total']}"


def _pts(pts):
    return "[" + ",".join(f"[{x},{y}]" for x, y in pts) + "]"


def target_B(rec, scale=COORD_SCALE):
    cal = [to_grid(p, scale) for p in rec["cal"]]
    darts = [to_grid(p, scale) for p in sort_darts(rec["darts"])]
    return f'{{"cal": {_pts(cal)}, "darts": {_pts(darts)}}}'


def target_B_oracle(rec, scale=COORD_SCALE):
    darts = [to_grid(p, scale) for p in sort_darts(rec["darts"])]
    return f'{{"darts": {_pts(darts)}}}'


def build_prompt(fmt, rec=None, scale=COORD_SCALE, version=None):
    prompts = PROMPT_SETS[version or PROMPT_VERSION]
    if fmt == "B_oracle":
        c = [to_grid(p, scale) for p in rec["cal"]]
        return prompts["B_oracle"].format(**{f"c{i}": json.dumps(c[i]).replace(" ", "") for i in range(4)})
    return prompts[fmt]


def build_target(fmt, rec):
    return {"A": target_A, "B": target_B, "B_oracle": target_B_oracle}[fmt](rec)
