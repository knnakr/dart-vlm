"""Model output -> score / points (guidelines §6 parse rules).

Format A: the first number after `total:`.
Format B: the first valid JSON object; `cal` must be exactly 4 points, otherwise parse error;
          more than 3 darts -> keep the first 3.
B_oracle: the first valid JSON object with `darts`; calibration comes from the labels.
Points may be [x, y], {"x":.., "y":..} or a flat even-length list [x1, y1, x2, y2, ...].
Coordinates are divided by `coord_scale` to get the 0-1 frame of the labels
(1000 for our fine-tune format; zero-shot may need another value, recorded in config).
"""
import json
import re

_TOTAL_RE = re.compile(r"total\s*:\s*(-?\d+)", re.IGNORECASE)
_REGIONS_RE = re.compile(r"darts\s*:\s*(.*?)\s*\|", re.IGNORECASE | re.DOTALL)


def parse_A(text):
    """Return dict(ok, total, regions) ."""
    m = _TOTAL_RE.search(text or "")
    if not m:
        return dict(ok=False, total=None, regions=None, error="no 'total:' number")
    regions = None
    r = _REGIONS_RE.search(text)
    if r:
        body = r.group(1).strip()
        regions = [] if body.lower() == "none" else [s.strip() for s in body.split(",") if s.strip()]
    return dict(ok=True, total=int(m.group(1)), regions=regions, error=None)


def _first_json_object(text):
    dec = json.JSONDecoder()
    for i, ch in enumerate(text or ""):
        if ch == "{":
            try:
                obj, _ = dec.raw_decode(text[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
    return None


def _is_num(c):
    return isinstance(c, (int, float)) and not isinstance(c, bool)


def _points(v):
    if not isinstance(v, list):
        return None
    # tolerate a flat list [x1, y1, x2, y2, ...] (zero-shot 4B writes points this way, log N1)
    if v and len(v) % 2 == 0 and all(_is_num(c) for c in v):
        v = [v[i:i + 2] for i in range(0, len(v), 2)]
    out = []
    for p in v:
        if isinstance(p, dict):  # tolerate {"x":..,"y":..}
            p = [p.get("x"), p.get("y")]
        if (not isinstance(p, (list, tuple)) or len(p) < 2
                or not all(isinstance(c, (int, float)) and not isinstance(c, bool) for c in p[:2])):
            return None
        out.append([float(p[0]), float(p[1])])
    return out


def parse_B(text, coord_scale=1000.0, max_darts=3):
    """Return dict(ok, cal (4x2, 0-1 frame), darts (Nx2, 0-1 frame), error)."""
    obj = _first_json_object(text)
    if obj is None:
        return dict(ok=False, cal=None, darts=None, error="no JSON object")
    cal = _points(obj.get("cal"))
    if cal is None or len(cal) != 4:
        return dict(ok=False, cal=None, darts=None, error="cal is not 4 points")
    darts = _points(obj.get("darts", None))
    if darts is None:
        return dict(ok=False, cal=None, darts=None, error="darts missing or malformed")
    s = float(coord_scale)
    return dict(ok=True,
                cal=[[x / s, y / s] for x, y in cal],
                darts=[[x / s, y / s] for x, y in darts[:max_darts]],
                error=None)


def parse_B_oracle(text, coord_scale=1000.0, max_darts=3):
    obj = _first_json_object(text)
    if obj is None:
        return dict(ok=False, darts=None, error="no JSON object")
    darts = _points(obj.get("darts", None))
    if darts is None:
        return dict(ok=False, darts=None, error="darts missing or malformed")
    s = float(coord_scale)
    return dict(ok=True, darts=[[x / s, y / s] for x, y in darts[:max_darts]], error=None)
