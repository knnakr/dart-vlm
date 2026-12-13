"""Dart scoring from calibration points + dart tips.

The functions BOARD_DICT, get_circle, board_radii, transform and get_dart_scores are copied
from DeepDarts (McNally et al., CVPRW 2021), https://github.com/wmcnally/deep-darts,
file dataset/annotate.py @ commit d064a823f04476b13b036511bbf21be2d541ec68.
Board dimensions are copied from configs/deepdarts_d1.yaml (identical in deepdarts_d2.yaml).

Only changes vs. the original:
  * the yacs `cfg` object is replaced by the BOARD constants below (same values);
  * the `img` branch of transform() (image warping, unused for scoring) is dropped;
  * cv2.getPerspectiveTransform is used when OpenCV is installed, otherwise an equivalent
    NumPy solve (verified identical in E0);
  * wrapper helpers (score_sample, region_to_points, ...) are ours.
Both labels and model predictions are scored with exactly this file.
"""
import numpy as np

try:
    import cv2
    _HAS_CV2 = True
except ImportError:  # pragma: no cover
    _HAS_CV2 = False

# ---------------------------------------------------------------- copied from DeepDarts
# used to convert dart angle to board number
BOARD_DICT = {
    0: '13', 1: '4', 2: '18', 3: '1', 4: '20', 5: '5', 6: '12', 7: '9', 8: '14', 9: '11',
    10: '8', 11: '16', 12: '7', 13: '19', 14: '3', 15: '17', 16: '2', 17: '15', 18: '10', 19: '6'
}

# configs/deepdarts_d1.yaml -> board
BOARD = dict(
    r_board=0.2255,         # radius of full board
    r_double=0.170,         # center bull to outside double wire edge, in m (BDO standard)
    r_treble=0.1074,        # center bull to outside treble wire edge, in m (BDO standard)
    r_outer_bull=0.0159,
    r_inner_bull=0.00635,
    w_double_treble=0.01,   # wire apex to apex for double and treble
)


def _perspective_transform(src, dst):
    if _HAS_CV2:
        return cv2.getPerspectiveTransform(src.astype(np.float32), dst.astype(np.float32))
    return _perspective_transform_np(src, dst)


def _perspective_transform_np(src, dst):
    """NumPy equivalent of cv2.getPerspectiveTransform (4 point pairs, M[2,2] = 1)."""
    A, b = [], []
    for (x, y), (u, v) in zip(src.astype(np.float64), dst.astype(np.float64)):
        A.append([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.append(u)
        A.append([0, 0, 0, x, y, 1, -v * x, -v * y]); b.append(v)
    h = np.linalg.solve(np.array(A), np.array(b))
    return np.append(h, 1.0).reshape(3, 3)


def get_circle(xy):
    c = np.mean(xy[:4], axis=0)
    r = np.mean(np.linalg.norm(xy[:4] - c, axis=-1))
    return c, r


def board_radii(r_d, board=BOARD):
    r_t = r_d * (board['r_treble'] / board['r_double'])  # treble radius, in px
    r_ib = r_d * (board['r_inner_bull'] / board['r_double'])  # inner bull radius, in px
    r_ob = r_d * (board['r_outer_bull'] / board['r_double'])  # outer bull radius, in px
    w_dt = board['w_double_treble'] * (r_d / board['r_double'])  # width of double and treble
    return r_t, r_ob, r_ib, w_dt


def transform(xy, angle=9, M=None):
    if xy.shape[-1] == 3:
        has_vis = True
        vis = xy[:, 2:]
        xy = xy[:, :2]
    else:
        has_vis = False

    if M is None:
        c, r = get_circle(xy)  # not necessarily a circle
        # c is center of 4 calibration points, r is mean distance from center to calibration points
        src_pts = xy[:4].astype(np.float32)
        dst_pts = np.array([
            [c[0] - r * np.sin(np.deg2rad(angle)), c[1] - r * np.cos(np.deg2rad(angle))],
            [c[0] + r * np.sin(np.deg2rad(angle)), c[1] + r * np.cos(np.deg2rad(angle))],
            [c[0] - r * np.cos(np.deg2rad(angle)), c[1] + r * np.sin(np.deg2rad(angle))],
            [c[0] + r * np.cos(np.deg2rad(angle)), c[1] - r * np.sin(np.deg2rad(angle))]
        ]).astype(np.float32)
        M = _perspective_transform(src_pts, dst_pts)

    xyz = np.concatenate((xy, np.ones((xy.shape[0], 1))), axis=-1).astype(np.float32)
    xyz_dst = np.matmul(M, xyz.T).T
    xy_dst = xyz_dst[:, :2] / xyz_dst[:, 2:]

    if has_vis:
        xy_dst = np.concatenate([xy_dst, vis], axis=-1)
    return xy_dst, None, M


def get_dart_scores(xy, board=BOARD, numeric=False):
    valid_cal_pts = xy[:4][(xy[:4, 0] > 0) & (xy[:4, 1] > 0)]
    if xy.shape[0] <= 4 or valid_cal_pts.shape[0] < 4:  # missing calibration point
        return []
    xy, _, _ = transform(xy.copy(), angle=0)
    c, r_d = get_circle(xy)
    r_t, r_ob, r_ib, w_dt = board_radii(r_d, board)
    xy -= c
    angles = np.arctan2(-xy[4:, 1], xy[4:, 0]) / np.pi * 180
    angles = [a + 360 if a < 0 else a for a in angles]  # map to 0-360
    distances = np.linalg.norm(xy[4:], axis=-1)
    scores = []
    for angle, dist in zip(angles, distances):
        if dist > r_d:
            scores.append('0')
        elif dist <= r_ib:
            scores.append('DB')
        elif dist <= r_ob:
            scores.append('B')
        else:
            number = BOARD_DICT[int(angle / 18)]
            if dist <= r_d and dist > r_d - w_dt:
                scores.append('D' + number)
            elif dist <= r_t and dist > r_t - w_dt:
                scores.append('T' + number)
            else:
                scores.append(number)
    if numeric:
        scores = [region_to_points(s) for s in scores]
    return scores
# ---------------------------------------------------------------- end of copied code


def region_to_points(s):
    """'T20'->60, 'D6'->12, '20'->20, 'B'->25, 'DB'->50, '0'->0 (same rule as DeepDarts numeric=True)."""
    s = str(s).strip().upper()
    if 'B' in s:
        return 50 if 'D' in s else 25
    if s.startswith('D') or s.startswith('T'):
        v = int(s[1:])
        return v * 2 if s.startswith('D') else v * 3
    return int(s)


def score_sample(cal, darts, max_darts=3):
    """Score one image. cal: 4x2, darts: Nx2, both in the same coordinate frame
    (normalized 0-1 or pixels; scoring is scale-invariant).
    Returns dict(regions=[...], points=[...], total=int, valid=bool).
    valid=False when calibration is unusable (DeepDarts then yields no scores -> total 0)."""
    cal = np.asarray(cal, dtype=np.float64).reshape(-1, 2)
    darts = np.asarray(darts, dtype=np.float64).reshape(-1, 2)[:max_darts]
    if cal.shape[0] != 4:
        return dict(regions=[], points=[], total=0, valid=False)
    if darts.shape[0] == 0:
        return dict(regions=[], points=[], total=0, valid=True)
    xy = np.concatenate([cal, darts], axis=0)
    # Degenerate calibration (e.g. repeated or collinear predicted points): the homography is singular
    # or yields NaN/inf -> no usable board -> same as DeepDarts with a missing calibration point (total 0).
    try:
        with np.errstate(all="ignore"):
            t, _, _ = transform(xy.copy(), angle=0)
            c, r_d = get_circle(t)
            if not (np.all(np.isfinite(t)) and np.all(np.isfinite(c)) and np.isfinite(r_d) and r_d > 0):
                return dict(regions=[], points=[], total=0, valid=False)
            regions = get_dart_scores(xy)
    except (np.linalg.LinAlgError, ValueError, OverflowError):
        return dict(regions=[], points=[], total=0, valid=False)
    valid = len(regions) > 0
    points = [region_to_points(s) for s in regions]
    return dict(regions=regions, points=points, total=int(sum(points)), valid=valid)


def score_label(rec):
    """Ground-truth score for a labels.json record."""
    return score_sample(rec['cal'], rec['darts'])
