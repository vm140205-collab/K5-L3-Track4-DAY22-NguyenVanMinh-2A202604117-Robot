"""Depth metrics (KITTI / monodepth2 protocol) and least-squares scale/shift alignment.

Same definitions as the Track 4 robot simulator `track4-sim-resources`
(labs/car_data/depth.py and labs/leg_g1/depth_metrics.py).
"""
import numpy as np

MIN_DEPTH, MAX_DEPTH = 1e-3, 80.0


def valid_mask(gt, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    gt = np.asarray(gt, float)
    with np.errstate(invalid="ignore"):
        return np.isfinite(gt) & (gt > min_depth) & (gt < max_depth)


def depth_metrics(pred, gt, median_scaling=True, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """Compare a predicted depth map with ground truth on valid GT pixels.

    Valid GT pixel: finite and min_depth < gt < max_depth (0 or NaN = no GT).
    Steps (monodepth2): clip pred to >= min_depth; if median_scaling, multiply pred by
    scale = median(gt) / median(pred); clip pred to [min_depth, max_depth] AFTER scaling.
    Returns abs_rel, sq_rel, rmse, delta1, delta2, delta3 (ratio max(p/g, g/p) < 1.25**k),
    scale (1.0 when median_scaling is False) and pixels (number of valid pixels).
    Raises ValueError for shape mismatch, no valid pixel, or non-finite pred on a valid pixel.
    """
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    mask = valid_mask(gt, min_depth, max_depth)
    g, p = gt[mask], pred[mask]
    if p.size == 0 or not np.isfinite(p).all():
        raise ValueError("no valid GT pixels or non-finite prediction")

    p = np.clip(p, min_depth, None)
    scale = np.median(g) / np.median(p) if median_scaling else 1.0
    p = np.clip(p * scale, min_depth, max_depth)

    err = p - g
    ratio = np.maximum(p / g, g / p)
    return {
        "abs_rel": np.mean(np.abs(err) / g),
        "sq_rel":  np.mean(err ** 2 / g),
        "rmse":    np.sqrt(np.mean(err ** 2)),
        "delta1":  np.mean(ratio < 1.25 ** 1),
        "delta2":  np.mean(ratio < 1.25 ** 2),
        "delta3":  np.mean(ratio < 1.25 ** 3),
        "scale": float(scale),
        "pixels": p.size,
    }


def fit_scale_shift(pred, gt, space="depth", min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """Least-squares scale s and shift t on valid GT pixels, then return the aligned DEPTH map.

    space='depth':     minimise sum (s * pred + t - gt)^2;       aligned = s * pred + t
    space='disparity': minimise sum (s * pred + t - 1 / gt)^2;   aligned = 1 / (s * pred + t)
    (pred is then an affine-invariant inverse depth, the output of relative models such as
    MiDaS / Depth Anything V2 relative.)
    Aligned depth is clipped to [min_depth, max_depth] (disparity to [1/max_depth, 1/min_depth]).
    Returns (aligned, s, t). If pred is constant on valid pixels, s = 1 and t = mean(target - pred).
    Raises ValueError for an unknown space or no valid pixel.
    """
    if space not in ("depth", "disparity"):
        raise ValueError("unknown alignment space")

    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    mask = valid_mask(gt, min_depth, max_depth) & np.isfinite(pred)
    x, g = pred[mask], gt[mask]
    if x.size == 0:
        raise ValueError("no valid pixels to fit")

    target = g if space == "depth" else 1.0 / g
    if np.all(x == x[0]):
        s, t = 1.0, np.mean(target - x)
    else:
        A = np.column_stack((x, np.ones_like(x)))
        s, t = np.linalg.lstsq(A, target, rcond=None)[0]

    q = s * pred + t
    if space == "disparity":
        aligned = 1.0 / np.clip(q, 1.0 / max_depth, 1.0 / min_depth)
    else:
        aligned = np.clip(q, min_depth, max_depth)
    return aligned, float(s), float(t)


def evaluate_all(pred, gt, kind):
    """Score one prediction with every alignment rule (provided).

    kind='depth' (metric or depth-like output) or 'disparity' (relative inverse depth).
    A disparity output is first inverted (1 / pred) for the 'none' and 'median' rows.
    """
    if kind not in ("depth", "disparity"):
        raise ValueError("kind must be 'depth' or 'disparity'")
    pred = np.asarray(pred, float)
    inverted = 1 / np.clip(pred, 1e-6, None)
    as_depth = inverted if kind == "disparity" else pred
    as_disparity = pred if kind == "disparity" else inverted
    rows = {"none": depth_metrics(as_depth, gt, median_scaling=False),
            "median": depth_metrics(as_depth, gt, median_scaling=True)}
    for space, source in (("depth", as_depth), ("disparity", as_disparity)):
        aligned, scale, shift = fit_scale_shift(source, gt, space)
        row = depth_metrics(aligned, gt, median_scaling=False)
        row.update(scale=scale, shift=shift)
        rows[f"lsq_{space}"] = row
    return rows


def xyz_error(pred, gt, K, min_depth=MIN_DEPTH, max_depth=MAX_DEPTH):
    """3D Euclidean error (metres) between the points back-projected from pred and from gt.

    Both points of pixel (v, u) lie on the same ray r = ((u - cx) / fx, (v - cy) / fy, 1), so
    |P_pred - P_gt| = |pred - gt| * ||r||. Scored on valid GT pixels (see valid_mask) where pred is
    finite. Returns {"xyz_median_m", "xyz_p95_m", "pixels"}; raises ValueError for a shape
    mismatch or when no pixel can be scored.
    """
    pred = np.asarray(pred, dtype=float)
    gt = np.asarray(gt, dtype=float)
    if pred.shape != gt.shape:
        raise ValueError("pred and gt must have the same shape")

    mask = valid_mask(gt, min_depth, max_depth) & np.isfinite(pred)
    v, u = np.nonzero(mask)
    if u.size == 0:
        raise ValueError("no valid pixels to score")

    rx = (u - K[0, 2]) / K[0, 0]
    ry = (v - K[1, 2]) / K[1, 1]
    ray_len = np.sqrt(rx ** 2 + ry ** 2 + 1.0)
    err_m = np.abs(pred[mask] - gt[mask]) * ray_len

    return {
        "xyz_median_m": float(np.median(err_m)),
        "xyz_p95_m": float(np.percentile(err_m, 95)),
        "pixels": u.size,
    }
