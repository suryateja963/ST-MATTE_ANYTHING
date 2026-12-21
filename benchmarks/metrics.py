"""Matte accuracy metrics against a true alpha. All inputs are float32 arrays in 0..1."""
import numpy as np
import cv2


def edge_band(g, radius):
    """Pixels where the true alpha is partial, plus a margin."""
    partial = ((g > 0.01) & (g < 0.99)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(partial, k) > 0


def grad_mag(x, sigma):
    gx = cv2.GaussianBlur(x, (0, 0), sigma, borderType=cv2.BORDER_REPLICATE)
    dx = cv2.Sobel(gx, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    dy = cv2.Sobel(gx, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    return np.hypot(dx, dy)


def connectivity_error(a, g, max_height=1080):
    """Connectivity error after Rhemann et al. (2009), with absolute differences, x1/1000.
    Measures how much of the estimate or the truth is cut off from the main body at each alpha level.
    Computed on a picture of at most 1080 rows to keep it fast."""
    if a.shape[0] > max_height:
        s = max_height / a.shape[0]
        a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    levels = np.linspace(0, 1, 11)
    common = np.minimum(a, g)
    total = 0.0
    for i in range(1, len(levels)):
        m = (common >= levels[i]).astype(np.uint8)
        n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        main = np.zeros(m.shape, bool) if n <= 1 else lab == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        def phi(x):
            d = np.where(main, 0.0, x - levels[i - 1])
            return 1 - d * (d >= 0.15)
        total += float(np.abs(phi(a) - phi(g)).sum())
    return total / 1000.0


def boundary_f1(a, g, tol_px):
    pa, pg = a > 0.5, g > 0.5
    def edge(m):
        m8 = m.astype(np.uint8)
        return (m8 - cv2.erode(m8, np.ones((3, 3), np.uint8))) > 0
    ea, eg = edge(pa), edge(pg)
    if not eg.any() and not ea.any():
        return 1.0
    if not eg.any() or not ea.any():
        return 0.0
    dg = cv2.distanceTransform((~eg).astype(np.uint8), cv2.DIST_L2, 3)
    da = cv2.distanceTransform((~ea).astype(np.uint8), cv2.DIST_L2, 3)
    precision = float((dg[ea] <= tol_px).mean())
    recall = float((da[eg] <= tol_px).mean())
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def frame_metrics(a, g):
    H = g.shape[0]
    band = edge_band(g, max(2, int(0.004 * H)))
    diff = a - g
    out = {
        "sad": float(np.abs(diff).mean() * 1e3),                      # mean absolute error per pixel, x1000
        "mse": float((diff ** 2).mean() * 1e3),                       # mean squared error per pixel, x1000
        "band_sad": float(np.abs(diff[band]).mean() * 1e3) if band.any() else 0.0,   # same, only near edges
        "grad": float(((grad_mag(a, 1.4) - grad_mag(g, 1.4)) ** 2).mean() * 1e3),
        "conn": connectivity_error(a, g),
        "bf1": boundary_f1(a, g, max(2.0, 0.002 * H)),
    }
    return out


def sequence_metrics(alphas, truths):
    """Average of the per-frame metrics, plus temporal error."""
    per = [frame_metrics(a, g) for a, g in zip(alphas, truths)]
    out = {k: float(np.mean([p[k] for p in per])) for k in per[0]}
    if len(alphas) > 1:
        errs = []
        for t in range(1, len(alphas)):
            band = edge_band(truths[t], max(2, int(0.004 * truths[t].shape[0]))) | edge_band(truths[t - 1], max(2, int(0.004 * truths[t].shape[0])))
            d = (alphas[t] - alphas[t - 1]) - (truths[t] - truths[t - 1])
            errs.append(np.abs(d[band]).mean() * 1e3 if band.any() else 0.0)
        out["temporal"] = float(np.mean(errs))          # error of the frame-to-frame change, near edges, x1000
    return out


def iou(a, g):
    pa, pg = a > 0.5, g > 0.5
    u = (pa | pg).sum()
    return 1.0 if u == 0 else float((pa & pg).sum() / u)


def resolution_floor(g_list, size_short):
    """Error caused only by working at `size_short` rows and enlarging back: shrink the truth, enlarge it again, measure."""
    out = []
    for g in g_list:
        H, W = g.shape
        if size_short >= min(H, W):
            out.append(g)
            continue
        s = size_short / min(H, W)
        small = cv2.resize(g, (max(16, int(round(W * s / 16)) * 16), max(16, int(round(H * s / 16)) * 16)), interpolation=cv2.INTER_AREA)
        out.append(cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR))
    return out
