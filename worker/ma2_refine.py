"""
Optional finishing steps for the worker, applied to the matte after it has been enlarged to plate size.

  refine_edges: a colour guided filter (He et al.) that uses the full-resolution plate to sharpen the alpha
                near edges. Pixels away from an edge are left exactly as they were.
  uncertainty:  where the matte is most likely to be wrong, as a 0..1 map.

Both were chosen by measurement on the synthetic test set (see BENCHMARKS.md).
"""
import numpy as np
import cv2


def box(x, r):
    # double precision: the variances below are small differences of large sums, and in single precision
    # they came out as rubbish (not-a-number pixels on 4K frames)
    return cv2.boxFilter(x, cv2.CV_64F, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guided_colour(plate, alpha, r, eps, sub=1):
    """Colour guided filter (He et al. 2010), optionally "fast": fit at 1/sub size, apply at full size.
    plate: float32 (H, W, 3) in 0..1, alpha: float32 (H, W)."""
    H, W = alpha.shape
    I, p, rr = plate, alpha, r
    if sub > 1:
        I = cv2.resize(plate, (W // sub, H // sub), interpolation=cv2.INTER_AREA)
        p = cv2.resize(alpha, (W // sub, H // sub), interpolation=cv2.INTER_AREA)
        rr = max(1, r // sub)
    I, p = I.astype(np.float64), p.astype(np.float64)
    mI = [box(I[..., i], rr) for i in range(3)]
    mp = box(p, rr)
    cov = [box(I[..., i] * p, rr) - mI[i] * mp for i in range(3)]
    v = {}
    for i in range(3):
        for j in range(i, 3):
            v[i, j] = box(I[..., i] * I[..., j], rr) - mI[i] * mI[j] + (eps if i == j else 0.0)
    a00, a01, a02, a11, a12, a22 = v[0, 0], v[0, 1], v[0, 2], v[1, 1], v[1, 2], v[2, 2]
    c00 = a11 * a22 - a12 * a12; c01 = a02 * a12 - a01 * a22; c02 = a01 * a12 - a02 * a11
    c11 = a00 * a22 - a02 * a02; c12 = a01 * a02 - a00 * a12; c22 = a00 * a11 - a01 * a01
    det = a00 * c00 + a01 * c01 + a02 * c02
    A0 = (c00 * cov[0] + c01 * cov[1] + c02 * cov[2]) / det
    A1 = (c01 * cov[0] + c11 * cov[1] + c12 * cov[2]) / det
    A2 = (c02 * cov[0] + c12 * cov[1] + c22 * cov[2]) / det
    b = mp - A0 * mI[0] - A1 * mI[1] - A2 * mI[2]
    A0, A1, A2, b = [box(x, rr).astype(np.float32) for x in (A0, A1, A2, b)]
    if sub > 1:
        A0, A1, A2, b = [cv2.resize(x, (W, H), interpolation=cv2.INTER_LINEAR) for x in (A0, A1, A2, b)]
    out = np.clip(A0 * plate[..., 0] + A1 * plate[..., 1] + A2 * plate[..., 2] + b, 0, 1).astype(np.float32)
    bad = ~np.isfinite(out)          # should not happen; if it does, keep the unrefined value
    out[bad] = alpha[bad]
    return out


def band_of(alpha, radius):
    """Where the matte is uncertain or near an edge: partial pixels of the upsampled alpha, widened."""
    partial = ((alpha > 0.02) & (alpha < 0.98)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.dilate(partial, k) > 0


def refine_edges(plate, alpha, sub=2):
    """plate: float32 sRGB (H, W, 3) at the same size as alpha. Settings scale with the picture height."""
    r = max(2, int(round(8 * alpha.shape[0] / 2160)))
    band = band_of(alpha, r)
    out = alpha.copy()
    rows, cols = np.flatnonzero(band.any(1)), np.flatnonzero(band.any(0))
    if not len(rows):
        return out
    pad = 2 * r + 2 * sub          # the filter looks this far around a pixel
    y0, x0 = max(0, rows[0] - pad) // sub * sub, max(0, cols[0] - pad) // sub * sub
    y1 = min(alpha.shape[0], y0 + (rows[-1] + pad + 1 - y0 + sub - 1) // sub * sub)
    x1 = min(alpha.shape[1], x0 + (cols[-1] + pad + 1 - x0 + sub - 1) // sub * sub)
    crop = (slice(y0, y1), slice(x0, x1))       # only the box around the edges is filtered
    g = guided_colour(plate[crop], alpha[crop], r, 1e-5, sub)
    out[crop][band[crop]] = g[band[crop]]
    return out


def uncertainty(alphas):
    """One map per person: partly transparent pixels, and pixels that another person's matte also claims.

    The second term is what catches one person's matte jumping onto another. Neither term can see a mistake
    the model is sure about, for example a see-through cape treated as background."""
    out = []
    for i, a in enumerate(alphas):
        u = 4 * a * (1 - a)
        others = [b for j, b in enumerate(alphas) if j != i]
        if others:
            u = np.maximum(u, np.minimum(a, np.max(np.stack(others), axis=0)))
        out.append(np.clip(u, 0, 1))
    return out
