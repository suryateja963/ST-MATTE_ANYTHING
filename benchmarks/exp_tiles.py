"""Experiment: a second, full-resolution matting pass on tiles along the edges of the first matte.

  venv\\Scripts\\python.exe benchmarks\\exp_tiles.py --work <scratch folder> --tiles 768 1280
"""
import argparse, json, os, shutil, sys, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "worker"))
import synth, metrics, ma2_refine
from exp_confidence import solve

KEYS = ["sad", "band_sad", "grad", "bf1", "temporal"]


def choose_tiles(band, size, overlap):
    """Square tiles of `size` pixels covering the pixels in `band`."""
    H, W = band.shape
    ys, xs = np.nonzero(band)
    size = min(size, H, W)
    step = size - overlap
    def starts(lo, hi, limit):
        n = max(1, int(np.ceil((hi - lo - overlap) / step)))
        first = max(0, min(lo, limit - size))
        return sorted({min(first + i * step, limit - size) for i in range(n)})
    out = []
    for y in starts(ys.min(), ys.max() + 1, H):
        for x in starts(xs.min(), xs.max() + 1, W):
            if band[y:y + size, x:x + size].mean() > 0.005:
                out.append((y, x, size))
    return out


def feather(size, ramp):
    r = np.minimum(np.arange(size) + 1, np.arange(size)[::-1] + 1) / float(ramp)
    r = np.clip(r, 0.001, 1).astype(np.float32)
    return np.outer(r, r)


def tile_pass(work, plates, coarse, size):
    """Solve every tile. Returns (list of (tile, alphas)), seconds, number of tiles that could not be solved."""
    H, W = coarse[0].shape
    band = np.zeros((H, W), bool)
    for a in coarse:
        band |= ma2_refine.band_of(a, max(4, H // 270))
    out, failed, t0 = [], 0, time.time()
    for y, x, s in choose_tiles(band, size, size // 8):
        mask = coarse[0][y:y + s, x:x + s] > 0.5
        if mask.mean() < 0.002:
            failed += 1
            continue
        try:
            res, _ = solve(work + "/tile", [p[y:y + s, x:x + s] for p in plates], {"A": mask}, s)
        except RuntimeError:
            failed += 1
            continue
        out.append(((y, x, s), res["A"]))
    return out, time.time() - t0, failed


def merge(coarse, tiles, i, band_radius, weight=1.0, gate=None):
    """Put the tile results into the edge band of the coarse matte for frame i."""
    H, W = coarse[i].shape
    acc = np.zeros((H, W), np.float32); wsum = np.zeros((H, W), np.float32)
    for (y, x, s), alphas in tiles:
        fine = alphas[i]
        if gate is not None:      # throw the tile away if it disagrees where the first pass was certain
            base = coarse[i][y:y + s, x:x + s]
            sure = ~ma2_refine.band_of(base, band_radius * 3)
            if sure.any() and np.abs(fine[sure] - base[sure]).mean() > gate:
                continue
        w = feather(s, s // 8)
        acc[y:y + s, x:x + s] += fine * w; wsum[y:y + s, x:x + s] += w
    band = ma2_refine.band_of(coarse[i], band_radius)
    soft = cv2.GaussianBlur(band.astype(np.float32), (0, 0), band_radius / 3.0) * weight
    soft[wsum == 0] = 0
    fine = acc / np.maximum(wsum, 1e-6)
    return coarse[i] * (1 - soft) + fine * soft


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--tiles", type=int, nargs="+", default=[768, 1280])
    ap.add_argument("--cases", nargs="+", default=["hair", "hair_light", "sheer", "dark_on_dark"])
    a = ap.parse_args()
    H, W = a.height, int(round(a.height * 1.8963 / 2)) * 2
    rows = []
    for case in a.cases:
        shot = synth.make_shot(case, H, W, a.frames)
        plates, truth = shot["plates"], shot["alpha"]["A"]
        coarse = solve(a.work + "/coarse", plates, shot["masks"], 900)[0]["A"]

        def score(name, mats, extra=""):
            m = metrics.sequence_metrics(mats, truth)
            rows.append({"case": case, "method": name, **{k: m[k] for k in KEYS}})
            print("%-13s %-34s SAD %6.2f edgeSAD %6.1f grad %6.3f bF1 %.3f temp %6.1f %s" % (
                case, name, m["sad"], m["band_sad"], m["grad"], m["bf1"], m["temporal"], extra), flush=True)

        score("first pass", coarse)
        rad = max(4, H // 270)
        rgb = [pl[..., ::-1].astype(np.float32) / 255.0 for pl in plates]
        def guided(mats):
            return [ma2_refine.refine_edges(c, m) for c, m in zip(rgb, mats)]
        score("first pass + guided filter", guided(coarse))
        for size in a.tiles:
            tiles, secs, failed = tile_pass(a.work, plates, coarse, size)
            np.savez(os.path.join(a.work, "%s_tiles%d.npz" % (case, size)), coarse=np.stack(coarse).astype(np.float16),
                     **{"t_%d_%d_%d" % k: np.stack(v).astype(np.float16) for k, v in tiles})
            info = "(%d tiles, %d skipped, %.0fs)" % (len(tiles), failed, secs)
            for w in (1.0, 0.65, 0.5, 0.35):
                score("tiles %d weight %.2f" % (size, w), [merge(coarse, tiles, i, rad, w) for i in range(a.frames)], info)
                info = ""
            score("tiles %d weight 0.50 + guided" % size, guided([merge(coarse, tiles, i, rad, 0.5) for i in range(a.frames)]))
        json.dump(rows, open(os.path.join(HERE, "results", "tiles_%dp.json" % a.height), "w"), indent=1)


if __name__ == "__main__":
    main()
