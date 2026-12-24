"""Experiment: how should the artist's mask be prepared before it seeds the model?

  venv\\Scripts\\python.exe benchmarks\\exp_mask.py --work <scratch folder>

Every way of preparing the mask is tried on four kinds of artist mask. The worker itself is not changed: this script
only swaps the prepared masks in memory.
"""
import argparse, contextlib, io, json, os, shutil, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "worker"))
import synth, metrics, ma2_worker as W
from run_baseline import read_matte

KEYS = ["sad", "band_sad", "grad", "bf1", "temporal"]
metrics.connectivity_error = lambda a, g: 0.0       # slow, and not used here


def disc(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def artist_masks(alpha, thr):
    """alpha (0..1, float32) of the mask frame -> masks as an artist might deliver them, all float 0..1."""
    H = alpha.shape[0]
    k = max(3, int(round(H * 0.008)) | 1)
    exact = (alpha > thr).astype(np.float32)
    solid = cv2.morphologyEx(exact, cv2.MORPH_CLOSE, disc(4 * k))        # roto shapes do not follow single strands
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, disc(2 * k))
    holes = exact.copy()                             # pinholes and thin cracks, as in a rough key or a painted mask
    rng = np.random.default_rng(0)
    ys, xs = np.nonzero(exact)
    for i in rng.integers(0, len(ys), 400):
        cv2.circle(holes, (int(xs[i]), int(ys[i])), int(rng.integers(1, 4)), 0, -1)
    for i in rng.integers(0, len(ys), 12):
        dx, dy = rng.integers(-H // 12, H // 12, 2)
        cv2.line(holes, (int(xs[i]), int(ys[i])), (int(xs[i] + dx), int(ys[i] + dy)), 0, 4)
    return {"holes": holes, "exact": exact, "loose": cv2.dilate(solid, disc(2 * k)), "tight": cv2.erode(solid, disc(k)),
            "soft": np.maximum(cv2.GaussianBlur(solid, (0, 0), k / 2.0), 0)}


def closing(m, dilate, erode):
    if dilate > 0:
        m = cv2.dilate(m, disc(dilate))
    return cv2.erode(m, disc(erode)) if erode > 0 else m


def prepare(m, method, h, w):
    hard = (m > 0.5).astype(np.float32)
    s = m.shape[0] / float(h)                        # plate pixels per process pixel
    near = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_NEAREST)
    area = lambda x: cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA)
    n = lambda px: max(1, int(round(px * s)))
    return {
        "current (10/10, hard)": lambda: near(closing(hard, 10, 10)),
        "no clean-up": lambda: near(hard),
        "10/10 at process size": lambda: near(closing(hard, n(10), n(10))),
        "4/4 at process size": lambda: near(closing(hard, n(4), n(4))),
        "10/10, smooth shrink": lambda: area(closing(hard, 10, 10)),
        "no clean-up, smooth shrink": lambda: area(hard),
        "fill pinholes only": lambda: near(W.prepare_mask((hard * 255).astype(np.uint8), 10, 10, True) / np.float32(255)),
        "keep soft values": lambda: area(m),
        "shrink 10": lambda: near(closing(hard, 0, n(10))),
        "shrink 20": lambda: near(closing(hard, 0, n(20))),
    }[method]()


STYLES = ["exact", "loose", "tight", "soft", "holes"]
METHODS = ["current (10/10, hard)", "no clean-up", "10/10 at process size", "4/4 at process size", "10/10, smooth shrink",
           "no clean-up, smooth shrink", "fill pinholes only", "keep soft values", "shrink 10", "shrink 20"]
SHORT = ["current (10/10, hard)", "no clean-up", "keep soft values", "shrink 10", "shrink 20"]


def report(rows, methods):
    print("change against the current setting (edge SAD / gradient error / temporal error, negative is better)")
    for style in [x for x in STYLES if any(r["mask"] == x for r in rows)] + [None]:
        print("--", style or "all masks")
        for method in methods:
            out = []
            for k in ("band_sad", "grad", "temporal"):
                get = lambda mm: {(r["case"], r["seed"], r["mask"]): r[k] for r in rows if r["method"] == mm and style in (None, r["mask"])}
                b, v = get(methods[0]), get(method)
                b = {q: b[q] for q in b if q in v}          # only where both were tried
                if not b:
                    break
                out.append(100 * np.mean([v[q] / b[q] - 1 for q in b]))
                if k == "band_sad":
                    wins, worst = sum(v[q] < b[q] for q in b), 100 * max(v[q] / b[q] - 1 for q in b)
            if b:
                print("%-28s %+6.1f%% %+6.1f%% %+6.1f%%   better in %d of %d, worst case %+.1f%%" % (method, *out, wins, len(b), worst))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work")
    ap.add_argument("--summary", nargs="+", help="only print the table for these result files (parts run side by side)")
    ap.add_argument("--tag", default="", help="added to the result file name")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--cases", nargs="+", default=["hair", "hair_light", "motion_blur", "dark_on_dark", "sheer"])
    ap.add_argument("--styles", nargs="+", default=STYLES, choices=STYLES)
    ap.add_argument("--methods", nargs="+", default=SHORT, choices=METHODS)
    a = ap.parse_args()
    if a.summary:
        return report([r for f in a.summary for r in json.load(open(f))], a.methods)
    H, Wd = a.height, int(round(a.height * a.aspect / 2)) * 2

    import matanyone2.utils.get_default_model as gm    # load the network once for all runs
    real, cache = gm.get_matanyone2_model, {}
    gm.get_matanyone2_model = lambda ckpt, device: cache.setdefault("m", None) or cache.update(m=real(ckpt, device)) or cache["m"]

    real_preflight, prepared = W.preflight, {}

    def preflight(job):
        masks, size, internal, out_size, out_dir = real_preflight(job)
        m = prepare(prepared["mask"], prepared["method"], *internal)
        return {k: m * 255.0 for k in masks}, size, internal, out_size, out_dir
    W.preflight = preflight

    rows = []
    for case in a.cases:
        thr = 0.05 if case == "sheer" else 0.5
        for seed in a.seeds:
            shot = synth.make_shot(case, H, Wd, a.frames, seed=seed)
            truth = shot["alpha"]["A"]
            d = os.path.join(a.work, "mask")
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d + "/src")
            for i, p in enumerate(shot["plates"]):
                cv2.imwrite("%s/src/s.%04d.png" % (d, i), p)
            for style, m in artist_masks(truth[0], thr).items():
                if style not in a.styles:
                    continue
                cv2.imwrite(d + "/mask.png", (m > 0.5).astype(np.uint8) * 255)
                done = {}
                for method in a.methods:
                    prepared.update(mask=m, method=method)
                    job = {"frames": "src/s.%04d.png", "first": 0, "last": a.frames - 1, "out": "m/m.%04d.exr",
                           "people": [{"name": "A", "masks": {"0": "mask.png"}}], "max_size": 900}
                    json.dump(job, open(d + "/job.json", "w"))
                    with contextlib.redirect_stdout(io.StringIO()):
                        W.run(W.load_job(W.parse_args(["--job", d + "/job.json"])))
                    mats = [read_matte("%s/m/m.%04d.exr" % (d, i), ["A"])["A"] for i in range(a.frames)]
                    r = metrics.sequence_metrics(mats, truth)
                    done[method] = r["band_sad"]
                    rows.append({"case": case, "seed": seed, "mask": style, "method": method, **{k: r[k] for k in KEYS}})
                print(case, seed, style, " ".join("%.1f" % done[x] for x in a.methods), flush=True)
            json.dump(rows, open(os.path.join(HERE, "results", "mask_%dp%s.json" % (H, a.tag)), "w"), indent=1)

    report(rows, a.methods)

if __name__ == "__main__":
    main()
