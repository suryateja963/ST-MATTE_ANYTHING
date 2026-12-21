"""Compare ways of getting more edge detail at 4K: larger process size, and plate-guided refinement.

  venv\\Scripts\\python.exe benchmarks\\exp_refine.py --work <scratch folder>
"""
import argparse, json, os, shutil, subprocess, sys, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "worker"))
import synth, metrics, ma2_refine
from run_baseline import read_matte, ROOT

CASES = ["hair", "hair_light", "motion_blur", "sheer", "dark_on_dark", "grain_jpeg"]
KEYS = ["sad", "band_sad", "grad", "bf1", "temporal"]


def refine_with(plate_bgr8, alpha, r, eps, band_radius, sub=2):
    plate = plate_bgr8[..., ::-1].astype(np.float32) / 255.0
    g = ma2_refine.guided_colour(plate, alpha, r, eps, sub)
    band = ma2_refine.band_of(alpha, band_radius)
    out = alpha.copy()
    out[band] = g[band]
    return out


def solve(d, frames, size):
    job = {"frames": "src/s.%04d.png", "first": 0, "last": frames - 1, "people": [{"name": "A", "masks": {"0": "mask.png"}}],
           "out": "m%d/m.%%04d.exr" % size, "max_size": size, "colorspace": "srgb"}
    json.dump(job, open(d + "/job%d.json" % size, "w"))
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "worker", "ma2_worker.py"), "--job", d + "/job%d.json" % size],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    done = [l for l in r.stdout.splitlines() if l.startswith("DONE")]
    if r.returncode:
        return None, (r.stdout + r.stderr)[-300:], 0
    return [read_matte("%s/m%d/m.%04d.exr" % (d, size, i), ["A"])["A"] for i in range(frames)], done[-1], time.time() - t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--height", type=int, default=2160)
    ap.add_argument("--sizes", type=int, nargs="+", default=[900, 1440])
    a = ap.parse_args()
    H, W = a.height, int(round(a.height * 1.8963 / 2)) * 2
    out = []
    for case in CASES:
        d = os.path.join(a.work, case)
        os.makedirs(d + "/src", exist_ok=True)
        shot = synth.make_shot(case, H, W, a.frames)
        for i, p in enumerate(shot["plates"]):
            cv2.imwrite("%s/src/s.%04d.png" % (d, i), p)
        cv2.imwrite(d + "/mask.png", shot["masks"]["A"].astype(np.uint8) * 255)
        truth = shot["alpha"]["A"]

        def score(name, mats, seconds):
            m = metrics.sequence_metrics(mats, truth)
            row = {"case": case, "method": name, "seconds": round(seconds, 2), **{k: m[k] for k in KEYS}}
            out.append(row)
            print("%-12s %-28s SAD %6.2f edgeSAD %6.1f grad %6.3f bF1 %.3f temp %6.1f  (%.1fs)" % (
                case, name, row["sad"], row["band_sad"], row["grad"], row["bf1"], row["temporal"], seconds), flush=True)

        mats = {}
        for size in a.sizes:
            res, info, secs = solve(d, a.frames, size)
            if res is None:
                print(case, size, "FAILED", info, flush=True)
                out.append({"case": case, "method": "size %d" % size, "error": info})
                continue
            mats[size] = res
            print(case, size, info, flush=True)
            score("size %d, bilinear" % size, res, secs)
        base = mats.get(900)
        if base is None:
            continue
        for label, r, eps, band in (("gf r=4 eps=1e-4", 4, 1e-4, 6), ("gf r=8 eps=1e-4", 8, 1e-4, 8),
                                    ("gf r=8 eps=1e-3", 8, 1e-3, 8), ("gf r=16 eps=1e-3", 16, 1e-3, 12),
                                    ("gf r=8 eps=1e-5", 8, 1e-5, 8)):
            t = time.time()
            res = [refine_with(shot["plates"][i], base[i], r, eps, band) for i in range(a.frames)]
            score("900 + " + label, res, (time.time() - t))
        shutil.rmtree(d, ignore_errors=True)
    json.dump(out, open(os.path.join(HERE, "results", "refine_%dp.json" % a.height), "w"), indent=1)


if __name__ == "__main__":
    main()
