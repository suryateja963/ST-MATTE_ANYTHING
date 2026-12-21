"""Which signal best tells where the matte is wrong? Each candidate is scored against the true error.

  venv\\Scripts\\python.exe benchmarks\\exp_confidence.py --work <scratch folder>
"""
import argparse, json, os, shutil, subprocess, sys, time
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth
from run_baseline import read_matte, ROOT

CASES = ["hair", "sheer", "glass", "motion_blur", "overlap", "dark_on_dark"]


def solve(d, plates, masks, size):
    os.makedirs(d + "/src", exist_ok=True)
    for i, p in enumerate(plates):
        cv2.imwrite("%s/src/s.%04d.png" % (d, i), p)
    people = []
    for n, m in masks.items():
        cv2.imwrite("%s/mask_%s.png" % (d, n), m.astype(np.uint8) * 255)
        people.append({"name": n, "masks": {"0": "mask_%s.png" % n}})
    job = {"frames": "src/s.%04d.png", "first": 0, "last": len(plates) - 1, "people": people, "out": "m/m.%04d.exr",
           "max_size": size, "colorspace": "srgb"}
    json.dump(job, open(d + "/job.json", "w"))
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "worker", "ma2_worker.py"), "--job", d + "/job.json"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode:
        raise RuntimeError((r.stdout + r.stderr)[-300:])
    mats = [read_matte("%s/m/m.%04d.exr" % (d, i), list(masks)) for i in range(len(plates))]
    shutil.rmtree(d, ignore_errors=True)
    return {n: [m[n] for m in mats] for n in masks}, time.time() - t


def auc(score, label):
    """Chance that a wrong pixel gets a higher score than a right one (0.5 = useless, 1 = perfect)."""
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    _, start, count = np.unique(s, return_index=True, return_counts=True)
    ranks = np.repeat(start + (count + 1) / 2.0, count)
    r = np.empty(len(s)); r[order] = ranks
    n1 = label.sum(); n0 = len(label) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--frames", type=int, default=16)
    ap.add_argument("--height", type=int, default=1080)
    a = ap.parse_args()
    H, W, N = a.height, int(round(a.height * 16 / 9 / 2)) * 2, a.frames
    rng = np.random.default_rng(0)
    out = []
    for case in CASES:
        shot = synth.make_shot(case, H, W, N)
        fwd, t_fwd = solve(a.work + "/f", shot["plates"], shot["masks"], 900)
        # mirrored solve: same shot flipped left-right
        flip, t_flip = solve(a.work + "/m", [p[:, ::-1] for p in shot["plates"]], {n: m[:, ::-1] for n, m in shot["masks"].items()}, 900)
        # reverse solve: play the shot backwards, starting from the forward result on the last frame
        rev, t_rev = solve(a.work + "/r", shot["plates"][::-1], {n: fwd[n][-1] > 0.5 for n in shot["names"]}, 900)
        scores = {"softness": [], "jitter": [], "mirror": [], "reverse": [], "mirror+reverse": []}
        labels = []
        for n in shot["names"]:
            for i in range(N):
                est, g = fwd[n][i], shot["alpha"][n][i]
                region = cv2.dilate(((g > 0.02) | (est > 0.02)).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
                idx = np.flatnonzero(region)
                idx = rng.choice(idx, min(len(idx), 4000), replace=False)
                pick = lambda x: x.reshape(-1)[idx]
                labels.append(pick(np.abs(est - g)) > 0.25)
                mirror = np.abs(est - flip[n][i][:, ::-1])
                reverse = np.abs(est - rev[n][N - 1 - i])
                scores["softness"].append(pick(4 * est * (1 - est)))
                scores["jitter"].append(pick(np.abs(est - fwd[n][max(i - 1, 0)])))
                scores["mirror"].append(pick(mirror))
                scores["reverse"].append(pick(reverse))
                scores["mirror+reverse"].append(pick(np.maximum(mirror, reverse)))
        label = np.concatenate(labels)
        row = {"case": case, "bad_share": float(label.mean()), "seconds": {"forward": round(t_fwd, 1), "mirror": round(t_flip, 1), "reverse": round(t_rev, 1)}}
        for k, v in scores.items():
            s = np.concatenate(v)
            top = s >= np.quantile(s, 0.9)
            row[k] = {"auc": auc(s, label), "bad_found_in_top10pct": float((label & (s > 0) & top).sum() / max(1, label.sum()))}
        out.append(row)
        print("%-13s bad %.3f | " % (case, row["bad_share"]) + " | ".join("%s AUC %.2f found %.2f" % (k, row[k]["auc"], row[k]["bad_found_in_top10pct"]) for k in scores), flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "confidence_%dp.json" % H), "w"), indent=1)


if __name__ == "__main__":
    main()
