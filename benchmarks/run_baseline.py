"""
Run the current pipeline on the synthetic shots and score it against the true alpha.

  venv\\Scripts\\python.exe benchmarks\\run_baseline.py --height 1080 --cases hair motion_blur
Results go to benchmarks/results/<tag>.json (small) and a table on screen. Shots are written to a scratch
folder (--work) and deleted afterwards unless --keep is given.
"""
import argparse, json, os, shutil, subprocess, sys, time
import cv2, numpy as np, OpenEXR

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import synth, metrics


def read_matte(path, names):
    with OpenEXR.File(path, separate_channels=True) as f:
        ch = f.channels()
        return {n: np.array(ch["matte." + n].pixels, np.float32) for n in names}


def run_case(case, H, W, frames, max_size, work, backend="torch", extra_job=None, label=None):
    t0 = time.time()
    shot = synth.make_shot(case, H, W, frames)
    gen = time.time() - t0
    d = os.path.join(work, "%s_%d" % (label or case, H))
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d + "/src")
    for i, p in enumerate(shot["plates"]):
        cv2.imwrite("%s/src/s.%04d.png" % (d, i), p)
    names = shot["names"]
    marks = {n: {"0": shot["masks"][n]} for n in names}
    if case == "reenter":
        area = [float((a > 0.5).sum()) for a in shot["alpha"]["A"]]
        hidden = [i for i, v in enumerate(area) if v < 0.01 * max(area)]
        shot["hidden"] = hidden
        if label and label.endswith("fix") and hidden:
            back = next(i for i in range(max(hidden), len(area)) if area[i] > 0.8 * max(area[max(hidden):]))
            marks["A"][str(back)] = shot["alpha"]["A"][back] > 0.5
    people = []
    for n in names:
        mm = {}
        for fr, m in marks[n].items():
            cv2.imwrite("%s/mask_%s_%s.png" % (d, n, fr), m.astype(np.uint8) * 255)
            mm[fr] = "mask_%s_%s.png" % (n, fr)
        people.append({"name": n, "masks": mm})
    job = {"frames": "src/s.%04d.png", "first": 0, "last": frames - 1, "people": people, "out": "matte/m.%04d.exr",
           "max_size": max_size, "backend": backend, "colorspace": "srgb"}
    job.update(extra_job or {})
    json.dump(job, open(d + "/job.json", "w"))
    t1 = time.time()
    r = subprocess.run([sys.executable, os.path.join(ROOT, "worker", "ma2_worker.py"), "--job", d + "/job.json"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    solve = time.time() - t1
    if r.returncode != 0:
        return {"case": label or case, "height": H, "error": (r.stdout + r.stderr)[-300:]}
    mats = [read_matte("%s/matte/m.%04d.exr" % (d, i), names) for i in range(frames)]
    res = {"case": label or case, "height": H, "width": W, "frames": frames, "max_size": max_size, "seconds": round(solve, 1),
           "sec_per_frame": round(solve / frames, 2), "people": {}}
    hid = set(shot.get("hidden", []))
    for n in names:
        a = [m[n] for m in mats]; g = shot["alpha"][n]
        keep = [i for i in range(frames) if i not in hid]
        res["people"][n] = metrics.sequence_metrics([a[i] for i in keep], [g[i] for i in keep])
        res["people"][n]["iou_min"] = float(min(metrics.iou(a[i], g[i]) for i in keep))
        floor = metrics.resolution_floor([g[i] for i in keep], max_size)
        res["people"][n]["floor_band_sad"] = metrics.sequence_metrics(floor, [g[i] for i in keep])["band_sad"]
        if hid:
            res["people"][n]["false_area_while_hidden"] = float(np.mean([(a[i] > 0.5).mean() for i in hid]))
            after = [i for i in range(max(hid) + 1, frames)]
            res["people"][n]["iou_after_return"] = float(np.mean([metrics.iou(a[i], g[i]) for i in after])) if after else None
    if len(names) == 2:     # identity: does A's matte sit on B's truth?
        swaps = 0
        for i in range(frames):
            ta, tb = shot["alpha"]["A"][i] > 0.5, shot["alpha"]["B"][i] > 0.5
            ma, mb = mats[i]["A"] > 0.5, mats[i]["B"] > 0.5
            if (ma & tb).sum() > (ma & ta).sum() and tb.sum() > 0:
                swaps += 1
            if (mb & ta).sum() > (mb & tb).sum() and ta.sum() > 0:
                swaps += 1
        res["identity_swaps"] = swaps
    res["gen_seconds"] = round(gen, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--height", type=int, default=1080)
    ap.add_argument("--aspect", type=float, default=16 / 9)
    ap.add_argument("--cases", nargs="+", default=list(synth.CASES))
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--max-size", type=int, default=900)
    ap.add_argument("--backend", default="torch")
    ap.add_argument("--refine", action="store_true", help="turn on refine_edges")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--work", default=os.path.join(os.environ.get("TEMP", "."), "ma2_bench"))
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    H = a.height; W = int(round(H * a.aspect / 2)) * 2
    os.makedirs(a.work, exist_ok=True)
    results = []
    jobs = [(c, c) for c in a.cases] + ([("reenter", "reenter_fix")] if "reenter" in a.cases else [])
    for case, label in jobs:
        r = run_case(case, H, W, a.frames, a.max_size, a.work, a.backend, label=label, extra_job={"refine_edges": a.refine})
        results.append(r)
        if "error" in r:
            print("%-14s ERROR %s" % (label, r["error"]), flush=True); continue
        for n, m in r["people"].items():
            extra = ""
            if "false_area_while_hidden" in m:
                extra = " hiddenFalse %.4f afterIoU %s" % (m["false_area_while_hidden"], "%.2f" % m["iou_after_return"] if m["iou_after_return"] is not None else "-")
            print("%-14s %s SAD %6.2f  bandSAD %6.1f (floor %5.1f)  MSE %6.2f  grad %6.2f  conn %7.1f  bF1 %.3f  temp %5.1f  IoUmin %.2f  %.2fs/fr%s" % (
                label, n, m["sad"], m["band_sad"], m["floor_band_sad"], m["mse"], m["grad"], m["conn"], m["bf1"], m.get("temporal", 0), m["iou_min"], r["sec_per_frame"], extra), flush=True)
        if "identity_swaps" in r:
            print("%-14s identity swaps: %d" % (label, r["identity_swaps"]), flush=True)
        if not a.keep:
            shutil.rmtree(os.path.join(a.work, "%s_%d" % (label, H)), ignore_errors=True)
    tag = a.tag or "baseline_%dp_size%d" % (H, a.max_size)
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    json.dump(results, open(os.path.join(HERE, "results", tag + ".json"), "w"), indent=1)
    print("saved benchmarks/results/%s.json" % tag)


if __name__ == "__main__":
    main()
