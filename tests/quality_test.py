"""
Guards matte quality: solves a few small drawn shots whose true alpha is known and
fails if a score is worse than the saved one by more than the allowed margin.

  venv\\Scripts\\python.exe tests\\quality_test.py
  venv\\Scripts\\python.exe tests\\quality_test.py --update-reference   after a change that is meant to alter the mattes

The shots are drawn, not real people, so a pass means "not worse than before", not "good on real footage".
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "benchmarks"), os.path.join(ROOT, "worker")]
import metrics  # noqa: E402
import synth  # noqa: E402
import ma2_worker as worker  # noqa: E402
from run_baseline import read_matte  # noqa: E402

REFERENCE = os.path.join(ROOT, "tests", "quality_reference.json")
H, W, FRAMES, SIZE = 720, 1280, 6, 480
OPTIONS = {"refine_edges": True, "keep_outline": True}
RUNS = [("hair", {}), ("hair", OPTIONS), ("motion_blur", {}), ("dark_on_dark", {}), ("overlap", {}), ("overlap", OPTIONS)]
# How much worse a score may get: a share of the saved score, plus a small fixed amount.
MARGIN = {"sad": (0.05, 0.1), "band_sad": (0.03, 0.5), "grad": (0.05, 0.002), "temporal": (0.05, 0.5), "iou_loss": (0.05, 0.003)}
# Two people crossing confuse the model, so rounding alone (fp16 on or off, ONNX) moves these scores by up to 11%.
MARGIN_OVERLAP = {"sad": (0.15, 0.1), "band_sad": (0.06, 0.5), "grad": (0.12, 0.002), "temporal": (0.08, 0.5), "iou_loss": (0.05, 0.003)}


def load_network_once():
    import matanyone2.utils.get_default_model as module
    real, kept = module.get_matanyone2_model, {}

    def cached(ckpt, device):
        if not kept:
            kept["model"] = real(ckpt, device)
        return kept["model"]
    module.get_matanyone2_model = cached


def solve(folder, shot, options, extra):
    for i, plate in enumerate(shot["plates"]):
        cv2.imwrite("%s/s.%04d.png" % (folder, i), plate)
    people = []
    for name in shot["names"]:
        cv2.imwrite("%s/%s.png" % (folder, name), shot["masks"][name].astype(np.uint8) * 255)
        people.append({"name": name, "masks": {"0": name + ".png"}})
    job = dict({"frames": "s.%04d.png", "first": 0, "last": FRAMES - 1, "people": people, "out": "out/m.%04d.exr",
                "max_size": SIZE}, **options)
    job.update(extra)
    with open(folder + "/job.json", "w") as f:
        json.dump(job, f)
    with contextlib.redirect_stdout(io.StringIO()):
        worker.run(worker.load_job(worker.parse_args(["--job", folder + "/job.json"])))
    frames = [read_matte("%s/out/m.%04d.exr" % (folder, i), shot["names"]) for i in range(FRAMES)]
    return {n: [f[n] for f in frames] for n in shot["names"]}


def score(mattes, shot):
    """Average over people; every number is an error, so lower is better."""
    per = []
    for name in shot["names"]:
        truth = shot["alpha"][name]
        s = metrics.sequence_metrics(mattes[name], truth)
        s["iou_loss"] = 1 - min(metrics.iou(a, g) for a, g in zip(mattes[name], truth))      # the worst frame
        per.append(s)
    return {k: float(np.mean([p[k] for p in per])) for k in MARGIN}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--update-reference", action="store_true")
    ap.add_argument("--job", default="{}", help="extra job settings as JSON, to check that damage is noticed")
    a = ap.parse_args()
    started = time.time()
    metrics.connectivity_error = lambda x, g: 0.0          # slow, and not used here
    load_network_once()
    shots, found = {}, {}
    for case, options in RUNS:
        if case not in shots:
            shots[case] = synth.make_shot(case, H, W, FRAMES)
        shot = shots[case]
        with tempfile.TemporaryDirectory() as folder:
            scores = score(solve(folder, shot, options, json.loads(a.job)), shot)
        found[case + (" + options" if options else "")] = {
            "shot": hashlib.sha256(b"".join(p.tobytes() for p in shot["plates"])).hexdigest()[:16], **scores}

    if a.update_reference:
        with open(REFERENCE, "w") as f:
            json.dump(found, f, indent=1)
        print("reference saved")
        return 0
    with open(REFERENCE) as f:
        reference = json.load(f)
    good = 0
    for name, now in found.items():
        was = reference.get(name)
        if was is None or was["shot"] != now["shot"]:
            print("FAIL  %s: the drawn shot itself changed (synth.py, NumPy or OpenCV), so the saved scores do not apply" % name)
            continue
        margin = MARGIN_OVERLAP if name.startswith("overlap") else MARGIN
        worse = [k for k, (share, fixed) in margin.items() if not now[k] <= was[k] * (1 + share) + fixed]     # NaN fails too
        good += not worse
        print("%s  %-20s %s" % ("FAIL" if worse else "PASS", name, "  ".join(
            "%s %.4g (was %.4g)%s" % (k, now[k], was[k], " WORSE" if k in worse else "") for k in MARGIN)))
    print("%d of %d passed in %.0f s" % (good, len(found), time.time() - started))
    return 0 if good == len(found) else 1


if __name__ == "__main__":
    sys.exit(main())
