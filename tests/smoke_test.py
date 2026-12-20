"""
Smoke test for the worker, on the public MatAnyone2 sample clip.

  venv\\Scripts\\python.exe tests\\smoke_test.py          GPU, 720
  venv\\Scripts\\python.exe tests\\smoke_test.py --cpu    CPU, 480 (slow)

--update-reference saves the current result as the new reference.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE = os.path.join(ROOT, "MatAnyone2", "inputs")
REFERENCE = os.path.join(ROOT, "tests", "reference.npz")
FIRST, LAST = 0, 29
SIZE = (720, 1280)          # height, width of the sample plate
MAX_REF_DIFF = 0.005        # mean absolute difference from the reference, per frame
MAX_FRAME_CHANGE = 0.02     # mean absolute change between neighbouring frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--update-reference", action="store_true")
    a = ap.parse_args()

    with tempfile.TemporaryDirectory() as out:
        cmd = [sys.executable, os.path.join(ROOT, "worker", "ma2_worker.py"),
               "--frames", os.path.join(SAMPLE, "video", "test-sample1", "%05d.jpg"),
               "--mask", os.path.join(SAMPLE, "mask", "test-sample1.png"),
               "--first", str(FIRST), "--last", str(LAST), "--ref", str(FIRST),
               "--out", os.path.join(out, "alpha.%04d.png"),
               "--max-size", "480" if a.cpu else "720",
               "--device", "cpu" if a.cpu else "cuda"]
        run = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if run.returncode != 0:
            print(run.stdout[-2000:], run.stderr[-2000:])
            return fail("worker exited with code %d" % run.returncode)

        small = []
        previous, worst_change = None, 0.0
        for f in range(FIRST, LAST + 1):
            img = cv2.imread(os.path.join(out, "alpha.%04d.png" % f), cv2.IMREAD_UNCHANGED)
            if img is None:
                return fail("frame %d was not written" % f)
            if img.shape != SIZE or img.dtype != np.uint16:
                return fail("frame %d is %s %s, expected %s uint16" % (f, img.shape, img.dtype, SIZE))
            alpha = img.astype(np.float32) / 65535.0
            if previous is not None:
                worst_change = max(worst_change, float(np.abs(alpha - previous).mean()))
            previous = alpha
            small.append(cv2.resize(alpha, (160, 90), interpolation=cv2.INTER_AREA))
    small = np.stack(small)

    if a.update_reference:
        np.savez_compressed(REFERENCE, alpha=(small * 65535 + 0.5).astype(np.uint16))
        print("reference saved:", REFERENCE)
        return 0

    reference = np.load(REFERENCE)["alpha"].astype(np.float32) / 65535.0
    worst_diff = float(np.abs(small - reference).mean(axis=(1, 2)).max())
    print("worst difference from reference %.5f (limit %.3f)" % (worst_diff, MAX_REF_DIFF))
    print("worst change between frames     %.5f (limit %.3f)" % (worst_change, MAX_FRAME_CHANGE))
    if worst_diff > MAX_REF_DIFF:
        return fail("result differs from the reference")
    if worst_change > MAX_FRAME_CHANGE:
        return fail("matte is unstable between frames")
    print("PASS")
    return 0


def fail(message):
    print("FAIL:", message)
    return 1


if __name__ == "__main__":
    sys.exit(main())
