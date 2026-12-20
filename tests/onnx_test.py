"""
Runs the worker with the PyTorch backend and with the ONNX backend on the sample clip and compares the mattes.
Needs requirements-onnx.txt and the models from worker/ma2_export_onnx.py (worker/onnx_models).

  venv\\Scripts\\python.exe tests\\onnx_test.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
import OpenEXR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
WORKER = ROOT + "/worker/ma2_worker.py"
CLIP = ROOT + "/MatAnyone2/inputs/video/test-sample1/%05d.jpg"
MASK = ROOT + "/MatAnyone2/inputs/mask/test-sample1.png"
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def matte(path):
    with OpenEXR.File(path, separate_channels=True) as f:
        return np.array(f.channels()["matte.anna"].pixels, np.float32)


def run(folder, backend, size, last, masks):
    job = {"frames": CLIP, "first": 0, "last": last, "out": "%s%d/matte.%%04d.exr" % (backend, size),
           "max_size": size, "backend": backend, "people": [{"name": "anna", "masks": masks}]}
    path = "%s/%s%d.json" % (folder, backend, size)
    with open(path, "w") as f:
        json.dump(job, f)
    started = time.time()
    r = subprocess.run([sys.executable, WORKER, "--job", path], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    return r, time.time() - started


def main():
    for name in ("enc_image", "read", "segment"):
        if not os.path.isfile("%s/worker/onnx_models/%s.onnx" % (ROOT, name)):
            print("The ONNX models are missing: run worker/ma2_export_onnx.py first.")
            return 1
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        folder = folder.replace("\\", "/")
        for size, last in ((480, 29), (720, 11)):  # two sizes: the models must not be tied to one
            masks = {"0": MASK}
            if size == 480:  # a second mask frame: backward solve, blend and the memory reset between passes
                first, _ = run(folder, "torch", 480, 29, {"0": MASK})
                if first.returncode:
                    return check("torch backend runs", False, first.stdout[-500:])
                cv2.imwrite(folder + "/second.png", (matte(folder + "/torch480/matte.0015.exr") > 0.5).astype(np.uint8) * 255)
                masks = {"0": MASK, "15": folder + "/second.png"}
            torch_run, t_torch = run(folder, "torch", size, last, masks)
            onnx_run, t_onnx = run(folder, "onnx", size, last, masks)
            check("%d: both backends finish" % size, torch_run.returncode == 0 and onnx_run.returncode == 0,
                  (torch_run.stdout + onnx_run.stdout)[-400:] if torch_run.returncode or onnx_run.returncode else
                  "torch %.1fs, onnx %.1fs" % (t_torch, t_onnx))
            if torch_run.returncode or onnx_run.returncode:
                continue
            check("%d: the onnx run used the GPU" % size, "providers=CUDAExecutionProvider" in onnx_run.stdout,
                  [l for l in onnx_run.stdout.splitlines() if "backend=onnx" in l][0])
            diffs = [float(np.abs(matte("%s/torch%d/matte.%04d.exr" % (folder, size, f))
                                  - matte("%s/onnx%d/matte.%04d.exr" % (folder, size, f))).mean()) for f in range(last + 1)]
            check("%d: mattes match PyTorch on every frame (mean difference <= 0.005)" % size, max(diffs) <= 0.005,
                  "worst %.5f" % max(diffs))
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
