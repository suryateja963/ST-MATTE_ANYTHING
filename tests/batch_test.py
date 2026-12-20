"""
Runs the command line tool on two shot folders made from the public sample clip,
with no Nuke.

  venv\\Scripts\\python.exe tests\\batch_test.py
"""
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import OpenEXR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
CLIP = ROOT + "/MatAnyone2/inputs/video/test-sample1/%05d.jpg"
MASK = ROOT + "/MatAnyone2/inputs/mask/test-sample1.png"
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def channels(path):
    with OpenEXR.File(path, separate_channels=True) as f:
        return {k: np.array(v.pixels, np.float32) for k, v in f.channels().items()}


def iou(a, b):
    a, b = a > 0.5, b > 0.5
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def make_shot(folder, ext):
    os.makedirs(folder + "/frames")
    os.makedirs(folder + "/masks")
    for i in range(5):
        img = cv2.imread(CLIP % i)
        path = "%s/frames/plate.%04d.%s" % (folder, 1001 + i, ext)
        if ext == "png":
            cv2.imwrite(path, img)
        else:  # linear EXR at twice HD width, to check full size output
            rgb = cv2.resize(img, (2560, 1440))[..., ::-1].astype(np.float32) / 255.0
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float16)
            with OpenEXR.File({"type": OpenEXR.scanlineimage}, {"RGB": linear}) as f:
                f.write(path)
    mask = cv2.imread(MASK, 0)
    if ext == "exr":
        mask = cv2.resize(mask, (2560, 1440), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(folder + "/masks/person_anna.1001.png", mask)


def main():
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        root = root.replace("\\", "/")
        make_shot(root + "/sh010", "png")
        make_shot(root + "/sh020", "exr")
        os.makedirs(root + "/empty")
        env = dict(os.environ, MA2_QUEUE=root + "/queue")
        r = subprocess.run([sys.executable, ROOT + "/worker/ma2_batch.py", root + "/sh010", root + "/empty",
                            root + "/sh020"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=600)
        check("a bad shot folder is reported and makes the exit code 1",
              r.returncode == 1 and "no 'frames' folder" in r.stdout and "2 of 3 shots done" in r.stdout,
              r.stdout[-600:] + r.stderr[-600:])
        for shot, size in (("sh010", (720, 1280)), ("sh020", (1440, 2560))):
            out = root + "/" + shot + "/matte"
            written = sorted(os.listdir(out)) if os.path.isdir(out) else []
            check(shot + ": every frame written", written == ["matte.%04d.exr" % f for f in range(1001, 1006)],
                  str(written))
            if written:
                c = channels(out + "/matte.1001.exr")
                mask = cv2.imread(root + "/" + shot + "/masks/person_anna.1001.png", 0) / 255.0
                score = iou(c["matte.anna"], mask) if c["A"].shape == size else 0.0
                check(shot + ": full plate size and matches the mask", c["A"].shape == size and score >= 0.9,
                      "%s IoU %.3f" % (c["A"].shape, score))
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
