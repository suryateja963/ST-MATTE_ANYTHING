"""
Tests "full-size mattes" of the MatAnyone2 node in Nuke Non-commercial, with real solves on the GPU:
plates of 4096x1152 made from the public sample clip, as linear EXR and as raw S-Log3.

  venv\\Scripts\\python.exe tests\\fullsize_test.py
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import OpenEXR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
sys.path.insert(0, ROOT + "/tests")
from worker_test import CLIP, MASK, channels, encode  # noqa: E402
NUKE = os.environ.get("NUKE_EXE", r"C:\Program Files\Nuke17.1v3\Nuke17.1.exe")
W, H, FRAMES = 4096, 1152, 3
results = []

DRIVER = r'''
import nuke, json, os, time
nuke.pluginAddPath(@ROOT@ + "/nuke")
import matanyone2_nuke as m
work = @WORK@
os.environ["MA2_QUEUE"] = work + "/queue"
out = {}
nuke.message = lambda text: None
nuke.ask = lambda text: True
nuke.scriptReadFile(work + "/test.nk")
n, dot, read, log, grade = [nuke.toNode(x) for x in ("Node", "Bend", "Plate", "Log", "Grade")]
def solve():
    n["solve_btn"].execute()
    job, end = n["job_dir"].value(), time.time() + 400
    while m.ma2_queue.job_state(job)[0] in ("waiting", "running") and time.time() < end:
        time.sleep(0.5)
    return list(m.ma2_queue.job_state(job)) + [job]
def refused():
    before = n["job_dir"].value()
    n["solve_btn"].execute()
    return [n["status"].value(), n["job_dir"].value() == before]
n["mask_frames"].setValue("1001")
n["first"].setValue(1001); n["last"].setValue(1003)
out["off"] = solve()
n["full_size"].setValue(True)
n.setInput(0, grade);                     out["grade"] = refused()
n.setInput(0, dot)
n["last"].setValue(1004);                 out["missing"] = refused()
n["last"].setValue(1003)
read["frame"].setValue("frame+1");        out["offset"] = refused()
read["frame"].setValue("")
out["linear"] = solve()
n["load_btn"].execute()
n.channels()  # makes Nuke look at the new files; without it the first sample is empty
out["shown"] = [n.width(), n.height(), n.sample("matte.anna", @X@, @Y@), n.sample("matte.anna", 20, 20)]
n["refine_edges"].setValue(True);         out["refined"] = solve()
read["colorspace"].setValue("Gamma2.6");  out["odd"] = solve()
n.setInput(0, log)
n["plate_colour"].setValue(3);            out["log"] = solve()
json.dump(out, open(work + "/out.json", "w"))
'''


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def exr(path, data):
    with OpenEXR.File({"type": OpenEXR.scanlineimage}, data) as f:
        f.write(path)


def make_inputs(work):
    for i in range(FRAMES):
        img = cv2.resize(cv2.imread(CLIP % i), (W, H), interpolation=cv2.INTER_CUBIC)[..., ::-1] / 255.0
        linear = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4)
        exr(work + "/plate.%04d.exr" % (1001 + i), {"RGB": linear.astype(np.float16)})
        exr(work + "/log.%04d.exr" % (1001 + i), {"RGB": encode(img, "slog3").astype(np.float16)})
    mask = cv2.resize(cv2.imread(MASK, cv2.IMREAD_GRAYSCALE), (W, H)).astype(np.float16) / 255
    exr(work + "/masks.exr", {"A": mask, "person_anna.A": mask})
    read = 'Read {\n inputs 0\n file "%s/%s.%s.exr"\n first 1001\n last %d\n raw %s\n name %s\n}\n'
    nk = 'Root {\n inputs 0\n first_frame 1001\n last_frame 1003\n format "%d %d 0 0 %d %d 1 t"\n}\n' % (W, H, W, H)
    nk += read % (work, "log", "%04d", 1003, "true", "Log")
    nk += 'Read {\n inputs 0\n file "%s/masks.exr"\n raw true\n name Masks\n}\nset M [stack 0]\n' % work
    nk += read % (work, "plate", "####", 1003, "false", "Plate") + "set P [stack 0]\n"
    nk += "Grade {\n white 1.5\n name Grade\n}\npush $M\npush $P\nDot {\n name Bend\n}\n"
    nk += 'MatAnyone2 {\n inputs 2\n name Node\n cache_dir "%s/cache"\n}\n' % work
    with open(work + "/test.nk", "w") as f:
        f.write(nk)
    solid = cv2.erode((mask > 0.5).astype(np.uint8), np.ones((61, 61)))
    y, x = [int(v[len(v) // 2]) for v in np.nonzero(solid)]
    return x, H - 1 - y


def matte(state):
    return channels(state[2] + "/matte/matte.1003.exr")["matte.anna"]


def main():
    work = tempfile.mkdtemp(prefix="ma2full_").replace("\\", "/")
    x, y = make_inputs(work)
    text = DRIVER
    for key, value in (("@ROOT@", repr(ROOT)), ("@WORK@", repr(work)), ("@X@", str(x)), ("@Y@", str(y))):
        text = text.replace(key, value)
    with open(work + "/driver.py", "w") as f:
        f.write(text)
    r = subprocess.run([NUKE, "--nc", "-t", work + "/driver.py"], capture_output=True, text=True, timeout=900,
                       stdin=subprocess.DEVNULL)
    if not os.path.isfile(work + "/out.json"):
        check("Nuke run", False, (r.stdout + r.stderr)[-2500:])
        print("work folder kept:", work)
        return 1
    with open(work + "/out.json") as f:
        out = json.load(f)
    for key, text, name in (("grade", "straight from a Read", "a node between the Read and the plate"),
                            ("missing", "missing plate frame", "a missing plate frame"),
                            ("offset", "frame offset", "a frame offset on the Read")):
        check("%s stops the solve with a message" % name, text in out[key][0] and out[key][1], out[key][0][:90])
    for key, name in (("off", "option off"), ("linear", "linear EXR through a Dot"), ("refined", "with refine edges"),
                      ("log", "raw S-Log3")):
        check("%s: solves" % name, out[key][0] == "done", str(out[key][:2]))
    if all(results):
        small, full, fine, log = [matte(out[k]) for k in ("off", "linear", "refined", "log")]
        check("option off: mattes stay at HD", small.shape == (540, 1920), str(small.shape))
        check("option on: mattes have the plate's size", full.shape == fine.shape == log.shape == (H, W), str(full.shape))
        big = cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)
        for name, m in (("full size", full), ("raw S-Log3", log)):
            d = float(np.abs(m - (big if m is full else fine)).mean())
            check("%s: same person as %s" % (name, "the HD solve" if m is full else "the linear EXR"), d < 0.004, "difference %.5f" % d)
        check("refine edges changes the full-size matte", 0 < np.abs(fine - full).mean() < 0.01)
        w, h, inside, outside = out["shown"]
        check("the node shows it at the plate's size", [w, h] == [W, H] and inside > 0.95 and outside < 0.05, str(out["shown"]))
        with open(out["linear"][2] + "/job.json") as f:
            job = json.load(f)
        check("mask erode and dilate keep their size on the picture", job["erode"] == job["dilate"] == 21, str(job["erode"]))
        check("no plate copies are written", len(os.listdir(out["linear"][2] + "/src")) == 1)
    check("a plate that looks different in Nuke stops with a message",
          out["odd"][0] == "failed" and "does not look like" in out["odd"][1], str(out["odd"][:2])[:170])
    if all(results):
        shutil.rmtree(work, ignore_errors=True)
    else:
        print("work folder kept:", work)
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
