"""
Presses the node's buttons in Nuke Non-commercial, with real solves on the GPU,
using two people made from the public sample clip.

  venv\\Scripts\\python.exe tests\\button_test.py          terminal mode, every button
  venv\\Scripts\\python.exe tests\\button_test.py --gui    normal window: does the result load by itself?
"""
import argparse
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
NUKE = os.environ.get("NUKE_EXE", r"C:\Program Files\Nuke17.1v3\Nuke17.1.exe")
CLIP = ROOT + "/MatAnyone2/inputs/video/test-sample1/%05d.jpg"
MASK = ROOT + "/MatAnyone2/inputs/mask/test-sample1.png"
W, H = 1280, 360
results = []

COMMON = r'''
import nuke, json, os, time
nuke.pluginAddPath(@ROOT@ + "/nuke")
import matanyone2_nuke as m
work = @WORK@
os.environ["MA2_QUEUE"] = work + "/queue"  # leave the real queue alone
out = {"messages": []}
nuke.message = lambda text: out["messages"].append(text)
nuke.ask = lambda text: True
def save():
    json.dump(out, open(work + "/out.json", "w"))
'''

TERMINAL = r'''
def press(name):
    n[name].execute()
def wait():
    end = time.time() + 600
    while time.time() < end:
        state = m.ma2_queue.job_state(n["job_dir"].value())
        if state[0] not in ("waiting", "running"):
            return list(state)
        time.sleep(1)
    return ["timeout", ""]

nuke.scriptReadFile(work + "/test.nk")
n = nuke.toNode("Node")
press("solve_btn");                       out["no_frames"] = n["status"].value()
nuke.frame(1001); press("add_frame");     out["mask_frames"] = n["mask_frames"].value()
good = os.environ.get("MA2_PYTHON")
os.environ["MA2_PYTHON"] = work + "/nothing.exe"
press("solve_btn");                       out["bad_python"] = [n["status"].value(), n["job_dir"].value()]
os.environ.pop("MA2_PYTHON")
def refused():
    press("solve_btn")
    return [n["status"].value(), n["job_dir"].value()]
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
out["no_gpu"] = refused()
os.environ.pop("CUDA_VISIBLE_DEVICES")
open(work + "/worker_copy.py", "w").close()  # a worker with no model file beside it
os.environ["MA2_WORKER"] = work + "/worker_copy.py"
nuke.ask = lambda text: False
out["no_model"] = refused()
nuke.ask = lambda text: True
os.environ.pop("MA2_WORKER")
usage = m.shutil.disk_usage
m.shutil.disk_usage = lambda path: usage(path)._replace(free=1024)
out["no_disk"] = refused()
m.shutil.disk_usage = usage

press("solve_btn");                       out["solve"] = wait()
out["range"] = [n["first"].value(), n["last"].value()]
opened = []
m.os.startfile = opened.append
press("open_btn");                        out["opened"] = opened == [n["job_dir"].value()]
press("load_btn");                        out["loaded"] = [bool(n["loaded"].value()), n["status"].value()]
writer = nuke.nodes.Write(file_type="exr", channels="all", raw=True)
writer.setInput(0, n)
writer["file"].setValue(work + "/render.%04d.exr")
nuke.execute(writer, 1006, 1006)

nuke.frame(1004); press("add_frame")
for box in ("refine_edges", "uncertainty", "keep_outline"):
    n[box].setValue(True)
press("solve_btn");                       out["corrected"] = wait()
press("load_btn")
writer["file"].setValue(work + "/options.%04d.exr")
nuke.execute(writer, 1006, 1006)
out["job"] = json.load(open(n["job_dir"].value() + "/job.json"))

n2 = nuke.toNode("Node2")
n2["add_frame"].execute()
press("solve_btn"); n2["solve_btn"].execute()
second = n2["job_dir"].value()
out["queued"] = m.ma2_queue.job_state(second)[0]
n2["cancel_btn"].execute()
press("cancel_btn");                      out["cancel"] = wait()
out["second"] = [m.ma2_queue.job_state(second)[0], os.path.exists(second + "/worker_log.txt")]
press("load_btn");                        out["after_cancel"] = n["status"].value()
history = n["job_history"].value().split("|")
press("clear_btn")
out["cleared"] = [len(history), sum(os.path.isdir(p) for p in history), bool(n["loaded"].value()),
                  n["status"].value()]
save()
'''

GUI = r'''
from PySide6 import QtCore
state = {}
def start():
    nuke.scriptReadFile(work + "/test.nk")
    n = state["n"] = nuke.toNode("Node")
    nuke.frame(1001)
    n["add_frame"].execute()
    n["solve_btn"].execute()
    out["started"] = n["status"].value()
    state["end"] = time.time() + 600
    state["timer"] = QtCore.QTimer()
    state["timer"].timeout.connect(poll)
    state["timer"].start(1000)
def poll():
    n = state["n"]
    if n["loaded"].value() or time.time() > state["end"] or out["messages"]:
        out["auto"] = [bool(n["loaded"].value()), n["status"].value()]
        save()
        os._exit(0)
QtCore.QTimer.singleShot(3000, start)
'''


def check(name, ok, detail=""):
    results.append(ok)
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def make_inputs(work):
    """A two-person plate (the clip beside its mirror image) and a mask layer for each."""
    for i in range(6):
        img = cv2.imread(CLIP % i)
        both = cv2.resize(np.hstack([img, img[:, ::-1]]), (W, H), interpolation=cv2.INTER_AREA)
        cv2.imwrite(work + "/plate.%04d.png" % (1001 + i), both)
    m = cv2.imread(MASK, cv2.IMREAD_GRAYSCALE)
    empty = np.zeros_like(m)
    anna = cv2.resize(np.hstack([m, empty]), (W, H)).astype(np.float16) / 255
    ben = cv2.resize(np.hstack([empty, m[:, ::-1]]), (W, H)).astype(np.float16) / 255
    with OpenEXR.File({"type": OpenEXR.scanlineimage},
                      {"A": anna, "person_anna.A": anna, "person_ben.A": ben}) as f:
        f.write(work + "/masks.exr")

    nk = ('Root {\n inputs 0\n first_frame 1001\n last_frame 1006\n format "%d %d 0 0 %d %d 1 t"\n}\n'
          % (W, H, W, H))
    nk += "".join("NoOp {\n inputs 0\n name Filler%d\n}\n" % i for i in range(1, 26))
    nk += 'Read {\n inputs 0\n file "%s/masks.exr"\n raw true\n name Masks\n}\nset M [stack 0]\n' % work
    nk += 'Read {\n inputs 0\n file "%s/plate.%%04d.png"\n first 1001\n last 1006\n name Plate\n}\nset P [stack 0]\n' % work
    nk += 'push $M\npush $P\nMatAnyone2 {\n inputs 2\n name Node\n cache_dir "%s/cache"\n}\n' % work
    nk += 'push $M\npush $P\nMatAnyone2 {\n inputs 2\n name Node2\n cache_dir "%s/cache2"\n}\n' % work
    with open(work + "/test.nk", "w") as f:
        f.write(nk)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    a = ap.parse_args()
    work = tempfile.mkdtemp(prefix="ma2button_").replace("\\", "/")
    make_inputs(work)
    script = (COMMON + (GUI if a.gui else TERMINAL)).replace("@ROOT@", repr(ROOT)).replace("@WORK@", repr(work))
    env = dict(os.environ)
    if a.gui:
        with open(work + "/menu.py", "w") as f:  # runs at start-up; only this temp folder is on NUKE_PATH
            f.write(script)
        env["NUKE_PATH"] = work
        cmd = [NUKE, "--nc"]
    else:
        with open(work + "/driver.py", "w") as f:
            f.write(script)
        cmd = [NUKE, "--nc", "-t", work + "/driver.py"]
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=900, stdin=subprocess.DEVNULL)
        output = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        output = "TIMEOUT"

    if not os.path.isfile(work + "/out.json"):
        check("Nuke run", False, output[-2500:])
        print("work folder kept:", work)
        return 1
    out = json.load(open(work + "/out.json"))

    if a.gui:
        check("solve starts from the normal window", "queued" in out["started"], out["started"])
        check("the result loads by itself", out["auto"][0], str(out["auto"]) + str(out["messages"]))
    else:
        check("solve without a mask frame says what to do", "add mask frame" in out["no_frames"], out["no_frames"])
        check("add mask frame records the current frame", out["mask_frames"] == "1001", out["mask_frames"])
        check("a missing Python stops solve before rendering",
              "not found" in out["bad_python"][0] and out["bad_python"][1] == "", str(out["bad_python"])[:80])
        for key, text, name in (("no_gpu", "No NVIDIA GPU", "GPU"), ("no_model", "model file is missing", "model"),
                                ("no_disk", "not enough disk space", "disk space")):
            check("a missing %s stops solve before rendering" % name,
                  text in out[key][0] and out[key][1] == "", out[key][0][:60])
        check("open cache opens the job folder", out["opened"])
        check("solve finishes", out["solve"][0] == "done", str(out["solve"]))
        check("frame range comes from the plate", out["range"] == [1001, 1006], str(out["range"]))
        check("load result shows the mattes", out["loaded"][0], str(out["loaded"]))
        try:
            with OpenEXR.File(work + "/render.1006.exr", separate_channels=True) as f:
                c = {k: np.array(v.pixels, np.float32) for k, v in f.channels().items()}
            left = c["matte.anna"][:, :W // 2].mean(), c["matte.anna"][:, W // 2:].mean()
            right = c["matte.ben"][:, :W // 2].mean(), c["matte.ben"][:, W // 2:].mean()
            check("each person is in their own channel",
                  left[0] > 0.1 and left[1] < 0.005 and right[1] > 0.1 and right[0] < 0.005,
                  "anna %.3f/%.3f ben %.3f/%.3f" % (left + right))
        except (OSError, KeyError, RuntimeError) as e:
            check("each person is in their own channel", False, str(e))
        check("a second mask frame goes into the job and solves",
              out["corrected"][0] == "done" and sorted(out["job"]["people"][0]["masks"]) == ["1001", "1004"],
              str(out["corrected"]))
        check("the three quality boxes reach the job",
              all(out["job"].get(k) is True for k in ("refine_edges", "uncertainty", "keep_outline")))
        try:
            with OpenEXR.File(work + "/options.1006.exr", separate_channels=True) as f:
                c = {k: np.array(v.pixels, np.float32) for k, v in f.channels().items()}
            size = c["matte.anna"][:, :W // 2].mean()
            check("with the boxes ticked: mattes and uncertainty come out of the node",
                  size > 0.1 and "uncertainty.anna" in c and c["uncertainty.anna"].max() > 0.5 and "uncertainty.ben" in c, "anna %.3f" % size)
        except (OSError, KeyError, RuntimeError) as e:
            check("with the boxes ticked: mattes and uncertainty come out of the node", False, str(e))
        check("cancel stops the solve", out["cancel"] == ["cancelled", "cancelled"], str(out["cancel"]))
        check("a second node waits its turn", out["queued"] == "waiting", out["queued"])
        check("cancelling a waiting solve means it never runs", out["second"] == ["cancelled", False],
              str(out["second"]))
        check("status after cancel", out["after_cancel"] == "cancelled", out["after_cancel"])
        made, left_over, loaded, status = out["cleared"]
        check("clear cache deletes this node's job folders", made == 3 and left_over == 0 and not loaded,
              str(out["cleared"]))

    ok = bool(results) and all(results)
    if ok:
        shutil.rmtree(work, ignore_errors=True)
    else:
        print("messages:", out["messages"])
        print("work folder kept:", work)
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
