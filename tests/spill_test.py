"""
Tests "clean edge colour" and "remove spill" of the MatAnyone2 node in Nuke Non-commercial.
A drawn person with known colour and alpha is put on a green or blue screen; the node must bring the colour back.

  venv\\Scripts\\python.exe tests\\spill_test.py
"""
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
sys.path.insert(0, ROOT + "/benchmarks")
import synth  # noqa: E402
from worker_test import channels  # noqa: E402
NUKE = os.environ.get("NUKE_EXE", r"C:\Program Files\Nuke17.1v3\Nuke17.1.exe")
W, H = 1280, 720
results = []

# name: (plate, clean edge colour, remove spill, strength)
RENDERS = {"off": ("green", 0, 0, 0), "edge": ("green", 1, 0, 0), "gentle": ("green", 0, 1, 0), "strong": ("green", 0, 1, 2),
           "both": ("green", 1, 1, 0), "blue": ("blue", 1, 2, 0), "blue_off": ("blue", 0, 0, 0)}

DRIVER = r'''
import nuke
nuke.pluginAddPath(@ROOT@ + "/nuke")
work = @WORK@
nuke.scriptReadFile(work + "/test.nk")
n, green, blue, out = [nuke.toNode(x) for x in ("Node", "green", "blue", "Out")]
n["first"].setValue(1); n["last"].setValue(1)
n["matte_file"].setValue(work + "/matte.%04d.exr")
n["loaded"].setValue(True)
n.channels()
for name, (plate, edge, spill, strength) in @RENDERS@.items():
    n.setInput(0, green if plate == "green" else blue)
    n["edge_colour"].setValue(bool(edge)); n["despill"].setValue(spill); n["despill_strength"].setValue(strength)
    out["file"].setValue(work + "/" + name + ".%04d.exr")
    nuke.execute(out, 1, 1)
'''


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def exr(path, data):
    with OpenEXR.File({"type": OpenEXR.scanlineimage}, {k: v.astype(np.float32) for k, v in data.items()}) as f:
        f.write(path)


def main():
    work = tempfile.mkdtemp(prefix="ma2spill_").replace("\\", "/")
    pm, a = synth.Figure(H, W, 12, hair_light=True).frame(0)
    a3 = a[..., None]
    person = np.where(a3 > 1e-3, pm[..., ::-1] / np.maximum(a3, 1e-3), 0) ** 2.2      # linear light, not premultiplied
    screens = {"green": np.array([0.06, 0.35, 0.10], np.float32), "blue": np.array([0.05, 0.10, 0.40], np.float32)}
    near_edge = cv2.GaussianBlur(1 - a, (0, 0), 17)[..., None] * 0.25
    plates = {}
    for name, screen in screens.items():
        plates[name] = (person + near_edge * screen) * a3 + screen * (1 - a3)         # light from the screen, then the screen
        exr("%s/%s.exr" % (work, name), dict(zip("RGB", np.moveaxis(plates[name], -1, 0))))
    exr(work + "/matte.0001.exr", {"A": a, "matte.anna": a})
    nk = 'Root {\n inputs 0\n first_frame 1\n last_frame 1\n format "%d %d 0 0 %d %d 1 t"\n}\n' % (W, H, W, H)
    nk += 'Read {\n inputs 0\n file "%s/blue.exr"\n raw true\n name blue\n}\n' % work
    nk += 'Read {\n inputs 0\n file "%s/green.exr"\n raw true\n name green\n}\nset P [stack 0]\npush $P\n' % work
    nk += "MatAnyone2 {\n inputs 2\n name Node\n}\nWrite {\n channels all\n raw true\n file_type exr\n datatype \"32 bit float\"\n name Out\n}\n"
    with open(work + "/test.nk", "w") as f:
        f.write(nk)
    with open(work + "/driver.py", "w") as f:
        f.write(DRIVER.replace("@ROOT@", repr(ROOT)).replace("@WORK@", repr(work)).replace("@RENDERS@", repr(RENDERS)))
    r = subprocess.run([NUKE, "--nc", "-t", work + "/driver.py"], capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    try:
        got = {n: channels("%s/%s.0001.exr" % (work, n)) for n in RENDERS}
    except (OSError, RuntimeError):
        check("Nuke run", False, (r.stdout + r.stderr)[-2500:])
        print("work folder kept:", work)
        return 1
    rgb = {n: np.stack([c[k] for k in "RGB"], axis=-1) for n, c in got.items()}

    band = cv2.dilate(((a > 0.02) & (a < 0.98)).astype(np.uint8), np.ones((7, 7))) > 0
    solid = a >= 1
    see = lambda x: np.clip(x, 0, 1) ** (1 / 2.2)

    def error(name):            # over a dark new background, near the edges
        return 1000 * np.abs(see(rgb[name] * a3 + 0.02 * (1 - a3)) - see(person * a3 + 0.02 * (1 - a3)))[band].mean()

    def tint(name, ch):         # how much the screen's colour sticks out, beyond what the person really has
        others = [i for i in range(3) if i != ch]
        cast = lambda x: np.maximum(0, x[..., ch] - np.maximum(x[..., others[0]], x[..., others[1]]))
        return 1000 * np.maximum(0, cast(see(rgb[name] * a3)) - cast(see(person * a3)))[band].mean()

    check("both off: the plate is untouched", np.array_equal(rgb["off"], plates["green"].astype(np.float32)))
    check("alpha and matte channels never change", all(np.array_equal(c[k], a) for c in got.values() for k in ("A", "matte.anna")))
    check("clean edge colour: at least a third less edge error", error("edge") < 0.67 * error("off"), "%.1f to %.1f" % (error("off"), error("edge")))
    check("clean edge colour: solid areas are untouched", np.array_equal(rgb["edge"][solid], rgb["off"][solid]))
    p = plates["green"].astype(np.float32)
    for name, k in (("gentle", 0.0), ("strong", 1.0)):
        limit = np.maximum(p[..., 0], p[..., 2]) * (1 - k) + (p[..., 0] + p[..., 2]) / 2 * k
        want = np.stack([p[..., 0], np.minimum(p[..., 1], limit), p[..., 2]], axis=-1)
        check("remove spill, %s: only green above the limit is cut" % name, np.allclose(rgb[name], want, atol=1e-5))
    check("both: almost no green tint left", tint("both", 1) < 0.1 * tint("off", 1), "%.2f to %.2f" % (tint("off", 1), tint("both", 1)))
    check("both on a blue screen: almost no blue tint left", tint("blue", 2) < 0.1 * tint("blue_off", 2), "%.2f to %.2f" % (tint("blue_off", 2), tint("blue", 2)))
    check("both on a blue screen: at least a third less edge error", error("blue") < 0.67 * error("blue_off"), "%.1f to %.1f" % (error("blue_off"), error("blue")))
    check("no broken pixels", all(np.isfinite(x).all() and x.min() >= 0 for x in rgb.values()))
    if all(results):
        shutil.rmtree(work, ignore_errors=True)
    else:
        print("work folder kept:", work)
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
