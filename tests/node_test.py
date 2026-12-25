"""
Tests the MatAnyone2 node in Nuke Non-commercial (terminal mode), with mattes
made here rather than by the worker.

  venv\\Scripts\\python.exe tests\\node_test.py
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
NUKE = os.environ.get("NUKE_EXE", r"C:\Program Files\Nuke17.1v3\Nuke17.1.exe")
results = []

DRIVER = r'''
import nuke, json
nuke.pluginAddPath(@PLUGIN@)
nuke.scriptReadFile(@SCRIPT@)
W, H, work = @W@, @H@, @WORK@
out = {}
n = nuke.toNode("Node")
plate = nuke.toNode("Plate")
# points: inside anna, inside ben, outside both (as fractions of the frame)
points = [(0.2, 0.5), (0.8, 0.5), (0.5, 0.5)]
def sample(node, channel):
    return [node.sample(channel, int(x * W) + 0.5, int(y * H) + 0.5) for x, y in points]
out["size"] = [n.width(), n.height()]
out["unsolved"] = [sample(n, "rgba." + c) for c in ("red", "green", "blue", "alpha")]
out["plate"] = [sample(plate, "rgba." + c) for c in ("red", "green", "blue", "alpha")]
n["first"].setValue(1001)
n["last"].setValue(1001)
n["matte_file"].setValue(work + "/matte.%04d.exr")
n["loaded"].setValue(True)
out["channels"] = sorted(c for c in n.channels())
for c in ("matte.anna", "matte.ben", "rgba.alpha", "rgba.red"):
    out[c] = sample(n, c)
# Nuke only renders up to HD in Non-commercial, so the real output can be checked for HD plates
if W <= 1920 and H <= 1080:
    writer = nuke.nodes.Write(file_type="exr", channels="all", raw=True)
    writer.setInput(0, n)
    for premult in (0, 1):
        n["premult"].setValue(premult)
        writer["file"].setValue(work + "/render%d.%%04d.exr" % premult)
        nuke.execute(writer, 1001, 1001)
    n["premult"].setValue(False)
# reading the input's channels also registers its layers with Nuke, which the
# Expression node needs before its first render (the Solve button does the same)
out["layers"] = sorted(c for c in n.input(1).channels() if c.startswith("person_"))
with n:
    write_src = nuke.toNode("WriteSrc")
    write_mask = nuke.toNode("WriteMask")
    pick = nuke.toNode("Pick")
for colour in (0, 1, 6):
    n["plate_colour"].setValue(colour)
    write_src["file"].setValue(work + "/src%d.%%04d.png" % colour)
    nuke.execute(write_src, 1001, 1001)
for i in range(3):
    pick["expr%d" % i].setValue("person_anna.alpha")
write_mask["file"].setValue(work + "/mask.%04d.png")
nuke.execute(write_mask, 1001, 1001)
json.dump(out, open(work + "/out.json", "w"))
'''


def check(name, ok, detail=""):
    results.append(ok)
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def exr(path, channels):
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    with OpenEXR.File(header, {k: v.astype(np.float16) for k, v in channels.items()}) as f:
        f.write(path)


def box(w, h, x0, x1):
    a = np.zeros((h, w), np.float32)
    a[int(h * 0.25):int(h * 0.75), int(w * x0):int(w * x1)] = 1
    return a


def render_points(path):
    """Values at the three test points (inside anna, inside ben, outside both)."""
    with OpenEXR.File(path, separate_channels=True) as f:
        channels = {k: v.pixels for k, v in f.channels().items()}
    h, w = next(iter(channels.values())).shape
    return {k: [round(float(v[h // 2, int(x * w)]), 3) for x in (0.2, 0.8, 0.5)] for k, v in channels.items()}


def run(width, height):
    import json
    label = "%dx%d plate: " % (width, height)
    work = tempfile.mkdtemp(prefix="ma2node_").replace("\\", "/")
    scale = min(1.0, 1920 / width, 1080 / height)
    small_w, small_h = round(width * scale), round(height * scale)

    grey = np.full((height, width), 0.18, np.float32)
    exr(work + "/plate.exr", {"R": grey, "G": grey, "B": grey})
    exr(work + "/masks.exr", {"A": box(width, height, 0, 1), "person_anna.A": box(width, height, 0.1, 0.3)})
    anna, ben = box(small_w, small_h, 0.1, 0.3), box(small_w, small_h, 0.7, 0.9)
    exr(work + "/matte.1001.exr", {"A": np.maximum(anna, ben), "matte.anna": anna, "matte.ben": ben})

    nk = ('Root {\n inputs 0\n first_frame 1001\n last_frame 1001\n format "%d %d 0 0 %d %d 1 plate"\n}\n'
          % (width, height, width, height))
    nk += "".join("NoOp {\n inputs 0\n name Filler%d\n}\n" % i for i in range(1, 26))
    nk += 'Read {\n inputs 0\n file "%s/masks.exr"\n raw true\n name Masks\n}\nset M [stack 0]\n' % work
    nk += 'Read {\n inputs 0\n file "%s/plate.exr"\n name Plate\n}\nset P [stack 0]\n' % work
    nk += "push $M\npush $P\nMatAnyone2 {\n inputs 2\n name Node\n}\n"
    with open(work + "/test.nk", "w") as f:
        f.write(nk)
    driver = DRIVER
    for key, value in (("@PLUGIN@", repr(ROOT + "/nuke")), ("@SCRIPT@", repr(work + "/test.nk")),
                       ("@WORK@", repr(work)), ("@W@", str(width)), ("@H@", str(height))):
        driver = driver.replace(key, value)
    with open(work + "/driver.py", "w") as f:
        f.write(driver)

    r = subprocess.run([NUKE, "--nc", "-t", work + "/driver.py"], capture_output=True, text=True,
                       timeout=600, stdin=subprocess.DEVNULL)
    if not os.path.isfile(work + "/out.json"):
        check(label + "Nuke run", False, (r.stdout + r.stderr)[-1500:])
        print("work folder kept:", work)
        return
    out = json.load(open(work + "/out.json"))
    close = lambda a, b: bool(np.allclose(a, b, atol=0.01))

    check(label + "node output keeps the plate size", out["size"] == [width, height], str(out["size"]))
    check(label + "unsolved node leaves the plate unchanged", close(out["unsolved"], out["plate"]))
    check(label + "mattes arrive as channels", all(c in out["channels"] for c in ("matte.anna", "matte.ben")),
          str(out["channels"]))
    check(label + "anna only in matte.anna", close(out["matte.anna"], [1, 0, 0]), str(out["matte.anna"]))
    check(label + "ben only in matte.ben", close(out["matte.ben"], [0, 1, 0]), str(out["matte.ben"]))
    check(label + "alpha is both people", close(out["rgba.alpha"], [1, 1, 0]), str(out["rgba.alpha"]))
    check(label + "plate colour untouched", close(out["rgba.red"], [0.18] * 3), str(out["rgba.red"]))
    check(label + "mask layers listed", out["layers"] == ["person_anna.alpha"], str(out["layers"]))
    if width <= 1920:
        for premult, red in ((0, [0.18, 0.18, 0.18]), (1, [0.18, 0.18, 0])):
            got = render_points(work + "/render%d.1001.exr" % premult)
            name = "rendered output, premultiply " + ("on" if premult else "off")
            check(label + name, close(got["R"], red) and close(got["A"], [1, 1, 0])
                  and close(got["matte.anna"], [1, 0, 0]) and close(got["matte.ben"], [0, 1, 0]), str(got))

    for colour, expected, name in ((0, 0.461, "as read is written as sRGB"), (1, 0.18, "LogC3 is written raw"),
                                   (6, 0.18, "RED Log3G10 is written raw")):
        img = cv2.imread(work + "/src%d.1001.png" % colour, cv2.IMREAD_UNCHANGED)
        value = None if img is None else img[small_h // 2, small_w // 2, 0] / 65535.0
        check(label + "plate " + name, img is not None and img.shape[:2] == (small_h, small_w)
              and abs(value - expected) < 0.005,
              "%s %s" % (None if img is None else img.shape[:2], value))
    mask = cv2.imread(work + "/mask.1001.png", cv2.IMREAD_UNCHANGED)
    if mask is None:
        check(label + "mask layer written", False)
    else:
        m = mask[..., 0] > 32767
        xs = np.where(m.any(axis=0))[0] / m.shape[1]
        check(label + "mask layer written", len(xs) > 0 and abs(xs.min() - 0.1) < 0.01 and abs(xs.max() - 0.3) < 0.01,
              str(mask.shape[:2]))
    shutil.rmtree(work, ignore_errors=True)


def main():
    run(1920, 1080)
    run(4096, 2312)
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if results and all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
