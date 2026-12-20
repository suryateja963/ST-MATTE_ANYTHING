"""
Runs the Step 2 spike in Nuke Non-commercial.

  venv\\Scripts\\python.exe tests\\nuke_spike\\run_spike.py          terminal mode
  venv\\Scripts\\python.exe tests\\nuke_spike\\run_spike.py --gui    normal window (opens and closes Nuke)
  venv\\Scripts\\python.exe tests\\nuke_spike\\run_spike.py --open   leaves Nuke open so you can click the button
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import OpenEXR

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
NUKE = os.environ.get("NUKE_EXE", r"C:\Program Files\Nuke17.1v3\Nuke17.1.exe")
PRESSES = 12
W, H = 320, 180


def exr(path, channels):
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage}
    OpenEXR.File(header, channels).write(path)


def plane(x0, x1):
    a = np.zeros((H, W), np.float16)
    a[40:140, x0:x1] = 1
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--open", action="store_true")
    a = ap.parse_args()
    work = tempfile.mkdtemp(prefix="ma2spike_").replace("\\", "/")

    # masks with two named layers, and a matte "made by the worker"
    exr(work + "/masks.exr", {"A": plane(0, W), "person_anna.A": plane(20, 120), "person_ben.A": plane(180, 300)})
    exr(work + "/matte.1001.exr", {"A": plane(20, 300), "matte.anna": plane(20, 120), "matte.ben": plane(180, 300)})

    nk = 'Root {\n inputs 0\n first_frame 1001\n last_frame 1001\n format "320 180 0 0 320 180 1 spike"\n}\n'
    nk += "".join("NoOp {\n inputs 0\n name Filler%d\n}\n" % i for i in range(1, 26))
    nk += 'Read {\n inputs 0\n file "%s/masks.exr"\n raw true\n name Masks\n}\n' % work
    nk += "set M [stack 0]\n"
    nk += "Constant {\n inputs 0\n name Plate\n}\n"
    nk += 'push $M\nMA2Spike {\n inputs 2\n work "%s"\n name Spike\n}\n' % work
    with open(work + "/spike.nk", "w") as f:
        f.write(nk)

    if a.open:
        subprocess.Popen([NUKE, "--nc", work + "/spike.nk"], env=dict(os.environ, NUKE_PATH=HERE))
        print("Nuke is opening. Select the Spike node, press Run checks, then read", work + "/result.txt")
        return 0

    # this is what a user does: find the node once, press its button many times
    driver = (
        "import nuke, os\n"
        "nuke.pluginAddPath(%r)\n"
        "nuke.scriptReadFile(%r)\n"
        "n = nuke.toNode('Spike')\n"
        "print('>> node found', bool(n), 'gui', nuke.env['gui'], flush=True)\n"
        "for i in range(%d):\n"
        "    n['run'].execute()\n"
    ) % (HERE, work + "/spike.nk", PRESSES)
    env = dict(os.environ)
    if a.gui:
        # menu.py runs at start-up of the normal window; it lives only in this temp folder
        with open(work + "/menu.py", "w") as f:
            f.write("try:\n" + "".join("    " + l + "\n" for l in driver.splitlines())
                    + "except Exception as e:\n    open(%r, 'a').write('ERROR %%s\\n' %% e)\n" % (work + "/result.txt")
                    + "os._exit(0)\n")
        env["NUKE_PATH"] = work
        cmd = [NUKE, "--nc"]
    else:
        with open(work + "/driver.py", "w") as f:
            f.write(driver)
        cmd = [NUKE, "--nc", "-t", work + "/driver.py"]

    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=240, stdin=subprocess.DEVNULL)
        output = r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        output = "TIMEOUT: Nuke did not finish (a dialog may be waiting)"

    lines = []
    if os.path.isfile(work + "/result.txt"):
        lines = open(work + "/result.txt").read().splitlines()
    for text in sorted(set(lines)):
        print("%2d x %s" % (lines.count(text), text))
    ok = (len(lines) == PRESSES
          and all("layers=person_anna,person_ben" in l and "wrote=True" in l and "wrote=False" not in l
                  and "matte.anna" in l and "matte.ben" in l and "ERROR" not in l for l in lines))
    used = [int(l.split("lookups_used=")[1]) for l in lines if "lookups_used=" in l]
    ok = ok and bool(used) and max(used) <= 8
    print("PASS" if ok else "FAIL")
    if not ok:
        print(output[-3000:])
        print("work folder kept:", work)
    else:
        shutil.rmtree(work, ignore_errors=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
