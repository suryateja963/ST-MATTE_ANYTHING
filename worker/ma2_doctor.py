"""
Checks an install and says how to fix what is wrong. Changes nothing and sends nothing.

  check_install.bat              (or: python worker\\ma2_doctor.py)
  check_install.bat --solve      also mattes two frames of the sample clip, start to finish

Uses only the standard library, so it still runs when the install itself is broken.
Exit code 0: ready (warnings allowed). 1: something will stop a solve.
"""
import argparse
import ast
import ctypes
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0
GB = 2.0 ** 30

# Runs inside the worker's Python; prints one JSON line.
PROBE = r'''
import json, sys, importlib.metadata as m
out = {"python": "%d.%d.%d" % sys.version_info[:3], "versions": {}, "errors": {}}
for d in m.distributions():
    name = d.metadata["Name"]
    if name:
        out["versions"][name.lower().replace("_", "-")] = d.version
for name in ("torch", "cv2", "OpenEXR", "matanyone2.inference.inference_core"):
    try:
        __import__(name)
    except Exception as e:
        out["errors"][name] = "%s: %s" % (type(e).__name__, str(e)[:300])
if "torch" not in out["errors"]:
    import torch
    out["cuda"] = torch.cuda.is_available()
    if out["cuda"]:
        p = torch.cuda.get_device_properties(0)
        out["gpu"], out["vram"] = p.name, p.total_memory
        try:   # a card too new or too old for this PyTorch is listed, but fails on real work
            x = torch.ones(1, 1, 8, 8, device="cuda")
            torch.nn.functional.conv2d(x, x[..., :3, :3]).sum().item()
        except Exception as e:
            out["errors"]["gpu"] = "%s: %s" % (type(e).__name__, str(e)[:300])
print("PROBE" + json.dumps(out))
'''


class Report:
    def __init__(self, home):
        self.home, self.failed, self.warned = home, 0, 0

    def line(self, kind, text, fix=None):
        self.failed += kind == "FAIL"
        self.warned += kind == "WARN"
        for t in ["%-5s %s" % (kind, text)] + (["      -> " + fix] if fix else []):
            print(self.hide(t), flush=True)

    def hide(self, text):
        """The user's folder is shown as ~, so the report can be pasted into a public issue."""
        for home in {self.home, self.home.replace("\\", "/")}:
            text = re.sub(re.escape(home), "~", text, flags=re.I)
        return text


def same(a, b):
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def clean_env():
    return {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP")}


def load_config(root, home, rep):
    """The same places, in the same order, as nuke/matanyone2_nuke.py."""
    cfg = {"python": os.environ.get("MA2_PYTHON", os.path.join(root, "venv", "Scripts", "python.exe")),
           "worker": os.environ.get("MA2_WORKER", os.path.join(root, "worker", "ma2_worker.py")),
           "cache_root": os.environ.get("MA2_CACHE", "")}
    path = os.path.join(root, "nuke", "matanyone2_config.json")
    if os.path.isfile(path):
        try:
            with open(path) as f:
                cfg.update({k: v for k, v in json.load(f).items() if v})
        except (ValueError, AttributeError) as e:
            rep.line("FAIL", "settings file cannot be read: %s (%s)" % (path, e),
                     "Fix the JSON. Write paths with / or \\\\, not a single \\.")
    cfg["cache_root"] = cfg["cache_root"] or os.path.join(home, "matanyone2_cache")
    return cfg


def check_files(root, rep):
    need = ["worker/ma2_worker.py", "worker/ma2_queue.py", "worker/ma2_refine.py", "worker/ma2_watermark.py",
            "worker/ma2_colour.py", "nuke/MatAnyone2.gizmo", "nuke/matanyone2_nuke.py", "nuke/menu.py", "requirements.txt"]
    missing = [n for n in need if not os.path.isfile(os.path.join(root, n))]
    if missing:
        rep.line("FAIL", "plugin files are missing: " + ", ".join(missing), "Download the plugin again.")
    else:
        rep.line("OK", "plugin files")


def check_python(cfg, root, rep):
    """Returns what the worker's Python reported, or None if it does not run."""
    fix = "Run install_windows.bat in the plugin folder."
    if not os.path.isfile(cfg["python"]):
        rep.line("FAIL", "the worker's Python is missing: %s" % cfg["python"], fix)
        return None
    try:
        r = subprocess.run([cfg["python"], "-c", PROBE], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           env=clean_env(), cwd=tempfile.gettempdir(), creationflags=NO_WINDOW, timeout=180)
        info = json.loads([x for x in r.stdout.splitlines() if x.startswith("PROBE")][-1][5:])
    except (OSError, subprocess.TimeoutExpired, IndexError, ValueError) as e:
        rep.line("FAIL", "the worker's Python does not run (%s)" % type(e).__name__,
                 "Rename or delete the venv folder, then: " + fix)
        return None
    if info["python"].startswith("3.11."):
        rep.line("OK", "Python %s" % info["python"])
    else:
        rep.line("WARN", "Python %s; the plugin was tested with 3.11" % info["python"], "If solves fail, reinstall with Python 3.11.")

    wrong = []
    try:
        with open(os.path.join(root, "requirements.txt")) as f:
            pins = re.findall(r"^([A-Za-z0-9_.-]+)==(\S+)", f.read(), re.M)
    except OSError:
        pins = []
    for name, version in pins:
        have = info["versions"].get(name.lower().replace("_", "-"))
        if have != version:
            wrong.append("%s %s (tested with %s)" % (name, have or "missing", version))
    if any(" missing " in w for w in wrong):
        rep.line("FAIL", "packages: " + ", ".join(wrong), fix)
    elif wrong:
        rep.line("WARN", "different package versions: " + ", ".join(wrong), "Run install_windows.bat to get the tested versions.")
    else:
        rep.line("OK", "all %d packages at the tested versions" % len(pins))
    for name in ("torch", "cv2", "OpenEXR", "matanyone2.inference.inference_core"):
        if name in info["errors"]:
            rep.line("FAIL", "%s does not load: %s" % (name.split(".")[0], info["errors"][name]), fix)
    return info


def check_gpu(info, rep):
    if "torch" in info["errors"]:
        return
    if not info.get("cuda"):
        return rep.line("FAIL", "PyTorch sees no NVIDIA GPU, and the Nuke node needs one",
                        "Install or update the NVIDIA driver and restart. (The command line worker can run slowly with --device cpu.)")
    if "gpu" in info["errors"]:
        return rep.line("FAIL", "the GPU %s fails on a small test: %s" % (info["gpu"], info["errors"]["gpu"]), "Update the NVIDIA driver.")
    size = info["vram"] / GB
    text = "GPU %s, %.1f GB" % (info["gpu"], size)
    if size < 2.5:
        rep.line("WARN", text, "Little memory: use process size 480 or 720. 900 ran out of memory with 2 GB in tests.")
    elif size < 3.8:
        rep.line("WARN", text, "Process size 900 is a tight fit; use 720 if a solve runs out of memory.")
    else:
        rep.line("OK", text)


def model_checksum(worker):
    with open(worker, encoding="utf-8") as f:
        return re.search(r'CKPT_SHA256 = "([0-9a-f]{64})"', f.read()).group(1)


def check_model(cfg, rep):
    path = os.path.join(os.path.dirname(cfg["worker"]), "pretrained_models", "matanyone2.pth")
    if not os.path.isfile(path):
        return rep.line("WARN", "the model file is not here yet", "It downloads (141 MB) during the first solve. Offline: copy matanyone2.pth to %s"
                        % os.path.dirname(path))
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    try:
        good = digest.hexdigest() == model_checksum(cfg["worker"])
    except (OSError, AttributeError):
        return rep.line("WARN", "the model file is here, but its checksum could not be compared")
    if good:
        rep.line("OK", "model file, checksum matches")
    else:
        rep.line("FAIL", "the model file is damaged or not the tested one: %s" % path, "Delete it; the next solve downloads it again.")


def check_disk(cfg, rep):
    folder = cfg["cache_root"]
    probe = folder
    while not os.path.isdir(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    fix = "Set cache_root in nuke/matanyone2_config.json to a folder on a drive with space."
    try:
        with tempfile.TemporaryFile(dir=probe):       # gone as soon as it is closed
            pass
        free = shutil.disk_usage(probe).free / GB
    except OSError as e:
        return rep.line("FAIL", "cannot write to the cache folder %s (%s)" % (folder, e.strerror or e), fix)
    if free < 1:
        rep.line("FAIL", "cache folder %s: only %.1f GB free" % (folder, free), fix)
    elif free < 10:
        rep.line("WARN", "cache folder %s: %.1f GB free, long shots may not fit" % (folder, free), fix)
    else:
        rep.line("OK", "cache folder %s, %.0f GB free" % (folder, free))


def check_memory(rep):
    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (n, ctypes.c_ulonglong) for n in ("total", "free", "page", "page_free", "virtual", "virtual_free", "extended")]
    s = Status()
    s.length = ctypes.sizeof(s)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s)):
        return
    text = "memory: %.0f GB, %.1f GB free now" % (s.total / GB, s.free / GB)
    if s.free < 3 * GB:
        rep.line("WARN", text, "A 4K solve needs about 3 GB. Close other programs if it is slow or fails.")
    else:
        rep.line("OK", text)


def plugin_paths(path):
    """Folders a Nuke start-up file adds with a plain text path; None if the file cannot be read as Python."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            tree = ast.parse(f.read())
    except (OSError, SyntaxError, ValueError):
        return None
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", "") in ("pluginAddPath", "pluginAppendPath"):
            for a in node.args:
                for text in (a.elts if isinstance(a, (ast.List, ast.Tuple)) else [a]):
                    if isinstance(text, ast.Constant) and isinstance(text.value, str):
                        found.append(os.path.join(os.path.dirname(path), os.path.expanduser(text.value)))
    return found


def check_nuke(root, home, rep):
    wanted = os.path.join(root, "nuke")
    apps = glob.glob(os.path.join(os.environ.get("ProgramFiles", r"C:\Program Files"), "Nuke*", "Nuke[0-9]*.exe"))
    if apps:
        names = sorted({os.path.basename(os.path.dirname(a)) for a in apps})
        rep.line("OK", "Nuke found: %s (the plugin was tested with 17.1)" % ", ".join(names))
    else:
        rep.line("WARN", "Nuke was not found in Program Files", "Fine if it is somewhere else, or if you only use the command line tool.")
    folders = [os.path.join(home, ".nuke")] + [p for p in os.environ.get("NUKE_PATH", "").split(os.pathsep) if p]
    add = 'Add this line to %s: nuke.pluginAddPath("%s")' % (os.path.join(home, ".nuke", "init.py"), wanted.replace("\\", "/"))
    if any(same(p, wanted) for p in folders):
        return rep.line("OK", "Nuke loads the plugin (NUKE_PATH)")
    stale = []
    for folder in folders:
        for name in ("init.py", "menu.py"):
            path = os.path.join(folder, name)
            if not os.path.isfile(path):
                continue
            paths = plugin_paths(path)
            if paths is None:
                rep.line("WARN", "%s has a Python error, so Nuke may stop reading it" % path, "Open it and fix the error.")
                continue
            if any(same(p, wanted) for p in paths):
                return rep.line("OK", "Nuke loads the plugin (%s)" % path)
            stale += [p for p in paths if os.path.isfile(os.path.join(p, "MatAnyone2.gizmo"))]
    if stale:
        rep.line("WARN", "Nuke loads another copy of the plugin: %s" % stale[0], "Remove that line from the start-up file. " + add)
    else:
        rep.line("WARN", "Nuke is not set up to load the plugin", add)


def check_solve(cfg, root, rep):
    clip = os.path.join(root, "MatAnyone2", "inputs", "video", "test-sample1", "%05d.jpg")
    mask = os.path.join(root, "MatAnyone2", "inputs", "mask", "test-sample1.png")
    if not os.path.isfile(mask):
        return rep.line("WARN", "test solve skipped: the sample clip is missing")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [cfg["python"], cfg["worker"], "--frames", clip, "--mask", mask, "--first", "0", "--last", "1", "--ref", "0",
               "--max-size", "480", "--out", os.path.join(tmp, "a.%04d.png")]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=clean_env(),
                               creationflags=NO_WINDOW, timeout=600)
        except subprocess.TimeoutExpired:
            return rep.line("FAIL", "test solve did not finish in 10 minutes")
        made = [os.path.isfile(os.path.join(tmp, "a.%04d.png" % i)) for i in range(2)]
    if r.returncode == 0 and all(made):
        rep.line("OK", "test solve of two frames")
    else:
        last = (r.stdout + r.stderr).strip().splitlines()[-1:] or ["no message"]
        rep.line("FAIL", "test solve failed: %s" % last[0][:400])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Checks the MatAnyone2 for Nuke install")
    ap.add_argument("--solve", action="store_true", help="also matte two frames of the sample clip")
    ap.add_argument("--root", default=os.path.dirname(HERE), help=argparse.SUPPRESS)
    ap.add_argument("--home", default=os.path.expanduser("~"), help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    rep = Report(a.home)
    if not sys.platform.startswith("win"):
        rep.line("FAIL", "this plugin only runs on Windows")
        return 1
    check_files(a.root, rep)
    cfg = load_config(a.root, a.home, rep)
    info = check_python(cfg, a.root, rep)
    if info:
        check_gpu(info, rep)
    check_model(cfg, rep)
    check_memory(rep)
    check_disk(cfg, rep)
    check_nuke(a.root, a.home, rep)
    if a.solve and rep.failed:
        rep.line("WARN", "test solve skipped: fix the problems above first")
    elif a.solve:
        check_solve(cfg, a.root, rep)
    print()
    print("%d problem(s) will stop a solve, %d warning(s)." % (rep.failed, rep.warned) if rep.failed else
          "Ready to use, %d warning(s)." % rep.warned if rep.warned else "Ready to use.")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
