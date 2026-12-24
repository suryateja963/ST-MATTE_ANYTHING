"""
Tests the install checker (worker/ma2_doctor.py) on this install and on broken copies made in a temporary folder.

  venv\\Scripts\\python.exe tests\\doctor_test.py
"""
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCTOR = os.path.join(ROOT, "worker", "ma2_doctor.py")
PYTHON = os.path.join(ROOT, "venv", "Scripts", "python.exe")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail), flush=True)


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def healthy(base):
    """A small copy of the plugin (no venv; the real one is used) and a home folder whose Nuke loads it."""
    root, home = os.path.join(base, "plugin"), os.path.join(base, "home")
    for folder in ("worker", "nuke"):
        shutil.copytree(os.path.join(ROOT, folder), os.path.join(root, folder),
                        ignore=shutil.ignore_patterns("__pycache__", "onnx_models", "pretrained_models"))
    shutil.copy(os.path.join(ROOT, "requirements.txt"), root)
    os.makedirs(root + "/worker/pretrained_models")
    model = os.path.join(ROOT, "worker", "pretrained_models", "matanyone2.pth")
    shutil.copy(model, root + "/worker/pretrained_models/matanyone2.pth")
    write(root + "/nuke/matanyone2_config.json", json.dumps({"cache_root": base + "/cache"}))
    write(home + "/.nuke/init.py", 'import nuke\nnuke.pluginAddPath("%s")\n' % (root + "/nuke").replace("\\", "/"))
    return root, home


def no_change(root, home, env):
    pass


def no_venv(root, home, env):
    env["MA2_PYTHON"] = root + "/venv/Scripts/python.exe"


def broken_python(root, home, env):
    write(root + "/bad.exe", "not a program")
    env["MA2_PYTHON"] = root + "/bad.exe"


def old_package(root, home, env):
    path = root + "/requirements.txt"
    text = open(path).read()
    write(path, text.replace("numpy==", "numpy==0.0."))


def missing_package(root, home, env):
    open(root + "/requirements.txt", "a").write("\nnot-a-real-package==1.0\n")


def no_gpu(root, home, env):
    env["CUDA_VISIBLE_DEVICES"] = "-1"


def bad_model(root, home, env):
    open(root + "/worker/pretrained_models/matanyone2.pth", "r+b").write(b"damaged")


def no_model(root, home, env):
    os.remove(root + "/worker/pretrained_models/matanyone2.pth")


def bad_config(root, home, env):
    write(root + "/nuke/matanyone2_config.json", '{"cache_root": "C:\\cache"}')


def no_drive(root, home, env):
    write(root + "/nuke/matanyone2_config.json", json.dumps({"cache_root": "Q:/nowhere/cache"}))


def missing_file(root, home, env):
    os.remove(root + "/nuke/MatAnyone2.gizmo")


def nuke_not_set_up(root, home, env):
    write(home + "/.nuke/init.py", '# nuke.pluginAddPath("%s")\n' % (root + "/nuke").replace("\\", "/"))


def other_copy(root, home, env):
    write(home + "/other/MatAnyone2.gizmo", "")
    write(home + "/.nuke/init.py", 'import nuke\nnuke.pluginAddPath("%s")\n' % (home + "/other").replace("\\", "/"))


def init_error(root, home, env):
    write(home + "/.nuke/init.py", "nuke.pluginAddPath(\n")


# damage, exit code, line kind, text on that line
CASES = [(no_change, 0, None, ""), (no_venv, 1, "FAIL", "Python is missing"), (broken_python, 1, "FAIL", "does not run"),
         (old_package, 0, "WARN", "numpy"), (missing_package, 1, "FAIL", "not-a-real-package missing"),
         (no_gpu, 1, "FAIL", "no NVIDIA GPU"), (bad_model, 1, "FAIL", "model file is damaged"),
         (no_model, 0, "WARN", "model file is not here"), (bad_config, 1, "FAIL", "settings file"),
         (no_drive, 1, "FAIL", "cannot write"), (missing_file, 1, "FAIL", "MatAnyone2.gizmo"),
         (nuke_not_set_up, 0, "WARN", "not set up"), (other_copy, 0, "WARN", "another copy"),
         (init_error, 0, "WARN", "Python error")]


def run_case(case):
    damage, code, kind, text = case
    with tempfile.TemporaryDirectory() as base:
        root, home = healthy(base)
        env = {k: v for k, v in os.environ.items() if not k.startswith("MA2_") and k != "NUKE_PATH"}
        env["MA2_PYTHON"] = PYTHON
        damage(root, home, env)
        r = subprocess.run([sys.executable, DOCTOR, "--root", root, "--home", home], env=env, capture_output=True, text=True)
    lines = r.stdout.splitlines()
    fails = [x for x in lines if x.startswith("FAIL")]
    ok = r.returncode == code and not r.stderr
    if kind:
        hit = [i for i, x in enumerate(lines) if x.startswith(kind) and text in x]
        ok = ok and len(hit) == 1 and lines[hit[0] + 1].strip().startswith("->")        # says how to fix it
    ok = ok and len(fails) == (1 if kind == "FAIL" else 0)                              # and blames nothing else
    ok = ok and home.lower() not in r.stdout.lower()
    return damage.__name__.replace("_", " "), ok, "exit %d\n%s%s" % (r.returncode, r.stdout, r.stderr)


def main():
    with concurrent.futures.ThreadPoolExecutor(3) as pool:        # each loads PyTorch, so not all at once
        for name, ok, detail in pool.map(run_case, CASES):
            check(name, ok, detail)
    r = subprocess.run([os.path.join(ROOT, "check_install.bat"), "--solve"], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    check("check_install.bat --solve on this install", r.returncode == 0 and "OK    test solve" in r.stdout, r.stdout + r.stderr)
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
