"""
MatAnyone2 for Nuke - node creation and solve logic.

The node is a Group with two inputs:
  0 "src"  : the plate
  1 "mask" : anything whose ALPHA marks the person on the mask frame (Roto, RotoPaint, a keyer...)

"Solve" renders the plate + one mask frame to a cache folder, runs ma2_worker.py in a separate
Python (the MatAnyone2 venv) and loads the resulting alpha back into the Group.
PyTorch never loads inside Nuke, so Nuke stays responsive and the GPU memory is freed when the job ends.
"""
import json
import os
import subprocess
import sys
import threading
import time

import nuke

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(PLUGIN_DIR, "matanyone2_config.json")
SIZES = ["480", "720", "900", "1080", "full"]
_jobs = {}  # node full name -> subprocess.Popen


# ----------------------------------------------------------------------------- config
def load_config():
    cfg = {
        # python.exe of the venv created in the install step
        "python": os.environ.get("MA2_PYTHON",
                                 os.path.join(os.path.dirname(PLUGIN_DIR), "venv", "Scripts", "python.exe")),
        # path to worker/ma2_worker.py
        "worker": os.environ.get("MA2_WORKER",
                                 os.path.join(os.path.dirname(PLUGIN_DIR), "worker", "ma2_worker.py")),
        "cache_root": os.environ.get("MA2_CACHE", ""),
    }
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            cfg.update({k: v for k, v in json.load(f).items() if v})
    if not cfg["cache_root"]:
        cfg["cache_root"] = os.path.join(os.path.expanduser("~"), "matanyone2_cache")
    return cfg


# ----------------------------------------------------------------------------- node
def create_node():
    g = nuke.createNode("Group", inpanel=False)
    g.setName("MatAnyone2")
    g.begin()
    src = nuke.nodes.Input(name="src")
    nuke.nodes.Input(name="mask")  # read from outside by solve(); nothing inside uses it
    read = nuke.nodes.Read(name="AlphaRead")
    read["raw"].setValue(True)           # alpha PNGs are data, no colour conversion
    read["on_error"].setValue("black")
    copy = nuke.nodes.Copy(from0="rgba.red", to0="rgba.alpha")
    copy.setInput(0, src)                # B: plate
    copy.setInput(1, read)               # A: alpha
    prem = nuke.nodes.Premult()
    prem.setInput(0, copy)
    prem["disable"].setExpression("!parent.premult")
    sw = nuke.nodes.Switch(name="ResultSwitch")
    sw.setInput(0, src)                  # 0 = passthrough until solved
    sw.setInput(1, prem)
    sw["which"].setExpression("parent.solved")
    out = nuke.nodes.Output()
    out.setInput(0, sw)
    g.end()

    cfg = load_config()
    g.addKnob(nuke.Tab_Knob("ma2_tab", "MatAnyone2"))
    k = nuke.Int_Knob("ref_frame", "mask frame")
    k.setValue(nuke.frame())
    k.setTooltip("Frame on which the mask input is valid. The shot is solved forward and backward from it.")
    g.addKnob(k)
    k = nuke.PyScript_Knob("ref_here", "use current frame", "nuke.thisNode()['ref_frame'].setValue(nuke.frame())")
    g.addKnob(k)
    g.addKnob(nuke.Int_Knob("first", "frame range"))
    k = nuke.Int_Knob("last", "")
    k.clearFlag(nuke.STARTLINE)
    g.addKnob(k)
    k = nuke.PyScript_Knob("range_input", "from input", "import matanyone2_nuke; matanyone2_nuke.set_range(nuke.thisNode())")
    g.addKnob(k)
    k = nuke.Enumeration_Knob("max_size", "process size", SIZES)
    k.setValue("720")
    k.setTooltip("Short side the network sees. Alpha is scaled back to plate size.\n"
                 "8 GB GPU: 720 is safe, 900 usually fine, 1080 is close to the limit.")
    g.addKnob(k)
    for name, label, val, tip in [
        ("warmup", "warmup", 10, "Extra passes on the mask frame before propagating."),
        ("erode", "mask erode", 10, "Erode the input mask by this many px (helps loose roto)."),
        ("dilate", "mask dilate", 10, "Dilate the input mask by this many px (applied before erode)."),
    ]:
        k = nuke.Int_Knob(name, label)
        k.setValue(val)
        k.setTooltip(tip)
        g.addKnob(k)
    k = nuke.File_Knob("cache_dir", "cache folder")
    k.setValue(cfg["cache_root"].replace("\\", "/"))
    g.addKnob(k)
    g.addKnob(nuke.Boolean_Knob("premult", "premultiply"))
    g["premult"].setFlag(nuke.STARTLINE)
    g.addKnob(nuke.Text_Knob("div1", ""))
    k = nuke.PyScript_Knob("solve_btn", "<b>Solve</b>", "import matanyone2_nuke; matanyone2_nuke.solve(nuke.thisNode())")
    g.addKnob(k)
    k = nuke.PyScript_Knob("cancel_btn", "Cancel", "import matanyone2_nuke; matanyone2_nuke.cancel(nuke.thisNode())")
    g.addKnob(k)
    k = nuke.PyScript_Knob("open_btn", "Open cache", "import matanyone2_nuke; matanyone2_nuke.open_cache(nuke.thisNode())")
    g.addKnob(k)
    g.addKnob(nuke.Text_Knob("status", "status", "not solved"))
    k = nuke.Boolean_Knob("solved", "solved")
    k.setVisible(False)
    g.addKnob(k)
    k = nuke.String_Knob("job_dir", "job dir")
    k.setVisible(False)
    g.addKnob(k)
    if g.input(0) is not None:
        set_range(g)
    return g


def set_range(node):
    src = node.input(0)
    if src is None:
        nuke.message("Connect the plate to the 'src' input first.")
        return
    node["first"].setValue(int(src.firstFrame()))
    node["last"].setValue(int(src.lastFrame()))


def _status(node, text):
    node["status"].setValue(text)


def open_cache(node):
    path = node["job_dir"].value() or node["cache_dir"].value()
    if path and os.path.isdir(path):
        if sys.platform.startswith("win"):
            os.startfile(path)
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


def cancel(node):
    p = _jobs.get(node.fullName())
    if p and p.poll() is None:
        p.kill()
        _status(node, "cancelled")


# ----------------------------------------------------------------------------- solve
def _render(parent, inp, pattern, first, last, mask=False):
    """Render `inp` to disk with a temporary Write node created next to the MatAnyone2 node."""
    with parent:
        nodes = []
        src = inp
        if mask:
            e = nuke.nodes.Expression(expr0="a", expr1="a", expr2="a")  # alpha -> rgb
            e.setInput(0, src)
            nodes.append(e)
            src = e
        w = nuke.nodes.Write(file=pattern, file_type="png", channels="rgb")
        w["datatype"].setValue("16 bit")
        w["create_directories"].setValue(True)
        if mask:
            w["raw"].setValue(True)
        # plate: Write's default colourspace for PNG (project "16-bit files" LUT, normally sRGB)
        w.setInput(0, src)
        nodes.append(w)
        try:
            nuke.execute(w, first, last)
        finally:
            for n in nodes:
                nuke.delete(n)


def solve(node):
    cfg = load_config()
    py, worker = cfg["python"], cfg["worker"]
    if not py or not os.path.isfile(py):
        nuke.message("MatAnyone2: python not found.\nSet \"python\" in\n%s\nor the MA2_PYTHON env var." % CONFIG_PATH)
        return
    if not os.path.isfile(worker):
        nuke.message("MatAnyone2: worker script not found:\n%s" % worker)
        return
    src, msk = node.input(0), node.input(1)
    if src is None or msk is None:
        nuke.message("Connect the plate to 'src' and a Roto (alpha) to 'mask'.")
        return
    if _jobs.get(node.fullName()) and _jobs[node.fullName()].poll() is None:
        nuke.message("This node is already solving.")
        return

    first, last, ref = int(node["first"].value()), int(node["last"].value()), int(node["ref_frame"].value())
    if not (first <= ref <= last):
        nuke.message("Mask frame %d is outside the frame range %d-%d." % (ref, first, last))
        return

    job = os.path.join(node["cache_dir"].value(), "%s_%s" % (node.name(), time.strftime("%Y%m%d_%H%M%S")))
    job = job.replace("\\", "/")
    src_pat = job + "/src/src.%04d.png"
    mask_pat = job + "/mask/mask.%04d.png"
    out_pat = job + "/alpha/alpha.%04d.png"

    parent = node.parent()
    _status(node, "writing plate frames...")
    try:
        _render(parent, src, src_pat, first, last)
        _render(parent, msk, mask_pat, ref, ref, mask=True)
    except RuntimeError as e:  # user cancelled the render, or a read error
        _status(node, "failed while writing frames: %s" % e)
        return

    size = node["max_size"].value()
    cmd = [py, "-u", worker,
           "--frames", src_pat, "--mask", mask_pat % ref,
           "--first", str(first), "--last", str(last), "--ref", str(ref),
           "--out", out_pat, "--max-size", "-1" if size == "full" else size,
           "--warmup", str(int(node["warmup"].value())),
           "--erode", str(int(node["erode"].value())),
           "--dilate", str(int(node["dilate"].value()))]

    env = dict(os.environ)
    for var in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):  # Nuke's own Python must not leak into the venv
        env.pop(var, None)
    flags = 0x08000000 if sys.platform.startswith("win") else 0  # CREATE_NO_WINDOW
    with open(job + "/command.txt", "w") as f:
        f.write(subprocess.list2cmdline(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            creationflags=flags, universal_newlines=True, bufsize=1)
    _jobs[node.fullName()] = proc
    node["job_dir"].setValue(job)
    _status(node, "solving...")
    threading.Thread(target=_watch, args=(node.fullName(), proc, job, out_pat, first, last), daemon=True).start()


def _watch(node_name, proc, job, out_pat, first, last):
    task = nuke.ProgressTask("MatAnyone2: %s" % node_name)
    log_lines, result, error = [], None, None
    with open(job + "/worker_log.txt", "w") as logf:
        for line in proc.stdout:
            line = line.rstrip()
            logf.write(line + "\n")
            logf.flush()
            log_lines.append(line)
            if task.isCancelled():
                proc.kill()
                error = "cancelled"
                break
            if line.startswith("PROGRESS"):
                done, total = line.split()[1:3]
                task.setProgress(int(100 * int(done) / max(1, int(total))))
                task.setMessage(line)
            elif line.startswith("INFO"):
                task.setMessage(line[5:])
            elif line.startswith("DONE"):
                result = line[5:]
            elif line.startswith("ERROR"):
                error = line[6:]
    proc.wait()
    del task
    if result is None and error is None:
        error = "worker exited with code %s - see worker_log.txt" % proc.returncode
    nuke.executeInMainThread(_finish, args=(node_name, out_pat, first, last, result, error))


def _finish(node_name, out_pat, first, last, result, error):
    node = nuke.toNode(node_name)
    if node is None:
        return
    if error:
        _status(node, "<font color='#e66'>%s</font>" % error)
        if "out of memory" in error.lower():
            nuke.message("MatAnyone2 ran out of GPU memory.\nLower 'process size' (e.g. 720) and solve again.")
        return
    with node:
        read = nuke.toNode("AlphaRead")
        read["file"].fromUserText(out_pat.replace("%04d", "####") + " %d-%d" % (first, last))
        read["raw"].setValue(True)
        read["reload"].execute()
    node["solved"].setValue(True)
    _status(node, "solved: " + result)
