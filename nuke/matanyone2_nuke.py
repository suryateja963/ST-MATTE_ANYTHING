"""
Button actions for the MatAnyone2 node (MatAnyone2.gizmo).

Solve renders the plate and the masks into a job folder and adds it to the queue
(worker/ma2_queue.py), which runs the worker in a separate Python, so PyTorch
never loads inside Nuke.

Nuke Non-commercial gives Python about 10 node lookups each time a button is
pressed, so every button here fetches as few nodes as it can, and keeps hold of
the ones it has.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time

import nuke

PLUGIN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PLUGIN_DIR)
CONFIG_PATH = os.path.join(PLUGIN_DIR, "matanyone2_config.json")
sys.path.append(os.path.join(ROOT_DIR, "worker"))
import ma2_queue  # noqa: E402  (standard library only)


# ----------------------------------------------------------------------------- config
def load_config():
    cfg = {
        "python": os.environ.get("MA2_PYTHON", os.path.join(ROOT_DIR, "venv", "Scripts", "python.exe")),
        "worker": os.environ.get("MA2_WORKER", os.path.join(ROOT_DIR, "worker", "ma2_worker.py")),
        "cache_root": os.environ.get("MA2_CACHE", ""),
    }
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            cfg.update({k: v for k, v in json.load(f).items() if v})
    if not cfg["cache_root"]:
        cfg["cache_root"] = os.path.join(os.path.expanduser("~"), "matanyone2_cache")
    # one queue per machine, whatever cache folder a node uses
    cfg["queue"] = os.environ.get("MA2_QUEUE") or os.path.join(cfg["cache_root"], "_queue")
    return cfg


def cache_root(node):
    return (node["cache_dir"].value() or load_config()["cache_root"]).replace("\\", "/")


def clean_env():
    env = dict(os.environ)
    for var in ("PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP"):  # Nuke's own Python must not leak into the venv
        env.pop(var, None)
    return env


PLATE_COLOURS = ("srgb", "logc3", "logc4", "slog3", "slog3sg3", "vlog", "log3g10")  # same order as the menu in the gizmo
NO_WINDOW = 0x08000000 if sys.platform.startswith("win") else 0


def set_status(node, text):
    node["status"].setValue(text)


# ----------------------------------------------------------------------------- buttons
def add_mask_frame(node):
    frames = set(mask_frames(node))
    frames.add(nuke.frame())
    node["mask_frames"].setValue(", ".join(str(f) for f in sorted(frames)))


def mask_frames(node):
    text = node["mask_frames"].value()
    try:
        return sorted({int(part) for part in text.replace(",", " ").split()})
    except ValueError:
        raise ValueError("mask frames must be numbers, not %r" % text)


def check_setup(cfg):
    """Problems that would stop a solve, found before anything is rendered."""
    if not os.path.isfile(cfg["python"]):
        return "Python for the worker was not found:\n%s\nRun install_windows.bat." % cfg["python"]
    if not os.path.isfile(cfg["worker"]):
        return "The worker script was not found:\n%s" % cfg["worker"]
    try:
        r = subprocess.run([cfg["python"], "-c", "import torch, matanyone2; print(torch.cuda.is_available())"],
                           capture_output=True, text=True, env=clean_env(), creationflags=NO_WINDOW, timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        return "The worker's Python did not start:\n%s" % e
    if r.returncode != 0:
        return "PyTorch or MatAnyone2 is not installed properly:\n%s" % r.stderr[-600:]
    if not r.stdout.strip().endswith("True"):
        return "No NVIDIA GPU is available to PyTorch. Check the driver."
    return None


def solve(node):
    try:
        _solve(node)
    except ValueError as e:
        set_status(node, str(e))
        nuke.message("MatAnyone2: %s" % e)
    except RuntimeError as e:  # a cancelled render, a read error or the node limit
        set_status(node, "failed while writing frames: %s" % e)
        nuke.message("MatAnyone2: could not write the frames.\n%s" % e)


def _solve(node):
    if ma2_queue.job_state(node["job_dir"].value())[0] in ("waiting", "running"):
        raise ValueError("this node is already queued or solving")
    src, masks = node.input(0), node.input(1)
    if src is None or masks is None:
        raise ValueError("connect the plate to 'src' and the Roto to 'masks'")

    # Reading the channels also registers the mask layers with Nuke.
    channels = masks.channels()
    layers = sorted({c.split(".")[0] for c in channels if c.startswith("person_") and c.endswith(".alpha")})
    if layers:
        people = [(layer[len("person_"):], layer + ".alpha") for layer in layers]
    elif "rgba.alpha" in channels:
        people = [("person", "a")]
    else:
        raise ValueError("the 'masks' input has no alpha and no person_<name> layer")
    for name, _ in people:
        if not re.match(r"^[A-Za-z0-9]+$", name):
            raise ValueError("layer person_%s: the name must be letters and digits only" % name)

    first, last = int(node["first"].value()), int(node["last"].value())
    if first == 0 and last == 0:
        first, last = int(src.firstFrame()), int(src.lastFrame())
        node["first"].setValue(first)
        node["last"].setValue(last)
    if last < first:
        raise ValueError("the last frame is before the first")
    marks = mask_frames(node)
    if not marks:
        raise ValueError("go to a frame where the mask is good and press 'add mask frame'")
    outside = [f for f in marks if not first <= f <= last]
    if outside:
        raise ValueError("mask frame %d is outside the frame range %d-%d" % (outside[0], first, last))

    cfg = load_config()
    problem = check_setup(cfg)
    if problem:
        raise ValueError(problem)
    model = os.path.join(os.path.dirname(cfg["worker"]), "pretrained_models", "matanyone2.pth")
    if not os.path.isfile(model) and not nuke.ask("The model file is not here yet.\nDownload it (141 MB) "
                                                  "during this solve?"):
        raise ValueError("the model file is missing: %s" % model)

    width, height = src.width(), src.height()
    scale = min(1.0, 1920.0 / width, 1080.0 / height)
    out_w, out_h = int(width * scale + 0.5), int(height * scale + 0.5)
    # Above HD, and only if asked: the worker reads the plate files itself and writes mattes at their full size.
    plates = plate_files(src, first, last) if node["full_size"].value() and scale < 1 else None
    full_w, full_h = (width, height) if plates else (out_w, out_h)
    frames = last - first + 1
    root = cache_root(node)
    os.makedirs(root, exist_ok=True)
    # plate PNGs, then the worker's intermediate and matte files, all at most this big
    need = frames * full_w * full_h * ((0 if plates else 6) + 4 * len(people)) + 500 * 2 ** 20
    free = shutil.disk_usage(root).free
    if free < need:
        raise ValueError("not enough disk space in %s: %.1f GB free, up to %.1f GB needed"
                         % (root, free / 2.0 ** 30, need / 2.0 ** 30))

    stamp = time.strftime("%Y%m%d_%H%M%S")
    job_dir = "%s/%s_%s" % (root, node.name(), stamp)
    suffix = 1
    while os.path.exists(job_dir):
        suffix += 1
        job_dir = "%s/%s_%s_%d" % (root, node.name(), stamp, suffix)
    os.makedirs(job_dir + "/src")

    size = str(node["max_size"].value())
    job = {
        "frames": "src/src.%04d.png", "first": first, "last": last, "out": "matte/matte.%04d.exr",
        "people": [{"name": name, "masks": {str(f): "mask/%s.%04d.png" % (name, f) for f in marks}}
                   for name, _ in people],
        "max_size": -1 if size == "full" else int(size),
        "warmup": int(node["warmup"].value()), "erode": int(node["erode"].value()),
        "dilate": int(node["dilate"].value()), "blend": int(node["blend"].value()),
        "colorspace": PLATE_COLOURS[int(node["plate_colour"].getValue())],
        "out_size": [out_w, out_h],
        "skip_empty_masks": True, "cancel_file": "cancel",
    }
    job["refine_edges"] = bool(node["refine_edges"].value())
    job["keep_outline"] = bool(node["keep_outline"].value())
    job["uncertainty"] = bool(node["uncertainty"].value())
    if plates:
        raw = job["colorspace"] != "srgb"
        job.update(frames=plates, out_size=[width, height],
                   colorspace=job["colorspace"] if raw else "auto",
                   plate_check={"frame": marks[0], "image": "src/check.%04d.png" % marks[0], "raw": raw})
        # these count plate pixels, so keep them the same size on the picture; "full" means HD height as before
        job["erode"], job["dilate"] = int(round(job["erode"] / scale)), int(round(job["dilate"] / scale))
        job["max_size"] = 1080 if job["max_size"] < 0 else job["max_size"]
    mark = str(node["wm_text"].value()).strip()
    if mark:
        corners = ("bottom-right", "bottom-left", "top-right", "top-left")
        job["watermark"] = {"text": mark, "corner": corners[int(node["wm_corner"].getValue())],
                            "on_matte": bool(node["wm_matte"].value())}
    with open(job_dir + "/job.json", "w") as f:
        json.dump(job, f, indent=1)
    node["job_dir"].setValue(job_dir)
    history = [p for p in node["job_history"].value().split("|") if p]
    node["job_history"].setValue("|".join(history + [job_dir]))

    set_status(node, "writing frames...")
    with node:
        write_src = nuke.toNode("WriteSrc")
        write_mask = nuke.toNode("WriteMask")
        pick = nuke.toNode("Pick")
    if plates:  # one picture, so the worker can check that the files look the same as the plate in Nuke
        write_src["file"].setValue(job_dir + "/src/check.%04d.png")
        nuke.execute(write_src, marks[0], marks[0])
    else:
        write_src["file"].setValue(job_dir + "/src/src.%04d.png")
        nuke.execute(write_src, first, last)
    for name, channel in people:
        for i in range(3):
            pick["expr%d" % i].setValue(channel)
        write_mask["file"].setValue("%s/mask/%s.%%04d.png" % (job_dir, name))
        for f in marks:
            nuke.execute(write_mask, f, f)

    submit(node, cfg, job_dir)


PLATE_FILES = (".exr", ".png", ".jpg", ".jpeg", ".tif", ".tiff")


def frame_pattern(path):
    """'plate.####.exr' or 'plate.%04d.exr' as a pattern for Python's %, or None if it is not a sequence."""
    m = re.search(r"%0?\d*d|#+", path)
    if not m or re.search(r"%0?\d*d|#+", path[m.end():]):
        return None
    number = m.group(0) if m.group(0)[0] == "%" else "%%0%dd" % len(m.group(0))
    return path[:m.start()].replace("%", "%%") + number + path[m.end():].replace("%", "%%")


def plate_files(src, first, last):
    """The files behind the plate, for the worker to read itself. Only when nothing changes them on the way."""
    read = src
    for _ in range(3):  # each step uses up one of the few node lookups Non-commercial allows
        if read is None or read.Class() != "Dot":
            break
        read = read.input(0)
    turn_off = "or turn off 'full-size mattes'"
    if read is None or read.Class() != "Read":
        raise ValueError("full-size mattes need the 'src' input to come straight from a Read node. Connect the Read, " + turn_off)
    if str(read["frame"].value()).strip():
        raise ValueError("full-size mattes cannot follow the frame offset set on the Read. Clear it, " + turn_off)
    path = nuke.filename(read) or ""
    pattern = frame_pattern(path)
    if pattern is None or os.path.splitext(path)[1].lower() not in PLATE_FILES:
        raise ValueError("full-size mattes need an EXR, PNG, JPG or TIFF sequence, not %s. Convert it, %s"
                         % (os.path.basename(path) or "an empty Read", turn_off))
    if not os.path.isabs(pattern):
        raise ValueError("full-size mattes need a full path in the Read, not %s. Change it, %s" % (path, turn_off))
    for f in range(first, last + 1):
        if not os.path.isfile(pattern % f):
            raise ValueError("missing plate frame: %s" % (pattern % f))
    return pattern


def submit(node, cfg, job_dir):
    ma2_queue.add(cfg["queue"], job_dir + "/job.json")
    start_queue(cfg)
    set_status(node, "queued... press 'load result' when it finishes")
    if nuke.env["gui"]:
        thread = threading.Thread(target=watch, args=(node.fullName(), job_dir, cfg))
        thread.daemon = True
        thread.start()


def start_queue(cfg):
    """Harmless if a queue is already running: the new process exits at once."""
    ma2_queue.start(cfg["queue"], cfg["python"], cfg["worker"], env=clean_env())


def watch(node_name, job_dir, cfg):
    """Progress bar for a queued solve; loads the result when it finishes."""
    task = nuke.ProgressTask("MatAnyone2: %s" % node_name)
    checked = time.time()
    while True:
        if task.isCancelled():
            ma2_queue.cancel(job_dir)
        state, detail = ma2_queue.job_state(job_dir)
        if state not in ("waiting", "running"):
            break
        if state == "running" and detail.endswith("%"):
            task.setProgress(int(detail[:-1]))
        task.setMessage("waiting in the queue" if state == "waiting" else detail)
        if time.time() - checked > 10:  # restart the queue if it has died
            checked = time.time()
            if not ma2_queue.queue_running(cfg["queue"]):
                start_queue(cfg)
        time.sleep(0.5)
    del task
    nuke.executeInMainThread(finished, args=(node_name, job_dir))


def finished(node_name, job_dir):
    node = nuke.toNode(node_name)
    if node is None or node["job_dir"].value() != job_dir:
        return  # renamed, deleted or re-solved: 'load result' still works
    load_result(node, quiet=True)


def cancel(node):
    job_dir = node["job_dir"].value()
    if ma2_queue.job_state(job_dir)[0] not in ("waiting", "running"):
        set_status(node, "nothing is running")
        return
    ma2_queue.cancel(job_dir)
    set_status(node, "cancelling...")


def load_result(node, quiet=False):
    job_dir = node["job_dir"].value()
    state, detail = ma2_queue.job_state(job_dir)
    if state == "done":
        node["matte_file"].setValue(job_dir + "/matte/matte.%04d.exr")
        node["loaded"].setValue(True)
        set_status(node, "solved: " + detail)
        return
    if state in ("waiting", "running"):
        cfg = load_config()
        if not ma2_queue.queue_running(cfg["queue"]):  # for example after a restart of the computer
            start_queue(cfg)
    text = {"none": "not solved", "waiting": "waiting in the queue", "running": "still solving: " + detail,
            "failed": detail, "cancelled": "cancelled"}[state]
    set_status(node, text)
    if not quiet:
        nuke.message("MatAnyone2: %s" % text)
    elif "out of memory" in detail.lower():
        nuke.message("MatAnyone2 ran out of GPU memory.\nLower 'process size' and solve again.")


def open_cache(node):
    path = node["job_dir"].value()
    if not os.path.isdir(path):
        path = cache_root(node)
    if not os.path.isdir(path):
        nuke.message("MatAnyone2: nothing has been written yet.")
    elif sys.platform.startswith("win"):
        os.startfile(path)
    else:
        subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", path])


def clear_cache(node):
    """Delete the job folders this node made, after asking."""
    history = [p for p in node["job_history"].value().split("|") if p]
    # job_history only ever holds folders that solve() made
    folders = [p for p in history if os.path.isdir(p)]
    if any(ma2_queue.job_state(p)[0] in ("waiting", "running") for p in folders):
        nuke.message("MatAnyone2: a solve is still queued or running. Cancel it first.")
        return
    if not folders:
        nuke.message("MatAnyone2: this node has no job folders to delete.")
        return
    if not nuke.ask("Delete %d job folder(s), including the loaded mattes?\n\n%s"
                    % (len(folders), "\n".join(folders))):
        return
    node["loaded"].setValue(False)
    node["matte_file"].setValue("")
    with node:
        read = nuke.toNode("ReadMatte")
    read.forceValidate()  # Nuke keeps the last matte it read open until the Read is validated again
    left = delete_folders(folders)
    node["job_dir"].setValue("")
    node["job_history"].setValue("|".join(left))
    set_status(node, "not solved")
    if left:
        nuke.message("MatAnyone2: some files are still in use and were not deleted.\n"
                     "Press 'clear cache' again later.\n\n%s" % "\n".join(left))


def delete_folders(folders, seconds=5):
    """Delete the folders and return the ones that would not go. Windows refuses
    while Nuke still has a matte open, or a cancelled worker has not exited yet."""
    nuke.clearRAMCache()
    end = time.time() + seconds
    while True:
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)
        folders = [f for f in folders if os.path.exists(f)]
        if not folders or time.time() > end:
            return folders
        time.sleep(0.25)
