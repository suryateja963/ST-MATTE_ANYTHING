"""
Solves shot folders from the command line, with no Nuke. Mattes are written at
the full size of the plate.

  venv\\Scripts\\python.exe worker\\ma2_batch.py shots\\sh010 shots\\sh020

A shot folder:
  frames/<name>.1001.exr        the plate (.exr, .png, .jpg or .tif), one file per frame
  masks/person_<name>.1001.png  a mask: the file name gives the person and the frame
  matte/matte.1001.exr          the result: matte.<name> for each person, and A

The shots go into the same queue as the Nuke node, so only one solve uses the
GPU at a time. Closing this tool does not stop them.
"""
import argparse
import json
import os
import re
import sys
import time

import ma2_colour
import ma2_queue

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(ROOT_DIR, "nuke", "matanyone2_config.json")
FRAME = re.compile(r"^(.*?)(\d+)\.(exr|png|jpg|jpeg|tif|tiff)$", re.IGNORECASE)
MASK = re.compile(r"^person_([A-Za-z0-9]+)\.(\d+)\.png$", re.IGNORECASE)


class ShotError(Exception):
    pass


def queue_dir():
    """The same queue the Nuke node uses."""
    if os.environ.get("MA2_QUEUE"):
        return os.environ["MA2_QUEUE"]
    cache = os.environ.get("MA2_CACHE", "")
    if os.path.isfile(CONFIG_PATH):
        with open(CONFIG_PATH) as f:
            cache = json.load(f).get("cache_root") or cache
    return os.path.join(cache or os.path.join(os.path.expanduser("~"), "matanyone2_cache"), "_queue")


def listing(folder):
    if not os.path.isdir(folder):
        raise ShotError("no '%s' folder" % os.path.basename(folder))
    return sorted(os.listdir(folder))


def find_frames(shot):
    """(pattern, first, last, extension) of the image sequence in frames/."""
    sequences = {}
    for name in listing(os.path.join(shot, "frames")):
        m = FRAME.match(name)
        if m:
            sequences.setdefault((m.group(1), m.group(3)), []).append(m.group(2))
    if len(sequences) != 1:
        raise ShotError("frames/ must hold one numbered image sequence, found %d" % len(sequences))
    (prefix, ext), numbers = list(sequences.items())[0]
    frames = [int(n) for n in numbers]
    width = min(len(n) for n in numbers)
    pattern = "frames/%s%%0%dd.%s" % (prefix.replace("%", "%%"), width, ext)
    return pattern, min(frames), max(frames), ext.lower()


def find_people(shot):
    people = {}
    for name in listing(os.path.join(shot, "masks")):
        m = MASK.match(name)
        if m:
            people.setdefault(m.group(1), {})[str(int(m.group(2)))] = "masks/" + name
        elif not name.startswith("."):
            print("  ignored masks/%s (expected person_<name>.<frame>.png)" % name)
    if not people:
        raise ShotError("no masks/person_<name>.<frame>.png files")
    return [{"name": name, "masks": masks} for name, masks in sorted(people.items())]


def make_job(shot, a):
    """Write job.json in the shot folder and return its path."""
    if not os.path.isdir(shot):
        raise ShotError("not a folder")
    pattern, first, last, ext = find_frames(shot)
    colorspace = a.colorspace or ("linear" if ext == "exr" else "srgb")
    job = {"frames": pattern, "first": first, "last": last, "out": "matte/matte.%04d.exr",
           "people": find_people(shot), "max_size": a.max_size, "warmup": a.warmup, "erode": a.erode,
           "dilate": a.dilate, "blend": a.blend, "colorspace": colorspace, "cancel_file": "cancel"}
    job.update(keep_outline=a.keep_outline, refine_edges=a.refine_edges, uncertainty=a.uncertainty)
    if a.watermark:
        job["watermark"] = {"text": a.watermark, "corner": a.watermark_corner, "preview": a.watermark_preview,
                            "on_matte": a.watermark_on_matte}
    path = os.path.join(shot, "job.json")
    with open(path, "w") as f:
        json.dump(job, f, indent=1)
    print("  %d-%d, %s, read as %s" % (first, last, ", ".join(p["name"] for p in job["people"]), colorspace))
    return path


def wait(queue, shots):
    """Report each shot as it moves, until all are finished."""
    seen = {}
    checked = time.time()
    while True:
        busy = False
        for shot in shots:
            state, detail = ma2_queue.job_state(shot)
            busy |= state in ("waiting", "running")
            step = detail[:-1] if state == "running" and detail.endswith("%") else ""
            key = (state, int(step) // 10 if step else -1)  # every 10 %
            if seen.get(shot) != key:
                seen[shot] = key
                print("%-9s %s  %s" % (state, shot, "" if state == "waiting" else detail), flush=True)
        if not busy:
            return
        if time.time() - checked > 10:  # restart the queue if it has died
            checked = time.time()
            if not ma2_queue.queue_running(queue):
                ma2_queue.start(queue)
        time.sleep(0.5)


def main():
    p = argparse.ArgumentParser(description="Solve MatAnyone2 shot folders")
    p.add_argument("shots", nargs="+", help="shot folders, each with frames/ and masks/")
    p.add_argument("--colorspace", choices=ma2_colour.COLORSPACES,
                   help="colour space of the frames (default: linear for EXR, srgb otherwise)")
    p.add_argument("--max-size", type=int, default=900, help="process at this short side; -1 = full size")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--erode", type=int, default=10)
    p.add_argument("--dilate", type=int, default=10)
    p.add_argument("--watermark", help="text to mark the output with (always in the EXR header)")
    p.add_argument("--watermark-corner", default="bottom-right", choices=("bottom-right", "bottom-left", "top-right", "top-left"))
    p.add_argument("--watermark-preview", action="store_true", help="also write matte/preview/ pictures with the text drawn on them")
    p.add_argument("--watermark-on-matte", action="store_true", help="draw the text into the matte pixels too (changes the alpha)")
    p.add_argument("--refine-edges", action="store_true", help="sharpen edges using the full-size plate")
    p.add_argument("--keep-outline", action="store_true", help="fill only pinholes in the masks; keep their outline as drawn")
    p.add_argument("--uncertainty", action="store_true", help="add uncertainty.<name> channels (where the matte may be wrong)")
    p.add_argument("--blend", type=int, default=8, help="crossfade length between correction masks")
    a = p.parse_args()

    queue = queue_dir()
    added, failed = [], 0
    for shot in a.shots:
        shot = os.path.abspath(shot).replace("\\", "/")
        print(shot)
        try:
            if ma2_queue.job_state(shot)[0] in ("waiting", "running"):
                raise ShotError("already queued or solving")
            ma2_queue.add(queue, make_job(shot, a))
            added.append(shot)
        except (ShotError, OSError) as e:
            failed += 1
            print("  skipped: %s" % e)

    if added:
        ma2_queue.start(queue)
        try:
            wait(queue, added)
        except KeyboardInterrupt:
            print("stopped watching; the queue carries on")
            return 1
    done = sum(ma2_queue.job_state(s)[0] == "done" for s in added)
    print("%d of %d shots done" % (done, len(added) + failed))
    return 0 if done == len(a.shots) else 1


if __name__ == "__main__":
    sys.exit(main())
