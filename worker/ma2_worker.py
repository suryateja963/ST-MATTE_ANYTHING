"""
MatAnyone2 worker for the Nuke plugin.

Runs OUTSIDE Nuke, in its own Python venv that has PyTorch + matanyone2 installed.
Nuke writes the source frames and mask frames to disk, starts this script,
reads the INFO / PROGRESS / DONE / ERROR lines it prints, and loads the result.

Two ways to run it:

  Job file (several people, correction masks, EXR output):
    python ma2_worker.py --job path/to/job.json

  Single person, single mask, 16-bit PNG output:
    python ma2_worker.py --frames "shot/src.%04d.png" --mask "shot/mask.1001.png" ^
        --first 1001 --last 1100 --ref 1001 --out "shot/alpha.%04d.png" --max-size 720

job.json (paths are relative to the folder holding it):
    {"frames": "src/src.%04d.png", "first": 1001, "last": 1100,
     "people": [{"name": "anna", "masks": {"1001": "mask/anna.1001.png"}}],
     "out": "matte/matte.%04d.exr",
     "max_size": 900, "blend": 8, "colorspace": "srgb", "out_size": [1920, 1080]}

Optional: "backend": "onnx" runs the network in ONNX Runtime instead of PyTorch (see requirements-onnx.txt and
ma2_export_onnx.py); "onnx_dir" says where the models are. PyTorch is the default.

Optional: "watermark": {"text": "MY STUDIO", "corner": "bottom-right", "size": 0.03, "opacity": 0.6,
"preview": false, "on_matte": false}. Every EXR always carries the tool's name in its header. With a
watermark text, the header also carries the text; "preview": true also writes grey pictures of the matte with
the text drawn on them to <out folder>/preview/; "on_matte": true draws the text into the matte pixels too
(this changes the alpha, so it is off by default).

Optional: "keep_outline": true fills only enclosed pinholes in the masks and leaves their outline as drawn
(normally "dilate" then "erode" also bridges gaps along the outline); an erode larger than dilate still shrinks.
Optional, both off by default: "refine_edges": true sharpens the enlarged matte along edges using the
full-size plate; "uncertainty": true adds a channel uncertainty.<name> to the EXR showing where the matte is
most likely wrong (partly transparent, or claimed by two people).

Optional: "plate_check": {"frame": 1001, "image": "src/check.1001.png", "raw": false} is what the Nuke node sends
when the frames are the user's own full-size files: a picture of one frame as Nuke shows it. The file must look
the same or the job stops. With "colorspace": "auto" it also finds the colour space of the files.
"""
import argparse
import collections
import contextlib
import concurrent.futures
import json
import os
import re
import shutil
import sys
import time

import cv2
import numpy as np
import torch
import OpenEXR

import ma2_colour
import ma2_queue
import ma2_refine
import ma2_watermark

DEFAULTS = {"max_size": 720, "warmup": 10, "erode": 10, "dilate": 10, "blend": 8,
            "colorspace": "srgb", "out_size": None, "ckpt": None, "device": "auto", "fp16": True,
            "skip_empty_masks": False, "cancel_file": None, "backend": "torch", "onnx_dir": None, "watermark": None, "profile": False,
            "refine_edges": False, "uncertainty": False, "keep_outline": False, "plate_check": None}
COLORSPACES = ma2_colour.COLORSPACES
CKPT_URL = "https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth"
CKPT_SHA256 = "5e9821e4087231427376b437c85bb6e072b41e582314f06fd524f75bc4af5914"  # a .pth file is a pickle: only load the known one


PROFILE = None   # a dict while --profile is on: seconds spent per stage


@contextlib.contextmanager
def prof(name):
    """Add the time spent inside the block to PROFILE[name] (does nothing when profiling is off)."""
    if PROFILE is None:
        yield
        return
    t = time.perf_counter()
    try:
        yield
    finally:
        PROFILE[name] = PROFILE.get(name, 0.0) + time.perf_counter() - t


class JobError(Exception):
    """A problem with the job or its files, with a message meant for the user."""


def log(msg):
    print(msg, flush=True)


# --------------------------------------------------------------------------- job
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="MatAnyone2 worker for Nuke")
    p.add_argument("--job", help="job.json; replaces all the options below except --device")
    p.add_argument("--lock", help="file held locked while running; used by the queue")
    p.add_argument("--frames", help="printf pattern of input frames, e.g. src.%%04d.png")
    p.add_argument("--mask", help="mask image for the reference frame (white = target)")
    p.add_argument("--first", type=int)
    p.add_argument("--last", type=int)
    p.add_argument("--ref", type=int, help="frame number the mask belongs to")
    p.add_argument("--out", help="printf pattern for output, e.g. alpha.%%04d.png")
    p.add_argument("--ckpt", default=None, help="path to matanyone2.pth (downloaded if missing)")
    p.add_argument("--max-size", type=int, default=DEFAULTS["max_size"],
                   help="process at this short side (px); -1 = full resolution")
    p.add_argument("--warmup", type=int, default=DEFAULTS["warmup"])
    p.add_argument("--erode", type=int, default=DEFAULTS["erode"])
    p.add_argument("--dilate", type=int, default=DEFAULTS["dilate"])
    p.add_argument("--colorspace", default="srgb", choices=COLORSPACES, help="colour space of the input frames")
    p.add_argument("--device", default=None, help="auto | cuda | cpu")
    p.add_argument("--no-fp16", action="store_true", help="disable autocast (more VRAM, slower)")
    p.add_argument("--watermark", help="text to put in the EXR header (and the previews, if asked)")
    p.add_argument("--refine-edges", action="store_true", help="sharpen edges using the full-size plate")
    p.add_argument("--keep-outline", action="store_true", help="fill only pinholes in the masks; keep their outline as drawn")
    p.add_argument("--uncertainty", action="store_true", help="add uncertainty.<name> channels to the EXR")
    p.add_argument("--profile", action="store_true", help="print seconds spent in each stage (PROFILE lines)")
    p.add_argument("--backend", choices=("torch", "onnx"), help="run the network with PyTorch (default) or ONNX Runtime")
    a = p.parse_args(argv)
    if not a.job:
        missing = [n for n in ("frames", "mask", "first", "last", "ref", "out") if getattr(a, n) is None]
        if missing:
            p.error("give --job, or all of: " + " ".join("--" + n for n in missing))
    return a


def load_job(a):
    """Turn the command line (or the job file it names) into one job dictionary."""
    if a.job:
        try:
            with open(a.job) as f:
                raw = json.load(f)
        except (OSError, ValueError) as e:
            raise JobError("cannot read job file %s: %s" % (a.job, e))
        base = os.path.dirname(os.path.abspath(a.job))
        missing = [k for k in ("frames", "first", "last", "people", "out") if k not in raw]
        if missing:
            raise JobError("job file is missing: %s" % ", ".join(missing))
        job = dict(DEFAULTS, **raw)
    else:
        base = os.getcwd()
        job = dict(DEFAULTS, frames=a.frames, first=a.first, last=a.last, out=a.out, ckpt=a.ckpt,
                   max_size=a.max_size, warmup=a.warmup, erode=a.erode, dilate=a.dilate,
                   colorspace=a.colorspace, fp16=not a.no_fp16,
                   people=[{"name": "person", "masks": {str(a.ref): a.mask}}])
    if a.device:
        job["device"] = a.device
    if a.backend:
        job["backend"] = a.backend
    if a.watermark:
        job["watermark"] = a.watermark
    if a.profile:
        job["profile"] = True
    if a.refine_edges:
        job["refine_edges"] = True
    if a.keep_outline:
        job["keep_outline"] = True
    if a.uncertainty:
        job["uncertainty"] = True
    if job["backend"] not in ("torch", "onnx"):
        raise JobError("backend must be torch or onnx")
    try:
        ma2_watermark.settings(job["watermark"])
    except (ValueError, TypeError) as e:
        raise JobError("bad watermark setting: %s" % e)
    job["onnx_dir"] = job["onnx_dir"] or os.path.join(os.path.dirname(os.path.abspath(__file__)), "onnx_models")

    def absolute(path):
        return path if os.path.isabs(path) else os.path.join(base, path)

    job["frames"], job["out"] = absolute(job["frames"]), absolute(job["out"])
    if job["cancel_file"]:
        job["cancel_file"] = absolute(job["cancel_file"])
    if job["plate_check"]:
        job["plate_check"] = dict(job["plate_check"], image=absolute(job["plate_check"]["image"]))
    if job["colorspace"] not in COLORSPACES and not (job["colorspace"] == "auto" and job["plate_check"]):
        raise JobError("colorspace must be one of %s" % ", ".join(COLORSPACES))
    if job["last"] < job["first"]:
        raise JobError("the last frame is before the first frame")

    people = []
    for person in job["people"]:
        name = person.get("name", "")
        if not re.fullmatch(r"[A-Za-z0-9]+", name):
            raise JobError("person name %r must be letters and digits only" % name)
        if name in [p["name"] for p in people]:
            raise JobError("person name %r is used twice" % name)
        masks = {int(f): absolute(path) for f, path in person.get("masks", {}).items()}
        if not masks:
            raise JobError("person %r has no mask" % name)
        for f in masks:
            if not job["first"] <= f <= job["last"]:
                raise JobError("mask frame %d of %r is outside the range %d-%d (--ref must be inside "
                               "--first..--last)" % (f, name, job["first"], job["last"]))
        people.append({"name": name, "masks": masks})
    if not people:
        raise JobError("the job has no people")
    job["people"] = people

    ext = os.path.splitext(job["out"])[1].lower()
    if ext not in (".png", ".exr"):
        raise JobError("output must be .png or .exr")
    if ext == ".png" and len(people) > 1:
        raise JobError("PNG output holds one person; use .exr for %d people" % len(people))
    return job


# --------------------------------------------------------------------------- images
def highlight_rolloff(x):
    return np.where(x > 0.8, 0.8 + 0.2 * (1 - np.exp(-(x - 0.8) / 0.2)), x)


def linear_to_srgb(x):
    x = np.clip(x, 0, None)
    hi = x > 0.8      # the roll-off only touches highlights, so only those pixels pay for the exponential
    if hi.any():
        x[hi] = highlight_rolloff(x[hi])
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1 / 2.4) - 0.055)


# ARRI Wide Gamut 3 -> Rec.709 primaries
AWG3_TO_709 = np.array([[1.617523, -0.537287, -0.080237],
                        [-0.070573, 1.334613, -0.264040],
                        [-0.021102, -0.226954, 1.248056]], np.float32)


_COLOUR_POOL = None


def to_srgb(rgb, colorspace):
    """Convert to the viewable sRGB image the model expects.

    The maths is per pixel, so the picture is cut into bands of rows that are converted on several threads
    (numpy releases the GIL). The result is identical to converting the whole picture at once, and the
    bands stay in the CPU cache, which is much faster than whole-picture temporaries on a 4K frame."""
    global _COLOUR_POOL
    if colorspace == "srgb" or rgb.shape[0] < 256:
        return _to_srgb(rgb, colorspace)
    if _COLOUR_POOL is None:
        _COLOUR_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))
    rows = 64
    out = np.empty(rgb.shape, np.float32)

    def band(start):
        out[start:start + rows] = _to_srgb(rgb[start:start + rows], colorspace)

    list(_COLOUR_POOL.map(band, range(0, rgb.shape[0], rows)))
    return out


def _to_srgb(rgb, colorspace):
    if colorspace == "linear":
        return linear_to_srgb(rgb).astype(np.float32)
    if colorspace == "logc3":  # ARRI LogC3, EI 800
        cut, a, b, c, d, e, f = 0.010591, 5.555556, 0.052272, 0.247190, 0.385537, 5.367655, 0.092809
        lin = np.where(rgb > e * cut + f, (np.power(10.0, (rgb - d) / c) - b) / a, (rgb - f) / e)
        return linear_to_srgb(lin.astype(np.float32) @ AWG3_TO_709.T).astype(np.float32)
    if colorspace in ma2_colour.CAMERAS:
        return linear_to_srgb(ma2_colour.camera_to_linear(rgb, colorspace)).astype(np.float32)
    return np.clip(rgb, 0, 1).astype(np.float32)


def check_checksum(path):
    """Refuse a model file that is not the one this plugin was tested with (it is loaded as a Python pickle)."""
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    if digest.hexdigest() != CKPT_SHA256:
        raise JobError("%s is not the expected matanyone2.pth (SHA-256 differs). Delete it and run again to download it, "
                       "or pass your own file with --ckpt." % path)


def read_frame(path, colorspace="srgb"):
    """Read an image and return float32 sRGB in 0..1."""
    if not os.path.isfile(path):
        raise JobError("missing frame: %s" % path)
    with prof("read: decode"):
        img = _decode_frame(path)
    with prof("read: colour"):
        return np.ascontiguousarray(to_srgb(img, colorspace))


def _decode_frame(path):
    if path.lower().endswith(".exr"):
        with OpenEXR.File(path) as f:
            channels = f.channels()
            if "RGB" in channels or "RGBA" in channels:
                img = channels["RGB" if "RGB" in channels else "RGBA"].pixels[..., :3]
            elif all(c in channels for c in "RGB"):
                img = np.stack([channels[c].pixels for c in "RGB"], axis=-1)
            else:
                # names like "rgba.red", "ViewLayer.Combined.R", or lower case r/g/b
                found = {}
                for name in channels:
                    tail = name.rsplit(".", 1)[-1].lower()
                    key = {"r": "R", "red": "R", "g": "G", "green": "G", "b": "B", "blue": "B"}.get(tail)
                    if key and (key not in found or name.count(".") < found[key].count(".")):
                        found[key] = name
                grouped = [n for n in channels if channels[n].pixels.ndim == 3 and channels[n].pixels.shape[-1] >= 3]
                if len(found) < 3 and grouped:
                    found = None
                    img = channels[min(grouped, key=lambda n: n.count("."))].pixels[..., :3]
                elif len(found) < 3:
                    raise JobError("no R, G, B channels in %s (has: %s)" % (path, ", ".join(channels)))
                if found:
                    img = np.stack([channels[found[c]].pixels for c in "RGB"], axis=-1)
            img = img.astype(np.float32)
    else:
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise JobError("cannot read frame: %s" % path)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        scale = 65535.0 if img.dtype == np.uint16 else (1.0 if img.dtype == np.float32 else 255.0)
        img = img[..., 2::-1].astype(np.float32) / scale  # BGR -> RGB
    return img


def read_mask(path):
    """Read a mask as uint8 0 / 255. Masks are data: no colour conversion."""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise JobError("cannot read mask: %s" % path)
    if m.ndim == 3:
        # Nuke writes the mask into every channel; use alpha if there is one, else the first channel.
        m = m[..., 3] if m.shape[2] == 4 else m[..., 0]
    scale = 65535.0 if m.dtype == np.uint16 else (1.0 if m.dtype == np.float32 else 255.0)
    return (m.astype(np.float32) / scale > 0.5).astype(np.uint8) * 255


def prepare_mask(m, dilate, erode, keep_outline=False):
    """Clean a 0 / 255 mask before it seeds the model.

    Normally: dilate, then erode. That closes pinholes, but also bridges real gaps along the outline (between strands
    of hair, under an arm). keep_outline fills only holes that are fully enclosed and that the same dilate would close.
    """
    if keep_outline and dilate > 0:
        m = fill_pinholes(m, dilate)
        dilate, erode = 0, max(0, erode - dilate)
    if dilate > 0:
        m = cv2.dilate((m != 0).astype(np.uint8) * 255, ellipse(dilate))
    if erode > 0:
        m = cv2.erode((m == 255).astype(np.uint8) * 255, ellipse(erode))
    return m


def fill_pinholes(m, size):
    closed = cv2.erode(cv2.dilate(m, ellipse(size)), ellipse(size))
    count, label = cv2.connectedComponents((m == 0).astype(np.uint8), connectivity=4)
    keep = np.zeros(count, bool)                      # label 0 is the mask itself
    keep[label[closed == 0]] = True                   # part of it survives the closing: a real gap, not a pinhole
    for edge in (label[0], label[-1], label[:, 0], label[:, -1]):
        keep[edge] = True
    return np.where(keep[label] & (m == 0), 0, 255).astype(np.uint8)


def internal_size(h, w, max_size):
    if max_size <= 0 or min(h, w) <= max_size:
        return h, w
    s = max_size / min(h, w)
    # multiples of 16 keep the encoder strides clean
    return max(16, int(round(h * s / 16)) * 16), max(16, int(round(w * s / 16)) * 16)


def commit(tmp, path):
    """Put a finished temporary file in place, checking that it really was written."""
    if not os.path.isfile(tmp) or os.path.getsize(tmp) == 0:
        raise JobError("could not write %s (disk full?)" % path)
    os.replace(tmp, path)


def write_png16(path, values):
    tmp = path[:-4] + ".tmp.png"
    if not cv2.imwrite(tmp, (np.clip(values, 0, 1) * 65535.0 + 0.5).astype(np.uint16)):
        raise JobError("could not write %s (disk full?)" % path)
    commit(tmp, path)


def combine(mattes):
    """The alpha that holds everyone: the people's mattes added together, never above 1.

    Where two people touch, the edge pixels are part one person and part the other. Taking the larger of
    the two would leave a half-transparent line between them."""
    return np.minimum(np.sum(np.stack(mattes), axis=0), 1.0)


def write_exr(path, channels, credit=None):
    tmp = path[:-4] + ".tmp.exr"
    header = {"compression": OpenEXR.ZIP_COMPRESSION, "type": OpenEXR.scanlineimage,
              "comments": credit or ma2_watermark.CREDIT}
    with OpenEXR.File(header, {k: v.astype(np.float16) for k, v in channels.items()}) as f:
        f.write(tmp)
    commit(tmp, path)


# --------------------------------------------------------------------------- planning
def plan_passes(mask_frames, first, last, blend):
    """
    Decide which solves produce which frames.

    Returns a list of (mask_frame, step, {frame: weight}). step is +1 (forward)
    or -1 (backward). For every frame in first..last the weights add up to 1.
    Between two masks the forward solve from the earlier one crossfades into the
    backward solve from the later one, around the midpoint.
    """
    marks = sorted(mask_frames)
    passes = collections.OrderedDict()

    def give(mark, step, frame, weight):
        if weight > 0:
            passes.setdefault((mark, step), {})[frame] = weight

    for f in range(first, last + 1):
        if f < marks[0]:
            give(marks[0], -1, f, 1.0)
        elif f >= marks[-1]:
            give(marks[-1], +1, f, 1.0)
        else:
            a, b = next((a, b) for a, b in zip(marks, marks[1:]) if a <= f < b)
            length = min(max(blend, 0), b - a)
            middle = (a + b) / 2.0
            if length == 0:
                w = 0.0 if f < middle else 1.0
            else:
                w = min(1.0, max(0.0, (f - (middle - length / 2.0)) / length))
            if f == a:
                w = 0.0
            give(a, +1, f, 1.0 - w)
            give(b, -1, f, w)
    return [(mark, step, frames) for (mark, step), frames in passes.items()]


def pass_sequence(mark, step, weights):
    """Frames a solve has to step through: from its mask to the farthest frame it contributes to."""
    end = max(weights) if step > 0 else min(weights)
    return list(range(mark, end + step, step))


# --------------------------------------------------------------------------- run
def plate_difference(shown, plate):
    """How far apart two sRGB pictures of the same frame are (mean, 95th percentile), ignoring fine detail and
    highlights, which Nuke clips and the worker rolls off."""
    size = (240, max(1, int(round(240.0 * shown.shape[0] / shown.shape[1]))))
    a, b = [cv2.resize(x, size, interpolation=cv2.INTER_AREA) for x in (shown, plate)]
    dull = a.max(axis=-1) < 0.85
    if dull.mean() < 0.02:
        dull[:] = True
    d = np.abs(a - b)[dull]
    return float(d.mean()), float(np.percentile(d, 95))


def check_plate(job):
    """Compare the plate file with the picture Nuke made of it, and settle "colorspace": "auto"."""
    check = job["plate_check"]
    path = job["frames"] % check["frame"]
    if not os.path.isfile(path):
        raise JobError("missing frame: %s" % path)
    plate = _decode_frame(path)
    size = [plate.shape[1], plate.shape[0]]
    if job["out_size"] and size != list(job["out_size"]):
        raise JobError("the plate file is %dx%d but Nuke shows %dx%d (overscan or proxy mode?). Turn off 'full-size "
                       "mattes' for this shot" % (size[0], size[1], job["out_size"][0], job["out_size"][1]))
    shown = read_frame(check["image"])
    if check.get("raw"):                        # log pixels, written as they are: the user has named the camera
        names = ["srgb"]
    elif job["colorspace"] != "auto":
        names = [job["colorspace"]]
    else:                                       # the usual one for the file type first
        usual = "linear" if path.lower().endswith(".exr") else "srgb"
        names = [usual] + [n for n in COLORSPACES if n != usual]
    scores = [plate_difference(shown, to_srgb(plate, n)) for n in names]
    best = min(range(len(names)), key=lambda i: scores[i][0])
    if scores[0][0] <= scores[best][0] + 0.001:  # a near tie, for example a black frame
        best = 0
    if scores[best][0] > 0.01 or scores[best][1] > 0.03:
        raise JobError("the plate file does not look like the plate in Nuke (closest: %s, difference %.3f). Set the Read "
                       "to raw and choose the camera in 'plate colour', or turn off 'full-size mattes'"
                       % (names[best], scores[best][0]))
    if job["colorspace"] == "auto":
        job["colorspace"] = names[best]
    log("PLATE matches Nuke, read as %s (difference %.4f)" % (job["colorspace"], scores[best][0]))


def preflight(job):
    """Fail early, before the model loads, with a message the user can act on."""
    for f in range(job["first"], job["last"] + 1):
        if not os.path.isfile(job["frames"] % f):
            raise JobError("missing frame: %s" % (job["frames"] % f))
    if job["plate_check"]:
        check_plate(job)
    first = read_frame(job["frames"] % job["first"])
    H, W = first.shape[:2]

    masks = {}
    for person in job["people"]:
        for frame, path in sorted(person["masks"].items()):
            m = read_mask(path)
            if m.shape[:2] != (H, W):
                m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
            m = prepare_mask(m, job["dilate"], job["erode"], job["keep_outline"])
            if not m.any():
                if job["skip_empty_masks"]:  # no correction for this person on this frame
                    continue
                raise JobError("the mask for %r on frame %d is empty (after erode %d): %s"
                               % (person["name"], frame, job["erode"], path))
            masks[(person["name"], frame)] = m
        person["masks"] = {f: p for f, p in person["masks"].items() if (person["name"], f) in masks}
        if not person["masks"]:
            raise JobError("the masks for %r are empty on every mask frame (after erode %d)"
                           % (person["name"], job["erode"]))

    out_w, out_h = job["out_size"] or (W, H)
    h, w = internal_size(H, W, job["max_size"])
    frames = job["last"] - job["first"] + 1
    people = len(job["people"])
    need = frames * 2 * (people * h * w + (people + 1) * out_h * out_w) + 200 * 2 ** 20
    if job["backend"] == "onnx":
        for name in ("enc_image", "enc_mask", "enc_mask_deep", "read", "read_first", "segment"):
            if not os.path.isfile(os.path.join(job["onnx_dir"], name + ".onnx")):
                raise JobError("the ONNX models are missing in %s: run worker/ma2_export_onnx.py" % job["onnx_dir"])
    out_dir = os.path.dirname(os.path.abspath(job["out"] % job["first"]))
    os.makedirs(out_dir, exist_ok=True)
    free = shutil.disk_usage(out_dir).free
    if free < need:
        raise JobError("not enough disk space in %s: %.1f GB free, up to %.1f GB needed"
                       % (out_dir, free / 2 ** 30, need / 2 ** 30))
    return masks, (H, W), (h, w), (out_h, out_w), out_dir


def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


class Prefetcher:
    """Loads the next frames on a background thread while the GPU works on this one."""

    def __init__(self, load, frames, depth=3):
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)   # one frame decodes while the next is converted
        self.load, self.todo, self.depth = load, collections.deque(frames), depth
        self.pending = collections.deque()
        self.fill()

    def fill(self):
        while self.todo and len(self.pending) < self.depth:
            self.pending.append(self.pool.submit(self.load, self.todo.popleft()))

    def next(self):
        result = self.pending.popleft().result()
        self.fill()
        return result

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)


def check_cancelled(job):
    if job["cancel_file"] and os.path.exists(job["cancel_file"]):
        raise JobError("cancelled")


def solve(job, masks, size, internal, out_size, out_dir, work_dir):
    if job["backend"] == "torch":
        from matanyone2.inference.inference_core import InferenceCore
        from matanyone2.utils.get_default_model import get_matanyone2_model
        from matanyone2.utils.download_util import load_file_from_url

    if job["device"] == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(job["device"])
    log(f"INFO device={device} torch={torch.__version__}")
    if device.type == "cuda":
        log(f"INFO gpu={torch.cuda.get_device_name(0)} "
            f"vram={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}GB")

    use_onnx = job["backend"] == "onnx"
    if use_onnx:
        import ma2_onnx_core
        providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"}), "CPUExecutionProvider"] if device.type == "cuda" else ["CPUExecutionProvider"]
        core = ma2_onnx_core.OnnxCore(job["onnx_dir"], providers)
        if device.type == "cuda" and "CUDAExecutionProvider" not in core.s["enc_image"].get_providers():
            raise JobError("ONNX Runtime cannot use the GPU. Install requirements-onnx.txt (its onnxruntime-gpu "
                           "is the CUDA 12 build that goes with this PyTorch), or use --backend torch")
        log("INFO backend=onnx providers=%s" % ",".join(core.s["enc_image"].get_providers()))
    else:
        ckpt = job["ckpt"]
        if not ckpt or not os.path.isfile(ckpt):
            ckpt = load_file_from_url(CKPT_URL, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                             "pretrained_models"))
            check_checksum(ckpt)
        model = get_matanyone2_model(ckpt, device)

    (H, W), (h, w), (out_h, out_w) = size, internal, out_size
    people = job["people"]
    log(f"INFO plate={W}x{H} internal={w}x{h} output={out_w}x{out_h} people={len(people)}")

    plans = [plan_passes(p["masks"], job["first"], job["last"], job["blend"]) for p in people]
    total_frames = job["last"] - job["first"] + 1
    total = sum(len(pass_sequence(*item)) for plan in plans for item in plan) + total_frames
    done = 0

    def to_small(frame):
        rgb = read_frame(job["frames"] % frame, job["colorspace"])
        if rgb.shape[:2] != (H, W):
            raise JobError("frame %d is %dx%d, the first frame is %dx%d" % (frame, rgb.shape[1], rgb.shape[0], W, H))
        if (h, w) != (H, W):
            with prof("read: resize"):
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        return rgb

    def to_tensor(rgb):
        return torch.from_numpy(rgb).permute(2, 0, 1).float().to(device)

    def part(index, frame):
        return os.path.join(work_dir, "p%d_%d.png" % (index, frame))

    use_amp = device.type == "cuda" and job["fp16"]
    for index, (person, plan) in enumerate(zip(people, plans)):
        for mark, step, weights in plan:
            sequence = pass_sequence(mark, step, weights)
            loader = Prefetcher(to_small, sequence)
            try:
                if not use_onnx:
                    proc = InferenceCore(model, cfg=model.cfg, device=device)
                mask = cv2.resize(masks[(person["name"], mark)].astype(np.float32), (w, h),
                                  interpolation=cv2.INTER_NEAREST)
                mask_t = None if use_onnx else torch.from_numpy(mask).float().to(device)
                with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
                    for i, f in enumerate(sequence):
                        if use_onnx:
                            image = loader.next()
                            if i == 0:  # seeds the memory with the mask, then warms up on that frame
                                out = core.start(image, mask, job["warmup"])
                            else:
                                out = core.step(image)
                        else:
                            with prof("main waits for the next frame"):
                                image = loader.next()
                            with prof("to GPU"):
                                image = to_tensor(image)
                            if i == 0:
                                # seed memory with the mask, then warm up on that frame (as the official script does)
                                proc.step(image, mask_t, objects=[1])
                                out = proc.step(image, first_frame_pred=True)
                                for _ in range(job["warmup"]):
                                    out = proc.step(image, first_frame_pred=True)
                            else:
                                with prof("network"):
                                    out = proc.step(image)
                        if f in weights:
                            if use_onnx:
                                alpha = np.clip(core.crop(out), 0, 1).astype(np.float32)
                            else:
                                with prof("network: result to CPU"):
                                    alpha = proc.output_prob_to_mask(out).float().clamp(0, 1).cpu().numpy()
                            alpha = alpha * weights[f]
                            if weights[f] < 1 and os.path.isfile(part(index, f)):
                                alpha = alpha + cv2.imread(part(index, f), cv2.IMREAD_UNCHANGED) / 65535.0
                            with prof("pass file write"):
                                write_png16(part(index, f), alpha)
                        if device.type == "cuda":
                            # Without this PyTorch's cache grows until the card is full, Windows spills
                            # into system memory and each frame takes over ten times as long.
                            with prof("empty_cache"):
                                torch.cuda.empty_cache()
                        check_cancelled(job)
                        done += 1
                        log(f"PROGRESS {done} {total} {person['name']} frame={f}")
                if not use_onnx:
                    del proc
            finally:
                loader.close()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    as_exr = job["out"].lower().endswith(".exr")
    wm = ma2_watermark.settings(job["watermark"])
    stamp = ma2_watermark.make_stamp(wm, out_h, out_w) if wm else None
    credit = "%s | %s" % (ma2_watermark.CREDIT, wm["text"]) if wm else None
    preview_dir = os.path.join(os.path.dirname(job["out"]), "preview") if wm and wm["preview"] else None
    if preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
    plates = None
    if job["refine_edges"]:
        def plate_at_output(frame):
            rgb = read_frame(job["frames"] % frame, job["colorspace"])
            if rgb.shape[:2] != (out_h, out_w):
                rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
            return rgb

        plates = Prefetcher(plate_at_output, range(job["first"], job["last"] + 1), depth=2)
    for f in range(job["first"], job["last"] + 1):
        check_cancelled(job)
        mattes = []
        for index in range(len(people)):
            with prof("blend: read pass files"):
                alpha = cv2.imread(part(index, f), cv2.IMREAD_UNCHANGED)
            if alpha is None:
                raise JobError("lost an intermediate file for frame %d" % f)
            alpha = alpha.astype(np.float32) / 65535.0
            if (h, w) != (out_h, out_w):
                with prof("blend: enlarge alpha"):
                    alpha = cv2.resize(alpha, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
            mattes.append(alpha)
        if plates is not None:
            plate = plates.next()
            with prof("refine edges"):
                mattes = [ma2_refine.refine_edges(plate, m) for m in mattes]
        everyone = combine(mattes)
        doubt = ma2_refine.uncertainty(mattes) if job["uncertainty"] and as_exr else []
        if preview_dir:
            shown = ma2_watermark.preview_image(everyone, stamp)
            name = os.path.join(preview_dir, "preview." + os.path.basename(job["out"] % f).split(".", 1)[1].rsplit(".", 1)[0] + ".png")
            if not cv2.imwrite(name, shown):
                raise JobError("could not write %s (disk full?)" % name)
        if wm and wm["on_matte"]:
            mattes = [ma2_watermark.apply_to_matte(m, stamp) for m in mattes]
            everyone = ma2_watermark.apply_to_matte(everyone, stamp)  # after adding, or the mark would count twice
        if as_exr:
            channels = {"matte.%s" % p["name"]: m for p, m in zip(people, mattes)}
            channels["A"] = everyone
            channels.update({"uncertainty.%s" % p["name"]: u for p, u in zip(people, doubt)})
            with prof("EXR write"):
                write_exr(job["out"] % f, channels, credit)
        else:
            write_png16(job["out"] % f, mattes[0])
        done += 1
        log(f"PROGRESS {done} {total} writing frame={f}")
    if plates is not None:
        plates.close()

    message = f"DONE frames={total_frames}"
    if device.type == "cuda":
        message += f" peak_vram={torch.cuda.max_memory_allocated() / 2**30:.2f}GB"
    return message


def run(job):
    global PROFILE
    PROFILE = {} if job["profile"] else None
    masks, size, internal, out_size, out_dir = preflight(job)

    # A marker that stays behind if this run is cancelled or crashes, so that
    # half-written output is never mistaken for a finished solve.
    name = os.path.basename(job["out"]).split(".")[0]
    marker = os.path.join(out_dir, name + ".incomplete")
    with open(marker, "w") as f:
        f.write("this output is not finished\n")
    work_dir = os.path.join(out_dir, "." + name + "_work")
    shutil.rmtree(work_dir, ignore_errors=True)  # left over from a killed run
    os.makedirs(work_dir)

    started = time.time()
    try:
        message = solve(job, masks, size, internal, out_size, out_dir, work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    os.remove(marker)
    if PROFILE is not None:
        for key, seconds in sorted(PROFILE.items()):
            log("PROFILE %s=%.2f" % (key, seconds))
    log("%s seconds=%.1f" % (message, time.time() - started))


def main():
    for stream in (sys.stdout, sys.stderr):  # logs are read back as UTF-8, whatever the Windows code page
        stream.reconfigure(encoding="utf-8", errors="replace")
    a = parse_args()
    if a.lock and ma2_queue.try_lock(a.lock) is None:  # held until the process ends
        raise JobError("another worker is already running this job")
    job = load_job(a)
    if job["device"] == "cpu":  # parts of matanyone2 pick a GPU by themselves, so hide it
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    run(job)


if __name__ == "__main__":
    try:
        main()
    except JobError as e:
        log(f"ERROR {e}")
        sys.exit(1)
    except Exception as e:  # make the failure readable from Nuke
        log(f"ERROR {type(e).__name__}: {e}")
        sys.exit(1)
