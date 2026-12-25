"""
Feature tests for the worker: several people, correction masks, EXR and colour
handling, and the failure messages. Uses the public MatAnyone2 sample clip.

  venv\\Scripts\\python.exe tests\\worker_test.py              everything
  venv\\Scripts\\python.exe tests\\worker_test.py --part 1/2   half of it, to run beside --part 2/2
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import OpenEXR

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "worker"))
import ma2_colour  # noqa: E402
import ma2_worker  # noqa: E402

WORKER = os.path.join(ROOT, "worker", "ma2_worker.py")
CLIP = os.path.join(ROOT, "MatAnyone2", "inputs", "video", "test-sample1", "%05d.jpg")
MASK = os.path.join(ROOT, "MatAnyone2", "inputs", "mask", "test-sample1.png")
FRAMES = 30
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print("%s  %s %s" % ("PASS" if ok else "FAIL", name, detail), flush=True)


def run(job_dir, job, env=None):
    path = os.path.join(job_dir, "job.json")
    with open(path, "w") as f:
        json.dump(job, f)
    return subprocess.run([sys.executable, WORKER, "--job", path], capture_output=True, text=True, encoding="utf-8", errors="replace",
                          env=dict(os.environ, **(env or {})))


def channels(path):
    with OpenEXR.File(path, separate_channels=True) as f:
        return {k: np.array(v.pixels, np.float32) for k, v in f.channels().items()}


def iou(a, b):
    a, b = a > 0.5, b > 0.5
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def test_planning():
    ok = True
    for marks in ([0], [15], [29], [0, 29], [5, 6], [3, 12, 25], [10, 20]):
        for blend in (0, 1, 8, 100):
            total = np.zeros(FRAMES)
            for mark, step, weights in ma2_worker.plan_passes(marks, 0, FRAMES - 1, blend):
                sequence = ma2_worker.pass_sequence(mark, step, weights)
                ok &= sequence[0] == mark and set(weights) <= set(sequence)
                for f, w in weights.items():
                    total[f] += w
            ok &= bool(np.allclose(total, 1))
    check("planning: every frame's weights add up to 1", ok)


def test_checksum():
    good = os.path.join(ROOT, "worker", "pretrained_models", "matanyone2.pth")
    try:
        ma2_worker.check_checksum(good)
        ok = True
    except ma2_worker.JobError:
        ok = False
    check("model file: the installed matanyone2.pth passes the SHA-256 check", ok)
    with tempfile.TemporaryDirectory() as d:
        fake = os.path.join(d, "x.pth")
        with open(fake, "wb") as f:
            f.write(b"not the model")
        try:
            ma2_worker.check_checksum(fake)
            refused = False
        except ma2_worker.JobError:
            refused = True
    check("model file: a different file is refused", refused)


def test_colour():
    grey = ma2_worker.to_srgb(np.full((1, 1, 3), 0.391, np.float32), "logc3")[0, 0]
    check("colour: LogC3 18% grey lands near sRGB 0.46", bool(np.all(np.abs(grey - 0.46) < 0.01)), str(grey.round(3)))
    lin = ma2_worker.to_srgb(np.full((1, 1, 3), 0.18, np.float32), "linear")[0, 0, 0]
    check("colour: linear 18% grey lands near sRGB 0.46", abs(float(lin) - 0.461) < 0.01, "%.3f" % lin)


def test_camera_colour():
    """Against OpenColorIO 2.4 (ACES studio config). That config takes every camera to ACES white and back
    with two different methods, which shifts colours a little; `trip` is that shift, so it can be compared."""
    with open(os.path.join(ROOT, "tests", "camera_colour_reference.json")) as f:
        ref = json.load(f)

    def white(xy):
        return np.array([xy[0] / xy[1], 1, (1 - sum(xy)) / xy[1]])

    def adapt(m, a, b):
        m = np.array(m)
        return np.linalg.inv(m) @ np.diag((m @ white(b)) / (m @ white(a))) @ m

    bradford = [[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]]
    cat02 = [[.7328, .4296, -.1624], [-.7036, 1.6975, .0061], [.003, .0136, .9834]]
    d65, aces, xyz = ma2_colour.D65, (.32168, .33767), ma2_colour._to_xyz(ma2_colour.REC709)
    trip = np.linalg.inv(xyz) @ adapt(bradford, aces, d65) @ adapt(cat02, d65, aces) @ xyz
    for name in ma2_colour.CAMERAS:
        got = ma2_colour.camera_to_linear(np.array(ref["pixels"], np.float32), name)
        if name in ("logc4", "slog3", "slog3sg3"):
            got = got @ trip.T
        off = np.abs(got - ref[name]) / np.maximum(np.abs(ref[name]), 0.1)
        check("camera colour: %s matches OpenColorIO" % name, off.max() < 2e-4, "largest difference %.6f" % off.max())
    with open(os.path.join(ROOT, "nuke", "MatAnyone2.gizmo")) as f:
        menu = re.findall(r'"([^"]*)"', re.search(r"plate_colour.* M \{(.*)\}\}", f.read()).group(1))
    with open(os.path.join(ROOT, "nuke", "matanyone2_nuke.py")) as f:
        order = re.findall(r'"(\w+)"', re.search(r"PLATE_COLOURS = \((.*?)\)", f.read()).group(1))
    words = {"srgb": "as read", "logc3": "LogC3", "logc4": "LogC4", "slog3": "S-Gamut3.Cine", "slog3sg3": "S-Gamut3 ",
             "vlog": "V-Log", "log3g10": "Log3G10"}
    check("camera colour: the node's menu and script list them in the same order",
          len(menu) == len(order) and all(words[o] in m for o, m in zip(order, menu))
          and set(order) == set(ma2_colour.COLORSPACES) - {"linear"}, str(order))
    wild = ma2_worker.to_srgb(np.full((2, 2, 3), 60.0, np.float32), "log3g10")
    check("camera colour: values far out of range stay finite", bool(np.isfinite(wild).all()))


def encode(srgb, name):
    """An sRGB picture as that camera would have recorded it (the curve is inverted with a table)."""
    linear = np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)
    curve, matrix = ma2_colour.CAMERAS[name]
    codes = np.linspace(-0.2, 1, 200001)
    return np.interp(linear @ np.linalg.inv(matrix.astype(np.float64)).T, curve(codes), codes)


def test_camera_plates(folder):
    img = cv2.imread(CLIP % 0)[..., ::-1] / 255.0
    dull = img.max(axis=-1) < 0.9          # brighter pixels are changed by the highlight roll-off on purpose
    for name in ma2_colour.CAMERAS:
        path = folder + "/%s.png" % name
        code = np.clip(encode(img, name), 0, 1)
        cv2.imwrite(path, (code[..., ::-1] * 65535 + 0.5).astype(np.uint16))
        off = np.abs(ma2_worker.read_frame(path, name) - img)[dull].max()
        check("camera plate: %s reads back as the original picture" % name, off < 0.01, "largest difference %.4f" % off)
        cv2.imwrite(folder + "/shown.png", (img[..., ::-1] * 255 + 0.5).astype(np.uint8))
        job = {"frames": path, "colorspace": "auto", "out_size": None,
               "plate_check": {"frame": 0, "image": folder + "/shown.png"}}
        job["frames"] = path.replace(name, name + "%.0s")      # the same file for every frame
        ma2_worker.check_plate(job)
        check("plate check: %s is recognised" % name, job["colorspace"] == name, job["colorspace"])
    os.makedirs(folder + "/log")
    for i in range(6):
        code = np.clip(encode(cv2.imread(CLIP % i)[..., ::-1] / 255.0, "slog3"), 0, 1)
        cv2.imwrite(folder + "/log/p.%04d.png" % i, (code[..., ::-1] * 65535 + 0.5).astype(np.uint16))
    mattes = []
    for frames, space, out in ((CLIP, "srgb", "a"), ("log/p.%04d.png", "slog3", "b"), ("log/p.%04d.png", "srgb", "c")):
        r = run(folder, {"frames": frames, "first": 0, "last": 5, "out": out + "/m.%04d.exr", "colorspace": space,
                         "people": [{"name": "anna", "masks": {"0": MASK}}]})
        if r.returncode != 0:
            return check("camera plate: solve", False, r.stdout[-800:])
        mattes.append(channels(folder + "/%s/m.0005.exr" % out)["A"])
    right, wrong = [np.abs(m - mattes[0]).mean() for m in mattes[1:]]
    check("camera plate: S-Log3 gives the same matte as the sRGB original", right < 0.002, "%.5f (%.5f if read as sRGB)" % (right, wrong))


def two_people(folder):
    """The sample clip beside its mirror image: a plate with two people."""
    os.makedirs(folder + "/src")
    for i in range(FRAMES):
        img = cv2.imread(CLIP % i)
        cv2.imwrite(folder + "/src/src.%04d.png" % (1001 + i), np.hstack([img, img[:, ::-1]]))
    m = cv2.imread(MASK, cv2.IMREAD_GRAYSCALE)
    empty = np.zeros_like(m)
    cv2.imwrite(folder + "/anna.png", np.hstack([m, empty]))
    cv2.imwrite(folder + "/ben.png", np.hstack([empty, m[:, ::-1]]))
    return m.shape[1]


def test_two_people(folder):
    width = two_people(folder)
    r = run(folder, {"frames": "src/src.%04d.png", "first": 1001, "last": 1030, "out": "matte/matte.%04d.exr",
                     "people": [{"name": "anna", "masks": {"1001": "anna.png"}},
                                {"name": "ben", "masks": {"1001": "ben.png"}}]})
    if r.returncode != 0:
        return check("two people: solve", False, r.stdout[-800:])
    written = sorted(f for f in os.listdir(folder + "/matte"))
    check("two people: 30 EXR frames and nothing left over", len(written) == FRAMES
          and all(f.endswith(".exr") for f in written), "%d files" % len(written))
    c = channels(folder + "/matte/matte.1001.exr")
    check("two people: channels", sorted(c) == ["A", "matte.anna", "matte.ben"], str(sorted(c)))
    for name in ("anna", "ben"):
        score = iou(c["matte." + name], cv2.imread(folder + "/%s.png" % name, 0) / 255.0)
        check("two people: %s overlaps their mask (IoU >= 0.9)" % name, score >= 0.9, "%.3f" % score)
    check("two people: each matte stays on its own side",
          c["matte.anna"][:, width:].mean() < 0.005 and c["matte.ben"][:, :width].mean() < 0.005)
    check("two people: A is both added together, at most 1",
          np.allclose(c["A"], np.minimum(c["matte.anna"] + c["matte.ben"], 1), atol=2e-3))
    r = run(folder, {"frames": "src/src.%04d.png", "first": 1001, "last": 1002, "out": "marked/matte.%04d.exr",
                     "people": [{"name": "anna", "masks": {"1001": "anna.png"}},
                                {"name": "ben", "masks": {"1001": "ben.png"}}],
                     "watermark": {"text": "TEST MARK", "on_matte": True}})
    if r.returncode != 0:
        return check("two people: watermarked solve", False, r.stdout[-800:])
    m = channels(folder + "/marked/matte.1001.exr")
    empty = np.maximum(c["matte.anna"], c["matte.ben"]) == 0
    mark = empty & (m["matte.anna"] > 0.1)
    check("two people: the watermark is not doubled in A",
          mark.any() and np.allclose(m["A"][mark], m["matte.anna"][mark], atol=2e-3), "%d pixels" % mark.sum())


def test_combine():
    ramp = np.linspace(0, 1, 11, dtype=np.float32)[None]      # one person fades out as the other fades in
    check("combine: no gap where two people touch", np.allclose(ma2_worker.combine([ramp, 1 - ramp]), 1))
    check("combine: never above 1", ma2_worker.combine([ramp, ramp, ramp]).max() == 1)
    check("combine: one person is unchanged", np.array_equal(ma2_worker.combine([ramp]), ramp))


def test_correction_masks(folder):
    os.makedirs(folder + "/one")
    base = {"frames": CLIP, "first": 0, "last": FRAMES - 1, "out": "one/matte.%04d.exr",
            "people": [{"name": "anna", "masks": {"0": MASK}}]}
    r = run(folder, base)
    if r.returncode != 0:
        return check("correction masks: first solve", False, r.stdout[-800:])
    first = [channels(folder + "/one/matte.%04d.exr" % i)["matte.anna"] for i in range(FRAMES)]

    reference = np.load(os.path.join(ROOT, "tests", "reference.npz"))["alpha"] / 65535.0
    small = np.stack([cv2.resize(a, (160, 90), interpolation=cv2.INTER_AREA) for a in first])
    diff = float(np.abs(small - reference).mean(axis=(1, 2)).max())
    check("job file and EXR match the saved reference", diff <= 0.005, "%.5f" % diff)

    cv2.imwrite(folder + "/second.png", (first[20] > 0.5).astype(np.uint8) * 255)
    r = run(folder, dict(base, out="two/matte.%04d.exr", erode=0, dilate=0, blend=8,
                         people=[{"name": "anna", "masks": {"0": MASK, "20": "second.png"}}]))
    if r.returncode != 0:
        return check("correction masks: solve", False, r.stdout[-800:])
    both = [channels(folder + "/two/matte.%04d.exr" % i)["matte.anna"] for i in range(FRAMES)]
    change = [float(np.abs(both[i] - both[i - 1]).mean()) for i in range(1, FRAMES)]
    median = float(np.median(change))
    seam = max(change[5:16])  # the crossfade covers frames 6 to 14
    check("correction masks: no jump at the seam (<= 2x median change)", seam <= 2 * median,
          "seam %.5f, median %.5f" % (seam, median))
    used = float(np.abs(both[19] - first[19]).mean())
    check("correction masks: the second mask changes the frames near it", used > 0, "%.5f" % used)


def test_exr_input(folder):
    os.makedirs(folder + "/exr")
    for i in range(3):
        rgb = cv2.imread(CLIP % i)[..., ::-1].astype(np.float32) / 255.0
        linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4).astype(np.float16)
        with OpenEXR.File({"type": OpenEXR.scanlineimage}, {"RGB": linear}) as f:
            f.write(folder + "/exr/src.%04d.exr" % i)
    r = run(folder, {"frames": "exr/src.%04d.exr", "first": 0, "last": 2, "out": "exrout/matte.%04d.exr",
                     "colorspace": "linear", "out_size": [640, 360],
                     "people": [{"name": "anna", "masks": {"0": MASK}}]})
    if r.returncode != 0:
        return check("linear EXR input", False, r.stdout[-800:])
    a = channels(folder + "/exrout/matte.0002.exr")["A"]
    score = iou(a, cv2.resize(cv2.imread(MASK, 0), (640, 360)) / 255.0)
    check("linear EXR input, output at a chosen size", a.shape == (360, 640) and score >= 0.9, "IoU %.3f" % score)


def test_failures(folder):
    cv2.imwrite(folder + "/empty.png", np.zeros((720, 1280), np.uint8))
    good = {"frames": CLIP, "first": 0, "last": 4, "out": "bad/matte.%04d.exr",
            "people": [{"name": "anna", "masks": {"0": MASK}}]}
    cases = [
        ("empty mask", dict(good, people=[{"name": "anna", "masks": {"0": "empty.png"}}]), "is empty"),
        ("missing frame", dict(good, last=99), "missing frame"),
        ("mask frame out of range", dict(good, people=[{"name": "anna", "masks": {"9": MASK}}]), "outside the range"),
        ("bad name", dict(good, people=[{"name": "a b", "masks": {"0": MASK}}]), "letters and digits"),
        ("PNG with two people", dict(good, out="bad/a.%04d.png", people=[
            {"name": "a", "masks": {"0": MASK}}, {"name": "b", "masks": {"0": MASK}}]), "use .exr"),
    ]
    for name, job, expected in cases:
        r = run(folder, job)
        errors = [l for l in r.stdout.splitlines() if l.startswith("ERROR")]
        check("stops on " + name, r.returncode == 1 and bool(errors) and expected in errors[0],
              errors[0][:90] if errors else r.stdout[-200:])

    # low disk space, faked so that no disk has to be filled
    real = shutil.disk_usage
    shutil.disk_usage = lambda path: real(path)._replace(free=1024)
    try:
        ma2_worker.preflight(ma2_worker.load_job(ma2_worker.parse_args(
            ["--frames", CLIP, "--mask", MASK, "--first", "0", "--last", "4", "--ref", "0",
             "--out", folder + "/bad/a.%04d.png"])))
        check("stops on low disk space", False)
    except ma2_worker.JobError as e:
        check("stops on low disk space", "not enough disk space" in str(e))
    finally:
        shutil.disk_usage = real


def test_skip_empty_masks(folder):
    """The node writes every person on every mask frame, so some are empty."""
    cv2.imwrite(folder + "/empty.png", np.zeros((720, 1280), np.uint8))
    job = {"frames": CLIP, "first": 0, "last": 4, "out": "out/matte.%04d.exr", "skip_empty_masks": True,
           "people": [{"name": "anna", "masks": {"0": MASK, "3": "empty.png"}}]}
    r = run(folder, job)
    check("skip empty masks: an empty correction mask is ignored",
          r.returncode == 0 and len(os.listdir(folder + "/out")) == 5, r.stdout[-200:] if r.returncode else "")
    r = run(folder, dict(job, people=[{"name": "anna", "masks": {"3": "empty.png"}}]))
    check("skip empty masks: a person with only empty masks stops the job",
          r.returncode == 1 and "empty on every mask frame" in r.stdout, r.stdout[-200:])


def test_cancel(folder):
    path = folder + "/cancel.json"
    with open(path, "w") as f:
        json.dump({"frames": CLIP, "first": 0, "last": FRAMES - 1, "out": "cancel/matte.%04d.exr",
                   "people": [{"name": "anna", "masks": {"0": MASK}}]}, f)
    p = subprocess.Popen([sys.executable, "-u", WORKER, "--job", path], stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    for line in p.stdout:
        if line.startswith("PROGRESS 3 "):
            p.kill()
            break
    p.wait()
    left = os.listdir(folder + "/cancel")
    check("cancel: output is marked incomplete and has no frames",
          "matte.incomplete" in left and not any(f.endswith(".exr") for f in left), str(left))
    r = run(folder, json.load(open(path)))
    left = os.listdir(folder + "/cancel")
    check("cancel: the next run cleans up and finishes",
          r.returncode == 0 and len(left) == FRAMES and all(f.endswith(".exr") for f in left), "%d files" % len(left))


def test_watermark(folder):
    width = two_people(folder)
    base = {"frames": "src/src.%04d.png", "first": 1001, "last": 1003,
            "people": [{"name": "anna", "masks": {"1001": "anna.png"}}]}
    r = run(folder, dict(base, out="plain/matte.%04d.exr"))
    r2 = run(folder, dict(base, out="marked/matte.%04d.exr",
                          watermark={"text": "TEST MARK", "preview": True, "on_matte": True}))
    r3 = run(folder, dict(base, out="onlyhdr/matte.%04d.exr", watermark={"text": "HDR ONLY"}))
    if r.returncode or r2.returncode or r3.returncode:
        return check("watermark: solve", False, (r.stdout + r2.stdout + r3.stdout)[-800:])

    def comment(path):
        with OpenEXR.File(path) as f:
            return str(f.header().get("comments"))
    check("watermark: the EXR header always names the tool", "ST-MATTE_ANYTHING" in comment(folder + "/plain/matte.1001.exr"))
    check("watermark: the header carries the text", "TEST MARK" in comment(folder + "/marked/matte.1001.exr"))
    a = channels(folder + "/plain/matte.1001.exr")["A"]
    b = channels(folder + "/marked/matte.1001.exr")["A"]
    h, w = a.shape
    diff = np.abs(a - b) > 0.01
    ys, xs = np.nonzero(diff)
    check("watermark: on_matte changes pixels, only in the bottom-right corner",
          len(ys) > 50 and ys.min() > h * 0.8 and xs.min() > w * 0.4, "%d pixels" % len(ys))
    c = channels(folder + "/onlyhdr/matte.1001.exr")["A"]
    check("watermark: header-only text leaves the pixels untouched", np.array_equal(a, c))
    previews = sorted(os.listdir(folder + "/marked/preview")) if os.path.isdir(folder + "/marked/preview") else []
    check("watermark: one preview picture per frame, only when asked", len(previews) == 3
          and not os.path.isdir(folder + "/plain/preview") and not os.path.isdir(folder + "/onlyhdr/preview"), str(previews))
    bad = run(folder, dict(base, out="bad/matte.%04d.exr", watermark={"text": "x", "corner": "middle"}))
    check("watermark: a bad corner stops the job with a message", bad.returncode != 0 and "watermark" in bad.stdout, bad.stdout[-200:])


def test_refine_and_uncertainty(folder):
    import ma2_refine
    a = np.zeros((200, 300), np.float32)
    a[50:150, 50:150] = 1.0
    b = np.zeros_like(a)
    b[50:150, 120:220] = 1.0
    plate = np.dstack([a * 0.8 + 0.1] * 3).astype(np.float32)
    u = ma2_refine.uncertainty([a, b])
    check("uncertainty: pixels claimed by two people are flagged, others are not",
          u[0][100, 135] == 1 and u[1][100, 135] == 1 and u[0][100, 70] == 0 and u[0][10, 10] == 0)
    # what the pipeline does on a 4K frame: the matte is made at 900 rows and enlarged
    true = np.zeros((2160, 2160), np.float32)
    cv2.circle(true, (1080, 1080), 600, 1.0, -1, cv2.LINE_AA)
    soft = cv2.resize(cv2.resize(true, (900, 900), interpolation=cv2.INTER_AREA), (2160, 2160))
    big = np.dstack([true * 0.8 + 0.1] * 3).astype(np.float32)
    r = ma2_refine.refine_edges(big, soft)
    far = ~ma2_refine.band_of(soft, 8)
    check("refine edges: values are finite", bool(np.isfinite(r).all()))
    check("refine edges: pixels away from the edge are untouched", np.array_equal(r[far], soft[far]))
    check("refine edges: the edge moves towards the plate's edge", np.abs(r - true).mean() < np.abs(soft - true).mean(),
          "%.6f -> %.6f" % (np.abs(soft - true).mean(), np.abs(r - true).mean()))

    two_people(folder)
    base = {"frames": "src/src.%04d.png", "first": 1001, "last": 1003,
            "people": [{"name": "anna", "masks": {"1001": "anna.png"}}, {"name": "ben", "masks": {"1001": "ben.png"}}]}
    plain = run(folder, dict(base, out="plain/matte.%04d.exr"))
    both = run(folder, dict(base, out="both/matte.%04d.exr", refine_edges=True, uncertainty=True))
    if plain.returncode or both.returncode:
        return check("refine and uncertainty: solve", False, (plain.stdout + both.stdout)[-800:])
    p = channels(folder + "/plain/matte.1002.exr")
    q = channels(folder + "/both/matte.1002.exr")
    check("refine and uncertainty: off by default, no extra channels", sorted(p) == ["A", "matte.anna", "matte.ben"], str(sorted(p)))
    check("refine and uncertainty: one uncertainty channel per person",
          sorted(q) == ["A", "matte.anna", "matte.ben", "uncertainty.anna", "uncertainty.ben"], str(sorted(q)))
    check("refine and uncertainty: refined matte differs only slightly", 0 < np.abs(p["A"] - q["A"]).mean() < 0.01,
          "%.5f" % np.abs(p["A"] - q["A"]).mean())


def test_keep_outline(folder):
    m = np.zeros((400, 400), np.uint8)
    m[100:300, 100:300] = 255
    m[100:180, 200:206] = 0                           # a narrow gap open to the outside
    m[240:243, 150:153] = 0                           # a pinhole
    m[220:260, 220:260] = 0                           # a real hole
    want = m.copy()
    want[240:243, 150:153] = 255
    old = ma2_worker.prepare_mask(m, 10, 10)
    ell = ma2_worker.ellipse(10)
    check("keep outline: off gives the same mask as before", np.array_equal(old, cv2.erode(cv2.dilate(m, ell), ell)))
    check("keep outline: off bridges a narrow gap", old[150, 203] == 255)
    new = ma2_worker.prepare_mask(m, 10, 10, True)
    check("keep outline: fills the pinhole and changes nothing else", np.array_equal(new, want))
    small = ma2_worker.prepare_mask(m, 10, 20, True)
    check("keep outline: erode above dilate shrinks", small[102, 150] == 0 and small[110, 150] == 255)
    check("keep outline: empty and full masks survive",
          not ma2_worker.prepare_mask(m * 0, 10, 10, True).any() and (ma2_worker.prepare_mask(m * 0 + 255, 10, 10, True) == 255).all())

    two_people(folder)
    mask = cv2.imread(folder + "/anna.png", cv2.IMREAD_GRAYSCALE)
    ys, xs = np.nonzero(mask)
    cv2.circle(mask, (int(np.median(xs)), int(np.median(ys))), 2, 0, -1)
    cv2.imwrite(folder + "/anna.png", mask)
    base = {"frames": "src/src.%04d.png", "first": 1001, "last": 1003, "people": [{"name": "anna", "masks": {"1001": "anna.png"}}]}
    off = run(folder, dict(base, out="off/matte.%04d.exr"))
    on = run(folder, dict(base, out="on/matte.%04d.exr", keep_outline=True))
    if off.returncode or on.returncode:
        return check("keep outline: solve", False, (off.stdout + on.stdout)[-800:])
    d = np.abs(channels(folder + "/off/matte.1002.exr")["A"] - channels(folder + "/on/matte.1002.exr")["A"]).mean()
    check("keep outline: solves, and the matte stays close", d < 0.01, "%.5f" % d)


def main():
    part, parts = 1, 1
    if "--part" in sys.argv:
        part, parts = map(int, sys.argv[sys.argv.index("--part") + 1].split("/"))
    if part == 1:
        test_planning()
        test_colour()
        test_camera_colour()
        test_checksum()
        test_combine()
    with tempfile.TemporaryDirectory() as root:
        tests = (test_two_people, test_correction_masks, test_exr_input, test_failures,
                 test_skip_empty_masks, test_cancel, test_watermark,
                 test_refine_and_uncertainty, test_keep_outline, test_camera_plates)
        for test in tests[part - 1::parts]:
            folder = os.path.join(root, test.__name__).replace("\\", "/")
            os.makedirs(folder)
            test(folder)
    print("%d of %d passed" % (sum(results), len(results)))
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
