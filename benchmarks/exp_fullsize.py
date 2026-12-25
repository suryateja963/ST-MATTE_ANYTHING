"""What do full-size mattes gain over HD mattes enlarged to the plate? Drawn 4K shots with a known alpha.

  venv\\Scripts\\python.exe benchmarks\\exp_fullsize.py --work <scratch folder>
"""
import argparse, json, os, subprocess, sys
import cv2, numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import synth, metrics
from run_baseline import read_matte, ROOT

KEYS = ["sad", "band_sad", "grad", "bf1"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True)
    ap.add_argument("--cases", nargs="+", default=["hair", "motion_blur", "dark_on_dark"])
    ap.add_argument("--frames", type=int, default=5)
    a = ap.parse_args()
    H, W = 2160, 4096
    h, w = int(round(H * 1920 / W)), 1920
    for case in a.cases:
        d = os.path.join(a.work, case)
        os.makedirs(d + "/src", exist_ok=True)
        shot = synth.make_shot(case, H, W, a.frames)
        for i, p in enumerate(shot["plates"]):
            cv2.imwrite("%s/src/full.%d.png" % (d, i), p)
            cv2.imwrite("%s/src/hd.%d.png" % (d, i), cv2.resize(p, (w, h), interpolation=cv2.INTER_AREA))
        cv2.imwrite(d + "/mask.png", cv2.resize(shot["masks"]["A"].astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_AREA))
        for size, grow in (("hd", 10), ("full", 21)):          # the node scales erode and dilate the same way
            for refine in (False, True):
                tag = size + ("_refine" if refine else "")
                job = {"frames": "src/%s.%%d.png" % size, "first": 0, "last": a.frames - 1, "out": tag + "/m.%04d.exr",
                       "people": [{"name": "A", "masks": {"0": "mask.png"}}], "max_size": 900, "erode": grow, "dilate": grow,
                       "refine_edges": refine}
                with open(d + "/job.json", "w") as f:
                    json.dump(job, f)
                r = subprocess.run([sys.executable, ROOT + "/worker/ma2_worker.py", "--job", d + "/job.json"], capture_output=True, text=True)
                if r.returncode:
                    sys.exit(r.stdout[-500:])
                mats = [read_matte("%s/%s/m.%04d.exr" % (d, tag, i), ["A"])["A"] for i in range(a.frames)]
                mats = [np.clip(cv2.resize(m, (W, H), interpolation=cv2.INTER_CUBIC), 0, 1) if size == "hd" else m for m in mats]
                m = metrics.sequence_metrics(mats, shot["alpha"]["A"])
                print("%-13s %-12s" % (case, tag), "  ".join("%s %.4g" % (k, m[k]) for k in KEYS), r.stdout.split("seconds=")[-1].strip() + " s", flush=True)


if __name__ == "__main__":
    main()
