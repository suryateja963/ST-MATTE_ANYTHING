"""
MatAnyone2 worker for the Nuke plugin.

Runs OUTSIDE Nuke, in its own Python venv that has PyTorch + matanyone2 installed.
Nuke writes the source frames and a single mask frame to disk, starts this script,
reads the progress lines it prints, and loads the alpha sequence it writes.

Key differences from the stock inference_matanyone2.py:
  * frames are streamed one at a time (the stock script loads the whole shot into RAM as float32)
  * the mask can be on ANY frame: the shot is solved forward to the last frame and backward to the first
  * processing can run at a lower internal resolution; alpha is upscaled back to the plate size
  * alpha is written as 16-bit PNG, one file per frame, with the original frame numbers

Usage example:
  python ma2_worker.py --frames "C:/tmp/shot/src.%04d.png" --mask "C:/tmp/shot/mask.1001.png" ^
      --first 1001 --last 1100 --ref 1001 --out "C:/tmp/shot/alpha.%04d.png" --max-size 720
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F


def log(msg):
    print(msg, flush=True)


def parse_args():
    p = argparse.ArgumentParser(description="MatAnyone2 worker for Nuke")
    p.add_argument("--frames", required=True, help="printf pattern of input frames, e.g. src.%%04d.png")
    p.add_argument("--mask", required=True, help="mask image for the reference frame (white = target)")
    p.add_argument("--first", type=int, required=True)
    p.add_argument("--last", type=int, required=True)
    p.add_argument("--ref", type=int, required=True, help="frame number the mask belongs to")
    p.add_argument("--out", required=True, help="printf pattern for output alpha, e.g. alpha.%%04d.png")
    p.add_argument("--ckpt", default=None, help="path to matanyone2.pth (downloaded if missing)")
    p.add_argument("--max-size", type=int, default=720,
                   help="process at this short side (px); -1 = full resolution")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--erode", type=int, default=10)
    p.add_argument("--dilate", type=int, default=10)
    p.add_argument("--device", default="auto", help="auto | cuda | cpu")
    p.add_argument("--no-fp16", action="store_true", help="disable autocast (more VRAM, slower)")
    return p.parse_args()


def read_rgb(path):
    """Read an 8- or 16-bit image and return float32 RGB in 0..1."""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = img[..., :3]
    scale = 65535.0 if img.dtype == np.uint16 else (1.0 if img.dtype == np.float32 else 255.0)
    img = img.astype(np.float32) / scale
    return np.ascontiguousarray(img[..., ::-1].clip(0, 1))  # BGR -> RGB


def read_mask(path):
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(path)
    if m.ndim == 3:
        # Nuke writes the mask into every channel; use alpha if there is one, else the first channel.
        m = m[..., 3] if m.shape[2] == 4 else m[..., 0]
    scale = 65535.0 if m.dtype == np.uint16 else (1.0 if m.dtype == np.float32 else 255.0)
    m = (m.astype(np.float32) / scale > 0.5).astype(np.uint8) * 255
    return m


def internal_size(h, w, max_size):
    if max_size <= 0 or min(h, w) <= max_size:
        return h, w
    s = max_size / min(h, w)
    # multiples of 16 keep the encoder strides clean
    return max(16, int(round(h * s / 16)) * 16), max(16, int(round(w * s / 16)) * 16)


def main():
    a = parse_args()
    if a.device == "cpu":  # parts of matanyone2 pick a GPU by themselves, so hide it
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    from matanyone2.inference.inference_core import InferenceCore
    from matanyone2.utils.get_default_model import get_matanyone2_model
    from matanyone2.utils.download_util import load_file_from_url
    from matanyone2.utils.inference_utils import gen_dilate, gen_erosion

    if a.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(a.device)
    log(f"INFO device={device} torch={torch.__version__}")
    if device.type == "cuda":
        log(f"INFO gpu={torch.cuda.get_device_name(0)} "
            f"vram={torch.cuda.get_device_properties(0).total_memory / 2**30:.1f}GB")

    ckpt = a.ckpt
    if not ckpt or not os.path.isfile(ckpt):
        ckpt = load_file_from_url(
            "https://github.com/pq-yang/MatAnyone2/releases/download/v1.0.0/matanyone2.pth",
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "pretrained_models"))
    model = get_matanyone2_model(ckpt, device)

    if not (a.first <= a.ref <= a.last):
        raise ValueError("--ref must be inside --first..--last")

    # Reference frame + mask, at internal resolution
    ref_rgb = read_rgb(a.frames % a.ref)
    H, W = ref_rgb.shape[:2]
    h, w = internal_size(H, W, a.max_size)
    log(f"INFO plate={W}x{H} internal={w}x{h}")

    mask = read_mask(a.mask)
    if mask.shape[:2] != (H, W):
        mask = cv2.resize(mask, (W, H), interpolation=cv2.INTER_NEAREST)
    if a.dilate > 0:
        mask = gen_dilate(mask, a.dilate, a.dilate)
    if a.erode > 0:
        mask = gen_erosion(mask, a.erode, a.erode)
    mask = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    mask_t = torch.from_numpy(mask).float().to(device)

    def to_tensor(rgb):
        if rgb.shape[:2] != (h, w):
            rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(rgb).permute(2, 0, 1).float().to(device)

    # forward pass ref..last, backward pass ref-1..first (backward re-seeds from the same mask)
    passes = [list(range(a.ref, a.last + 1))]
    if a.ref > a.first:
        passes.append([a.ref] + list(range(a.ref - 1, a.first - 1, -1)))
    total = a.last - a.first + 1
    done = 0
    os.makedirs(os.path.dirname(os.path.abspath(a.out % a.first)), exist_ok=True)

    use_amp = device.type == "cuda" and not a.no_fp16
    t0 = time.time()
    for pi, frames in enumerate(passes):
        proc = InferenceCore(model, cfg=model.cfg, device=device)
        ref_t = to_tensor(ref_rgb)
        with torch.inference_mode(), torch.amp.autocast(device_type=device.type, enabled=use_amp):
            # seed memory with the mask, then warm up on the reference frame (same as the official script)
            proc.step(ref_t, mask_t, objects=[1])
            out = proc.step(ref_t, first_frame_pred=True)
            for _ in range(a.warmup):
                out = proc.step(ref_t, first_frame_pred=True)
            for i, f in enumerate(frames):
                if i > 0:  # frames[0] is the reference frame, already solved by the warmup
                    out = proc.step(to_tensor(read_rgb(a.frames % f)))
                if pi == 1 and i == 0:
                    continue  # ref frame already written by the forward pass
                alpha = proc.output_prob_to_mask(out).float().clamp(0, 1)
                if (h, w) != (H, W):
                    alpha = F.interpolate(alpha[None, None], size=(H, W), mode="bilinear",
                                          align_corners=False)[0, 0]
                a16 = (alpha.cpu().numpy() * 65535.0 + 0.5).astype(np.uint16)
                cv2.imwrite(a.out % f, a16)
                done += 1
                log(f"PROGRESS {done} {total} frame={f}")
        del proc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    msg = f"DONE frames={done} seconds={time.time() - t0:.1f}"
    if device.type == "cuda":
        msg += f" peak_vram={torch.cuda.max_memory_allocated() / 2**30:.2f}GB"
    log(msg)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # make the failure readable from Nuke
        log(f"ERROR {type(e).__name__}: {e}")
        sys.exit(1)
