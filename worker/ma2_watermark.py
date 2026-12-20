"""Watermark helpers for the worker.

Three places a mark can go (see "watermark" in ma2_worker.py):
  1. EXR header: always written, invisible, does not touch pixels.
  2. Preview pictures: optional, a white-on-black view of the combined matte with the mark drawn on it.
  3. The matte pixels themselves: optional and off by default, because it changes the alpha data.
"""
import cv2
import numpy as np

CORNERS = ("bottom-right", "bottom-left", "top-right", "top-left")
CREDIT = "ST-MATTE_ANYTHING (MatAnyone2)"


def settings(raw):
    """Check the job's watermark entry; return None when no text is asked for."""
    if not raw:
        return None
    if isinstance(raw, str):
        raw = {"text": raw}
    wm = dict({"text": "", "corner": "bottom-right", "size": 0.03, "opacity": 0.6,
               "preview": False, "on_matte": False}, **raw)
    wm["text"] = str(wm["text"]).strip()
    if not wm["text"]:
        return None
    if wm["corner"] not in CORNERS:
        raise ValueError("watermark corner must be one of: " + ", ".join(CORNERS))
    wm["size"] = min(max(float(wm["size"]), 0.01), 0.2)
    wm["opacity"] = min(max(float(wm["opacity"]), 0.0), 1.0)
    return wm


def make_stamp(wm, height, width):
    """A float picture (height x width) that is 0 everywhere except where the text is, where it is `opacity`."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(wm["size"] * height / 30.0, 0.2)
    thick = max(int(round(scale * 2)), 1)
    (tw, th), base = cv2.getTextSize(wm["text"], font, scale, thick)
    margin = int(height * 0.02) + 2
    x = margin if wm["corner"].endswith("left") else width - tw - margin
    y = th + margin if wm["corner"].startswith("top") else height - base - margin
    canvas = np.zeros((height, width), np.uint8)
    cv2.putText(canvas, wm["text"], (max(x, 0), y), font, scale, 255, thick, cv2.LINE_AA)
    return canvas.astype(np.float32) / 255.0 * wm["opacity"]


def apply_to_matte(alpha, stamp):
    """Add the mark to a matte (it shows as white text)."""
    return np.maximum(alpha, stamp)


def preview_image(alpha, stamp):
    """8-bit grey picture: the matte with the mark on top (dark text on bright areas, light on dark)."""
    shown = np.clip(alpha, 0, 1)
    inv = np.where(shown > 0.5, 0.0, 1.0)
    out = shown * (1 - stamp) + inv * stamp
    return (np.clip(out, 0, 1) * 255.0 + 0.5).astype(np.uint8)
