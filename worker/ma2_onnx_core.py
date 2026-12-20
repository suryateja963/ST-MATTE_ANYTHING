"""
MatAnyone2's per-frame logic around six ONNX models (made by ma2_export_onnx.py).

The networks run in ONNX Runtime and the memory bookkeeping is numpy. It follows
matanyone2/inference/inference_core.py for the settings the worker uses: one object, no flip
augmentation, no long-term memory, a new memory frame every 5 steps, the first frame kept for good and
the newest 4 after it, and a running average of the object summaries.
"""
import numpy as np, onnxruntime as ort

MEM_EVERY, MAX_MEM_FRAMES, WARMUP = 5, 5, 10  # warmup: the worker's default, passed in start()


def pad_divide_by(a, d=16):
    h, w = a.shape[-2:]
    nh, nw = (h + d - 1) // d * d, (w + d - 1) // d * d
    lh, lw = (nh - h) // 2, (nw - w) // 2
    pad = [(0, 0)] * (a.ndim - 2) + [(lh, nh - h - lh), (lw, nw - w - lw)]
    return np.pad(a, pad), (lw, nw - w - lw, lh, nh - h - lh)


def unpad(a, p):
    lw, uw, lh, uh = p
    return a[..., lh:a.shape[-2] - uh, lw:a.shape[-1] - uw]


class OnnxCore:
    BLOCKS = ("enc_image", "enc_mask", "enc_mask_deep", "read", "read_first", "segment")

    def __init__(self, folder, providers):
        options = ort.SessionOptions()
        options.log_severity_level = 3  # the CUDA provider warns about harmless things
        self.s = {n: ort.InferenceSession("%s/%s.onnx" % (folder, n), options, providers=providers)
                  for n in self.BLOCKS}

    def run(self, name, *args):
        sess = self.s[name]
        return sess.run(None, {i.name: np.ascontiguousarray(a, dtype=np.float32) for i, a in zip(sess.get_inputs(), args)})

    def start(self, image, mask, warmup=WARMUP):
        """image: HxWx3 float RGB 0..1, mask: HxW 0/255. Seeds the memory with the mask and warms up on the same frame."""
        self.ti, self.last_mem = 0, 0
        self.work_k = self.work_s = self.work_v = self.obj_v = None
        self.perm = 0
        img, self.pad = pad_divide_by(image.transpose(2, 0, 1)[None])
        m, _ = pad_divide_by(mask[None, None].astype(np.float32) / 255.0)
        self.feats = self.run("enc_image", img)
        self.sensory = np.zeros_like(self.feats[5])
        self.last_mask = m
        self.add_memory(img, deep=True)
        self.last_pix = self.feats[5]
        out = m[0]
        for _ in range(1 + warmup):
            out = self.first_step(img)
        return out

    def add_memory(self, img, deep):
        f = self.feats
        mv, ns, obj = self.run("enc_mask_deep" if deep else "enc_mask", img, f[5], self.sensory[:, None], self.last_mask)
        if deep:
            self.sensory = ns[:, 0]
            self.store(f[6], f[7], mv[:, 0], obj[:, 0])
            self.last_mem = self.ti
        self.last_val = mv

    def store(self, key, shr, value, obj):
        key, shr, value = key.reshape(1, key.shape[1], -1), shr.reshape(1, 1, -1), value.reshape(1, value.shape[1], -1)
        if self.obj_v is None:
            self.obj_v = obj.copy()
        else:
            self.obj_v[:, :, :-1] += obj[:, :, :-1]
            self.obj_v[:, :, -1] += obj[:, :, -1]
        if self.work_k is None:
            self.work_k, self.work_s, self.work_v, self.perm = key, shr, value, key.shape[-1]
        else:
            self.work_k = np.concatenate([self.work_k, key], -1)
            self.work_s = np.concatenate([self.work_s, shr], -1)
            self.work_v = np.concatenate([self.work_v, value], -1)
            limit = (MAX_MEM_FRAMES - 1) * key.shape[-1]
            if self.work_k.shape[-1] - self.perm > limit:  # keep the permanent part and the newest frames
                for name in ("work_k", "work_s", "work_v"):
                    a = getattr(self, name)
                    setattr(self, name, np.concatenate([a[..., :self.perm], a[..., -limit:]], -1))

    def segment(self, readout):
        f = self.feats
        ns, prob = self.run("segment", *f[:5], readout[:, None], self.sensory[:, None])
        self.sensory = ns[:, 0]
        return prob[0]

    def first_step(self, img):
        self.feats = f = self.run("enc_image", img)
        self.ti, self.last_mem = 0, 0
        readout = self.run("read_first", f[5], self.last_val, self.last_mask, self.sensory, self.obj_v)[0]
        prob = self.segment(readout)
        self.last_mask, self.last_pix = prob[1:][None], f[5]
        self.work_k = self.work_s = self.work_v = self.obj_v = None  # clear_temp_mem
        self.add_memory(img, deep=True)
        return prob[1]

    def step(self, image):
        img, _ = pad_divide_by(image.transpose(2, 0, 1)[None])
        self.ti += 1
        self.feats = f = self.run("enc_image", img)
        readout = self.run("read", f[5], f[6], f[8], self.last_mask, self.work_k, self.work_s, self.work_v,
                           self.sensory, self.obj_v, self.last_pix, self.last_val, self.last_mask)[0]
        prob = self.segment(readout)
        self.last_mask, self.last_pix = prob[1:][None], f[5]
        self.add_memory(img, deep=self.ti - self.last_mem >= MEM_EVERY)
        return prob[1]

    def crop(self, a):
        return unpad(a, self.pad)
