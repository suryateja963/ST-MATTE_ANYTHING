"""
The parts of MatAnyone2's network that become ONNX models, written so that they export with sizes that can change.

Two operations are written differently from the original, with the same result: the model resizes with mode
'area' to sizes that are always 1/16 of the image, which is an average pool over 16x16 blocks.
Used by ma2_export_onnx.py; needs PyTorch and matanyone2.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from matanyone2.model.utils.memory_utils import get_similarity


class EncImg(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, image):
        ms, pix = self.net.encode_image(image)
        key, shr, sel = self.net.transform_key(ms[0])
        return ms[0], ms[1], ms[2], ms[3], ms[4], pix, key, shr, sel


class EncMask(nn.Module):
    def __init__(self, net, deep):
        super().__init__(); self.net, self.deep = net, deep
    def forward(self, image, pix, sensory, masks):
        from matanyone2.model.transformer.object_summarizer import _weighted_pooling
        net = self.net
        image = (image - net.pixel_mean) / net.pixel_std
        mv, ns = net.mask_encoder(image, pix, sensory, masks, None, deep_update=self.deep, chunk_size=-1)
        # ObjectSummarizer.forward, with its 'area' resize of the masks written as the average pool it is
        sm = net.object_summarizer
        m = F.avg_pool2d(masks, 16).unsqueeze(-1)
        rep = torch.cat([m.expand(-1, -1, -1, -1, sm.num_summaries // 2),
                         (1 - m).expand(-1, -1, -1, -1, sm.num_summaries // 2)], dim=-1)
        value = sm.input_proj(mv.permute(0, 1, 3, 4, 2))
        if sm.add_pe:
            value = value + sm.pos_enc(value)
        value = value.float()
        sums, area = _weighted_pooling(rep, sm.feature_pred(value), sm.weights_pred(value))
        return mv, ns, torch.cat([sums, area], dim=-1)


class Read(nn.Module):
    def __init__(self, net, top_k=30):
        super().__init__(); self.net, self.top_k = net, top_k
    def forward(self, pix, qk, qs, last_mask, mk, ms, mv, sensory, obj, last_pix, last_val, last_pred):
        net = self.net
        bs = pix.shape[0]
        h, w = pix.shape[-2:]
        sim = get_similarity(mk, ms, qk.flatten(2), qs.flatten(2))
        values, idx = torch.topk(sim, k=self.top_k, dim=1)
        e = values.exp()
        aff = torch.zeros_like(sim).scatter(1, idx, e / e.sum(dim=1, keepdim=True))
        v = mv.unsqueeze(1)
        C = v.shape[2]
        out = (v.reshape(bs, C, -1) @ aff).view(bs, 1, C, h, w)
        un = net.pred_uncertainty(last_pix, pix, last_pred, out[:, 0] - last_val[:, 0])
        p = un["prob"].unsqueeze(1)
        out = out * p + last_val * (1 - p)
        fused = fusion(net, pix, out, sensory.unsqueeze(1), last_mask)
        ro, _ = net.readout_query(fused, obj.unsqueeze(1).unsqueeze(2))
        return ro[:, 0]


class ReadFirst(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net
    def forward(self, pix, last_val, last_mask, sensory, obj):
        fused = fusion(self.net, pix, last_val, sensory.unsqueeze(1), last_mask)
        ro, _ = self.net.readout_query(fused, obj.unsqueeze(1).unsqueeze(2))
        return ro[:, 0]


class Seg(nn.Module):
    def __init__(self, net, update):
        super().__init__(); self.net, self.update = net, update
    def forward(self, f16, f8, f4, f2, f1, readout, sensory):
        s, logits, prob = self.net.segment([f16, f8, f4, f2, f1], readout, sensory, chunk_size=-1,
                                           update_sensory=self.update)
        return s, prob


def fusion(net, pix, pixel, sensory, last_mask):
    """net.pixel_fusion with its 'area' resize written as the average pool it is (sizes are multiples of 16)."""
    last_mask = F.avg_pool2d(last_mask, 16)
    return net.pixel_fuser(pix, pixel, sensory, last_mask, net._get_others(last_mask), chunk_size=-1)
