"""Load pothole_model.pt on current ultralytics releases.

The weights were trained with the original YOLOv12 code, whose area attention has
separate `qk` and `v` layers. Current ultralytics expects one `qkv` layer with the
channels grouped per head. This adapter only reorders channels; no weight changes.
"""
import torch
from torch import nn


class SplitQKV(nn.Module):
    def __init__(self, attn):
        super().__init__()
        self.qk, self.v = attn.qk, attn.v
        self.heads, self.head_dim = attn.num_heads, attn.head_dim

    def forward(self, x):
        b, _, h, w = x.shape
        parts = (*self.qk(x).chunk(2, 1), self.v(x))
        return torch.cat([p.reshape(b, self.heads, self.head_dim, h, w) for p in parts], 2).flatten(1, 2)


def adapt(model):
    for m in model.modules():
        if type(m).__name__ == "AAttn" and not hasattr(m, "qkv"):
            m.qkv = SplitQKV(m)
            m.all_head_dim = m.num_heads * m.head_dim
            del m.qk, m.v
    return model


def load(path):
    from ultralytics import YOLO
    yolo = YOLO(str(path))
    adapt(yolo.model)
    return yolo
