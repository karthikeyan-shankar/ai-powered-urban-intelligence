import copy
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pothole_weights import SplitQKV


def original_forward(a, x):
    """Non-flash path of AAttn.forward in github.com/sunsmarterjie/yolov12."""
    B, C, H, W = x.shape
    N = H * W
    qk, v = a.qk(x).flatten(2).transpose(1, 2), a.v(x)
    pp, v = a.pe(v), v.flatten(2).transpose(1, 2)
    if a.area > 1:
        qk, v = qk.reshape(B * a.area, N // a.area, C * 2), v.reshape(B * a.area, N // a.area, C)
        B, N, _ = qk.shape
    q, k = qk.split([C, C], dim=2)
    q, k, v = (z.transpose(1, 2).view(B, a.num_heads, a.head_dim, N) for z in (q, k, v))
    attn = ((q.transpose(-2, -1) @ k) * a.head_dim ** -0.5).softmax(-1)
    x = (v @ attn.transpose(-2, -1)).permute(0, 3, 1, 2)
    if a.area > 1:
        x = x.reshape(B // a.area, N * a.area, C)
        B = x.shape[0]
    return a.proj(x.reshape(B, H, W, C).permute(0, 3, 1, 2) + pp)


@pytest.mark.skipif(not (ROOT / "pothole_model.pt").exists(), reason="weights not downloaded")
def test_adapter_matches_original_attention():
    from ultralytics import YOLO
    layers = [m for m in YOLO(str(ROOT / "pothole_model.pt")).model.float().eval().modules()
              if type(m).__name__ == "AAttn"]
    assert layers and {m.area for m in layers} >= {1, 4}
    for old in layers:
        new = copy.deepcopy(old)
        new.qkv, new.all_head_dim = SplitQKV(new), new.num_heads * new.head_dim
        x = torch.randn(2, old.qk.conv.in_channels, 16, 20)
        with torch.no_grad():
            torch.testing.assert_close(new(x), original_forward(old, x), atol=1e-4, rtol=1e-4)
