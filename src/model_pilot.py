"""src/model_pilot.py — Lightweight 1.11M-Parameter 3-Frame Temporal Fusion U-Net (Pilot v0.1).

Self-trained on a single RTX 4060 (8GB) as an initial proof-of-concept for <1B streaming UI restoration.
Takes 12 input channels: (cur_masked_RGB, cur_mask, prev_masked_RGB, prev_mask, next_masked_RGB, next_mask)
and predicts softmax fusion weights across (generated_RGB, prev_RGB, next_RGB) with occlusion gating.

Known Pilot Limitations (guiding our <1B v0.2 roadmap):
  1. No explicit optical-flow alignment between t-1 / t / t+1 (fails on fast camera pans >15px/frame).
  2. Trained on synthetic opaque text/bar masks (192x96 patches), not yet fine-tuned on real semi-transparent scrims.
  3. 1.11M parameter capacity limits fine texture hallucination on large (>80px tall) opaque choice menus.
"""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np
import torch
from torch import nn


def _conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1),
        nn.SiLU(),
        nn.Conv2d(c_out, c_out, 3, padding=1),
        nn.SiLU(),
    )


class TemporalFusionUNet(nn.Module):
    """1.11M-param 3-frame occlusion-gated temporal fusion U-Net."""

    def __init__(self) -> None:
        super().__init__()
        self.a = _conv_block(12, 24)
        self.b = _conv_block(24, 48)
        self.c = _conv_block(48, 96)
        self.d = nn.Sequential(nn.AvgPool2d(2), _conv_block(96, 192), nn.Upsample(scale_factor=2))
        self.e = _conv_block(288, 96)
        self.f = _conv_block(144, 48)
        self.g = nn.Sequential(_conv_block(72, 32), nn.Conv2d(32, 6, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        down = nn.functional.avg_pool2d
        cat = lambda u, v: torch.cat([u, nn.functional.interpolate(v, scale_factor=2)], 1)
        a = self.a(x)
        b = self.b(down(a, 2))
        c = self.c(down(b, 2))
        e = self.e(torch.cat([self.d(c), c], 1))
        f = self.f(cat(b, e))
        o = self.g(cat(a, f)).float()
        w = torch.softmax(torch.cat([o[:, 0:1], o[:, 1:2] - 20.0 * x[:, 7:8], o[:, 2:3] - 20.0 * x[:, 11:12]], 1), 1)
        pred = w[:, :1] * o[:, 3:].sigmoid() + w[:, 1:2] * x[:, 4:7] + w[:, 2:3] * x[:, 8:11]
        return x[:, :3] + pred * x[:, 3:4]


def load_pilot_model(weights_path: Path, device: torch.device) -> TemporalFusionUNet:
    net = TemporalFusionUNet().to(device).eval()
    net.load_state_dict(torch.load(str(weights_path), map_location=device, weights_only=True))
    return net


@torch.no_grad()
def infer_pilot_1to1(bgr: np.ndarray, mask_bool: np.ndarray, net: TemporalFusionUNet, device: torch.device) -> np.ndarray:
    """Run 1.11M TemporalFusionUNet in single-frame fallback mode (neighbors masked) at 1:1 native res."""
    out = bgr.copy()
    m_u8 = mask_bool.astype(np.uint8) * 255
    n_lbl, _, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(m_u8, np.ones((25, 25), np.uint8)))
    H, W = bgr.shape[:2]
    for lbl in range(1, n_lbl):
        x, y, bw, bh, area = stats[lbl]
        if area < 50:
            continue
        pad = 32
        y0, y1 = max(0, y - pad), min(H, y + bh + pad)
        x0, x1 = max(0, x - pad), min(W, x + bw + pad)
        crop = out[y0:y1, x0:x1]
        sub_m = (m_u8[y0:y1, x0:x1] > 127).astype(np.float32)
        ch, cw = crop.shape[:2]
        ph, pw = (8 - ch % 8) % 8, (8 - cw % 8) % 8
        bgr_f = crop.astype(np.float32) / 255.0
        if ph or pw:
            bgr_f = np.pad(bgr_f, ((0, ph), (0, pw), (0, 0)), mode="reflect")
            sub_m_p = np.pad(sub_m, ((0, ph), (0, pw)), mode="constant", constant_values=0)
        else:
            sub_m_p = sub_m
        masked = bgr_f * (1.0 - sub_m_p[..., None])
        ones_m = np.ones_like(sub_m_p)[..., None]
        zeros_rgb = np.zeros_like(masked)
        inp = np.concatenate([masked, sub_m_p[..., None], zeros_rgb, ones_m, zeros_rgb, ones_m], axis=2)
        t_in = torch.from_numpy(inp).permute(2, 0, 1).unsqueeze(0).to(device)
        pred = (net(t_in)[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy()[:ch, :cw] * 255.0).round().astype(np.uint8)
        sub_out = out[y0:y1, x0:x1]
        sub_out[sub_m > 0.5] = pred[sub_m > 0.5]
    return out
