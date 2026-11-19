"""Single-strip localizer: CenterNet-style heads on a ResNet-18 feature pyramid.

Output per stride-8 cell:
  heatmap  - logit that the strip centre lies in the cell
  offset   - sub-cell centre offset (dx, dy) in cells
  size     - log(strip height / 32), pitch/height ratio, angle (radians)
Exactly one strip is decoded per image (the heatmap maximum). The wheel count
comes from meter metadata and only scales the decoded width.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

STRIDE = 8
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class StripLocalizer(nn.Module):
    def __init__(self, pretrained: bool = True, width: int = 128):
        super().__init__()
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        r = torchvision.models.resnet18(weights=weights)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1)   # stride 4
        self.layer2, self.layer3 = r.layer2, r.layer3                            # stride 8, 16
        self.lateral2 = nn.Conv2d(128, width, 1)
        self.lateral3 = nn.Conv2d(256, width, 1)
        self.fuse = nn.Sequential(nn.Conv2d(width, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(inplace=True))

        def head(out):
            return nn.Sequential(nn.Conv2d(width, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, out, 1))
        self.heatmap, self.offset, self.size = head(1), head(2), head(3)
        nn.init.constant_(self.heatmap[-1].bias, -2.19)      # prior p = 0.1

    def forward(self, x):
        """x: (B, 3, H, W) in [0, 1] -> dict of (B, C, H/8, W/8) maps."""
        x = (x - MEAN.to(x)) / STD.to(x)
        c2 = self.layer2(self.stem(x))
        c3 = self.layer3(c2)
        f = self.lateral2(c2) + F.interpolate(self.lateral3(c3), size=c2.shape[-2:], mode='nearest')
        f = self.fuse(f)
        return {'heatmap': self.heatmap(f), 'offset': self.offset(f), 'size': self.size(f)}


def encode_targets(box, map_hw, sigma=1.5):
    """Box (cx, cy, h, pitch, angle) in input pixels -> dense training targets."""
    mh, mw = map_hw
    cx, cy, h, pitch, angle = map(float, box)
    gx, gy = cx / STRIDE, cy / STRIDE
    ix, iy = int(np.clip(np.floor(gx), 0, mw - 1)), int(np.clip(np.floor(gy), 0, mh - 1))
    ys, xs = np.mgrid[0:mh, 0:mw]
    heat = np.exp(-((xs + .5 - gx) ** 2 + (ys + .5 - gy) ** 2) / (2 * sigma ** 2)).astype(np.float32)
    heat[iy, ix] = 1.0
    reg = np.array([gx - ix, gy - iy, np.log(h / 32.0), pitch / h, angle], dtype=np.float32)
    return heat, np.array([iy, ix], dtype=np.int64), reg


def focal_loss(logits, target, alpha=2, beta=4):
    """CenterNet penalty-reduced focal loss."""
    p = logits.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    neg = 1 - pos
    pos_loss = -(torch.log(p) * (1 - p) ** alpha * pos).sum()
    neg_loss = -(torch.log(1 - p) * p ** alpha * (1 - target) ** beta * neg).sum()
    return (pos_loss + neg_loss) / pos.sum().clamp(min=1)


def loss_fn(out, heat, index, reg, weights=(1.0, 1.0, 1.0)):
    b = torch.arange(index.shape[0], device=index.device)
    iy, ix = index[:, 0], index[:, 1]
    pred_off = out['offset'][b, :, iy, ix]
    pred_size = out['size'][b, :, iy, ix]
    l_heat = focal_loss(out['heatmap'][:, 0], heat)
    l_off = F.l1_loss(pred_off, reg[:, :2])
    l_size = F.l1_loss(pred_size[:, 0], reg[:, 2]) + F.l1_loss(pred_size[:, 1], reg[:, 3]) \
        + 2 * F.l1_loss(pred_size[:, 2], reg[:, 4])
    return weights[0] * l_heat + weights[1] * l_off + weights[2] * l_size, \
        {'heat': float(l_heat), 'offset': float(l_off), 'size': float(l_size)}


@torch.no_grad()
def decode(out):
    """Return (B, 5) boxes in input pixels and (B,) peak confidences."""
    heat = out['heatmap'][:, 0].sigmoid()
    B, mh, mw = heat.shape
    flat = heat.flatten(1)
    conf, idx = flat.max(1)
    iy, ix = idx // mw, idx % mw
    b = torch.arange(B, device=heat.device)
    off = out['offset'][b, :, iy, ix]
    size = out['size'][b, :, iy, ix]
    cx = (ix.float() + off[:, 0]) * STRIDE
    cy = (iy.float() + off[:, 1]) * STRIDE
    h = 32.0 * size[:, 0].exp()
    pitch = size[:, 1].clamp(0.3, 1.2) * h
    return torch.stack([cx, cy, h, pitch, size[:, 2]], 1), conf


def load_localizer(path, device='cpu'):
    model = StripLocalizer(pretrained=False)
    model.load_state_dict(torch.load(path, map_location='cpu', weights_only=False)['state_dict'])
    return model.to(device).eval()
