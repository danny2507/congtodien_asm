"""Dependency-free RRDB adapter for official RealESRGAN_x2plus weights.

Architecture/state names follow BasicSR's RRDBNet (Xintao Wang et al.).
Reference: https://github.com/XPixelGroup/BasicSR/blob/master/basicsr/archs/rrdbnet_arch.py
Retained upstream licenses/provenance: data/pretrained/.
This general-image pretrained model is not trained on our held-out meters.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _Dense(nn.Module):
    def __init__(self, width, growth):
        super().__init__()
        for i in range(1, 6):
            channels = width if i == 5 else growth
            setattr(self, f'conv{i}', nn.Conv2d(width + (i - 1) * growth, channels, 3, padding=1))

    def forward(self, image):
        features = [image]
        for i in range(1, 6):
            x = getattr(self, f'conv{i}')(torch.cat(features, dim=1))
            if i < 5:
                features.append(F.leaky_relu(x, .2))
        return image + .2 * x


class _ResidualDense(nn.Module):
    def __init__(self, width, growth):
        super().__init__()
        self.rdb1 = _Dense(width, growth)
        self.rdb2 = _Dense(width, growth)
        self.rdb3 = _Dense(width, growth)

    def forward(self, x):
        return x + .2 * self.rdb3(self.rdb2(self.rdb1(x)))


class OfficialX2RRDB(nn.Module):
    def __init__(self, width=64, blocks=23, growth=32):
        super().__init__()
        self.conv_first = nn.Conv2d(12, width, 3, padding=1)
        self.body = nn.Sequential(*[_ResidualDense(width, growth) for _ in range(blocks)])
        self.conv_body = nn.Conv2d(width, width, 3, padding=1)
        self.conv_up1 = nn.Conv2d(width, width, 3, padding=1)
        self.conv_up2 = nn.Conv2d(width, width, 3, padding=1)
        self.conv_hr = nn.Conv2d(width, width, 3, padding=1)
        self.conv_last = nn.Conv2d(width, 3, 3, padding=1)

    def forward(self, x):
        return self.reconstruct(self.extract_features(x))

    def extract_features(self, x):
        if x.shape[-1] % 2 or x.shape[-2] % 2:
            raise ValueError('Official x2 model requires even input dimensions')
        x = self.conv_first(F.pixel_unshuffle(x, 2))
        return x + self.conv_body(self.body(x))

    def reconstruct(self, x):
        x = F.leaky_relu(self.conv_up1(F.interpolate(x, scale_factor=2, mode='nearest')), .2)
        x = F.leaky_relu(self.conv_up2(F.interpolate(x, scale_factor=2, mode='nearest')), .2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x), .2)).clamp(0, 1)


def load_official_x2(path, device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    weights = checkpoint.get('params_ema', checkpoint.get('params'))
    if weights is None:
        raise ValueError('Expected official params_ema/params checkpoint')
    model = OfficialX2RRDB()
    model.load_state_dict(weights, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model
