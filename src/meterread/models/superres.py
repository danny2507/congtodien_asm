"""Small RRDB-style *true* 2x SR model for rectified meter strips.

Features and dense residual blocks run at LR. PixelShuffle creates HR features;
the output predicts a residual over bicubic interpolation. This is a compact
research adaptation, not an implementation of the ICPR winning architecture.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ResidualDenseBlock(nn.Module):
    def __init__(self, channels=24, growth=12):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(channels + i * growth, growth, 3, padding=1)
                                    for i in range(4)])
        self.fuse = nn.Conv2d(channels + 4 * growth, channels, 3, padding=1)

    def forward(self, x):
        features = [x]
        for conv in self.convs:
            features.append(F.leaky_relu(conv(torch.cat(features, 1)), .2))
        return x + .2 * self.fuse(torch.cat(features, 1))


class RRDB(nn.Module):
    def __init__(self, channels=24, growth=12):
        super().__init__()
        self.blocks = nn.Sequential(*[ResidualDenseBlock(channels, growth) for _ in range(3)])

    def forward(self, x):
        return x + .2 * (self.blocks(x) - x)


class SmallRRDBSR(nn.Module):
    def __init__(self, upscale=2, base=24, blocks=3, growth=12, in_ch=3):
        super().__init__()
        if upscale not in (2, 4) or min(base, blocks, growth, in_ch) < 1:
            raise ValueError("upscale must be 2 or 4; model dimensions must be positive")
        self.upscale = int(upscale)
        self.head = nn.Conv2d(in_ch, base, 3, padding=1)
        self.body = nn.Sequential(*[RRDB(base, growth) for _ in range(blocks)])
        self.body_out = nn.Conv2d(base, base, 3, padding=1)
        up = []
        for _ in range(1 if upscale == 2 else 2):
            up += [nn.Conv2d(base, base * 4, 3, padding=1), nn.PixelShuffle(2), nn.LeakyReLU(.2)]
        self.up = nn.Sequential(*up)
        self.out = nn.Conv2d(base, in_ch, 3, padding=1)
        # Start with a faithful interpolation baseline instead of random texture.
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, lr):
        base = F.interpolate(lr, scale_factor=self.upscale, mode="bicubic", align_corners=False).clamp(0, 1)
        x = self.head(lr * 2 - 1)
        x = x + self.body_out(self.body(x))
        residual = .25 * torch.tanh(self.out(self.up(x)))
        return (base + residual).clamp(0, 1)


def load_superres(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = SmallRRDBSR(**checkpoint["model_args"]).to(device)
    model.load_state_dict(checkpoint["G"])
    model.eval()
    return model, checkpoint
