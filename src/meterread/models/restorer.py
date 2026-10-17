"""Stochastic conditional GAN restorer (mục 3.1).

Generator: small U-Net over the rectified strip, with a latent z injected by
FiLM in every decoder stage so K draws of z give K different restorations.
The generator only sees the image, never the history, so image and history
stay independent evidence for fusion.

Discriminator: conditional PatchGAN on (degraded, candidate) pairs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, 1, 1)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1)
        self.n1 = nn.GroupNorm(8, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, film=None):
        h = F.silu(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        if film is not None:
            g, b = film
            h = h * (1 + g[..., None, None]) + b[..., None, None]
        return F.silu(h + self.skip(x))


class StochasticUNet(nn.Module):
    def __init__(self, in_ch: int = 3, base: int = 32, depth: int = 4, z_dim: int = 16):
        super().__init__()
        self.z_dim = z_dim
        chs = [base * min(2 ** i, 8) for i in range(depth + 1)]
        self.inc = Block(in_ch, chs[0])
        self.downs = nn.ModuleList([Block(chs[i], chs[i + 1]) for i in range(depth)])
        self.mid = Block(chs[-1] + z_dim, chs[-1])
        self.ups = nn.ModuleList([Block(chs[i + 1] + chs[i], chs[i]) for i in reversed(range(depth))])
        self.films = nn.ModuleList([nn.Linear(z_dim, 2 * chs[i]) for i in reversed(range(depth))])
        self.out = nn.Conv2d(chs[0], in_ch, 3, 1, 1)

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """x in [0, 1]; z (B, z_dim) or None (random). Returns restored strip in [0, 1]."""
        B = x.shape[0]
        if z is None:
            z = torch.randn(B, self.z_dim, device=x.device, dtype=x.dtype)
        h = self.inc(x * 2 - 1)
        skips = [h]
        for d in self.downs:
            h = d(F.avg_pool2d(h, 2))
            skips.append(h)
        zmap = z[..., None, None].expand(-1, -1, h.shape[2], h.shape[3])
        h = self.mid(torch.cat([h, zmap], 1))
        skips.pop()
        for up, film in zip(self.ups, self.films):
            s = skips.pop()
            h = F.interpolate(h, size=s.shape[2:], mode="bilinear", align_corners=False)
            g, b = film(z).chunk(2, 1)
            h = up(torch.cat([h, s], 1), (g, b))
        res = torch.tanh(self.out(h))
        return (x + res).clamp(0, 1)

    @torch.no_grad()
    def sample(self, x: torch.Tensor, k: int, zero_first: bool = True) -> torch.Tensor:
        """K restorations per input: returns (B, K, C, H, W). Sample 0 uses z = 0."""
        B = x.shape[0]
        xr = x.repeat_interleave(k, 0)
        z = torch.randn(B * k, self.z_dim, device=x.device, dtype=x.dtype)
        if zero_first:
            z.view(B, k, -1)[:, 0] = 0
        return self(xr, z).view(B, k, *x.shape[1:])


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch: int = 6, base: int = 64, n_layers: int = 3):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers = [sn(nn.Conv2d(in_ch, base, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
        c = base
        for i in range(1, n_layers):
            layers += [sn(nn.Conv2d(c, c * 2, 4, 2, 1)), nn.LeakyReLU(0.2, True)]
            c *= 2
        layers += [sn(nn.Conv2d(c, c, 3, 1, 1)), nn.LeakyReLU(0.2, True), sn(nn.Conv2d(c, 1, 3, 1, 1))]
        self.net = nn.Sequential(*layers)

    def forward(self, degraded, candidate):
        return self.net(torch.cat([degraded, candidate], 1) * 2 - 1)


def load_restorer(path, device="cpu") -> tuple[StochasticUNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    g = StochasticUNet(**ck["model_args"]).to(device)
    g.load_state_dict(ck["G"])
    g.eval()
    return g, ck
