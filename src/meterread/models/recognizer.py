"""Fixed-length wheel recognizer (CRNN-style): strip -> P(digit) per wheel.

Odometer registers have a fixed number of wheels, so instead of CTC we pool the
column features into `n_digits` slots and classify each slot into 0-9. This
gives P(chữ số | ảnh) per wheel directly, which fusion needs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(cin, cout, k=3, s=1):
    return nn.Sequential(nn.Conv2d(cin, cout, k, s, k // 2, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class WheelRecognizer(nn.Module):
    def __init__(self, n_digits: int = 6, in_ch: int = 3, width: int = 64, hidden: int = 128):
        super().__init__()
        w = width
        self.n_digits = n_digits
        self.backbone = nn.Sequential(
            conv_bn(in_ch, w), nn.MaxPool2d(2),            # H/2
            conv_bn(w, 2 * w), nn.MaxPool2d(2),            # H/4
            conv_bn(2 * w, 4 * w), conv_bn(4 * w, 4 * w), nn.MaxPool2d((2, 1)),  # H/8
            conv_bn(4 * w, 8 * w), conv_bn(8 * w, 8 * w), nn.MaxPool2d((2, 1)),  # H/16
            nn.Dropout2d(0.1),
        )
        self.rnn = nn.LSTM(8 * w, hidden, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.head = nn.Linear(2 * hidden, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, 3, H, W) in [0, 1]. Returns logits (B, n_digits, 10)."""
        f = self.backbone((x - 0.5) / 0.5)
        f = f.mean(2).transpose(1, 2)  # (B, W', C)
        f, _ = self.rnn(f)
        f = F.adaptive_avg_pool1d(f.transpose(1, 2), self.n_digits).transpose(1, 2)
        return self.head(f)


def load_recognizer(path, device="cpu") -> tuple[WheelRecognizer, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = WheelRecognizer(**ck["model_args"]).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck
