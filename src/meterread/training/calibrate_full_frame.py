"""Temperature calibration of the full-frame reader on the Quanhui val split.

Val images are localized by the StripLocalizer (no label), cropped, and read;
T minimizes the per-digit negative log-likelihood. Multi-frame inputs sum
logits in MeterReader, so T_k = k * T (mean-logit fusion) is stored for
k = 1..8. No real multi-frame captures exist to calibrate T_k separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from meterread.datasets.quanhui_full import load_records, read_image
from meterread.localization.detector import decode, load_localizer
from meterread.localization.geometry import box_corners, crop_quad, HR_HW
from meterread.models.recognizer import load_recognizer
from meterread.paths import PROJECT_ROOT


@torch.no_grad()
def collect_logits(localizer, recognizer, records, device):
    logits, labels = [], []
    for r in records:
        image = read_image(r['path'])
        n = len(r['label'])
        x = torch.from_numpy(image).permute(2, 0, 1).float().div(255)[None].to(device)
        box, _ = decode(localizer(x))
        lr = crop_quad(image, box_corners(box[0].cpu().numpy(), n), n)
        t = torch.from_numpy(lr).permute(2, 0, 1).float().div(255)[None].to(device)
        hr = F.interpolate(t, size=HR_HW, mode='bicubic', align_corners=False).clamp(0, 1)
        logits.append(recognizer(hr)[0, :n].float().cpu())
        labels.append(torch.tensor([int(c) for c in r['label']]))
    return torch.cat(logits), torch.cat(labels)


def fit_temperature(logits, labels, grid=np.linspace(0.3, 5.0, 471)):
    nll = [float(F.cross_entropy(logits / t, labels)) for t in grid]
    best = int(np.argmin(nll))
    return float(grid[best]), nll[best], float(F.cross_entropy(logits, labels))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--localizer', default='runs/localization_r2/localizer.pt')
    p.add_argument('--recognizer', default='runs/real_recognizer_r2/recognizer.pt')
    p.add_argument('--output', default=None, help='Default: calibration.json next to the recognizer')
    args = p.parse_args(argv)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    localizer = load_localizer(PROJECT_ROOT / args.localizer, device)
    recognizer = load_recognizer(PROJECT_ROOT / args.recognizer, device)[0].eval()
    val = [r for r in load_records() if r['split'] == 'val']
    logits, labels = collect_logits(localizer, recognizer, val, device)
    t, nll, nll_raw = fit_temperature(logits, labels)
    out = Path(args.output) if args.output else (PROJECT_ROOT / args.recognizer).parent / 'calibration.json'
    result = {'temperature_1_frame': t, 'temperature': {str(k): k * t for k in range(1, 9)},
              'val_images': len(val), 'val_digit_nll': nll, 'val_digit_nll_uncalibrated': nll_raw,
              'localizer': args.localizer, 'recognizer': args.recognizer,
              'note': 'T_k = k * T: mean-logit fusion; multi-frame T not separately calibrated'}
    out.write_text(json.dumps(result, indent=1), encoding='utf-8')
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
