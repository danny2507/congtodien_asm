"""Generate reading-guided pseudo-boxes for Quanhui full frames.

Train/val images get pseudo-boxes for localizer training. The 22 audited test
images are also searched, only to measure pseudo-box quality against their
manual boxes; no other test image is touched and test boxes never train.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from meterread.datasets.quanhui_full import load_records, read_image
from meterread.models.recognizer import load_recognizer
from meterread.paths import PROJECT_ROOT
from .geometry import box_iou_axis
from .weak import SearchConfig, search


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recognizer', default='runs/extended_recognizer_v2/recognizer.pt')
    p.add_argument('--output', type=Path, default=Path('runs/localization/pseudo_boxes.json'))
    p.add_argument('--limit', type=int, default=0)
    args = p.parse_args(argv)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    recognizer, _ = load_recognizer(PROJECT_ROOT / args.recognizer, device)
    recognizer.eval()
    records = [r for r in load_records() if r['split'] in ('train', 'val') or r['bbox_xyxy'] is not None]
    if args.limit:
        records = records[:args.limit]
    out, started = [], time.time()
    for i, r in enumerate(records):
        image = read_image(r['path'])
        box, mean_logp = search(recognizer, image, r['label'], SearchConfig(), device)
        row = {'name': r['name'], 'label': r['label'], 'split': r['split'],
               'box': [round(float(v), 3) for v in box], 'mean_logp': round(mean_logp, 4)}
        if r['bbox_xyxy'] is not None:
            row['iou_manual'] = round(box_iou_axis(box, len(r['label']), r['bbox_xyxy']), 4)
        out.append(row)
        if (i + 1) % 50 == 0:
            print(f'{i + 1}/{len(records)} {time.time() - started:.0f}s', flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'recognizer': args.recognizer, 'records': out}, indent=1), encoding='utf-8')
    audited = [r['iou_manual'] for r in out if 'iou_manual' in r]
    if audited:
        a = np.array(audited)
        print(json.dumps({'audited': len(a), 'mean_iou': float(a.mean()), 'iou>=0.5': float((a >= .5).mean()),
                          'iou>=0.7': float((a >= .7).mean())}))


if __name__ == '__main__':
    main()
