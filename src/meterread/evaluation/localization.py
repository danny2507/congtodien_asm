"""End-to-end reading from full Quanhui frames: localization -> rectification -> OCR.

Every localization method yields a quadrilateral; one shared homography crop
and the same recognizer read it, so methods differ only in localization.

Methods
  prior      median train pseudo-box (no per-image localization)
  classical  MSER glyph grouping + line fitting (meterread.localization.classical)
  localizer  learned strip localizer trained on reading-guided pseudo-boxes
  manual     manual box (22 audited test images only; reference)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from meterread.datasets.quanhui_full import load_records, read_image
from meterread.localization.classical import localize as classical_localize
from meterread.localization.detector import decode, load_localizer
from meterread.localization.geometry import box_corners, crop_quad, HR_HW
from meterread.models.recognizer import load_recognizer
from meterread.paths import PROJECT_ROOT


def quad_iou_axis(quad, xyxy):
    a = [quad[:, 0].min(), quad[:, 1].min(), quad[:, 0].max(), quad[:, 1].max()]
    ix = max(0.0, min(a[2], xyxy[2]) - max(a[0], xyxy[0]))
    iy = max(0.0, min(a[3], xyxy[3]) - max(a[1], xyxy[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (xyxy[2] - xyxy[0]) * (xyxy[3] - xyxy[1]) - inter
    return inter / union if union > 0 else 0.0


@torch.no_grad()
def read(recognizer, lr_images, n_digits, device):
    x = torch.from_numpy(np.stack(lr_images)).permute(0, 3, 1, 2).float().div(255).to(device)
    hr = torch.nn.functional.interpolate(x, size=HR_HW, mode='bicubic', align_corners=False).clamp(0, 1)
    probs = recognizer(hr)[:, :n_digits].float().softmax(-1).cpu().numpy()
    return probs


def prior_box(pseudo_rows):
    train = np.array([r['box'] for r in pseudo_rows if r['split'] == 'train'])
    cx, cy, h = np.median(train[:, 0]), np.median(train[:, 1]), np.median(train[:, 2])
    ratio = np.median(train[:, 3] / train[:, 2])
    return lambda n: box_corners((cx, cy, h, ratio * h, 0.0), n)


def summarize(rows, key):
    if not rows:
        return {}
    exact = np.array([r[key]['pred'] == r['label'] for r in rows])
    digit = np.concatenate([[p == t for p, t in zip(r[key]['pred'], r['label'])] for r in rows])
    return {'n': len(rows), 'exact': float(exact.mean()), 'digit_accuracy': float(digit.mean()),
            'exact_correct': int(exact.sum())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--recognizer', action='append', default=None,
                   help='name=path; repeatable. Default: synthetic recognizer')
    p.add_argument('--localizer', default='runs/localization/localizer.pt')
    p.add_argument('--pseudo', default='runs/localization/pseudo_boxes.json')
    p.add_argument('--split', default='test')
    p.add_argument('--output', type=Path, default=Path('runs/localization/evaluation.json'))
    args = p.parse_args(argv)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    specs = args.recognizer or ['synthetic=runs/extended_recognizer_v2/recognizer.pt']
    recognizers = {}
    for spec in specs:
        name, path = spec.split('=', 1)
        recognizers[name] = load_recognizer(PROJECT_ROOT / path, device)[0].eval()
    localizer = load_localizer(PROJECT_ROOT / args.localizer, device)
    pseudo = json.loads((PROJECT_ROOT / args.pseudo).read_text(encoding='utf-8'))['records']
    prior = prior_box(pseudo)
    records = [r for r in load_records() if r['split'] == args.split]
    rows = []
    for r in records:
        image = read_image(r['path'])
        n = len(r['label'])
        x = torch.from_numpy(image).permute(2, 0, 1).float().div(255)[None].to(device)
        with torch.no_grad():
            box, conf = decode(localizer(x))
        quads = {'prior': prior(n), 'classical': classical_localize(image, n).quad,
                 'localizer': box_corners(box[0].cpu().numpy(), n)}
        if r['bbox_xyxy'] is not None:
            x0, y0, x1, y1 = r['bbox_xyxy']
            quads['manual'] = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        row = {'name': r['name'], 'label': r['label'], 'audited': r['bbox_xyxy'] is not None,
               'localizer_conf': float(conf[0]), 'quads': {k: v.round(2).tolist() for k, v in quads.items()}}
        names = list(quads)
        lr = [crop_quad(image, quads[k], n) for k in names]
        for rec_name, rec in recognizers.items():
            probs = read(rec, lr, n, device)
            for k, pr in zip(names, probs):
                row[f'{rec_name}/{k}'] = {'pred': ''.join(map(str, pr.argmax(-1))),
                                          'conf': float(np.prod(pr.max(-1)))}
        if r['bbox_xyxy'] is not None:
            row['iou_manual'] = {k: quad_iou_axis(np.asarray(q), r['bbox_xyxy']) for k, q in quads.items()}
        rows.append(row)
    summary = {}
    audited = [r for r in rows if r['audited']]
    for rec_name in recognizers:
        for k in ('prior', 'classical', 'localizer'):
            summary[f'{rec_name}/{k}'] = {'all': summarize(rows, f'{rec_name}/{k}'),
                                          'audited': summarize(audited, f'{rec_name}/{k}'),
                                          '5_digit': summarize([r for r in rows if len(r['label']) == 5], f'{rec_name}/{k}'),
                                          '6_digit': summarize([r for r in rows if len(r['label']) == 6], f'{rec_name}/{k}')}
        summary[f'{rec_name}/manual'] = {'audited': summarize(audited, f'{rec_name}/manual')}
    ious = {k: [r['iou_manual'][k] for r in audited] for k in ('prior', 'classical', 'localizer')}
    summary['iou_manual'] = {k: {'mean': float(np.mean(v)), 'iou>=0.5': float(np.mean(np.array(v) >= .5)),
                                 'iou>=0.7': float(np.mean(np.array(v) >= .7))} for k, v in ious.items()}
    out = PROJECT_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summary, 'recognizers': specs, 'localizer': args.localizer,
                               'split': args.split, 'rows': rows}, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
