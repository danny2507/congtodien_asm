"""Figures for the full-frame localization experiment (reads evaluation.json)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from meterread.datasets.quanhui_full import RAW, read_image
from meterread.localization.geometry import crop_quad
from meterread.paths import PROJECT_ROOT

COLORS = {'prior': (160, 160, 160), 'classical': (255, 160, 0), 'localizer': (0, 230, 0), 'manual': (255, 0, 0)}


def tile(row, methods, rec_name, width=320):
    image = read_image(RAW / row['name'])
    vis = image.copy()
    for m in methods:
        if m in row['quads']:
            cv2.polylines(vis, [np.asarray(row['quads'][m], np.int32)], True, COLORS[m], 2 if m == 'localizer' else 1)
    n = len(row['label'])
    strip = crop_quad(image, np.asarray(row['quads']['localizer'], np.float32), n)
    strip = cv2.resize(strip, (width, 80), interpolation=cv2.INTER_CUBIC)
    pred = row[f'{rec_name}/localizer']['pred']
    ok = pred == row['label']
    bar = np.full((22, width, 3), 255, np.uint8)
    cv2.putText(bar, f'GT {row["label"]}  pred {pred}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 140, 0) if ok else (200, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([cv2.resize(vis, (width, 240)), strip, bar])


def grid(tiles, cols=4):
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', default='runs/localization/evaluation.json')
    p.add_argument('--recognizer', default='real')
    p.add_argument('--output', type=Path, default=Path('artifacts/report/localization'))
    p.add_argument('--seed', type=int, default=3)
    args = p.parse_args(argv)
    data = json.loads((PROJECT_ROOT / args.evaluation).read_text(encoding='utf-8'))
    rows = data['rows']
    out = PROJECT_ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    key = f'{args.recognizer}/localizer'
    correct = [r for r in rows if r[key]['pred'] == r['label']]
    wrong = [r for r in rows if r[key]['pred'] != r['label']]
    picks = {'examples_correct': [correct[i] for i in rng.choice(len(correct), min(8, len(correct)), replace=False)],
             'examples_wrong': [wrong[i] for i in rng.choice(len(wrong), min(8, len(wrong)), replace=False)],
             'audited_comparison': [r for r in rows if r['audited']][:8]}
    for name, chosen in picks.items():
        methods = ['prior', 'classical', 'localizer', 'manual'] if name == 'audited_comparison' else ['localizer']
        Image.fromarray(grid([tile(r, methods, args.recognizer) for r in chosen])).save(out / f'{name}.png')
    (out / 'provenance.json').write_text(json.dumps({'evaluation': args.evaluation, 'seed': args.seed,
        'files': {k: [r['name'] for r in v] for k, v in picks.items()}}, indent=1), encoding='utf-8')
    print('Wrote', out)


if __name__ == '__main__':
    main()
