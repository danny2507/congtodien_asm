"""Stage-by-stage figure of the classical digit pipeline on test strips."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from meterread.classical.digits import enhance, normalize_polarity, segment_digit, split_slots, warp_strip
from meterread.datasets.quanhui_full import RAW, read_image
from meterread.paths import PROJECT_ROOT

WIDTH = 300


def _row(img, label):
    img = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    img = cv2.resize(img, (WIDTH, round(img.shape[0] * WIDTH / img.shape[1])), interpolation=cv2.INTER_NEAREST)
    tag = np.full((img.shape[0], 92, 3), 255, np.uint8)
    cv2.putText(tag, label, (3, img.shape[0] // 2 + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
    return np.hstack([tag, img])


def stages(name, quad, n):
    image = read_image(RAW / name)
    gray = warp_strip(image, quad, n)
    clahe = enhance(gray)
    polar = normalize_polarity(clahe, n)
    binaries, digits = [], []
    for slot in split_slots(polar, n):
        digit, _, binary, box = segment_digit(slot, debug=True)
        vis = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        if box is not None:
            cv2.rectangle(vis, box[:2], (box[2] - 1, box[3] - 1), (0, 200, 0), 1)
        binaries.append(vis)
        digits.append(cv2.resize(digit, (binary.shape[1], binary.shape[0]), interpolation=cv2.INTER_NEAREST))
    return [_row(gray, '1 homography'), _row(clahe, '2 CLAHE'), _row(polar, '3 polarity'),
            _row(np.hstack(binaries), '4 Otsu+CC'), _row(np.hstack(digits), '5 digit 32x20')]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evaluation', default='runs/localization_r2/evaluation.json')
    p.add_argument('--output', type=Path, default=Path('artifacts/report/classical/pipeline_stages.png'))
    p.add_argument('--count', type=int, default=3)
    p.add_argument('--seed', type=int, default=5)
    args = p.parse_args(argv)
    rows = json.loads((PROJECT_ROOT / args.evaluation).read_text(encoding='utf-8'))['rows']
    rng = np.random.default_rng(args.seed)
    picks = [rows[i] for i in rng.choice(len(rows), args.count, replace=False)]
    blocks = []
    for r in picks:
        lines = stages(r['name'], np.asarray(r['quads']['localizer'], np.float32), len(r['label']))
        title = np.full((18, lines[0].shape[1], 3), 255, np.uint8)
        cv2.putText(title, f'{r["name"]}  GT {r["label"]}', (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 160), 1)
        blocks.append(np.vstack([title] + lines + [np.full((8, lines[0].shape[1], 3), 255, np.uint8)]))
    out = PROJECT_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.vstack(blocks)).save(out)
    (out.parent / 'provenance.json').write_text(json.dumps({'evaluation': args.evaluation, 'seed': args.seed,
                                                            'files': [r['name'] for r in picks]}, indent=1))
    print('Wrote', out)


if __name__ == '__main__':
    main()
