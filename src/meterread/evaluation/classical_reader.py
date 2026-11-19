"""Classical (HOG / template) digit recognition versus the deep recognizer.

Both read the same quadrilaterals: StripLocalizer boxes on the test split and
manual boxes on the 22 audited images, so only the recognition stage differs.

Training data: Quanhui train-split strips at round-2 pseudo-boxes (filename
labels) plus dbortnik train glyphs - the same real data the adapted deep
recognizer saw. Hyperparameters are chosen on the val split read at localizer
boxes; the test split is used once for the final table.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from meterread.classical.digits import TemplateClassifier, glyph_digit, hog_features, strip_digits
from meterread.datasets.quanhui_full import RAW, load_records, read_image
from meterread.localization.detector import decode, load_localizer
from meterread.localization.geometry import box_corners
from meterread.paths import PROJECT_ROOT


def real_digits(rows, quads, segment, polarity='median'):
    digits, labels, owners = [], [], []
    for i, r in enumerate(rows):
        image = read_image(RAW / r['name'])
        for d, c in zip(strip_digits(image, quads[i], len(r['label']), segment, polarity), r['label']):
            digits.append(d)
            labels.append(int(c))
            owners.append(i)
    return np.array(digits), np.array(labels), np.array(owners)


def glyph_digits(segment, split='train'):
    meta = json.loads((PROJECT_ROOT / 'data/metadata/extra_dbortnik_glyphs.json').read_text(encoding='utf-8'))
    archive = zipfile.ZipFile(PROJECT_ROOT / 'data/raw/extra_bortnik/digitsDataset.zip')
    digits, labels = [], []
    for g in meta['glyphs']:
        if g['split'] != split:
            continue
        with Image.open(io.BytesIO(archive.read(g['member']))) as im:
            digits.append(glyph_digit(np.asarray(im.convert('L')), segment))
        labels.append(int(g['digit']))
    return np.array(digits), np.array(labels)


@torch.no_grad()
def localizer_quads(records, path, device):
    model = load_localizer(PROJECT_ROOT / path, device)
    quads = []
    for r in records:
        x = torch.from_numpy(read_image(r['path'])).permute(2, 0, 1).float().div(255)[None].to(device)
        box, _ = decode(model(x))
        quads.append(box_corners(box[0].cpu().numpy(), len(r['label'])))
    return quads


def sequence_metrics(pred, labels, owners, rows):
    correct = pred == labels
    exact = np.array([correct[owners == i].all() for i in range(len(rows))])
    return {'n': len(rows), 'exact': float(exact.mean()), 'digit_accuracy': float(correct.mean())}


def build(kind, param):
    if kind == 'template':
        return TemplateClassifier()
    if kind == 'knn':
        return KNeighborsClassifier(n_neighbors=param)
    return LinearSVC(C=param, max_iter=5000)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pseudo', default='runs/localization_r2/pseudo_boxes.json')
    p.add_argument('--localizer', default='runs/localization_r2/localizer.pt')
    p.add_argument('--deep-evaluation', default='runs/localization_r2/evaluation.json')
    p.add_argument('--output', type=Path, default=Path('runs/classical/evaluation.json'))
    p.add_argument('--min-mean-logp', type=float, default=math.log(0.5))
    args = p.parse_args(argv)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    started = time.time()
    pseudo = json.loads((PROJECT_ROOT / args.pseudo).read_text(encoding='utf-8'))['records']
    train_rows = [r for r in pseudo if r['split'] == 'train' and r['mean_logp'] >= args.min_mean_logp]
    records = load_records()
    val_rows = [r for r in records if r['split'] == 'val']
    test_rows = [r for r in records if r['split'] == 'test']
    audited = [r for r in test_rows if r['bbox_xyxy'] is not None]
    val_quads = localizer_quads(val_rows, args.localizer, device)
    test_quads = localizer_quads(test_rows, args.localizer, device)
    manual_quads = [np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
                    for x0, y0, x1, y1 in (r['bbox_xyxy'] for r in audited)]
    train_quads = [box_corners(r['box'], len(r['label'])) for r in train_rows]

    grid = [('template', None), ('knn', 1), ('knn', 5), ('knn', 9), ('svm', 0.01), ('svm', 0.1), ('svm', 1.0)]
    results = {}
    variants = [('cc_hypothesis', True, 'hypothesis'), ('cc_median', True, 'median'), ('whole_slot', False, 'median')]
    for tag, segment, polarity in variants:
        rd, rl, _ = real_digits(train_rows, train_quads, segment, polarity)
        gd, gl = glyph_digits(segment)
        sets = {'real': (rd, rl), 'real+glyph': (np.concatenate([rd, gd]), np.concatenate([rl, gl]))}
        vd, vl, vo = real_digits(val_rows, val_quads, segment, polarity)
        td, tl, to = real_digits(test_rows, test_quads, segment, polarity)
        md, ml, mo = real_digits(audited, manual_quads, segment, polarity)
        for data_name, (xd, xl) in sets.items():
            hog_train = np.stack([hog_features(d) for d in xd])
            scaler = StandardScaler().fit(hog_train)
            feats = {'val': scaler.transform(np.stack([hog_features(d) for d in vd])),
                     'test': scaler.transform(np.stack([hog_features(d) for d in td])),
                     'manual': scaler.transform(np.stack([hog_features(d) for d in md]))}
            for kind, param in grid:
                model = build(kind, param)
                if kind == 'template':                     # templates use pixels, not HOG
                    model.fit(xd, xl)
                    pv, pt, pm = model.predict(vd), model.predict(td), model.predict(md)
                else:
                    model.fit(scaler.transform(hog_train), xl)
                    pv, pt, pm = (model.predict(feats[k]) for k in ('val', 'test', 'manual'))
                name = f'{tag}/{data_name}/{kind}' + ('' if param is None else f'_{param}')
                results[name] = {'val': sequence_metrics(pv, vl, vo, val_rows),
                                 'test': sequence_metrics(pt, tl, to, test_rows),
                                 'audited_manual': sequence_metrics(pm, ml, mo, audited),
                                 'train_digits': int(len(xl))}
                print(name, json.dumps({k: round(v['exact'], 3) for k, v in results[name].items()
                                        if isinstance(v, dict)}), flush=True)
    best = max(results, key=lambda k: (results[k]['val']['exact'], results[k]['val']['digit_accuracy']))
    deep = json.loads((PROJECT_ROOT / args.deep_evaluation).read_text(encoding='utf-8'))['summary']
    summary = {'selected_by_val': best, 'selected': results[best],
               'deep_reference': {'test_localizer': deep['real/localizer']['all'],
                                  'audited_manual': deep['real/manual']['audited']},
               'seconds': round(time.time() - started, 1)}
    out = PROJECT_ROOT / args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'summary': summary, 'results': results}, indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
