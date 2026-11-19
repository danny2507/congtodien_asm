"""Adapt the wheel recognizer to real full-frame meter photos.

Real training samples are Quanhui *train-split* crops taken at reading-guided
pseudo-boxes, labelled by filename. Each batch mixes them with the original
glyph/synthetic mixture to limit forgetting. Box jitter simulates localizer
error; capture degradations are applied after cropping. Model selection uses
the val split read at localizer-predicted boxes. The test split is never read.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from meterread.datasets.quanhui_full import RAW, read_image
from meterread.datasets.recognition import RecognitionMixture
from meterread.degrade.pipeline import degrade
from meterread.localization.detector import decode, load_localizer
from meterread.localization.geometry import box_corners, crop_quad, HR_HW
from meterread.models.recognizer import load_recognizer
from meterread.paths import PROJECT_ROOT


def jitter(box, rng, strength=1.0):
    cx, cy, h, pitch, angle = box
    return (cx + rng.normal(0, 0.12 * strength) * pitch, cy + rng.normal(0, 0.08 * strength) * h,
            h * np.exp(rng.normal(0, 0.08 * strength)), pitch * np.exp(rng.normal(0, 0.05 * strength)),
            angle + rng.normal(0, 0.03 * strength))


class RealCrops(Dataset):
    """Returns (hr 3x48x192 float, labels (6,) with -100 for unscored slots)."""

    def __init__(self, rows, augment, seed=0):
        self.rows, self.augment, self.seed, self.epoch = rows, augment, seed, 0
        self.images = [read_image(RAW / r['name']) for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        n = len(r['label'])
        box = r['box']
        rng = np.random.default_rng((self.seed, self.epoch, i))
        if self.augment:
            box = jitter(box, rng)
        lr = crop_quad(self.images[i], box_corners(box, n), n)
        if self.augment and rng.random() < 0.7:
            level = int(rng.integers(1, 4))
            lr = degrade(lr, level, rng, only=['defocus', 'motion_blur', 'cheap_phone', 'low_light'])[0][0]
        x = torch.from_numpy(np.ascontiguousarray(lr)).permute(2, 0, 1).float().div(255)
        hr = F.interpolate(x[None], size=HR_HW, mode='bicubic', align_corners=False)[0].clamp(0, 1)
        labels = torch.full((6,), -100, dtype=torch.long)
        labels[:n] = torch.tensor([int(c) for c in r['label']])
        return hr, labels


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    exact, digits, total = 0, 0, 0
    for hr, labels in loader:
        pred = model(hr.to(device)).argmax(-1).cpu()
        mask = labels >= 0
        ok = (pred == labels) | ~mask
        exact += int(ok.all(1).sum())
        digits += int(((pred == labels) & mask).sum())
        total += int(mask.sum())
    return {'exact': exact / len(loader.dataset), 'digit_accuracy': digits / total}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--initial', default='runs/extended_recognizer_v2/recognizer.pt')
    p.add_argument('--pseudo', default='runs/localization/pseudo_boxes.json')
    p.add_argument('--localizer', default='runs/localization/localizer.pt')
    p.add_argument('--glyph-manifest', default='data/processed/extra_dbortnik/manifest.csv')
    p.add_argument('--output', type=Path, default=Path('runs/real_recognizer'))
    p.add_argument('--min-mean-logp', type=float, default=math.log(0.3))
    p.add_argument('--epochs', type=int, default=30)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--seed', type=int, default=11)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, initial = load_recognizer(PROJECT_ROOT / args.initial, device)
    rows = json.loads((PROJECT_ROOT / args.pseudo).read_text(encoding='utf-8'))['records']
    train_rows = [r for r in rows if r['split'] == 'train' and r['mean_logp'] >= args.min_mean_logp]
    # Val is read at *localizer* boxes: val pseudo-boxes were chosen with the
    # initial recognizer and the label, which would bias selection towards it.
    localizer = load_localizer(PROJECT_ROOT / args.localizer, device)
    val_rows = []
    for r in rows:
        if r['split'] != 'val':
            continue
        x = torch.from_numpy(read_image(RAW / r['name'])).permute(2, 0, 1).float().div(255)[None].to(device)
        with torch.no_grad():
            box, _ = decode(localizer(x))
        val_rows.append({**r, 'box': box[0].cpu().tolist()})
    real_train, real_val = RealCrops(train_rows, True, args.seed), RealCrops(val_rows, False)
    glyphs = RecognitionMixture([PROJECT_ROOT / args.glyph_manifest], 'train', 2048, args.seed, HR_HW)
    real_loader = DataLoader(real_train, batch_size=args.batch_size // 2, shuffle=True, drop_last=True,
                             generator=torch.Generator().manual_seed(args.seed))
    glyph_loader = DataLoader(glyphs, batch_size=args.batch_size // 2, shuffle=True,
                              generator=torch.Generator().manual_seed(args.seed + 1))
    val_loader = DataLoader(real_val, batch_size=64)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)
    out = PROJECT_ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    start_metrics = evaluate(model, val_loader, device)
    print(json.dumps({'kept_train': len(train_rows), 'val': len(val_rows), 'initial_val': start_metrics}), flush=True)
    best, log = -1.0, [{'epoch': 0, 'val': start_metrics}]
    for epoch in range(args.epochs):
        model.train()
        real_train.epoch, glyphs.epoch = epoch, epoch
        started, loss_sum, steps = time.time(), 0.0, 0
        glyph_iter = iter(glyph_loader)
        for hr, labels in real_loader:
            try:
                _, g_degraded, g_labels = next(glyph_iter)
            except StopIteration:
                glyph_iter = iter(glyph_loader)
                _, g_degraded, g_labels = next(glyph_iter)
            x = torch.cat([hr, g_degraded]).to(device)
            y = torch.cat([labels, g_labels]).to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            loss_sum, steps = loss_sum + float(loss), steps + 1
        sched.step()
        metrics = evaluate(model, val_loader, device)
        event = {'epoch': epoch + 1, 'train_loss': loss_sum / max(steps, 1), 'val': metrics,
                 'seconds': round(time.time() - started, 1)}
        log.append(event)
        print(json.dumps(event), flush=True)
        if metrics['exact'] > best:
            best = metrics['exact']
            torch.save({'model_args': initial['model_args'], 'state_dict': model.state_dict(),
                        'config': initial.get('config', {}), 'epoch': epoch + 1, 'val': metrics,
                        'initial': args.initial, 'pseudo': args.pseudo}, out / 'recognizer.pt')
    (out / 'training_log.json').write_text(json.dumps(log, indent=1), encoding='utf-8')
    print(json.dumps({'best_val_exact': best}))


if __name__ == '__main__':
    main()
