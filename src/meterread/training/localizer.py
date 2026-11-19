"""Train the strip localizer on reading-guided pseudo-boxes (train split only).

Model selection uses the val split pseudo-boxes; the test split is never read.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from meterread.datasets.quanhui_full import RAW, read_image
from meterread.localization.detector import StripLocalizer, decode, encode_targets, loss_fn, STRIDE
from meterread.localization.geometry import box_corners
from meterread.paths import PROJECT_ROOT


def corner_error(pred, target, n_digits):
    """Mean corner distance in pixels between two strip boxes."""
    return float(np.linalg.norm(box_corners(pred, n_digits) - box_corners(target, n_digits), axis=1).mean())


def photometric(img, rng):
    """Capture degradations at full-frame scale (float [0, 1] HWC)."""
    if rng.random() < 0.8:
        gamma = rng.uniform(0.6, 1.6)
        img = np.clip(img, 0, 1) ** gamma * rng.uniform(0.6, 1.3) + rng.uniform(-0.08, 0.08)
    if rng.random() < 0.3:
        img = img * (1 + rng.uniform(-0.15, 0.15, 3))
    r = rng.random()
    if r < 0.25:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.0))
    elif r < 0.45:
        L = int(rng.integers(3, 9))
        k = np.zeros((L, L), np.float32)
        k[L // 2] = 1
        k = cv2.warpAffine(k, cv2.getRotationMatrix2D((L / 2 - .5, L / 2 - .5), rng.uniform(0, 180), 1), (L, L))
        img = cv2.filter2D(img, -1, k / max(k.sum(), 1e-6))
    if rng.random() < 0.4:
        img = img + rng.normal(0, rng.uniform(0.01, 0.05), img.shape)
    img = np.clip(img, 0, 1).astype(np.float32)
    if rng.random() < 0.4:
        ok, buf = cv2.imencode('.jpg', (img[..., ::-1] * 255).astype(np.uint8),
                               [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(15, 90))])
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32) / 255
    return img


def geometric(img, box, rng, max_rot=8.0):
    """Random similarity transform applied to image and strip box together."""
    h, w = img.shape[:2]
    scale = rng.uniform(0.8, 1.25)
    rot = rng.uniform(-max_rot, max_rot)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rot, scale)
    M[:, 2] += rng.uniform(-0.12, 0.12, 2) * [w, h]
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    cx, cy, bh, pitch, angle = box
    ncx, ncy = M @ np.array([cx, cy, 1.0])
    # OpenCV positive angle is counter-clockwise in image coordinates (y down).
    return out, np.array([ncx, ncy, bh * scale, pitch * scale, angle - math.radians(rot)], dtype=np.float32)


class PseudoBoxDataset(Dataset):
    def __init__(self, rows, augment, seed=0):
        self.rows, self.augment, self.seed = rows, augment, seed
        self.images = [read_image(RAW / r['name']).astype(np.float32) / 255 for r in rows]
        self.epoch = 0

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        img, box = self.images[i], np.asarray(self.rows[i]['box'], dtype=np.float32)
        if self.augment:
            rng = np.random.default_rng((self.seed, self.epoch, i))
            img, box = geometric(img, box, rng)
            img = photometric(img, rng)
        H, W = img.shape[:2]
        heat, index, reg = encode_targets(box, (H // STRIDE, W // STRIDE))
        return (torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), torch.from_numpy(heat),
                torch.from_numpy(index), torch.from_numpy(reg), torch.from_numpy(box), len(self.rows[i]['label']))


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    errors = []
    for x, _, _, _, box, n in loader:
        pred, _ = decode(model(x.to(device)))
        for p, t, k in zip(pred.cpu().numpy(), box.numpy(), n.tolist()):
            errors.append(corner_error(p, t, k))
    return {'corner_error_px': float(np.mean(errors)), 'within_8px': float(np.mean(np.array(errors) < 8))}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pseudo', type=Path, default=Path('runs/localization/pseudo_boxes.json'))
    p.add_argument('--output', type=Path, default=Path('runs/localization'))
    p.add_argument('--min-mean-logp', type=float, default=math.log(0.3),
                   help='Keep pseudo-boxes whose mean per-digit label probability is high enough')
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=5e-4)
    p.add_argument('--seed', type=int, default=7)
    args = p.parse_args(argv)
    torch.manual_seed(args.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    rows = json.loads((PROJECT_ROOT / args.pseudo).read_text(encoding='utf-8'))['records']
    keep = [r for r in rows if r['mean_logp'] >= args.min_mean_logp]
    train = [r for r in keep if r['split'] == 'train']
    val = [r for r in keep if r['split'] == 'val']
    print(json.dumps({'pseudo_total': len(rows), 'kept_train': len(train), 'kept_val': len(val)}), flush=True)
    train_ds, val_ds = PseudoBoxDataset(train, True, args.seed), PseudoBoxDataset(val, False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)
    model = StripLocalizer(pretrained=True).to(device)
    backbone = [p for n, p in model.named_parameters() if n.startswith(('stem', 'layer'))]
    heads = [p for n, p in model.named_parameters() if not n.startswith(('stem', 'layer'))]
    opt = torch.optim.AdamW([{'params': backbone, 'lr': args.lr * 0.3}, {'params': heads, 'lr': args.lr}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr * 0.3, args.lr],
                                                total_steps=args.epochs * len(train_loader), pct_start=0.1)
    out = PROJECT_ROOT / args.output
    out.mkdir(parents=True, exist_ok=True)
    best, log = math.inf, []
    for epoch in range(args.epochs):
        model.train()
        train_ds.epoch = epoch
        started, total = time.time(), 0.0
        for x, heat, index, reg, _, _ in train_loader:
            o = model(x.to(device))
            loss, parts = loss_fn(o, heat.to(device), index.to(device), reg.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss) * len(x)
        metrics = evaluate(model, val_loader, device)
        event = {'epoch': epoch + 1, 'train_loss': total / len(train_ds), 'val': metrics,
                 'seconds': round(time.time() - started, 1)}
        log.append(event)
        print(json.dumps(event), flush=True)
        if metrics['corner_error_px'] < best:
            best = metrics['corner_error_px']
            torch.save({'state_dict': model.state_dict(), 'epoch': epoch + 1, 'val': metrics,
                        'args': {k: str(v) for k, v in vars(args).items()}}, out / 'localizer.pt')
    (out / 'localizer_log.json').write_text(json.dumps(log, indent=1), encoding='utf-8')
    print(json.dumps({'best_val_corner_error_px': best}))


if __name__ == '__main__':
    main()
