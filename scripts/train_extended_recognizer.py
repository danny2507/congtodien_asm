"""Fine-tune the six-wheel OCR backbone on rendered and real-glyph compositions."""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

from meterread.data import SyntheticMeterDataset
from meterread.degrade.pipeline import degrade
from meterread.models.recognizer import load_recognizer
from meterread.train import choose_device, seed_everything, check_finite


class RecognitionMixture(Dataset):
    def __init__(self, manifests, split, synthetic_size, seed, image_hw=(48, 192)):
        self.split, self.seed, self.epoch = split, seed, 0
        self.image_hw = tuple(image_hw)
        self.synthetic = SyntheticMeterDataset(synthetic_size, seed=seed, split=split,
            image_hw=image_hw, n_int=5, n_dec=1, levels=[0], cache=True)
        self.records = []
        for manifest in manifests:
            with Path(manifest).open(encoding='utf-8-sig', newline='') as stream:
                for row in csv.DictReader(stream):
                    if row['split'] != split:
                        continue
                    label = row.get('label', row.get('text', ''))
                    if len(label) != 6 or not label.isascii() or not label.isdigit():
                        raise ValueError(f'Expected explicit six-digit composition label: {label!r}')
                    self.records.append(row)
        self.cache = {}

    def __len__(self):
        return len(self.synthetic) + len(self.records)

    def clean_sample(self, index):
        if index < len(self.synthetic):
            sample = self.synthetic.sample(index, level=0)
            return sample['clean'], sample['digits']
        j = index - len(self.synthetic)
        if j not in self.cache:
            row = self.records[j]
            with Image.open(row['image']) as image:
                clean = np.asarray(image.convert('RGB').resize(self.image_hw[::-1])).copy()
            self.cache[j] = clean
        label = self.records[j].get('label', self.records[j].get('text'))
        return self.cache[j], np.array([int(c) for c in label], dtype=np.int64)

    def __getitem__(self, index):
        clean, labels = self.clean_sample(index)
        offset = 0 if self.split == 'train' else 1_000_000_007
        rng = np.random.default_rng(self.seed + offset + index * 104729 + self.epoch * 10000019)
        level = int(rng.integers(0, 6))
        degraded = degrade(clean, level, rng, only=['defocus', 'motion_blur', 'cheap_phone', 'low_light'])[0][0]
        # OCR sees both clean targets and genuine lower-resolution inputs.
        if rng.random() < .65:
            low = cv2.resize(degraded, (self.image_hw[1] // 2, self.image_hw[0] // 2), interpolation=cv2.INTER_AREA)
            degraded = cv2.resize(low, self.image_hw[::-1], interpolation=cv2.INTER_CUBIC)
        tensor = lambda x: torch.from_numpy(x.transpose(2, 0, 1).copy()).float().div_(255)
        return tensor(clean), tensor(degraded), torch.as_tensor(labels, dtype=torch.long)


@torch.no_grad()
def validation(model, loader, device):
    model.eval()
    total = correct = exact = 0
    loss_sum = 0.
    for _, image, label in loader:
        image, label = image.to(device), label.to(device)
        logits = model(image)
        loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), label.flatten())
        same = logits.argmax(-1) == label
        total += len(label)
        correct += same.sum().item()
        exact += same.all(1).sum().item()
        loss_sum += loss.item() * len(label)
    return {'ce': loss_sum / total, 'digit_accuracy': correct / (total * 6), 'exact_accuracy': exact / total, 'n': total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', action='append', required=True)
    parser.add_argument('--initial', default='runs/pilot/recognizer.pt')
    parser.add_argument('--output', type=Path, default=Path('runs/extended_recognizer'))
    parser.add_argument('--epochs', type=int, default=8)
    parser.add_argument('--synthetic-train', type=int, default=4096)
    parser.add_argument('--synthetic-val', type=int, default=256)
    parser.add_argument('--seed', type=int, default=142)
    parser.add_argument('--batch-size', type=int, default=24)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if min(args.epochs, args.synthetic_train, args.synthetic_val, args.batch_size) < 1:
        parser.error('Counts must be positive')
    seed_everything(args.seed)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = choose_device(args.device)
    model, initial = load_recognizer(args.initial, device)
    if initial['model_args']['n_digits'] != 6:
        parser.error('This experiment requires a six-wheel recognizer')
    image_hw = tuple(initial.get('config', {}).get('data', {}).get('image_hw', [48, 192]))
    train = RecognitionMixture(args.manifest, 'train', args.synthetic_train, args.seed, image_hw)
    val = RecognitionMixture(args.manifest, 'val', args.synthetic_val, args.seed, image_hw)
    if not train.records or not val.records:
        parser.error('Manifests must provide train and val real-glyph compositions')
    args.output.mkdir(parents=True, exist_ok=True)
    config = initial.get('config', {})
    config['seed'] = args.seed
    config['data']['train_size'] = len(train)
    config['data']['val_size'] = len(val)
    config['recognizer']['epochs'] = args.epochs
    config['mixture_manifests'] = args.manifest
    config['recognizer']['lr'] = .0002
    (args.output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf8')
    loader_args = dict(batch_size=args.batch_size, num_workers=0, pin_memory=device.type == 'cuda')
    train_loader = DataLoader(train, shuffle=True, generator=torch.Generator().manual_seed(args.seed), **loader_args)
    val_loader = DataLoader(val, shuffle=False, **loader_args)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0002, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=.00002)
    amp = device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=amp)
    best = float('inf')
    log = args.output / 'training.jsonl'
    log.write_text('', encoding='utf8')
    for epoch in range(args.epochs):
        start = time.perf_counter()
        train.epoch = epoch
        model.train()
        loss_sum = 0.
        for clean, degraded, label in train_loader:
            clean, degraded, label = clean.to(device), degraded.to(device), label.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=amp):
                logits = model(torch.cat([clean, degraded]))
                n = len(label)
                loss = .35 * torch.nn.functional.cross_entropy(logits[:n].flatten(0, 1), label.flatten())
                loss = loss + .65 * torch.nn.functional.cross_entropy(logits[n:].flatten(0, 1), label.flatten())
            check_finite(loss, 'extended_recognizer')
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(optimizer)
            scaler.update()
            loss_sum += loss.item() * n
        scheduler.step()
        metrics = validation(model, val_loader, device)
        event = {'stage': 'extended_recognizer', 'epoch': epoch + 1, 'train_n': len(train),
                 'train_loss': loss_sum / len(train), 'val': metrics, 'seconds': time.perf_counter() - start}
        print(json.dumps(event), flush=True)
        with log.open('a', encoding='utf8') as stream:
            stream.write(json.dumps(event) + '\n')
        if metrics['ce'] < best:
            best = metrics['ce']
            checkpoint = {'state_dict': model.state_dict(), 'model_args': initial['model_args'],
                          'epoch': epoch + 1, 'validation': metrics, 'config': config,
                          'seed': args.seed, 'initial_checkpoint': args.initial,
                          'scope': 'Rendered meters plus train-split real-glyph compositions; no real test images in training'}
            temp = args.output / 'recognizer.tmp'
            torch.save(checkpoint, temp)
            temp.replace(args.output / 'recognizer.pt')
    print(f'Complete: {args.output.resolve()}', flush=True)


if __name__ == '__main__':
    main()
