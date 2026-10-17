"""Rendered and real-glyph compositions used to train OCR."""
from pathlib import Path
import csv
import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from .synthetic import SyntheticMeterDataset
from meterread.degrade.pipeline import degrade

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
