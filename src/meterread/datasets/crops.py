"""Labelled real crops and saved attack tracks, without generating new frames."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from meterread.paths import PROJECT_ROOT
from meterread.preprocessing.images import prepare_counter_crop, validate_label
from .super_resolution import image_tensor, read_manifest


class MeterCropDataset(Dataset):
    """Read CSV/JSON/JSONL with image + text/label/truth, or lr_frames.

    Images must already contain the digit strip. Optional crop_box is [x0,y0,x1,y1].
    Five-wheel images receive neutral geometry padding and a masked sixth label.
    Saved tracks are loaded as supplied; a single photo stays a single frame.
    """

    def __init__(self, manifest, split=None, root_dir=None, image_hw=(24, 96),
                 n_slots=6, aligned=False):
        self.manifest = Path(manifest)
        self.root_dir = Path(root_dir) if root_dir is not None else PROJECT_ROOT
        self.image_hw, self.n_slots, self.aligned = tuple(image_hw), n_slots, aligned
        self.rows = [r for r in read_manifest(self.manifest)
                     if split is None or r.get('split') == split]
        if not self.rows:
            raise ValueError(f'No samples for split {split!r} in {manifest}')
        self.labels = [validate_label(r.get('text') or r.get('label') or r.get('truth') or '', n_slots)
                       for r in self.rows]
        for row in self.rows:
            if not row.get('image') and not row.get('lr_frames'):
                raise ValueError('Each row needs image or lr_frames')

    def __len__(self):
        return len(self.rows)

    @property
    def group_ids(self):
        return {str(r.get('group_id') or r.get('source_id') or r.get('image') or r['lr_frames'])
                for r in self.rows}

    def _path(self, value):
        path = Path(value)
        if path.is_absolute():
            return path
        candidate = self.root_dir / path
        return candidate if candidate.exists() else self.manifest.parent / path

    def __getitem__(self, index):
        row, text = self.rows[index], self.labels[index]
        paths = row.get('lr_frames') or [row['image']]
        if isinstance(paths, str):
            paths = json.loads(paths)
        if not paths:
            raise ValueError('A track must contain at least one frame')
        frames = []
        for value in paths:
            with Image.open(self._path(value)) as handle:
                image = np.asarray(handle.convert('RGB')).copy()
            if row.get('crop_box'):
                box = row['crop_box']
                x0, y0, x1, y1 = map(int, json.loads(box) if isinstance(box, str) else box)
                if not (0 <= x0 < x1 <= image.shape[1] and 0 <= y0 < y1 <= image.shape[0]):
                    raise ValueError('crop_box must lie inside the image')
                image = image[y0:y1, x0:x1]
            if self.aligned:
                if image.shape[:2] != self.image_hw:
                    raise ValueError('Aligned frames must already have image_hw')
            else:
                image = prepare_counter_crop(image, len(text), self.image_hw, self.n_slots)
            frames.append(image_tensor(image))
        digits = torch.full((self.n_slots,), -100, dtype=torch.long)
        digits[:len(text)] = torch.tensor([int(c) for c in text])
        return {'frames': torch.stack(frames), 'digits': digits, 'n_digits': len(text),
                'sample_id': str(row.get('sample_id') or row.get('case_id') or row.get('image') or index),
                'metadata': dict(row)}


class SRTrackDataset(Dataset):
    """Expose all correlated LR frames of an SR dataset to an evaluation loader."""

    def __init__(self, dataset, level=None, n_frames=None):
        self.dataset, self.level, self.n_frames = dataset, level, n_frames

    def __len__(self):
        return len(self.dataset)

    @property
    def epoch(self):
        return self.dataset.epoch

    @epoch.setter
    def epoch(self, value):
        self.dataset.epoch = value

    @property
    def group_ids(self):
        return self.dataset.group_ids

    def __getitem__(self, index):
        row = self.dataset.sample(index, level=self.level, n_frames=self.n_frames)
        return {'frames': torch.stack([image_tensor(f) for f in row['lr_frames']]),
                'hr': image_tensor(row['hr']), 'digits': torch.as_tensor(row['digits'].copy()),
                'n_digits': len(row['digits']), 'sample_id': str(row['sample_id']),
                'metadata': {k: v for k, v in row.items() if k not in ('hr', 'lr_frames', 'digits')}}
