"""Seeded PyTorch loaders shared by training, evaluation and Python callers."""
from dataclasses import dataclass
from functools import partial
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def collate_tracks(samples, n_slots=6):
    """Batch B,F,C,H,W; pad missing frames/labels with explicit validity masks."""
    if not samples:
        raise ValueError('Cannot collate an empty batch')
    count = max(len(s['frames']) for s in samples)
    shape = samples[0]['frames'].shape[1:]
    frames = samples[0]['frames'].new_zeros((len(samples), count, *shape))
    frame_mask = torch.zeros((len(samples), count), dtype=torch.bool)
    digits = torch.full((len(samples), n_slots), -100, dtype=torch.long)
    for i, sample in enumerate(samples):
        if sample['frames'].shape[1:] != shape or not len(sample['frames']):
            raise ValueError('All tracks need nonempty frames with the same C,H,W')
        label = torch.as_tensor(sample['digits'], dtype=torch.long)
        if len(label) > n_slots:
            raise ValueError('Label exceeds model wheel count')
        frames[i, :len(sample['frames'])] = sample['frames']
        frame_mask[i, :len(sample['frames'])] = True
        digits[i, :len(label)] = label
    result = {'frames': frames, 'frame_mask': frame_mask, 'digits': digits,
              'label_mask': digits >= 0, 'n_digits': (digits >= 0).sum(1),
              'sample_id': [s['sample_id'] for s in samples],
              'metadata': [s.get('metadata', {}) for s in samples]}
    if all('hr' in s for s in samples):
        result['hr'] = default_collate([s['hr'] for s in samples])
    return result


def make_dataloader(dataset, *, batch_size=16, shuffle=False, seed=42, num_workers=0,
                    pin_memory=False, generator=None, collate_fn=None, **kwargs):
    """Defaults suit Windows and 6 GB GPUs. Workers restart to see dataset.epoch."""
    if batch_size < 1 or num_workers < 0:
        raise ValueError('batch_size must be positive; num_workers must be nonnegative')
    if kwargs.get('persistent_workers', False):
        raise ValueError('persistent_workers must be False so workers see epoch changes')
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, pin_memory=pin_memory,
                      generator=generator if generator is not None else torch.Generator().manual_seed(seed),
                      worker_init_fn=seed_worker, collate_fn=collate_fn, **kwargs)


@dataclass
class SplitLoaders:
    train: DataLoader
    val: DataLoader
    test: DataLoader

    def __getitem__(self, split):
        if split not in ('train', 'val', 'test'):
            raise KeyError(split)
        return getattr(self, split)

    def set_epoch(self, epoch):
        """Change the training frame/augmentation schedule before iterating."""
        self.train.dataset.epoch = int(epoch)


def make_dataloaders(config, *, task='sr', batch_size=None, num_workers=None,
                     pin_memory=False, tracks=False):
    """Create train/val/test loaders from the existing experiment JSON schema.

    task='sr': render + manifest mixture; 'synthetic': pilot; 'crops': real manifests.
    tracks=True exposes all frames for SR evaluation instead of one epoch frame.
    """
    if isinstance(config, (str, Path)):
        config = json.loads(Path(config).read_text(encoding='utf-8-sig'))
    collate_fn = None
    if task == 'sr':
        from .super_resolution import make_sr_datasets
        datasets = make_sr_datasets(config)
        if tracks:
            from .crops import SRTrackDataset
            datasets = tuple(SRTrackDataset(d) for d in datasets)
            collate_fn = collate_tracks
    elif task == 'synthetic':
        from .synthetic import make_datasets
        datasets = make_datasets(config)
    elif task == 'crops':
        from .crops import MeterCropDataset
        data = dict(config['data'])
        manifests, common = data.pop('manifests', {}), data.pop('manifest', None)
        datasets = tuple(MeterCropDataset(manifests.get(s, common),
                         split=None if s in manifests else s, **data)
                         for s in ('train', 'val', 'test'))
        collate_fn = partial(collate_tracks, n_slots=data.get('n_slots', 6))
    else:
        raise ValueError(f'Unknown task: {task!r}')
    for i, a in enumerate(datasets):
        for b in datasets[i+1:]:
            if hasattr(a, 'group_ids') and a.group_ids & b.group_ids:
                raise ValueError('Capture group overlap across dataset splits')
    kwargs = dict(batch_size=batch_size if batch_size is not None else int(config.get('batch_size', 16)),
                  num_workers=num_workers if num_workers is not None else int(config.get('num_workers', 0)),
                  pin_memory=pin_memory, seed=int(config.get('seed', 42)), collate_fn=collate_fn)
    return SplitLoaders(*(make_dataloader(d, shuffle=(i == 0 and not tracks), **kwargs)
                          for i, d in enumerate(datasets)))
