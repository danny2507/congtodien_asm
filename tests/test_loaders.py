import csv
import json

import numpy as np
from PIL import Image
import pytest
import torch

from meterread.datasets import MeterCropDataset, collate_tracks, make_dataloader, make_dataloaders


def crop_manifest(tmp_path, rows):
    for name in ('five.png', 'six.png'):
        Image.fromarray(np.full((30, 120, 3), 128, np.uint8)).save(tmp_path / name)
    path = tmp_path / 'manifest.jsonl'
    path.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    return path


def test_real_crops_keep_zeros_mask_labels_and_do_not_invent_frames(tmp_path):
    path = crop_manifest(tmp_path, [{'image': 'five.png', 'label': '00123'},
                                    {'lr_frames': ['six.png'] * 3, 'truth': '000456'}])
    dataset = MeterCropDataset(path, root_dir=tmp_path)
    batch = next(iter(make_dataloader(dataset, batch_size=2, collate_fn=collate_tracks)))
    assert batch['frames'].shape == (2, 3, 3, 24, 96)
    assert batch['frame_mask'].tolist() == [[True, False, False], [True, True, True]]
    assert batch['digits'].tolist() == [[0, 0, 1, 2, 3, -100], [0, 0, 0, 4, 5, 6]]
    assert batch['n_digits'].tolist() == [5, 6]
    assert not batch['label_mask'][0, 5]
    assert batch['metadata'][0]['label'] == '00123'


def test_loader_shuffle_reproducible_and_validation_keeps_order():
    data = torch.utils.data.TensorDataset(torch.arange(20))
    def order(seed):
        return torch.cat([b[0] for b in make_dataloader(data, batch_size=4, shuffle=True, seed=seed)])
    assert torch.equal(order(17), order(17))
    assert not torch.equal(order(17), order(18))
    assert torch.equal(next(iter(make_dataloader(data, batch_size=4)))[0], torch.arange(4))


def test_sr_train_frame_schedule_and_tracks():
    config = {'seed': 17, 'batch_size': 2, 'data': {'train_size': 2, 'val_size': 1, 'test_size': 1,
              'image_hw': [32, 96], 'n_int': 5, 'n_dec': 1, 'n_frames': 3, 'levels': [3]}}
    loaders = make_dataloaders(config)
    loaders.set_epoch(2)
    sample = loaders.train.dataset.sample(0)
    expected = torch.from_numpy(sample['lr_frames'][2].transpose(2, 0, 1).copy()).float() / 255
    torch.testing.assert_close(loaders.train.dataset[0]['lr'], expected)
    assert len(loaders.val.dataset) == 1
    tracks = make_dataloaders(config, tracks=True)
    tracks.set_epoch(1)
    assert tracks.train.dataset.dataset.epoch == 1
    batch = next(iter(tracks.test))
    assert batch['frames'].shape == (1, 3, 3, 16, 48)
    assert batch['frame_mask'].all()


def test_real_split_group_leakage_rejected(tmp_path):
    path = crop_manifest(tmp_path, [{'image': 'five.png', 'label': '00123', 'split': split,
                                    'group_id': 'same-meter'} for split in ('train', 'val', 'test')])
    with pytest.raises(ValueError, match='overlap'):
        make_dataloaders({'data': {'manifest': str(path), 'root_dir': str(tmp_path)}}, task='crops')


def test_csv_labels_preserve_leading_zeros_and_box_validation(tmp_path):
    crop_manifest(tmp_path, [])
    path = tmp_path / 'data.csv'
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['image', 'label', 'crop_box'])
        writer.writeheader()
        writer.writerow({'image': 'five.png', 'label': '00123', 'crop_box': '[0, 0, 999, 9]'})
    dataset = MeterCropDataset(path, root_dir=tmp_path)
    assert dataset.labels == ['00123']
    with pytest.raises(ValueError, match='crop_box'):
        dataset[0]


def test_windows_spawn_workers_receive_current_epoch():
    from meterread.datasets import SRDataset
    dataset = SRDataset(size=1, seed=31, image_hw=(32, 96), levels=[3], n_frames=3)
    loader = make_dataloader(dataset, batch_size=1, num_workers=1, multiprocessing_context='spawn')
    for epoch in (0, 2):
        dataset.epoch = epoch
        batch = next(iter(loader))
        torch.testing.assert_close(batch['lr'][0], dataset[0]['lr'])
