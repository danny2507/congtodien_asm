import csv
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


def module():
    path = Path(__file__).resolve().parents[1] / 'scripts/train_extended_recognizer.py'
    spec = importlib.util.spec_from_file_location('extended_recognition_script', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def manifest(tmp_path, label='001234'):
    image = tmp_path / 'glyph_strip.png'
    array = np.random.default_rng(5).integers(0, 256, (48, 192, 3), dtype=np.uint8)
    Image.fromarray(array).save(image)
    path = tmp_path / 'manifest.csv'
    with path.open('w', newline='', encoding='utf8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['image', 'label', 'split', 'group_id'])
        writer.writeheader()
        for split in ['train', 'val', 'test']:
            writer.writerow(dict(image=str(image), label=label, split=split, group_id=split))
    return path


def test_composition_split_and_leading_zero_labels(tmp_path):
    cls = module().RecognitionMixture
    ds = cls([manifest(tmp_path)], 'train', 1, 31)
    assert len(ds) == 2
    assert len(ds.records) == 1 and ds.records[0]['split'] == 'train'
    _, label = ds.clean_sample(1)
    assert label.tolist() == [0, 0, 1, 2, 3, 4]
    a, b = ds[1], ds[1]
    np.testing.assert_array_equal(a[1].numpy(), b[1].numpy())
    assert a[0].shape == a[1].shape == (3, 48, 192)


def test_composition_rejects_ambiguous_wheel_count(tmp_path):
    with pytest.raises(ValueError, match='six-digit'):
        module().RecognitionMixture([manifest(tmp_path, '01234')], 'train', 1, 31)
