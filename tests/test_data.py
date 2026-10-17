import numpy as np
import pytest
import torch

from meterread.datasets.synthetic import SyntheticMeterDataset, make_datasets
from meterread.models.recognizer import WheelRecognizer, load_recognizer
from meterread.models.restorer import StochasticUNet, load_restorer
from meterread.training.pilot import frozen_ocr_loss


def test_synthetic_pairs_reproduce_with_and_without_cache():
    options = dict(size=3, seed=123, image_hw=(32, 128), levels=[2], p_roll=.5)
    cached = SyntheticMeterDataset(**options, cache=True)
    uncached = SyntheticMeterDataset(**options, cache=False)
    first = cached.sample(1, n_frames=3)
    second = uncached.sample(1, n_frames=3)
    np.testing.assert_array_equal(first['clean'], second['clean'])
    for a, b in zip(first['frames'], second['frames']):
        np.testing.assert_array_equal(a, b)
    assert first['plan'] == second['plan']
    assert first['sample_id'] == second['sample_id']
    item = cached[1]
    assert item['clean'].shape == item['degraded'].shape == (3, 32, 128)
    assert item['clean'].dtype == torch.float32
    assert item['digits'].dtype == torch.long
    assert 0 <= item['degraded'].min() <= item['degraded'].max() <= 1


def test_split_ids_and_rendered_meters_are_distinct():
    train, val, test = make_datasets({'seed': 9, 'data': {
        'train_size': 3, 'val_size': 2, 'test_size': 2,
        'image_hw': [32, 128], 'cache': False}})
    id_sets = [{ds.sample(i)['sample_id'] for i in range(len(ds))} for ds in (train, val, test)]
    assert id_sets[0].isdisjoint(id_sets[1])
    assert id_sets[0].isdisjoint(id_sets[2])
    assert id_sets[1].isdisjoint(id_sets[2])
    assert not np.array_equal(train.sample(0)['clean'], val.sample(0)['clean'])
    assert not np.array_equal(val.sample(0)['clean'], test.sample(0)['clean'])


def test_repeat_severities_keep_same_clean_meter():
    data = SyntheticMeterDataset(1, seed=17, image_hw=(32, 128))
    clean = data.sample(0, level=0)
    severe = data.sample(0, level=5, n_frames=4)
    np.testing.assert_array_equal(clean['clean'], clean['frames'][0])
    np.testing.assert_array_equal(clean['clean'], severe['clean'])
    np.testing.assert_array_equal(clean['digits'], severe['digits'])
    assert clean['sample_id'] == severe['sample_id']
    assert len(severe['frames']) == 4
    with pytest.raises(ValueError, match='level'):
        data.sample(0, level=6)


@pytest.mark.parametrize('kwargs,match', [({'only': []}, 'only'),
    ({'only': ['typo']}, 'only'), ({'p_roll': 1.1}, 'p_roll'),
    ({'levels': [1.5]}, 'levels'), ({'image_hw': [0, 128]}, 'image_hw')])
def test_invalid_synthetic_settings_fail_clearly(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SyntheticMeterDataset(1, **kwargs)


def test_frozen_recognizer_backpropagates_into_restored_image():
    torch.set_num_threads(2)
    recognizer = WheelRecognizer(width=8, hidden=16).eval()
    for parameter in recognizer.parameters():
        parameter.requires_grad_(False)
    x = torch.rand(2, 3, 32, 128, requires_grad=True)
    labels = torch.arange(12).reshape(2, 6) % 10
    frozen_ocr_loss(recognizer, x, labels).backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert all(p.grad is None for p in recognizer.parameters())
    assert not recognizer.training


def test_checkpoint_loader_roundtrip(tmp_path):
    torch.manual_seed(2)
    x = torch.rand(1, 3, 32, 128)
    rec_args = {'n_digits': 6, 'width': 8, 'hidden': 16}
    rec = WheelRecognizer(**rec_args).eval()
    rec_path = tmp_path / 'recognizer.pt'
    torch.save({'model_args': rec_args, 'state_dict': rec.state_dict()}, rec_path)
    loaded_rec, _ = load_recognizer(rec_path)
    torch.testing.assert_close(rec(x), loaded_rec(x))
    g_args = {'base': 8, 'depth': 2, 'z_dim': 4}
    g = StochasticUNet(**g_args).eval()
    g_path = tmp_path / 'restorer_nongan.pt'
    torch.save({'model_args': g_args, 'G': g.state_dict(), 'deterministic': True}, g_path)
    loaded_g, ck = load_restorer(g_path)
    z = torch.zeros(1, 4)
    torch.testing.assert_close(g(x, z), loaded_g(x, z))
    assert ck['deterministic']
