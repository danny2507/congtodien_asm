import numpy as np
import pytest
import torch

from meterread.degrade.pipeline import apply_plan, sample_plan
from meterread.models.recognizer import WheelRecognizer
from meterread.models.restorer import PatchDiscriminator, StochasticUNet
from meterread.synth.render import digits_to_int_part, render_strip, value_to_digits


def test_renderer_and_reading_units():
    digits = value_to_digits(12457)
    assert digits == [0, 1, 2, 4, 5, 7]
    assert digits_to_int_part(digits) == 1245
    x = render_strip(digits, rng=np.random.default_rng(7)).image
    y = render_strip(digits, rng=np.random.default_rng(7)).image
    assert x.shape == (64, 256, 3)
    assert x.dtype == np.uint8
    np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize('level', range(6))
def test_degradation_reproducible_and_bounded(level):
    x = render_strip([1, 2, 3, 4, 5, 6], rng=np.random.default_rng(5)).image
    plan = sample_plan(level, np.random.default_rng(4))
    a, b = apply_plan(x, plan), apply_plan(x, plan)
    np.testing.assert_array_equal(a, b)
    assert a.shape == x.shape and a.dtype == np.uint8
    if level == 0:
        np.testing.assert_array_equal(a, x)


def test_models_receive_gradients_and_sample_latents():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    x = torch.rand(2, 3, 32, 128)
    recognizer = WheelRecognizer(width=8, hidden=16)
    generator = StochasticUNet(base=8, depth=2, z_dim=4)
    discriminator = PatchDiscriminator(base=8, n_layers=2)
    restored = generator(x, torch.zeros(2, 4))
    logits = recognizer(restored)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), torch.arange(12) % 10)
    loss = loss + discriminator(x, restored).mean()
    loss.backward()
    assert generator.out.weight.grad is not None
    assert torch.isfinite(generator.out.weight.grad).all()
    assert logits.shape == (2, 6, 10)
    samples = generator.eval().sample(x, 3)
    assert samples.shape == (2, 3, 3, 32, 128)
    assert samples.min() >= 0 and samples.max() <= 1
    assert not torch.allclose(samples[:, 0], samples[:, 1])


def test_empty_degradation_selection_is_noop_and_invalid_ops_fail():
    plan = sample_plan(3, np.random.default_rng(9), only=[])
    assert plan.steps == []
    with pytest.raises(ValueError):
        sample_plan(3, np.random.default_rng(9), only=['unknown'])
    with pytest.raises(ValueError):
        sample_plan(6, np.random.default_rng(9))
