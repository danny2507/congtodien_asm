from dataclasses import asdict
import numpy as np
import pytest
from meterread.fusion import fuse, image_expected_abs_error, decide
from meterread.history.prior import DeltaPrior, ConsumptionPrior
from meterread.history.sim import make_case


def test_exact_posterior_matches_enumeration():
    rng = np.random.default_rng(67)
    probs = rng.dirichlet(np.ones(10), 3)
    values = np.arange(1000)
    digits = (values[:, None] // np.array([100, 10, 1])) % 10
    image = np.prod(probs[np.arange(3)[None], digits], axis=1)
    for base in [-3, 50, 995, 1100]:
        prior = DeltaPrior(base, rng.dirichlet(np.ones(20)), 1, .1)
        eps = .07
        weights = image * eps / 1000
        for j, p in enumerate(prior.pmf):
            if 0 <= base+j < 1000:
                weights[base+j] += image[base+j] * (1-eps) * p
        post = weights / weights.sum()
        expected_map = int(post.argmax())
        result = fuse(probs, prior, eps)
        assert result.int_value == expected_map
        assert result.p_map == pytest.approx(post.max())
        assert result.expected_abs_err == pytest.approx(np.dot(post, abs(values-expected_map)))
        for i in range(3):
            assert result.digit_marginals[i] == pytest.approx(np.bincount(digits[:,i], weights=post, minlength=10))


def test_image_only_risk_exact_and_nan_never_accepted():
    probs = np.ones((2,10))/10
    assert image_expected_abs_error(probs, 50) == pytest.approx(25)
    assert fuse(probs, None).expected_abs_err == pytest.approx(49.5)
    assert decide(.01, float('nan'), .99, False) == 'recapture'
    assert decide(.01, 0., .01, True) == 'estimate'


def test_zero_probability_and_disjoint_prior():
    probs = np.eye(10)[[1,2]]
    prior = DeltaPrior(80, np.ones(10)/10, 1, .1)
    result = fuse(probs, prior)
    assert result.int_value == 12
    assert result.p_map == pytest.approx(1)
    assert result.expected_abs_err == pytest.approx(0)
    with pytest.raises(ValueError, match='disjoint'):
        fuse(probs, prior, eps=0)


def test_history_fields_are_not_swapped():
    for scenario in ['clean','missing','wrong_digit','replaced','none']:
        hist, _, _ = make_case(np.random.default_rng(3), scenario=scenario)
        assert isinstance(hist.errors, list)
        assert hist.current_water is None or isinstance(hist.current_water, float)
        ConsumptionPrior()(hist)


def test_empty_and_short_history_and_invalid_sizes():
    for scenario in ['clean','missing','wrong_digit','replaced','none']:
        for length in [0,1]:
            hist,_,_=make_case(np.random.default_rng(3),n_hist=length,scenario=scenario)
            ConsumptionPrior()(hist)
    with pytest.raises(ValueError,match='n_hist'):
        make_case(np.random.default_rng(3),n_hist=-1)
    with pytest.raises(ValueError,match='n_int'):
        make_case(np.random.default_rng(3),n_int=0)
