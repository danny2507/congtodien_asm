import numpy as np
import pytest
import torch
from meterread.history.gate import (FEATURE_NAMES, fusion_map, fusion_map_raw, make_evidence,
                                    truth_probabilities, LearnedGate, load_gate, predict_gate,
                                    effective_history_weight)
from meterread.history.sim import ObservedHistory
from meterread.fusion import fuse
from meterread.history.prior import ConsumptionPrior
from meterread.training.history_gate import generate_profile, SCENARIOS, OOD_SCENARIOS


def test_soft_posterior_confidence_matches_full_distribution_and_endpoints():
    rng = np.random.default_rng(74)
    p = rng.dirichlet(np.ones(10), size=2)
    hist = ObservedHistory([10., 12., 14.])
    e = make_evidence(p, hist)
    assert len(e.features) == len(FEATURE_NAMES)
    prior = ConsumptionPrior()(hist)
    assert fusion_map(e, 0)[0] == fuse(p, None).int_value
    assert fusion_map(e, 1)[0] == fuse(p, prior).int_value
    for g in (0., .2, .7, 1.):
        distribution = np.array([(1-g)*truth_probabilities(e, i)[0]+g*truth_probabilities(e, i)[1] for i in range(100)])
        assert distribution.sum() == pytest.approx(1.)
        value, confidence = fusion_map(e, g)
        assert value == distribution.argmax()
        assert confidence == pytest.approx(distribution[value])
        weight = effective_history_weight(e, g)
        prior_likelihood = np.zeros(100)
        prior_likelihood[e.values] = e.pmf*e.likelihood/e.z
        image_distribution = np.array([truth_probabilities(e, i)[0] for i in range(100)])
        np.testing.assert_allclose(distribution, (1-weight)*image_distribution+weight*prior_likelihood)


def test_prior_and_posterior_soft_gate_have_different_override_strength():
    p = np.full((2, 10), 1e-12); p[:, 1] = .6; p[:, 9] = .4; p /= p.sum(1, keepdims=True)
    values = np.array([99]); pmf = np.array([1.]); likelihood = np.array([p[0, 9]*p[1, 9]])
    args = (p, values, pmf, likelihood, p[0, 1]*p[1, 1], 11, .1)
    assert fusion_map_raw(*args, 'prior')[0] == 99
    assert fusion_map_raw(*args, 'posterior')[0] == 11


def test_features_ignore_error_tags_and_missing_history_always_bypasses_gate(tmp_path):
    p = np.full((5, 10), .1)
    a = make_evidence(p, ObservedHistory([100., 130., 160.], errors=['secret corruption label']))
    b = make_evidence(p, ObservedHistory([100., 130., 160.], errors=[]))
    np.testing.assert_array_equal(a.features, b.features)
    empty = make_evidence(p, ObservedHistory([]))
    model = LearnedGate(hidden=0)
    ck = {'state_dict': model.state_dict(), 'hidden': 0, 'feature_names': list(FEATURE_NAMES),
          'mean': [0.]*len(FEATURE_NAMES), 'std': [1.]*len(FEATURE_NAMES)}
    path = tmp_path/'gate.pt'; torch.save(ck, path)
    loaded, metadata = load_gate(path)
    assert predict_gate([empty], loaded, metadata)[0] == 0.
    assert fusion_map(empty, 1) == fusion_map(empty, 0)
    certain = np.zeros((5, 10)); certain[:, 3] = 1.
    conflict = make_evidence(certain, ObservedHistory([100., 110., 120.]))
    assert effective_history_weight(conflict, .8) == 0.
    assert fusion_map(conflict, 1) == fusion_map(conflict, 0)


def test_generator_splits_and_held_out_corruptions_are_disjoint_and_reproducible():
    samples = {split: [generate_profile(split, i) for i in range(48)] for split in ('train', 'validation', 'test', 'ood')}
    seen = set()
    for split, rows in samples.items():
        ids = {r['room_id'] for r in rows}
        assert not ids & seen; seen |= ids
        assert all(r['history']['errors'] == [] for r in rows)
        assert all(0 <= r['truth_kwh'] < 100000 for r in rows)
    assert not set(SCENARIOS) & set(OOD_SCENARIOS)
    assert generate_profile('train', 18) == generate_profile('train', 18)
    assert generate_profile('train', 18)['history'] != generate_profile('test', 18)['history']
