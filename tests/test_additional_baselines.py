import numpy as np
import pytest
import torch
from meterread.evaluation.baselines import aggregate, mixed_score, select_ensembles


def test_fusion_sharpest_and_soft_votes_have_different_behavior():
    logits = torch.zeros(3, 6, 10)
    logits[:2, :, 2] = 2.
    logits[2, :, 7] = 10.
    assert (aggregate(logits, 'majority').argmax(-1) == 2).all()
    assert (aggregate(logits, 'logit_sum').argmax(-1) == 7).all()
    assert (aggregate(logits, 'sharpest', [5, 4, 1]).argmax(-1) == 2).all()
    with pytest.raises(ValueError): aggregate(logits, 'sharpness', [-1, 0, 1])


def test_ensemble_can_select_endpoint_on_validation_and_apply_to_masked_real_label():
    wrong = torch.zeros(5, 6, 10); wrong[:, :, 1] = 1.
    right = torch.zeros(5, 6, 10); right[:, :, 2] = 1.
    record = {'label': '222222', 'probs': {'Bicubic': wrong, 'SR_nonGAN': right, 'Joint_student': right}}
    selected = select_ensembles([record])
    spec = selected['Bicubic_SR_mix_5']
    assert spec['validation_exact'] == 1.
    prediction = mixed_score(record, spec['pair'], spec['weight'], 5, spec['mode'])
    assert (prediction[:5].argmax(-1) == 2).all()
    assert np.isfinite(prediction.numpy()).all()


def test_history_map_matches_full_exact_fusion_and_guard_can_reject():
    from meterread.evaluation.sr_history import map_with_prior, guarded_value, ledger_consistent
    from meterread.fusion import fuse
    from meterread.history.prior import DeltaPrior
    from meterread.history.sim import ObservedHistory
    rng = np.random.default_rng(73)
    for n in (2, 5):
        for eps in (.02, .5, .95):
            probs = rng.dirichlet(np.ones(10), size=n)
            pmf = rng.dirichlet(np.ones(40))
            prior = DeltaPrior(30, pmf, 1, .1)
            assert map_with_prior(probs, prior, eps)[0] == fuse(probs, prior, eps).int_value
    assert guarded_value(123, 823, .001, 1, True, .1, 2) == 123
    assert guarded_value(123, 823, .9, 1, False, .1, 2) == 123
    assert guarded_value(123, 823, .9, 1, True, .1, 2) == 823
    assert not ledger_consistent(ObservedHistory([100., 110., 120., 5000.]))
    assert not ledger_consistent(ObservedHistory([100., 110., 120., 5.]))
    assert ledger_consistent(ObservedHistory([100., 110., 120., None]))
