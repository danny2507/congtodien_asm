import numpy as np
import pytest

from meterread.history.prior import DeltaPrior, history_only_map
from meterread.reporting.matched_history import pair_predictions, score


def test_history_forecast_uses_prior_mass_and_valid_meter_range():
    prior = DeltaPrior(base=998, pmf=np.array([.1, .2, .7]), months=1, p_vacant=0.)
    assert history_only_map(prior, 4) == 1000
    assert history_only_map(prior, 3) == 999
    assert history_only_map(prior, 2) is None
    assert history_only_map(None, 5) is None


def test_abstention_keeps_full_cohort_in_accuracy_denominator():
    result = score([None, 42, 39], [0, 42, 40])
    assert result['correct_n'] == 1
    assert result['exact_accuracy'] == 1 / 3
    assert result['coverage'] == 2 / 3
    assert result['exact_accuracy_when_returned'] == .5


def test_pairing_rejects_different_cohorts_or_labels_and_joins_by_id():
    rows = [{'id': k, 'truth_kwh': t, 'scenario': 'clean', 'level': 1}
            for k, t in [('a', 10), ('b', 20)]]
    predictions = [dict(id=k, truth=str(t), prediction=str(t), exact='True',
                        method=m, scenario='clean', level='1')
                   for m in ('image', 'gate') for k, t in [('b', 20), ('a', 10)]]
    paired = pair_predictions(rows, predictions)
    assert paired['gate']['a']['prediction'] == '10'
    with pytest.raises(ValueError, match='identical IDs'):
        pair_predictions(rows, predictions[:-1])
    with pytest.raises(ValueError, match='Truth mismatch'):
        pair_predictions(rows, [{**r, 'truth': '11'} if r['id'] == 'a' else r for r in predictions])
    with pytest.raises(ValueError, match='duplicate'):
        pair_predictions(rows, predictions + [predictions[0]])
