import numpy as np
import pytest
from meterread.evaluation.real_history import history_profile,SCENARIOS
from meterread.history.gate import make_evidence,fusion_map
from meterread.history.gate_v2 import candidate_features,V2_FEATURE_NAMES
from meterread.history.prior import ConsumptionPrior
from meterread.history.sim import ObservedHistory


def source(truth='000856',source_id='yamaton:0000'):
    return {'truth':truth,'source_id':source_id,'dataset':'yamaton'}


@pytest.mark.parametrize('truth',['000000','000001','000856','999986','00000','99986'])
def test_anchored_history_is_reproducible_monotonic_and_excludes_current_reading(truth):
    a=history_profile(source(truth),'clean');b=history_profile(source(truth),'clean')
    assert a==b and a['truth']==truth
    readings=a['history']['readings'];assert 6<=len(readings)<=18
    assert all(0<=x<=int(truth) for x in readings)
    assert all(x<=y for x,y in zip(readings,readings[1:]))
    assert a['history']['water'] is None and a['history']['current_water'] is None
    assert a['history']['errors']==[]
    assert a!=history_profile(source(truth,source_id='yamaton:0001'),'clean')
    assert a!=history_profile(source(truth),'clean',1)


def test_corruption_scenarios_do_not_change_real_photo_truth():
    for scenario in SCENARIOS:
        h=history_profile(source(),scenario)
        assert h['truth']=='000856' and h['scenario']==scenario
        assert h['history']['errors']==[]
    assert history_profile(source(),'none')['history']['readings']==[]
    assert any(x is None for x in history_profile(source(),'stale_history')['history']['readings'])
    assert history_profile(source(),'unrelated_history')['history']!=history_profile(source(),'clean')['history']


def test_cached_prior_is_numerically_identical_and_tags_do_not_affect_features():
    p=np.random.default_rng(9).dirichlet(np.ones(10),5)
    h=ObservedHistory([100.,150.,200.,250.,300.])
    a=make_evidence(p,h);b=make_evidence(p,h,precomputed_prior=ConsumptionPrior()(h))
    np.testing.assert_array_equal(a.features,b.features)
    for gate in (0,.3,1):assert fusion_map(a,gate)==fusion_map(b,gate)
    h.errors=['secret label'];c=make_evidence(p,h)
    np.testing.assert_array_equal(candidate_features(a),candidate_features(c))


def test_six_wheel_transfer_scores_leading_digit_and_preserves_original_five_schema():
    p=np.full((6,10),.0001)
    for i,d in enumerate('099999'):p[i,int(d)]=.8
    for i,d in enumerate('100000'):p[i,int(d)]=.1992
    p/=p.sum(1,keepdims=True)
    e=make_evidence(p,ObservedHistory([99940.,99950.,99960.,99970.,99980.,99990.]))
    assert e.image_value==99999
    with pytest.raises(ValueError):candidate_features(e)
    x=candidate_features(e,allow_six=True)
    assert x.shape==(len(V2_FEATURE_NAMES),) and np.isfinite(x).all()
    assert len(e.probs)==6 and e.values.max()>=100000
    assert str(fusion_map(e,0)[0]).zfill(6)=='099999'
    # Last five local slots retain each actual integer position, while global
    # likelihoods and candidate digits still include the leading sixth wheel.
    for k in range(5):assert x[54+k*7]==pytest.approx(p[k+1].max())
    five=make_evidence(p[1:],ObservedHistory([100.,150.,200.]))
    np.testing.assert_array_equal(candidate_features(five),candidate_features(five,allow_six=True))
