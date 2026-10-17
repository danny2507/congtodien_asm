import numpy as np
from meterread.history.gate import make_evidence, fusion_map, rule_soft
from meterread.history.gate_v2 import candidate_features, valid_interval, V2_FEATURE_NAMES
from meterread.history.sim import ObservedHistory
from meterread.train_history_gate_v2 import pack, compact, accuracy, vector_rule
from meterread.data_history_gate_v2 import profile, KNOWN, UNSEEN


def test_exact_map_intervals_match_direct_fusion_at_endpoints_and_interior():
    rng = np.random.default_rng(2026)
    for _ in range(12):
        p = rng.dirichlet(np.ones(10), size=5)
        e = make_evidence(p, ObservedHistory([12000., 12100., 12200.]))
        truths = [e.image_value, fusion_map(e, 1)[0], 12555]
        for truth in truths:
            lo, hi, feasible = valid_interval(e, truth)
            for g in (0., .05, .3, .8, 1.):
                expected = feasible and lo <= g <= hi
                assert expected == (fusion_map(e, g)[0] == truth)
        features = candidate_features(e)
        assert len(features) == len(V2_FEATURE_NAMES)
        assert np.isfinite(features).all()


def test_vectorized_rule_and_interval_scoring_match_original_implementation():
    rng = np.random.default_rng(87); items=[]; evidence=[]
    for i in range(8):
        row = profile('validation', i)
        logits = rng.normal(size=(5, 5, 10)).astype('float32')
        h = ObservedHistory(**row['history'])
        items.append(compact(row, logits, 4., h))
        probs=np.exp(logits.sum(0)/4.-(logits.sum(0)/4.).max(1,keepdims=True));probs/=probs.sum(1,keepdims=True)
        evidence.append(make_evidence(probs,h))
    data=pack(items)
    spec=dict(threshold=.03, smoothness=1.5, age_scale=12., strength=.5)
    vector=vector_rule(data,**spec)
    expected=np.array([rule_soft(e,**spec) for e in evidence])
    np.testing.assert_allclose(vector,expected,atol=1e-6)
    direct=np.array([fusion_map(e,g)[0]==row['truth_kwh'] for e,g,row in zip(evidence,vector,[profile('validation',i) for i in range(8)])])
    np.testing.assert_array_equal(accuracy(vector,data),direct)


def test_new_room_seeds_and_unseen_families_are_separate():
    assert not set(KNOWN)&set(UNSEEN)
    a=profile('validation',30); b=profile('test',30)
    assert a['seed_key']!=b['seed_key'] and a['history']!=b['history']
    assert a['room_id']!=b['room_id']
    confirmation=profile('test',30,seed_version=2026101603)
    assert confirmation['room_id']!=b['room_id']
    assert confirmation['seed_key']!=b['seed_key']
    assert confirmation['history']!=b['history']
