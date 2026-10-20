import numpy as np
import pytest
import torch

from meterread.history.residual_prior import image_beam,ledger_tokens,compact_record,ResidualPriorNetwork,residual_posterior


def test_beam_matches_exhaustive_topk():
    rng=np.random.default_rng(6);p=rng.random((5,10));p/=p.sum(1,keepdims=True);lp=np.log(p)
    v=np.arange(100000);d=(v[:,None]//10**np.arange(4,-1,-1))%10
    expected=np.argsort(-lp[np.arange(5)[None],d].sum(1))[:65]
    values,scores=image_beam(lp)
    assert np.array_equal(values,expected)


def fixture():
    rng=np.random.default_rng(9);p=rng.random((5,10));p/=p.sum(1,keepdims=True);lp=np.log(p).astype('float32')
    image=int(''.join(map(str,p.argmax(1))))
    a={'log_probs':lp[None],'image_prediction':np.array([image]),'has_history':np.array([True]),
       'valid':np.array([[True]*6]),'values':np.array([[100,101,102,103,104,image]]),
       'log_prior':np.array([[np.log(.2)]*5+[-np.inf]]),'local':np.zeros((1,5,23),dtype='float32'),
       'global':np.zeros((1,110),dtype='float32'),'base_gate':np.array([.3]),'base_overlap':np.array([.7]),
       'truth_log_image':np.array([lp[np.arange(5),p.argmax(1)].sum()])}
    row={'truth':image,'history':{'readings':[10.,30.,None,80.]}}
    record=compact_record(a,row,0)
    b={k:torch.as_tensor(np.asarray(v)[None]) for k,v in record.items()}
    for k in ('has_history','base_gate','base_overlap'):b[k]=b[k].float()
    return p,b


def test_zero_residual_and_missing_history_preserve_original_distribution():
    p,b=fixture();delta=torch.randn_like(b['image_log'])
    for zero in (True,False):
        b['has_history'][:]=0. if not zero else 1.
        scores,truth,kl=residual_posterior(b,torch.zeros_like(delta) if zero else delta)
        assert torch.allclose(scores[b['valid']],b['image_log'].double()[b['valid']],atol=2e-6)
        assert kl.item()<1e-6


def test_sparse_normalization_and_outside_fallback_match_full_space():
    p,b=fixture();delta=torch.linspace(-2,2,b['image_log'].shape[1])[None]
    scores,truth,kl=residual_posterior(b,delta)
    v=np.arange(100000);d=(v[:,None]//10**np.arange(4,-1,-1))%10
    full=np.log(p)[np.arange(5)[None],d].sum(1)
    for i in np.flatnonzero(b['mutable'][0].numpy()):full[int(b['values'][0,i])]+=float(delta[0,i])
    best=int(b['values'][0,scores[0].argmax()])
    assert best==int(full.argmax())
    z=np.exp(full).sum();hit=np.flatnonzero(v==int(b['truth'][0]))[0]
    assert truth.item()==pytest.approx(full[hit]-np.log(z),abs=2e-6)
    assert kl.item()>=0


def test_modular_residual_bound_and_backward():
    _,b=fixture();model=ResidualPriorNetwork(cap=2.)
    delta,budget,_=model(b)
    assert torch.equal(delta,torch.zeros_like(delta))
    with torch.no_grad():model.candidate_head[-1].weight.fill_(.3)
    delta,budget,_=model(b)
    assert delta.abs().max()<=2.
    scores,truth,kl=residual_posterior(b,delta)
    (-truth.mean()+kl.mean()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_tokens_ignore_simulator_error_tags():
    a,m=ledger_tokens({'readings':[100,None,150],'errors':['wrong']})
    b,n=ledger_tokens({'readings':[100,None,150],'errors':[]})
    assert np.array_equal(a,b) and np.array_equal(m,n)
    assert np.isfinite(ledger_tokens({'readings':[]})[0]).all()


def test_verifier_scores_original_image_not_an_alternative_fused_map():
    from meterread.history.gate import make_evidence,effective_history_weight
    from meterread.history.local_gate import pack_evidence
    from meterread.history.sim import ObservedHistory
    from meterread.history.residual_prior import verified_image_probability
    p=np.full((5,10),.01);p[:,9]=.91;p/=p.sum(1,keepdims=True)
    e=make_evidence(p,ObservedHistory([100,200,300]))
    source={k:np.asarray(v)[None] for k,v in pack_evidence(e).items()}
    source['base_gate']=np.array([.75]);source['image_prediction']=np.array([99999])
    conf=verified_image_probability(source)[0]
    expected=(1-.75*effective_history_weight(e,1.))*e.image_confidence
    assert conf==pytest.approx(expected,rel=1e-5)


def test_forward_does_not_read_truth_metadata():
    _,b=fixture();m=ResidualPriorNetwork().eval()
    with torch.no_grad():m.candidate_head[-1].weight.fill_(.2)
    before=m(b)[0]
    changed=dict(b);changed['truth']=torch.tensor([0]);changed['truth_index']=torch.tensor([-1]);changed['truth_log_image']=torch.tensor([-100.])
    assert torch.equal(before,m(changed)[0])


def test_smoke_exclusion_removes_entire_room_without_mutating_cache():
    from types import SimpleNamespace
    from meterread.evaluation.residual_prior import exclude_seen_rooms
    original=SimpleNamespace(rows=[{'room_id':'smoke'},{'room_id':'fresh'},{'room_id':'smoke'}],
                             arrays={'x':np.arange(3)},manifest={'rooms':2,'records':3})
    subset,compact=exclude_seen_rooms(original,{'y':np.arange(3)*2},{'smoke'})
    assert len(original.rows)==3 and original.manifest['rooms']==2
    assert subset.rows==[{'room_id':'fresh'}]
    assert subset.manifest['rooms']==1 and subset.manifest['records']==1
    assert subset.arrays['x'].tolist()==[1] and compact['y'].tolist()==[2]
