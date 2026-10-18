import numpy as np
import pytest
import torch

from meterread.history.sim import ObservedHistory
from meterread.history.gate import make_evidence,fusion_map
from meterread.history.local_gate import LocalGate,pack_evidence,posterior,features
from meterread.preprocessing.wheel_quality import wheel_quality


def batch(e,truth):
    return {k:torch.as_tensor(np.asarray(v)[None]) for k,v in pack_evidence(e,truth).items()}


def test_neutral_local_gates_reproduce_existing_joint_scalar_fusion():
    rng=np.random.default_rng(7)
    p=rng.uniform(.01,1,(5,10));p/=p.sum(1,keepdims=True)
    hist=ObservedHistory([12100,12170,12240,12315,12390])
    e=make_evidence(p,hist)
    for g in (0.,.25,.75,1.):
        b=batch(e,12450)
        scores,_,_=posterior(b,torch.tensor([g],dtype=torch.float64),torch.ones((1,5),dtype=torch.float64))
        index=int(scores[0].argmax());value=int(b['values'][0,index])
        expected,confidence=fusion_map(e,g)
        assert value==expected
        assert float(scores[0,index].exp())==pytest.approx(confidence,rel=2e-5,abs=1e-9)


def test_missing_history_always_returns_image_and_has_finite_training_gradient():
    p=np.full((5,10),.01);p[:,4]=.91;p/=p.sum(1,keepdims=True)
    e=make_evidence(p,ObservedHistory([]));b=batch(e,44444)
    gate=torch.tensor([.7],requires_grad=True)
    power=torch.ones((1,5),requires_grad=True)
    scores,truth_log,w=posterior(b,gate,power)
    assert w.item()==0
    assert int(b['values'][0,scores[0].argmax()])==44444
    (-truth_log.mean()).backward()
    assert torch.isfinite(gate.grad).all() and torch.isfinite(power.grad).all()


def test_quality_uses_actual_wheel_location_and_rejects_wrong_input():
    x=np.tile(np.arange(96,dtype='uint8')[None,:,None],(24,1,3))
    frames=np.stack([x,x])
    a=wheel_quality(frames)
    frames[:, :,16:32]=255
    b=wheel_quality(frames)
    assert b[1,2]>a[1,2]
    assert np.array_equal(a[0],b[0])
    with pytest.raises(ValueError):wheel_quality(frames.astype('float32'))


def test_local_gates_and_scores_have_finite_gradients_with_wrong_history():
    rng=np.random.default_rng(3);p=rng.uniform(.01,1,(5,10));p/=p.sum(1,keepdims=True)
    e=make_evidence(p,ObservedHistory([80100,80200,80300,80400]))
    frames=np.full((5,24,96,3),100,dtype='uint8')
    glob,local=features(e,np.stack([p]*5),wheel_quality(frames),.3)
    model=LocalGate(len(glob),local.shape[1])
    b=batch(e,12345)
    g,wheels,power=model(torch.tensor(glob[None]),torch.tensor(local[None]),torch.tensor([.3]),torch.tensor([1.]))
    assert ((wheels>0)&(wheels<1)).all()
    assert torch.allclose(power,torch.ones_like(power))
    scores,truth_log,_=posterior(b,g,power)
    (-truth_log.mean()).backward()
    assert all(v.grad is None or torch.isfinite(v.grad).all() for v in model.parameters())
    assert int(b['values'][0,scores[0].argmax()]) in set(e.values)|{e.image_value}
