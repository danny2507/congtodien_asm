import numpy as np
import copy
import hashlib
import pytest
import torch
from meterread.models.pretrained_sr import OfficialX2RRDB
from meterread.training.realesrgan import AdaptedHead,task_sample,masked_kl,HEAD_LAYERS
from meterread.training.super_resolution import SRDataset


def test_split_head_exactly_reproduces_original_network_and_freezes_backbone():
    model=OfficialX2RRDB(width=8,blocks=1,growth=4).eval()
    for p in model.parameters():p.requires_grad_(False)
    image=torch.rand(2,3,12,32)
    with torch.no_grad():features=model.extract_features(image);original=model(image)
    head=AdaptedHead(model)
    torch.testing.assert_close(head(features),original,rtol=0,atol=0)
    assert all(any(name.startswith(layer+'.') for layer in HEAD_LAYERS) for name,_ in head.named_parameters())
    output=head(features);output.square().mean().backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in head.parameters())
    assert all(p.grad is None for p in model.parameters())


def test_task_adaptation_preserves_six_labels_and_masks_only_neutral_sixth_slot():
    data=SRDataset(size=2,seed=17,image_hw=(48,192),n_int=6,n_dec=0,n_frames=3)
    five=task_sample(data,0,level=0);six=task_sample(data,1,level=0)
    assert list(five['digits'][:5])==list(data.sample(0)['digits'][:5])
    assert five['digits'][-1]==-100 and (six['digits']>=0).all()
    assert len(five['lr_frames'])==3 and five['lr_frames'][0].shape==(24,96,3)
    assert np.unique(five['hr'][:,160:].reshape(-1,3),axis=0).shape[0]==1
    assert all(np.array_equal(five['lr_frames'][0],f) for f in five['lr_frames'])


def test_distillation_does_not_learn_unobserved_padding_label():
    student=torch.randn(2,6,10,requires_grad=True);target=torch.randn(2,6,10)
    labels=torch.randint(0,10,(2,6));labels[:,-1]=-100
    loss=masked_kl(student,target,labels);loss.backward()
    assert torch.equal(student.grad[:,-1],torch.zeros_like(student.grad[:,-1]))
    assert student.grad[:,:5].abs().sum()>0


def test_adapter_checkpoint_roundtrip_and_wrong_base_rejection(tmp_path,monkeypatch):
    import meterread.training.realesrgan as module
    base=OfficialX2RRDB(width=8,blocks=1,growth=4).eval();head=AdaptedHead(base).eval()
    with torch.no_grad():head.conv_last.bias.add_(.02)
    original=tmp_path/'original.pth';original.write_bytes(b'test pretrained base')
    ck={'head_state':head.state_dict(),'base_checkpoint':'original.pth',
        'base_sha256':hashlib.sha256(original.read_bytes()).hexdigest()}
    path=tmp_path/'adapter.pt';torch.save(ck,path)
    monkeypatch.setattr(module,'ROOT',tmp_path)
    monkeypatch.setattr(module,'load_official_x2',lambda path,device:copy.deepcopy(base))
    restored,_=module.load_adapted(path)
    x=torch.rand(1,3,12,32)
    torch.testing.assert_close(restored(x),head(base.extract_features(x)),rtol=0,atol=0)
    original.write_bytes(b'different pretrained base')
    with pytest.raises(ValueError,match='base changed'):module.load_adapted(path)
