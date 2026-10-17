import numpy as np
import pytest
import torch
import torch.nn.functional as F
from meterread.evaluation.super_resolution import adapt_counter_crop,validate_label,decode,image_quality,predict,stratified_indices


def test_five_wheel_geometry_adapter_never_fabricates_sixth_label():
    image=np.full((30,90,3),80,dtype=np.uint8)
    adapted=adapt_counter_crop(image,'00123',(24,96),6)
    assert adapted.shape==(24,96,3)
    logits=torch.full((6,10),-20.)
    for i,digit in enumerate([0,0,1,2,3,9]): logits[i,digit]=20
    prediction,confidence,accuracy=decode(logits,'00123',1.)
    assert prediction=='00123'
    assert accuracy==1.
    assert confidence>.999
    with pytest.raises(ValueError,match='5- or 6-digit'):
        validate_label('123')


def test_true2x_superres_shape_and_gradient():
    from meterread.models.superres import SmallRRDBSR
    model=SmallRRDBSR(upscale=2,base=8,blocks=1,growth=4)
    x=torch.rand(1,3,12,32,requires_grad=True)
    out=model(x)
    assert out.shape==(1,3,24,64)
    assert torch.allclose(out,F.interpolate(x,scale_factor=2,mode='bicubic',align_corners=False).clamp(0,1))
    assert torch.isfinite(out).all()
    assert out.min()>=0 and out.max()<=1
    out.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_quality_requires_matching_clean_target():
    image=np.zeros((12,24,3),dtype=np.uint8)
    psnr,ssim=image_quality(image,image)
    assert psnr=='inf' and ssim==pytest.approx(1.)
    with pytest.raises(ValueError,match='matching'):
        image_quality(image,image[:6])


class DummySR(torch.nn.Module):
    def forward(self,x): return F.interpolate(x,scale_factor=2,mode='bicubic',align_corners=False).clamp(0,1)


class DummyOCR(torch.nn.Module):
    def forward(self,x):
        values=torch.arange(60,dtype=x.dtype,device=x.device).reshape(1,6,10)
        return values.expand(len(x),-1,-1)


def test_five_frame_fusion_is_logit_sum_and_actual_single_has_no_fake_burst():
    frame=np.full((12,32,3),100,dtype=np.uint8)
    bundle={'recognizer':DummyOCR(),'sr_nongan':DummySR(),'sr_gan':DummySR()}
    scores,_,images=predict({'lr_frames':[frame]*5},bundle,'cpu')
    assert torch.equal(scores['SR_GAN_5frame'],scores['SR_GAN']*5)
    scores,_,_=predict({'lr_frames':[frame]},bundle,'cpu',allow_burst=False)
    assert all('_5frame' not in method for method in scores)
    assert images['SR_GAN'].shape==(24,64,3)


def test_optional_external_sr_uses_same_fixed_ocr_and_five_frame_logit_sum():
    frame=np.full((12,32,3),100,dtype=np.uint8)
    bundle={'recognizer':DummyOCR(),'sr_nongan':DummySR(),'sr_gan':DummySR(),'pretrained_x2':DummySR()}
    scores,_,images=predict({'lr_frames':[frame]*5},bundle,'cpu')
    assert torch.equal(scores['RealESRGAN_x2plus'],scores['Bicubic'])
    assert torch.equal(scores['RealESRGAN_x2plus_5frame'],scores['RealESRGAN_x2plus']*5)
    assert images['RealESRGAN_x2plus'].shape==(24,64,3)


def test_sr_checkpoint_roundtrip(tmp_path):
    from meterread.models.superres import SmallRRDBSR,load_superres
    args={'upscale':2,'base':8,'blocks':1,'growth':4}
    model=SmallRRDBSR(**args).eval()
    with torch.no_grad(): model.out.weight.normal_(0,.01)
    path=tmp_path/'sr.pt'
    torch.save({'model_args':args,'G':model.state_dict()},path)
    loaded,checkpoint=load_superres(path)
    image=torch.rand(1,3,12,32)
    assert torch.allclose(model(image),loaded(image))
    assert checkpoint['model_args']==args


def test_sr_dataset_actual2x_and_shared_content():
    from meterread.training.super_resolution import SRDataset
    dataset=SRDataset(size=2,image_hw=(32,96),seed=97,split='test',cache=False)
    clean=dataset.sample(0,level=0,n_frames=5)
    noisy=dataset.sample(0,level=3,n_frames=5)
    assert clean['hr'].shape==(32,96,3)
    assert len(noisy['lr_frames'])==5
    assert all(frame.shape==(16,48,3) for frame in noisy['lr_frames'])
    assert np.array_equal(clean['hr'],noisy['hr'])
    assert np.array_equal(clean['digits'],noisy['digits'])


def test_manifest_group_leakage_is_rejected(tmp_path):
    import csv
    from meterread.training.super_resolution import make_sr_datasets
    path=tmp_path/'manifest.csv'
    with path.open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=['image','label','split','group_id'])
        writer.writeheader()
        for split in ['train','val','test']:
            writer.writerow({'image':'not_loaded.png','label':'001234','split':split,'group_id':'same_meter'})
    config={'data':{'manifest':str(path),'train_size':1,'val_size':1,'test_size':1,
                    'image_hw':[32,96],'n_int':5,'n_dec':1}}
    with pytest.raises(ValueError,match='group_id overlap'):
        make_sr_datasets(config)


def test_mixed_cap_includes_each_source_and_full_cap_preserves_every_index():
    class Part:
        def __init__(self,size,rows=None): self.size=size;self.rows=rows
        def __len__(self): return self.size
    class Mixed:
        datasets=[Part(256,[{'source_family':'glyphs'}]*256),Part(128)]
        def __len__(self): return 384
    indices=stratified_indices(Mixed(),128)
    assert len(indices)==len(set(indices))==128
    assert sum(i<256 for i in indices)==64
    assert sum(i>=256 for i in indices)==64
    assert set(stratified_indices(Mixed(),384))==set(range(384))


def test_joint_ocr_guidance_backpropagates_without_teacher_or_frozen_ocr_grads():
    from meterread.training.super_resolution import freeze,guidance_losses
    class TinyOCR(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone=torch.nn.Sequential(torch.nn.Conv2d(3,4,3,padding=1),torch.nn.ReLU())
            self.head=torch.nn.Linear(4,10)
        def forward(self,x):
            features=F.adaptive_avg_pool2d(self.backbone(x),(1,6)).squeeze(2).transpose(1,2)
            return self.head(features)
    student=TinyOCR()
    teacher=freeze(TinyOCR())
    perceptual=freeze(TinyOCR())
    restored=torch.rand(2,3,12,32,requires_grad=True)
    hr=torch.rand(2,3,12,32)
    labels=torch.randint(0,10,(2,6))
    recognition,features,kl=guidance_losses(restored,hr,labels,student,teacher,perceptual)
    (recognition+features+kl).backward()
    assert restored.grad is not None and restored.grad.abs().sum()>0
    assert student.head.weight.grad is not None and student.head.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in teacher.parameters())
    assert all(p.grad is None for p in perceptual.parameters())


def test_teacher_ema_updates_parameters_float_buffers_and_copies_integer_counter():
    from meterread.training.super_resolution import ema_update
    teacher=torch.nn.BatchNorm1d(2)
    student=torch.nn.BatchNorm1d(2)
    with torch.no_grad():
        for parameter in teacher.parameters(): parameter.zero_()
        for parameter in student.parameters(): parameter.fill_(2.)
        for buffer in teacher.buffers(): buffer.zero_()
        for buffer in student.buffers(): buffer.fill_(2. if buffer.is_floating_point() else 7)
    ema_update(teacher,student,.75)
    assert all(torch.allclose(p,torch.full_like(p,.5)) for p in teacher.parameters())
    assert torch.allclose(teacher.running_mean,torch.full_like(teacher.running_mean,.5))
    assert torch.allclose(teacher.running_var,torch.full_like(teacher.running_var,.5))
    assert teacher.num_batches_tracked.item()==7
