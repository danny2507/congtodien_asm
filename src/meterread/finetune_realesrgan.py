"""Small, matched pixel/OCR-guided tail adaptations of official Real-ESRGAN.

Frozen official RRDB features and frozen OCR isolate the SR adaptation. Both
heads start from identical pretrained weights and see identical batches/frames.
Only train/validation render and real-glyph compositions are used for fitting.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader,Dataset
from .degrade.pipeline import Plan,Step,apply_plan
from .evaluate_sr import sha256
from .models.pretrained_sr import load_official_x2
from .models.recognizer import load_recognizer
from .train import seed_everything
from .train_sr import make_sr_datasets,image_tensor

ROOT=Path(__file__).resolve().parents[2]
HEAD_LAYERS=('conv_up1','conv_up2','conv_hr','conv_last')


class AdaptedHead(nn.Module):
    def __init__(self,model):
        super().__init__()
        for name in HEAD_LAYERS:setattr(self,name,copy.deepcopy(getattr(model,name)))
        for p in self.parameters():p.requires_grad_(True)

    def forward(self,x):
        x=F.leaky_relu(self.conv_up1(F.interpolate(x,scale_factor=2,mode='nearest')),.2)
        x=F.leaky_relu(self.conv_up2(F.interpolate(x,scale_factor=2,mode='nearest')),.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(x),.2)).clamp(0,1)


def task_sample(dataset,index,n_frames=3,level=None):
    row=dataset.sample(index,level=level,n_frames=n_frames)
    hr=row['hr'].copy();labels=np.asarray(row['digits']).copy()
    if index%2==0:
        width=hr.shape[1]*5//6;hr[:,width:]=np.median(hr[:,:width].reshape(-1,3),axis=0).astype('uint8')
        labels[-1]=-100
        plan=Plan(row['plan']['level'],[Step(**s) for s in row['plan']['steps']])
        frames=[cv2.resize(apply_plan(hr,plan,k),(96,24),interpolation=cv2.INTER_AREA) for k in range(n_frames)]
    else:frames=row['lr_frames']
    return {'hr':hr,'lr_frames':frames,'digits':labels,'sample_id':row['sample_id'],'level':row['level']}


class TaskDataset(Dataset):
    def __init__(self,data):self.data=data;self.epoch=0
    def __len__(self):return len(self.data)
    def __getitem__(self,index):
        row=task_sample(self.data,index)
        return {'hr':image_tensor(row['hr']),'lr':image_tensor(row['lr_frames'][self.epoch%3]),
                'digits':torch.from_numpy(row['digits']),'sample_id':row['sample_id']}


def masked_kl(student,target,labels,temperature=2.):
    loss=F.kl_div(F.log_softmax(student.float()/temperature,-1),F.softmax(target.float()/temperature,-1),reduction='none').sum(-1)*temperature**2
    return loss[labels>=0].mean()


@torch.inference_mode()
def validate(base,heads,ocr,loader,device):
    sums={name:dict(exact=0,digits=0,n=0,slots=0,ce=0.,l1=0.) for name in heads}
    for batch in loader:
        lr=batch['lr'].to(device);hr=batch['hr'].to(device);labels=batch['digits'].to(device)
        features=base.extract_features(lr)
        for name,head in heads.items():
            output=base.reconstruct(features) if head is None else head(features)
            logits=ocr(output);valid=labels>=0;same=logits.argmax(-1)==labels
            m=sums[name];m['n']+=len(labels);m['slots']+=int(valid.sum());m['exact']+=int((same|~valid).all(1).sum())
            m['digits']+=int((same&valid).sum());m['ce']+=float(F.cross_entropy(logits.flatten(0,1),labels.flatten()))*len(labels)
            m['l1']+=float(F.l1_loss(output,hr))*len(labels)
    return {name:{'n':m['n'],'exact_accuracy':m['exact']/m['n'],'digit_accuracy':m['digits']/m['slots'],
                  'ce':m['ce']/m['n'],'l1':m['l1']/m['n']} for name,m in sums.items()}


def load_adapted(path,device='cpu'):
    ck=torch.load(path,map_location='cpu',weights_only=False)
    base_path=ROOT/ck['base_checkpoint']
    if sha256(base_path)!=ck['base_sha256']:raise ValueError('Pretrained base changed')
    model=load_official_x2(base_path,device)
    for name in HEAD_LAYERS:
        prefix=name+'.';state={k[len(prefix):]:v for k,v in ck['head_state'].items() if k.startswith(prefix)}
        getattr(model,name).load_state_dict(state)
    model.eval();return model,ck


def audit_data(datasets):
    result={};pixels=[]
    for split,data in zip(('train','val','test'),datasets):
        manifests=[d for d in getattr(data,'datasets',[data]) if d.rows is not None]
        rows=[row for d in manifests for row in d.rows]
        if any('dbortnik' not in r.get('source_family','') for r in rows):raise ValueError('This experiment fits render/glyph data only')
        digests=set(h for row in rows for h in json.loads(row.get('source_pixel_sha256','[]')))
        pixels.append(digests)
        result[split]={'size':len(data),'manifest_images':len(rows),'render_images':len(data)-len(rows),
                       'glyph_pixel_sha256':sorted(digests),'sample_ids':[str(r['image']) for r in rows]}
    for i,a in enumerate(pixels):
        for b in pixels[i+1:]:
            if a&b:raise ValueError('Raw glyph pixels overlap across train/validation/test')
    return result


def train(config,out,device):
    if out.exists():raise ValueError('Choose a new run output; existing runs are preserved')
    out.mkdir(parents=True);seed_everything(config['seed']);torch.set_num_threads(4)
    (out/'config.json').write_text(json.dumps(config,indent=2))
    datasets=make_sr_datasets(config);audit=audit_data(datasets)
    audit.update({'real_test_sources_excluded':['yamaton','Quanhui'],'data_seed':config['data_seed'],
                  'training_source':'Real glyph compositions + rendered counters; no whole real-meter test crops',
                  'manifests_sha256':sha256(ROOT/config['data']['manifest'])})
    (out/'data_provenance.json').write_text(json.dumps(audit,indent=2))
    train_data=TaskDataset(datasets[0]);val_data=TaskDataset(datasets[1])
    base=load_official_x2(ROOT/config['base_checkpoint'],device)
    ocr,_=load_recognizer(ROOT/config['recognizer_checkpoint'],device)
    for p in ocr.parameters():p.requires_grad_(False)
    heads={name:AdaptedHead(base).to(device) for name in ('pixel','ocr_guided')}
    optimizers={name:torch.optim.Adam(head.parameters(),lr=config['training']['lr'],betas=(.9,.99)) for name,head in heads.items()}
    args=dict(batch_size=config['batch_size'],num_workers=0,pin_memory=device.startswith('cuda'))
    val_loader=DataLoader(val_data,shuffle=False,**args)
    baseline=validate(base,{'pretrained':None},ocr,val_loader,device)['pretrained']
    protocol={'base_checkpoint':config['base_checkpoint'],'base_sha256':sha256(ROOT/config['base_checkpoint']),
              'recognizer_checkpoint':config['recognizer_checkpoint'],'recognizer_sha256':sha256(ROOT/config['recognizer_checkpoint']),
              'trainable_layers':HEAD_LAYERS,'trainable_parameters':sum(p.numel() for p in heads['pixel'].parameters()),
              'total_sr_parameters':sum(p.numel() for p in base.parameters()),'ocr_frozen':True,'rrdb_backbone_frozen':True,
              'pretrained_validation':baseline,'selection':'Best validation exact, then lower CE; excludes real meter labels',
              'five_six_wheel_mixture':'Even sample IDs: five labelled wheels + unscored neutral slot; odd IDs: six integer wheels',
              'new_adversarial_training':False,'code_sha256':sha256(__file__),'config_sha256':sha256(out/'config.json')}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2));print(json.dumps({'event':'start',**protocol}),flush=True)
    best={name:(-1.,float('-inf')) for name in heads};log=[];started=time.time()
    for epoch in range(config['training']['epochs']):
        train_data.epoch=epoch
        loader=DataLoader(train_data,shuffle=True,generator=torch.Generator().manual_seed(config['seed']+epoch),**args)
        sums={name:[] for name in heads}
        for step,batch in enumerate(loader):
            lr=batch['lr'].to(device);hr=batch['hr'].to(device);labels=batch['digits'].to(device)
            with torch.no_grad():
                features=base.extract_features(lr);anchor=base.reconstruct(features);teacher=ocr(hr)
            for name,head in heads.items():
                optimizer=optimizers[name];optimizer.zero_grad(set_to_none=True)
                output=head(features);l1=F.l1_loss(output,hr)
                loss=l1
                if name=='ocr_guided':
                    with torch.backends.cudnn.flags(enabled=False):logits=ocr(output)
                    ce=F.cross_entropy(logits.flatten(0,1),labels.flatten())
                    kl=masked_kl(logits,teacher,labels)
                    loss=loss+config['training']['lambda_ocr']*ce+config['training']['lambda_kl']*kl+config['training']['lambda_anchor']*F.l1_loss(output,anchor)
                if not torch.isfinite(loss):raise ValueError('Nonfinite fine-tuning loss')
                loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),1.);optimizer.step();sums[name].append(float(loss.detach()))
            if (step+1)%20==0:print(f'Epoch {epoch+1}: batch {step+1}/{len(loader)}, {time.time()-started:.1f}s',flush=True)
        metrics=validate(base,heads,ocr,val_loader,device)
        for name,head in heads.items():
            rank=(metrics[name]['exact_accuracy'],-metrics[name]['ce'])
            if rank>best[name]:
                best[name]=rank
                torch.save({'head_state':{k:v.detach().cpu() for k,v in head.state_dict().items()},
                    'base_checkpoint':config['base_checkpoint'],'base_sha256':protocol['base_sha256'],
                    'recognizer_sha256':protocol['recognizer_sha256'],'branch':name,'epoch':epoch+1,
                    'validation':metrics[name],'config':config,'protocol_sha256':sha256(out/'protocol.json')},out/f'{name}.pt')
        row={'epoch':epoch+1,'training_loss':{n:float(np.mean(v)) for n,v in sums.items()},'validation':metrics,'elapsed_seconds':time.time()-started}
        log.append(row);(out/'training.json').write_text(json.dumps(log,indent=2));print(json.dumps(row),flush=True)
    if any(p.grad is not None for p in base.parameters()) or any(p.grad is not None for p in ocr.parameters()):raise ValueError('Frozen base/OCR received gradients')
    assert sha256(ROOT/config['base_checkpoint'])==protocol['base_sha256']
    result={'pretrained_validation':baseline,'selected':{name:{'epoch':torch.load(out/f'{name}.pt',weights_only=False)['epoch'],
              'validation':torch.load(out/f'{name}.pt',weights_only=False)['validation'],'sha256':sha256(out/f'{name}.pt')} for name in heads},
            'train_size':len(train_data),'validation_size':len(val_data),'epochs':config['training']['epochs'],
            'trainable_parameters':protocol['trainable_parameters'],'wall_seconds':time.time()-started,
            'peak_vram_mb':torch.cuda.max_memory_allocated()/2**20 if device.startswith('cuda') else 0,
            'base_and_ocr_frozen':True}
    (out/'training_summary.json').write_text(json.dumps(result,indent=2));print('Fine-tuning complete',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/realesrgan_finetune.json')
    p.add_argument('--output',default='runs/realesrgan_finetune');p.add_argument('--device',default='cuda')
    args=p.parse_args();train(json.loads(Path(args.config).read_text()),Path(args.output),args.device)


if __name__=='__main__':main()
