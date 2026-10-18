"""Disjoint rooms, paired localized corruptions and counterfactual ledgers."""
from __future__ import annotations
import copy
from dataclasses import asdict
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from meterread.datasets.history import profile,rng_for_v2
from meterread.degrade.pipeline import degrade
from meterread.degrade import ops
from meterread.history.sim import ObservedHistory,make_case
from meterread.history.gate import make_evidence
from meterread.history.gate_v2 import gate_transform
from meterread.history.local_gate import features,pack_evidence
from meterread.methods.history import HistoryFusion
from meterread.preprocessing.images import to_tensor,sha256
from meterread.preprocessing.wheel_quality import wheel_quality
from meterread.models.recognizer import load_recognizer
from meterread.models.superres import load_superres
from meterread.synth.render import random_strip


SPLIT_SEEDS={'train':2026101801,'validation':2026101802,'test':2026101803,'stress':2026101804}


def histories(row,split,index):
    clean=ObservedHistory(**row['history']); clean.errors=[]
    yield 'clean',clean
    rng=np.random.default_rng([SPLIT_SEEDS[split],index,77])
    near=copy.deepcopy(clean)
    offset=float(rng.choice([-200,-100,-30,30,100,200]))
    near.readings=[max(0.,v+offset) if v is not None else None for v in near.readings]
    yield 'near_wrong_room',near
    other,_,_=make_case(rng,n_hist=len(clean.readings),scenario='clean')
    other.errors=[]
    yield 'unrelated_history',other
    if split=='stress':
        stale=copy.deepcopy(clean)
        stale.readings[-min(len(stale.readings)-1,6):]=[None]*min(len(stale.readings)-1,6)
        yield 'stale_history',stale
    else:
        yield 'none',ObservedHistory([])


class LocalGateDataset(Dataset):
    """NPZ feature/candidate cache; all variants retain source-room metadata."""
    def __init__(self,root,split):
        root=Path(root)
        self.manifest=json.loads((root/f'{split}.manifest.json').read_text())
        if sha256(root/f'{split}.npz')!=self.manifest['cache_sha256']:
            raise ValueError('Local gate cache integrity mismatch')
        if sha256(root/f'{split}.jsonl')!=self.manifest['rows_sha256']:
            raise ValueError('Local gate rows integrity mismatch')
        self.arrays=dict(np.load(root/f'{split}.npz'))
        self.rows=[json.loads(s) for s in (root/f'{split}.jsonl').read_text().splitlines()]
        if len(self.rows)!=len(self.arrays['global']):raise ValueError('Cache row mismatch')

    def __len__(self):return len(self.rows)

    def __getitem__(self,index):return {k:torch.as_tensor(v[index]) for k,v in self.arrays.items()}


@torch.inference_mode()
def generate(root,split,rooms,device='cuda',selection_hash=None):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    manifest=root/f'{split}.manifest.json'
    if manifest.exists():
        old=json.loads(manifest.read_text())
        if old['rooms']!=rooms or old['selection_sha256_before_generation']!=selection_hash:
            raise ValueError('Existing data uses another protocol')
        return LocalGateDataset(root,split)
    if split in ('test','stress') and selection_hash is None:
        raise ValueError('Freeze model selection before generating holdout')
    base=HistoryFusion('learned_soft',gate_run='runs/history_gate_confirmed',rejection_threshold=None)
    branch=Path('runs/sr_joint_mixed')
    rec,_=load_recognizer(branch/'recognizer_nongan.pt',device)
    sr,_=load_superres(branch/'sr_nongan.pt',device)
    temperature=base.selection['ocr_temperature']
    arrays=None;rows=[];started=time.time();seed=SPLIT_SEEDS[split]
    if device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    for i in range(rooms):
        # Use the clean simulation profile for every counterfactual group.
        # index multiple of 72 selects clean in the existing twelve-family generator.
        row=profile('validation',i*72,seed)
        row['room_id']=f'local:{seed}:{i:06d}'
        row['id']=row['room_id']; row['split']=split
        strip=random_strip(rng_for_v2('validation',i,2,seed),5,1,(48,192),.3,value_tenths=row['truth_tenths'])
        kind='motion_blur' if split=='stress' else ('glare' if i%2==0 else 'defocus')
        level=1+(i//2)%5
        # Same background camera degradation and frame seeds for the two locations.
        common,_=degrade(strip.image,(i%3),rng_for_v2('validation',i,3,seed),n_frames=5,
                         only=['cheap_phone'])
        standard,_=degrade(strip.image,i%6,rng_for_v2('validation',i,4,seed),n_frames=5)
        views=[('standard',-1,i%6,standard)]
        for position in (i%5,(i+2)%5):
            altered=[]
            for frame,img in enumerate(common):
                x=img.copy();left,right=position*32,(position+1)*32
                rng=np.random.default_rng([seed,i,991,frame if kind=='motion_blur' else 0])
                patch=x[:,left:right].astype('float32')/255
                x[:,left:right]=(ops.OPS[kind](patch,level,rng)*255+.5).clip(0,255).astype('uint8')
                altered.append(x)
            views.append((kind,position,level,altered))
        lr=[[cv2.resize(im,(96,24),interpolation=cv2.INTER_AREA) for im in images] for _,_,_,images in views]
        logits=rec(sr(to_tensor([im for view in lr for im in view],device)))[:,:5].cpu().numpy().reshape(3,5,5,10)
        frame_prob=torch.tensor(logits/temperature).softmax(-1).numpy()
        probabilities=torch.tensor(logits.sum(1)/temperature).softmax(-1).numpy()
        variants=list(histories(row,split,i))
        for vi,(attack,position,severity,_) in enumerate(views):
            quality=wheel_quality(lr[vi])
            for scenario,hist in variants:
                e=make_evidence(probabilities[vi],hist,frame_prob[vi])
                from meterread.history.gate_v2 import candidate_features
                name=base.selection['selected']['name'];spec=base.specs[name]['transform']
                raw=base._raw(name,candidate_features(e)[None])
                g=float(gate_transform(raw,spec['temperature'],spec['bias'])[0]*spec['ceiling']) if e.has_history else 0.
                glob,local=features(e,frame_prob[vi],quality,g)
                data={**pack_evidence(e,row['truth_kwh']),'global':glob,'local':local,'base_gate':g,
                      'truth':row['truth_kwh'],'image_prediction':e.image_value,'counterfactual':scenario!='clean'}
                if arrays is None:
                    arrays={k:np.empty((rooms*12,*np.shape(v)),dtype=np.asarray(v).dtype) for k,v in data.items()}
                index=len(rows)
                for k,v in data.items():arrays[k][index]=v
                rows.append({'id':f'{row["room_id"]}:view{vi}:{scenario}',
                             'room_id':row['room_id'],'view_id':f'{row["room_id"]}:view{vi}',
                             'scenario':scenario,'attack':attack,'position_audit_only':position,'level':severity,
                             'truth':row['truth_kwh'],'history':asdict(hist)})
            if i<2:
                examples=root/'examples'/f'{split}_{i:04d}_view{vi}'
                examples.mkdir(parents=True,exist_ok=True)
                for j,img in enumerate(lr[vi]):cv2.imwrite(str(examples/f'frame{j}.png'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
        if (i+1)%64==0:print(f'{split}: {i+1}/{rooms} rooms, {time.time()-started:.1f}s',flush=True)
    np.savez_compressed(root/f'{split}.npz',**arrays)
    (root/f'{split}.jsonl').write_text(''.join(json.dumps(r,sort_keys=True)+'\n' for r in rows),encoding='utf8')
    meta={'rooms':rooms,'records':len(rows),'split':split,'seed':seed,
          'selection_sha256_before_generation':selection_hash,'temperature':temperature,
          'checkpoint_hashes':{n:sha256(branch/n) for n in ('recognizer_nongan.pt','sr_nongan.pt')},
          'frozen_scalar_selection_sha256':sha256(Path('runs/history_gate_confirmed/selection.json')),
          'cache_sha256':sha256(root/f'{split}.npz'),'rows_sha256':sha256(root/f'{split}.jsonl'),
          'image_quality_source':'observable LR only; attack kind/position/level excluded from features',
          'cuda_peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20 if device.startswith('cuda') else 0.,
          'seconds':time.time()-started}
    manifest.write_text(json.dumps(meta,indent=2))
    del sr,rec
    if device.startswith('cuda'):torch.cuda.empty_cache()
    print(f'{split}: complete {len(rows)} records, {meta["seconds"]:.1f}s',flush=True)
    return LocalGateDataset(root,split)
