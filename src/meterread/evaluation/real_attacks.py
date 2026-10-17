"""Attack real counter crops before resizing, keeping historical L0 identical.

All 118 original photos remain test-only. Single-operation and combined attacks
are evaluated on one frame; combined attacks also have an artificial 5-frame
burst. Existing validation-only temperatures are reused without real-label fits.
"""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
from collections import defaultdict
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from meterread.degrade.pipeline import ORDER, degrade
from meterread.evaluation.super_resolution import decode, load_bundle, summary_metrics
from meterread.preprocessing.images import adapt_counter_crop, sha256, to_tensor, validate_label
from meterread.preprocessing.enhancement import enhance

ROOT=PROJECT_ROOT
MANIFESTS={'yamaton':'data/processed/extra_yamaton/manifest.csv','quanhui':'data/processed/real_water/manifest.csv'}


def originals(limit=None):
    for dataset,manifest in MANIFESTS.items():
        with (ROOT/manifest).open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
        rows=[r for r in rows if r.get('split','test')=='test']
        if limit:rows=rows[:limit]
        for i,row in enumerate(rows):
            label=validate_label(row.get('text') or row['label'])
            path=Path(row['image']);path=path if path.is_absolute() else ROOT/path
            image=np.asarray(Image.open(path).convert('RGB'))
            if row.get('crop_box'):
                x0,y0,x1,y1=map(int,json.loads(row['crop_box']));image=image[y0:y1,x0:x1]
            yield {'dataset':dataset,'source_id':f'{dataset}:{i:04d}','source_index':i,'source_image':str(path.relative_to(ROOT)),
                   'source_sha256':sha256(path),'truth':label,'image':image,'label_length':len(label),
                   'manifest':manifest,'capture_group':row.get('group_id','unknown')}


def attack_seed(source_id,attack,seed=2026101701):
    return int.from_bytes(hashlib.sha256(f'{seed}:{source_id}:{attack}'.encode()).digest()[:8],'little')


def attack_case(original,attack,level,frames=1,seed=2026101701):
    if attack not in ('baseline','combined',*ORDER):raise ValueError('Unknown real-photo attack')
    if (attack=='baseline') != (level==0):raise ValueError('Only baseline uses level zero')
    if frames not in (1,5):raise ValueError('Expected one or five artificial frames')
    attack_rng_seed=attack_seed(original['source_id'],attack,seed)
    only=None if attack in ('baseline','combined') else [attack]
    native,plan=degrade(original['image'],level,np.random.default_rng(attack_rng_seed),n_frames=frames,only=only)
    lr=[adapt_counter_crop(image,original['truth'],(24,96)) for image in native]
    case={k:v for k,v in original.items() if k!='image'}
    case.update(case_id=f'{original["source_id"]}:{attack}:L{level}',attack=attack,level=level,
                seed=attack_rng_seed,plan=plan.to_dict(),native_hw=list(original['image'].shape[:2]),
                label_length=len(original['truth']),generated_frames=frames,
                burst_kind='artificial_degradation_same_real_crop' if frames>1 else 'single_real_crop_with_synthetic_attack')
    return case,native,lr


def save_png(path,image):
    path.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(path),cv2.cvtColor(image,cv2.COLOR_RGB2BGR)):raise IOError(path)


def materialize(out,limit=None,seed=2026101701,device='cuda'):
    out.mkdir(parents=True,exist_ok=True)
    path=out/'manifest.jsonl'
    if path.exists():raise ValueError('Attack manifest already exists; use --reuse-data or a new data directory')
    count=0;source_counts=defaultdict(int);started=time.time()
    with path.open('w',encoding='utf-8') as f:
        for original in originals(limit):
            source_counts[original['dataset']]+=1
            specifications=[('baseline',0,5)]+[(attack,level,5 if attack=='combined' else 1)
                           for attack in [*ORDER,'combined'] for level in range(1,6)]
            for attack,level,frames in specifications:
                case,native,lr=attack_case(original,attack,level,frames,seed)
                sub=Path(original['dataset'])/f'{original["source_index"]:04d}'/f'{attack}_L{level}'
                case['native_attacked_frame0']=str(sub/'native_0.png')
                save_png(out/case['native_attacked_frame0'],native[0])
                case['lr_frames']=[];case['lr_sha256']=[]
                for k,image in enumerate(lr):
                    rel=str(sub/f'lr_{k}.png');save_png(out/rel,image)
                    case['lr_frames'].append(rel);case['lr_sha256'].append(hashlib.sha256(image.tobytes()).hexdigest())
                case['native_frame0_pixels_sha256']=hashlib.sha256(native[0].tobytes()).hexdigest()
                f.write(json.dumps(case,ensure_ascii=False)+'\n');count+=1
            if sum(source_counts.values())%12==0:print(f'Attack generation: {sum(source_counts.values())} photos, {count} cases, {time.time()-started:.1f}s',flush=True)
    audit={'seed':seed,'source_counts':dict(source_counts),'cases':count,'manifest_sha256':sha256(path),
           'input_manifests':{name:{'path':p,'sha256':sha256(ROOT/p)} for name,p in MANIFESTS.items()},
           'operation_order':ORDER,'code_sha256':{p:sha256(ROOT/p) for p in ['src/meterread/evaluation/real_attacks.py','src/meterread/degrade/ops.py','src/meterread/degrade/pipeline.py']},
           'protocol':'Attack native-sized number crop, then adapt/pad and resize to 24x96. No history. Baseline L0 is exactly the original real evaluation input.',
           'source_photos':dict(source_counts),'test_only':True,'five_frame_scope':['baseline','combined'],
           'artificial_burst':True,'psnr_ssim_reported':False}
    (out/'provenance.json').write_text(json.dumps(audit,indent=2));print(f'Attack dataset complete: {count} cases',flush=True)


@torch.inference_mode()
def predict_frames(frames,fixed,joint,device):
    lr=to_tensor(frames,device)
    variants={};up=F.interpolate(lr,scale_factor=2,mode='bicubic',align_corners=False).clamp(0,1)
    variants['Bicubic']=fixed['recognizer'](up).cpu()
    for name,key in [('SR_nonGAN','sr_nongan'),('SR_GAN','sr_gan'),('RealESRGAN_x2plus','pretrained_x2')]:
        variants[name]=fixed['recognizer'](fixed[key](lr)).cpu()
    for name,branch in [('Joint_nonGAN','nongan'),('Joint_GAN','gan')]:
        variants[name]=joint[f'recognizer_{branch}'](joint[f'sr_{branch}'](lr)).cpu()
    for kind in ('CLAHE','Unsharp'):
        image=to_tensor(enhance(frames,kind),device)
        image=F.interpolate(image,scale_factor=2,mode='bicubic',align_corners=False).clamp(0,1)
        variants[kind]=fixed['recognizer'](image).cpu()
    return {name+f'_{n}frame':logits[0] if n==1 else logits.sum(0)
            for name,logits in variants.items() for n in ([1,5] if len(frames)==5 else [1])}


def frozen_temperatures(fixed_audit,joint_audit):
    calibration={key:json.loads((ROOT/path).read_text()) for key,path in {
        'fixed':'runs/sr_mixed/sr_evaluation/calibration.json',
        'joint':'runs/sr_joint_mixed/sr_evaluation/calibration.json',
        'extra':'runs/additional_baselines/calibration.json'}.items()}
    for key,audit in [('fixed',fixed_audit),('joint',joint_audit)]:
        for name,meta in audit.items():
            if calibration[key]['checkpoint_sha256'][name]!=meta['sha256']:raise ValueError(f'{key} calibration model mismatch: {name}')
    temperatures={}
    for frames in (1,5):
        suffix='' if frames==1 else '_5frame'
        for method in ('Bicubic','SR_nonGAN','SR_GAN','RealESRGAN_x2plus'):
            temperatures[f'{method}_{frames}frame']=calibration['fixed']['temperatures'][method+suffix]
        for method,upstream in [('Joint_nonGAN','SR_nonGAN_student'),('Joint_GAN','SR_GAN_student')]:
            temperatures[f'{method}_{frames}frame']=calibration['joint']['temperatures'][upstream+suffix]
        for method in ('CLAHE','Unsharp'):
            temperatures[f'{method}_{frames}frame']=calibration['extra']['temperatures'][f'{method}_{frames}']
    return temperatures,calibration


def evaluate(data,out,device):
    if (out/'summary.json').exists():raise ValueError('Completed evaluation already exists; use a new output directory')
    out.mkdir(parents=True,exist_ok=True)
    provenance=json.loads((data/'provenance.json').read_text())
    if sha256(data/'manifest.jsonl')!=provenance['manifest_sha256']:raise ValueError('Attack manifest changed')
    configs=[json.loads((ROOT/p).read_text()) for p in ('configs/sr_mixed.json','configs/sr_joint_mixed.json')]
    fixed,audit=load_bundle(ROOT/'runs/sr_mixed',configs[0],device,ROOT/'data/pretrained/RealESRGAN_x2plus.pth')
    joint,joint_audit=load_bundle(ROOT/'runs/sr_joint_mixed',configs[1],device)
    temperatures,cal=frozen_temperatures(audit,joint_audit)
    (out/'calibration.json').write_text(json.dumps({'temperatures':temperatures,'selection':'Reused original synthetic/glyph validation calibration; no real-image label fitting.',
        'fixed_models':audit,'joint_models':joint_audit,'calibration_sources':{k:v.get('track_pixels_sha256',v.get('validation_digest')) for k,v in cal.items()}},indent=2))
    cases=[json.loads(line) for line in (data/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    rows=[];groups=defaultdict(list);started=time.time()
    with (out/'details.csv').open('w',newline='',encoding='utf-8') as f:
        writer=None
        for i,case in enumerate(cases):
            frames=[]
            for path,digest in zip(case['lr_frames'],case['lr_sha256']):
                image=np.asarray(Image.open(data/path).convert('RGB'))
                if hashlib.sha256(image.tobytes()).hexdigest()!=digest:raise ValueError('Attack pixels changed')
                frames.append(image)
            logits=predict_frames(frames,fixed,joint,device)
            for method,score in logits.items():
                pred,confidence,digit=decode(score,case['truth'],temperatures[method])
                row={'case_id':case['case_id'],'source_id':case['source_id'],'dataset':case['dataset'],
                     'attack':case['attack'],'level':case['level'],'method':method,'truth':case['truth'],
                     'prediction':pred,'exact':pred==case['truth'],'digit_accuracy':digit,'confidence':confidence,
                     'latency_ms':0.,'psnr_db':None,'ssim':None,'failure':None,'captured_frames':1,
                     'generated_frames_used':5 if method.endswith('_5frame') else 1}
                if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);rows.append(row);groups[case['dataset'],case['attack'],case['level'],method].append(row)
            if (i+1)%200==0:print(f'Evaluation: {i+1}/{len(cases)}, {time.time()-started:.1f}s',flush=True)
    summaries=[]
    for (dataset,attack,level,method),part in sorted(groups.items()):
        m=summary_metrics(part);m['mean_latency_ms']=None;m['median_latency_ms']=None
        summaries.append({'dataset':dataset,'attack':attack,'level':level,'method':method,**m})
    # Aggregate all types L1..L5, plus combined severities separately. No repeated L0 weighting.
    aggregate=defaultdict(list)
    for row in rows:
        if row['level']>0 and row['generated_frames_used']==1:aggregate[row['dataset'],'all_attacks',row['method']].append(row)
        if row['attack'] in ('baseline','combined'):aggregate[row['dataset'],'combined_L0_L5',row['method']].append(row)
    for (dataset,attack,method),part in sorted(aggregate.items()):
        m=summary_metrics(part);m['mean_latency_ms']=None;m['median_latency_ms']=None
        summaries.append({'dataset':dataset,'attack':attack,'level':-1,'method':method,**m})
    result={'cases':len(cases),'predictions':len(rows),'source_counts':provenance['source_counts'],
            'data_manifest_sha256':provenance['manifest_sha256'],'summary':summaries,'wall_seconds':time.time()-started,
            'scope':'Real source crops with added synthetic camera degradation. Five-frame results use artificial bursts. No real ledger or paired HR-quality metrics.'}
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(f'Complete: {len(cases)} attacked cases, {len(rows)} predictions',flush=True)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/processed/real_attacks')
    p.add_argument('--output',default='runs/real_attacks');p.add_argument('--limit',type=int)
    p.add_argument('--reuse-data',action='store_true');p.add_argument('--device',default='cuda')
    args=p.parse_args(argv);torch.set_num_threads(4)
    data=Path(args.data);out=Path(args.output)
    if not args.reuse_data:materialize(data,args.limit)
    evaluate(data,out,args.device)


if __name__=='__main__':main()
