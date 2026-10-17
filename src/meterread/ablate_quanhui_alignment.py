"""Freeze manual geometry before paired Quanhui crop/alignment diagnostics."""
from __future__ import annotations
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from torch.nn import functional as F
from .degrade.pipeline import Plan,Step,apply_plan
from .evaluate_sr import adapt_counter_crop,decode,sha256,to_tensor
from .models.recognizer import load_recognizer
from .models.superres import load_superres
from .models.pretrained_sr import load_official_x2
from .finetune_realesrgan import AdaptedHead

ROOT=Path(__file__).resolve().parents[2]
VARIANTS=('original','tight_axis','rectified','per_wheel','per_wheel_gray','per_wheel_5slot')
METHODS=('Bicubic','RealESRGAN','FT_pixel','FT_ocr','Joint_nonGAN','Native_reference')
ANNOTATIONS=ROOT/'data/metadata/quanhui_alignment.json'


def validate_geometry(record,shape):
    h,w=shape[:2];top=np.asarray(record['top'],dtype='float32');bottom=np.asarray(record['bottom'],dtype='float32')
    if top.shape!=(6,2) or bottom.shape!=(6,2):raise ValueError('Six boundary pairs required')
    for points in (top,bottom):
        if not np.isfinite(points).all() or (points<0).any() or (points[:,0]>=w).any() or (points[:,1]>=h).any():raise ValueError('Geometry outside original crop')
        if not (np.diff(points[:,0])>0).all():raise ValueError('Wheel boundaries must run left to right')
    if not (bottom[:,1]>top[:,1]).all():raise ValueError('Bottom must follow top')
    return top,bottom


def warp_quad(image,points,width,height):
    destination=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],dtype='float32')
    matrix=cv2.getPerspectiveTransform(np.asarray(points,dtype='float32'),destination)
    return cv2.warpPerspective(image,matrix,(width,height),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)


def align_native(image,record,variant):
    top,bottom=validate_geometry(record,image.shape)
    if variant=='original':return image.copy()
    if variant=='tight_axis':
        points=np.concatenate([top,bottom]);x0,y0=np.floor(points.min(0)).astype(int);x1,y1=np.ceil(points.max(0)).astype(int)
        return image[y0:y1+1,x0:x1+1].copy()
    height=max(2,round(np.mean(np.linalg.norm(bottom-top,axis=1))))
    width=max(10,round((np.linalg.norm(top[-1]-top[0])+np.linalg.norm(bottom[-1]-bottom[0]))/2))
    if variant=='rectified':return warp_quad(image,[top[0],top[-1],bottom[-1],bottom[0]],width,height)
    if variant not in ('per_wheel','per_wheel_gray','per_wheel_5slot'):raise ValueError('Unknown alignment')
    slot_width=max(2,round(width/5));tiles=[]
    for k in range(5):tiles.append(warp_quad(image,[top[k],top[k+1],bottom[k+1],bottom[k]],slot_width,height))
    result=np.concatenate(tiles,axis=1)
    if variant=='per_wheel_gray':result=cv2.cvtColor(cv2.cvtColor(result,cv2.COLOR_RGB2GRAY),cv2.COLOR_GRAY2RGB)
    return result


def make_inputs(native,record,variant):
    aligned=align_native(native,record,variant)
    if variant=='per_wheel_5slot':
        return aligned,cv2.resize(aligned,(96,24),interpolation=cv2.INTER_AREA),cv2.resize(aligned,(192,48),interpolation=cv2.INTER_AREA)
    return aligned,adapt_counter_crop(aligned,'00000',(24,96)),adapt_counter_crop(aligned,'00000',(48,192))


def prepare(out,limit=None):
    if out.exists():raise ValueError('Preserve existing ablations; choose a new output path')
    out.mkdir(parents=True)
    rows=list(csv.DictReader((ROOT/'data/processed/real_water/manifest.csv').open(encoding='utf-8-sig')))
    annotations=json.loads(ANNOTATIONS.read_text(encoding='utf-8'))
    geometry={r['index']:r for r in annotations['samples']}
    if set(geometry)!=set(range(len(rows))):raise ValueError('Annotation/source mismatch')
    attacks=[json.loads(l) for l in (ROOT/'data/processed/real_attacks/manifest.jsonl').read_text().splitlines()]
    attacks=[c for c in attacks if c['dataset']=='quanhui' and c['attack'] in ('baseline','combined')]
    if limit is not None:attacks=[c for c in attacks if c['source_index']<limit]
    models={'ocr':'runs/sr_mixed/recognizer.pt','joint_ocr':'runs/sr_joint_mixed/recognizer_nongan.pt',
            'joint_sr':'runs/sr_joint_mixed/sr_nongan.pt','RealESRGAN':'data/pretrained/RealESRGAN_x2plus.pth',
            'FT_pixel':'runs/realesrgan_finetune/pixel.pt','FT_ocr':'runs/realesrgan_finetune/ocr_guided.pt'}
    protocol={'source_photos':len({c['source_index'] for c in attacks}),'image_cases':len(attacks),'variants':VARIANTS,'methods':METHODS,
              'levels':list(range(6)),'attack_scope':'L0 and combined L1..L5, same degraded native crop for all variants',
              'annotation_sha256':sha256(ANNOTATIONS),'annotation_method':annotations['annotation_method'],
              'models':{name:{'path':p,'sha256':sha256(ROOT/p)} for name,p in models.items()},
              'manual_geometry_not_automatic_segmentation':True,'fit_model_or_temperature_on_real_labels':False,
              'labels_unchanged':True,'history_used':False,'frames_scored':[1,5],'five_frames':'Artificial bursts of the same real crop',
              'variants_interpretation':{
                  'original':'Previously evaluated rectangular crop, unchanged pixels/input',
                  'tight_axis':'Axis-aligned bounding box of the annotated wheel window',
                  'rectified':'Four-corner homography of full annotated window',
                  'per_wheel':'Five manually bounded wheel quadrilaterals rectified to equal widths',
                  'per_wheel_gray':'Same wheel geometry with RGB luminance grayscale; color diagnostic',
                  'per_wheel_5slot':'Same RGB wheel geometry, full-width input, OCR adaptive pooling changed from six to five; weights unchanged'},
              'native_reference':'Aligned native crop resized directly to OCR 48x192 input, no LR/SR stage; not clean HR',
              'temperature':'Reuse validation-only temperature from old experiments; 5-slot variant uses the same value. Geometry/no real recalibration.',
              'source_manifest_sha256':sha256(ROOT/'data/processed/real_water/manifest.csv'),
              'attack_manifest_sha256':sha256(ROOT/'data/processed/real_attacks/manifest.jsonl'),
              'code_sha256':sha256(__file__),'freeze_stage':'Written before any ablation model inference'}
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    manifest=[];baseline_images={}
    for case in attacks:
        i=case['source_index'];source=np.asarray(Image.open(ROOT/rows[i]['image']).convert('RGB'))
        record=geometry[i];validate_geometry(record,source.shape)
        if sha256(ROOT/rows[i]['image'])!=case['source_sha256']:raise ValueError('Original crop changed')
        plan=Plan(case['plan']['level'],[Step(**s) for s in case['plan']['steps']])
        natives=[apply_plan(source,plan,k) for k in range(5)]
        for k,native in enumerate(natives):
            lr=adapt_counter_crop(native,case['truth'],(24,96))
            if hashlib.sha256(lr.tobytes()).hexdigest()!=case['lr_sha256'][k]:raise ValueError('Attack reproduction differs from previous evaluation')
        for variant in VARIANTS:
            folder=out/'inputs'/f'{i:02d}'/f'L{case["level"]}'/variant;folder.mkdir(parents=True)
            lr_paths=[];native_paths=[];hashes=[]
            for k,native in enumerate(natives):
                aligned,lr,reference=make_inputs(native,record,variant)
                for name,image in [(f'lr_{k}.png',lr),(f'reference_{k}.png',reference)]:Image.fromarray(image).save(folder/name)
                lr_paths.append(str((folder/f'lr_{k}.png').resolve().relative_to(ROOT)))
                native_paths.append(str((folder/f'reference_{k}.png').resolve().relative_to(ROOT)))
                hashes.append(hashlib.sha256(lr.tobytes()).hexdigest())
                if k==0:
                    Image.fromarray(aligned).save(folder/'aligned_native.png')
                    if case['level']==0:baseline_images[i,variant]=lr
            manifest.append({'case_id':case['case_id'],'source_index':i,'source_id':case['source_id'],'level':case['level'],
                             'truth':case['truth'],'variant':variant,'lr_paths':lr_paths,'reference_paths':native_paths,
                             'lr_pixels_sha256':hashes,'geometry_index':i})
    with (out/'inputs.jsonl').open('w',encoding='utf-8') as f:
        for r in manifest:f.write(json.dumps(r)+'\n')
    (out/'inputs_manifest.json').write_text(json.dumps({'sha256':sha256(out/'inputs.jsonl'),'cases':len(manifest),
              'protocol_sha256_before_inference':sha256(out/'protocol.json')},indent=2))
    # All original L0 geometry previews are drawn before any predictions exist.
    font=lambda size:ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
    for start in range(0,len(rows),6):
        selected=[i for i in range(start,min(start+6,len(rows))) if (i,'original') in baseline_images]
        if not selected:continue
        canvas=Image.new('RGB',(1800,60+len(selected)*150),'white');draw=ImageDraw.Draw(canvas)
        draw.text((10,8),'Source geometry overlay | Original | Tight axis | Rectified | Per wheel | Gray | Five slots',font=font(26),fill='black')
        for j,i in enumerate(selected):
            y=55+j*150;source=Image.open(ROOT/rows[i]['image']).convert('RGB');d=ImageDraw.Draw(source)
            rec=geometry[i]
            for a,b in zip(rec['top'],rec['bottom']):d.line((*a,*b),fill='#00ff60',width=1)
            d.line([tuple(p) for p in rec['top']],fill='#00ff60',width=1);d.line([tuple(p) for p in rec['bottom']],fill='#00ff60',width=1)
            source.thumbnail((290,110));canvas.paste(source,(0,y+20));draw.text((0,y),f'ID {i:02d}',font=font(20),fill='black')
            for k,variant in enumerate(VARIANTS):
                image=Image.fromarray(baseline_images[i,variant]).resize((240,60),Image.Resampling.NEAREST)
                canvas.paste(image,(300+250*k,y+30))
        canvas.save(out/f'geometry_preview_{start}.png')
    print(f'Prepared {len(manifest)} alignment cases; geometry and protocol frozen before inference',flush=True)


def metrics(rows):
    return {'n':len(rows),'exact_n':sum(r['exact'] for r in rows),'exact_accuracy':float(np.mean([r['exact'] for r in rows])),
            'digit_accuracy':float(np.mean([r['digit_accuracy'] for r in rows])),
            'wrong_per_wheel':[sum(r['truth'][k]!=r['prediction'][k] for r in rows) for k in range(5)],
            'harmed_n':sum(r['harmed'] for r in rows),'corrected_n':sum(r['corrected'] for r in rows)}


@torch.inference_mode()
def infer_logits(lr,reference,variant,models,heads):
    ocr=models['ocr'];joint=models['joint_ocr'];slots=5 if variant=='per_wheel_5slot' else 6
    ocr.n_digits=slots;joint.n_digits=slots
    result={'Bicubic':ocr(F.interpolate(lr,scale_factor=2,mode='bicubic',align_corners=False).clamp(0,1)).cpu(),
            'Native_reference':ocr(reference).cpu(),
            'Joint_nonGAN':joint(models['joint_sr'](lr)).cpu()}
    features=models['RealESRGAN'].extract_features(lr)
    result['RealESRGAN']=ocr(models['RealESRGAN'].reconstruct(features)).cpu()
    result['FT_pixel']=ocr(heads['pixel'](features)).cpu();result['FT_ocr']=ocr(heads['ocr_guided'](features)).cpu()
    ocr.n_digits=6;joint.n_digits=6
    return result


def evaluate(out,device):
    if (out/'summary.json').exists():raise ValueError('Evaluation already complete')
    protocol=json.loads((out/'protocol.json').read_text());audit=json.loads((out/'inputs_manifest.json').read_text())
    if sha256(out/'protocol.json')!=audit['protocol_sha256_before_inference'] or sha256(out/'inputs.jsonl')!=audit['sha256']:raise ValueError('Frozen protocol/data changed')
    if sha256(ANNOTATIONS)!=protocol['annotation_sha256']:raise ValueError('Annotations changed after freeze')
    models={}
    for name,item in protocol['models'].items():
        if sha256(ROOT/item['path'])!=item['sha256']:raise ValueError('Model changed')
    for name in ('ocr','joint_ocr'):models[name],_=load_recognizer(ROOT/protocol['models'][name]['path'],device)
    models['joint_sr'],_=load_superres(ROOT/protocol['models']['joint_sr']['path'],device)
    models['RealESRGAN']=load_official_x2(ROOT/protocol['models']['RealESRGAN']['path'],device)
    heads={}
    for name in ('pixel','ocr'):
        head=AdaptedHead(models['RealESRGAN']).to(device);ck=torch.load(ROOT/protocol['models']['FT_'+name]['path'],map_location='cpu',weights_only=False)
        head.load_state_dict(ck['head_state']);head.eval();heads['ocr_guided' if name=='ocr' else name]=head
    oldcal=json.loads((ROOT/'runs/real_attacks/calibration.json').read_text())['temperatures']
    ftcal=json.loads((ROOT/'runs/realesrgan_finetune/evaluation/calibration.json').read_text())['temperatures']
    temp={}
    for n in (1,5):
        for method,key in [('Bicubic','Bicubic'),('RealESRGAN','RealESRGAN_x2plus'),('Joint_nonGAN','Joint_nonGAN'),('Native_reference','Bicubic')]:temp[method,n]=oldcal[f'{key}_{n}frame']
        for method,key in [('FT_pixel','pixel'),('FT_ocr','ocr_guided')]:temp[method,n]=ftcal[f'{key}_{n}frame']
    references={}
    for path,mapping in [('runs/real_attacks/details.csv',{'Bicubic':'Bicubic','RealESRGAN_x2plus':'RealESRGAN','Joint_nonGAN':'Joint_nonGAN'}),
                         ('runs/realesrgan_finetune/evaluation/details.csv',{'pixel':'FT_pixel','ocr_guided':'FT_ocr'})]:
        with (ROOT/path).open(newline='',encoding='utf-8') as f:
            for r in csv.DictReader(f):
                if r['dataset']!='quanhui' or r['attack'] not in ('baseline','combined'):continue
                if 'generated_frames_used' in r:
                    n=int(r['generated_frames_used']);key=r['method'].split(f'_{n}frame')[0]
                else:n=int(r['frames']);key=r['method']
                if key in mapping:references[r['case_id'],mapping[key],n]=r['prediction']
    inputs=[json.loads(l) for l in (out/'inputs.jsonl').read_text().splitlines()]
    details=[];baseline={};regression=0;started=time.time()
    with (out/'details.csv').open('w',newline='',encoding='utf-8') as f:
        writer=None
        for i,r in enumerate(inputs):
            lr=[np.asarray(Image.open(ROOT/p).convert('RGB')) for p in r['lr_paths']]
            reference=[np.asarray(Image.open(ROOT/p).convert('RGB')) for p in r['reference_paths']]
            if any(hashlib.sha256(image.tobytes()).hexdigest()!=h for image,h in zip(lr,r['lr_pixels_sha256'])):raise ValueError('LR pixels changed')
            logits=infer_logits(to_tensor(lr,device),to_tensor(reference,device),r['variant'],models,heads)
            for method,scores in logits.items():
                for n in (1,5):
                    pred,conf,digit=decode(scores[:n].sum(0),r['truth'],temp[method,n])
                    key=r['case_id'],method,n
                    if r['variant']=='original':
                        baseline[key]=pred
                        if method!='Native_reference':
                            if references[key]!=pred:raise ValueError('Original crop regression failed')
                            regression+=1
                    base_pred=baseline[key]
                    row={k:r[k] for k in ('case_id','source_index','source_id','level','truth','variant')}
                    row.update(method=method,frames=n,prediction=pred,exact=pred==r['truth'],confidence=conf,digit_accuracy=digit,
                               harmed=base_pred==r['truth'] and pred!=r['truth'],corrected=base_pred!=r['truth'] and pred==r['truth'])
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);details.append(row)
            if (i+1)%60==0:print(f'Alignment inference: {i+1}/{len(inputs)}, {time.time()-started:.1f}s',flush=True)
    groups=defaultdict(list)
    for r in details:
        groups[r['variant'],r['method'],r['frames'],r['level']].append(r)
        groups[r['variant'],r['method'],r['frames'],-1].append(r)
    summaries=[{'variant':v,'method':m,'frames':f,'level':l,**metrics(part)} for (v,m,f,l),part in sorted(groups.items())]
    result={'source_photos':protocol['source_photos'],'input_cases':len(inputs),'predictions':len(details),
            'summary':summaries,'wall_seconds':time.time()-started,'protocol_sha256':sha256(out/'protocol.json')}
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    (out/'verification.json').write_text(json.dumps({'old_predictions_identical':regression,'annotations_unchanged':sha256(ANNOTATIONS)==protocol['annotation_sha256'],
          'manual_geometry_frozen_before_inference':True,'no_training':True,'no_label_changes':True,'source_photos':protocol['source_photos'],
          'predictions':len(details),'details_sha256':sha256(out/'details.csv')},indent=2))
    print(f'Complete: {len(details)} alignment ablation predictions',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',default='runs/quanhui_alignment');p.add_argument('--limit',type=int)
    p.add_argument('--device',default='cuda');p.add_argument('--prepare-only',action='store_true');p.add_argument('--reuse-inputs',action='store_true')
    args=p.parse_args();torch.set_num_threads(4);out=Path(args.output)
    if not args.reuse_inputs:prepare(out,args.limit)
    if not args.prepare_only:evaluate(out,args.device)


if __name__=='__main__':main()
