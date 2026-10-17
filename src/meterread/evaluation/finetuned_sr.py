"""Matched pretrained / reconstruction-only / OCR-guided Real-ESRGAN tests."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
import torch
from meterread.evaluation.super_resolution import decode, summary_metrics
from meterread.preprocessing.images import sha256, to_tensor
from meterread.models.adapted_sr import AdaptedHead
from meterread.datasets.adaptation import task_sample
from meterread.fusion import fit_temperature
from meterread.models.pretrained_sr import load_official_x2
from meterread.models.recognizer import load_recognizer
from meterread.datasets.super_resolution import make_sr_datasets

ROOT=PROJECT_ROOT
METHODS=('pretrained','pixel','ocr_guided')


def load_models(run,device):
    config=json.loads((run/'config.json').read_text());protocol=json.loads((run/'protocol.json').read_text())
    if sha256(ROOT/config['base_checkpoint'])!=protocol['base_sha256']:raise ValueError('Official base changed')
    if sha256(ROOT/config['recognizer_checkpoint'])!=protocol['recognizer_sha256']:raise ValueError('OCR changed')
    base=load_official_x2(ROOT/config['base_checkpoint'],device)
    ocr,_=load_recognizer(ROOT/config['recognizer_checkpoint'],device)
    heads={'pretrained':None};checkpoints={}
    for name in METHODS[1:]:
        ck=torch.load(run/f'{name}.pt',map_location='cpu',weights_only=False)
        if ck['base_sha256']!=protocol['base_sha256'] or ck['recognizer_sha256']!=protocol['recognizer_sha256']:raise ValueError('Fine-tuned adapter/base mismatch')
        head=AdaptedHead(base).to(device);head.load_state_dict(ck['head_state']);head.eval()
        for p in head.parameters():p.requires_grad_(False)
        heads[name]=head;checkpoints[name]={'sha256':sha256(run/f'{name}.pt'),'epoch':ck['epoch'],'validation':ck['validation']}
    return config,protocol,base,ocr,heads,checkpoints


@torch.inference_mode()
def scores(frames,base,ocr,heads,device):
    features=base.extract_features(to_tensor(frames,device));logits=[];images=[]
    for name in METHODS:
        output=base.reconstruct(features) if heads[name] is None else heads[name](features)
        score=ocr(output).cpu().numpy()
        if not np.isfinite(score).all():raise ValueError('Nonfinite fine-tuned OCR scores')
        logits.append(score);images.append((output[0].cpu().permute(1,2,0).numpy()*255+.5).clip(0,255).astype('uint8'))
    return np.stack(logits),images


def derived_scores(dataset,base,ocr,heads,device):
    result=[];labels=[];digest=hashlib.sha256()
    for i in range(len(dataset)):
        case=task_sample(dataset,i,n_frames=5)
        logits,_=scores(case['lr_frames'],base,ocr,heads,device);result.append(logits);labels.append(case['digits'])
        digest.update(case['hr'].tobytes());digest.update(case['digits'].tobytes())
        for frame in case['lr_frames']:digest.update(frame.tobytes())
    return np.stack(result),np.stack(labels),digest.hexdigest()


def derived_metrics(values,labels,temp):
    logits=torch.tensor(values);targets=torch.tensor(labels);valid=targets>=0;same=logits.argmax(-1)==targets
    return {'n':len(targets),'exact_accuracy':float((same|~valid).all(1).float().mean()),
            'digit_accuracy':float((same&valid).sum()/valid.sum()),
            'ce':float(torch.nn.functional.cross_entropy((logits/temp).flatten(0,1),targets.flatten()))}


def run_evaluation(run,out,data,device,limit=None):
    if out.exists():raise ValueError('Choose a new evaluation output directory')
    out.mkdir(parents=True);torch.set_num_threads(4)
    config,protocol,base,ocr,heads,checkpoints=load_models(run,device)
    datasets=make_sr_datasets(config)
    val,labels,val_sha=derived_scores(datasets[1],base,ocr,heads,device)
    np.savez_compressed(out/'validation_logits.npz',logits=val,labels=labels)
    temps={};val_metrics={}
    for j,name in enumerate(METHODS):
        for frames in (1,5):
            score=val[:,j,:frames].sum(1);key=f'{name}_{frames}frame'
            temps[key]=fit_temperature(torch.tensor(score),torch.tensor(labels))
            val_metrics[key]=derived_metrics(score,labels,temps[key])
    calibration={'temperatures':temps,'validation_only':True,'validation_cases':len(labels),
                 'validation_pixels_and_labels_sha256':val_sha,'validation_logits_sha256':sha256(out/'validation_logits.npz'),
                 'validation_metrics':val_metrics,'checkpoints':checkpoints}
    (out/'calibration.json').write_text(json.dumps(calibration,indent=2))
    # Freeze actual-photo comparisons before evaluating any real label.
    plan={'methods':METHODS,'train_protocol_sha256':sha256(run/'protocol.json'),'train_summary_sha256':sha256(run/'training_summary.json'),
          'checkpoints':checkpoints,'base_sha256':protocol['base_sha256'],'recognizer_sha256':protocol['recognizer_sha256'],
          'calibration_sha256':sha256(out/'calibration.json'),'real_manifest_sha256':sha256(data/'manifest.jsonl'),
          'all_real_test_photos_excluded_from_fitting':True,'code_sha256':sha256(__file__),'limit_per_dataset':limit}
    (out/'evaluation_plan.json').write_text(json.dumps(plan,indent=2))
    test,test_labels,test_sha=derived_scores(datasets[2],base,ocr,heads,device)
    test_summary=[]
    for j,name in enumerate(METHODS):
        for frames in (1,5):
            key=f'{name}_{frames}frame'
            test_summary.append({'method':key,**derived_metrics(test[:,j,:frames].sum(1),test_labels,temps[key])})
    (out/'derived_test_summary.json').write_text(json.dumps({'n':len(test_labels),'pixels_sha256':test_sha,'summary':test_summary},indent=2))
    print('Validation calibration and held-out glyph/render test complete',flush=True)
    cases=[json.loads(l) for l in (data/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    if limit is not None:cases=[c for c in cases if c['source_index']<limit]
    old={}
    with (ROOT/'runs/real_attacks/details.csv').open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            if row['method'].startswith('RealESRGAN_x2plus'):old[row['case_id'],row['generated_frames_used']]=row['prediction']
    rows=[];flat=[];offsets=[0];started=time.time();old_checked=0;example_records=[]
    with (out/'details.csv').open('w',encoding='utf-8',newline='') as f:
        writer=None
        for i,case in enumerate(cases):
            frames=[]
            for rel,digest in zip(case['lr_frames'],case['lr_sha256']):
                image=np.asarray(Image.open(data/rel).convert('RGB'))
                if hashlib.sha256(image.tobytes()).hexdigest()!=digest:raise ValueError('Attack pixels changed')
                frames.append(image)
            logits,images=scores(frames,base,ocr,heads,device)
            flat.append(logits.transpose(1,0,2,3));offsets.append(offsets[-1]+len(frames))
            predictions={}
            for j,name in enumerate(METHODS):
                for n in ([1,5] if len(frames)==5 else [1]):
                    key=f'{name}_{n}frame';score=torch.from_numpy(logits[j,:n].sum(0))
                    pred,confidence,digit=decode(score,case['truth'],temps[key]);predictions[key]=pred
                    base_pred=old[case['case_id'],str(n)]
                    if name=='pretrained':
                        if pred!=base_pred:raise ValueError(f'Original Real-ESRGAN predictions changed: {case["case_id"]}')
                        old_checked+=1
                    row={'case_id':case['case_id'],'source_id':case['source_id'],'dataset':case['dataset'],'attack':case['attack'],
                         'level':case['level'],'frames':n,'method':name,'truth':case['truth'],'prediction':pred,
                         'exact':pred==case['truth'],'digit_accuracy':digit,'confidence':confidence,
                         'harmed':base_pred==case['truth'] and pred!=case['truth'],
                         'corrected':base_pred!=case['truth'] and pred==case['truth'],
                         'latency_ms':0.,'psnr_db':None,'ssim':None,'failure':None}
                    if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                    writer.writerow(row);rows.append(row)
            if case['source_index']==0 and case['attack'] in ('baseline','combined') and case['level'] in (0,3,5):
                folder=out/'examples'/case['dataset']/f'L{case["level"]}';folder.mkdir(parents=True,exist_ok=True)
                Image.fromarray(frames[0]).save(folder/'LR.png')
                for name,im in zip(METHODS,images):Image.fromarray(im).save(folder/f'{name}.png')
                example_records.append({'case_id':case['case_id'],'truth':case['truth'],'dataset':case['dataset'],'level':case['level'],
                                        'folder':str(folder.resolve().relative_to(ROOT)),'predictions':predictions})
            if (i+1)%300==0:print(f'Real-image ablation: {i+1}/{len(cases)}, {time.time()-started:.1f}s',flush=True)
    np.savez_compressed(out/'real_logits.npz',logits=np.concatenate(flat),offsets=np.array(offsets,dtype='int32'))
    (out/'real_logits_manifest.json').write_text(json.dumps({'case_ids':[c['case_id'] for c in cases],
        'methods':METHODS,'sha256':sha256(out/'real_logits.npz'),'attack_manifest_sha256':plan['real_manifest_sha256'],
        'evaluation_plan_sha256':sha256(out/'evaluation_plan.json')},indent=2))
    (out/'examples.json').write_text(json.dumps(example_records,indent=2))
    groups=defaultdict(list)
    for r in rows:
        groups[r['dataset'],r['attack'],r['level'],r['frames'],r['method']].append(r)
        if r['level']>0 and r['frames']==1:groups[r['dataset'],'all_attacks',-1,r['frames'],r['method']].append(r)
        if r['attack'] in ('baseline','combined'):groups[r['dataset'],'combined_L0_L5',-1,r['frames'],r['method']].append(r)
    summaries=[]
    for (dataset,attack,level,frames,method),part in sorted(groups.items()):
        m=summary_metrics(part);m['mean_latency_ms']=None;m['median_latency_ms']=None
        summaries.append({'dataset':dataset,'attack':attack,'level':level,'frames':frames,'method':method,
                          'harmed_n':sum(r['harmed'] for r in part),'corrected_n':sum(r['corrected'] for r in part),**m})
    with (out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    result={'image_cases':len(cases),'predictions':len(rows),'summary':summaries,'wall_seconds':time.time()-started,
            'evaluation_plan_sha256':sha256(out/'evaluation_plan.json'),'training_run':str(run)}
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    (out/'verification.json').write_text(json.dumps({'old_pretrained_predictions_identical':old_checked,
          'image_cases':len(cases),'prediction_rows':len(rows),'real_test_used_for_training':False,
          'base_unchanged':sha256(ROOT/config['base_checkpoint'])==protocol['base_sha256'],
          'ocr_unchanged':sha256(ROOT/config['recognizer_checkpoint'])==protocol['recognizer_sha256'],
          'checkpoint_hashes':checkpoints,'details_sha256':sha256(out/'details.csv')},indent=2))
    print(f'Complete: {len(cases)} real cases, {len(rows)} predictions',flush=True)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/realesrgan_finetune')
    p.add_argument('--output');p.add_argument('--data',default='data/processed/real_attacks')
    p.add_argument('--device',default='cuda');p.add_argument('--limit',type=int)
    args=p.parse_args(argv);run=Path(args.run);out=Path(args.output) if args.output else run/'evaluation'
    run_evaluation(run,out,Path(args.data),args.device,args.limit)


if __name__=='__main__':main()
