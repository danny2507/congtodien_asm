"""Frozen history gates on real photos with explicitly simulated ledgers.

The current labelled reading anchors generation, never gate features. Histories
are reused across every degradation level and model/frame comparison. All five
or six integer wheels are scored. No real photo is used to fit any gate.
"""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from PIL import Image
from scipy.special import softmax
import torch
from meterread.preprocessing.images import sha256, to_tensor
from meterread.history.gate import make_evidence, fusion_map, rule_soft, truth_probabilities, effective_history_weight
from meterread.history.gate_v2 import candidate_features, gate_transform, V2_FEATURE_NAMES
from meterread.history.prior import ConsumptionPrior
from meterread.history.sim import ObservedHistory
from meterread.models.recognizer import load_recognizer
from meterread.models.superres import load_superres
from meterread.models.pretrained_sr import load_official_x2

ROOT=PROJECT_ROOT
GATE=ROOT/'runs/history_gate_confirmed'
SCENARIOS=('clean','missing','wrong_digit','replaced','none','unrelated_history',
           'stale_history','usage_shift','shifted_ledger','gradual_drift','near_wrong_room','multi_typo')
BRANCHES=('Joint_nonGAN','RealESRGAN_x2plus')
POLICIES=('image_only','always_history','rule_previous','rule_retuned','learned_soft')
SEED=2026101702


def rng_for(source_id,scenario,replicate,seed=SEED):
    key=f'{seed}:{source_id}:{scenario}:{replicate}'
    return np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8],'little'))


def clean_past(truth,rng,n,shift=1.):
    base=float(np.clip(rng.lognormal(np.log(50.),.6),8.,220.))
    increments=rng.lognormal(np.log(base),float(rng.uniform(.15,.5)),n)
    increments[-1]*=shift
    if increments.sum()>truth:
        increments*=max(0.,truth)*float(rng.uniform(.55,.9))/increments.sum()
    past=np.floor(float(truth)-np.cumsum(increments[::-1])[::-1])
    return np.clip(past,0,truth).astype(float).tolist()


def history_profile(source,scenario,replicate=0,seed=SEED):
    if scenario not in SCENARIOS:raise ValueError('Unknown history scenario')
    truth=int(source['truth']);n_digits=len(source['truth']);rng=rng_for(source['source_id'],scenario,replicate,seed)
    n=int(rng.integers(6,19));shift=float(rng.uniform(3,8)) if scenario=='usage_shift' else 1.
    past=clean_past(truth,rng,n,shift)
    observed=past.copy()
    if scenario=='missing':
        gap=int(rng.integers(1,3));observed[-gap:]=[None]*gap
        observed[int(rng.integers(0,n-gap))]=None
    elif scenario=='stale_history':
        gap=min(n-1,int(rng.integers(3,7)));observed[-gap:]=[None]*gap
    elif scenario=='wrong_digit':
        digits=list(str(int(observed[-1])).zfill(n_digits));pos=int(rng.integers(n_digits))
        digits[pos]=str((int(digits[pos])+int(rng.integers(1,10)))%10);observed[-1]=float(int(''.join(digits)))
    elif scenario in ('replaced','unrelated_history'):
        other_truth=int(rng.integers(1000,10**n_digits))
        observed=clean_past(other_truth,rng,n)
    elif scenario in ('shifted_ledger','near_wrong_room'):
        offset=float(rng.choice([-700,-200,-50,50,200,700])) if scenario=='shifted_ledger' else float(rng.integers(-250,251))
        observed=[max(0.,x+offset) for x in observed]
    elif scenario=='gradual_drift':
        offset=float(rng.choice([-800,-300,300,800]));observed=[max(0.,float(round(x+offset*(i+1)/n))) for i,x in enumerate(observed)]
    elif scenario=='multi_typo':
        for i in rng.choice(n,size=int(rng.integers(2,5)),replace=False):
            observed[i]=max(0.,observed[i]+float(rng.choice([-500,-50,50,500])))
    elif scenario=='none':observed=[]
    history=ObservedHistory(observed)  # No invented co-measured water/electricity covariate.
    return {'history_id':f'{source["source_id"]}:{scenario}:r{replicate}',
            'source_id':source['source_id'],'dataset':source['dataset'],'truth':source['truth'],
            'scenario':scenario,'replicate':replicate,'seed':seed,'history':asdict(history),
            'latent_past_for_audit_only':past,'history_origin':'simulated_anchored_to_labelled_real_photo'}


def load_cases(data,limit=None):
    provenance=json.loads((data/'provenance.json').read_text())
    if sha256(data/'manifest.jsonl')!=provenance['manifest_sha256']:raise ValueError('Attack manifest changed')
    cases=[json.loads(l) for l in (data/'manifest.jsonl').read_text(encoding='utf-8').splitlines()]
    cases=[c for c in cases if c['attack'] in ('baseline','combined')]
    if limit is not None:cases=[c for c in cases if c['source_index']<limit]
    if not cases:raise ValueError('No real photo cases found')
    if any(c['generated_frames']!=5 for c in cases):raise ValueError('Five artificial LR frames required')
    return cases


def freeze(out,data,cases,replicates,seed):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():raise ValueError('Run already exists; choose a new output path')
    selection=json.loads((GATE/'selection.json').read_text())
    if selection['feature_names']!=V2_FEATURE_NAMES:raise ValueError('Frozen gate feature schema changed')
    for name,digest in selection['model_sha256'].items():
        if sha256(GATE/name)!=digest:raise ValueError('Frozen gate changed')
    for name,digest in selection['checkpoints'].items():
        if sha256(ROOT/'runs/sr_joint_mixed'/name)!=digest:raise ValueError('Frozen SR/OCR changed')
    chosen=selection['selected']['name'];sources={c['source_id']:c for c in cases}
    source_counts=Counter(c['dataset'] for c in sources.values())
    plan={'seed':seed,'replicates':replicates,'scenarios':SCENARIOS,'branches':BRANCHES,'policies':POLICIES,
          'source_counts':dict(source_counts),'image_cases':len(cases),'histories':len(sources)*len(SCENARIOS)*replicates,
          'expected_prediction_rows':len(cases)*len(SCENARIOS)*replicates*2*len(BRANCHES)*len(POLICIES),
          'levels':[0,1,2,3,4,5],'attack_scope':'L0 and combined attacks only; all original sources',
          'frames':[1,5],'five_frame_origin':'artificial degradations of one original crop',
          'history_origin':'simulated integer readings anchored to real labelled current value',
          'period_units':'simulated periods and meter reading units, not kWh or verified real water billing',
          'fit_on_real_data':False,'gate_selected':chosen,'gate_selection_sha256':sha256(GATE/'selection.json'),
          'gate_model_sha256':sha256(GATE/f'{chosen}.cbm'),'gate_transform':selection['selected']['transform'],
          'rule_previous':selection['rule_previous'],'rule_retuned':selection['rule_retuned']['spec'],
          'image_calibration_source':'runs/real_attacks/calibration.json; original synthetic/glyph validation temperatures per branch and frame count',
          'image_calibration_sha256':sha256(ROOT/'runs/real_attacks/calibration.json'),
          'attack_manifest_sha256':sha256(data/'manifest.jsonl'),
          'six_wheel_adapter':'All six wheels in global evidence and posterior/MAP. Five local feature slots use the five least-significant integer wheels. No decimal truncation.',
          'code_sha256':{p:sha256(ROOT/p) for p in ['src/meterread/evaluation/real_history.py','src/meterread/history/gate.py','src/meterread/history/gate_v2.py','src/meterread/history/validation.py']}}
    (out/'protocol.json').write_text(json.dumps(plan,indent=2))
    rows=[history_profile(source,scenario,rep,seed) for source in sources.values() for scenario in SCENARIOS for rep in range(replicates)]
    with (out/'histories.jsonl').open('w',encoding='utf-8') as f:
        for row in rows:f.write(json.dumps(row,sort_keys=True)+'\n')
    (out/'histories_manifest.json').write_text(json.dumps({'histories':len(rows),'sha256':sha256(out/'histories.jsonl'),
       'protocol_sha256_before_generation':sha256(out/'protocol.json'),'source_counts':dict(source_counts)},indent=2))
    return plan,rows


@torch.inference_mode()
def extract_logits(data,cases,out,device):
    models={}
    for name,path in [('fixed_rec','runs/sr_mixed/recognizer.pt'),('joint_rec','runs/sr_joint_mixed/recognizer_nongan.pt')]:
        models[name],_=load_recognizer(ROOT/path,device)
    models['joint_sr'],_=load_superres(ROOT/'runs/sr_joint_mixed/sr_nongan.pt',device)
    models['real_sr']=load_official_x2(ROOT/'data/pretrained/RealESRGAN_x2plus.pth',device)
    expected=json.loads((ROOT/'runs/real_attacks/calibration.json').read_text())
    paths={'fixed_rec':'runs/sr_mixed/recognizer.pt','joint_rec':'runs/sr_joint_mixed/recognizer_nongan.pt',
           'joint_sr':'runs/sr_joint_mixed/sr_nongan.pt','real_sr':'data/pretrained/RealESRGAN_x2plus.pth'}
    hashes={name:sha256(ROOT/p) for name,p in paths.items()}
    assert hashes['fixed_rec']==expected['fixed_models']['recognizer.pt']['sha256']
    assert hashes['real_sr']==expected['fixed_models']['RealESRGAN_x2plus']['sha256']
    assert hashes['joint_rec']==expected['joint_models']['recognizer_nongan.pt']['sha256']
    assert hashes['joint_sr']==expected['joint_models']['sr_nongan.pt']['sha256']
    logits=[];started=time.time()
    for i,case in enumerate(cases):
        frames=[]
        for rel,digest in zip(case['lr_frames'],case['lr_sha256']):
            image=np.asarray(Image.open(data/rel).convert('RGB'))
            if hashlib.sha256(image.tobytes()).hexdigest()!=digest:raise ValueError('Real attack pixels changed')
            frames.append(image)
        lr=to_tensor(frames,device)
        joint=models['joint_rec'](models['joint_sr'](lr)).cpu().numpy()
        real=models['fixed_rec'](models['real_sr'](lr)).cpu().numpy()
        logits.append(np.stack([joint,real]).astype('float32'))
        if (i+1)%60==0:print(f'Image logits: {i+1}/{len(cases)}, {time.time()-started:.1f}s',flush=True)
    scores=np.stack(logits);np.savez_compressed(out/'image_logits.npz',logits=scores)
    (out/'image_logits_manifest.json').write_text(json.dumps({'case_ids':[c['case_id'] for c in cases],
          'branches':BRANCHES,'shape':list(scores.shape),'sha256':sha256(out/'image_logits.npz'),'model_sha256':hashes,
          'attack_manifest_sha256':sha256(data/'manifest.jsonl')},indent=2))
    return scores


def aggregate(rows):
    return {'n':len(rows),'exact_accuracy':sum(r['exact'] for r in rows)/len(rows),
            'digit_accuracy':sum(r['digit_accuracy'] for r in rows)/len(rows),
            'harmed_n':sum(r['harmed'] for r in rows),'corrected_n':sum(r['corrected'] for r in rows),
            'mean_gate':float(np.mean([r['gate'] for r in rows])),
            'mean_effective_history_weight':float(np.mean([r['effective_history_weight'] for r in rows])),
            'mean_nll':float(np.mean([r['nll'] for r in rows])),
            'mae_meter_units':float(np.mean([r['abs_error_meter_units'] for r in rows]))}


def evaluate(out,cases,histories,logits,plan,*,branches=None,temperatures=None,reference_predictions=None):
    from catboost import CatBoostClassifier
    branches=BRANCHES if branches is None else tuple(branches)
    if sha256(GATE/'selection.json')!=plan['gate_selection_sha256']:raise ValueError('Gate selection changed')
    if sha256(GATE/f'{plan["gate_selected"]}.cbm')!=plan['gate_model_sha256']:raise ValueError('Gate model changed')
    calibration_path=ROOT/plan.get('image_calibration_path','runs/real_attacks/calibration.json')
    if sha256(calibration_path)!=plan['image_calibration_sha256']:raise ValueError('Image calibration changed')
    chosen=plan['gate_selected'];model=CatBoostClassifier();model.load_model(str(GATE/f'{chosen}.cbm'))
    calibration=json.loads(calibration_path.read_text())['temperatures'] if temperatures is None else temperatures
    by_source=defaultdict(list)
    for row in histories:by_source[row['source_id']].append(row)
    prior_builder=ConsumptionPrior();priors={h['history_id']:prior_builder(ObservedHistory(**h['history'])) for h in histories}
    old={} if reference_predictions is None else reference_predictions
    if reference_predictions is None:
        with (ROOT/'runs/real_attacks/details.csv').open(newline='',encoding='utf-8') as f:
            for row in csv.DictReader(f):
                if row['attack'] in ('baseline','combined') and row['method'].startswith(branches):
                    old[row['case_id'],row['method']]=row['prediction']
    old_checked=0;details=[];started=time.time()
    with (out/'details.csv').open('w',encoding='utf-8',newline='') as f:
        writer=None
        for i,case in enumerate(cases):
            for branch_index,branch in enumerate(branches):
                for frames in (1,5):
                    score=logits[i,branch_index,:frames,:len(case['truth'])]
                    temp=calibration[f'{branch}_{frames}frame']
                    probs=softmax(score.sum(0)/temp,axis=-1);fp=softmax(score/temp,axis=-1)
                    image_pred=''.join(map(str,probs.argmax(1)))
                    if image_pred!=old[case['case_id'],f'{branch}_{frames}frame']:raise ValueError('Image baseline differs from previous real attack test')
                    old_checked+=1
                    hh=by_source[case['source_id']]
                    evidence=[make_evidence(probs,ObservedHistory(**h['history']),fp,precomputed_prior=priors[h['history_id']]) for h in hh]
                    x=np.stack([candidate_features(e,allow_six=True) for e in evidence])
                    raw=model.predict_proba(x,thread_count=1)[:,1];tr=plan['gate_transform']
                    learned=gate_transform(raw,tr['temperature'],tr['bias'])*tr['ceiling']
                    for h,e,g in zip(hh,evidence,learned):
                        gates={'image_only':0.,'always_history':float(e.has_history),
                               'rule_previous':rule_soft(e,**plan['rule_previous']),
                               'rule_retuned':rule_soft(e,**plan['rule_retuned']),
                               'learned_soft':float(g) if e.has_history else 0.}
                        pi,pf=truth_probabilities(e,int(h['truth']))
                        for policy,gate in gates.items():
                            value,confidence=fusion_map(e,gate);prediction=str(value).zfill(len(h['truth']))
                            row={'case_id':case['case_id'],'source_id':case['source_id'],'history_id':h['history_id'],
                                 'dataset':case['dataset'],'scenario':h['scenario'],'replicate':h['replicate'],
                                 'level':case['level'],'frames':frames,'branch':branch,'policy':policy,
                                 'truth':h['truth'],'image_prediction':image_pred,'prediction':prediction,
                                 'exact':prediction==h['truth'],'digit_accuracy':sum(a==b for a,b in zip(prediction,h['truth']))/len(h['truth']),
                                 'confidence':confidence,'gate':gate,'effective_history_weight':effective_history_weight(e,gate),
                                 'nll':-np.log(max((1-gate)*pi+gate*pf,1e-300)),
                                 'abs_error_meter_units':abs(value-int(h['truth'])),
                                 'harmed':image_pred==h['truth'] and prediction!=h['truth'],
                                 'corrected':image_pred!=h['truth'] and prediction==h['truth'],
                                 'history_origin':'simulated','image_origin':'real_crop_with_artificial_camera_attack'}
                            if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                            writer.writerow(row);details.append(row)
            if (i+1)%60==0:print(f'History fusion: {i+1}/{len(cases)}, {len(details)} predictions, {time.time()-started:.1f}s',flush=True)
    if len(details)!=plan['expected_prediction_rows']:raise ValueError('Missing comparisons')
    groups=defaultdict(list)
    for row in details:
        for scenario,level in [('ALL',-1),(row['scenario'],-1),('ALL',row['level'])]:
            groups[row['dataset'],row['branch'],row['frames'],row['policy'],scenario,level].append(row)
    summaries=[{'dataset':d,'branch':b,'frames':f,'policy':p,'scenario':s,'level':l,**aggregate(part)}
               for (d,b,f,p,s,l),part in sorted(groups.items())]
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(summaries[0]));w.writeheader();w.writerows(summaries)
    result={'source_counts':plan['source_counts'],'histories':len(histories),'image_cases':len(cases),
            'predictions':len(details),'summary':summaries,'protocol_sha256':sha256(out/'protocol.json'),
            'scope':'Real image crops plus simulated histories; all five/six integer digits, no fitted real-ledger model.'}
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    audit={'old_image_predictions_identical':old_checked,'histories':len(histories),'prediction_rows':len(details),
           'missing_history_rows':sum(r['scenario']=='none' for r in details),
           'missing_history_bypasses':all(r['gate']==0 and r['prediction']==r['image_prediction'] for r in details if r['scenario']=='none'),
           'gate_checkpoint_unchanged':sha256(GATE/f'{chosen}.cbm')==plan['gate_model_sha256'],
           'gate_selection_unchanged':sha256(GATE/'selection.json')==plan['gate_selection_sha256'],
           'truth_not_in_features':True,'all_digit_lengths_scored':sorted(set(len(r['truth']) for r in details)),
           'histories_sha256':sha256(out/'histories.jsonl'),'details_sha256':sha256(out/'details.csv')}
    if not audit['missing_history_bypasses']:raise ValueError('Missing history changed prediction')
    (out/'verification.json').write_text(json.dumps(audit,indent=2))
    print(f'Complete: {len(histories)} simulated histories; {len(details)} predictions',flush=True)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--data',default='data/processed/real_attacks')
    p.add_argument('--output',default='runs/real_history');p.add_argument('--limit',type=int)
    p.add_argument('--replicates',type=int,default=2);p.add_argument('--seed',type=int,default=SEED)
    p.add_argument('--device',default='cuda');p.add_argument('--reuse-logits',action='store_true')
    args=p.parse_args(argv);torch.set_num_threads(4)
    if args.replicates<1:raise ValueError('Expected a positive replicate count')
    data=Path(args.data);out=Path(args.output);cases=load_cases(data,args.limit)
    if args.reuse_logits:
        plan=json.loads((out/'protocol.json').read_text());hm=json.loads((out/'histories_manifest.json').read_text())
        if (out/'summary.json').exists():raise ValueError('Completed evaluation exists')
        if sha256(out/'histories.jsonl')!=hm['sha256']:raise ValueError('Histories changed')
        histories=[json.loads(l) for l in (out/'histories.jsonl').read_text().splitlines()]
        cache=json.loads((out/'image_logits_manifest.json').read_text())
        if cache['case_ids']!=[c['case_id'] for c in cases] or sha256(out/'image_logits.npz')!=cache['sha256']:raise ValueError('Image cache mismatch')
        logits=np.load(out/'image_logits.npz')['logits']
    else:
        plan,histories=freeze(out,data,cases,args.replicates,args.seed)
        logits=extract_logits(data,cases,out,args.device)
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    evaluate(out,cases,histories,logits,plan)


if __name__=='__main__':main()
