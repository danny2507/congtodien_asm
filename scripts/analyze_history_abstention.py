"""Fixed-threshold history abstention diagnostics from frozen real-photo runs.

No model fits or threshold searches. Effective mixture mass is an influence
weight, not a calibrated mismatch probability. Ledger corruption tags and truth
are used only for evaluation groups, never to decide rejection.
"""
from __future__ import annotations
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'runs/realesrgan_finetune/history_evaluation'
OUT=ROOT/'runs/history_abstention'
THRESHOLDS=(.01,.05,.1,.25)
BRANCHES=('pretrained','ocr_guided')
MISMATCH=('unrelated_history','replaced')
POLICIES=('always_history','rule_retuned','learned_soft')


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def div(a,b):return a/b if b else None


def auc(positive,score):
    positive=np.asarray(positive,dtype=bool);score=np.asarray(score,dtype=float)
    n=int(positive.sum());m=len(positive)-n
    if not n or not m:return None
    return float((rankdata(score)[positive].sum()-n*(n+1)/2)/(n*m))


def ap(positive,score):
    positive=np.asarray(positive,dtype=bool);score=np.asarray(score,dtype=float)
    if not positive.any():return None
    order=np.argsort(-score,kind='stable');y=positive[order];s=score[order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1])+1,len(y)];tp=np.cumsum(y)[ends-1]
    recall=tp/positive.sum();precision=tp/ends
    return float(np.dot(np.diff(np.r_[0.,recall]),precision))


def history_rejected(row,threshold=.01):
    return float(row['effective_history_weight'])<threshold


def decision(row,image,threshold=.01,confidence_threshold=.95):
    reject=history_rejected(row,threshold)
    pred=image['prediction'] if reject else row['prediction']
    confidence=float(image['confidence'] if reject else row['confidence'])
    return {'history_abstained':reject,'prediction':pred,'confidence':confidence,
            'reading_status':'candidate' if confidence>=confidence_threshold else 'review_or_recapture'}


def summary(rows):
    n=len(rows);reject=[r for r in rows if r['history_abstained']]
    accepted=[r for r in rows if r['reading_status']=='candidate']
    image_correct=sum(r['image_correct'] for r in rows)
    return {'n':n,'history_abstained_n':len(reject),'history_abstained_rate':div(len(reject),n),
            'raw_gate_below_001_n':sum(r['gate']<.01 for r in rows),
            'mean_gate':float(np.mean([r['gate'] for r in rows])),
            'mean_effective_history_weight':float(np.mean([r['effective_history_weight'] for r in rows])),
            'image_exact_n':image_correct,'image_accuracy':div(image_correct,n),
            'soft_exact_n':sum(r['soft_correct'] for r in rows),'soft_accuracy':div(sum(r['soft_correct'] for r in rows),n),
            'abstain_exact_n':sum(r['exact'] for r in rows),'abstain_accuracy':div(sum(r['exact'] for r in rows),n),
            'soft_harmed_n':sum(r['image_correct'] and not r['soft_correct'] for r in rows),
            'soft_corrected_n':sum(not r['image_correct'] and r['soft_correct'] for r in rows),
            'abstain_harmed_n':sum(r['image_correct'] and not r['exact'] for r in rows),
            'abstain_corrected_n':sum(not r['image_correct'] and r['exact'] for r in rows),
            'soft_harm_rate_given_image_correct':div(sum(r['image_correct'] and not r['soft_correct'] for r in rows),image_correct),
            'abstain_harm_rate_given_image_correct':div(sum(r['image_correct'] and not r['exact'] for r in rows),image_correct),
            'rejected_but_soft_prediction_differs_from_image_n':sum(r['soft_prediction']!=r['image_prediction'] for r in reject),
            'accepted_n':len(accepted),'coverage':div(len(accepted),n),
            'accepted_wrong_n':sum(not r['exact'] for r in accepted),
            'accepted_error_rate':div(sum(not r['exact'] for r in accepted),len(accepted)),
            'reading_abstained_n':n-len(accepted)}


def run():
    if OUT.exists():raise ValueError('Analysis already exists; preserve its frozen thresholds')
    OUT.mkdir(parents=True)
    source_audit=json.loads((SOURCE/'verification.json').read_text())
    if sha(SOURCE/'details.csv')!=source_audit['details_sha256']:raise ValueError('Original history predictions changed')
    histories=[json.loads(l) for l in (SOURCE/'histories.jsonl').read_text().splitlines()]
    if sha(SOURCE/'histories.jsonl')!=source_audit['histories_sha256']:raise ValueError('Original histories changed')
    protocol={'source':str(SOURCE.relative_to(ROOT)),'source_details_sha256':sha(SOURCE/'details.csv'),
              'histories_sha256':sha(SOURCE/'histories.jsonl'),'source_protocol_sha256':sha(SOURCE/'protocol.json'),
              'branches':BRANCHES,'frames':5,'levels':list(range(6)),'policies':POLICIES,
              'history_thresholds':THRESHOLDS,'primary_threshold':.01,'reading_confidence_threshold':.95,
              'rejection_rule':'Reject history iff effective_history_weight < threshold; return frozen image-only prediction/confidence. No history scenario, corruption tag or truth in the decision.',
              'raw_gate_is_not_mismatch_probability':True,'mismatch_evaluation_families':MISMATCH,
              'detector_auc_groups':'Positive: injected unrelated/replaced histories. Negative: clean simulated histories. Excludes missing and ambiguous partial corruptions.',
              'scope':'Real source crops with artificial camera attacks and simulated histories. Original crop geometry; excludes new manual-alignment variants.',
              'no_new_training':True,'thresholds_not_fitted':True,'analysis_code_sha256':sha(Path(__file__))}
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2))
    originals={};selected=[]
    with (SOURCE/'details.csv').open(newline='',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['frames']!='5' or r['branch'] not in BRANCHES:continue
            key=r['case_id'],r['history_id'],r['branch']
            if r['policy']=='image_only':originals[key]=r
            elif r['policy'] in POLICIES:selected.append(r)
    by_history={r['history_id']:r for r in histories}
    derived=[];groups=defaultdict(list)
    with (OUT/'details.csv').open('w',newline='',encoding='utf-8') as f:
        writer=None
        for r in selected:
            image=originals[r['case_id'],r['history_id'],r['branch']]
            h=by_history[r['history_id']]['history']['readings'];valid=[(i,x) for i,x in enumerate(h) if x is not None]
            last=valid[-1][1] if valid else None
            base=int(np.floor(last)) if last is not None else None
            # Evaluation attributes: window membership is not supplied to the decision.
            outside_image=base is not None and not (base<=int(image['prediction'])<=base+1500)
            outside_truth=base is not None and not (base<=int(r['truth'])<=base+1500)
            if r['scenario'] in MISMATCH:family='MISMATCH'
            elif r['scenario']=='clean':family='CLEAN'
            elif r['scenario']=='none':family='NO_HISTORY'
            else:family='OTHER_CORRUPTION'
            for threshold in THRESHOLDS:
                d=decision(r,image,threshold)
                row={k:r[k] for k in ('case_id','source_id','history_id','dataset','scenario','branch','policy','truth')}
                row.update(level=int(r['level']),threshold=threshold,family=family,
                           image_prediction=image['prediction'],image_correct=image['prediction']==r['truth'],
                           soft_prediction=r['prediction'],soft_correct=r['prediction']==r['truth'],
                           gate=float(r['gate']),effective_history_weight=float(r['effective_history_weight']),
                           image_outside_history_window=outside_image,truth_outside_history_window=outside_truth,
                           **d,exact=d['prediction']==r['truth'])
                if row['history_abstained'] and row['prediction']!=image['prediction']:raise ValueError('Abstention did not use image fallback')
                if r['scenario']=='none' and not row['history_abstained']:raise ValueError('Missing history should be rejected')
                if writer is None:writer=csv.DictWriter(f,fieldnames=list(row));writer.writeheader()
                writer.writerow(row);derived.append(row)
                if threshold!=.01:continue
                for label in ('ALL',family,'SCENARIO:'+r['scenario']):
                    groups[r['dataset'],r['branch'],r['policy'],label].append(row)
                if outside_image:groups[r['dataset'],r['branch'],r['policy'],'IMAGE_OUTSIDE_HISTORY_WINDOW'].append(row)
                if outside_truth:groups[r['dataset'],r['branch'],r['policy'],'TRUTH_OUTSIDE_HISTORY_WINDOW'].append(row)
    summaries=[{'dataset':d,'branch':b,'policy':p,'group':g,'threshold':.01,**summary(rows)}
               for (d,b,p,g),rows in sorted(groups.items())]
    sweeps=[];discrimination=[]
    for d in ('yamaton','quanhui'):
        for b in BRANCHES:
            for policy in POLICIES:
                pool=[r for r in derived if r['dataset']==d and r['branch']==b and r['policy']==policy]
                for threshold in THRESHOLDS:
                    for group in ('MISMATCH','CLEAN'):
                        part=[r for r in pool if r['threshold']==threshold and r['family']==group]
                        sweeps.append({'dataset':d,'branch':b,'policy':policy,'group':group,'threshold':threshold,**summary(part)})
                part=[r for r in pool if r['threshold']==.01 and r['family'] in ('MISMATCH','CLEAN')]
                positive=[r['family']=='MISMATCH' for r in part]
                score=[1-r['effective_history_weight'] for r in part]
                discrimination.append({'dataset':d,'branch':b,'policy':policy,'n':len(part),
                     'positive_n':sum(positive),'negative_n':len(part)-sum(positive),
                     'auroc':auc(positive,score),'average_precision':ap(positive,score)})
    result={'protocol_sha256':sha(OUT/'protocol.json'),'source_photos':118,'input_source_rows':len(selected),
            'derived_rows':len(derived),'primary_threshold':.01,'summary':summaries,
            'threshold_sensitivity':sweeps,'mismatch_vs_clean_discrimination':discrimination}
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
    for name,rows in [('summary',summaries),('sensitivity',sweeps),('discrimination',discrimination)]:
        with (OUT/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'verification.json').write_text(json.dumps({'source_details_unchanged':sha(SOURCE/'details.csv')==protocol['source_details_sha256'],
          'source_histories_unchanged':sha(SOURCE/'histories.jsonl')==protocol['histories_sha256'],
          'decision_uses_only_effective_weight_and_confidence':True,
          'every_rejected_history_returns_image_prediction':True,'no_model_fitting':True,'no_threshold_fitting':True,
          'details_sha256':sha(OUT/'details.csv'),'derived_rows':len(derived)},indent=2))
    print(f'Complete: {len(selected)} frozen five-frame comparisons; {len(derived)} threshold diagnostic rows',flush=True)


if __name__=='__main__':run()
