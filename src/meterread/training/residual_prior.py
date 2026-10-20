"""Matched prior-injection baselines and modular bounded-residual network."""
import argparse
import copy
import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from meterread.datasets.local_gate import LocalGateDataset,generate,SPLIT_SEEDS
from meterread.history.residual_prior import compact_record,ResidualPriorNetwork,residual_posterior,verified_image_probability
from meterread.preprocessing.images import sha256
from meterread.training.local_gate import tensor_data,predict,score_output,fixed_policy,rule_gates,take,rank,paired_interval
from meterread.history.local_gate import LocalGate


def compact(dataset,path):
    cache=path.with_suffix('.npz');manifest=path.with_suffix('.json')
    if cache.exists():
        meta=json.loads(manifest.read_text())
        assert meta['source_sha256']==dataset.manifest['cache_sha256']
        assert meta['sha256']==sha256(cache)
        return dict(np.load(cache))
    start=time.time();items=[]
    for i,row in enumerate(dataset.rows):items.append(compact_record(dataset.arrays,row,i))
    arrays={k:np.asarray([r[k] for r in items]) for k in items[0]}
    np.savez_compressed(cache,**arrays)
    manifest.write_text(json.dumps({'source_sha256':dataset.manifest['cache_sha256'],'sha256':sha256(cache),
                                   'records':len(dataset),'seconds':time.time()-start}))
    return arrays


def normalize(arrays,device,norm=None):
    if norm is None:
        norm={}
        for k,axis in (('global',0),('local',(0,1))):
            norm[k+'_mean']=arrays[k].mean(axis).tolist()
            norm[k+'_std']=np.maximum(arrays[k].std(axis),.01).tolist()
    data={k:torch.as_tensor(v,device=device) for k,v in arrays.items()}
    for k in ('global','local'):
        data[k]=torch.tensor(np.clip((arrays[k]-np.array(norm[k+'_mean']))/np.array(norm[k+'_std']),-8,8),dtype=torch.float32,device=device)
    for k in ('has_history','base_gate','base_overlap'):data[k]=data[k].float()
    return data,norm


@torch.inference_mode()
def output(data,model=None,policy=None):
    result={k:[] for k in ('prediction','confidence','nll','budget','kl')}
    start=time.perf_counter()
    for ids in torch.arange(len(data['truth']),device=data['truth'].device).split(256):
        b=take(data,ids)
        if model is not None:delta,budget,_=model(b)
        else:delta,budget=policy(b)
        scores,truth,kl=residual_posterior(b,delta)
        best=scores.argmax(1)
        result['prediction'].extend(b['values'].gather(1,best[:,None]).squeeze(1).cpu().tolist())
        result['confidence'].extend(scores.gather(1,best[:,None]).squeeze(1).exp().cpu().tolist())
        result['nll'].extend((-truth).cpu().tolist());result['budget'].extend(budget.cpu().tolist());result['kl'].extend(kl.cpu().tolist())
    result={k:np.asarray(v) for k,v in result.items()}
    result['seconds']=time.perf_counter()-start
    return result


def policy(kind,strength=1.,cap=4.,k=64):
    def apply(b):
        prior=(b['prior_log']+np.log(100000)).clamp(-20,20)
        base=b['base_gate']*b['has_history']
        if kind=='tempered_prior':delta=strength*base[:,None]*prior
        elif kind=='bounded_prior':delta=cap*base[:,None]*torch.tanh(strength*prior/4)
        elif kind=='image_topk_prior':
            rank=torch.argsort(torch.argsort(-b['image_log'],dim=1),dim=1)
            delta=strength*base[:,None]*prior*(rank<k)
        elif kind=='prior_only':
            # Decode H alone over its selected 64 highest-mass candidates.
            # This remains diagnostic: missing history retains the image.
            delta=(b['prior_log']-b['image_log'])*b['has_history'][:,None]
        elif kind=='image_only':delta=torch.zeros_like(b['image_log'])
        else:raise ValueError(kind)
        return delta,base*cap
    return apply


def fit(train,val,train_ds,val_ds,root,name,args,epochs,seed,harm_penalty):
    torch.manual_seed(seed);device=train['truth'].device
    model=ResidualPriorNetwork(**args).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    best=copy.deepcopy(model.state_dict());best_metric=score_output(output(val,model),val_ds);best_epoch=0;patience=0
    log=[];started=time.time()
    for epoch in range(1,epochs+1):
        model.train()
        for ids in torch.randperm(len(train_ds),device=device).split(128):
            b=take(train,ids);optimizer.zero_grad();delta,budget,help_logits=model(b)
            scores,truth_log,kl=residual_posterior(b,delta)
            correct=b['image_prediction']==b['truth'];recoverable=(~correct)&(b['truth_index']>=0)
            nll=(-truth_log*torch.where(recoverable,4.,1.)).mean()
            regularizer=(kl*correct).mean()
            loss=nll+harm_penalty*regularizer+.0005*(delta**2).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite residual loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);optimizer.step()
        model.eval();metrics=score_output(output(val,model),val_ds);log.append({'epoch':epoch,**metrics})
        if rank(metrics)>rank(best_metric):best_metric=metrics;best=copy.deepcopy(model.state_dict());best_epoch=epoch;patience=0
        else:patience+=1
        if epoch%5==0:print(name,'epoch',epoch,'val',metrics['exact_accuracy'],'harm',metrics['harmed_n'],flush=True)
        if patience>=8:break
    ck={'model_args':args,'state_dict':{k:v.cpu() for k,v in best.items()},'seed':seed,'harm_penalty':harm_penalty,
        'validation':best_metric,'best_epoch':best_epoch,'seconds':time.time()-started,
        'parameters':sum(p.numel() for p in model.parameters())}
    torch.save(ck,root/(name+'.pt'))
    (root/(name+'_training.json')).write_text(json.dumps({k:v for k,v in ck.items() if k!='state_dict'}|{'log':log},indent=2))
    print('finished',name,best_metric,flush=True)
    return {k:v for k,v in ck.items() if k!='state_dict'}


def old_models(dataset,device):
    root=Path('runs/local_history_gate_pilot');sel=json.loads((root/'selection.json').read_text())
    data,_=tensor_data(dataset,device)
    outputs={}
    for name,gates in [('image_only',np.zeros(len(dataset))),('scalar_catboost',dataset.arrays['base_gate']),
                       ('rule_retuned',rule_gates(dataset,sel['rule']['spec'])),('always_history',np.ones(len(dataset)))]:
        started=time.perf_counter();outputs[name]=fixed_policy(data,gates)
        outputs[name]['seconds']=time.perf_counter()-started
    del data
    for name in ('local_quality_cf','scalar_quality_cf','local_noquality_cf','local_quality_nocf'):
        ck=torch.load(root/(name+'.pt'),map_location='cpu',weights_only=True)
        assert sha256(root/(name+'.pt'))==sel['model_hashes'][name]
        data,_=tensor_data(dataset,device,ck['quality'],ck)
        model=LocalGate(**ck['model_args']).to(device);model.load_state_dict(ck['state_dict']);model.eval()
        started=time.perf_counter();outputs[name]=predict(model,data)
        outputs[name]['seconds']=time.perf_counter()-started
        del data,model
    return outputs


def evaluate(ds,arr,selection,root,split,device):
    data,_=normalize(arr,device,selection['normalization'])
    outputs=old_models(ds,device)
    for name,spec in selection['policies'].items():outputs[name]=output(data,policy=policy(**spec))
    for name,meta in selection['models'].items():
        assert sha256(root/(name+'.pt'))==selection['hashes'][name]
        ck=torch.load(root/(name+'.pt'),map_location=device,weights_only=True)
        model=ResidualPriorNetwork(**ck['model_args']).to(device);model.load_state_dict(ck['state_dict']);model.eval()
        outputs[name]=output(data,model)
    selected=selection['selected'];selected_out=outputs[selected]
    # History as verifier: score the ORIGINAL image reading, never substitute
    # the confidence of a different fused MAP prediction.
    source=ds.arrays
    prior=np.exp(source['log_prior'])
    verifier_started=time.perf_counter()
    verifier_conf=verified_image_probability(source)
    outputs['history_verifier']={**outputs['image_only'],'confidence':verifier_conf,
                                'nll':-np.log(np.maximum(verifier_conf,1e-30)),
                                'seconds':time.perf_counter()-verifier_started}
    # Prior-only abstains on missing/out-of-range histories (prediction -1).
    has=source['has_history'];prior_idx=source['log_prior'].argmax(1)
    forecast=source['values'][np.arange(len(ds)),prior_idx].copy();forecast[~has]=-1
    matches=(source['values']==source['truth'][:,None])&source['valid']
    htruth=np.where(matches,prior,0.).sum(1);htruth[~has]=0.
    outputs['history_only']={'prediction':forecast,'confidence':np.where(has,prior.max(1),0.),
                             'nll':-np.log(np.maximum(htruth,1e-30))}
    rows=[];summary={};breakdown=[]
    for name,out in outputs.items():
        m=score_output(out,ds);accept=out['confidence']>=.95
        m.update(accepted_n=int(accept.sum()),accepted_wrong_n=int((accept&(out['prediction']!=arr['truth'])).sum()),
                 coverage=float(accept.mean()),mean_budget=float(out['budget'].mean()) if 'budget' in out else None,
                 inference_seconds=out.get('seconds'),
                 candidate_recall=float((arr['truth_index']>=0).mean()) if name in selection['models'] or name in selection['policies'] else None)
        if name=='history_verifier':m['nll']=None;m['confidence_semantics']='scalar fused probability assigned to original image reading'
        if name=='history_only':m['nll']=None;m['returned_n']=int(has.sum());m['return_coverage']=float(has.mean())
        summary[name]=m
        for field in ('scenario','attack'):
            for value in sorted(set(r[field] for r in ds.rows)):
                ids=np.array([i for i,r in enumerate(ds.rows) if r[field]==value])
                partial={k:v[ids] for k,v in out.items() if isinstance(v,np.ndarray)}
                from meterread.training.local_gate import metrics
                by_group={'method':name,'field':field,'value':value,
                    **metrics(partial['prediction'],arr['truth'][ids],arr['image_prediction'][ids],partial['nll'])}
                if name in ('history_verifier','history_only'):by_group['nll']=None
                breakdown.append(by_group)
        for i,r in enumerate(ds.rows):
            pred=int(out['prediction'][i]);truth=int(arr['truth'][i]);image=int(arr['image_prediction'][i])
            rows.append({'id':r['id'],'room_id':r['room_id'],'method':name,'truth':truth,'image_prediction':image,
                         'prediction':pred,'confidence':float(out['confidence'][i]),'exact':pred==truth,
                         'harmed':image==truth and pred!=truth,'corrected':image!=truth and pred==truth})
    with (root/f'{split}_details.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    comparisons={m:paired_interval(selected_out['prediction']==arr['truth'],out['prediction']==arr['truth'],ds.rows)
                 for m,out in outputs.items() if m!=selected}
    # Secondary accuracy configuration is derived solely from the frozen
    # validation records, never from ranking this cohort.
    secondary=max(selection['models'],key=lambda n:rank(selection['models'][n]['validation']))
    secondary_comparisons={m:paired_interval(outputs[secondary]['prediction']==arr['truth'],
                            outputs[m]['prediction']==arr['truth'],ds.rows)
                           for m in ('rule_retuned','scalar_catboost','local_quality_cf','bounded_mlp') if m!=secondary}
    result={'split':split,'selected_before_test':selected,'rooms':ds.manifest['rooms'],'summary':summary,
            'cohort_exclusions':ds.manifest.get('cohort_exclusions',{}),
            'comparisons':comparisons,'secondary_accuracy_selected_on_validation':secondary,
            'secondary_comparisons':secondary_comparisons,'breakdown':breakdown,
            'selection_sha256':sha256(root/'selection.json')}
    (root/f'{split}_results.json').write_text(json.dumps(result,indent=2))
    print(split,json.dumps(summary),flush=True)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=Path('runs/residual_prior_v1'))
    p.add_argument('--epochs',type=int,default=35);p.add_argument('--device',default='cuda');p.add_argument('--smoke',action='store_true')
    args=p.parse_args(argv);root=args.output;root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(4)
    if args.device.startswith('cuda'):torch.cuda.reset_peak_memory_stats()
    source=Path('runs/local_gate_smoke_v2/data' if args.smoke else 'runs/local_history_gate_pilot/data')
    selection_path=root/'selection.json'
    if not selection_path.exists():
        train_ds=LocalGateDataset(source,'train');val_ds=LocalGateDataset(source,'validation')
        train_arr=compact(train_ds,root/'train_compact');val_arr=compact(val_ds,root/'val_compact')
        train,norm=normalize(train_arr,args.device);val,_=normalize(val_arr,args.device,norm)
        policies={};policy_validation={}
        for kind in ('tempered_prior','bounded_prior','image_topk_prior'):
            best=None
            for strength,cap in itertools.product((.1,.3,1.,3.),(1.,2.,4.,8.) if kind=='bounded_prior' else (4.,)):
                spec={'kind':kind,'strength':strength,'cap':cap,'k':10 if kind=='image_topk_prior' else 64}
                m=score_output(output(val,policy=policy(**spec)),val_ds)
                if best is None or rank(m)>rank(best[1]):best=(spec,m)
            policies[kind]=best[0];policy_validation[kind]=best[1]
        configs=[('bounded_mlp',{'architecture':'flat','cap':4.},.25),
                 ('modular_bounded',{'architecture':'modular','cap':4.},.25),
                 ('modular_nohistory',{'architecture':'modular','cap':4.,'history':False},.25),
                 ('modular_noquality',{'architecture':'modular','cap':4.,'quality':False},.25),
                 ('modular_relaxed',{'architecture':'modular','cap':12.},0.),
                 ('modular_conservative',{'architecture':'modular','cap':2.},1.)]
        if not args.smoke:configs+=[('modular_seed237',{'architecture':'modular','cap':4.},.25)]
        models={}
        for name,config,penalty in configs:
            models[name]=fit(train,val,train_ds,val_ds,root,name,config,2 if args.smoke else args.epochs,
                             237 if name.endswith('237') else 137,penalty)
        # Primary compares the cap-4 and cap-2 variants on validation;
        # seed 237 and relaxed cap 12 remain separate comparisons.
        eligible=('modular_bounded','modular_conservative')
        selected=max(eligible,key=lambda n:rank(models[n]['validation']))
        selection={'selected':selected,'models':models,'policies':policies,'policy_validation':policy_validation,
                   'normalization':norm,'hashes':{n:sha256(root/(n+'.pt')) for n in models},
                   'counts':{'test':8 if args.smoke else 1024,'stress':8 if args.smoke else 512},
                   'source_train_hash':train_ds.manifest['cache_sha256'],'source_validation_hash':val_ds.manifest['cache_sha256'],
                   'seeds':{'test':2026102103,'stress':2026102104},
                   'data_status':'Only old pilot train/validation reused; old test/stress not used for fitting or selection.',
                   'candidate_policy':'Union image top64 + history top64; first outside image candidate unchanged; no truth injection.'}
        selection_path.write_text(json.dumps(selection,indent=2));del train,val,train_ds,val_ds
    selection=json.loads(selection_path.read_text())
    for split in ('test','stress'):
        if (root/f'{split}_results.json').exists():continue
        SPLIT_SEEDS[split]=selection['seeds'][split]
        ds=generate(root/'data',split,selection['counts'][split],args.device,sha256(selection_path))
        arr=compact(ds,root/f'{split}_compact');evaluate(ds,arr,selection,root,split,args.device)
    if args.device.startswith('cuda'):
        (root/'gpu.json').write_text(json.dumps({'peak_allocated_mb':torch.cuda.max_memory_allocated()/2**20,
                                                'peak_reserved_mb':torch.cuda.max_memory_reserved()/2**20}))


if __name__=='__main__':main()
