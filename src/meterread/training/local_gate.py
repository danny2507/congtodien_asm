"""Pilot local soft gate: paired rooms, validation selection, then fresh holdout."""
from __future__ import annotations
import argparse
import copy
import csv
import itertools
import json
from pathlib import Path
import time

import numpy as np
import torch

from meterread.datasets.local_gate import generate,LocalGateDataset
from meterread.history.local_gate import LocalGate,posterior,LOCAL_NAMES
from meterread.history.gate_v2 import gate_transform
from meterread.training.history_gate_v2 import vector_rule
from meterread.preprocessing.images import sha256
from meterread.preprocessing.wheel_quality import QUALITY_NAMES


def tensor_data(dataset,device,quality=True,normalization=None):
    a=dataset.arrays
    glob=a['global'].copy();local=a['local'].copy()
    if not quality:glob[:,-20:]=0.;local[:,:,-len(QUALITY_NAMES):]=0.
    if normalization is None:
        normalization={'global_mean':glob.mean(0).tolist(),'global_std':np.maximum(glob.std(0),.01).tolist(),
                       'local_mean':local.mean((0,1)).tolist(),'local_std':np.maximum(local.std((0,1)),.01).tolist()}
    glob=np.clip((glob-np.asarray(normalization['global_mean']))/np.asarray(normalization['global_std']),-8,8)
    local=np.clip((local-np.asarray(normalization['local_mean']))/np.asarray(normalization['local_std']),-8,8)
    data={k:torch.as_tensor(v,device=device) for k,v in a.items() if k not in ('global','local')}
    data['global']=torch.tensor(glob,dtype=torch.float32,device=device)
    data['local']=torch.tensor(local,dtype=torch.float32,device=device)
    for key in ('base_gate','base_overlap','truth_log_image','has_history'):
        data[key]=data[key].float()
    return data,normalization


def take(data,indices):return {k:v[indices] for k,v in data.items()}


def rank(m):return m['correct_n'],-m['harmed_n'],-m['nll']


@torch.inference_mode()
def predict(model,data):
    predictions=[];conf=[];gates=[];wheels=[];nll=[]
    for indices in torch.arange(len(data['truth']),device=data['truth'].device).split(256):
        b=take(data,indices)
        g,local,powers=model(b['global'],b['local'],b['base_gate'],b['has_history'])
        scores,truth_log,_=posterior(b,g,powers)
        best=scores.argmax(1)
        predictions.extend(b['values'].gather(1,best[:,None]).squeeze(1).cpu().tolist())
        conf.extend(scores.gather(1,best[:,None]).squeeze(1).exp().cpu().tolist())
        gates.extend(g.cpu().tolist());wheels.extend(local.cpu().tolist());nll.extend((-truth_log).cpu().tolist())
    return {'prediction':np.array(predictions),'confidence':np.array(conf),'gate':np.array(gates),
            'wheel_gates':np.array(wheels),'nll':np.array(nll)}


def metrics(pred,truth,image,nll):
    exact=pred==truth
    return {'n':len(truth),'correct_n':int(exact.sum()),'exact_accuracy':float(exact.mean()),
            'harmed_n':int(((image==truth)&~exact).sum()),
            'corrected_n':int(((image!=truth)&exact).sum()),'nll':float(np.mean(nll))}


def score_output(output,dataset):
    a=dataset.arrays
    return metrics(output['prediction'],a['truth'],a['image_prediction'],output['nll'])


def parameter_count(model):return sum(p.numel() for p in model.parameters())


def fit(train,val,output,name,quality,scalar,counterfactual,epochs,device,seed=137):
    torch.manual_seed(seed)
    train_data,norm=tensor_data(train,device,quality)
    val_data,_=tensor_data(val,device,quality,norm)
    ng,nl=train_data['global'].shape[-1],train_data['local'].shape[-1]
    hidden=32
    if scalar:
        target=parameter_count(LocalGate(ng,nl))
        hidden=min(range(1,129),key=lambda h:abs(parameter_count(LocalGate(ng,nl,h,True))-target))
    args={'n_global':ng,'n_local':nl,'hidden':hidden,'scalar':scalar}
    model=LocalGate(**args).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    indices=torch.arange(len(train),device=device)
    if not counterfactual:
        # Match update/record budgets: repeat clean views instead of presenting
        # their three alternative ledgers. Unique training rooms remain equal.
        indices=indices[~train_data['counterfactual']].repeat(4)
    initial=predict(model,val_data);best_metrics=score_output(initial,val)
    best=copy.deepcopy(model.state_dict());best_epoch=0;patience=0;log=[{'epoch':0,**best_metrics}]
    started=time.time()
    for epoch in range(1,epochs+1):
        model.train()
        for ids in indices[torch.randperm(len(indices),device=device)].split(128):
            b=take(train_data,ids);optimizer.zero_grad()
            g,local,powers=model(b['global'],b['local'],b['base_gate'],b['has_history'])
            scores,truth_log,_=posterior(b,g,powers)
            # Reading NLL, balanced toward recoverable image errors. Targets are
            # used only here; no scenario/attack mask enters model features.
            help_case=(b['image_prediction']!=b['truth'])&(b['truth_index']>=0)
            weights=torch.where(help_case,4.,1.)
            nll=(-truth_log*weights).mean()
            loss=nll+.002*(torch.log(powers)**2).mean()
            if not torch.isfinite(loss):raise ValueError('Nonfinite local gate loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
        model.eval();out=predict(model,val_data);m=score_output(out,val)
        log.append({'epoch':epoch,**m})
        if rank(m)>rank(best_metrics):
            best_metrics=m;best=copy.deepcopy(model.state_dict());best_epoch=epoch;patience=0
        else:patience+=1
        if epoch%5==0:print(f'{name}: epoch {epoch}, val {m["exact_accuracy"]:.4f}, harmed {m["harmed_n"]}',flush=True)
        if patience>=10:break
    model.load_state_dict(best);model.eval()
    ck={'state_dict':{k:v.cpu() for k,v in best.items()},'model_args':args,**norm,
        'quality':quality,'counterfactual':counterfactual,'local_feature_names':list(LOCAL_NAMES),
        'seed':seed,'best_epoch':best_epoch,'validation':best_metrics,'parameters':parameter_count(model),
        'train_records':len(indices),'seconds':time.time()-started}
    torch.save(ck,output/(name+'.pt'))
    (output/(name+'_training.json')).write_text(json.dumps({'checkpoint':{k:v for k,v in ck.items() if k!='state_dict'},'log':log},indent=2))
    print(name,best_metrics,'best epoch',best_epoch,'seconds',ck['seconds'],flush=True)
    del train_data,val_data,model
    if device.startswith('cuda'):torch.cuda.empty_cache()
    return {k:ck[k] for k in ('validation','parameters','best_epoch','quality','counterfactual','train_records')}


@torch.inference_mode()
def fixed_policy(data,gates):
    pred=[];nll=[];conf=[]
    for ids in torch.arange(len(gates),device=data['truth'].device).split(256):
        b=take(data,ids)
        g=torch.as_tensor(gates,device=ids.device,dtype=torch.float32)[ids]
        scores,truth_log,_=posterior(b,g,torch.ones((len(ids),5),device=ids.device))
        best=scores.argmax(1)
        pred.extend(b['values'].gather(1,best[:,None]).squeeze(1).cpu().tolist())
        conf.extend(scores.gather(1,best[:,None]).squeeze(1).exp().cpu().tolist())
        nll.extend((-truth_log).cpu().tolist())
    return {'prediction':np.array(pred),'nll':np.array(nll),'confidence':np.array(conf),
            'gate':np.asarray(gates),'wheel_gates':np.full((len(gates),5),.5)}


def rule_gates(dataset,spec):
    return vector_rule({'x':dataset.arrays['global'][:,:89],
                        'has_history':dataset.arrays['has_history']},**spec)


def tune_rule(dataset,device):
    data,_=tensor_data(dataset,device)
    best=None
    # Fixed modest search on the same pilot validation as learned checkpoints.
    for threshold,strength,age in itertools.product((.001,.01,.03,.1),(.25,.5,.75,1.),(3.,12.)):
        spec={'threshold':threshold,'smoothness':1.5,'age_scale':age,'strength':strength}
        m=score_output(fixed_policy(data,rule_gates(dataset,spec)),dataset)
        if best is None or rank(m)>rank(best['validation']):best={'spec':spec,'validation':m}
    del data
    return best


def paired_interval(a,b,rows):
    # Cluster all views/history variants by independent source room.
    room_ids=list(dict.fromkeys(r['room_id'] for r in rows))
    groups={k:[] for k in room_ids}
    for i,r in enumerate(rows):groups[r['room_id']].append(i)
    a=np.asarray(a,dtype='float64');b=np.asarray(b,dtype='float64')
    diff=np.array([np.mean(a[v]-b[v]) for v in groups.values()])
    rng=np.random.default_rng(137)
    means=np.array([diff[rng.integers(len(diff),size=len(diff))].mean() for _ in range(3000)])
    return {'rooms':len(diff),'gain_pp':float(diff.mean()*100),
            'cluster_bootstrap_95_pp':(np.quantile(means,[.025,.975])*100).tolist()}


def evaluate(dataset,selection,output,split,device):
    data,_=tensor_data(dataset,device)
    all_outputs={'image_only':fixed_policy(data,np.zeros(len(dataset))),
                 'scalar_catboost_frozen':fixed_policy(data,dataset.arrays['base_gate']),
                 'rule_retuned':fixed_policy(data,rule_gates(dataset,selection['rule']['spec']))}
    del data
    for name in selection['models']:
        ck=torch.load(output/(name+'.pt'),map_location='cpu',weights_only=True)
        assert sha256(output/(name+'.pt'))==selection['model_hashes'][name]
        data,_=tensor_data(dataset,device,ck['quality'],ck)
        model=LocalGate(**ck['model_args']).to(device);model.load_state_dict(ck['state_dict']);model.eval()
        all_outputs[name]=predict(model,data)
        del data,model
    result={name:score_output(out,dataset) for name,out in all_outputs.items()}
    breakdown=[]
    for field in ('scenario','attack'):
        for value in sorted(set(r[field] for r in dataset.rows)):
            ids=np.array([i for i,r in enumerate(dataset.rows) if r[field]==value])
            for name,out in all_outputs.items():
                breakdown.append({'field':field,'value':value,'method':name,
                    **metrics(out['prediction'][ids],dataset.arrays['truth'][ids],dataset.arrays['image_prediction'][ids],out['nll'][ids])})
    comparisons={m:paired_interval(all_outputs['local_quality_cf']['prediction']==dataset.arrays['truth'],
                                  out['prediction']==dataset.arrays['truth'],dataset.rows)
                 for m,out in all_outputs.items() if m!='local_quality_cf'}
    path=output/f'{split}_details.csv'
    with path.open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=['id','room_id','scenario','attack','level','method','truth','image_prediction',
                    'prediction','confidence','gate','wheel_gates','harmed','corrected'])
        writer.writeheader()
        for name,out in all_outputs.items():
            for i,row in enumerate(dataset.rows):
                truth=int(dataset.arrays['truth'][i]);image=int(dataset.arrays['image_prediction'][i]);pred=int(out['prediction'][i])
                writer.writerow({k:row[k] for k in ('id','room_id','scenario','attack','level')}|
                    {'method':name,'truth':truth,'image_prediction':image,'prediction':pred,
                     'confidence':out['confidence'][i],'gate':out['gate'][i],
                     'wheel_gates':json.dumps(out['wheel_gates'][i].tolist()),
                     'harmed':image==truth and pred!=truth,'corrected':image!=truth and pred==truth})
    results={'split':split,'rooms':dataset.manifest['rooms'],'summary':result,'breakdown':breakdown,'comparisons':comparisons}
    (output/f'{split}_results.json').write_text(json.dumps(results,indent=2))
    print(split,json.dumps(result),flush=True)
    return results


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=Path('runs/local_history_gate_pilot'))
    p.add_argument('--train-rooms',type=int,default=1024);p.add_argument('--val-rooms',type=int,default=256)
    p.add_argument('--test-rooms',type=int,default=512);p.add_argument('--stress-rooms',type=int,default=256)
    p.add_argument('--epochs',type=int,default=40);p.add_argument('--device',default='cuda')
    args=p.parse_args(argv);torch.set_num_threads(4);args.output.mkdir(parents=True,exist_ok=True)
    data_root=args.output/'data';selection_path=args.output/'selection.json'
    if selection_path.exists():
        selection=json.loads(selection_path.read_text())
        if selection['protocol']!={k:v for k,v in vars(args).items() if k!='output'}:raise ValueError('Frozen pilot protocol differs')
    else:
        train=generate(data_root,'train',args.train_rooms,args.device)
        val=generate(data_root,'validation',args.val_rooms,args.device)
        assert not {r['room_id'] for r in train.rows}&{r['room_id'] for r in val.rows}
        specs=[('local_quality_cf',True,False,True),('scalar_quality_cf',True,True,True),
               ('local_noquality_cf',False,False,True),('local_quality_nocf',True,False,False)]
        models={}
        for name,quality,scalar,cf in specs:
            models[name]=fit(train,val,args.output,name,quality,scalar,cf,args.epochs,args.device)
        rule=tune_rule(val,args.device)
        selection={'primary':'local_quality_cf','models':models,'rule':rule,
                   'protocol':{k:v for k,v in vars(args).items() if k!='output'},
                   'model_hashes':{n:sha256(args.output/(n+'.pt')) for n in models},
                   'training_data_sha256':train.manifest['cache_sha256'],
                   'validation_data_sha256':val.manifest['cache_sha256'],
                   'formula':'P=(1-w)P_image+w*normalize(H*product(P_image_j^alpha_j)); alpha=exp(1.5*(1-2*g_j)); w=global_gate*overlap(powered_normalized_OCR,H)',
                   'holdout_status':'New disjoint room seeds; generated after this selection file.'}
        selection_path.write_text(json.dumps(selection,indent=2))
        del train,val
    for split,count in (('test',args.test_rooms),('stress',args.stress_rooms)):
        if (args.output/f'{split}_results.json').exists():continue
        dataset=generate(data_root,split,count,args.device,sha256(selection_path))
        evaluate(dataset,selection,args.output,split,args.device)
        del dataset


if __name__=='__main__':main()
