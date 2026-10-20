"""Bounded late prior injection with separate wheel/history/matching branches.

Image probabilities are never softened or overwritten. A small candidate set
receives bounded log-score residuals; all other readings retain their original
image scores. The normalizer includes the entire 100,000-reading image space.
"""
from __future__ import annotations
import numpy as np
import torch
from torch import nn


def image_beam(log_probs,k=65):
    """Exact top-k for a factorized five-wheel distribution (no truth input)."""
    values=np.array([0],dtype='int32');scores=np.array([0.],dtype='float64')
    for wheel in log_probs:
        new=(scores[:,None]+wheel[None]).reshape(-1)
        order=np.argsort(-new,kind='stable')[:k]
        values=(values[:,None]*10+np.arange(10)).reshape(-1)[order]
        scores=new[order]
    return values,scores


def ledger_tokens(history,max_length=18):
    """Observable signed deltas/missingness/age, never simulator error labels."""
    readings=list(history['readings'])[-max_length:]
    water=history.get('water') or []
    water=water[-len(readings):] if water else []
    last=next((float(x) for x in reversed(readings) if x is not None),0.)
    output=np.zeros((max_length,8),dtype='float32');mask=np.zeros(max_length,dtype=bool)
    for i,r in enumerate(readings):
        previous=readings[i-1] if i else None
        delta=float(r-previous) if r is not None and previous is not None else 0.
        output[i]=[np.sign(delta)*np.log1p(abs(delta))/8.,float(r is not None),
                   float(previous is not None),np.log1p(len(readings)-i)/3.,
                   np.clip((float(r)-last)/1500.,-10,10) if r is not None else 0.,
                   np.log1p(max(water[i],0))/4. if water and water[i] is not None else 0.,
                   float(bool(water) and water[i] is not None),i/max(len(readings)-1,1)]
        mask[i]=True
    # Empty history still has a valid dummy token for attention; output is gated off.
    if not mask.any():mask[0]=True
    return output,mask


def verified_image_probability(source):
    """Scalar fused probability assigned to the original image MAP reading."""
    digits=source['digits'].astype('int64')
    likelihood=np.exp(source['log_probs'][np.arange(len(digits))[:,None,None],
                                         np.arange(5)[None,None,:],digits].sum(-1))
    prior=np.exp(source['log_prior']);z=(prior*likelihood).sum(1)
    weight=source['base_gate']*source['base_overlap']
    image_pi=np.exp(source['log_probs'].max(-1).sum(1))
    h_image=np.where(source['values']==source['image_prediction'][:,None],prior,0.).sum(1)
    return np.clip((1-weight)*image_pi+weight*h_image*image_pi/np.maximum(z,1e-300),0,1)


def compact_record(a,row,i,k_image=64,k_prior=64):
    logs=a['log_probs'][i].astype('float64');image=int(a['image_prediction'][i])
    beam,_=image_beam(logs,k_image+k_prior+1)
    keep=a['valid'][i] & np.isfinite(a['log_prior'][i])
    prior_values=a['values'][i][keep];prior_logs=a['log_prior'][i][keep]
    if not a['has_history'][i]:prior_values=np.empty(0,dtype=int);prior_logs=np.empty(0)
    chosen_prior=prior_values[np.argsort(-prior_logs,kind='stable')[:k_prior]]
    values=list(dict.fromkeys([*map(int,beam[:k_image]),*map(int,chosen_prior)]))
    # First unmodified image candidate bounds every remaining outside candidate.
    fallback=next(int(v) for v in beam if int(v) not in values)
    values.append(fallback)
    capacity=k_image+k_prior+1;n=len(values)
    v=np.full(capacity,-1,dtype='int32');v[:n]=values
    digits=np.zeros((capacity,5),dtype='int64');digits[:n]=(v[:n,None]//10**np.arange(4,-1,-1))%10
    log_image=np.full(capacity,-100.,dtype='float32')
    log_image[:n]=logs[np.arange(5)[None],digits[:n]].sum(1)
    lookup={int(v):float(p) for v,p in zip(prior_values,prior_logs)}
    lp=np.array([lookup.get(int(x),-40.) for x in v],dtype='float32')
    best=float(np.max(prior_logs)) if len(prior_logs) else -40.
    mass=np.exp(prior_logs);mean=float(np.dot(prior_values,mass)/max(mass.sum(),1e-30)) if len(mass) else image
    sigma=float(np.sqrt(np.dot((prior_values-mean)**2,mass)/max(mass.sum(),1e-30))) if len(mass) else 1.
    delta=log_image-float(logs.max(1).sum()); changed=digits!=logs.argmax(1)
    local=a['local'][i];features=np.stack([
        np.maximum(delta,-40)/10.,np.maximum(lp-best,-40)/10.,np.maximum(lp,-40)/10.,
        np.clip((v-mean)/max(sigma,1.),-10,10),np.log1p(abs(v-image))/10.,changed.mean(1),
        (v==image).astype(float),(lp>-39).astype(float),
        (changed*local[:,0]).sum(1)/np.maximum(changed.sum(1),1),
        (changed*local[:,2]).sum(1)/np.maximum(changed.sum(1),1),
        (changed*local[:,15]).sum(1)/np.maximum(changed.sum(1),1),
        np.clip((v-image)/1500.,-10,10)],1).astype('float32')
    mutable=np.arange(capacity)<n-1;valid=np.arange(capacity)<n
    token,mask=ledger_tokens(row['history'])
    target=np.flatnonzero(v==row['truth'])
    return {'values':v,'digits':digits,'image_log':log_image,'prior_log':lp,
            'candidate':features,'mutable':mutable,'valid':valid,'history_tokens':token,'history_mask':mask,
            'truth_index':int(target[0]) if len(target) else -1,
            'truth_log_image':float(a['truth_log_image'][i]),'truth':int(row['truth']),
            'image_prediction':image,'has_history':float(a['has_history'][i]),
            'base_gate':float(a['base_gate'][i]),'base_overlap':float(a['base_overlap'][i]),
            'global':a['global'][i].astype('float32'),'local':local.astype('float32')}


class ResidualPriorNetwork(nn.Module):
    def __init__(self,n_global=110,n_local=23,hidden=32,architecture='modular',cap=4.,quality=True,history=True):
        super().__init__();self.architecture=architecture;self.cap=cap;self.quality=quality;self.history=history
        self.wheel_encoder=nn.Sequential(nn.Linear(n_local,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.global_encoder=nn.Sequential(nn.Linear(n_global,hidden),nn.SiLU())
        if architecture=='modular':
            self.history_encoder=nn.GRU(8,hidden,batch_first=True)
            self.attention=nn.MultiheadAttention(hidden,2,batch_first=True)
        else:self.history_encoder=nn.Sequential(nn.Linear(18*8,hidden),nn.SiLU())
        self.match_encoder=nn.Sequential(nn.Linear(4*hidden,hidden),nn.SiLU())
        self.budget_head=nn.Linear(hidden,1)
        self.digit_embedding=nn.Embedding(10,4)
        self.candidate_head=nn.Sequential(nn.Linear(hidden+12+20,hidden),nn.SiLU(),nn.Linear(hidden,1))
        nn.init.zeros_(self.candidate_head[-1].weight);nn.init.zeros_(self.candidate_head[-1].bias)

    def forward(self,b):
        local=b['local'];glob=b['global'];tokens=b['history_tokens']
        if not self.quality:
            local=local.clone();local[:,:,-10:]=0.;glob=glob.clone();glob[:,-20:]=0.
        if not self.history:tokens=torch.zeros_like(tokens)
        wheel=self.wheel_encoder(local);global_context=self.global_encoder(glob)
        if self.architecture=='modular':
            hist,_=self.history_encoder(tokens)
            attended,_=self.attention(wheel,hist,hist,key_padding_mask=~b['history_mask'],need_weights=False)
            lengths=b['history_mask'].sum(1).clamp_min(1)-1
            history=hist[torch.arange(len(hist),device=hist.device),lengths]
        else:
            history=self.history_encoder(tokens.flatten(1));attended=wheel*history[:,None].sigmoid()
        context=self.match_encoder(torch.cat([wheel.mean(1),attended.mean(1),history,global_context],1))
        budget=self.cap*self.budget_head(context).sigmoid().squeeze(-1)*b['has_history']
        digits=self.digit_embedding(b['digits']).flatten(2)
        candidate_features=b['candidate']
        if not self.quality:
            candidate_features=candidate_features.clone();candidate_features[:,:,10]=0.
        candidate=torch.cat([context[:,None].expand(-1,digits.shape[1],-1),candidate_features,digits],-1)
        raw=self.candidate_head(candidate).squeeze(-1)
        residual=budget[:,None]*raw.tanh()*b['mutable']
        return residual,budget,None


def residual_posterior(b,residual):
    """Exact full-space normalization for a sparse bounded score update."""
    residual=residual*b['mutable']*b['has_history'][:,None]
    log_pi=b['image_log'].double();delta=residual.double()
    pi=log_pi.exp()*b['valid']
    # Outside candidates keep image scores, so their unchanged mass is exact.
    outside=(1-pi.sum(1)).clamp_min(0.)
    adjusted=log_pi+delta
    log_z=torch.logsumexp(torch.cat([adjusted.masked_fill(~b['valid'],-torch.inf),
                                    outside.clamp_min(1e-300).log()[:,None]],1),1)
    scores=(adjusted-log_z[:,None]).masked_fill(~b['valid'],-torch.inf)
    idx=b['truth_index'].clamp_min(0).long()
    td=delta.gather(1,idx[:,None]).squeeze(1)
    td=torch.where(b['truth_index']>=0,td,0.)
    truth=b['truth_log_image'].double()+td-log_z
    q=(adjusted-log_z[:,None]).exp()*b['valid']
    kl=(q*delta).sum(1)-log_z
    return scores,truth,kl.clamp_min(0.)


class ResidualPriorFusion:
    """Importable five-wheel inference using actual LR quality and a ledger.

    No ground-truth argument. The image MAP fills unused scoring metadata;
    forward and decoding use only observed evidence.
    """
    def __init__(self,run='runs/residual_prior_v1',name=None,device='cpu'):
        import json
        from pathlib import Path
        from meterread.methods.history import HistoryFusion
        from meterread.preprocessing.images import sha256
        self.root=Path(run);self.device=device
        self.selection=json.loads((self.root/'selection.json').read_text())
        self.name=name or self.selection['selected']
        if sha256(self.root/(self.name+'.pt'))!=self.selection['hashes'][self.name]:
            raise ValueError('Residual checkpoint hash mismatch')
        ck=torch.load(self.root/(self.name+'.pt'),map_location=device,weights_only=True)
        self.model=ResidualPriorNetwork(**ck['model_args']).to(device)
        self.model.load_state_dict(ck['state_dict']);self.model.eval()
        self.base=HistoryFusion('learned_soft',gate_run='runs/history_gate_confirmed',rejection_threshold=None)

    @torch.inference_mode()
    def predict(self,probabilities,history,frames,frame_probabilities):
        from dataclasses import asdict
        from meterread.history.sim import ObservedHistory
        from meterread.history.gate import make_evidence
        from meterread.history.local_gate import features,pack_evidence
        from meterread.preprocessing.wheel_quality import wheel_quality
        if history is None:history=ObservedHistory([])
        if isinstance(history,dict):history=ObservedHistory(**history)
        e=make_evidence(probabilities,history,frame_probabilities)
        if len(e.probs)!=5:raise ValueError('Residual pilot expects five integer wheels')
        base=self.base.predict(probabilities,history,frame_probabilities).gate
        glob,local=features(e,frame_probabilities,wheel_quality(frames),base)
        evidence={**pack_evidence(e,e.image_value),'global':glob,'local':local,'base_gate':base,'image_prediction':e.image_value}
        arrays={k:np.asarray(v)[None] for k,v in evidence.items()}
        record=compact_record(arrays,{'truth':e.image_value,'history':asdict(history)},0)
        b={k:torch.as_tensor(np.asarray(v)[None],device=self.device) for k,v in record.items()}
        for k in ('has_history','base_gate','base_overlap'):b[k]=b[k].float()
        norm=self.selection['normalization']
        for k in ('global','local'):
            x=(record[k]-np.array(norm[k+'_mean']))/np.array(norm[k+'_std'])
            b[k]=torch.tensor(np.clip(x,-8,8)[None],dtype=torch.float32,device=self.device)
        delta,budget,_=self.model(b);scores,_,kl=residual_posterior(b,delta)
        j=int(scores[0].argmax());value=int(b['values'][0,j])
        return {'prediction':str(value).zfill(5),'image_prediction':str(e.image_value).zfill(5),
                'confidence':float(scores[0,j].exp()),'budget':float(budget[0]),
                'chosen_log_score_change':float(delta[0,j]),'kl_from_image':float(kl[0]),
                'candidate_count':int(b['valid'][0].sum()),'model':self.name}
