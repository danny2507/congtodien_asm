"""Learned local history trust with a joint numeric posterior.

The local gate changes OCR likelihood powers inside the history expert:
  alpha_j = exp(1.5 * (1 - 2 * g_j))
  Q(y) proportional to H(y) product_j P_image_j(d_j(y)) ** alpha_j.
The global gate/outlier overlap mixes Q with the original image distribution.
Neutral local gates (.5) recover the existing scalar posterior mixture exactly.
Candidate readings remain joint numbers, including carries; digits are not
assembled independently from incompatible history candidates.
"""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn

from meterread.history.gate import make_evidence, effective_history_weight
from meterread.history.gate_v2 import candidate_features
from meterread.preprocessing.wheel_quality import wheel_quality, QUALITY_NAMES

LOCAL_NAMES = ('image_top', 'image_margin', 'image_entropy', 'frame_agreement',
               'frame_variance', 'prior_on_image', 'prior_top', 'prior_entropy',
               'expert_on_image', 'expert_top', 'expert_entropy', 'expert_on_image_top_digit',
               'position') + QUALITY_NAMES


def features(e, frame_probs, quality, base_gate):
    n = len(e.probs)
    if n != 5 or np.shape(quality) != (n,len(QUALITY_NAMES)):
        raise ValueError('Pilot expects five integer wheels and per-wheel quality')
    frame_probs = np.asarray(frame_probs)
    if frame_probs.ndim != 3 or frame_probs.shape[1:] != (n,10):
        raise ValueError('Expected frame x five x ten probabilities')
    prior_marg = np.zeros((n,10))
    expert_marg = np.zeros((n,10))
    if e.has_history:
        digits = (e.values[:,None] // 10**np.arange(n-1,-1,-1)) % 10
        prior_weights = e.pmf / e.pmf.sum()
        weights = e.pmf*e.likelihood / max(e.z, 1e-300)
        for j in range(n):
            prior_marg[j] = np.bincount(digits[:,j],weights=prior_weights,minlength=10)
            expert_marg[j] = np.bincount(digits[:,j],weights=weights,minlength=10)
    else:
        prior_marg[:] = .1; expert_marg[:] = e.probs
    entropy = lambda p: float(-(p*np.log(np.maximum(p,1e-30))).sum()/np.log(10))
    local = []
    for j,p in enumerate(e.probs):
        top = p.argmax(); ordered=np.sort(p)
        local.append([ordered[-1],ordered[-1]-ordered[-2],entropy(p),
                      np.mean(frame_probs.argmax(-1)[:,j]==top), frame_probs[:,j].var(0).mean(),
                      prior_marg[j,top],prior_marg[j].max(),entropy(prior_marg[j]),
                      expert_marg[j,top],expert_marg[j].max(),entropy(expert_marg[j]),
                      expert_marg[j,np.argmax(expert_marg[j])],j/(n-1),*quality[j]])
    glob = np.r_[candidate_features(e),float(base_gate),quality.mean(0),quality.std(0)].astype('float32')
    return glob, np.asarray(local,dtype='float32')


def pack_evidence(e, truth=None, max_candidates=1502):
    values = e.values.copy()
    pmf = e.pmf.copy()
    if not np.any(values==e.image_value):
        values=np.append(values,e.image_value); pmf=np.append(pmf,0.)
    valid=len(values)
    if valid > max_candidates:
        raise ValueError('Prior support exceeds candidate budget')
    digits=np.zeros((max_candidates,5),dtype='uint8')
    digits[:valid]=(values[:,None]//10**np.arange(4,-1,-1))%10
    log_prior=np.full(max_candidates,-np.inf,dtype='float32')
    log_prior[:valid]=np.where(pmf>0,np.log(np.maximum(pmf,1e-300)),-np.inf)
    # Dummy history distribution makes missing-history logsumexp finite;
    # the global overlap is zero and the result is exactly image-only.
    if not e.has_history: log_prior[0]=0.
    padded_values=np.full(max_candidates,-1,dtype='int32'); padded_values[:valid]=values
    hit=np.flatnonzero(values==truth) if truth is not None else []
    return {'digits':digits,'log_prior':log_prior,'values':padded_values,
            'valid':np.arange(max_candidates)<valid,
            'log_probs':np.log(np.maximum(e.probs,1e-30)).astype('float32'),
            'base_overlap':effective_history_weight(e,1.),
            'has_history':e.has_history,'truth_index':int(hit[0]) if len(hit) else -1,
            'truth_log_image':float(np.log(max(float(e.probs[np.arange(5),(int(truth)//10**np.arange(4,-1,-1))%10].prod()),1e-30))) if truth is not None else 0.}


class LocalGate(nn.Module):
    def __init__(self,n_global,n_local,hidden=32,scalar=False):
        super().__init__(); self.scalar=scalar
        if scalar:
            self.context=nn.Sequential(nn.Linear(n_global+5*n_local,hidden),nn.SiLU())
        else:
            self.context=nn.Sequential(nn.Linear(n_global,hidden),nn.SiLU())
            self.local=nn.Sequential(nn.Linear(hidden+n_local,32),nn.SiLU(),nn.Linear(32,1))
            nn.init.zeros_(self.local[-1].weight);nn.init.zeros_(self.local[-1].bias)
        self.global_head=nn.Linear(hidden,1)
        nn.init.zeros_(self.global_head.weight);nn.init.zeros_(self.global_head.bias)

    def forward(self,glob,local,base_gate,has_history):
        context=self.context(torch.cat([glob,local.flatten(1)],1) if self.scalar else glob)
        prior=(base_gate/.75).clamp(1e-5,1-1e-5)
        gate=.75*torch.sigmoid(torch.logit(prior)+self.global_head(context).squeeze(-1))
        gate=gate*has_history
        if self.scalar:
            powers=torch.ones_like(local[:,:,0]); local_gate=powers*.5
        else:
            logits=self.local(torch.cat([context[:,None].expand(-1,5,-1),local],-1)).squeeze(-1)
            local_gate=torch.sigmoid(logits)
            powers=torch.exp(1.5*(1-2*local_gate))
        return gate,local_gate,powers


def posterior(batch,gate,powers):
    """Normalized mixture scores for all prior candidates + image MAP."""
    digits=batch['digits'].long()
    logs=batch['log_probs']
    likelihood=logs[:,None].expand(-1,digits.shape[1],-1,-1).gather(-1,digits[...,None]).squeeze(-1)
    joint_image=likelihood.sum(-1)
    history=batch['log_prior']+(likelihood*powers[:,None]).sum(-1)
    log_z_raw=torch.logsumexp(history,1)
    # Normalize the powered OCR distribution before measuring compatibility.
    log_z=log_z_raw-torch.logsumexp(logs*powers[:,:,None],-1).sum(-1)
    overlap=torch.sigmoid(log_z+np.log(.98)-np.log(.02*1e-5))*batch['has_history']
    history=history-log_z_raw[:,None]
    weight=(gate*overlap).clamp(0,1-1e-7)
    history_part=torch.where(weight[:,None]>0,weight.clamp_min(1e-30).log()[:,None]+history,-torch.inf)
    scores=torch.logaddexp(torch.log1p(-weight)[:,None]+joint_image,history_part)
    scores=scores.masked_fill(~batch['valid'],-torch.inf)
    idx=batch['truth_index'].clamp_min(0).long()
    truth_history=history.gather(1,idx[:,None]).squeeze(1)
    truth_history=torch.where(batch['truth_index']>=0,truth_history,-torch.inf)
    truth_log=torch.logaddexp(torch.log1p(-weight)+batch['truth_log_image'],
                             torch.where(weight>0,weight.clamp_min(1e-30).log()+truth_history,-torch.inf))
    return scores,truth_log,weight


@dataclass
class LocalFusionResult:
    prediction:str
    confidence:float
    image_prediction:str
    gate:float
    wheel_history_gates:list
    likelihood_powers:list
    effective_history_weight:float


class LocalHistoryFusion:
    """Importable pilot inference; quality is computed from actual LR frames."""
    def __init__(self,checkpoint,base_gate_run='runs/history_gate_confirmed'):
        from meterread.methods.history import HistoryFusion
        self.base=HistoryFusion('learned_soft',gate_run=base_gate_run,rejection_threshold=None)
        self.ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model=LocalGate(**self.ck['model_args'])
        self.model.load_state_dict(self.ck['state_dict']);self.model.eval()

    @torch.inference_mode()
    def predict(self,probabilities,history,frames,frame_probabilities):
        from meterread.history.sim import ObservedHistory
        if isinstance(history,dict):history=ObservedHistory(**history)
        e=make_evidence(probabilities,history,frame_probabilities)
        base=self.base.predict(probabilities,history,frame_probabilities).gate
        quality=wheel_quality(frames)
        glob,local=features(e,frame_probabilities,quality,base)
        if not self.ck['quality']:
            glob[-20:]=0.;local[:,-len(QUALITY_NAMES):]=0.
        glob=np.clip((glob-np.asarray(self.ck['global_mean']))/np.asarray(self.ck['global_std']),-8,8)
        local=np.clip((local-np.asarray(self.ck['local_mean']))/np.asarray(self.ck['local_std']),-8,8)
        batch={k:torch.as_tensor(np.asarray(v)[None]) for k,v in pack_evidence(e).items()}
        g,local_g,powers=self.model(torch.tensor(glob[None],dtype=torch.float32),
                                  torch.tensor(local[None],dtype=torch.float32),
                                  torch.tensor([base]),torch.tensor([float(e.has_history)]))
        scores,_,weight=posterior(batch,g,powers)
        best=int(scores[0].argmax());value=int(batch['values'][0,best])
        return LocalFusionResult(str(value).zfill(5),float(scores[0,best].exp()),str(e.image_value).zfill(5),
                                 float(g[0]),local_g[0].tolist(),powers[0].tolist(),float(weight[0]))
