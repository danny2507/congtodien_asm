"""Frozen five-wheel residual models on real Quanhui crops and old histories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
from scipy.special import softmax
import torch

from meterread.history.gate import make_evidence
from meterread.history.local_gate import pack_evidence,features
from meterread.history.sim import ObservedHistory
from meterread.methods.history import HistoryFusion
from meterread.preprocessing.images import sha256
from meterread.preprocessing.wheel_quality import wheel_quality
from meterread.training.residual_prior import compact,evaluate


class FeatureDataset(SimpleNamespace):
    def __len__(self):return len(self.rows)


def build(branch,root):
    cache=root/f'quanhui_{branch}_source.npz';metadata=root/f'quanhui_{branch}_source.json'
    if cache.exists():
        m=json.loads(metadata.read_text());assert sha256(cache)==m['cache_sha256']
        return FeatureDataset(arrays=dict(np.load(cache)),rows=m['rows'],manifest=m)
    source=Path('runs/real_history');attack=Path('data/processed/real_attacks')
    manifest=json.loads((source/'image_logits_manifest.json').read_text())
    assert sha256(source/'image_logits.npz')==manifest['sha256']
    assert sha256(attack/'manifest.jsonl')==manifest['attack_manifest_sha256']
    cache_logits=np.load(source/'image_logits.npz')['logits'];case_index={k:i for i,k in enumerate(manifest['case_ids'])}
    branch_index=manifest['branches'].index(branch)
    temp=json.loads(Path('runs/real_attacks/calibration.json').read_text())['temperatures'][branch+'_5frame']
    cases=[json.loads(s) for s in (attack/'manifest.jsonl').read_text().splitlines()]
    cases=[c for c in cases if c['dataset']=='quanhui' and c['attack'] in ('baseline','combined')]
    histories=defaultdict(list)
    for s in (source/'histories.jsonl').read_text().splitlines():
        h=json.loads(s)
        if h['dataset']=='quanhui':histories[h['source_id']].append(h)
    base=HistoryFusion('learned_soft',gate_run='runs/history_gate_confirmed',rejection_threshold=None)
    items=[];rows=[]
    for c in cases:
        logits=cache_logits[case_index[c['case_id']],branch_index,:,:5]
        probs=softmax(logits.sum(0)/temp,axis=-1);fp=softmax(logits/temp,axis=-1)
        frames=[np.asarray(Image.open(attack/p).convert('RGB')) for p in c['lr_frames']]
        quality=wheel_quality(frames)
        for h in histories[c['source_id']]:
            hist=ObservedHistory(**h['history']);e=make_evidence(probs,hist,fp)
            g=base.predict(probs,hist,fp).gate;glob,local=features(e,fp,quality,g)
            items.append({**pack_evidence(e,int(h['truth'])),'global':glob,'local':local,'base_gate':g,
                          'truth':int(h['truth']),'image_prediction':e.image_value,'counterfactual':h['scenario']!='clean'})
            rows.append({'id':c['case_id']+':'+h['history_id'],'room_id':c['source_id'],'scenario':h['scenario'],
                         'attack':c['attack'],'truth':int(h['truth']),'history':h['history'],'level':c['level'],
                         'case_id':c['case_id'],'history_id':h['history_id']})
    arrays={k:np.asarray([r[k] for r in items]) for k in items[0]}
    np.savez_compressed(cache,**arrays)
    m={'rooms':22,'records':len(rows),'rows':rows,'cache_sha256':sha256(cache),
       'frozen_logits_sha256':manifest['sha256'],'histories_sha256':sha256(source/'histories.jsonl'),
       'source':'Previously inspected Quanhui 22 crops; real image, simulated histories, exploratory transfer; no fitting on real data.'}
    metadata.write_text(json.dumps(m))
    print(branch,'prepared',len(rows),'matched pairs',flush=True)
    return FeatureDataset(arrays=arrays,rows=rows,manifest=m)


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path('runs/residual_prior_v1'));p.add_argument('--device',default='cuda')
    args=p.parse_args(argv);torch.set_num_threads(4)
    selection=json.loads((args.run/'selection.json').read_text())
    for branch in ('Joint_nonGAN','RealESRGAN_x2plus'):
        ds=build(branch,args.run);arr=compact(ds,args.run/f'quanhui_{branch}_compact')
        evaluate(ds,arr,selection,args.run,'quanhui_'+branch+'_checked',args.device)


if __name__=='__main__':main()
