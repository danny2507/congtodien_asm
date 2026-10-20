"""Evaluate all frozen residual-prior baselines on sealed cached room IDs."""
import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch

from meterread.datasets.local_gate import LocalGateDataset
from meterread.preprocessing.images import sha256
from meterread.training.residual_prior import compact,evaluate


def exclude_seen_rooms(dataset, arrays, seen_rooms):
    """Remove debugging rooms as whole clusters without changing source caches."""
    mask=np.asarray([r['room_id'] not in seen_rooms for r in dataset.rows])
    result=copy.copy(dataset)
    result.rows=[r for r,keep in zip(dataset.rows,mask) if keep]
    result.arrays={k:v[mask] for k,v in dataset.arrays.items()}
    removed=sorted({r['room_id'] for r,keep in zip(dataset.rows,mask) if not keep})
    result.manifest={**dataset.manifest,'rooms':len({r['room_id'] for r in result.rows}),
                     'records':len(result.rows),'cohort_exclusions':{
                         'reason':'Previously generated debugging smoke rooms; removed without refitting.',
                         'room_ids':removed,'records_removed':int((~mask).sum())}}
    return result,{k:v[mask] for k,v in arrays.items()}


def smoke_rooms(split):
    root=Path('runs/residual_prior_smoke/data')
    if not (root/f'{split}.manifest.json').exists():return set()
    return {r['room_id'] for r in LocalGateDataset(root,split).rows}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,default=Path('runs/residual_prior_v1'))
    p.add_argument('--device',default='cuda');args=p.parse_args(argv);torch.set_num_threads(4)
    selection=json.loads((args.run/'selection.json').read_text())
    train=LocalGateDataset('runs/local_history_gate_pilot/data','train')
    val=LocalGateDataset('runs/local_history_gate_pilot/data','validation')
    assert selection['source_train_hash']==train.manifest['cache_sha256']
    assert selection['source_validation_hash']==val.manifest['cache_sha256']
    source_rooms={r['room_id'] for r in train.rows}|{r['room_id'] for r in val.rows}
    del train,val
    for split in ('test','stress'):
        ds=LocalGateDataset(args.run/'data',split)
        assert ds.manifest['selection_sha256_before_generation']==sha256(args.run/'selection.json')
        rooms={r['room_id'] for r in ds.rows}
        assert not rooms&source_rooms
        source_rooms|=rooms
        arr=compact(ds,args.run/f'{split}_compact')
        ds,arr=exclude_seen_rooms(ds,arr,smoke_rooms(split))
        evaluate(ds,arr,selection,args.run,split+'_checked',args.device)
        for suffix in ('results.json','details.csv'):
            (args.run/f'{split}_{suffix}').write_bytes((args.run/f'{split}_checked_{suffix}').read_bytes())


if __name__=='__main__':main()
