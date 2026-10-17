"""Deploy the frozen candidate-aware learned soft gate with five meter crops."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from meterread.preprocessing.images import sha256, to_tensor
from meterread.history.predictors import predict_v2
from meterread.history.gate import make_evidence, fusion_map, effective_history_weight
from meterread.history.sim import ObservedHistory
from meterread.models.recognizer import load_recognizer
from meterread.models.superres import load_superres


@torch.inference_mode()
def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--frames',nargs='+',required=True)
    p.add_argument('--history');p.add_argument('--run',default='runs/history_gate_confirmed')
    p.add_argument('--sr-run',default='runs/sr_joint_mixed');p.add_argument('--device',default='cuda')
    p.add_argument('--output',default='prediction_gate_v2.json');args=p.parse_args(argv);torch.set_num_threads(4)
    if len(args.frames)!=5:p.error('This pipeline requires five cropped, aligned six-wheel images')
    root=Path(args.run);selection=json.loads((root/'selection.json').read_text());run=Path(args.sr_run)
    for name,digest in selection['model_sha256'].items():
        if sha256(root/name)!=digest:p.error('Gate checkpoint changed after selection')
    for name,digest in selection['checkpoints'].items():
        if sha256(run/name)!=digest:p.error('SR/OCR checkpoint does not match gate calibration')
    frames=[]
    for path in args.frames:
        image=cv2.imread(path)
        if image is None:p.error(f'Cannot read {path}')
        frames.append(cv2.resize(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),(96,24),interpolation=cv2.INTER_AREA))
    rec,_=load_recognizer(run/'recognizer_nongan.pt',args.device);sr,_=load_superres(run/'sr_nongan.pt',args.device)
    logits=rec(sr(to_tensor(frames,args.device)))[:,:5].cpu();t=selection['ocr_temperature']
    probs=(logits.sum(0)/t).softmax(-1).numpy();frame=(logits/t).softmax(-1).numpy()
    hist=ObservedHistory(**json.loads(Path(args.history).read_text())) if args.history else ObservedHistory([])
    e=make_evidence(probs,hist,frame);g=float(predict_v2(root,selection,selection['selected']['name'],[e])[0])
    reading,confidence=fusion_map(e,g)
    result={'reading_kwh_integer':reading,'confidence':confidence,'gate':g,
            'effective_history_weight':effective_history_weight(e,g),'image_only_reading':e.image_value,
            'method':selection['selected']['name'],'selection_sha256':sha256(root/'selection.json'),
            'status':'candidate' if confidence>=.95 else 'review_or_recapture',
            'scope':'Five integer wheels; model confidence is not a verified real-ledger billing policy.'}
    Path(args.output).write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
