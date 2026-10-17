"""Infer one aligned RGB meter crop, optionally combining an observed ledger."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from meterread.evaluation.pilot import load_models, tensor_image, checkpoint_hashes, validate_calibration
from meterread.fusion import fuse, decide
from meterread.history.prior import ConsumptionPrior
from meterread.history.sim import ObservedHistory


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('image',help='Already aligned meter wheel crop; detection not included')
    parser.add_argument('--run',default='runs/smoke')
    parser.add_argument('--config',default='configs/smoke.json')
    parser.add_argument('--history',help='JSON object: readings, optional water, month_of_year (0..11), current_water')
    parser.add_argument('--method',choices=['B1','B3','B4','B5'],default='B5')
    parser.add_argument('--k',type=int,default=4)
    parser.add_argument('--device',default='auto')
    parser.add_argument('--output')
    args=parser.parse_args(argv)
    if args.k<1: parser.error('k must be positive')
    torch.set_num_threads(4)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    config=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    torch.manual_seed(config.get('seed',42))
    data=config.get('data',{}); n_int=data.get('n_int',5)
    image=np.asarray(Image.open(args.image).convert('RGB'))
    image=cv2.resize(image,tuple(reversed(data.get('image_hw',[64,256]))),interpolation=cv2.INTER_AREA)
    try: rec,nongan,gan=load_models(Path(args.run),device,config)
    except ValueError as error: parser.error(str(error))
    x=tensor_image(image,device)
    with torch.inference_mode():
        original_probs=rec(x).softmax(-1).mean(0) if args.method=='B5' else None
        if args.method=='B3':
            if nongan is None: parser.error('Non-GAN checkpoint missing')
            x=nongan(x,torch.zeros(1,nongan.z_dim,device=device))
        elif args.method in ('B4','B5'):
            if gan is None: parser.error('GAN checkpoint missing')
            x=gan.sample(x,args.k if args.method=='B5' else 1,zero_first=True)[0]
        draw_probs=rec(x).softmax(-1)
        aggregate=(draw_probs.sum(0)+original_probs)/(args.k+1) if original_probs is not None else draw_probs.mean(0)
        log_probs=aggregate.clamp_min(1e-12).log()
    temperature=1.0
    calibration=Path(args.run)/'evaluation'/'calibration.json'
    if calibration.exists():
        calibration_record=json.loads(calibration.read_text(encoding='utf8'))
        try: validate_calibration(calibration_record,config,args.k,checkpoint_hashes(args.run),require_k=args.method=='B5')
        except ValueError as error: parser.error(str(error))
        if args.method not in calibration_record['temperatures']:
            parser.error(f'Calibration missing method {args.method}; rerun synthetic validation calibration')
        temperature=calibration_record['temperatures'][args.method]
    probs=(log_probs/temperature).softmax(-1).cpu().numpy()
    history=None
    if args.history:
        obj=json.loads(Path(args.history).read_text(encoding='utf-8-sig'))
        history=ObservedHistory(**obj)
    prior=ConsumptionPrior()(history)
    result=fuse(probs[:n_int],prior)
    decision=decide(1-result.p_map,result.expected_abs_err,result.image_only_p,prior is not None)
    decimal_digits=probs[n_int:].argmax(1).tolist()
    text=str(result.int_value).zfill(n_int)
    if decimal_digits: text+='.'+''.join(map(str,decimal_digits))
    output={'reading':text,'integer_kwh':result.int_value,'method':args.method,'temperature':temperature,
            'calibrated':calibration.exists(),'calibration_path':str(calibration.resolve()) if calibration.exists() else None,
            'map_probability_integer':result.p_map,'expected_abs_error_kwh_model':result.expected_abs_err,
            'decision':decision,'image_only_integer':result.image_only_value,'in_window_mass':result.in_window_mass,
            'scope':'Aligned crop; integer-wheel fusion only; fractional wheels are image-only. Model risk is not validated real billing risk.'}
    rendered=json.dumps(output,indent=2,allow_nan=False)
    print(rendered)
    if args.output:
        target=Path(args.output);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(rendered,encoding='utf8')


if __name__=='__main__': main()
