"""Crop-only synthetic benchmark; no detector or claims of real-meter accuracy.

All model methods share paired crops, histories, splits, and restored draws.
Temperature fitting sees validation labels only. Integer-wheel metrics ignore
fractional wheels. The K restoration mixture is factorized across wheels.
"""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import argparse
import csv
import json
import time
import hashlib
import platform
import importlib.metadata
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy.signal import convolve2d
from meterread.synth.render import random_strip
from meterread.degrade.pipeline import degrade
from meterread.history.sim import make_case, SCENARIOS, ObservedHistory
from meterread.history.prior import ConsumptionPrior, DeltaPrior, PriorConfig
from meterread.fusion import fit_temperature, fuse, decide
from meterread.metrics import summarize, risk_coverage
from meterread.models.recognizer import load_recognizer
from meterread.models.restorer import load_restorer


def classical_restore(image, method='wiener', sigma=1.0, iterations=8):
    """Fixed Gaussian PSF approximation, not an oracle of the true degradation."""
    image = np.asarray(image, dtype=np.float32) / 255
    size = 5
    grid = np.arange(size) - size//2
    kernel = np.exp(-(grid[:,None]**2+grid[None,:]**2)/(2*sigma*sigma))
    kernel /= kernel.sum()
    out = np.empty_like(image)
    if method == 'wiener':
        shape = image.shape[:2]
        psf = np.zeros(shape, np.float32)
        psf[:size,:size] = kernel
        psf = np.roll(psf, (-size//2+1, -size//2+1), axis=(0,1))
        transfer = np.fft.fft2(psf)
        filt = transfer.conj() / (abs(transfer)**2 + .025)
        for c in range(3):
            out[:,:,c] = np.fft.ifft2(np.fft.fft2(image[:,:,c])*filt).real
    elif method == 'rl':
        for c in range(3):
            observed = image[:,:,c]
            estimate = np.maximum(observed.copy(), 1e-5)
            for _ in range(iterations):
                blur = convolve2d(estimate, kernel, mode='same', boundary='symm')
                estimate *= convolve2d(observed / np.maximum(blur, 1e-5), kernel[::-1,::-1], mode='same', boundary='symm')
            out[:,:,c] = estimate
    else:
        raise ValueError(method)
    return np.clip(out, 0, 1)


def tensor_image(image, device):
    image = np.asarray(image)
    if image.dtype == np.uint8:
        image = image.astype(np.float32)/255
    return torch.from_numpy(image.copy()).permute(2,0,1).unsqueeze(0).float().to(device)


def make_cases(seed, count, levels, scenarios, data):
    n_int, n_dec = data.get('n_int',5), data.get('n_dec',1)
    for scenario in scenarios:
        for i in range(count):
            # Each scenario uses the same base seed: clean/missing/wrong/none are paired
            # until error injection consumes RNG; replacement intentionally changes truth.
            rng = np.random.default_rng(seed+i)
            hist, truth, _ = make_case(rng, scenario=scenario, n_int=n_int)
            scaled = int(round(truth*10**n_dec))
            if scaled >= 10**(n_int+n_dec):
                raise ValueError('Simulated reading overflow: increase n_int')
            strip_rng = np.random.default_rng(seed+50000+i)
            strip = random_strip(strip_rng,n_int,n_dec,tuple(data.get('image_hw',[64,256])),
                                 data.get('p_roll',.3),value_tenths=scaled)
            for level in levels:
                image_seed=seed+100003+i*17+level
                deg_rng = np.random.default_rng(image_seed)
                frames, plan = degrade(strip.image, level, deg_rng)
                yield {'id': f'{seed}-{scenario}-{i:04d}-L{level}', 'scenario':scenario,
                       'level':level,'history':hist,'truth':scaled//10**n_dec,
                       'digits':strip.digits,'clean':strip.image,'image':frames[0],
                       'plan':plan.to_dict(),'image_seed':image_seed}


def real_cases(manifest,data):
    """Adapt five integer wheels to a six-slot model with a neutral final slot."""
    root=PROJECT_ROOT
    n_int,n_dec=data.get('n_int',5),data.get('n_dec',1)
    height,width=data.get('image_hw',[64,256])
    with Path(manifest).open(encoding='utf-8-sig',newline='') as f:
        for index,row in enumerate(csv.DictReader(f)):
            if row.get('split','test')!='test': continue
            label=row['label']
            if len(label)!=n_int or not label.isdigit():
                raise ValueError(f'Manifest label {label!r} must contain exactly {n_int} integer wheels')
            source=Path(row['image'])
            if not source.is_absolute(): source=root/source
            original=np.asarray(Image.open(source).convert('RGB'))
            content_width=round(width*n_int/(n_int+n_dec))
            image=np.empty((height,width,3),dtype=np.uint8)
            image[:]=np.median(original.reshape(-1,3),axis=0).astype('uint8')
            image[:,:content_width]=cv2.resize(original,(content_width,height),interpolation=cv2.INTER_AREA)
            yield {'id':f'real-{index:04d}','scenario':'real_water_no_history','level':-1,
                   'history':ObservedHistory([]),'truth':int(label),'digits':[int(c) for c in label],
                   'clean':image,'image':image,'ocr_image':original,'n_dec_ocr':0,'plan':None}


@torch.inference_mode()
def image_predictions(case, recognizer, nongan, gan, device, k):
    def timed(operation):
        if device.startswith('cuda'): torch.cuda.synchronize()
        start=time.perf_counter()
        result=operation()
        if device.startswith('cuda'): torch.cuda.synchronize()
        return result,(time.perf_counter()-start)*1000
    x = tensor_image(case['image'],device)
    variants = {'B1':x}
    latency={'B1':0.}
    for method in ['wiener','rl']:
        variants['B2_'+method],latency['B2_'+method]=timed(lambda: tensor_image(classical_restore(case['image'],method),device))
    if nongan is not None:
        variants['B3'],latency['B3'] = timed(lambda: nongan(x, torch.zeros(1,nongan.z_dim,device=device)))
    if gan is not None:
        variants['B4'],latency['B4']=timed(lambda: gan(x,torch.zeros(1,gan.z_dim,device=device)))
        variants['B5'],latency['B5']=timed(lambda: gan.sample(x,k,zero_first=True)[0])
    scores = {}
    previews = {}
    for method, images in variants.items():
        draw_probs,elapsed=timed(lambda: recognizer(images).softmax(-1))
        latency[method]+=elapsed
        if method=='B5':
            probabilities=(draw_probs.sum(0)+scores['B1'].to(device).exp())/(k+1)
            latency[method]+=latency['B1']
        else:
            probabilities=draw_probs.mean(0)
        probabilities=probabilities.clamp_min(1e-12)
        # Calibrate the aggregate distribution, not each draw separately.
        scores[method] = probabilities.log().cpu()
        if method in ('B1','B3','B4'):
            previews[method] = (images[0].permute(1,2,0).cpu().numpy()*255).clip(0,255).astype('uint8')
    return scores, previews, latency


def checkpoint_hashes(run):
    hashes={}
    for name in ['recognizer.pt','restorer_nongan.pt','restorer_gan.pt']:
        path=Path(run)/name
        if path.exists():
            digest=hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda:f.read(1024*1024),b''): digest.update(block)
            hashes[name]=digest.hexdigest()
    return hashes


def representation(config):
    data=config.get('data',{})
    return {'n_int':data.get('n_int',5),'n_dec':data.get('n_dec',1),
            'image_hw':list(data.get('image_hw',[64,256]))}


def validate_calibration(calibration,config,k,hashes,require_k=True):
    if calibration.get('representation')!=representation(config):
        raise ValueError('Calibration/config representation mismatch; rerun synthetic validation calibration')
    if calibration.get('checkpoint_sha256')!=hashes:
        raise ValueError('Calibration checkpoint hash mismatch; rerun synthetic validation calibration')
    if require_k and (calibration.get('k')!=k or calibration.get('aggregation')!='original_plus_k_v1'):
        raise ValueError(f'B5 calibration uses K={calibration.get("k")} or another aggregation; requested K={k}. Match K or rerun validation calibration')


def load_models(run, device, config=None):
    def validate(ck,section,path):
        if config is None: return
        trained=ck.get('config')
        if trained and representation(trained)!=representation(config):
            raise ValueError(f'{path}: checkpoint/config wheel counts or image_hw mismatch')
        expected=config.get(section,{}).get('model_args',{})
        actual=ck['model_args']
        if any(actual.get(key)!=value for key,value in expected.items()):
            raise ValueError(f'{path}: checkpoint/config model_args mismatch')
    recognizer,ck = load_recognizer(run/'recognizer.pt',device)
    validate(ck,'recognizer','recognizer.pt')
    if config is not None and recognizer.n_digits!=sum(representation(config)[key] for key in ['n_int','n_dec']):
        raise ValueError('Recognizer wheel count does not match configured n_int+n_dec')
    recognizer.checkpoint_audit={'epoch':ck.get('epoch'),'seed':ck.get('seed'),
                                'validation':ck.get('validation'),'model_args':ck['model_args']}
    restorers=[]
    for name in ['restorer_nongan.pt','restorer_gan.pt']:
        path=run/name
        if path.exists():
            model,ck=load_restorer(path,device)
            validate(ck,'restorer',name)
            model.checkpoint_audit={'epoch':ck.get('epoch'),'seed':ck.get('seed'),
                                    'validation':ck.get('validation'),'model_args':ck['model_args']}
            restorers.append(model)
        else: restorers.append(None)
    return recognizer,*restorers


def easyocr_read(reader,image,n_int,n_dec):
    import re
    results = reader.recognize(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), detail=1, allowlist='0123456789', paragraph=False)
    ordered = sorted(results,key=lambda item: min(p[0] for p in item[0]))
    text = ''.join(re.sub(r'\D','',r[1]) for r in ordered)
    # No truncation, padding, or truth-informed selection of malformed OCR strings.
    if len(text) != n_int+n_dec:
        return None,0.0,text
    confidence=float(np.prod([max(0,min(1,float(r[2]))) for r in ordered]))
    return int(text[:n_int]),confidence,text


def row_for(case,method,result,n_int,baseline,decision=None,latency_ms=0.):
    pred = result.int_value
    truth=case['truth']
    digits=[int(c) for c in str(pred).zfill(n_int)]
    true_digits=[int(c) for c in str(truth).zfill(n_int)]
    return {'case_id':case['id'],'scenario':case['scenario'],'level':case['level'],
            'method':method,'truth':truth,'prediction':pred,'exact':pred==truth,
            'digit_accuracy':float(np.mean(np.array(digits)==true_digits)),
            'abs_error_reading_units':abs(pred-truth),'confidence':result.p_map,
            'expected_abs_error_model_reading_units':result.expected_abs_err,
            'in_window_mass':result.in_window_mass,
            'decision':'recapture' if case['scenario']=='real_water_no_history' else (decision or decide(1-result.p_map,result.expected_abs_err,
                                         result.image_only_p,False)),
            'baseline_exact':baseline==truth,'ocr_raw_text':None,'latency_ms':latency_ms,
            'reading_unit':'water_counter_integer_units' if case['scenario']=='real_water_no_history' else 'kWh'}


def save_contactsheet(items,path,real=False):
    if not items:
        return
    labels=['Clean','Degraded (B1)','Non-GAN (B3)','GAN draw 0 (B4)']
    if real: labels[:2]=['Real crop geometry adapter','Model input (B1)']
    w,h=items[0]['clean'].shape[1],items[0]['clean'].shape[0]
    canvas=Image.new('RGB',(4*w,len(items)*(h+38)),(245,245,245))
    draw=ImageDraw.Draw(canvas)
    for j,item in enumerate(items):
        for col,key in enumerate(['clean','B1','B3','B4']):
            if key in item:
                canvas.paste(Image.fromarray(item[key]),(col*w,j*(h+38)+35))
            draw.text((col*w+3,j*(h+38)+3),labels[col],fill='black')
        draw.text((3,j*(h+38)+18),item['caption'],fill='black')
    canvas.save(path)


def save_risk_coverage(rows,out):
    all_curves=[]
    for method in sorted({r['method'] for r in rows}):
        all_curves.extend({'method':method,**point} for point in risk_coverage([r for r in rows if r['method']==method]))
    with (out/'risk_coverage.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['method','coverage','risk','confidence_threshold'])
        writer.writeheader();writer.writerows(all_curves)
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,ax=plt.subplots(figsize=(7,4))
    for method in sorted({r['method'] for r in rows}):
        points=[r for r in all_curves if r['method']==method]
        ax.plot([r['coverage'] for r in points],[r['risk'] for r in points],label=method)
    ax.set(xlabel='Coverage (highest confidence retained)',ylabel='Empirical reading error rate',ylim=(0,1),xlim=(0,1))
    ax.grid(alpha=.2);ax.legend(fontsize=7,ncol=2)
    fig.tight_layout();fig.savefig(out/'risk_coverage.png',dpi=160);plt.close(fig)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/smoke.json')
    p.add_argument('--run',default='runs/smoke')
    p.add_argument('--output')
    p.add_argument('--cases',type=int,default=8,help='Cases per history scenario per severity')
    p.add_argument('--calibration-cases',type=int,default=12)
    p.add_argument('--levels',default='0,2,5')
    p.add_argument('--scenarios',default=','.join(SCENARIOS))
    p.add_argument('--k',type=int,default=4)
    p.add_argument('--device',default='auto')
    p.add_argument('--easyocr',action='store_true')
    p.add_argument('--manifest',help='Real held-out CSV; calibration reused from --run/evaluation/calibration.json')
    args=p.parse_args(argv)
    if args.cases<1 or args.calibration_cases<1 or args.k<1:
        p.error('cases, calibration-cases, and k must be positive')
    torch.set_num_threads(4)
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    run=Path(args.run); out=Path(args.output or run/'evaluation'); out.mkdir(parents=True,exist_ok=True)
    config=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    seed=config.get('seed',42)
    torch.manual_seed(seed+90000)
    data=config.get('data',{}); n_int=data.get('n_int',5); n_dec=data.get('n_dec',1)
    levels=[int(x) for x in args.levels.split(',')]
    scenarios=args.scenarios.split(',')
    if any(x not in SCENARIOS for x in scenarios) or any(x<0 or x>5 for x in levels):
        p.error('Unknown scenario or severity outside 0..5')
    try: recognizer,nongan,gan=load_models(run,device,config)
    except ValueError as error: p.error(str(error))
    hashes=checkpoint_hashes(run)
    omitted=[]
    if nongan is None: omitted.append('B3')
    if gan is None: omitted.extend(['B4','B5','B6','Ours','Ours_no_water'])
    if omitted: print(f'Missing checkpoints; omitted methods: {omitted}',flush=True)
    calibration=defaultdict(list); labels=[]
    # This seed range is distinct from train/data validation/test offsets.
    if args.manifest:
        source_calibration=run/'evaluation'/'calibration.json'
        if not source_calibration.exists():
            p.error('Run synthetic evaluation to fit validation temperatures before real manifest evaluation')
        calibration_record=json.loads(source_calibration.read_text(encoding='utf8'))
        try: validate_calibration(calibration_record,config,args.k,hashes,require_k=gan is not None)
        except ValueError as error: p.error(str(error))
        temperatures=calibration_record['temperatures']
        (out/'calibration.json').write_text(source_calibration.read_text(encoding='utf8'),encoding='utf8')
    else:
        print(f'Calibrating image evidence on {args.calibration_cases*len(levels)} validation crops...',flush=True)
        for case in make_cases(seed+700000,args.calibration_cases,levels,['clean'],data):
            scores,_,_=image_predictions(case,recognizer,nongan,gan,device,args.k)
            for method,score in scores.items(): calibration[method].append(score)
            labels.append(case['digits'])
        labels=torch.tensor(labels)
        temperatures={m:fit_temperature(torch.stack(x),labels) for m,x in calibration.items()}
        (out/'calibration.json').write_text(json.dumps({'split':'validation_only','seed':seed+700000,
            'n_cases':len(labels),'k':args.k,'aggregation':'original_plus_k_v1',
            'representation':representation(config),'checkpoint_sha256':hashes,
            'temperatures':temperatures,'aggregate':'temperature of log mean per-wheel probabilities'},indent=2),encoding='utf8')
    reader=None
    print(f'Temperatures: {temperatures}',flush=True)
    if args.easyocr:
        import easyocr
        reader=easyocr.Reader(['en'],gpu=device.startswith('cuda'),detector=False)
    rows=[]; previews=[]; prior_model=ConsumptionPrior()
    no_water_prior=ConsumptionPrior(PriorConfig(use_water=False))
    cases=real_cases(args.manifest,data) if args.manifest else make_cases(seed+900000,args.cases,levels,scenarios,data)
    for index,case in enumerate(cases):
        if index%10==0: print(f'Evaluating case {index+1}: {case["scenario"]} severity {case["level"]}',flush=True)
        torch.manual_seed(case.get('image_seed',seed+900000+index))
        scores,imgs,latency=image_predictions(case,recognizer,nongan,gan,device,args.k)
        probs={m:(score/temperatures[m]).softmax(-1).numpy()[:n_int] for m,score in scores.items()}
        results={m:fuse(value,None) for m,value in probs.items()}
        baseline=results['B1'].int_value
        for method,result in results.items():
            rows.append(row_for(case,method,result,n_int,baseline,latency_ms=latency[method]))
        evidence=probs.get('B5',probs['B1'])
        prior=prior_model(case['history'])
        simple=None if prior is None else DeltaPrior(prior.base,np.ones(len(prior.pmf))/len(prior.pmf),prior.months,0.)
        for method,hprior in [('B6',simple),('Ours',prior),('Ours_no_water',no_water_prior(case['history']))]:
            if args.manifest or gan is None: continue
            start=time.perf_counter()
            result=fuse(evidence,hprior)
            decision=decide(1-result.p_map,result.expected_abs_err,result.image_only_p,hprior is not None)
            elapsed=(time.perf_counter()-start)*1000+latency.get('B5',latency['B1'])
            rows.append(row_for(case,method,result,n_int,baseline,decision,elapsed))
        if reader:
            start=time.perf_counter()
            pred,conf,text=easyocr_read(reader,case.get('ocr_image',case['image']),n_int,case.get('n_dec_ocr',n_dec))
            if device.startswith('cuda'): torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            if pred is None:
                row={'case_id':case['id'],'scenario':case['scenario'],'level':case['level'],'method':'B0_EasyOCR',
                     'truth':case['truth'],'prediction':None,'exact':False,'digit_accuracy':0.,
                     'abs_error_reading_units':None,'confidence':0.,'expected_abs_error_model_reading_units':None,
                     'in_window_mass':None,'decision':'recapture','baseline_exact':baseline==case['truth'],'ocr_raw_text':text,'latency_ms':elapsed,
                     'reading_unit':'water_counter_integer_units' if args.manifest else 'kWh'}
            else:
                result=fuse(np.eye(10)[[int(c) for c in str(pred).zfill(n_int)]],None)
                row=row_for(case,'B0_EasyOCR',result,n_int,baseline,'recapture',elapsed)
                row.update(confidence=conf,expected_abs_error_model_reading_units=None,ocr_raw_text=text)
            rows.append(row)
        if len(previews)<12 and (case['scenario']=='clean' or args.manifest):
            previews.append({'clean':case['clean'],**imgs,'caption':f"L{case['level']} truth={case['truth']} B1={baseline}"})
    if not rows: p.error('No evaluation cases selected')
    with (out/'details.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader();writer.writerows(rows)
    grouped=defaultdict(list)
    for row in rows:
        grouped[(row['method'],row['scenario'],row['level'])].append(row)
    methods=sorted({r['method'] for r in rows})
    scope=('Real held-out WATER counter crops; five integer wheels adapted to six-slot model with neutral final slot; no electricity-meter claim or true ledger' if args.manifest else 'Synthetic aligned one-frame crops, integer kWh wheels; no detector; not real-meter validation')
    summary={'scope':scope,
       'reading_unit':'water_counter_integer_units' if args.manifest else 'kWh',
       'seed_test':seed+900000,'cases_per_scenario_level':args.cases,'k':args.k,'device':device,
       'risk_note':'Exact posterior risk under independent wheel distributions and hand-set finite-window prior; real-world risk requires calibration and representative data. Temperatures fitted only for image evidence; fused posterior is not independently calibrated.',
       'omitted_missing_checkpoints':omitted,
       'inputs':{'config':str(Path(args.config).resolve()),'representation':representation(config),
                 'config_sha256':hashlib.sha256(Path(args.config).read_bytes()).hexdigest(),
                 'checkpoint_sha256':hashes,'manifest':str(Path(args.manifest).resolve()) if args.manifest else None,
                 'manifest_sha256':hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest() if args.manifest else None,
                 'checkpoint_training':{name:model.checkpoint_audit for name,model in [('recognizer',recognizer),('nongan',nongan),('gan',gan)] if model is not None}},
       'environment':{'python':platform.python_version(),'platform':platform.platform(),
                      'torch':torch.__version__,'numpy':np.__version__,'opencv':cv2.__version__,
                      'cuda_runtime':torch.version.cuda,'gpu':torch.cuda.get_device_name() if device.startswith('cuda') else None,
                      'easyocr':importlib.metadata.version('easyocr') if args.easyocr else None},
       'hallucination_definition':'Fraction of cases wrong with MAP confidence >= .95; harmful-change rate compares each method with B1.',
       'methods':{'B1':'Direct trained crop recognizer','B2_wiener':'Fixed-PSF Wiener then recognizer','B2_rl':'Fixed-PSF Richardson-Lucy then recognizer',
         'B3':'Deterministic non-adversarial restorer then recognizer','B4':'GAN restorer, zero latent draw','B5':'Original crop plus K GAN restoration draws; mean per-wheel probability',
         'B6':'B5 image evidence plus uniform monotonic history window','Ours':'B5 image evidence plus consumption prior',
         'Ours_no_water':'Consumption-prior fusion ablation with current water evidence disabled',
         'B0_EasyOCR':'Optional actual EasyOCR, malformed length counts as failed read; confidence uncalibrated; no automatic acceptance'},
       'overall':{m:summarize([r for r in rows if r['method']==m]) for m in methods},
       'latency_note':'CUDA synchronized model operations; transfer into initial tensor and fusion excluded from image methods; B6/Ours add CPU fusion to B5. EasyOCR timed end to end. No warm-up exclusion; not a deployment benchmark.',
       'aurc_note':'Mean empirical top-k error rate; ties averaged over random tie order; lower is better.',
       'by_scenario_level':[{'method':m,'scenario':s,'level':lv,**summarize(rs)} for (m,s,lv),rs in grouped.items()]}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    save_contactsheet(previews,out/'contact_sheet.png',bool(args.manifest))
    save_risk_coverage(rows,out)
    print(json.dumps(summary['overall'],indent=2))
    print(f'Artifacts: {out.resolve()}')


if __name__=='__main__': main()
