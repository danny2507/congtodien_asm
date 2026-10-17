"""Evaluate true 2x SR/OCR and five-frame logit fusion without ledger priors.

The small architecture adapts the competition's ideas; it is not the winning
HATFIR/MambaIR implementation. Real photographs have no paired HR reference
and no invented captured burst. Full supplied label strings retain zeros.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import time
from collections import Counter, defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
from .fusion import fit_temperature
from .metrics import expected_calibration_error, risk_coverage
from .models.recognizer import load_recognizer

ROOT=Path(__file__).resolve().parents[2]


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): digest.update(block)
    return digest.hexdigest()


def validate_label(text,n_slots=6):
    text=str(text)
    if len(text) not in (5,6) or len(text)>n_slots or not text.isascii() or not text.isdigit():
        raise ValueError(f'Expected explicit 5- or 6-digit label, got {text!r}; no padding/truncation of labels')
    return text


def adapt_counter_crop(image,label,lr_hw,n_slots=6):
    """Only geometry is padded; the sixth prediction is unscored for 5-wheel GT."""
    label=validate_label(label,n_slots)
    h,w=map(int,lr_hw)
    image=np.asarray(image,dtype=np.uint8)
    width=round(w*len(label)/n_slots)
    canvas=np.empty((h,w,3),dtype=np.uint8)
    canvas[:]=np.median(image.reshape(-1,3),axis=0).astype('uint8')
    canvas[:,:width]=cv2.resize(image,(width,h),interpolation=cv2.INTER_AREA)
    return canvas


def sample_label(sample,n_slots=6):
    explicit=sample.get('label_text',sample.get('text'))
    if explicit is not None: return validate_label(explicit,n_slots)
    digits=np.asarray(sample['digits']).reshape(-1)
    # A negative label is an explicitly masked unobserved slot, never a target 0.
    valid=digits[digits>=0]
    if np.any(digits[:len(valid)]<0): raise ValueError('Only trailing unobserved slots may be masked')
    return validate_label(''.join(str(int(x)) for x in valid),n_slots)


def to_tensor(frames,device):
    array=np.stack(frames).astype(np.float32)/255
    return torch.from_numpy(array.transpose(0,3,1,2).copy()).to(device)


def to_rgb(tensor):
    return (tensor.detach().cpu().permute(1,2,0).numpy().clip(0,1)*255+.5).astype(np.uint8)


def image_quality(reference,reconstruction):
    """Paired RGB [0,1] PSNR/SSIM; called only for clean synthetic HR targets."""
    a=np.asarray(reference,dtype=np.float64)/255
    b=np.asarray(reconstruction,dtype=np.float64)/255
    if a.shape!=b.shape: raise ValueError('PSNR/SSIM require exactly matching paired shapes')
    mse=float(np.mean((a-b)**2))
    psnr='inf' if mse==0 else float(-10*np.log10(mse))
    ssim=float(structural_similarity(a,b,data_range=1.,channel_axis=-1,win_size=min(7,a.shape[0]//2*2-1,a.shape[1]//2*2-1)))
    return psnr,ssim


def load_bundle(run,config,device,pretrained_x2=None):
    from .models.superres import load_superres
    bundle={};audit={}
    for name in ['recognizer','recognizer_nongan','recognizer_gan']:
        path=run/f'{name}.pt'
        if path.exists():
            model,ck=load_recognizer(path,device)
            if model.n_digits!=config['data'].get('n_int',5)+config['data'].get('n_dec',1):
                raise ValueError(f'{name}: wheel count/config mismatch')
            bundle[name]=model
            audit[path.name]={'sha256':sha256(path),'model_args':ck.get('model_args'),
                             'epoch':ck.get('epoch'),'validation':ck.get('validation')}
    if 'recognizer' not in bundle: raise ValueError('Missing frozen recognizer.pt baseline')
    for name in ['sr_nongan','sr_gan']:
        path=run/f'{name}.pt'
        if not path.exists(): raise ValueError(f'Missing {path.name}; no placeholder method permitted')
        model,ck=load_superres(path,device)
        if ck.get('model_args',{}).get('upscale',2)!=2:
            raise ValueError('This evaluation requires true 2x super-resolution')
        trained=ck.get('config',{}).get('data',{})
        if trained.get('image_hw',config['data']['image_hw'])!=config['data']['image_hw']:
            raise ValueError(f'{name}: checkpoint/config HR size mismatch')
        expected=config.get('sr',{}).get('model_args',{})
        if any(ck['model_args'].get(key)!=value for key,value in expected.items()):
            raise ValueError(f'{name}: checkpoint/config model_args mismatch')
        bundle[name]=model
        audit[path.name]={'sha256':sha256(path),'model_args':ck.get('model_args'),
                         'epoch':ck.get('epoch'),'validation':ck.get('validation')}
    if pretrained_x2:
        from .models.pretrained_sr import load_official_x2
        path=Path(pretrained_x2)
        digest=sha256(path)
        provenance_path=path.with_suffix('.provenance.json')
        provenance=json.loads(provenance_path.read_text(encoding='utf-8-sig')) if provenance_path.exists() else None
        if provenance and provenance.get('sha256')!=digest:
            raise ValueError('Official pretrained SR checkpoint/provenance SHA256 mismatch')
        bundle['pretrained_x2']=load_official_x2(path,device)
        audit['RealESRGAN_x2plus']={'path':str(path.resolve()),'sha256':digest,
            'training_scope':'Official general-image pretrained x2 model; not plate/meter-specialized or fine-tuned on this project',
            'source':'https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.1',
            'provenance':provenance}
    return bundle,audit


@torch.inference_mode()
def predict(sample,bundle,device,allow_burst=True):
    def timed(operation):
        if device.startswith('cuda'): torch.cuda.synchronize()
        start=time.perf_counter();value=operation()
        if device.startswith('cuda'): torch.cuda.synchronize()
        return value,(time.perf_counter()-start)*1000
    frames=sample['lr_frames']
    lr=to_tensor(frames,device)
    bicubic,bicubic_ms=timed(lambda:torch.nn.functional.interpolate(lr,scale_factor=2,mode='bicubic',align_corners=False).clamp(0,1))
    variants={'RawLR':(lr,0.),'Bicubic':(bicubic,bicubic_ms)}
    restorers=[('SR_nonGAN','sr_nongan'),('SR_GAN','sr_gan')]
    if 'pretrained_x2' in bundle: restorers.append(('RealESRGAN_x2plus','pretrained_x2'))
    for title,key in restorers:
        restored,elapsed=timed(lambda:bundle[key](lr))
        if restored.shape[-2:]!=bicubic.shape[-2:]: raise ValueError(f'{title} does not perform true2x output')
        variants[title]=(restored,elapsed)
    scores={};latency={};images={}
    for title,(images_tensor,restoration_ms) in variants.items():
        # One-frame costs are measured separately; burst costs include all frames.
        logits,single_ms=timed(lambda:bundle['recognizer'](images_tensor[:1]))
        scores[title]=logits[0].cpu();latency[title]=single_ms+restoration_ms/len(frames)
        images[title]=to_rgb(images_tensor[0])
        if allow_burst and len(frames)>1:
            all_logits,ocr_ms=timed(lambda:bundle['recognizer'](images_tensor))
            scores[title+'_5frame']=all_logits.sum(0).cpu()
            latency[title+'_5frame']=ocr_ms+restoration_ms
        branch='recognizer_nongan' if title=='SR_nonGAN' else 'recognizer_gan' if title=='SR_GAN' else None
        if branch in bundle:
            branch_logits,elapsed=timed(lambda:bundle[branch](images_tensor[:1]))
            scores[title+'_student']=branch_logits[0].cpu()
            latency[title+'_student']=elapsed+restoration_ms/len(frames)
            if allow_burst and len(frames)>1:
                branch_logits,elapsed=timed(lambda:bundle[branch](images_tensor))
                scores[title+'_student_5frame']=branch_logits.sum(0).cpu()
                latency[title+'_student_5frame']=elapsed+restoration_ms
    reference=sample.get('native_reference')
    if reference is None: reference=sample.get('hr')
    if reference is not None:
        reference_tensor=to_tensor([reference],device)
        logits,elapsed=timed(lambda:bundle['recognizer'](reference_tensor))
        scores['NativeHR_reference']=logits[0].cpu()
        latency['NativeHR_reference']=elapsed
        images['NativeHR_reference']=np.asarray(reference)
    return scores,latency,images


def stratified_indices(dataset,count):
    """Deterministic equal-source cap, using metadata without rendering pixels."""
    if count<1: raise ValueError('count must be positive')
    groups=defaultdict(list)
    def collect(part,offset=0):
        if hasattr(part,'datasets'):
            current=offset
            for child in part.datasets:
                collect(child,current);current+=len(child)
        elif getattr(part,'rows',None) is not None:
            for index,row in enumerate(part.rows):
                key=row.get('source_id') or row.get('source_family') or row.get('domain') or 'manifest'
                groups[key].append(offset+index)
        else:
            groups['synthetic_renderer'].extend(range(offset,offset+len(part)))
    collect(dataset)
    keys=sorted(groups);allocations={key:0 for key in keys}
    remaining=min(int(count),len(dataset))
    while remaining:
        for key in keys:
            if allocations[key]<len(groups[key]) and remaining:
                allocations[key]+=1;remaining-=1
    selected={key:[groups[key][position] for position in np.linspace(0,len(groups[key])-1,allocations[key],dtype=int)]
              for key in keys if allocations[key]}
    # Interleave sources so early contact-sheet examples are also representative.
    return [selected[key][index] for index in range(max(allocations.values(),default=0))
            for key in keys if key in selected and index<len(selected[key])]


def synthetic_cases(dataset,count,levels,n_frames):
    for index in stratified_indices(dataset,count):
        for level in levels:
            sample=dataset.sample(index,level=level,n_frames=n_frames)
            # The dataset supplies the burst. It is an artificial correlated burst,
            # not five independent real captures, even when source is a real photo.
            sample=dict(sample)
            sample.setdefault('source','synthetic')
            sample['dataset']=sample.get('source_id',sample.get('domain',sample.get('source_dataset',sample['source'])))
            sample['case_id']=f'{sample["sample_id"]}:L{level}'
            yield sample


def actual_cases(manifest,config):
    hr_hw=config['data']['image_hw'];lr_hw=[x//2 for x in hr_hw]
    slots=config['data'].get('n_int',5)+config['data'].get('n_dec',1)
    with Path(manifest).open(encoding='utf-8-sig',newline='') as f:
        for index,row in enumerate(csv.DictReader(f)):
            if row.get('split','test')!='test': continue
            label=validate_label(row.get('text') or row['label'],slots)
            path=Path(row['image']);path=path if path.is_absolute() else ROOT/path
            original=np.asarray(Image.open(path).convert('RGB'))
            if row.get('crop_box'):
                x0,y0,x1,y1=map(int,json.loads(row['crop_box']))
                original=original[y0:y1,x0:x1]
                if not original.size: raise ValueError(f'Empty crop_box in {manifest}: {index}')
            lr=adapt_counter_crop(original,label,lr_hw,slots)
            domain=row.get('domain',Path(manifest).parent.name)
            kind=' '.join(str(row.get(key,'')) for key in ['domain','source_type','sample_kind']).lower()
            source='real_glyph_composition_resized_lr' if 'compos' in kind else 'actual_photo_resized_lr'
            yield {'lr_frames':[lr],'label_text':label,'digits':np.asarray(list(map(int,label))),
                   'hr':None,'source':source,'dataset':row.get('source_id') or domain,
                   'native_reference':adapt_counter_crop(original,label,hr_hw,slots),
                   'sample_id':str(path),'case_id':f'{Path(manifest).parent.name}:{index:06d}',
                   'level':-1,'native_hw':list(original.shape[:2]),'manifest':str(manifest)}


def decode(logits,label,temperature):
    label=validate_label(label,len(logits))
    probabilities=(logits[:len(label)]/temperature).softmax(-1).numpy()
    if not np.isfinite(probabilities).all(): raise ValueError('Nonfinite OCR probabilities')
    digits=probabilities.argmax(1)
    prediction=''.join(map(str,digits.tolist()))
    return prediction,float(np.prod(probabilities.max(1))),float(np.mean(digits==np.asarray(list(map(int,label)))))


def summary_metrics(rows):
    if not rows: return {'n':0}
    finite_psnr=[r['psnr_db'] for r in rows if isinstance(r['psnr_db'],(int,float))]
    ssims=[r['ssim'] for r in rows if r['ssim'] is not None]
    return {'n':len(rows),'exact_accuracy':float(np.mean([r['exact'] for r in rows])),
            'digit_accuracy':float(np.mean([r['digit_accuracy'] for r in rows])),
            'ece':expected_calibration_error([r['confidence'] for r in rows],[r['exact'] for r in rows]),
            'aurc':float(np.mean([x['risk'] for x in risk_coverage(rows)])),
            'confident_wrong_rate':float(np.mean([not r['exact'] and r['confidence']>=.95 for r in rows])),
            'mean_latency_ms':float(np.mean([r['latency_ms'] for r in rows])),
            'median_latency_ms':float(np.median([r['latency_ms'] for r in rows])),
            'mean_psnr_db_finite':float(np.mean(finite_psnr)) if finite_psnr else None,
            'mean_ssim':float(np.mean(ssims)) if ssims else None,
            'quality_paired_n':len(ssims),'quality_perfect_n':sum(r['psnr_db']=='inf' for r in rows),
            'failed_read_rate':float(np.mean([r['failure'] is not None for r in rows]))}


def contact_sheet(examples,path):
    if not examples: return
    keys=['NativeHR_reference','RawLR','Bicubic','SR_nonGAN','SR_GAN']
    if 'RealESRGAN_x2plus' in examples[0]['images']: keys.append('RealESRGAN_x2plus')
    h,w=examples[0]['images']['Bicubic'].shape[:2]
    canvas=Image.new('RGB',(w*len(keys),len(examples)*(h+35)),(245,245,245));draw=ImageDraw.Draw(canvas)
    for row,example in enumerate(examples):
        for col,key in enumerate(keys):
            image=example['images'][key]
            if image.shape[:2]!=(h,w): image=cv2.resize(image,(w,h),interpolation=cv2.INTER_NEAREST)
            canvas.paste(Image.fromarray(image),(col*w,row*(h+35)+32))
            draw.text((col*w+2,row*(h+35)+2),key,fill='black')
        draw.text((2,row*(h+35)+17),example['caption'][:110],fill='black')
    canvas.save(path)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',required=True);parser.add_argument('--run',required=True)
    parser.add_argument('--output');parser.add_argument('--manifest',action='append',default=[])
    parser.add_argument('--cases',type=int,default=256,help='Synthetic/derived test meters, each at requested severities')
    parser.add_argument('--calibration-cases',type=int,default=128)
    parser.add_argument('--levels',default='0,2,5');parser.add_argument('--frames',type=int,default=5,choices=[1,5])
    parser.add_argument('--device',default='auto')
    parser.add_argument('--pretrained-x2',help='Optional official RealESRGAN_x2plus .pth; frozen general-image reference')
    args=parser.parse_args(argv)
    if args.cases<1 or args.calibration_cases<1: parser.error('Case counts must be positive')
    config=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    levels=[int(x) for x in args.levels.split(',')]
    if not levels or any(x not in range(6) for x in levels): parser.error('Levels must be 0..5')
    device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    torch.set_num_threads(config.get('cpu_threads',4));torch.manual_seed(config.get('seed',42))
    run=Path(args.run);out=Path(args.output or run/'sr_evaluation');out.mkdir(parents=True,exist_ok=True)
    try: bundle,audit=load_bundle(run,config,device,args.pretrained_x2)
    except ValueError as error: parser.error(str(error))
    from .train_sr import make_sr_datasets
    _,validation,test=make_sr_datasets(config)
    calibration_scores=defaultdict(list);calibration_labels=defaultdict(list);validation_sources=Counter()
    calibration_digest=hashlib.sha256()
    print('Fresh validation-only temperature calibration...',flush=True)
    for sample in synthetic_cases(validation,args.calibration_cases,levels,args.frames):
        label=sample_label(sample,bundle['recognizer'].n_digits)
        scores,_,_=predict(sample,bundle,device,allow_burst=args.frames==5)
        validation_sources[sample['dataset']]+=1
        calibration_digest.update(sample['case_id'].encode())
        calibration_digest.update(label.encode())
        for frame in sample['lr_frames']: calibration_digest.update(frame.tobytes())
        for method,logits in scores.items():
            calibration_scores[method].append(logits[:len(label)])
            calibration_labels[method].extend(map(int,label))
    temperatures={method:fit_temperature(torch.cat(logits),torch.tensor(calibration_labels[method]))
                  for method,logits in calibration_scores.items()}
    calibration_record={'split':'validation_only','temperatures':temperatures,'sources':dict(validation_sources),
                        'data_seed':config.get('data_seed',config.get('seed',42)),
                        'track_pixels_sha256':calibration_digest.hexdigest(),
                        'selection':'deterministic equal-source cap, evenly spaced indices within each source',
                        'frames':args.frames,'aggregation':'sum per-frame OCR logits; single-method temperature fitted separately',
                        'checkpoint_sha256':{k:v['sha256'] for k,v in audit.items()}}
    (out/'calibration.json').write_text(json.dumps(calibration_record,indent=2),encoding='utf8')
    rows=[];examples=[];source_cases=Counter();source_tracks=defaultdict(set)
    test_digest=hashlib.sha256()
    def evaluate_cases(cases,actual=False):
        for index,sample in enumerate(cases):
            if index%50==0: print(f'Evaluating {sample["dataset"]}: {index+1}',flush=True)
            label=sample_label(sample,bundle['recognizer'].n_digits)
            source_cases[sample['dataset']]+=1;source_tracks[sample['dataset']].add(sample['sample_id'])
            test_digest.update(sample['case_id'].encode())
            test_digest.update(label.encode())
            for frame in sample['lr_frames']: test_digest.update(frame.tobytes())
            scores,latencies,images=predict(sample,bundle,device,allow_burst=not actual and args.frames==5)
            for method,logits in scores.items():
                failure=None
                try: prediction,confidence,digit_accuracy=decode(logits,label,temperatures[method])
                except ValueError as error: prediction=None;confidence=0.;digit_accuracy=0.;failure=str(error)
                psnr,ssim=None,None
                if sample['source']=='synthetic' and sample.get('hr') is not None and method in ['Bicubic','SR_nonGAN','SR_GAN','RealESRGAN_x2plus']:
                    psnr,ssim=image_quality(sample['hr'],images[method])
                rows.append({'case_id':sample['case_id'],'dataset':sample['dataset'],'source':sample['source'],
                    'level':int(sample.get('level',-1)),'method':method,'label':label,'prediction':prediction,
                    'exact':prediction==label,'digit_accuracy':digit_accuracy,'confidence':confidence,
                    'latency_ms':latencies[method],'psnr_db':psnr,'ssim':ssim,'failure':failure,
                    'n_frames':1 if actual or '_5frame' not in method else args.frames,
                    'source_native_hw':json.dumps(sample.get('native_hw',list(sample['hr'].shape[:2]) if sample.get('hr') is not None else None)),
                    'target_lr_hw':json.dumps(list(sample['lr_frames'][0].shape[:2])),
                    'reference_only':method=='NativeHR_reference'})
            if len(examples)<12 or (actual and len(examples)<20):
                examples.append({'images':images,'caption':f'{sample["dataset"]} L{sample["level"]} GT={label}'})
    evaluate_cases(synthetic_cases(test,args.cases,levels,args.frames))
    for manifest in args.manifest: evaluate_cases(actual_cases(manifest,config),actual=True)
    if not rows: parser.error('No selected test cases')
    with (out/'details.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    methods=sorted({r['method'] for r in rows});groups=defaultdict(list)
    for row in rows: groups[(row['dataset'],row['source'],row['level'],row['method'])].append(row)
    configured_manifests=list(config['data'].get('manifests',{}).values())
    if config['data'].get('manifest'): configured_manifests.append(config['data']['manifest'])
    summary={'scope':'True2x SR with frozen OCR comparisons and optional separate student OCR; full 5/6 digit labels; no history priors',
        'paper':'https://arxiv.org/html/2604.22506v1','architecture_note':'Lightweight adaptation; not an exact winning architecture or pretrained competition model',
        'external_baseline_note':'RealESRGAN_x2plus, when requested, uses official frozen general-image weights plus the same fixed OCR. It is not plate/meter-specialized or fine-tuned on this project and gets fresh validation-only temperature calibration. Missing external methods mean the optional flag was not used, not a failed score.',
        'burst_note':'Five-frame logit SUM on generated correlated LR bursts only. Actual single-capture manifests use one frame; no synthetic views claimed as captures.',
        'actual_resolution_note':'Actual photos are resized to controlled LR24x96 (or configured half-HR size) before 2x SR. This is an artificial resolution normalization of genuine photos, not a naturally captured LR benchmark. Each CSV row records native HW and target LR HW.',
        'reference_methods':['NativeHR_reference'],
        'reference_note':'NativeHR_reference is direct frozen OCR on clean synthetic HR (oracle) or the actual source photo resized directly to the configured HR canvas, with no SR. It is calibrated on validation HR and must be kept separate from LR-only method rankings.',
        'quality_note':'PSNR/SSIM RGB clean-paired SYNTHETIC targets only, first frame. No HR truth or quality metrics for real photos; no pixel quality assigned to logit fusion.',
        'latency_note':'CUDA synchronized; input transfer and CPU decoding excluded. One-frame SR time uses batch-of-frames amortization; five-frame time includes all restoration and OCR.',
        'label_note':'Exact match over full supplied zero-preserved label; five-wheel images get neutral final-slot geometry padding and sixth prediction is unscored. Six-wheel real integer strings have no fabricated decimal label.',
        'environment':{'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,
                       'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name() if device.startswith('cuda') else None},
        'inputs':{'config':str(Path(args.config).resolve()),'config_sha256':sha256(args.config),'checkpoints':audit,
                  'training_validation_test_manifests':{str(Path(p).resolve()):sha256(p) for p in configured_manifests},
                  'manifests':{str(Path(p).resolve()):sha256(p) for p in args.manifest}},
        'calibration':calibration_record,
        'data_seed':config.get('data_seed',config.get('seed',42)),
        'training_seed':config.get('seed',42),'test_track_pixels_sha256':test_digest.hexdigest(),
        'test_source_counts':{source:{'tracks':len(source_tracks[source]),'cases_including_levels':count}
                              for source,count in source_cases.items()},
        'overall':{m:summary_metrics([r for r in rows if r['method']==m]) for m in methods},
        'by_dataset_method':[{'dataset':dataset,'source':source,'level':level,'method':method,**summary_metrics(rs)}
                             for (dataset,source,level,method),rs in groups.items()]}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf8')
    (out/'failures.json').write_text(json.dumps([r for r in rows if not r['exact']],indent=2,allow_nan=False),encoding='utf8')
    contact_sheet(examples,out/'contact_sheet.png')
    print(json.dumps(summary['overall'],indent=2),flush=True)
    print(f'SR evaluation artifacts: {out.resolve()}',flush=True)


if __name__=='__main__':main()
