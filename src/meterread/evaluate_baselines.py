"""Additional paired inference baselines, selected on validation only.

Real photographs remain single-frame tests. Artificial bursts share content
and static degradation; averaging here does not perform motion registration.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np
import torch
from torch.nn import functional as F
from .evaluate_sr import (actual_cases, load_bundle, sample_label, sha256,
                          summary_metrics, synthetic_cases, to_tensor)
from .fusion import fit_temperature
from .train_sr import make_sr_datasets


def aggregate(logits, kind, sharpness=None):
    """Return wheel scores, keeping the first-frame scale for weighted means."""
    if logits.ndim != 3 or logits.shape[-1] != 10:
        raise ValueError('Expected frame x wheel x ten logits')
    if kind == 'first': return logits[0]
    if kind == 'logit_sum': return logits.sum(0)
    probs = logits.softmax(-1)
    if kind == 'soft_vote': return probs.mean(0).clamp_min(1e-12).log()
    if kind == 'majority':
        votes = F.one_hot(probs.argmax(-1), 10).float().sum(0)
        # Continuous tie-breaker; cannot overturn a one-vote margin.
        return (votes + .01 * probs.mean(0)).clamp_min(1e-12).log()
    if kind == 'confidence':
        entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean(-1)
        weights = (np.log(10) - entropy).clamp_min(1e-4)
    elif kind in ('sharpest', 'sharpness'):
        weights = torch.as_tensor(sharpness, dtype=logits.dtype, device=logits.device)
        if weights.shape != (len(logits),) or not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('One finite nonnegative sharpness per frame required')
        if kind == 'sharpest': return logits[weights.argmax()]
        weights = weights.clamp_min(1e-4)
    else: raise ValueError(kind)
    return (logits * (weights / weights.sum())[:, None, None]).sum(0)


def enhance(frames, kind):
    result = []
    for frame in frames:
        if kind == 'CLAHE':
            lab = cv2.cvtColor(frame, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(4, 2)).apply(lab[:, :, 0])
            out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        elif kind == 'Unsharp':
            out = cv2.addWeighted(frame, 1.5, cv2.GaussianBlur(frame, (0, 0), 1.), -.5, 0)
        else: raise ValueError(kind)
        result.append(out)
    return result


@torch.inference_mode()
def extract(sample, fixed, joint, device):
    frames = sample['lr_frames']
    lr = to_tensor(frames, device)
    up = lambda x: F.interpolate(x, scale_factor=2, mode='bicubic', align_corners=False).clamp(0, 1)
    bic = fixed['recognizer'](up(lr)).cpu()
    sr = fixed['recognizer'](fixed['sr_nongan'](lr)).cpu()
    student = joint['recognizer_nongan'](joint['sr_nongan'](lr)).cpu()
    sharpness = [cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_64F).var() for f in frames]
    scores = {}; components = {}
    for title, logits in [('Bicubic', bic), ('SR_nonGAN', sr), ('Joint_student', student)]:
        scores[title + '_1'] = logits[0]
        if len(frames) > 1:
            for kind in ['logit_sum', 'soft_vote', 'majority', 'sharpest', 'sharpness', 'confidence']:
                scores[title + '_' + kind + '_5'] = aggregate(logits, kind, sharpness)
        components[title] = logits
    for name in ['CLAHE', 'Unsharp']:
        logits = fixed['recognizer'](up(to_tensor(enhance(frames, name), device))).cpu()
        scores[name + '_1'] = logits[0]
        if len(frames) > 1: scores[name + '_5'] = logits.sum(0)
    if len(frames) > 1:
        # Averaging precedes SR/OCR; compare with fusion after OCR.
        merged = np.stack([np.stack(frames).mean(0), np.median(np.stack(frames), axis=0)]).round().astype('uint8')
        tensors = to_tensor(list(merged), device)
        for title, images in [('Bicubic', up(tensors)), ('SR_nonGAN', fixed['sr_nongan'](tensors))]:
            logits = fixed['recognizer'](images).cpu()
            scores[title + '_pixel_mean_5'] = logits[0]
            scores[title + '_pixel_median_5'] = logits[1]
    return scores, components


def collect(cases, fixed, joint, device, label):
    records = []; digest = hashlib.sha256(); started = time.time()
    for i, sample in enumerate(cases):
        scores, components = extract(sample, fixed, joint, device)
        text = sample_label(sample)
        digest.update((sample['case_id'] + ':' + text).encode())
        for frame in sample['lr_frames']: digest.update(np.asarray(frame).tobytes())
        records.append({'id': sample['case_id'], 'label': text, 'dataset': sample['dataset'],
                        'level': sample.get('level', -1), 'scores': scores, 'components': components})
        if (i + 1) % 200 == 0: print(f'{label}: {i+1} cases, {time.time()-started:.1f}s', flush=True)
    print(f'{label}: complete {len(records)}, {time.time()-started:.1f}s', flush=True)
    return records, digest.hexdigest()


def calibrated_components(records, temps):
    for r in records:
        r['probs'] = {name: (logits / temps[name]).softmax(-1)
                      for name, logits in r['components'].items()}


def mixed_score(record, pair, weight, frames, mode):
    a, b = [record['probs'][key] for key in pair]
    a = a.mean(0) if frames == 5 else a[0]
    b = b.mean(0) if frames == 5 else b[0]
    if mode == 'mix': probs = (1 - weight) * a + weight * b
    elif mode == 'route':
        # Same confidence scale for both models, learned on validation.
        ca = a.max(-1).values.prod(); cb = b.max(-1).values.prod()
        probs = b if cb > ca + weight else a
    else: raise ValueError(mode)
    return probs.clamp_min(1e-12).log()


def select_ensembles(records):
    selections = {}
    for frames in (1, 5):
        for name, pair, mode, grid in [
            ('Bicubic_SR_mix', ['Bicubic', 'SR_nonGAN'], 'mix', [0., .25, .5, .75, 1.]),
            ('Fixed_student_mix', ['SR_nonGAN', 'Joint_student'], 'mix', [0., .25, .5, .75, 1.]),
            ('Bicubic_SR_route', ['Bicubic', 'SR_nonGAN'], 'route', [-.2, -.1, 0., .1, .2]),
            ('Fixed_student_route', ['SR_nonGAN', 'Joint_student'], 'route', [-.2, -.1, 0., .1, .2])]:
            trials = []
            for weight in grid:
                correct = []
                for r in records:
                    score = mixed_score(r, pair, weight, frames, mode)
                    pred = ''.join(map(str, score.argmax(-1).tolist()))
                    correct.append(pred == r['label'])
                trials.append({'weight': weight, 'validation_exact': float(np.mean(correct))})
            best = max(trials, key=lambda x: x['validation_exact'])
            selections[f'{name}_{frames}'] = {'pair': pair, 'mode': mode, 'frames': frames, **best, 'trials': trials}
    return selections


def add_ensembles(records, selections):
    for r in records:
        n = len(next(iter(r['components'].values())))
        for name, spec in selections.items():
            if spec['frames'] <= n:
                r['scores'][name] = mixed_score(r, spec['pair'], spec['weight'], spec['frames'], spec['mode'])


def calibrate(records):
    names = records[0]['scores']
    labels = torch.tensor([[int(c) for c in r['label']] for r in records])
    return {name: fit_temperature(torch.stack([r['scores'][name] for r in records]), labels)
            for name in names}


def evaluate_records(records, temps):
    rows = []
    for r in records:
        n = len(r['label'])
        for name, logits in r['scores'].items():
            probs = (logits[:n] / temps[name]).softmax(-1)
            pred = ''.join(map(str, probs.argmax(-1).tolist()))
            rows.append({'case_id': r['id'], 'dataset': r['dataset'], 'level': r['level'],
                         'method': name, 'truth': r['label'], 'prediction': pred,
                         'exact': pred == r['label'],
                         'digit_accuracy': sum(a == b for a, b in zip(pred, r['label'])) / n,
                         'confidence': float(probs.max(-1).values.prod()),
                         'latency_ms': None, 'psnr_db': None, 'ssim': None, 'failure': None})
    groups = defaultdict(list)
    for row in rows: groups[(row['dataset'], row['method'])].append(row)
    # The shared evaluator expects numeric latency; baseline latency was not isolated.
    summaries = []
    for (dataset, method), part in sorted(groups.items()):
        summary = summary_metrics([{**row, 'latency_ms': 0.} for row in part])
        summary['median_latency_ms'] = None
        summary['mean_latency_ms'] = None
        summaries.append({'dataset': dataset, 'method': method, **summary})
    return rows, summaries


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='runs/additional_baselines')
    p.add_argument('--cases', type=int, default=384)
    p.add_argument('--calibration-cases', type=int, default=384)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    torch.set_num_threads(4)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path('configs/sr_mixed.json').read_text())
    joint_config = json.loads(Path('configs/sr_joint_mixed.json').read_text())
    fixed, audit = load_bundle(Path('runs/sr_mixed'), config, args.device)
    joint, joint_audit = load_bundle(Path('runs/sr_joint_mixed'), joint_config, args.device)
    # GAN weights are loaded for provenance but are not an additional inference arm.
    train, val, test = make_sr_datasets(config)
    val_records, val_digest = collect(synthetic_cases(val, args.calibration_cases, range(6), 5), fixed, joint, args.device, 'validation')
    labels = torch.tensor([[int(c) for c in r['label']] for r in val_records])
    component_temps = {key: fit_temperature(torch.stack([r['components'][key][0] for r in val_records]), labels)
                       for key in val_records[0]['components']}
    calibrated_components(val_records, component_temps)
    selections = select_ensembles(val_records)
    add_ensembles(val_records, selections)
    temps = calibrate(val_records)
    calibration = {'component_temperatures': component_temps, 'selections': selections,
                   'temperatures': temps, 'validation_digest': val_digest, 'validation_count': len(val_records),
                   'fixed_checkpoints': audit, 'joint_checkpoints': joint_audit,
                   'selection_scope': 'All weights and routing margins selected on pooled synthetic/glyph validation only'}
    (out / 'calibration.json').write_text(json.dumps(calibration, indent=2))
    test_records, test_digest = collect(synthetic_cases(test, args.cases, range(6), 5), fixed, joint, args.device, 'test-derived')
    real_records = []
    manifest_audit = {}
    for manifest in ['data/processed/extra_yamaton/manifest.csv', 'data/processed/real_water/manifest.csv']:
        records, digest = collect(actual_cases(manifest, config), fixed, joint, args.device, manifest)
        real_records.extend(records); manifest_audit[manifest] = {'sha256': sha256(manifest), 'pixel_digest': digest}
    records = test_records + real_records
    calibrated_components(records, component_temps); add_ensembles(records, selections)
    rows, summaries = evaluate_records(records, temps)
    with (out / 'details.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    result = {'summary': summaries, 'test_digest': test_digest, 'test_count': len(records),
              'manifests': manifest_audit, 'limitations': [
                  'Real test sets reused from earlier experiments; exploratory evidence, no new untouched real holdout.',
                  'Five frames are simulated correlated degradations, not real captured video.',
                  'Pixel mean/median has no registration; may blur moving or shifted captures.',
                  'No per-method latency claim; all inference candidates run together.']}
    (out / 'summary.json').write_text(json.dumps(result, indent=2))
    torch.save({'validation': val_records, 'test': records}, out / 'logits_cache.pt')
    print(f'Saved {out}: {len(rows)} predictions', flush=True)


if __name__ == '__main__': main()
