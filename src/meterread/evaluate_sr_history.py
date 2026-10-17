"""Pair SR/burst OCR with simulated ledgers; never invent histories for photos.

Scores cover five integer kWh wheels, unlike the six-wheel image benchmark.
All history guard thresholds are selected on a separate simulated validation
split. The guard uses observed ledger values and OCR, never injected error tags.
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
from .degrade.pipeline import degrade
from .evaluate_sr import load_bundle, to_tensor
from .fusion import fit_temperature, image_only
from .history.prior import ConsumptionPrior, DeltaPrior
from .history.sim import SCENARIOS, make_case
from .synth.render import random_strip


def prior_candidates(probs, prior):
    values = prior.base + np.arange(len(prior.pmf))
    keep = (values >= 0) & (values < 10 ** len(probs))
    values, pmf = values[keep], prior.pmf[keep]
    digits = (values[:, None] // 10 ** np.arange(len(probs)-1, -1, -1)) % 10
    likelihood = np.prod(probs[np.arange(len(probs))[None, :], digits], axis=1)
    return values, pmf, likelihood


def map_with_prior(probs, prior, eps=.02):
    """MAP only, algebraically identical to fusion.fuse (without risk work)."""
    value, confidence = image_only(probs)
    if prior is None: return value, 1., 0
    values, pmf, likelihood = prior_candidates(probs, prior)
    if not len(values): return value, 0., 0
    uniform = eps * 10. ** (-len(probs))
    scores = likelihood * (uniform + (1-eps)*pmf)
    image_score = uniform * confidence
    match = np.flatnonzero(values == value)
    if len(match): image_score = scores[match[0]]
    best = int(np.argmax(scores))
    prediction = int(values[best]) if scores[best] > image_score else value
    ratio = float(likelihood.max() / max(confidence, 1e-300))
    changes = sum(a != b for a, b in zip(str(value).zfill(len(probs)), str(prediction).zfill(len(probs))))
    return prediction, ratio, changes


def ledger_consistent(history, multiplier=5.):
    """Reject an implausible final jump using only recorded adjacent deltas."""
    r = history.readings
    if len(r) < 3 or r[-1] is None or r[-2] is None: return True
    last = r[-1] - r[-2]
    previous = [b-a for a, b in zip(r[:-2], r[1:-1]) if a is not None and b is not None and b >= a]
    if last < 0: return False
    return not previous or last <= multiplier * max(float(np.median(previous)), 15.) + 100.


def guarded_value(image, candidate, ratio, changes, consistent, threshold, max_changes):
    return candidate if consistent and ratio >= threshold and changes <= max_changes else image


@torch.inference_mode()
def image_scores(frames, fixed, joint, device):
    lr = to_tensor(frames, device)
    up = F.interpolate(lr, scale_factor=2, mode='bicubic', align_corners=False).clamp(0, 1)
    logits = {'Bicubic': fixed['recognizer'](up).cpu(),
              'SR_nonGAN': fixed['recognizer'](fixed['sr_nongan'](lr)).cpu(),
              'Joint_student': joint['recognizer_nongan'](joint['sr_nongan'](lr)).cpu()}
    return {f'{name}_{n}': (score[0] if n == 1 else score.sum(0))[:5]
            for name, score in logits.items() for n in (1, 5)}


def collect(seed, count, fixed, joint, device, split):
    records = []; digest = hashlib.sha256(); start = time.time()
    for index in range(count):
        cases = {scenario: make_case(np.random.default_rng(seed + index), scenario=scenario)
                 for scenario in SCENARIOS}
        # Every nonreplacement scenario shares exactly the same truth and pixels.
        cache = {}
        for kind in ('clean', 'replaced'):
            truth = cases[kind][1]
            strip = random_strip(np.random.default_rng(seed + 50000 + index), 5, 1, (48, 192), .3,
                                 value_tenths=int(round(truth * 10)))
            for level in range(6):
                frames, _ = degrade(strip.image, level, np.random.default_rng(seed + 100003 + 17*index + level), n_frames=5)
                frames = [cv2.resize(f, (96, 24), interpolation=cv2.INTER_AREA) for f in frames]
                cache[kind, level] = image_scores(frames, fixed, joint, device)
                digest.update(f'{index}:{kind}:{level}:{truth}'.encode())
                for f in frames: digest.update(f.tobytes())
        for scenario, (hist, truth, _) in cases.items():
            for level in range(6):
                records.append({'id': f'{split}:{index}:{scenario}:L{level}', 'room': index,
                                'scenario': scenario, 'level': level, 'truth': int(truth), 'history': hist,
                                'scores': cache['replaced' if scenario == 'replaced' else 'clean', level]})
        if (index + 1) % 16 == 0: print(f'{split}: {index+1}/{count} rooms, {time.time()-start:.1f}s', flush=True)
    return records, digest.hexdigest()


EPSILONS = (.02, .2, .5, .8, .95)


def prepare(records, temps):
    prior_model = ConsumptionPrior()
    for r in records:
        prior = prior_model(r['history'])
        r['history_only'] = int(prior.base + prior.pmf.argmax()) if prior is not None else None
        r['consistent'] = ledger_consistent(r['history'])
        r['methods'] = {}
        for method, logits in r['scores'].items():
            probs = (logits / temps[method]).softmax(-1).numpy().astype('float64')
            image, _ = image_only(probs)
            candidates = {eps: map_with_prior(probs, prior, eps) for eps in EPSILONS}
            uniform = DeltaPrior(prior.base, np.ones_like(prior.pmf) / len(prior.pmf), prior.months, prior.p_vacant) if prior is not None else None
            r['methods'][method] = {'image': image, 'candidates': candidates,
                                    'window': map_with_prior(probs, uniform)[0]}


def select_guard(records):
    trials = []
    for eps in EPSILONS:
        for threshold in (.001, .01, .1, .5):
            for max_changes in (1, 2, 5):
                correct = []
                for r in records:
                    for method in r['methods'].values():
                        pred, ratio, changes = method['candidates'][eps]
                        value = guarded_value(method['image'], pred, ratio, changes, r['consistent'], threshold, max_changes)
                        correct.append(value == r['truth'])
                trials.append({'eps': eps, 'threshold': threshold, 'max_changes': max_changes,
                               'validation_exact': float(np.mean(correct))})
    # Single global guard across image models/scenarios, rather than selecting per test subgroup.
    return max(trials, key=lambda x: x['validation_exact']), trials


def score_records(records, guard):
    rows = []
    for r in records:
        for image_method, m in r['methods'].items():
            pred, ratio, changes = m['candidates'][guard['eps']]
            variants = {'image_only': m['image'], 'uniform_window': m['window'],
                        'consumption_prior_eps02': m['candidates'][.02][0],
                        'guarded_prior': guarded_value(m['image'], pred, ratio, changes, r['consistent'],
                                                      guard['threshold'], guard['max_changes'])}
            for name, value in variants.items():
                rows.append({'case_id': r['id'], 'room': r['room'], 'scenario': r['scenario'], 'level': r['level'],
                             'image_method': image_method, 'fusion': name, 'truth': r['truth'],
                             'prediction': value, 'exact': value == r['truth'], 'abs_error_kwh': abs(value-r['truth']),
                             'harmed_image_correct': m['image'] == r['truth'] and value != r['truth'],
                             'corrected_image_wrong': m['image'] != r['truth'] and value == r['truth']})
        value = r['history_only']
        if value is not None:
            rows.append({'case_id': r['id'], 'room': r['room'], 'scenario': r['scenario'], 'level': r['level'],
                         'image_method': 'History_only', 'fusion': 'prior_MAP', 'truth': r['truth'],
                         'prediction': value, 'exact': value == r['truth'], 'abs_error_kwh': abs(value-r['truth']),
                         'harmed_image_correct': False, 'corrected_image_wrong': False})
    groups = defaultdict(list)
    for row in rows:
        for scenario in (row['scenario'], 'ALL'):
            groups[scenario, row['image_method'], row['fusion']].append(row)
    summary = []
    for (scenario, method, fusion), part in sorted(groups.items()):
        summary.append({'scenario': scenario, 'image_method': method, 'fusion': fusion, 'n': len(part),
                        'exact_accuracy': float(np.mean([r['exact'] for r in part])),
                        'mae_kwh': float(np.mean([r['abs_error_kwh'] for r in part])),
                        'harmed_image_correct_n': sum(r['harmed_image_correct'] for r in part),
                        'corrected_image_wrong_n': sum(r['corrected_image_wrong'] for r in part)})
    return rows, summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='runs/sr_history_baselines')
    p.add_argument('--validation-rooms', type=int, default=64)
    p.add_argument('--test-rooms', type=int, default=128)
    p.add_argument('--device', default='cuda')
    args = p.parse_args(); torch.set_num_threads(4)
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    fixed, audit = load_bundle(Path('runs/sr_mixed'), json.loads(Path('configs/sr_mixed.json').read_text()), args.device)
    joint, joint_audit = load_bundle(Path('runs/sr_joint_mixed'), json.loads(Path('configs/sr_joint_mixed.json').read_text()), args.device)
    val, val_digest = collect(31015000, args.validation_rooms, fixed, joint, args.device, 'validation')
    labels = torch.tensor([[int(c) for c in str(r['truth']).zfill(5)] for r in val])
    temps = {method: fit_temperature(torch.stack([r['scores'][method] for r in val]), labels) for method in val[0]['scores']}
    prepare(val, temps)
    guard, trials = select_guard(val)
    calibration = {'temperatures': temps, 'guard': guard, 'trials': trials, 'validation_pixel_digest': val_digest,
                   'validation_seed': 31015000, 'test_seed': 41015000,
                   'fixed_checkpoints': audit, 'joint_checkpoints': joint_audit,
                   'selection': 'Global guarded prior tuned on validation only; no use of injected history error tags.'}
    (out / 'calibration.json').write_text(json.dumps(calibration, indent=2))
    test, test_digest = collect(41015000, args.test_rooms, fixed, joint, args.device, 'test')
    prepare(test, temps)
    rows, summary = score_records(test, guard)
    with (out / 'details.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / 'summary.json').write_text(json.dumps({'summary': summary, 'test_pixel_digest': test_digest,
        'test_rooms': args.test_rooms, 'test_scenario_level_cases': len(test),
        'limitations': ['Synthetic rendering, degradation, and consumption ledgers only.',
                       'Five integer wheels scored; decimal wheel omitted for history compatibility.',
                       'Five scenarios share rooms and most images; counts are correlated, not independent meters.',
                       'Guard is a heuristic; no billing or real-world safety guarantee.']}, indent=2))
    print(f'Saved {out}: {len(test)} cases, {len(rows)} predictions', flush=True)


if __name__ == '__main__': main()
