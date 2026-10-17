"""Generate disjoint simulated ledgers, train small soft gates, test ID and OOD.

The SR/OCR checkpoints remain frozen. Training minimizes the reading's proper
log loss under a mixture of image-only and strong-history posterior experts.
It does not classify scenario labels or assume all clean ledgers are useful.
"""
from __future__ import annotations
import argparse
import copy
import csv
from dataclasses import asdict
import hashlib
import itertools
import json
from pathlib import Path
import time
import cv2
import numpy as np
import torch
from .degrade.pipeline import degrade
from .evaluate_sr import sha256, to_tensor
from .fusion import fit_temperature
from .history.gate import (FEATURE_NAMES, LearnedGate, fusion_map, make_evidence,
                           predict_gate, rule_soft, truth_probabilities)
from .history.sim import ObservedHistory, make_case
from .metrics import expected_calibration_error, risk_coverage
from .models.recognizer import load_recognizer
from .models.superres import load_superres
from .synth.render import random_strip

SCENARIOS = ('clean', 'missing', 'wrong_digit', 'replaced', 'none', 'unrelated_history', 'stale_history', 'usage_shift')
OOD_SCENARIOS = ('shifted_ledger', 'gradual_drift', 'stale_long', 'usage_shift_extreme')
SPLIT_IDS = {'train': 11, 'validation': 23, 'test': 37, 'ood': 53}


def rng_for(split, index, stream):
    return np.random.default_rng(np.random.SeedSequence([20261015, SPLIT_IDS[split], index, stream]))


def generate_profile(split, index):
    rng = rng_for(split, index, 0)
    choices = OOD_SCENARIOS if split == 'ood' else SCENARIOS
    scenario = choices[(index // 6) % len(choices)]; level = index % 6
    n_hist = int(rng.integers(6, 19))
    basic = scenario if scenario in ('clean', 'missing', 'wrong_digit', 'replaced', 'none') else 'clean'
    hist, truth, room = make_case(rng_for(split, index, 1), n_hist=n_hist, scenario=basic)
    if scenario == 'unrelated_history':
        other, _, _ = make_case(rng_for(split, index, 5), n_hist=n_hist, scenario='clean')
        hist = ObservedHistory(other.readings, other.water, hist.month_of_year, hist.current_water)
    elif scenario in ('stale_history', 'stale_long'):
        low, high = (3, 7) if scenario == 'stale_history' else (7, 12)
        gap = min(n_hist-1, int(rng.integers(low, high)))
        hist.readings[-gap:] = [None]*gap
    elif scenario in ('usage_shift', 'usage_shift_extreme'):
        factor = float(rng.uniform(2., 5.) if scenario == 'usage_shift' else rng.uniform(6., 12.))
        if rng.random() < .25: factor = 1/factor
        new_usage = max(1., float(room.readings[-1]-room.readings[-2]))*factor
        truth = round(min(99999.9, float(room.readings[-2])+new_usage), 1)
        if hist.current_water is not None: hist.current_water *= factor
    elif scenario == 'shifted_ledger':
        offset = float(rng.choice([-700., -200., -50., 50., 200., 700.]))
        hist.readings = [max(0., x+offset) if x is not None else None for x in hist.readings]
    elif scenario == 'gradual_drift':
        offset = float(rng.choice([-800., -300., 300., 800.]))
        hist.readings = [max(0., x+offset*(i+1)/len(hist.readings)) if x is not None else None
                         for i, x in enumerate(hist.readings)]
    # Error tags are excluded from the public observable history and gate inputs.
    hist.errors = []
    return {'id': f'{split}:room:{index:06d}', 'split': split, 'room_id': f'{split}:{index:06d}',
            'scenario': scenario, 'level': level, 'truth_kwh': int(truth), 'truth_tenths': int(round(truth*10)),
            'history': asdict(hist), 'seed_key': [20261015, SPLIT_IDS[split], index],
            'source': 'fully_simulated_ledger_and_rendered_meter', 'captured_burst': False}


@torch.inference_mode()
def generate_dataset(out, counts, device):
    out.mkdir(parents=True, exist_ok=True)
    run = Path('runs/sr_joint_mixed')
    rec, _ = load_recognizer(run/'recognizer_nongan.pt', device)
    sr, _ = load_superres(run/'sr_nongan.pt', device)
    audit = {name: sha256(run/name) for name in ('recognizer_nongan.pt', 'sr_nongan.pt')}
    result = {}; data_audit = {}; started = time.time()
    for split, count in counts.items():
        rows = []; logits = []; digest = hashlib.sha256()
        with (out/f'{split}.jsonl').open('w', encoding='utf-8') as f:
            for i in range(count):
                row = generate_profile(split, i)
                strip = random_strip(rng_for(split, i, 2), 5, 1, (48, 192), .3, value_tenths=row['truth_tenths'])
                frames, _ = degrade(strip.image, row['level'], rng_for(split, i, 3), n_frames=5)
                frames = [cv2.resize(x, (96, 24), interpolation=cv2.INTER_AREA) for x in frames]
                score = rec(sr(to_tensor(frames, device)))[:, :5].cpu().numpy()
                logits.append(score); rows.append(row)
                encoded = json.dumps(row, sort_keys=True)
                f.write(encoded+'\n'); digest.update(encoded.encode())
                for frame in frames: digest.update(frame.tobytes())
                if i < 2:
                    example = out/'examples'/row['room_id'].replace(':', '_'); example.mkdir(parents=True, exist_ok=True)
                    for k, frame in enumerate(frames): cv2.imwrite(str(example/f'frame_{k}.png'), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                    (example/'history.json').write_text(json.dumps(row['history'], indent=2))
                    (example/'truth.json').write_text(json.dumps({'truth_kwh': row['truth_kwh']}))
                if (i+1) % 256 == 0: print(f'generate {split}: {i+1}/{count}, total {time.time()-started:.1f}s', flush=True)
        scores = np.stack(logits).astype('float32')
        np.savez_compressed(out/f'{split}.npz', logits=scores)
        result[split] = (rows, scores)
        data_audit[split] = {'count': count, 'jsonl_sha256': sha256(out/f'{split}.jsonl'),
                             'logits_sha256': sha256(out/f'{split}.npz'), 'records_and_pixels_sha256': digest.hexdigest()}
        print(f'generate {split}: complete {count}, total {time.time()-started:.1f}s', flush=True)
    manifest = {'counts': counts, 'checkpoints': audit, 'splits': data_audit, 'generator_seed': 20261015,
                'generator_sha256': sha256(__file__), 'train_scenarios': SCENARIOS, 'ood_scenarios': OOD_SCENARIOS,
                'split_unit': 'One independently seeded room and one five-frame simulated burst per record; no shared rooms across splits.'}
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2))
    del rec, sr
    if device.startswith('cuda'): torch.cuda.empty_cache()
    return result, manifest


def load_data(out, counts):
    manifest = json.loads((out/'manifest.json').read_text())
    if manifest['counts'] != counts: raise ValueError('Cached data counts differ')
    for name, digest in manifest['checkpoints'].items():
        if sha256(Path('runs/sr_joint_mixed')/name) != digest: raise ValueError('Cached OCR/SR model mismatch')
    result = {}
    for split in counts:
        for suffix, key in [('jsonl', 'jsonl_sha256'), ('npz', 'logits_sha256')]:
            if sha256(out/f'{split}.{suffix}') != manifest['splits'][split][key]: raise ValueError('Data cache hash mismatch')
        rows = [json.loads(line) for line in (out/f'{split}.jsonl').read_text().splitlines()]
        result[split] = (rows, np.load(out/f'{split}.npz')['logits'])
    return result, manifest


def prepare(rows, logits, temperature):
    frame_probs = torch.tensor(logits/temperature).softmax(-1).numpy()
    probs = torch.tensor(logits.sum(1)/temperature).softmax(-1).numpy()
    records = []
    for row, p, fp in zip(rows, probs, frame_probs):
        hist = ObservedHistory(**row['history']); e = make_evidence(p, hist, fp)
        p_image, p_fused = truth_probabilities(e, row['truth_kwh'])
        records.append({'row': row, 'evidence': e, 'p_image_truth': p_image, 'p_fused_truth': p_fused})
    return records


def fit_gate(train, validation, hidden, seed, epochs=160):
    torch.manual_seed(seed)
    features = np.stack([r['evidence'].features for r in train])
    mean = features.mean(0); std = np.maximum(features.std(0), .05)
    transform = lambda part: torch.tensor(np.clip((np.stack([r['evidence'].features for r in part])-mean)/std, -8., 8.), dtype=torch.float32)
    x = transform(train); vx = transform(validation)
    targets = lambda part: torch.tensor([[r['p_image_truth'], r['p_fused_truth']] for r in part], dtype=torch.float32).clamp_min(1e-30)
    y = targets(train); vy = targets(validation)
    has = torch.tensor([r['evidence'].has_history for r in train], dtype=torch.float32)
    vhas = torch.tensor([r['evidence'].has_history for r in validation], dtype=torch.float32)
    model = LearnedGate(hidden=hidden)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003 if hidden else .015, weight_decay=.01)
    nll = lambda g, targets: -((1-g)*targets[:, 0]+g*targets[:, 1]).clamp_min(1e-30).log().mean()
    best_loss = float('inf'); best = None; stale = 0; log = []
    for epoch in range(epochs):
        model.train(); order = torch.randperm(len(x))
        for batch in order.split(256):
            optimizer.zero_grad(); g = model(x[batch])*has[batch]
            loss = nll(g, y[batch]); loss.backward(); optimizer.step()
        model.eval()
        with torch.inference_mode():
            loss = float(nll(model(vx)*vhas, vy))
            train_loss = float(nll(model(x)*has, y))
        log.append({'epoch': epoch+1, 'train_nll': train_loss, 'validation_nll': loss})
        if loss < best_loss-1e-5:
            best_loss = loss; best = copy.deepcopy(model.state_dict()); best_epoch = epoch+1; stale = 0
        else: stale += 1
        if stale >= 20: break
    model.load_state_dict(best); model.eval()
    ck = {'state_dict': best, 'hidden': hidden, 'seed': seed, 'mean': mean.tolist(), 'std': std.tolist(),
          'feature_names': list(FEATURE_NAMES), 'best_epoch': best_epoch, 'validation_nll': best_loss,
          'fusion': 'posterior_mixture', 'strong_prior_epsilon': .02, 'training_log': log}
    return model, ck


def eval_gates(records, gates, mode='posterior'):
    predictions = [fusion_map(r['evidence'], g, mode) for r, g in zip(records, gates)]
    exact = np.array([v == r['row']['truth_kwh'] for r, (v, p) in zip(records, predictions)])
    return float(exact.mean()), predictions


def select_rules(validation):
    best = {}; trials = []
    evidence = [r['evidence'] for r in validation]
    for mode in ('prior', 'posterior'):
        best_exact = -1.; best_nll = float('inf')
        for threshold, smoothness, age, strength in itertools.product((.001, .03, .3), (.5, 1.5), (3., 12.), (.5, 1.)):
            spec = {'threshold': threshold, 'smoothness': smoothness, 'age_scale': age, 'strength': strength}
            g = np.array([rule_soft(e, **spec) for e in evidence])
            exact, _ = eval_gates(validation, g, mode)
            # Deterministic first-trial tie-break; no inspection of test labels.
            trials.append({'mode': mode, **spec, 'validation_exact': exact})
            if exact > best_exact:
                best_exact = exact; best[mode] = {**spec, 'validation_exact': exact}
    return best, trials


def select_threshold(records, gates, hard=False):
    trials = []
    for threshold in (0., .1, .25, .5, .75, .9, .97):
        selected = (gates >= threshold).astype(float) if hard else np.where(gates >= threshold, gates, 0.)
        exact, _ = eval_gates(records, selected)
        trials.append({'threshold': threshold, 'validation_exact': exact})
    return max(trials, key=lambda r: r['validation_exact']), trials


def summarize(rows):
    result = []
    for scenario in ['ALL']+sorted(set(r['scenario'] for r in rows)):
        for method in sorted(set(r['method'] for r in rows)):
            part = [r for r in rows if r['method'] == method and (scenario == 'ALL' or r['scenario'] == scenario)]
            if not part: continue
            result.append({'scenario': scenario, 'method': method, 'n': len(part),
                           'exact_accuracy': float(np.mean([r['exact'] for r in part])),
                           'mae_kwh': float(np.mean([r['abs_error_kwh'] for r in part])),
                           'nll': float(np.mean([r['nll'] for r in part])),
                           'ece': expected_calibration_error([r['confidence'] for r in part], [r['exact'] for r in part]),
                           'aurc': float(np.mean([x['risk'] for x in risk_coverage(part)])),
                           'harmed_n': sum(r['harmed'] for r in part), 'corrected_n': sum(r['corrected'] for r in part),
                           'mean_gate': float(np.mean([r['gate'] for r in part])),
                           'accepted_n': sum(r['confidence'] >= .95 for r in part),
                           'accepted_wrong_n': sum(r['confidence'] >= .95 and not r['exact'] for r in part)})
    return result


def nll_for(r, g, mode):
    if mode == 'posterior': p = (1-g)*r['p_image_truth']+g*r['p_fused_truth']
    else:
        e = r['evidence']; truth = r['row']['truth_kwh']; u = 10. ** (-len(e.probs))
        match = np.flatnonzero(e.values == truth); pt = e.pmf[match[0]] if len(match) else 0.
        p = r['p_image_truth']*((1-g)*u+g*pt)/max((1-g)*u+g*e.z, 1e-300) if e.has_history else r['p_image_truth']
    return float(-np.log(max(p, 1e-300)))


def evaluate(records, models, selections, rules):
    evidence = [r['evidence'] for r in records]
    gates = {'image_only': (np.zeros(len(records)), 'posterior'),
             'always_prior_eps02': (np.ones(len(records)), 'posterior')}
    old_g = np.array([.5 if e.consistent and e.features[24] >= np.log(.001) and e.has_history else 0. for e in evidence])
    gates['previous_hard_guard'] = old_g, 'prior'
    for mode in ('prior', 'posterior'):
        spec = {k: v for k, v in rules[mode].items() if k != 'validation_exact'}
        gates['rule_soft_'+mode] = np.array([rule_soft(e, **spec) for e in evidence]), mode
    for name, (model, ck) in models.items():
        g = predict_gate(evidence, model, ck)
        gates[name+'_soft'] = g, 'posterior'
        gates[name+'_soft_reject'] = np.where(g >= selections[name]['soft']['threshold'], g, 0.), 'posterior'
        gates[name+'_hard'] = (g >= selections[name]['hard']['threshold']).astype(float), 'posterior'
        # Prior-mixture ablation: same learned reliability, different fusion semantics.
        gates[name+'_prior_mix'] = g, 'prior'
    rows = []
    for method, (g, mode) in gates.items():
        g = np.where([e.has_history for e in evidence], g, 0.)
        _, predictions = eval_gates(records, g, mode)
        for r, gate, (value, confidence) in zip(records, g, predictions):
            row = r['row']; e = r['evidence']; truth = row['truth_kwh']
            rows.append({'id': row['id'], 'scenario': row['scenario'], 'level': row['level'], 'method': method,
                         'truth': truth, 'prediction': value, 'exact': value == truth, 'abs_error_kwh': abs(value-truth),
                         'confidence': confidence, 'gate': float(gate), 'nll': nll_for(r, gate, mode),
                         'harmed': e.image_value == truth and value != truth,
                         'corrected': e.image_value != truth and value == truth})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='runs/learned_history_gate')
    p.add_argument('--train-records', type=int, default=4096)
    p.add_argument('--validation-records', type=int, default=1024)
    p.add_argument('--test-records', type=int, default=2048)
    p.add_argument('--ood-records', type=int, default=1024)
    p.add_argument('--reuse-data', action='store_true')
    p.add_argument('--device', default='cuda')
    args = p.parse_args(); torch.set_num_threads(4)
    counts = {'train': args.train_records, 'validation': args.validation_records,
              'test': args.test_records, 'ood': args.ood_records}
    if min(counts.values()) < 8: p.error('At least eight records per split required')
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    if args.reuse_data: data, manifest = load_data(out/'data', counts)
    else: data, manifest = generate_dataset(out/'data', counts, args.device)
    ids = [set(row['room_id'] for row in rows) for rows, _ in data.values()]
    if any(a & b for a, b in itertools.combinations(ids, 2)): raise ValueError('Room split leakage')
    val_rows, val_logits = data['validation']; ncal = len(val_rows)//2
    temperature = fit_temperature(torch.tensor(val_logits[:ncal].sum(1)),
                                  torch.tensor([[int(c) for c in str(r['truth_kwh']).zfill(5)] for r in val_rows[:ncal]]))
    train = prepare(*data['train'], temperature)
    val = prepare(val_rows[ncal:], val_logits[ncal:], temperature)
    print(f'Prepared {len(train)} training and {len(val)} selection records; OCR temperature {temperature:.3f}', flush=True)
    rules, rule_trials = select_rules(val)
    models = {}; selections = {}; training = {}
    for name, hidden, seed in [('linear', 0, 17), ('mlp17', 32, 17), ('mlp37', 32, 37), ('mlp57', 32, 57)]:
        model, ck = fit_gate(train, val, hidden, seed)
        ck['ocr_temperature'] = temperature; ck['checkpoints'] = manifest['checkpoints']; ck['frames'] = 5
        g = predict_gate([r['evidence'] for r in val], model, ck)
        soft, soft_trials = select_threshold(val, g, hard=False)
        hard, hard_trials = select_threshold(val, g, hard=True)
        selections[name] = {'soft': soft, 'hard': hard, 'soft_trials': soft_trials, 'hard_trials': hard_trials}
        models[name] = model, ck
        training[name] = {k: ck[k] for k in ('hidden', 'seed', 'best_epoch', 'validation_nll', 'training_log')}
        torch.save(ck, out/f'{name}.pt')
        print(f'{name}: best epoch {ck["best_epoch"]}, val NLL {ck["validation_nll"]:.4f}, val soft-reject exact {soft["validation_exact"]:.4f}', flush=True)
    # Select deployable learned variant by validation exact only, then lower NLL.
    candidates = []
    for name in models:
        g = predict_gate([r['evidence'] for r in val], *models[name])
        exact, _ = eval_gates(val, g)
        candidates.extend([(exact, -models[name][1]['validation_nll'], name+'_soft', name),
                           (selections[name]['soft']['validation_exact'], -models[name][1]['validation_nll'], name+'_soft_reject', name),
                           (selections[name]['hard']['validation_exact'], -models[name][1]['validation_nll'], name+'_hard', name)])
    best = max(candidates, key=lambda x: (x[0], x[1]))
    torch.save({**models[best[3]][1], 'selected_method': best[2], 'selection': selections[best[3]]}, out/'gate.pt')
    calibration = {'ocr_temperature': temperature, 'ocr_calibration_records': ncal, 'gate_validation_records': len(val),
                   'rules': rules, 'rule_trials': rule_trials, 'selections': selections, 'training': training,
                   'selected_method': best[2], 'selected_validation_exact': best[0],
                   'dataset_manifest_sha256': sha256(out/'data'/'manifest.json'),
                   'feature_names': FEATURE_NAMES, 'objective': 'Reading negative log likelihood under posterior expert mixture; scenario tags never features.'}
    (out/'calibration.json').write_text(json.dumps(calibration, indent=2))
    for split in ('test', 'ood'):
        records = prepare(*data[split], temperature)
        rows = evaluate(records, models, selections, rules)
        with (out/f'{split}_details.csv').open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
        summary = {'split': split, 'n': len(records), 'selected_method': best[2], 'summary': summarize(rows)}
        (out/f'{split}_summary.json').write_text(json.dumps(summary, indent=2))
        print(f'{split}: {len(records)} records, saved {len(rows)} predictions', flush=True)
    print(f'Complete: {out}', flush=True)


if __name__ == '__main__': main()
