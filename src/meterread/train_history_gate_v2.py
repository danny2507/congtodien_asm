"""Decision-aware neural and boosted soft gates; validation-only search.

Previously published test/OOD records are explicitly development training now.
Fresh final labels are generated only after selection.json freezes all models.
"""
from __future__ import annotations
import argparse
import copy
from dataclasses import asdict
import itertools
import json
from pathlib import Path
import time
import numpy as np
import torch
from .data_history_gate_v2 import load_split
from .evaluate_sr import sha256
from .history.gate import make_evidence, fusion_map, rule_soft
from .history.gate_v2 import V2_FEATURE_NAMES, candidate_features, valid_interval, gate_transform
from .history.sim import make_case, ObservedHistory
from .train_history_gate import prepare


def augmented_histories(row, index, extra=3):
    original = ObservedHistory(**row['history']); yield original, 'original'
    if not original.readings: return
    for k in range(extra):
        rng = np.random.default_rng(np.random.SeedSequence([2026101602, 777, index, k]))
        hist = copy.deepcopy(original)
        if k%3 == 0:
            offset = float(rng.choice([-9000., -2000., -700., -150., -50., -10., 10., 50., 150., 700., 2000., 9000.]))
            hist.readings = [max(0., r+offset) if r is not None else None for r in hist.readings]
            kind = 'coherent_offset'
        elif k%3 == 1:
            if rng.random() < .5:
                gap = min(len(hist.readings)-1, int(rng.integers(1, 11)))
                hist.readings[-gap:] = [None]*gap; kind = 'missing_tail'
            else:
                hist.readings[-1] = max(0., float(hist.last[0])+float(rng.choice([-1000., -100., 100., 1000.])))
                kind = 'last_jump'
        else:
            donor, donor_truth, _ = make_case(rng, n_hist=int(rng.integers(6, 19)), scenario='clean')
            offset = row['truth_tenths']/10.-donor_truth
            if min(donor.readings)+offset < 0: continue
            donor.readings = [r+offset for r in donor.readings]; hist = donor; kind = 'valid_counterfactual'
        hist.errors = []; yield hist, kind


def compact(row, logits, temperature, hist):
    frame = torch.tensor(logits/temperature).softmax(-1).numpy()
    p = torch.tensor(logits.sum(0)/temperature).softmax(-1).numpy()
    e = make_evidence(p, hist, frame)
    from .history.gate import truth_probabilities
    pi, pf = truth_probabilities(e, row['truth_kwh'])
    lo, hi, feasible = valid_interval(e, row['truth_kwh'])
    strong, _ = fusion_map(e, 1.)
    return {'x': candidate_features(e), 'lo': lo, 'hi': hi, 'feasible': feasible,
            'image_correct': e.image_value == row['truth_kwh'], 'strong_correct': strong == row['truth_kwh'],
            'actionable': strong != e.image_value, 'pi': pi, 'pf': pf, 'has_history': e.has_history}


def pack(items): return {key: np.array([r[key] for r in items]) for key in items[0]}


def build_train(output, temperature, extra):
    cache = output/'train_compact.npz'; meta = output/'train_manifest.json'
    if cache.exists():
        audit = json.loads(meta.read_text())
        if audit['temperature'] != temperature or audit['extra'] != extra or audit['feature_names'] != V2_FEATURE_NAMES:
            raise ValueError('Training cache configuration/schema differs')
        return dict(np.load(cache)), audit
    root = Path('runs/learned_history_gate/data'); items = []; sources = {}; started = time.time()
    with (output/'train_histories.jsonl').open('w', encoding='utf-8') as f:
        index = 0
        for split in ('train', 'test', 'ood'):
            rows = [json.loads(line) for line in (root/f'{split}.jsonl').read_text().splitlines()]
            logits = np.load(root/f'{split}.npz')['logits']
            sources[split] = {'jsonl_sha256': sha256(root/f'{split}.jsonl'), 'logits_sha256': sha256(root/f'{split}.npz'), 'rooms': len(rows)}
            for row, scores in zip(rows, logits):
                for hist, kind in augmented_histories(row, index, extra):
                    items.append(compact(row, scores, temperature, hist))
                    f.write(json.dumps({'source_room_id': row['room_id'], 'augmentation': kind,
                                        'history': asdict(hist), 'truth_kwh': row['truth_kwh']})+'\n')
                index += 1
                if index%1024 == 0: print(f'compact training {index} rooms / {len(items)} records, {time.time()-started:.1f}s', flush=True)
    data = pack(items); np.savez_compressed(cache, **data)
    audit = {'records': len(items), 'source_rooms': index, 'sources': sources, 'temperature': temperature,
             'extra': extra, 'feature_names': V2_FEATURE_NAMES,
             'previous_test_status': 'Old test and OOD are development training now, not held-out evidence.',
             'counterfactuals': 'History variants share source-room OCR only within training; never cross validation or final split.'}
    meta.write_text(json.dumps(audit, indent=2)); return data, audit


def validation_data(root, temperature):
    rows, logits = load_split(root, 'validation')
    data = pack([compact(row, score, temperature, ObservedHistory(**row['history'])) for row, score in zip(rows, logits)])
    return data, rows


def force_history(g, data): return np.where(data['has_history'], np.clip(g, 0., 1.), 0.)


def accuracy(g, d):
    g = force_history(g, d)
    exact = d['feasible'] & (g >= d['lo']) & (g <= d['hi'])
    exact = np.where(g <= 0., d['image_correct'], exact)
    exact = np.where(g >= 1., d['strong_correct'], exact)
    return exact


def policy_metrics(g, d):
    g = force_history(g, d); exact = accuracy(g, d)
    return {'exact': float(exact.mean()), 'harmed': int((d['image_correct'] & ~exact).sum()),
            'corrected': int((~d['image_correct'] & exact).sum()),
            'nll': float(-np.log(np.maximum((1-g)*d['pi']+g*d['pf'], 1e-300)).mean())}


def rank(metrics): return metrics['exact'], -metrics['harmed'], -metrics['nll']


def vector_rule(d, threshold, smoothness, age_scale, strength):
    x = d['x']; sigmoid = lambda v: 1/(1+np.exp(-np.clip(v, -40., 40.)))
    overlap = sigmoid((x[:, 24]-np.log(threshold))/smoothness)
    ledger = sigmoid((np.log(6.)-x[:, 7])/smoothness)*np.where(x[:, 8] > 0, .02, 1.)
    observed = x[:, 1]*np.expm1(x[:, 2]); months = np.expm1(x[:, 3])
    return force_history(strength*overlap*ledger*np.minimum(1., observed/6.)*np.exp(-np.maximum(0, months-1)/age_scale), d)


def tune_rule(d):
    trials = []; best = None
    for threshold, smoothness, age, strength in itertools.product(
        (.0001, .001, .01, .03, .1, .3, .9), (.3, .5, 1., 1.5, 3.), (1., 3., 6., 12., 24., 1e6), (.1, .25, .5, .75, 1.)):
        spec = dict(threshold=threshold, smoothness=smoothness, age_scale=age, strength=strength)
        metrics = policy_metrics(vector_rule(d, **spec), d)
        trials.append({**spec, **metrics})
        if best is None or rank(metrics) > rank(best['metrics']): best = {'spec': spec, 'metrics': metrics}
    return best, trials


def tune_transform(raw, d):
    best = None
    for temp, bias, ceiling in itertools.product((.15, .3, .5, 1., 2.), (-2., -1., 0., 1., 2.), (.5, .75, 1.)):
        g = gate_transform(raw, temp, bias)*ceiling; metrics = policy_metrics(g, d)
        if best is None or rank(metrics) > rank(best['metrics']):
            best = {'temperature': temp, 'bias': bias, 'ceiling': ceiling, 'metrics': metrics}
    return best


class NeuralGate(torch.nn.Module):
    def __init__(self, hidden=64):
        super().__init__(); self.net = torch.nn.Sequential(torch.nn.Linear(len(V2_FEATURE_NAMES), hidden),
            torch.nn.SiLU(), torch.nn.Dropout(.1), torch.nn.Linear(hidden, hidden//2), torch.nn.SiLU(), torch.nn.Linear(hidden//2, 1))
    def forward(self, x): return self.net(x).squeeze(-1).sigmoid()


def fit_neural(train, val, hidden, objective, positive_weight, seed):
    torch.manual_seed(seed)
    mean = train['x'].mean(0); std = np.maximum(train['x'].std(0), .001)
    normalize = lambda d: torch.tensor(np.clip((d['x']-mean)/std, -8., 8.), dtype=torch.float32)
    x = normalize(train); vx = normalize(val)
    low = torch.tensor(train['lo'], dtype=torch.float32); high = torch.tensor(train['hi'], dtype=torch.float32)
    feasible = torch.tensor(train['feasible'], dtype=torch.float32)
    help_case = (~train['image_correct']) & train['feasible']
    weights = torch.tensor(np.where(help_case, positive_weight, 1.)*train['actionable']*train['feasible'], dtype=torch.float32)
    pi = torch.tensor(train['pi'], dtype=torch.float32).clamp_min(1e-30)
    pf = torch.tensor(train['pf'], dtype=torch.float32).clamp_min(1e-30)
    has = torch.tensor(train['has_history'], dtype=torch.float32)
    model = NeuralGate(hidden); optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
    best = None; patience = 0; log = []
    for epoch in range(120):
        model.train()
        for batch in torch.randperm(len(x)).split(512):
            optimizer.zero_grad(); g = model(x[batch])*has[batch]
            nll = -((1-g)*pi[batch]+g*pf[batch]).clamp_min(1e-30).log().mean()
            interval_loss = ((torch.relu(low[batch]+.02-g)**2+torch.relu(g-high[batch]+.02)**2)*weights[batch]).sum()/weights[batch].sum().clamp_min(1.)
            loss = nll if objective == 'nll' else interval_loss+.03*nll
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.); optimizer.step()
        model.eval()
        with torch.inference_mode(): raw = model(vx).numpy()
        metrics = policy_metrics(raw, val); log.append({'epoch': epoch+1, **metrics})
        if best is None or rank(metrics) > rank(best['metrics']):
            best = {'metrics': metrics, 'epoch': epoch+1, 'state': copy.deepcopy(model.state_dict())}; patience = 0
        else: patience += 1
        if patience >= 20: break
    model.load_state_dict(best['state']); model.eval()
    with torch.inference_mode(): raw = model(vx).numpy()
    return model, raw, {'hidden': hidden, 'objective': objective, 'positive_weight': positive_weight, 'seed': seed,
                        'mean': mean.tolist(), 'std': std.tolist(), 'best_epoch': best['epoch'], 'training_log': log}


def train_all(args):
    from catboost import CatBoostClassifier, CatBoostRegressor
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    if (out/'selection.json').exists(): raise ValueError('Selection already frozen; use a new experiment directory for further tuning')
    previous = json.loads(Path('runs/learned_history_gate/calibration.json').read_text())
    temperature = previous['ocr_temperature']; train, audit = build_train(out, temperature, args.augment)
    val, val_rows = validation_data(out/'data', temperature)
    print(f'Train {len(train["x"])} variants, validation {len(val["x"])}; oracle {val["feasible"].mean():.4f}', flush=True)
    rule, trials = tune_rule(val)
    (out/'rule_search.json').write_text(json.dumps({'selected': rule, 'trials': trials}, indent=2))
    teacher = vector_rule(train, **rule['spec'])
    actionable = train['actionable'] & train['feasible']; vaction = val['actionable'] & val['feasible']
    y = ((~train['image_correct']) & train['feasible']).astype(int)
    vy = ((~val['image_correct']) & val['feasible']).astype(int)
    candidates = []; raw_predictions = {}; models = {}
    def record(name, raw, meta):
        transform = tune_transform(raw, val)
        spec = {'name': name, 'meta': meta, 'transform': transform, 'validation': transform['metrics']}
        candidates.append(spec); raw_predictions[name] = raw
        print(f'{name}: validation {transform["metrics"]}', flush=True)
    for depth, cost in itertools.product((3, 5, 7), (1., 2., 4.)):
        name = f'boost_class_d{depth}_c{cost:g}'
        weights = np.where(y[actionable] == 1, cost, 1.)
        model = CatBoostClassifier(iterations=600, depth=depth, learning_rate=.04, l2_leaf_reg=8,
                                   loss_function='Logloss', random_seed=17, thread_count=4, verbose=False, allow_writing_files=False)
        model.fit(train['x'][actionable], y[actionable], sample_weight=weights,
                  eval_set=(val['x'][vaction], vy[vaction]), early_stopping_rounds=80, verbose=False)
        raw = model.predict_proba(val['x'])[:, 1]; model.save_model(str(out/f'{name}.cbm'))
        models[name] = model; record(name, raw, {'kind': 'classifier', 'depth': depth, 'positive_weight': cost, 'iterations': model.tree_count_})
    # Distillation initializes behavior from the tuned rule, then corrects it with exact counterfactual labels.
    target = teacher.copy()
    good = train['feasible']; target[good] = np.clip(target[good], train['lo'][good]+.03, train['hi'][good]-.03)
    target = np.clip(target, 0., 1.)
    # Degenerate intervals have no safe margin; use their midpoint.
    narrow = good & (train['hi']-train['lo'] < .06); target[narrow] = (train['hi'][narrow]+train['lo'][narrow])/2
    for depth, cost in itertools.product((4, 6, 8), (1., 4.)):
        name = f'boost_reg_d{depth}_c{cost:g}'
        weights = np.where(actionable, np.where(y == 1, cost*4., 4.), .2)
        model = CatBoostRegressor(iterations=700, depth=depth, learning_rate=.04, l2_leaf_reg=8,
                                  loss_function='RMSE', random_seed=37, thread_count=4, verbose=False, allow_writing_files=False)
        model.fit(train['x'], target, sample_weight=weights)
        raw = np.clip(model.predict(val['x']), 1e-7, 1-1e-7); model.save_model(str(out/f'{name}.cbm'))
        models[name] = model; record(name, raw, {'kind': 'regressor', 'depth': depth, 'positive_weight': cost, 'iterations': model.tree_count_, 'teacher': 'rule_distillation_plus_truth_intervals'})
    for hidden, objective, cost, seed in [(32, 'nll', 1., 17), (64, 'interval', 1., 17),
                                          (64, 'interval', 2., 37), (128, 'interval', 4., 57)]:
        name = f'neural_{objective}_h{hidden}_c{cost:g}'
        model, raw, meta = fit_neural(train, val, hidden, objective, cost, seed)
        torch.save({'state_dict': model.state_dict(), **meta}, out/f'{name}.pt')
        models[name] = model; record(name, raw, {'kind': 'neural', **meta})
    # Learned-only ensembles: no rule predictions are mixed into the output.
    top = sorted(candidates, key=lambda c: rank(c['validation']), reverse=True)[:5]
    for count in (2, 3, 5):
        names = [x['name'] for x in top[:count]]
        raw = np.mean([raw_predictions[name] for name in names], axis=0)
        record(f'ensemble_{count}', raw, {'kind': 'ensemble', 'members': names})
    selected = max(candidates, key=lambda c: rank(c['validation']))
    selection = {'selected': selected, 'candidates': candidates, 'rule_retuned': rule,
                 'rule_previous': {k:v for k,v in previous['rules']['posterior'].items() if k != 'validation_exact'},
                 'ocr_temperature': temperature, 'feature_names': V2_FEATURE_NAMES, 'training_audit': audit,
                 'training_manifest_sha256': sha256(out/'train_manifest.json'),
                 'validation_sha256': sha256(out/'data/validation.manifest.json'),
                 'model_sha256': {path.name: sha256(path) for path in sorted(list(out.glob('*.cbm'))+list(out.glob('*.pt')))},
                 'frozen_before_final_generation': True,
                 'final_protocol': {'test': {'rooms': 4096, 'families': '12 trained families, balanced severities'},
                                    'unseen': {'rooms': 2048, 'families': '4 previously untrained corruption mechanisms'}},
                 'checkpoints': json.loads(Path('runs/learned_history_gate/data/manifest.json').read_text())['checkpoints']}
    (out/'selection.json').write_text(json.dumps(selection, indent=2))
    print(f'FROZEN {selected["name"]}: {selected["validation"]}; rule {rule["metrics"]}', flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--output', default='runs/history_gate_v2'); p.add_argument('--augment', type=int, default=3)
    args = p.parse_args(); torch.set_num_threads(4); train_all(args)


if __name__ == '__main__': main()
