"""Freeze secondary comparisons, then evaluate each fresh final split once."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from .data_history_gate_v2 import load_split
from .evaluate_sr import sha256
from .history.gate import fusion_map, rule_soft, predict_gate, load_gate
from .history.gate_v2 import candidate_features, gate_transform, V2_FEATURE_NAMES
from .train_history_gate import prepare, summarize, nll_for
from .train_history_gate_v2 import NeuralGate, rank


def freeze_plan(root,primary_only=False):
    if (root/'evaluation_plan.json').exists(): raise ValueError('Comparison plan already frozen')
    selection = json.loads((root/'selection.json').read_text())
    candidates = selection['candidates']
    neural = max([c for c in candidates if c['meta']['kind']=='neural'], key=lambda c: rank(c['validation']))
    boosted = max([c for c in candidates if c['meta']['kind'] in ('classifier', 'regressor')], key=lambda c: rank(c['validation']))
    plan = {'selection_sha256': sha256(root/'selection.json'),
            'learned': [selection['selected']['name']] if primary_only else list(dict.fromkeys([selection['selected']['name'], neural['name'], boosted['name']])),
            'baseline': ['image_only', 'rule_previous', 'rule_retuned', 'learned_v1'],
            'purpose': 'Primary selected learned policy plus validation-selected neural/boosted ablations; no final-label model selection.'}
    (root/'evaluation_plan.json').write_text(json.dumps(plan, indent=2)); print(json.dumps(plan, indent=2))


def raw_model_prediction(root, name, x, specs, cache):
    if name in cache: return cache[name]
    spec = specs[name]; kind = spec['meta']['kind']
    if kind == 'ensemble':
        raw = np.mean([raw_model_prediction(root, member, x, specs, cache) for member in spec['meta']['members']], axis=0)
    elif kind == 'neural':
        ck = torch.load(root/f'{name}.pt', map_location='cpu', weights_only=True)
        model = NeuralGate(ck['hidden']); model.load_state_dict(ck['state_dict']); model.eval()
        features = np.clip((x-np.asarray(ck['mean']))/np.asarray(ck['std']), -8., 8.)
        with torch.inference_mode(): raw = model(torch.tensor(features, dtype=torch.float32)).numpy()
    else:
        from catboost import CatBoostClassifier, CatBoostRegressor
        model = CatBoostClassifier() if kind == 'classifier' else CatBoostRegressor()
        model.load_model(str(root/f'{name}.cbm'))
        raw = model.predict_proba(x)[:, 1] if kind == 'classifier' else np.clip(model.predict(x), 1e-7, 1-1e-7)
    cache[name] = raw; return raw


def predict_v2(root, selection, name, evidences):
    if selection['feature_names'] != V2_FEATURE_NAMES: raise ValueError('Feature schema mismatch')
    x = np.stack([candidate_features(e) for e in evidences])
    specs = {c['name']: c for c in selection['candidates']}
    raw = raw_model_prediction(root, name, x, specs, {})
    transform = specs[name]['transform']
    g = gate_transform(raw, transform['temperature'], transform['bias'])*transform['ceiling']
    return np.where([e.has_history for e in evidences], g, 0.)


def evaluate(root, split):
    output = root/f'{split}_summary.json'
    if output.exists(): raise ValueError('Final split already evaluated; preserve results and use a new holdout for further tuning')
    plan = json.loads((root/'evaluation_plan.json').read_text()); selection = json.loads((root/'selection.json').read_text())
    if sha256(root/'selection.json') != plan['selection_sha256']: raise ValueError('Selection changed after freeze')
    manifest = json.loads((root/'data'/f'{split}.manifest.json').read_text())
    if manifest['selection_sha256_before_generation'] != plan['selection_sha256']: raise ValueError('Final data generated before this selection')
    if manifest['evaluation_plan_sha256_before_generation'] != sha256(root/'evaluation_plan.json'): raise ValueError('Final comparison plan changed')
    for name, digest in selection['model_sha256'].items():
        if sha256(root/name) != digest: raise ValueError('Frozen model changed')
    for name, digest in selection['checkpoints'].items():
        if sha256(Path('runs/sr_joint_mixed')/name) != digest: raise ValueError('SR/OCR changed')
    rows, logits = load_split(root/'data', split)
    records = prepare(rows, logits, selection['ocr_temperature']); evidence = [r['evidence'] for r in records]
    gates = {'image_only': np.zeros(len(rows)),
             'rule_previous': np.array([rule_soft(e, **selection['rule_previous']) for e in evidence]),
             'rule_retuned': np.array([rule_soft(e, **selection['rule_retuned']['spec']) for e in evidence])}
    old, ck = load_gate('runs/learned_history_gate/gate.pt')
    gates['learned_v1'] = predict_gate(evidence, old, ck)
    for name in plan['learned']: gates[name] = predict_v2(root, selection, name, evidence)
    details = []
    for method, gs in gates.items():
        for r, g in zip(records, gs):
            e = r['evidence']; row = r['row']; value, confidence = fusion_map(e, g)
            details.append({'id': row['id'], 'scenario': row['scenario'], 'level': row['level'], 'method': method,
                            'truth': row['truth_kwh'], 'prediction': value, 'exact': value==row['truth_kwh'],
                            'abs_error_kwh': abs(value-row['truth_kwh']), 'confidence': confidence, 'gate': float(g),
                            'nll': nll_for(r, g, 'posterior'), 'harmed': e.image_value==row['truth_kwh'] and value!=row['truth_kwh'],
                            'corrected': e.image_value!=row['truth_kwh'] and value==row['truth_kwh']})
    with (root/f'{split}_details.csv').open('w', newline='', encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
    result={'split':split,'n':len(rows),'selected_method':selection['selected']['name'],
            'selection_sha256':plan['selection_sha256'],'summary':summarize(details)}
    output.write_text(json.dumps(result,indent=2))
    for r in result['summary']:
        if r['scenario']=='ALL': print(r,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/history_gate_v2')
    p.add_argument('--freeze-plan',action='store_true');p.add_argument('--primary-only',action='store_true');p.add_argument('--split',choices=['test','unseen'])
    args=p.parse_args();torch.set_num_threads(4)
    if args.freeze_plan: freeze_plan(Path(args.run),args.primary_only)
    elif args.split: evaluate(Path(args.run),args.split)
    else: p.error('Choose --freeze-plan or --split')


if __name__=='__main__':main()
