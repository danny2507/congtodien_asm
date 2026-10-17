"""Freeze secondary comparisons, then evaluate each fresh final split once."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from meterread.datasets.history import load_split
from meterread.preprocessing.images import sha256
from meterread.history.gate import fusion_map, rule_soft, predict_gate, load_gate
from meterread.history.gate_v2 import candidate_features, gate_transform, V2_FEATURE_NAMES
from meterread.training.history_gate import prepare, summarize, nll_for
from meterread.training.history_gate_v2 import rank
from meterread.models.gates import NeuralGate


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


from meterread.history.predictors import raw_model_prediction, predict_v2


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


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/history_gate_v2')
    p.add_argument('--freeze-plan',action='store_true');p.add_argument('--primary-only',action='store_true');p.add_argument('--split',choices=['test','unseen'])
    args=p.parse_args(argv);torch.set_num_threads(4)
    if args.freeze_plan: freeze_plan(Path(args.run),args.primary_only)
    elif args.split: evaluate(Path(args.run),args.split)
    else: p.error('Choose --freeze-plan or --split')


if __name__=='__main__':main()
