"""Audit paired image/history baselines without fitting or selecting any model.

Reuses frozen per-ID predictions and cached logits. Adds the history-only MAP
and g=1 fusion on the same confirmation rooms, plus history-only baselines on
the real-photo/history pairs. Full per-case audit is written under runs/;
compact provenance/metrics for the teacher report are written under artifacts/.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from meterread.history.prior import ConsumptionPrior, history_only_map
from meterread.history.sim import ObservedHistory
from meterread.history.gate import fusion_map, make_evidence
from meterread.paths import PROJECT_ROOT
from meterread.reporting.report_history_gate_v2 import comparison


def read_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_predictions(rows, predictions):
    """Join on unique IDs and check labels; never align CSV row positions."""
    expected = {r['id']: r for r in rows}
    if len(expected) != len(rows):
        raise ValueError('Duplicate source ID')
    methods = defaultdict(dict)
    for r in predictions:
        key, method = r['id'], r['method']
        if key not in expected or key in methods[method]:
            raise ValueError('Unknown or duplicate prediction ID')
        if int(r['truth']) != int(expected[key]['truth_kwh']):
            raise ValueError('Truth mismatch')
        if (str(r['scenario']) != str(expected[key]['scenario']) or
                int(r['level']) != int(expected[key]['level'])):
            raise ValueError('Scenario/attack mismatch')
        if (r['exact'] == 'True') != (int(r['prediction']) == int(r['truth'])):
            raise ValueError('Cached exact flag mismatch')
        methods[method][key] = r
    if not methods or any(set(v) != set(expected) for v in methods.values()):
        raise ValueError('Methods do not cover identical IDs')
    return dict(methods)


def score(predictions, truths):
    predictions, truths = list(predictions), list(truths)
    if len(predictions) != len(truths) or not truths:
        raise ValueError('Need paired, nonempty predictions and truths')
    returned = sum(v is not None for v in predictions)
    correct = sum(v is not None and int(v) == int(t) for v, t in zip(predictions, truths))
    return {'n': len(truths), 'returned_n': returned, 'correct_n': correct,
            'exact_accuracy': correct / len(truths), 'coverage': returned / len(truths),
            'exact_accuracy_when_returned': correct / returned if returned else None}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def confirmation(root, output):
    selection = json.loads((root / 'selection.json').read_text())
    selected = selection['selected']['name']
    result, provenance = {}, {}
    model = ConsumptionPrior()
    for split in ('test', 'unseen'):
        source = root / 'data' / f'{split}.jsonl'
        rows = [json.loads(line) for line in source.read_text().splitlines()]
        csv_path = root / f'{split}_details.csv'
        predictions = read_rows(csv_path)
        methods = pair_predictions(rows, predictions)
        manifest = json.loads((root / 'data' / f'{split}.manifest.json').read_text())
        logits_path = root / 'data' / f'{split}.npz'
        assert digest(source) == manifest['jsonl_sha256']
        assert digest(logits_path) == manifest['logits_sha256']
        cache = np.load(logits_path)
        # Generator stored logits in JSONL order; both hashes are locked above.
        # Check every reconstructed image prediction against its CSV ID below.
        logits = torch.tensor(cache['logits'])
        probs = (logits.sum(1) / selection['ocr_temperature']).softmax(-1).numpy()
        assert probs.shape == (len(rows), 5, 10)
        audit, forecasts, always = [], [], []
        for row, probability in zip(rows, probs):
            hist = ObservedHistory(**row['history'])
            prior = model(hist)
            forecast = history_only_map(prior, 5)
            evidence = make_evidence(probability, hist, precomputed_prior=prior)
            image = methods['image_only'][row['id']]
            assert evidence.image_value == int(image['prediction'])
            fused, _ = fusion_map(evidence, 1.)
            forecasts.append(forecast); always.append(fused)
            audit.append({'id': row['id'], 'scenario': row['scenario'], 'level': row['level'],
                          'truth': row['truth_kwh'], 'last_observed': hist.last[0] if hist.last else None,
                          'history_only': forecast, 'image_only': evidence.image_value,
                          'always_history': fused,
                          **{m: int(v[row['id']]['prediction']) for m, v in methods.items() if m != 'image_only'}})
        truths = [r['truth_kwh'] for r in rows]
        scores = {m: score([int(v[r['id']]['prediction']) for r in rows], truths) for m, v in methods.items()}
        scores['history_only'] = score(forecasts, truths)
        scores['always_history'] = score(always, truths)
        image_correct = scores['image_only']['correct_n']
        for m, s in scores.items():
            s['gain_over_image_pp'] = 100 * (s['correct_n'] - image_correct) / len(rows)
            if m in methods:
                s['harmed_n'] = sum(methods['image_only'][r['id']]['exact'] == 'True' and
                                    methods[m][r['id']]['exact'] != 'True' for r in rows)
                s['corrected_n'] = sum(methods['image_only'][r['id']]['exact'] != 'True' and
                                       methods[m][r['id']]['exact'] == 'True' for r in rows)
                assert s['correct_n'] == image_correct + s['corrected_n'] - s['harmed_n']
        intervals = {m: comparison(predictions, selected, m)
                     for m in ('image_only', 'rule_previous', 'rule_retuned')}
        result[split] = {'n': len(rows), 'n_digits': 5, 'frames': 5,
                         'selected_method': selected, 'methods': scores, 'comparisons': intervals}
        provenance[split] = {'jsonl_sha256': digest(source), 'logits_sha256': digest(logits_path),
                             'details_sha256': digest(csv_path), 'identical_ids_and_truths': True}
        write_csv(output / f'{split}_paired.csv', audit)
        print(split, json.dumps(scores), flush=True)
    return result, provenance


def real_photos(root, output):
    source = root / 'histories.jsonl'
    histories = {r['history_id']: r for r in map(json.loads, source.read_text().splitlines())}
    forecasts, audit = {}, []
    model = ConsumptionPrior()
    for key, row in histories.items():
        hist = ObservedHistory(**row['history'])
        forecasts[key] = history_only_map(model(hist), len(row['truth']))
        audit.append({'history_id': key, 'dataset': row['dataset'], 'scenario': row['scenario'],
                      'truth': row['truth'], 'last_observed': hist.last[0] if hist.last else None,
                      'history_only': forecasts[key]})
    write_csv(output / 'real_history_only.csv', audit)
    groups, keys = defaultdict(list), defaultdict(set)
    details = root / 'details.csv'
    with details.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            if int(row['frames']) != 5:
                continue
            key = (row['dataset'], row['branch'], row['policy'])
            pair = (row['case_id'], row['history_id'])
            if pair in keys[key]:
                raise ValueError('Duplicate real image/history pair')
            keys[key].add(pair)
            hist = histories[row['history_id']]
            assert hist['source_id'] == row['source_id'] and hist['truth'] == row['truth']
            groups[key].append(row)
    result = {}
    for dataset in ('yamaton', 'quanhui'):
        result[dataset] = {}
        reference = keys[(dataset, 'Joint_nonGAN', 'image_only')]
        for branch in ('Joint_nonGAN', 'RealESRGAN_x2plus'):
            methods = {}
            for (ds, b, policy), rows in groups.items():
                if ds != dataset or b != branch:
                    continue
                assert keys[(ds, b, policy)] == reference
                methods[policy] = score([int(r['prediction']) for r in rows], [int(r['truth']) for r in rows])
                if policy == 'image_only':
                    methods['history_only'] = score([forecasts[r['history_id']] for r in rows],
                                                     [int(r['truth']) for r in rows])
            if not methods:
                raise ValueError(f'Missing branch {branch}')
            result[dataset][branch] = methods
    return result, {'histories_sha256': digest(source), 'details_sha256': digest(details),
                    'identical_image_history_pairs_and_truths': True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('runs/report_matched_history'))
    args = parser.parse_args(argv)
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    confirmed, p1 = confirmation(PROJECT_ROOT / 'runs/history_gate_confirmed', args.output)
    real, p2 = real_photos(PROJECT_ROOT / 'runs/real_history', args.output)
    result = {'history_only_definition': 'argmax H(y) in [0, 10^n); no history/out-of-range -> abstain',
              'accuracy_denominator': 'all matched cases; abstentions count as not correct',
              'confirmation': confirmed, 'real_photos': real,
              'provenance': {'confirmation': p1, 'real_photos': p2},
              'per_case_audit': args.output.as_posix()}
    path = PROJECT_ROOT / 'artifacts/report/matched_history_results.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved', path, flush=True)


if __name__ == '__main__':
    main()
