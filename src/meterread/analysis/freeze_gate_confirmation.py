"""Promote an already frozen boosted candidate to a new confirmation study.

Round-A outcomes are development evidence for this choice. No weights, gate
calibration, baseline parameters or sample sizes change after this freeze.
"""
import json
from pathlib import Path
import shutil
import hashlib


def main(argv=None):
    old=Path('runs/history_gate_v2');new=Path('runs/history_gate_confirmed')
    if new.exists():raise ValueError('Confirmation directory already exists')
    s=json.loads((old/'selection.json').read_text())
    candidates=[c for c in s['candidates'] if c['meta']['kind'] in ('classifier','regressor')]
    selected=max(candidates,key=lambda c:(c['validation']['exact'],-c['validation']['harmed'],-c['validation']['nll']))
    new.mkdir();(new/'data').mkdir()
    for filename,digest in s['model_sha256'].items():
        path=old/filename
        if hashlib.sha256(path.read_bytes()).hexdigest()!=digest:raise ValueError('Source model changed')
        shutil.copy2(path,new/filename)
    s['selected']=selected;s['data_seed_version']=2026101603
    s['final_protocol']={'test':{'rooms':8192,'families':'12 known families; fresh independent confirmation rooms'},
                         'unseen':{'rooms':4096,'families':'4 untrained weight-fitting families, previously viewed for model-family selection; fresh stress confirmation rooms'}}
    s['promotion']={'source_selection_sha256':hashlib.sha256((old/'selection.json').read_bytes()).hexdigest(),
                    'reason':'Best boosted family was preselected on validation in round A; round-A final results motivated confirmation of that already frozen model.',
                    'source_test_summary_sha256':hashlib.sha256((old/'test_summary.json').read_bytes()).hexdigest(),
                    'source_unseen_summary_sha256':hashlib.sha256((old/'unseen_summary.json').read_bytes()).hexdigest(),
                    'model_updates':False,'gate_calibration_updates':False,'rule_updates':False,
                    'confirmation_sample_sizes_fixed_before_generation':True}
    (new/'selection.json').write_text(json.dumps(s,indent=2))
    print('Frozen confirmation model',selected['name'],'8192 + 4096 new rooms; no retraining.')


if __name__=='__main__':main()
