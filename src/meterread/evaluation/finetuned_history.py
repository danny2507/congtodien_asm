"""Reuse the same simulated ledgers to compare three calibrated SR variants."""
from __future__ import annotations
from meterread.paths import PROJECT_ROOT
import argparse
import csv
import json
from pathlib import Path
import shutil
import numpy as np
import torch
from meterread.preprocessing.images import sha256
from meterread.evaluation.real_history import evaluate
from meterread.evaluation.finetuned_sr import METHODS

ROOT=PROJECT_ROOT


def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--run',default='runs/realesrgan_finetune')
    p.add_argument('--evaluation');p.add_argument('--output');args=p.parse_args(argv);torch.set_num_threads(4)
    run=Path(args.run);source=Path(args.evaluation) if args.evaluation else run/'evaluation'
    out=Path(args.output) if args.output else run/'history_evaluation'
    if out.exists():raise ValueError('History output already exists')
    manifest=json.loads((source/'real_logits_manifest.json').read_text())
    if sha256(source/'real_logits.npz')!=manifest['sha256']:raise ValueError('Image logits changed')
    if sha256(source/'evaluation_plan.json')!=manifest['evaluation_plan_sha256']:raise ValueError('Image evaluation plan changed')
    image_plan=json.loads((source/'evaluation_plan.json').read_text())
    for branch in METHODS[1:]:
        if sha256(run/f'{branch}.pt')!=image_plan['checkpoints'][branch]['sha256']:raise ValueError('Fine-tuned SR changed')
    actual=ROOT/'data/processed/real_attacks'
    if sha256(actual/'manifest.jsonl')!=manifest['attack_manifest_sha256']:raise ValueError('Attack dataset changed')
    cases=[json.loads(l) for l in (actual/'manifest.jsonl').read_text().splitlines()]
    by_id={c['case_id']:c for c in cases};npz=np.load(source/'real_logits.npz');flat=npz['logits'];offsets=npz['offsets']
    selected=[i for i,id in enumerate(manifest['case_ids']) if by_id[id]['attack'] in ('baseline','combined')]
    cases=[by_id[manifest['case_ids'][i]] for i in selected]
    if len(cases)!=708:raise ValueError('Full real-image ablation required')
    scores=np.stack([flat[offsets[i]:offsets[i+1]].transpose(1,0,2,3) for i in selected])
    prior_run=ROOT/'runs/real_history';history_manifest=json.loads((prior_run/'histories_manifest.json').read_text())
    if sha256(prior_run/'histories.jsonl')!=history_manifest['sha256']:raise ValueError('Original histories changed')
    histories=[json.loads(l) for l in (prior_run/'histories.jsonl').read_text().splitlines()]
    if len(histories)!=2832:raise ValueError('Expected unchanged 2832 simulated histories')
    plan=json.loads((prior_run/'protocol.json').read_text());calibration=source/'calibration.json'
    plan.update({'branches':METHODS,'image_calibration_path':str(calibration.resolve().relative_to(ROOT)),
                 'image_calibration_sha256':sha256(calibration),'image_calibration_source':'Same 192 glyph/render validation cases for all three SR variants; no real labels fitted',
                 'source_histories_sha256':history_manifest['sha256'],'source_history_protocol_sha256':sha256(prior_run/'protocol.json'),
                 'source_image_evaluation_plan_sha256':manifest['evaluation_plan_sha256'],
                 'expected_prediction_rows':len(cases)*24*2*len(METHODS)*len(plan['policies']),
                 'code_sha256':{name:sha256(ROOT/name) for name in ['src/meterread/evaluation/finetuned_history.py','src/meterread/evaluation/real_history.py']}})
    out.mkdir(parents=True);(out/'protocol.json').write_text(json.dumps(plan,indent=2))
    shutil.copyfile(prior_run/'histories.jsonl',out/'histories.jsonl')
    (out/'histories_manifest.json').write_text(json.dumps({'sha256':sha256(out/'histories.jsonl'),
               'source_sha256':history_manifest['sha256'],'histories':len(histories),'regenerated':False},indent=2))
    refs={}
    with (source/'details.csv').open(newline='',encoding='utf-8') as f:
        for row in csv.DictReader(f):
            if row['attack'] in ('baseline','combined'):refs[row['case_id'],f'{row["method"]}_{row["frames"]}frame']=row['prediction']
    temperatures=json.loads(calibration.read_text())['temperatures']
    evaluate(out,cases,histories,scores,plan,branches=METHODS,temperatures=temperatures,reference_predictions=refs)
    audit=json.loads((out/'verification.json').read_text());audit.update({'original_histories_reused_unchanged':True,
         'all_three_sr_variants_calibrated_on_same_validation':True,'fine_tuned_checkpoints_unchanged':True})
    (out/'verification.json').write_text(json.dumps(audit,indent=2))


if __name__=='__main__':main()
