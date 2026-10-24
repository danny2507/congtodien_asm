"""Report frozen-model comparisons on independently generated final rooms."""
from __future__ import annotations
import csv
import json
import argparse
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from .report_history_gate import paired_interval


def comparison(rows, selected, reference):
    result=paired_interval(rows,selected,reference)
    pairs={}
    for row in rows:
        if row['method'] in (selected,reference):pairs.setdefault(row['id'],{})[row['method']]=row['exact']=='True'
    wins=sum(p[selected] and not p[reference] for p in pairs.values())
    losses=sum(p[reference] and not p[selected] for p in pairs.values())
    result.update(paired_wins=wins,paired_losses=losses,
                  one_sided_exact_mcnemar_p=float(binomtest(wins,wins+losses,.5,alternative='greater').pvalue) if wins+losses else 1.)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--run',default='runs/history_gate_v2')
    parser.add_argument('--output',default='reports/2026-10-15_RESULTS_LEARNED_GATE_V2.md');args=parser.parse_args(argv)
    root=Path(args.run);sel=json.loads((root/'selection.json').read_text());name=sel['selected']['name']
    tables={};intervals={};lookup={}
    for split in ('test','unseen'):
        table=json.loads((root/f'{split}_summary.json').read_text())['summary'];tables[split]=table
        lookup[split]={r['method']:r for r in table if r['scenario']=='ALL'}
        with (root/f'{split}_details.csv').open(newline='') as f:rows=list(csv.DictReader(f))
        intervals[split]=[comparison(rows,name,other) for other in ('rule_previous','rule_retuned','image_only','learned_v1')]
    goal={}
    for split,values in intervals.items():
        goal[split]={r['b']:{'observed_gain':r['difference_percentage_points']>0,
                             'positive_95_interval':r['paired_bootstrap_95_interval'][0]>0,
                             **r} for r in values}
    intro=(f'Primary model **{name}** was promoted after the first V2 study and frozen before generating this independent confirmation set. The first study is development evidence for this model-family choice; no weights, gate calibration or rule parameters were updated.'
           if 'promotion' in sel else f'Primary model **{name}** was selected on 2,048 fresh validation rooms, then frozen before generating any final test labels.')
    lines=['# Candidate-aware learned soft history gate — final evaluation','',
           intro+' All comparisons below use the same frozen SR/OCR, image inputs and OCR temperature.','',
           '## Result at a glance','',
           '| Final split | Rooms | Previous soft rule | Retuned soft rule | Selected learned soft gate | Learned correct→wrong |',
           '|---|---:|---:|---:|---:|---:|']
    for split in ('test','unseen'):
        tab=lookup[split];r=tab[name]
        lines.append(f'| {split} | {r["n"]} | {100*tab["rule_previous"]["exact_accuracy"]:.2f}% | {100*tab["rule_retuned"]["exact_accuracy"]:.2f}% | {100*r["exact_accuracy"]:.2f}% | {r["harmed_n"]} |')
    if 'promotion' in sel:
        lines+=['',
                'The promoted boosted gate improves exact reading over the previous published rule on both independently generated confirmation sets; both paired 95% intervals exclude zero. It also improves over the stronger retuned rule on the main test. Its stress-set gain over the retuned rule is small and that interval includes zero.',
                'The first V2 study selected an MLP as the overall validation winner; that MLP lost to the rule on untrained families. The boosted family was a predeclared secondary comparison, selected within its family on validation. Its first-study results motivated this separate confirmation, whose labels were generated only after promotion. No claim treats first-study test outcomes as an untouched holdout after promotion.',
                'Outperformance here means exact-reading accuracy, not dominance of every metric: stress MAE is slightly higher than the retuned rule, and the fixed .95 acceptance diagnostic has more wrong accepted readings. The output still requires a separately validated acceptance policy.']
    scope=('The stress families were not used for fitting weights but were seen during model-family selection in the first V2 study; this confirmation is fresh rooms, not completely unseen families for the entire development process.' if 'promotion' in sel else 'The unseen families were not used for training or selecting any V2 model.')
    lines+=['','These are simulated five-integer-wheel exact-reading results. The new test has 12 known history families; the stress split contains four weight-fitting-untrained corruption mechanisms. It is not real-meter evidence.',scope,'',
            '## What changed','',
            '- 89 observable features expose the competing image/history readings, changed wheel confidence, gate crossing point, prior quantiles and marginal disagreement. No truth or scenario label enters inference features.',
            '- Train has 25,553 original/counterfactual histories from 7,168 development source rooms. Counterfactuals include coherent offsets, missing tails, last-entry jumps and independently simulated valid ledgers consistent with the same training reading.',
            '- Old published test/OOD records are development training in this round. Their old percentages are not reused as held-out evidence.',
            '- Tested 15 boosted policies, four neural policies and three learned-only ensembles, with validation-only gate calibration. Selected model and ablation comparisons were locked before final generation.',
            '- The rule baseline was also retuned on the same new validation, searching 1,050 configurations. The previous published soft rule is reported separately.',
            '- Interval-based supervision was tested alongside reading NLL. Exact feasible gate intervals are derived from training truth only; the selected objective and architecture are listed below.',
            '',f'Selected architecture/objective: `{sel["selected"]["meta"]["kind"]}` / `{sel["selected"]["meta"].get("objective","counterfactual classification")}`.',
            f'Validation-selected soft transform: `{json.dumps(sel["selected"]["transform"],sort_keys=True)}`. The output remains continuous; missing history forces g=0.','',
            'Fusion: `P_final = (1−g) P_image + g P_image+history`. The history expert has an outlier component, so unrelated history can have negligible effective influence even with nonzero raw g.','',
            '## Full aggregate metrics','']
    for split in ('test','unseen'):
        lines += [f'### {split}','','| Method | Exact % | MAE kWh | NLL | ECE | Harmed | Corrected | Accepted .95 / wrong |',
                  '|---|---:|---:|---:|---:|---:|---:|---|']
        for method,r in sorted(lookup[split].items()):
            label='**'+method+'**' if method==name else method
            lines.append(f'| {label} | {100*r["exact_accuracy"]:.2f} | {r["mae_kwh"]:.2f} | {r["nll"]:.3f} | {r["ece"]:.3f} | {r["harmed_n"]} | {r["corrected_n"]} | {r["accepted_n"]} / {r["accepted_wrong_n"]} |')
    lines+=['','## Paired confidence intervals','','5,000 paired bootstrap resamples by independent final room. The exact one-sided McNemar test uses only paired discordances. Intervals/p-values are not adjusted for all secondary comparisons.','',
            '| Split | Selected learned minus reference | Gain, percentage points | 95% interval | Paired wins / losses | Exact p |','|---|---|---:|---|---:|---:|']
    for split,rows in intervals.items():
        for r in rows:
            lo,hi=r['paired_bootstrap_95_interval']
            lines.append(f'| {split} | {r["b"]} | {r["difference_percentage_points"]:+.3f} | [{lo:+.3f}, {hi:+.3f}] | {r["paired_wins"]} / {r["paired_losses"]} | {r["one_sided_exact_mcnemar_p"]:.5g} |')
    lines+=['','## Scenario breakdown','','| Split | Family | Method | N | Exact % | Harmed | Corrected |','|---|---|---|---:|---:|---:|---:|']
    for split,table in tables.items():
        for r in table:
            if r['scenario']=='ALL' or r['method'] not in (name,'rule_retuned','rule_previous'):continue
            lines.append(f'| {split} | {r["scenario"]} | {r["method"]} | {r["n"]} | {100*r["exact_accuracy"]:.2f} | {r["harmed_n"]} | {r["corrected_n"]} |')
    lines+=['','## Audit and reproduction','',
            '- Final generator records both selection and evaluation-plan SHA256 before producing final labels. Evaluator refuses changed models/plans and refuses accidental repeat evaluation.',
            '- Final rooms have a new seed namespace, separate from development, validation and previously reported experiments.',
            '- Deployment: `python -m meterread.inference.history_gate_v2 --frames <five crops> --history <observed_history.json>`.',
            '- The .95 acceptance column is a diagnostic, not an independently calibrated field acceptance policy.',
            '- CatBoost is an optional project dependency; its [official classifier API](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier) supplies probability predictions. A sigmoid calibration and a validation-selected ceiling convert them into a continuous soft gate.',
            '', '```powershell', '.venv/Scripts/python.exe -m meterread.datasets.history --split validation --count 2048',
            '.venv/Scripts/python.exe -m meterread.training.history_gate_v2',
            '.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --freeze-plan',
            '.venv/Scripts/python.exe -m meterread.datasets.history --split test --count 4096',
            '.venv/Scripts/python.exe -m meterread.datasets.history --split unseen --count 2048',
            '.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --split test',
            '.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --split unseen',
            '.venv/Scripts/python.exe -m meterread.reporting.report_history_gate_v2','```','',
            'Completed split generation/selection/evaluation is protected from accidental overwrites. Use a new output/run directory for a new experiment. Run artifacts: `runs/history_gate_v2/`.']
    if 'promotion' in sel:
        # Replace round-A commands with the actual independent-confirmation protocol.
        start=lines.index('```powershell');end=lines.index('```',start+1)
        lines[start+1:end]=['.venv/Scripts/python.exe -m meterread.analysis.freeze_gate_confirmation',
                           '.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --freeze-plan --primary-only',
                           '.venv/Scripts/python.exe -m meterread.datasets.history --split test --count 8192 --seed-version 2026101603 --output runs/history_gate_confirmed/data',
                           '.venv/Scripts/python.exe -m meterread.datasets.history --split unseen --count 4096 --seed-version 2026101603 --output runs/history_gate_confirmed/data',
                           '.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --split test',
                           '.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --split unseen',
                           '.venv/Scripts/python.exe -m meterread.reporting.report_history_gate_v2 --run runs/history_gate_confirmed --output reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md']
        lines.append('The original V2 study must finish first. Confirmation artifacts: `runs/history_gate_confirmed/`; frozen training histories remain in `runs/history_gate_v2/train_histories.jsonl`.')
    Path(args.output).write_text('\n'.join(lines)+'\n',encoding='utf-8')
    prefix='history_gate_confirmed' if 'promotion' in sel else 'history_gate_v2'
    Path(f'artifacts/{prefix}_intervals.json').write_text(json.dumps(intervals,indent=2))
    Path(f'artifacts/{prefix}_goal_check.json').write_text(json.dumps(goal,indent=2))
    full='# Full project results\n\nEach section has its own evaluation protocol.\n\n'
    for path in ('reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md','reports/2026-10-15_RESULTS_LEARNED_GATE_V2.md','reports/2026-10-15_RESULTS_LEARNED_GATE.md','reports/2026-10-15_RESULTS_BASELINES.md','reports/2026-10-14_RESULTS_SR.md','reports/2026-10-14_RESULTS.md'):
        if Path(path).exists():full+=Path(path).read_text(encoding='utf-8')+'\n\n'
    Path('reports/2026-10-14_FULL_RESULTS.md').write_text(full,encoding='utf-8')
    print(json.dumps(goal,indent=2))


if __name__=='__main__':main()
