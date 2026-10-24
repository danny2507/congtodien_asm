"""Generate a human-reviewable learned-gate report from completed runs."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np


def paired_interval(rows, a, b):
    by_id = {}
    for row in rows:
        if row['method'] in (a, b): by_id.setdefault(row['id'], {})[row['method']] = float(row['exact'] == 'True')
    d = np.array([v[a]-v[b] for v in by_id.values()])
    rng = np.random.default_rng(102026)
    means = np.array([d[rng.integers(len(d), size=len(d))].mean() for _ in range(5000)])
    return {'n': len(d), 'a': a, 'b': b, 'difference_percentage_points': float(d.mean()*100),
            'paired_bootstrap_95_interval': (np.quantile(means, [.025, .975])*100).tolist()}


def main(argv=None):
    run = Path('runs/learned_history_gate')
    cal = json.loads((run/'calibration.json').read_text())
    manifest = json.loads((run/'data'/'manifest.json').read_text())
    selected = cal['selected_method']
    ledger_count = 0
    with (run/'data'/'ledger_months.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['room_id', 'split', 'relative_month', 'month_of_year', 'reading_kwh', 'water_m3'])
        writer.writeheader()
        for split in manifest['counts']:
            for line in (run/'data'/f'{split}.jsonl').read_text().splitlines():
                row = json.loads(line); hist = row['history']; readings = hist['readings']
                for i, reading in enumerate(readings):
                    period = i-len(readings); water = hist['water'] or []
                    writer.writerow({'room_id': row['room_id'], 'split': split, 'relative_month': period,
                                     'month_of_year': (hist['month_of_year']+period)%12 if hist['month_of_year'] is not None else '',
                                     'reading_kwh': reading, 'water_m3': water[i] if i < len(water) else None})
                    ledger_count += 1
    tables = {}; details = {}; intervals = {}
    for split in ('test', 'ood'):
        tables[split] = json.loads((run/f'{split}_summary.json').read_text())['summary']
        with (run/f'{split}_details.csv').open(newline='') as f: details[split] = list(csv.DictReader(f))
        intervals[split] = [paired_interval(details[split], selected, reference) for reference in
                            ('image_only', 'previous_hard_guard', 'rule_soft_posterior')]
    overall = {split: {r['method']: r for r in table if r['scenario'] == 'ALL'} for split, table in tables.items()}
    lines = ['# Learned and soft history gates', '',
             f'Completed experiment with {sum(manifest["counts"].values()):,} independently seeded simulated room records. SR and OCR remain frozen.', '',
             f'Validation selected **{selected}** among learned variants before inspecting test or OOD labels. Gate output is a learned expert weight, not a probability that the ledger is factually correct.', '',
             '## Findings', '',
             f'- ID test: image-only {100*overall["test"]["image_only"]["exact_accuracy"]:.2f}%; previous hard guard {100*overall["test"]["previous_hard_guard"]["exact_accuracy"]:.2f}%; rule soft posterior {100*overall["test"]["rule_soft_posterior"]["exact_accuracy"]:.2f}%; selected learned soft gate {100*overall["test"][selected]["exact_accuracy"]:.2f}%. The learned advantage over the rule soft gate is small and its paired interval includes zero.',
             f'- OOD test: image-only {100*overall["ood"]["image_only"]["exact_accuracy"]:.2f}%; rule soft posterior {100*overall["ood"]["rule_soft_posterior"]["exact_accuracy"]:.2f}%; selected learned gate {100*overall["ood"][selected]["exact_accuracy"]:.2f}%. Learned gating does not win on unseen corruption families.',
             f'- Correct image harmed on ID: strong always-prior {overall["test"]["always_prior_eps02"]["harmed_n"]}, previous hard guard {overall["test"]["previous_hard_guard"]["harmed_n"]}, rule soft {overall["test"]["rule_soft_posterior"]["harmed_n"]}, selected learned {overall["test"][selected]["harmed_n"]}. OOD harms remain {overall["ood"][selected]["harmed_n"]} for the learned gate.',
             '- The soft rejection threshold selected on validation is 0 for all learned models, so an extra hard cutoff does not help this run. Their separately evaluated hard gates use threshold 0.25. This is a result of validation selection, not evidence that rejection is never useful.',
             '- Retain posterior soft fusion as the stronger approach in this experiment. Learned MLP is an ID candidate, while the rule soft gate remains the stronger OOD reference. Further gate improvement needs a new holdout rather than selecting against these already viewed test results.', '',
             '## Data and leakage controls', '', '| Split | Records | Purpose |', '|---|---:|---|',
             f'| Train | {manifest["counts"]["train"]} | Gate fitting only |',
             f'| Validation, first half | {cal["ocr_calibration_records"]} | OCR temperature calibration only |',
             f'| Validation, second half | {cal["gate_validation_records"]} | Early stopping, architecture/seed, rule parameters and rejection thresholds |',
             f'| Test | {manifest["counts"]["test"]} | New rooms under training scenario families |',
             f'| OOD test | {manifest["counts"]["ood"]} | New rooms and four unseen error families |', '',
             '- Each record has one room, one synthetic current reading and five degraded frames; severity spans 0–5. Records and rooms are disjoint across all splits.',
             '- Train families: clean, missing, last-entry digit error, meter replacement, no history, unrelated room history, stale history, usage shift.',
             '- Held-out families: coherent ledger offset, gradual ledger drift, long stale history, extreme usage shift. OOD is still synthetic, not real field evidence.',
             '- Histories normally span 6–18 past periods; the no-history family deliberately supplies an empty ledger.',
             '- Features use only observed readings/water, prior uncertainty, calibrated OCR and burst disagreement. Truth and scenario/error tags are excluded.',
             '- The reading target is five integer kWh wheels; the decimal wheel is not scored.', '',
             '## Method', '',
             'Frozen non-GAN SR → joint-trained OCR student → five-frame logit fusion → history gate → reading posterior.', '',
             '`P_final = (1 − g) P_image + g P_image+history`, with `g = sigmoid(f(features))`.', '',
             'The strong history expert uses the existing consumption prior with epsilon 0.02. Gates are trained by negative log likelihood of the known simulated reading under the posterior mixture. No binary clean/corrupt label is used for learning.', '',
             'A raw g can remain nonzero even for unrelated history when the strong expert has already backed off to image-only through epsilon. It is a utility weight, not a factual-relevance classifier. The inference CLI also reports `effective_history_weight = g × (1−epsilon) × Z / [epsilon × U + (1−epsilon) × Z]`, where Z is image/prior overlap. This measures the actual remaining history-conditioned mixture weight.', '',
             '- `image_only`: ignore history.',
             '- `always_prior_eps02`: original strong history expert.',
             '- `previous_hard_guard`: previously selected rule, epsilon 0.5, ledger consistency and likelihood support threshold 0.001; frozen from the earlier experiment.',
             '- `rule_soft_prior` / `rule_soft_posterior`: continuous rules using overlap, ledger jumps, observed count and age; parameters selected on validation.',
             '- `linear` / `mlp17,37,57`: learned sigmoid gate; MLP has 32 and 16 hidden units, three training seeds.',
             '- `_soft`: continuous posterior mixture; `_soft_reject`: set g=0 below a validation-selected threshold; `_hard`: threshold to g=0 or 1.',
             '- `_prior_mix`: apply the same posterior-trained gate before prior fusion, as a fusion-semantics ablation. This is not a separately optimized learned prior gate.', '',
             '## Overall results', '']
    for split in ('test', 'ood'):
        lines += [f'### {split}', '', '| Method | Exact % | MAE kWh | NLL | ECE | Image correct → wrong | Wrong → correct | Mean g | Accepted at .95 / wrong |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|---|']
        for r in tables[split]:
            if r['scenario'] != 'ALL': continue
            name = '**'+r['method']+'**' if r['method'] == selected else r['method']
            lines.append(f'| {name} | {100*r["exact_accuracy"]:.2f} | {r["mae_kwh"]:.2f} | {r["nll"]:.3f} | {r["ece"]:.3f} | {r["harmed_n"]} | {r["corrected_n"]} | {r["mean_gate"]:.3f} | {r["accepted_n"]} / {r["accepted_wrong_n"]} |')
    lines += ['', '## Scenario results', '', '| Split | Scenario | Method | N | Exact % | Harmed | Corrected | Mean g |', '|---|---|---|---:|---:|---:|---:|---:|']
    references = {'image_only', 'previous_hard_guard', 'rule_soft_posterior', selected}
    for split in ('test', 'ood'):
        for r in tables[split]:
            if r['scenario'] == 'ALL' or r['method'] not in references: continue
            lines.append(f'| {split} | {r["scenario"]} | {r["method"]} | {r["n"]} | {100*r["exact_accuracy"]:.2f} | {r["harmed_n"]} | {r["corrected_n"]} | {r["mean_gate"]:.3f} |')
    lines += ['', '## Validation choices', '',
              f'OCR temperature: {cal["ocr_temperature"]:.4f}. Feature normalization is fit only on train records, and standardized features are clipped to ±8.', '',
              '| Model | Best epoch | Validation NLL | Soft rejection threshold | Hard threshold |', '|---|---:|---:|---:|---:|']
    for name, spec in cal['training'].items():
        selection = cal['selections'][name]
        lines.append(f'| {name} | {spec["best_epoch"]} | {spec["validation_nll"]:.4f} | {selection["soft"]["threshold"]} | {selection["hard"]["threshold"]} |')
    lines += ['', '## Paired uncertainty', '',
              '5,000 paired bootstrap resamples by independent room record. These intervals do not correct for all exploratory model comparisons.', '',
              '| Split | Selected minus reference | Difference, percentage points | 95% interval |', '|---|---|---:|---|']
    for split, records in intervals.items():
        for r in records:
            lo, hi = r['paired_bootstrap_95_interval']
            lines.append(f'| {split} | {r["b"]} | {r["difference_percentage_points"]:+.2f} | [{lo:+.2f}, {hi:+.2f}] |')
    lines += ['', '## Limits and reproduction', '',
              '- Thousands of generated histories support a simulation experiment; they do not establish relevance calibration on real ledgers.',
              '- A gate can reduce damage and still change correct readings to wrong ones. Check harmed counts and MAE along with accuracy.',
              '- Soft mixture posterior confidence is not calibrated again after gate fitting. The .95 acceptance column is a fixed diagnostic threshold, not a validated billing policy.',
              '- Novel error families have different frequencies and severity than training; report ID and OOD separately.',
              '- The current CLI expects five cropped, aligned frames of a six-wheel meter (five integer wheels plus decimal). No detector or real-burst validation is added.', '',
              '```powershell', '.venv/Scripts/python.exe -m meterread.training.history_gate',
              '# Reuse verified generated records/logits to retrain only the gates:',
              '.venv/Scripts/python.exe -m meterread.training.history_gate --reuse-data',
              '.venv/Scripts/python.exe -m meterread.reporting.report_history_gate', '```', '',
              'Generated ledgers: `runs/learned_history_gate/data/{train,validation,test,ood}.jsonl`; frozen OCR evidence: matching `.npz` files. Seeds, hashes and split provenance: `data/manifest.json`.', '',
              f'Observed monthly ledger table: `runs/learned_history_gate/data/ledger_months.csv`, {ledger_count:,} rows, with no current truth or scenario labels. Missing readings remain blank.', '',
              'Selected model: `runs/learned_history_gate/gate.pt`; raw predictions and summaries: `test_details.csv`, `ood_details.csv`, `test_summary.json`, `ood_summary.json`.']
    Path('reports/2026-10-15_RESULTS_LEARNED_GATE.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    Path('artifacts/history_gate_intervals.json').write_text(json.dumps(intervals, indent=2))
    full = '# Full project results\n\nEach section uses its own documented evaluation protocol.\n\n'
    for name in ('reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md','reports/2026-10-15_RESULTS_LEARNED_GATE_V2.md','reports/2026-10-15_RESULTS_LEARNED_GATE.md', 'reports/2026-10-15_RESULTS_BASELINES.md', 'reports/2026-10-14_RESULTS_SR.md', 'reports/2026-10-14_RESULTS.md'):
        if Path(name).exists():full += Path(name).read_text(encoding='utf-8')+'\n\n'
    Path('reports/2026-10-14_FULL_RESULTS.md').write_text(full, encoding='utf-8')
    print('Wrote reports/2026-10-15_RESULTS_LEARNED_GATE.md and refreshed reports/2026-10-14_FULL_RESULTS.md')


if __name__ == '__main__': main()
