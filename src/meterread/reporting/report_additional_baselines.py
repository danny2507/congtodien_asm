"""Rebuild additional-baseline report from saved predictions, never train models."""
from __future__ import annotations
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def pct(value): return f'{100*value:.2f}%'


def paired_interval(rows, dataset, a, b, history=False):
    grouped = defaultdict(dict)
    for r in rows:
        if history:
            if r['image_method'] != dataset: continue
            method = r['fusion']; cluster = r['room']; case = r['case_id']
        else:
            if r['dataset'] != dataset: continue
            method = r['method']; case = r['case_id']; cluster = case.rsplit(':L', 1)[0]
        if method in (a, b): grouped[cluster].setdefault(case, {})[method] = float(r['exact'] == 'True')
    differences = []
    for cases in grouped.values():
        differences.append(np.mean([v[a]-v[b] for v in cases.values() if a in v and b in v]))
    values = np.asarray(differences)
    rng = np.random.default_rng(1502026)
    bootstrap = values[rng.integers(len(values), size=(5000, len(values)))].mean(1)
    low, high = np.quantile(bootstrap, [.025, .975]) * 100
    return {'dataset_or_method': dataset, 'a': a, 'b': b, 'clusters': len(values),
            'difference_percentage_points': float(values.mean()*100),
            'paired_cluster_bootstrap_95_interval': [float(low), float(high)]}


def main(argv=None):
    image_dir = Path('runs/additional_baselines'); history_dir = Path('runs/sr_history_baselines')
    image = json.loads((image_dir / 'summary.json').read_text())
    history = json.loads((history_dir / 'summary.json').read_text())
    calibration = json.loads((image_dir / 'calibration.json').read_text())
    history_cal = json.loads((history_dir / 'calibration.json').read_text())
    with (image_dir / 'details.csv').open(newline='') as f: image_rows = list(csv.DictReader(f))
    with (history_dir / 'details.csv').open(newline='') as f: history_rows = list(csv.DictReader(f))
    sources = sorted(set(r['dataset'] for r in image['summary']))
    index = {(r['dataset'], r['method']): r for r in image['summary']}
    hindex = {(r['scenario'], r['image_method'], r['fusion']): r for r in history['summary']}
    methods = sorted(set(r['method'] for r in image['summary']))
    intervals = [paired_interval(image_rows, source, 'Joint_student_soft_vote_5', 'Joint_student_logit_sum_5')
                 for source in ['dbortnik', 'synthetic_renderer']]
    intervals += [paired_interval(image_rows, source, 'Fixed_student_mix_5', 'Joint_student_logit_sum_5')
                  for source in ['dbortnik', 'synthetic_renderer']]
    intervals += [paired_interval(history_rows, method, 'guarded_prior', 'image_only', True)
                  for method in ['Bicubic_5', 'SR_nonGAN_5', 'Joint_student_5']]
    Path('artifacts').mkdir(exist_ok=True)
    Path('artifacts/additional_baseline_intervals.json').write_text(json.dumps(intervals, indent=2))
    lines = ['# Additional inference baselines and SR + history', '',
             'Reproducible local evaluation completed on the 6 GB GPU; no additional network training in this round.', '',
             f'- Image evaluation: {image["test_count"]:,} cases, {len(methods)} configurations (including existing reference methods).',
             '- 1,536 dbortnik glyph-composition cases = 256 strips × 6 severities; 768 rendered cases = 128 strips × 6 severities.',
             '- 96 yamaton photographs and 22 Quanhui photographs remain single-frame, separate domains.',
             f'- Validation: {calibration["validation_count"]:,} separate cases; ensemble weights/routing margins and temperatures fixed before test inference.',
             f'- History: {history["test_rooms"]} new simulated rooms × 5 scenarios × 6 severities = {history["test_scenario_level_cases"]:,} cases.',
             '- Image tables score the complete supplied 5/6-wheel label. History tables score only the five integer kWh wheels.', '',
             '## Findings', '',
             f'- Glyph composition: student logit fusion {pct(index["dbortnik", "Joint_student_logit_sum_5"]["exact_accuracy"])}; validation-selected fixed/student ensemble {pct(index["dbortnik", "Fixed_student_mix_5"]["exact_accuracy"])}.',
             f'- Rendered strips: student logit fusion {pct(index["synthetic_renderer", "Joint_student_logit_sum_5"]["exact_accuracy"])}; the ensemble {pct(index["synthetic_renderer", "Fixed_student_mix_5"]["exact_accuracy"])}. Both paired gain intervals include zero; the improvement is not conclusive.',
             '- Pixel averaging/median and CLAHE did not beat OCR-level fusion. Sharpest-frame selection also lost to using the complete burst.',
             '- On 96 yamaton photographs, the strongest candidate in this additional run remained Bicubic (59/96). The earlier official Real-ESRGAN reference remains higher at 65/96; no new real-domain breakthrough.',
             f'- New simulated history benchmark, student + 5 frames: image-only {pct(hindex["ALL", "Joint_student_5", "image_only"]["exact_accuracy"])}; guarded prior {pct(hindex["ALL", "Joint_student_5", "guarded_prior"]["exact_accuracy"])}. With clean history: {pct(hindex["clean", "Joint_student_5", "image_only"]["exact_accuracy"])} → {pct(hindex["clean", "Joint_student_5", "guarded_prior"]["exact_accuracy"])}.',
             f'- Student pipeline correct-to-wrong changes: original consumption prior {hindex["ALL", "Joint_student_5", "consumption_prior_eps02"]["harmed_image_correct_n"]}; guarded prior {hindex["ALL", "Joint_student_5", "guarded_prior"]["harmed_image_correct_n"]}. These remaining errors must not be hidden by an average accuracy gain.', '',
             '## Image results', '',
             '| Configuration | ' + ' | '.join(sources) + ' |',
             '|---|' + '---:|' * len(sources)]
    for method in methods:
        values = [pct(index[source, method]['exact_accuracy']) if (source, method) in index else '—' for source in sources]
        lines.append('| ' + method + ' | ' + ' | '.join(values) + ' |')
    lines += ['', 'Method definitions: `_1` uses the first frame; `logit_sum_5` sums five OCR logits; `soft_vote_5` averages probabilities; `majority_5` votes per wheel; `sharpest_5` selects maximum Laplacian variance; `sharpness_5` weights logits by that variance; `confidence_5` weights logits by inverse entropy. Pixel mean/median merges LR pixels before OCR/SR, without registration. CLAHE and Unsharp use fixed parameters, followed by bicubic and the frozen OCR.', '',
              '`SR_nonGAN` uses the frozen-OCR SR run; `Joint_student` uses the joint-trained SR and its matched student. `Fixed_student_mix` ensembles these two complete pipelines. Probability mixtures and confidence routers use separately calibrated component distributions.', '',
              '## Validation-selected ensembles', '', '| Configuration | Selected SR/student weight or route margin | Validation exact |', '|---|---:|---:|']
    for method, spec in calibration['selections'].items():
        lines.append(f'| {method} | {spec["weight"]:g} | {pct(spec["validation_exact"])} |')
    lines += ['', '## SR plus simulated history', '',
              f'Global guard selected on validation: `{json.dumps(history_cal["guard"], sort_keys=True)}`.', '',
              'The guarded prior rejects an anomalous final ledger jump, low image likelihood support for the prior window, or excessive digit edits. It never reads the injected scenario/error tags. The guard is selected jointly across all image methods and scenarios.', '',
              'The selected max_changes=5 leaves the digit-edit limit inactive for five-wheel readings. The new variant combines ledger consistency checks with a larger outlier weight (epsilon 0.5 versus 0.02); this experiment does not isolate their individual contributions. Selection optimizes exact accuracy, not MAE. Guarded MAE can exceed the original strong prior even while exact accuracy improves.', '',
              '| Scenario | Image model | Fusion | N | Integer exact | MAE kWh | Correct image harmed | Wrong image corrected |',
              '|---|---|---|---:|---:|---:|---:|---:|']
    for row in history['summary']:
        if row['image_method'] not in ('Bicubic_5', 'SR_nonGAN_5', 'Joint_student_5', 'History_only'): continue
        lines.append(f'| {row["scenario"]} | {row["image_method"]} | {row["fusion"]} | {row["n"]} | {pct(row["exact_accuracy"])} | {row["mae_kwh"]:.2f} | {row["harmed_image_correct_n"]} | {row["corrected_image_wrong_n"]} |')
    lines += ['', '## Paired uncertainty', '',
              'Exploratory 5,000-resample percentile bootstrap intervals, clustering all severities by source strip and all history scenarios by simulated room. These intervals do not correct for trying multiple baselines or make the reused real sets an untouched holdout.', '',
              '| Domain/model | Comparison A minus B | Clusters | Difference, percentage points | 95% interval |',
              '|---|---|---:|---:|---:|']
    for row in intervals:
        low, high = row['paired_cluster_bootstrap_95_interval']
        lines.append(f'| {row["dataset_or_method"]} | {row["a"]} − {row["b"]} | {row["clusters"]} | {row["difference_percentage_points"]:+.2f} | [{low:+.2f}, {high:+.2f}] |')
    lines += ['', '## Limits and reproduction', '',
              '- Five-frame gains use simulated correlated bursts; there is still no real captured meter burst.',
              '- The real photographs are reused exploratory test sets. Validation contains rendered and glyph-composition data, so routing has no real-domain validation guarantee.',
              '- Consumption history is fully simulated with hand-set parameters; no real meter ledger or billing guarantee.',
              '- History MAP is compared here; the new heuristic guard does not supply a calibrated posterior or update acceptance/billing thresholds.',
              '- All candidates were run together; this report makes no isolated latency claim.', '',
              '```powershell', '.venv/Scripts/python.exe -m meterread.evaluation.baselines',
              '.venv/Scripts/python.exe -m meterread.evaluation.sr_history',
              '.venv/Scripts/python.exe -m meterread.reporting.report_additional_baselines', '```', '',
              'Raw predictions, calibration, hashes and JSON summaries: `runs/additional_baselines/` and `runs/sr_history_baselines/`.']
    Path('reports/2026-10-15_RESULTS_BASELINES.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    full = '# Full project results\n\nCompleted local experiments; see each section for its evaluation protocol.\n\n'
    full += 'Image experiments score complete 5/6-wheel labels; history experiments score five integer kWh wheels. Percentages across different protocols are not directly comparable.\n\n'
    for newer in ('reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md','reports/2026-10-15_RESULTS_LEARNED_GATE_V2.md','reports/2026-10-15_RESULTS_LEARNED_GATE.md'):
        if Path(newer).exists():full += Path(newer).read_text(encoding='utf-8')+'\n\n'
    full += Path('reports/2026-10-15_RESULTS_BASELINES.md').read_text(encoding='utf-8') + '\n\n'
    full += Path('reports/2026-10-14_RESULTS_SR.md').read_text(encoding='utf-8') + '\n\n'
    full += Path('reports/2026-10-14_RESULTS.md').read_text(encoding='utf-8')
    Path('reports/2026-10-14_FULL_RESULTS.md').write_text(full, encoding='utf-8')
    print('Wrote reports/2026-10-15_RESULTS_BASELINES.md and artifacts/additional_baseline_intervals.json')


if __name__ == '__main__': main()
