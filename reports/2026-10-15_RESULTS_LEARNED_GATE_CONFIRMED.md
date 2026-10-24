# Candidate-aware learned soft history gate — final evaluation

Primary model **boost_class_d7_c2** was promoted after the first V2 study and frozen before generating this independent confirmation set. The first study is development evidence for this model-family choice; no weights, gate calibration or rule parameters were updated. All comparisons below use the same frozen SR/OCR, image inputs and OCR temperature.

## Result at a glance

| Final split | Rooms | Previous soft rule | Retuned soft rule | Selected learned soft gate | Learned correct→wrong |
|---|---:|---:|---:|---:|---:|
| test | 8192 | 84.40% | 84.36% | 84.91% | 18 |
| unseen | 4096 | 86.28% | 86.47% | 86.62% | 8 |

The promoted boosted gate improves exact reading over the previous published rule on both independently generated confirmation sets; both paired 95% intervals exclude zero. It also improves over the stronger retuned rule on the main test. Its stress-set gain over the retuned rule is small and that interval includes zero.
The first V2 study selected an MLP as the overall validation winner; that MLP lost to the rule on untrained families. The boosted family was a predeclared secondary comparison, selected within its family on validation. Its first-study results motivated this separate confirmation, whose labels were generated only after promotion. No claim treats first-study test outcomes as an untouched holdout after promotion.
Outperformance here means exact-reading accuracy, not dominance of every metric: stress MAE is slightly higher than the retuned rule, and the fixed .95 acceptance diagnostic has more wrong accepted readings. The output still requires a separately validated acceptance policy.

These are simulated five-integer-wheel exact-reading results. The new test has 12 known history families; the stress split contains four weight-fitting-untrained corruption mechanisms. It is not real-meter evidence.
The stress families were not used for fitting weights but were seen during model-family selection in the first V2 study; this confirmation is fresh rooms, not completely unseen families for the entire development process.

## What changed

- 89 observable features expose the competing image/history readings, changed wheel confidence, gate crossing point, prior quantiles and marginal disagreement. No truth or scenario label enters inference features.
- Train has 25,553 original/counterfactual histories from 7,168 development source rooms. Counterfactuals include coherent offsets, missing tails, last-entry jumps and independently simulated valid ledgers consistent with the same training reading.
- Old published test/OOD records are development training in this round. Their old percentages are not reused as held-out evidence.
- Tested 15 boosted policies, four neural policies and three learned-only ensembles, with validation-only gate calibration. Selected model and ablation comparisons were locked before final generation.
- The rule baseline was also retuned on the same new validation, searching 1,050 configurations. The previous published soft rule is reported separately.
- Interval-based supervision was tested alongside reading NLL. Exact feasible gate intervals are derived from training truth only; the selected objective and architecture are listed below.

Selected architecture/objective: `classifier` / `counterfactual classification`.
Validation-selected soft transform: `{"bias": -2.0, "ceiling": 0.75, "metrics": {"corrected": 37, "exact": 0.84814453125, "harmed": 4, "nll": 1.0405284728462223}, "temperature": 0.3}`. The output remains continuous; missing history forces g=0.

Fusion: `P_final = (1−g) P_image + g P_image+history`. The history expert has an outlier component, so unrelated history can have negligible effective influence even with nonzero raw g.

## Full aggregate metrics

### test

| Method | Exact % | MAE kWh | NLL | ECE | Harmed | Corrected | Accepted .95 / wrong |
|---|---:|---:|---:|---:|---:|---:|---|
| **boost_class_d7_c2** | 84.91 | 1284.89 | 1.055 | 0.009 | 18 | 111 | 6180 / 21 |
| image_only | 83.78 | 2653.81 | 1.147 | 0.013 | 0 | 0 | 6207 / 23 |
| learned_v1 | 84.56 | 1304.47 | 1.032 | 0.008 | 50 | 114 | 6112 / 18 |
| rule_previous | 84.40 | 1441.84 | 1.053 | 0.017 | 30 | 81 | 6142 / 19 |
| rule_retuned | 84.36 | 1379.79 | 1.053 | 0.016 | 36 | 84 | 6128 / 17 |
### unseen

| Method | Exact % | MAE kWh | NLL | ECE | Harmed | Corrected | Accepted .95 / wrong |
|---|---:|---:|---:|---:|---:|---:|---|
| **boost_class_d7_c2** | 86.62 | 388.13 | 0.800 | 0.025 | 8 | 152 | 3059 / 9 |
| image_only | 83.11 | 2414.14 | 1.150 | 0.016 | 0 | 0 | 3052 / 10 |
| learned_v1 | 86.33 | 434.11 | 0.790 | 0.020 | 14 | 146 | 3055 / 5 |
| rule_previous | 86.28 | 499.23 | 0.838 | 0.037 | 11 | 141 | 3037 / 9 |
| rule_retuned | 86.47 | 375.13 | 0.817 | 0.037 | 12 | 150 | 3033 / 6 |

## Paired confidence intervals

5,000 paired bootstrap resamples by independent final room. The exact one-sided McNemar test uses only paired discordances. Intervals/p-values are not adjusted for all secondary comparisons.

| Split | Selected learned minus reference | Gain, percentage points | 95% interval | Paired wins / losses | Exact p |
|---|---|---:|---|---:|---:|
| test | rule_previous | +0.513 | [+0.342, +0.696] | 49 / 7 | 3.7276e-09 |
| test | rule_retuned | +0.549 | [+0.378, +0.732] | 51 / 6 | 2.8381e-10 |
| test | image_only | +1.135 | [+0.867, +1.416] | 111 / 18 | 7.6985e-18 |
| test | learned_v1 | +0.354 | [+0.183, +0.537] | 42 / 13 | 5.6805e-05 |
| unseen | rule_previous | +0.342 | [+0.073, +0.610] | 24 / 10 | 0.012153 |
| unseen | rule_retuned | +0.146 | [-0.122, +0.415] | 18 / 12 | 0.1808 |
| unseen | image_only | +3.516 | [+2.930, +4.126] | 152 / 8 | 6.4354e-36 |
| unseen | learned_v1 | +0.293 | [+0.024, +0.562] | 21 / 9 | 0.021387 |

## Scenario breakdown

| Split | Family | Method | N | Exact % | Harmed | Corrected |
|---|---|---|---:|---:|---:|---:|
| test | clean | boost_class_d7_c2 | 684 | 88.01 | 0 | 34 |
| test | clean | rule_previous | 684 | 87.28 | 0 | 29 |
| test | clean | rule_retuned | 684 | 87.43 | 1 | 31 |
| test | gradual_drift | boost_class_d7_c2 | 680 | 83.24 | 2 | 2 |
| test | gradual_drift | rule_previous | 680 | 82.06 | 9 | 1 |
| test | gradual_drift | rule_retuned | 680 | 82.06 | 9 | 1 |
| test | missing | boost_class_d7_c2 | 684 | 85.82 | 3 | 23 |
| test | missing | rule_previous | 684 | 85.23 | 3 | 19 |
| test | missing | rule_retuned | 684 | 85.23 | 3 | 19 |
| test | none | boost_class_d7_c2 | 684 | 82.89 | 0 | 0 |
| test | none | rule_previous | 684 | 82.89 | 0 | 0 |
| test | none | rule_retuned | 684 | 82.89 | 0 | 0 |
| test | replaced | boost_class_d7_c2 | 684 | 82.31 | 2 | 0 |
| test | replaced | rule_previous | 684 | 82.31 | 2 | 0 |
| test | replaced | rule_retuned | 684 | 82.02 | 4 | 0 |
| test | shifted_ledger | boost_class_d7_c2 | 684 | 86.26 | 1 | 12 |
| test | shifted_ledger | rule_previous | 684 | 85.96 | 0 | 9 |
| test | shifted_ledger | rule_retuned | 684 | 85.82 | 3 | 11 |
| test | stale_history | boost_class_d7_c2 | 684 | 86.70 | 3 | 11 |
| test | stale_history | rule_previous | 684 | 86.11 | 1 | 5 |
| test | stale_history | rule_retuned | 684 | 86.11 | 1 | 5 |
| test | stale_long | boost_class_d7_c2 | 678 | 83.78 | 2 | 7 |
| test | stale_long | rule_previous | 678 | 83.19 | 2 | 3 |
| test | stale_long | rule_retuned | 678 | 83.33 | 0 | 2 |
| test | unrelated_history | boost_class_d7_c2 | 684 | 83.63 | 0 | 0 |
| test | unrelated_history | rule_previous | 684 | 83.33 | 2 | 0 |
| test | unrelated_history | rule_retuned | 684 | 83.19 | 3 | 0 |
| test | usage_shift | boost_class_d7_c2 | 684 | 87.72 | 0 | 11 |
| test | usage_shift | rule_previous | 684 | 86.84 | 3 | 8 |
| test | usage_shift | rule_retuned | 684 | 86.84 | 3 | 8 |
| test | usage_shift_extreme | boost_class_d7_c2 | 678 | 85.69 | 4 | 10 |
| test | usage_shift_extreme | rule_previous | 678 | 84.81 | 6 | 6 |
| test | usage_shift_extreme | rule_retuned | 678 | 84.66 | 7 | 6 |
| test | wrong_digit | boost_class_d7_c2 | 684 | 82.89 | 1 | 1 |
| test | wrong_digit | rule_previous | 684 | 82.75 | 2 | 1 |
| test | wrong_digit | rule_retuned | 684 | 82.75 | 2 | 1 |
| unseen | multi_typo | boost_class_d7_c2 | 1026 | 87.04 | 2 | 33 |
| unseen | multi_typo | rule_previous | 1026 | 86.65 | 1 | 28 |
| unseen | multi_typo | rule_retuned | 1026 | 86.84 | 1 | 30 |
| unseen | near_wrong_room | boost_class_d7_c2 | 1024 | 84.77 | 2 | 17 |
| unseen | near_wrong_room | rule_previous | 1024 | 84.67 | 4 | 18 |
| unseen | near_wrong_room | rule_retuned | 1024 | 84.57 | 5 | 18 |
| unseen | occupancy_break | boost_class_d7_c2 | 1020 | 89.71 | 2 | 65 |
| unseen | occupancy_break | rule_previous | 1020 | 89.71 | 2 | 65 |
| unseen | occupancy_break | rule_retuned | 1020 | 90.00 | 2 | 68 |
| unseen | water_mismatch | boost_class_d7_c2 | 1026 | 84.99 | 2 | 37 |
| unseen | water_mismatch | rule_previous | 1026 | 84.11 | 4 | 30 |
| unseen | water_mismatch | rule_retuned | 1026 | 84.50 | 4 | 34 |

## Audit and reproduction

- Final generator records both selection and evaluation-plan SHA256 before producing final labels. Evaluator refuses changed models/plans and refuses accidental repeat evaluation.
- Final rooms have a new seed namespace, separate from development, validation and previously reported experiments.
- Deployment: `python -m meterread.inference.history_gate_v2 --frames <five crops> --history <observed_history.json>`.
- The .95 acceptance column is a diagnostic, not an independently calibrated field acceptance policy.
- CatBoost is an optional project dependency; its [official classifier API](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier) supplies probability predictions. A sigmoid calibration and a validation-selected ceiling convert them into a continuous soft gate.

```powershell
.venv/Scripts/python.exe -m meterread.analysis.freeze_gate_confirmation
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --freeze-plan --primary-only
.venv/Scripts/python.exe -m meterread.datasets.history --split test --count 8192 --seed-version 2026101603 --output runs/history_gate_confirmed/data
.venv/Scripts/python.exe -m meterread.datasets.history --split unseen --count 4096 --seed-version 2026101603 --output runs/history_gate_confirmed/data
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --split test
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --run runs/history_gate_confirmed --split unseen
.venv/Scripts/python.exe -m meterread.reporting.report_history_gate_v2 --run runs/history_gate_confirmed --output reports/2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md
```

Completed split generation/selection/evaluation is protected from accidental overwrites. Use a new output/run directory for a new experiment. Run artifacts: `runs/history_gate_v2/`.
The original V2 study must finish first. Confirmation artifacts: `runs/history_gate_confirmed/`; frozen training histories remain in `runs/history_gate_v2/train_histories.jsonl`.
