# Full project results

Each section has its own evaluation protocol.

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


# Candidate-aware learned soft history gate — final evaluation

Primary model **neural_nll_h32_c1** was selected on 2,048 fresh validation rooms, then frozen before generating any final test labels. All comparisons below use the same frozen SR/OCR, image inputs and OCR temperature.

## Result at a glance

| Final split | Rooms | Previous soft rule | Retuned soft rule | Selected learned soft gate | Learned correct→wrong |
|---|---:|---:|---:|---:|---:|
| test | 4096 | 84.69% | 84.79% | 85.03% | 12 |
| unseen | 2048 | 86.62% | 86.87% | 86.04% | 5 |

These are simulated five-integer-wheel exact-reading results. The new test has 12 known history families; the stress split contains four weight-fitting-untrained corruption mechanisms. It is not real-meter evidence.
The unseen families were not used for training or selecting any V2 model.

## What changed

- 89 observable features expose the competing image/history readings, changed wheel confidence, gate crossing point, prior quantiles and marginal disagreement. No truth or scenario label enters inference features.
- Train has 25,553 original/counterfactual histories from 7,168 development source rooms. Counterfactuals include coherent offsets, missing tails, last-entry jumps and independently simulated valid ledgers consistent with the same training reading.
- Old published test/OOD records are development training in this round. Their old percentages are not reused as held-out evidence.
- Tested 15 boosted policies, four neural policies and three learned-only ensembles, with validation-only gate calibration. Selected model and ablation comparisons were locked before final generation.
- The rule baseline was also retuned on the same new validation, searching 1,050 configurations. The previous published soft rule is reported separately.
- Interval-based supervision was tested alongside reading NLL. Exact feasible gate intervals are derived from training truth only; the selected objective and architecture are listed below.

Selected architecture/objective: `neural` / `nll`.
Validation-selected soft transform: `{"bias": 2.0, "ceiling": 0.75, "metrics": {"corrected": 34, "exact": 0.84814453125, "harmed": 1, "nll": 1.0194804852381802}, "temperature": 0.15}`. The output remains continuous; missing history forces g=0.

Fusion: `P_final = (1−g) P_image + g P_image+history`. The history expert has an outlier component, so unrelated history can have negligible effective influence even with nonzero raw g.

## Full aggregate metrics

### test

| Method | Exact % | MAE kWh | NLL | ECE | Harmed | Corrected | Accepted .95 / wrong |
|---|---:|---:|---:|---:|---:|---:|---|
| boost_class_d7_c2 | 85.28 | 1208.17 | 1.021 | 0.012 | 10 | 67 | 3067 / 10 |
| image_only | 83.89 | 2478.21 | 1.123 | 0.011 | 0 | 0 | 3089 / 11 |
| learned_v1 | 85.06 | 1151.93 | 1.007 | 0.011 | 19 | 67 | 3051 / 11 |
| **neural_nll_h32_c1** | 85.03 | 1561.05 | 1.021 | 0.009 | 12 | 59 | 3112 / 10 |
| rule_previous | 84.69 | 1477.65 | 1.031 | 0.016 | 14 | 47 | 3073 / 10 |
| rule_retuned | 84.79 | 1425.99 | 1.032 | 0.017 | 15 | 52 | 3061 / 10 |
### unseen

| Method | Exact % | MAE kWh | NLL | ECE | Harmed | Corrected | Accepted .95 / wrong |
|---|---:|---:|---:|---:|---:|---:|---|
| boost_class_d7_c2 | 87.35 | 272.85 | 0.774 | 0.027 | 5 | 78 | 1545 / 4 |
| image_only | 83.79 | 2413.79 | 1.153 | 0.016 | 0 | 0 | 1552 / 4 |
| learned_v1 | 86.77 | 314.41 | 0.785 | 0.022 | 12 | 73 | 1538 / 4 |
| **neural_nll_h32_c1** | 86.04 | 887.93 | 0.884 | 0.014 | 5 | 51 | 1568 / 4 |
| rule_previous | 86.62 | 402.85 | 0.825 | 0.036 | 8 | 66 | 1547 / 3 |
| rule_retuned | 86.87 | 341.48 | 0.806 | 0.037 | 8 | 71 | 1546 / 3 |

## Paired confidence intervals

5,000 paired bootstrap resamples by independent final room. Intervals are exploratory and not adjusted for all secondary comparisons.

| Split | Selected learned minus reference | Gain, percentage points | 95% interval |
|---|---|---:|---|
| test | rule_previous | +0.342 | [+0.049, +0.659] |
| test | rule_retuned | +0.244 | [-0.049, +0.537] |
| test | image_only | +1.147 | [+0.757, +1.562] |
| test | learned_v1 | -0.024 | [-0.293, +0.244] |
| unseen | rule_previous | -0.586 | [-1.123, -0.049] |
| unseen | rule_retuned | -0.830 | [-1.367, -0.293] |
| unseen | image_only | +2.246 | [+1.514, +2.979] |
| unseen | learned_v1 | -0.732 | [-1.270, -0.195] |

## Scenario breakdown

| Split | Family | Method | N | Exact % | Harmed | Corrected |
|---|---|---|---:|---:|---:|---:|
| test | clean | neural_nll_h32_c1 | 342 | 89.47 | 0 | 18 |
| test | clean | rule_previous | 342 | 88.30 | 0 | 14 |
| test | clean | rule_retuned | 342 | 89.18 | 0 | 17 |
| test | gradual_drift | neural_nll_h32_c1 | 342 | 85.38 | 0 | 0 |
| test | gradual_drift | rule_previous | 342 | 84.50 | 4 | 1 |
| test | gradual_drift | rule_retuned | 342 | 84.50 | 4 | 1 |
| test | missing | neural_nll_h32_c1 | 342 | 89.47 | 0 | 17 |
| test | missing | rule_previous | 342 | 87.72 | 1 | 12 |
| test | missing | rule_retuned | 342 | 88.01 | 1 | 13 |
| test | none | neural_nll_h32_c1 | 342 | 87.43 | 0 | 0 |
| test | none | rule_previous | 342 | 87.43 | 0 | 0 |
| test | none | rule_retuned | 342 | 87.43 | 0 | 0 |
| test | replaced | neural_nll_h32_c1 | 342 | 83.63 | 1 | 0 |
| test | replaced | rule_previous | 342 | 83.63 | 1 | 0 |
| test | replaced | rule_retuned | 342 | 83.63 | 1 | 0 |
| test | shifted_ledger | neural_nll_h32_c1 | 342 | 82.46 | 4 | 6 |
| test | shifted_ledger | rule_previous | 342 | 83.04 | 3 | 7 |
| test | shifted_ledger | rule_retuned | 342 | 83.04 | 3 | 7 |
| test | stale_history | neural_nll_h32_c1 | 342 | 84.80 | 0 | 4 |
| test | stale_history | rule_previous | 342 | 84.50 | 1 | 4 |
| test | stale_history | rule_retuned | 342 | 84.21 | 1 | 3 |
| test | stale_long | neural_nll_h32_c1 | 340 | 86.47 | 0 | 4 |
| test | stale_long | rule_previous | 340 | 86.18 | 0 | 3 |
| test | stale_long | rule_retuned | 340 | 86.18 | 0 | 3 |
| test | unrelated_history | neural_nll_h32_c1 | 342 | 77.49 | 1 | 0 |
| test | unrelated_history | rule_previous | 342 | 77.78 | 0 | 0 |
| test | unrelated_history | rule_retuned | 342 | 77.78 | 0 | 0 |
| test | usage_shift | neural_nll_h32_c1 | 342 | 86.84 | 2 | 6 |
| test | usage_shift | rule_previous | 342 | 85.67 | 4 | 4 |
| test | usage_shift | rule_retuned | 342 | 86.26 | 4 | 6 |
| test | usage_shift_extreme | neural_nll_h32_c1 | 336 | 83.33 | 3 | 3 |
| test | usage_shift_extreme | rule_previous | 336 | 83.93 | 0 | 2 |
| test | usage_shift_extreme | rule_retuned | 336 | 83.93 | 0 | 2 |
| test | wrong_digit | neural_nll_h32_c1 | 342 | 83.63 | 1 | 1 |
| test | wrong_digit | rule_previous | 342 | 83.63 | 0 | 0 |
| test | wrong_digit | rule_retuned | 342 | 83.33 | 1 | 0 |
| unseen | multi_typo | neural_nll_h32_c1 | 512 | 84.77 | 1 | 11 |
| unseen | multi_typo | rule_previous | 512 | 84.57 | 1 | 10 |
| unseen | multi_typo | rule_retuned | 512 | 84.57 | 1 | 10 |
| unseen | near_wrong_room | neural_nll_h32_c1 | 510 | 85.88 | 4 | 6 |
| unseen | near_wrong_room | rule_previous | 510 | 85.29 | 7 | 6 |
| unseen | near_wrong_room | rule_retuned | 510 | 85.49 | 7 | 7 |
| unseen | occupancy_break | neural_nll_h32_c1 | 510 | 88.24 | 0 | 26 |
| unseen | occupancy_break | rule_previous | 510 | 89.02 | 0 | 30 |
| unseen | occupancy_break | rule_retuned | 510 | 89.61 | 0 | 33 |
| unseen | water_mismatch | neural_nll_h32_c1 | 516 | 85.27 | 0 | 8 |
| unseen | water_mismatch | rule_previous | 516 | 87.60 | 0 | 20 |
| unseen | water_mismatch | rule_retuned | 516 | 87.79 | 0 | 21 |

## Audit and reproduction

- Final generator records both selection and evaluation-plan SHA256 before producing final labels. Evaluator refuses changed models/plans and refuses accidental repeat evaluation.
- Final rooms have a new seed namespace, separate from development, validation and previously reported experiments.
- Deployment: `python -m meterread.inference.history_gate_v2 --frames <five crops> --history <observed_history.json>`.
- The .95 acceptance column is a diagnostic, not an independently calibrated field acceptance policy.
- CatBoost is an optional project dependency; its [official classifier API](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier) supplies probability predictions. A sigmoid calibration and a validation-selected ceiling convert them into a continuous soft gate.

```powershell
.venv/Scripts/python.exe -m meterread.datasets.history --split validation --count 2048
.venv/Scripts/python.exe -m meterread.training.history_gate_v2
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --freeze-plan
.venv/Scripts/python.exe -m meterread.datasets.history --split test --count 4096
.venv/Scripts/python.exe -m meterread.datasets.history --split unseen --count 2048
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --split test
.venv/Scripts/python.exe -m meterread.evaluation.history_gate_v2 --split unseen
.venv/Scripts/python.exe -m meterread.reporting.report_history_gate_v2
```

Completed split generation/selection/evaluation is protected from accidental overwrites. Use a new output/run directory for a new experiment. Run artifacts: `runs/history_gate_v2/`.


# Learned and soft history gates

Completed experiment with 8,192 independently seeded simulated room records. SR and OCR remain frozen.

Validation selected **mlp37_soft** among learned variants before inspecting test or OOD labels. Gate output is a learned expert weight, not a probability that the ledger is factually correct.

## Findings

- ID test: image-only 83.89%; previous hard guard 84.67%; rule soft posterior 84.91%; selected learned soft gate 85.01%. The learned advantage over the rule soft gate is small and its paired interval includes zero.
- OOD test: image-only 83.79%; rule soft posterior 84.18%; selected learned gate 83.30%. Learned gating does not win on unseen corruption families.
- Correct image harmed on ID: strong always-prior 51, previous hard guard 17, rule soft 5, selected learned 11. OOD harms remain 14 for the learned gate.
- The soft rejection threshold selected on validation is 0 for all learned models, so an extra hard cutoff does not help this run. Their separately evaluated hard gates use threshold 0.25. This is a result of validation selection, not evidence that rejection is never useful.
- Retain posterior soft fusion as the stronger approach in this experiment. Learned MLP is an ID candidate, while the rule soft gate remains the stronger OOD reference. Further gate improvement needs a new holdout rather than selecting against these already viewed test results.

## Data and leakage controls

| Split | Records | Purpose |
|---|---:|---|
| Train | 4096 | Gate fitting only |
| Validation, first half | 512 | OCR temperature calibration only |
| Validation, second half | 512 | Early stopping, architecture/seed, rule parameters and rejection thresholds |
| Test | 2048 | New rooms under training scenario families |
| OOD test | 1024 | New rooms and four unseen error families |

- Each record has one room, one synthetic current reading and five degraded frames; severity spans 0–5. Records and rooms are disjoint across all splits.
- Train families: clean, missing, last-entry digit error, meter replacement, no history, unrelated room history, stale history, usage shift.
- Held-out families: coherent ledger offset, gradual ledger drift, long stale history, extreme usage shift. OOD is still synthetic, not real field evidence.
- Histories normally span 6–18 past periods; the no-history family deliberately supplies an empty ledger.
- Features use only observed readings/water, prior uncertainty, calibrated OCR and burst disagreement. Truth and scenario/error tags are excluded.
- The reading target is five integer kWh wheels; the decimal wheel is not scored.

## Method

Frozen non-GAN SR → joint-trained OCR student → five-frame logit fusion → history gate → reading posterior.

`P_final = (1 − g) P_image + g P_image+history`, with `g = sigmoid(f(features))`.

The strong history expert uses the existing consumption prior with epsilon 0.02. Gates are trained by negative log likelihood of the known simulated reading under the posterior mixture. No binary clean/corrupt label is used for learning.

A raw g can remain nonzero even for unrelated history when the strong expert has already backed off to image-only through epsilon. It is a utility weight, not a factual-relevance classifier. The inference CLI also reports `effective_history_weight = g × (1−epsilon) × Z / [epsilon × U + (1−epsilon) × Z]`, where Z is image/prior overlap. This measures the actual remaining history-conditioned mixture weight.

- `image_only`: ignore history.
- `always_prior_eps02`: original strong history expert.
- `previous_hard_guard`: previously selected rule, epsilon 0.5, ledger consistency and likelihood support threshold 0.001; frozen from the earlier experiment.
- `rule_soft_prior` / `rule_soft_posterior`: continuous rules using overlap, ledger jumps, observed count and age; parameters selected on validation.
- `linear` / `mlp17,37,57`: learned sigmoid gate; MLP has 32 and 16 hidden units, three training seeds.
- `_soft`: continuous posterior mixture; `_soft_reject`: set g=0 below a validation-selected threshold; `_hard`: threshold to g=0 or 1.
- `_prior_mix`: apply the same posterior-trained gate before prior fusion, as a fusion-semantics ablation. This is not a separately optimized learned prior gate.

## Overall results

### test

| Method | Exact % | MAE kWh | NLL | ECE | Image correct → wrong | Wrong → correct | Mean g | Accepted at .95 / wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| always_prior_eps02 | 83.11 | 1612.41 | 1.179 | 0.025 | 51 | 35 | 0.874 | 1514 / 13 |
| image_only | 83.89 | 3092.27 | 1.115 | 0.016 | 0 | 0 | 0.000 | 1549 / 6 |
| linear_hard | 84.57 | 1940.38 | 1.082 | 0.012 | 21 | 35 | 0.749 | 1548 / 8 |
| linear_prior_mix | 84.67 | 1828.81 | 0.993 | 0.016 | 17 | 33 | 0.463 | 1567 / 5 |
| linear_soft | 84.77 | 1662.01 | 0.985 | 0.008 | 15 | 33 | 0.463 | 1529 / 3 |
| linear_soft_reject | 84.77 | 1662.01 | 0.985 | 0.008 | 15 | 33 | 0.463 | 1529 / 3 |
| mlp17_hard | 84.72 | 2069.49 | 1.057 | 0.013 | 18 | 35 | 0.277 | 1569 / 7 |
| mlp17_prior_mix | 84.81 | 1855.79 | 0.984 | 0.015 | 14 | 33 | 0.191 | 1570 / 6 |
| mlp17_soft | 84.96 | 1667.96 | 0.978 | 0.011 | 12 | 34 | 0.191 | 1544 / 4 |
| mlp17_soft_reject | 84.96 | 1667.96 | 0.978 | 0.011 | 12 | 34 | 0.191 | 1544 / 4 |
| mlp37_hard | 84.77 | 2058.58 | 1.069 | 0.014 | 17 | 35 | 0.527 | 1555 / 8 |
| mlp37_prior_mix | 84.81 | 1871.16 | 0.986 | 0.015 | 14 | 33 | 0.311 | 1569 / 5 |
| **mlp37_soft** | 85.01 | 1692.34 | 0.979 | 0.010 | 11 | 34 | 0.311 | 1537 / 3 |
| mlp37_soft_reject | 85.01 | 1692.34 | 0.979 | 0.010 | 11 | 34 | 0.311 | 1537 / 3 |
| mlp57_hard | 84.91 | 1932.91 | 1.044 | 0.014 | 13 | 34 | 0.471 | 1564 / 8 |
| mlp57_prior_mix | 84.96 | 1862.01 | 0.978 | 0.015 | 12 | 34 | 0.343 | 1565 / 5 |
| mlp57_soft | 85.16 | 1752.54 | 0.974 | 0.013 | 9 | 35 | 0.343 | 1548 / 3 |
| mlp57_soft_reject | 85.16 | 1752.54 | 0.974 | 0.013 | 9 | 35 | 0.343 | 1548 / 3 |
| previous_hard_guard | 84.67 | 1796.66 | 0.993 | 0.016 | 17 | 33 | 0.260 | 1568 / 6 |
| rule_soft_posterior | 84.91 | 1725.50 | 1.010 | 0.020 | 5 | 26 | 0.135 | 1535 / 4 |
| rule_soft_prior | 84.33 | 1671.60 | 1.030 | 0.017 | 26 | 35 | 0.402 | 1563 / 7 |
### ood

| Method | Exact % | MAE kWh | NLL | ECE | Image correct → wrong | Wrong → correct | Mean g | Accepted at .95 / wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| always_prior_eps02 | 80.66 | 291.30 | 1.364 | 0.042 | 43 | 11 | 1.000 | 744 / 13 |
| image_only | 83.79 | 2092.45 | 1.081 | 0.021 | 0 | 0 | 0.000 | 775 / 4 |
| linear_hard | 81.64 | 679.71 | 1.307 | 0.033 | 32 | 10 | 0.900 | 751 / 12 |
| linear_prior_mix | 82.71 | 672.04 | 1.075 | 0.019 | 22 | 11 | 0.573 | 783 / 8 |
| linear_soft | 83.50 | 375.27 | 1.009 | 0.012 | 15 | 12 | 0.573 | 737 / 4 |
| linear_soft_reject | 83.50 | 375.27 | 1.009 | 0.012 | 15 | 12 | 0.573 | 737 / 4 |
| mlp17_hard | 83.01 | 611.18 | 1.215 | 0.028 | 17 | 9 | 0.285 | 780 / 10 |
| mlp17_prior_mix | 83.20 | 655.77 | 1.053 | 0.021 | 17 | 11 | 0.184 | 783 / 6 |
| mlp17_soft | 83.40 | 580.74 | 1.003 | 0.011 | 13 | 9 | 0.184 | 765 / 3 |
| mlp17_soft_reject | 83.40 | 580.74 | 1.003 | 0.011 | 13 | 9 | 0.184 | 765 / 3 |
| mlp37_hard | 82.71 | 647.26 | 1.249 | 0.027 | 20 | 9 | 0.594 | 765 / 11 |
| mlp37_prior_mix | 83.11 | 632.53 | 1.063 | 0.022 | 17 | 10 | 0.348 | 781 / 6 |
| **mlp37_soft** | 83.30 | 459.18 | 1.007 | 0.009 | 14 | 9 | 0.348 | 755 / 4 |
| mlp37_soft_reject | 83.30 | 459.18 | 1.007 | 0.009 | 14 | 9 | 0.348 | 755 / 4 |
| mlp57_hard | 83.20 | 873.22 | 1.219 | 0.026 | 14 | 8 | 0.510 | 768 / 9 |
| mlp57_prior_mix | 83.20 | 790.93 | 1.066 | 0.026 | 15 | 9 | 0.358 | 780 / 5 |
| mlp57_soft | 83.69 | 709.43 | 1.018 | 0.017 | 9 | 8 | 0.358 | 764 / 4 |
| mlp57_soft_reject | 83.69 | 709.43 | 1.018 | 0.017 | 9 | 8 | 0.358 | 764 / 4 |
| previous_hard_guard | 82.42 | 537.77 | 1.073 | 0.025 | 24 | 10 | 0.356 | 781 / 6 |
| rule_soft_posterior | 84.18 | 591.17 | 1.006 | 0.017 | 6 | 10 | 0.165 | 757 / 3 |
| rule_soft_prior | 82.23 | 406.94 | 1.178 | 0.029 | 26 | 10 | 0.493 | 776 / 10 |

## Scenario results

| Split | Scenario | Method | N | Exact % | Harmed | Corrected | Mean g |
|---|---|---|---:|---:|---:|---:|---:|
| test | clean | image_only | 258 | 84.88 | 0 | 0 | 0.000 |
| test | clean | mlp37_soft | 258 | 88.37 | 1 | 10 | 0.565 |
| test | clean | previous_hard_guard | 258 | 88.37 | 1 | 10 | 0.494 |
| test | clean | rule_soft_posterior | 258 | 88.37 | 1 | 10 | 0.300 |
| test | missing | image_only | 258 | 83.72 | 0 | 0 | 0.000 |
| test | missing | mlp37_soft | 258 | 87.98 | 0 | 11 | 0.390 |
| test | missing | previous_hard_guard | 258 | 87.60 | 1 | 11 | 0.496 |
| test | missing | rule_soft_posterior | 258 | 86.43 | 0 | 7 | 0.252 |
| test | none | image_only | 258 | 81.01 | 0 | 0 | 0.000 |
| test | none | mlp37_soft | 258 | 81.01 | 0 | 0 | 0.000 |
| test | none | previous_hard_guard | 258 | 81.01 | 0 | 0 | 0.000 |
| test | none | rule_soft_posterior | 258 | 81.01 | 0 | 0 | 0.000 |
| test | replaced | image_only | 258 | 81.78 | 0 | 0 | 0.000 |
| test | replaced | mlp37_soft | 258 | 80.62 | 3 | 0 | 0.385 |
| test | replaced | previous_hard_guard | 258 | 81.01 | 2 | 0 | 0.068 |
| test | replaced | rule_soft_posterior | 258 | 81.78 | 0 | 0 | 0.026 |
| test | stale_history | image_only | 252 | 85.71 | 0 | 0 | 0.000 |
| test | stale_history | mlp37_soft | 252 | 87.30 | 4 | 8 | 0.209 |
| test | stale_history | previous_hard_guard | 252 | 86.51 | 6 | 8 | 0.460 |
| test | stale_history | rule_soft_posterior | 252 | 86.90 | 2 | 5 | 0.158 |
| test | unrelated_history | image_only | 254 | 85.83 | 0 | 0 | 0.000 |
| test | unrelated_history | mlp37_soft | 254 | 85.43 | 1 | 0 | 0.392 |
| test | unrelated_history | previous_hard_guard | 254 | 85.43 | 1 | 0 | 0.043 |
| test | unrelated_history | rule_soft_posterior | 254 | 85.43 | 1 | 0 | 0.020 |
| test | usage_shift | image_only | 252 | 85.71 | 0 | 0 | 0.000 |
| test | usage_shift | mlp37_soft | 252 | 87.70 | 0 | 5 | 0.451 |
| test | usage_shift | previous_hard_guard | 252 | 85.32 | 5 | 4 | 0.482 |
| test | usage_shift | rule_soft_posterior | 252 | 87.30 | 0 | 4 | 0.292 |
| test | wrong_digit | image_only | 258 | 82.56 | 0 | 0 | 0.000 |
| test | wrong_digit | mlp37_soft | 258 | 81.78 | 2 | 0 | 0.096 |
| test | wrong_digit | previous_hard_guard | 258 | 82.17 | 1 | 0 | 0.047 |
| test | wrong_digit | rule_soft_posterior | 258 | 82.17 | 1 | 0 | 0.031 |
| ood | gradual_drift | image_only | 258 | 82.17 | 0 | 0 | 0.000 |
| ood | gradual_drift | mlp37_soft | 258 | 82.56 | 2 | 3 | 0.425 |
| ood | gradual_drift | previous_hard_guard | 258 | 81.78 | 3 | 2 | 0.236 |
| ood | gradual_drift | rule_soft_posterior | 258 | 83.33 | 0 | 3 | 0.133 |
| ood | shifted_ledger | image_only | 258 | 83.72 | 0 | 0 | 0.000 |
| ood | shifted_ledger | mlp37_soft | 258 | 82.17 | 7 | 3 | 0.473 |
| ood | shifted_ledger | previous_hard_guard | 258 | 81.40 | 9 | 3 | 0.372 |
| ood | shifted_ledger | rule_soft_posterior | 258 | 84.11 | 3 | 4 | 0.217 |
| ood | stale_long | image_only | 256 | 86.33 | 0 | 0 | 0.000 |
| ood | stale_long | mlp37_soft | 256 | 85.16 | 5 | 2 | 0.115 |
| ood | stale_long | previous_hard_guard | 256 | 84.77 | 8 | 4 | 0.400 |
| ood | stale_long | rule_soft_posterior | 256 | 86.72 | 1 | 2 | 0.061 |
| ood | usage_shift_extreme | image_only | 252 | 82.94 | 0 | 0 | 0.000 |
| ood | usage_shift_extreme | mlp37_soft | 252 | 83.33 | 0 | 1 | 0.378 |
| ood | usage_shift_extreme | previous_hard_guard | 252 | 81.75 | 4 | 1 | 0.417 |
| ood | usage_shift_extreme | rule_soft_posterior | 252 | 82.54 | 2 | 1 | 0.248 |

## Validation choices

OCR temperature: 4.0681. Feature normalization is fit only on train records, and standardized features are clipped to ±8.

| Model | Best epoch | Validation NLL | Soft rejection threshold | Hard threshold |
|---|---:|---:|---:|---:|
| linear | 23 | 0.9577 | 0.0 | 0.25 |
| mlp17 | 18 | 0.9558 | 0.0 | 0.25 |
| mlp37 | 16 | 0.9527 | 0.0 | 0.25 |
| mlp57 | 25 | 0.9559 | 0.0 | 0.25 |

## Paired uncertainty

5,000 paired bootstrap resamples by independent room record. These intervals do not correct for all exploratory model comparisons.

| Split | Selected minus reference | Difference, percentage points | 95% interval |
|---|---|---:|---|
| test | image_only | +1.12 | [+0.49, +1.81] |
| test | previous_hard_guard | +0.34 | [+0.00, +0.68] |
| test | rule_soft_posterior | +0.10 | [-0.29, +0.49] |
| ood | image_only | -0.49 | [-1.37, +0.39] |
| ood | previous_hard_guard | +0.88 | [+0.20, +1.66] |
| ood | rule_soft_posterior | -0.88 | [-1.56, -0.20] |

## Limits and reproduction

- Thousands of generated histories support a simulation experiment; they do not establish relevance calibration on real ledgers.
- A gate can reduce damage and still change correct readings to wrong ones. Check harmed counts and MAE along with accuracy.
- Soft mixture posterior confidence is not calibrated again after gate fitting. The .95 acceptance column is a fixed diagnostic threshold, not a validated billing policy.
- Novel error families have different frequencies and severity than training; report ID and OOD separately.
- The current CLI expects five cropped, aligned frames of a six-wheel meter (five integer wheels plus decimal). No detector or real-burst validation is added.

```powershell
.venv/Scripts/python.exe -m meterread.training.history_gate
# Reuse verified generated records/logits to retrain only the gates:
.venv/Scripts/python.exe -m meterread.training.history_gate --reuse-data
.venv/Scripts/python.exe -m meterread.reporting.report_history_gate
```

Generated ledgers: `runs/learned_history_gate/data/{train,validation,test,ood}.jsonl`; frozen OCR evidence: matching `.npz` files. Seeds, hashes and split provenance: `data/manifest.json`.

Observed monthly ledger table: `runs/learned_history_gate/data/ledger_months.csv`, 87,339 rows, with no current truth or scenario labels. Missing readings remain blank.

Selected model: `runs/learned_history_gate/gate.pt`; raw predictions and summaries: `test_details.csv`, `ood_details.csv`, `test_summary.json`, `ood_summary.json`.


# Additional inference baselines and SR + history

Reproducible local evaluation completed on the 6 GB GPU; no additional network training in this round.

- Image evaluation: 2,422 cases, 37 configurations (including existing reference methods).
- 1,536 dbortnik glyph-composition cases = 256 strips × 6 severities; 768 rendered cases = 128 strips × 6 severities.
- 96 yamaton photographs and 22 Quanhui photographs remain single-frame, separate domains.
- Validation: 2,304 separate cases; ensemble weights/routing margins and temperatures fixed before test inference.
- History: 128 new simulated rooms × 5 scenarios × 6 severities = 3,840 cases.
- Image tables score the complete supplied 5/6-wheel label. History tables score only the five integer kWh wheels.

## Findings

- Glyph composition: student logit fusion 81.58%; validation-selected fixed/student ensemble 81.71%.
- Rendered strips: student logit fusion 80.73%; the ensemble 81.77%. Both paired gain intervals include zero; the improvement is not conclusive.
- Pixel averaging/median and CLAHE did not beat OCR-level fusion. Sharpest-frame selection also lost to using the complete burst.
- On 96 yamaton photographs, the strongest candidate in this additional run remained Bicubic (59/96). The earlier official Real-ESRGAN reference remains higher at 65/96; no new real-domain breakthrough.
- New simulated history benchmark, student + 5 frames: image-only 85.39%; guarded prior 86.67%. With clean history: 85.68% → 90.10%.
- Student pipeline correct-to-wrong changes: original consumption prior 75; guarded prior 13. These remaining errors must not be hidden by an average accuracy gain.

## Image results

| Configuration | dbortnik | real_water | real_yamaton_water_six_integer_wheels | synthetic_renderer |
|---|---:|---:|---:|---:|
| Bicubic_1 | 68.55% | 4.55% | 61.46% | 72.14% |
| Bicubic_SR_mix_1 | 72.40% | 4.55% | 54.17% | 73.70% |
| Bicubic_SR_mix_5 | 76.63% | — | — | 79.69% |
| Bicubic_SR_route_1 | 72.46% | 4.55% | 61.46% | 74.35% |
| Bicubic_SR_route_5 | 76.76% | — | — | 79.69% |
| Bicubic_confidence_5 | 71.68% | — | — | 77.86% |
| Bicubic_logit_sum_5 | 71.68% | — | — | 77.60% |
| Bicubic_majority_5 | 70.70% | — | — | 76.43% |
| Bicubic_pixel_mean_5 | 68.62% | — | — | 72.01% |
| Bicubic_pixel_median_5 | 68.16% | — | — | 71.74% |
| Bicubic_sharpest_5 | 69.27% | — | — | 74.61% |
| Bicubic_sharpness_5 | 71.61% | — | — | 77.99% |
| Bicubic_soft_vote_5 | 71.22% | — | — | 77.08% |
| CLAHE_1 | 64.84% | 9.09% | 54.17% | 69.66% |
| CLAHE_5 | 69.66% | — | — | 75.65% |
| Fixed_student_mix_1 | 77.08% | 4.55% | 47.92% | 75.91% |
| Fixed_student_mix_5 | 81.71% | — | — | 81.77% |
| Fixed_student_route_1 | 77.41% | 9.09% | 39.58% | 75.13% |
| Fixed_student_route_5 | 81.71% | — | — | 81.77% |
| Joint_student_1 | 77.21% | 9.09% | 21.88% | 75.13% |
| Joint_student_confidence_5 | 81.71% | — | — | 81.77% |
| Joint_student_logit_sum_5 | 81.58% | — | — | 80.73% |
| Joint_student_majority_5 | 80.92% | — | — | 80.21% |
| Joint_student_sharpest_5 | 78.12% | — | — | 77.86% |
| Joint_student_sharpness_5 | 81.38% | — | — | 81.38% |
| Joint_student_soft_vote_5 | 81.64% | — | — | 80.86% |
| SR_nonGAN_1 | 72.53% | 4.55% | 46.88% | 73.70% |
| SR_nonGAN_confidence_5 | 76.89% | — | — | 80.08% |
| SR_nonGAN_logit_sum_5 | 76.50% | — | — | 80.08% |
| SR_nonGAN_majority_5 | 76.37% | — | — | 79.17% |
| SR_nonGAN_pixel_mean_5 | 74.22% | — | — | 76.56% |
| SR_nonGAN_pixel_median_5 | 73.11% | — | — | 74.35% |
| SR_nonGAN_sharpest_5 | 73.31% | — | — | 75.91% |
| SR_nonGAN_sharpness_5 | 76.30% | — | — | 80.21% |
| SR_nonGAN_soft_vote_5 | 76.76% | — | — | 79.56% |
| Unsharp_1 | 69.27% | 4.55% | 58.33% | 72.79% |
| Unsharp_5 | 72.59% | — | — | 78.26% |

Method definitions: `_1` uses the first frame; `logit_sum_5` sums five OCR logits; `soft_vote_5` averages probabilities; `majority_5` votes per wheel; `sharpest_5` selects maximum Laplacian variance; `sharpness_5` weights logits by that variance; `confidence_5` weights logits by inverse entropy. Pixel mean/median merges LR pixels before OCR/SR, without registration. CLAHE and Unsharp use fixed parameters, followed by bicubic and the frozen OCR.

`SR_nonGAN` uses the frozen-OCR SR run; `Joint_student` uses the joint-trained SR and its matched student. `Fixed_student_mix` ensembles these two complete pipelines. Probability mixtures and confidence routers use separately calibrated component distributions.

## Validation-selected ensembles

| Configuration | Selected SR/student weight or route margin | Validation exact |
|---|---:|---:|
| Bicubic_SR_mix_1 | 0.75 | 73.48% |
| Fixed_student_mix_1 | 0.5 | 76.69% |
| Bicubic_SR_route_1 | 0 | 73.96% |
| Fixed_student_route_1 | -0.1 | 76.78% |
| Bicubic_SR_mix_5 | 1 | 78.08% |
| Fixed_student_mix_5 | 0.75 | 81.99% |
| Bicubic_SR_route_5 | -0.1 | 78.21% |
| Fixed_student_route_5 | 0 | 81.55% |

## SR plus simulated history

Global guard selected on validation: `{"eps": 0.5, "max_changes": 5, "threshold": 0.001, "validation_exact": 0.803125}`.

The guarded prior rejects an anomalous final ledger jump, low image likelihood support for the prior window, or excessive digit edits. It never reads the injected scenario/error tags. The guard is selected jointly across all image methods and scenarios.

The selected max_changes=5 leaves the digit-edit limit inactive for five-wheel readings. The new variant combines ledger consistency checks with a larger outlier weight (epsilon 0.5 versus 0.02); this experiment does not isolate their individual contributions. Selection optimizes exact accuracy, not MAE. Guarded MAE can exceed the original strong prior even while exact accuracy improves.

| Scenario | Image model | Fusion | N | Integer exact | MAE kWh | Correct image harmed | Wrong image corrected |
|---|---|---|---:|---:|---:|---:|---:|
| ALL | Bicubic_5 | consumption_prior_eps02 | 3840 | 78.83% | 1805.76 | 186 | 67 |
| ALL | Bicubic_5 | guarded_prior | 3840 | 83.18% | 2217.56 | 15 | 63 |
| ALL | Bicubic_5 | image_only | 3840 | 81.93% | 3622.61 | 0 | 0 |
| ALL | Bicubic_5 | uniform_window | 3840 | 81.54% | 1844.66 | 75 | 60 |
| ALL | History_only | prior_MAP | 3072 | 1.37% | 8873.45 | 0 | 0 |
| ALL | Joint_student_5 | consumption_prior_eps02 | 3840 | 85.08% | 1616.33 | 75 | 63 |
| ALL | Joint_student_5 | guarded_prior | 3840 | 86.67% | 1854.35 | 13 | 62 |
| ALL | Joint_student_5 | image_only | 3840 | 85.39% | 2825.20 | 0 | 0 |
| ALL | Joint_student_5 | uniform_window | 3840 | 85.13% | 1651.67 | 62 | 52 |
| ALL | SR_nonGAN_5 | consumption_prior_eps02 | 3840 | 80.34% | 1611.20 | 204 | 56 |
| ALL | SR_nonGAN_5 | guarded_prior | 3840 | 85.13% | 1830.64 | 19 | 55 |
| ALL | SR_nonGAN_5 | image_only | 3840 | 84.19% | 2812.64 | 0 | 0 |
| ALL | SR_nonGAN_5 | uniform_window | 3840 | 83.54% | 1632.94 | 79 | 54 |
| clean | Bicubic_5 | consumption_prior_eps02 | 768 | 86.33% | 5.46 | 4 | 38 |
| clean | Bicubic_5 | guarded_prior | 768 | 86.33% | 282.70 | 2 | 36 |
| clean | Bicubic_5 | image_only | 768 | 81.90% | 3322.14 | 0 | 0 |
| clean | Bicubic_5 | uniform_window | 768 | 85.16% | 54.97 | 0 | 25 |
| clean | History_only | prior_MAP | 768 | 3.91% | 61.37 | 0 | 0 |
| clean | Joint_student_5 | consumption_prior_eps02 | 768 | 89.97% | 4.50 | 3 | 36 |
| clean | Joint_student_5 | guarded_prior | 768 | 90.10% | 9.08 | 2 | 36 |
| clean | Joint_student_5 | image_only | 768 | 85.68% | 2141.06 | 0 | 0 |
| clean | Joint_student_5 | uniform_window | 768 | 88.67% | 35.66 | 0 | 23 |
| clean | SR_nonGAN_5 | consumption_prior_eps02 | 768 | 87.24% | 5.51 | 6 | 31 |
| clean | SR_nonGAN_5 | guarded_prior | 768 | 87.50% | 163.44 | 3 | 30 |
| clean | SR_nonGAN_5 | image_only | 768 | 83.98% | 2559.21 | 0 | 0 |
| clean | SR_nonGAN_5 | uniform_window | 768 | 86.98% | 44.61 | 0 | 23 |
| missing | Bicubic_5 | consumption_prior_eps02 | 768 | 83.72% | 45.44 | 14 | 28 |
| missing | Bicubic_5 | guarded_prior | 768 | 84.90% | 331.18 | 4 | 27 |
| missing | Bicubic_5 | image_only | 768 | 81.90% | 3322.14 | 0 | 0 |
| missing | Bicubic_5 | uniform_window | 768 | 84.90% | 48.41 | 2 | 25 |
| missing | History_only | prior_MAP | 768 | 1.56% | 137.36 | 0 | 0 |
| missing | Joint_student_5 | consumption_prior_eps02 | 768 | 88.15% | 107.90 | 7 | 26 |
| missing | Joint_student_5 | guarded_prior | 768 | 88.41% | 119.09 | 5 | 26 |
| missing | Joint_student_5 | image_only | 768 | 85.68% | 2141.06 | 0 | 0 |
| missing | Joint_student_5 | uniform_window | 768 | 88.28% | 34.27 | 0 | 20 |
| missing | SR_nonGAN_5 | consumption_prior_eps02 | 768 | 85.03% | 20.61 | 16 | 24 |
| missing | SR_nonGAN_5 | guarded_prior | 768 | 86.46% | 183.52 | 5 | 24 |
| missing | SR_nonGAN_5 | image_only | 768 | 83.98% | 2559.21 | 0 | 0 |
| missing | SR_nonGAN_5 | uniform_window | 768 | 86.72% | 42.08 | 1 | 22 |
| none | Bicubic_5 | consumption_prior_eps02 | 768 | 81.90% | 3322.14 | 0 | 0 |
| none | Bicubic_5 | guarded_prior | 768 | 81.90% | 3322.14 | 0 | 0 |
| none | Bicubic_5 | image_only | 768 | 81.90% | 3322.14 | 0 | 0 |
| none | Bicubic_5 | uniform_window | 768 | 81.90% | 3322.14 | 0 | 0 |
| none | Joint_student_5 | consumption_prior_eps02 | 768 | 85.68% | 2141.06 | 0 | 0 |
| none | Joint_student_5 | guarded_prior | 768 | 85.68% | 2141.06 | 0 | 0 |
| none | Joint_student_5 | image_only | 768 | 85.68% | 2141.06 | 0 | 0 |
| none | Joint_student_5 | uniform_window | 768 | 85.68% | 2141.06 | 0 | 0 |
| none | SR_nonGAN_5 | consumption_prior_eps02 | 768 | 83.98% | 2559.21 | 0 | 0 |
| none | SR_nonGAN_5 | guarded_prior | 768 | 83.98% | 2559.21 | 0 | 0 |
| none | SR_nonGAN_5 | image_only | 768 | 83.98% | 2559.21 | 0 | 0 |
| none | SR_nonGAN_5 | uniform_window | 768 | 83.98% | 2559.21 | 0 | 0 |
| replaced | Bicubic_5 | consumption_prior_eps02 | 768 | 81.25% | 4598.77 | 6 | 0 |
| replaced | Bicubic_5 | guarded_prior | 768 | 81.77% | 4309.36 | 2 | 0 |
| replaced | Bicubic_5 | image_only | 768 | 82.03% | 4824.49 | 0 | 0 |
| replaced | Bicubic_5 | uniform_window | 768 | 80.08% | 5117.37 | 15 | 0 |
| replaced | History_only | prior_MAP | 768 | 0.00% | 32983.60 | 0 | 0 |
| replaced | Joint_student_5 | consumption_prior_eps02 | 768 | 83.33% | 5139.86 | 7 | 0 |
| replaced | Joint_student_5 | guarded_prior | 768 | 84.11% | 5090.88 | 1 | 0 |
| replaced | Joint_student_5 | image_only | 768 | 84.24% | 5561.79 | 0 | 0 |
| replaced | Joint_student_5 | uniform_window | 768 | 81.51% | 5542.62 | 21 | 0 |
| replaced | SR_nonGAN_5 | consumption_prior_eps02 | 768 | 84.24% | 4431.78 | 6 | 0 |
| replaced | SR_nonGAN_5 | guarded_prior | 768 | 84.51% | 3982.64 | 4 | 0 |
| replaced | SR_nonGAN_5 | image_only | 768 | 85.03% | 3826.36 | 0 | 0 |
| replaced | SR_nonGAN_5 | uniform_window | 768 | 82.68% | 4840.09 | 18 | 0 |
| wrong_digit | Bicubic_5 | consumption_prior_eps02 | 768 | 60.94% | 1057.01 | 162 | 1 |
| wrong_digit | Bicubic_5 | guarded_prior | 768 | 80.99% | 2842.42 | 7 | 0 |
| wrong_digit | Bicubic_5 | image_only | 768 | 81.90% | 3322.14 | 0 | 0 |
| wrong_digit | Bicubic_5 | uniform_window | 768 | 75.65% | 680.40 | 58 | 10 |
| wrong_digit | History_only | prior_MAP | 768 | 0.00% | 2311.47 | 0 | 0 |
| wrong_digit | Joint_student_5 | consumption_prior_eps02 | 768 | 78.26% | 688.35 | 58 | 1 |
| wrong_digit | Joint_student_5 | guarded_prior | 768 | 85.03% | 1911.65 | 5 | 0 |
| wrong_digit | Joint_student_5 | image_only | 768 | 85.68% | 2141.06 | 0 | 0 |
| wrong_digit | Joint_student_5 | uniform_window | 768 | 81.51% | 504.74 | 41 | 9 |
| wrong_digit | SR_nonGAN_5 | consumption_prior_eps02 | 768 | 61.20% | 1038.87 | 176 | 1 |
| wrong_digit | SR_nonGAN_5 | guarded_prior | 768 | 83.20% | 2264.37 | 7 | 1 |
| wrong_digit | SR_nonGAN_5 | image_only | 768 | 83.98% | 2559.21 | 0 | 0 |
| wrong_digit | SR_nonGAN_5 | uniform_window | 768 | 77.34% | 678.69 | 60 | 9 |

## Paired uncertainty

Exploratory 5,000-resample percentile bootstrap intervals, clustering all severities by source strip and all history scenarios by simulated room. These intervals do not correct for trying multiple baselines or make the reused real sets an untouched holdout.

| Domain/model | Comparison A minus B | Clusters | Difference, percentage points | 95% interval |
|---|---|---:|---:|---:|
| dbortnik | Joint_student_soft_vote_5 − Joint_student_logit_sum_5 | 256 | +0.07 | [-0.39, +0.59] |
| synthetic_renderer | Joint_student_soft_vote_5 − Joint_student_logit_sum_5 | 128 | +0.13 | [-0.78, +1.04] |
| dbortnik | Fixed_student_mix_5 − Joint_student_logit_sum_5 | 256 | +0.13 | [-0.39, +0.65] |
| synthetic_renderer | Fixed_student_mix_5 − Joint_student_logit_sum_5 | 128 | +1.04 | [-0.26, +2.21] |
| Bicubic_5 | guarded_prior − image_only | 128 | +1.25 | [+0.68, +1.85] |
| SR_nonGAN_5 | guarded_prior − image_only | 128 | +0.94 | [+0.36, +1.54] |
| Joint_student_5 | guarded_prior − image_only | 128 | +1.28 | [+0.70, +1.85] |

## Limits and reproduction

- Five-frame gains use simulated correlated bursts; there is still no real captured meter burst.
- The real photographs are reused exploratory test sets. Validation contains rendered and glyph-composition data, so routing has no real-domain validation guarantee.
- Consumption history is fully simulated with hand-set parameters; no real meter ledger or billing guarantee.
- History MAP is compared here; the new heuristic guard does not supply a calibrated posterior or update acceptance/billing thresholds.
- All candidates were run together; this report makes no isolated latency claim.

```powershell
.venv/Scripts/python.exe -m meterread.evaluation.baselines
.venv/Scripts/python.exe -m meterread.evaluation.sr_history
.venv/Scripts/python.exe -m meterread.reporting.report_additional_baselines
```

Raw predictions, calibration, hashes and JSON summaries: `runs/additional_baselines/` and `runs/sr_history_baselines/`.


# Kết quả mở rộng: SR ×2, GAN và nhiều frame

Các số liệu dưới đây lấy từ những lượt train/evaluate đã hoàn tất. Phương pháp là bản nhỏ học từ ý tưởng cuộc thi, chưa phải tái lập đội thắng.

## Kết quả chính

- Trên 96 ảnh yamaton chuẩn hóa về LR, Bicubic đúng 59/96 (61.5%); Real-ESRGAN pretrained đúng 65/96 (67.7%). Chưa suy rộng sang mọi công tơ.
- Strip ghép glyph thật rồi làm nhiễu: Bicubic một frame 68.6%; SR–OCR cùng học + EMA + 5 frame: không GAN 81.6%, có GAN 81.4%. Đây là cải thiện của cả pipeline, chưa tách riêng lợi ích adversarial.
- Kiểm tra chuyển nguồn yamaton: student có GAN 37.5%, Bicubic với OCR cố định 61.5%. Cần xem riêng khả năng chuyển miền của OCR cùng học.
- Qua 2 seed frozen OCR, chênh GAN − non-GAN trên glyph/5-frame từ -0.59 đến +0.26 điểm phần trăm. Các lượt nhỏ này chưa chứng minh adversarial loss là thành phần quyết định.

## Nguồn và thiết kế

[ICPR 2026 LRLPR](https://icpr26lrlpr.github.io/) kết thúc ngày 1/3/2026. [Bài tổng kết](https://arxiv.org/html/2604.22506v1#S3.SS1) mô tả đội nhất dùng SR/OCR, teacher guidance và gộp 5 frame. GAN trong thí nghiệm này là ablation riêng của project.

- OCR được fine-tune từ checkpoint pilot trên 4.096 strip render + 4.096 strip ghép glyph thật; 8 epoch, validation 256 render + 512 glyph composition. Test không vào train hoặc chọn checkpoint.
- SR RRDB nhỏ: 24×96 → 48×192, warm-up reconstruction rồi tách hai nhánh có/không adversarial từ cùng trọng số.
- Cả hai nhánh dùng cùng số epoch, mẫu và evaluator OCR. Joint student OCR/EMA, nếu có, báo riêng.
- Bộ mới: dbortnik (glyph thật, ghép thành strip) và yamaton (96 ảnh nước thật của một camera). Giữ 22 crop Quanhui cũ để kiểm tra hồi quy.
- Phần glyph tách nguồn trước khi ghép, có vùng đệm thời gian và không chung pixel hash. Định danh thiết bị chưa đủ để khẳng định khả năng tổng quát từ split nội bộ.
- Ảnh thật được chuẩn hóa xuống LR 24×96 để so cùng đầu vào SR. Đây không phải bộ LR/HR chụp thật. Native-crop reference, nếu có, dùng ảnh gốc resize trực tiếp cho OCR và phải đọc riêng.
- Chấm toàn chuỗi 6 số, hoặc đúng 5 số được cung cấp cho Quanhui; không suy ra kWh từ ảnh nước. Các số này khác metric 5 số phần nguyên của pilot đầu.

## Các lượt đã chạy

| Run | Seed train/data | Train/val | Warm-up + mỗi nhánh | Joint OCR | Phút epoch | Peak tensor MB |
|---|---|---|---|---|---:|---:|
| sr_mixed | 137/137 | 4096/384 | 4 + 4 | False | 13.2 | 355.0 |
| sr_mixed_seed237 | 237/137 | 4096/384 | 4 + 4 | False | 12.9 | 355.0 |
| sr_joint_mixed | 137/137 | 4096/384 | 4 + 4 | True | 14.7 | 361.2 |

## Exact-match theo nguồn

Từng bảng gộp các mức nhiễu đã chạy trong cùng nguồn. Các mức của cùng ảnh có tương quan; không coi số case nhân mức nhiễu là số đồng hồ độc lập. Five-frame dùng burst mô phỏng có tương quan; ảnh thật chỉ chạy một frame.

### dbortnik

| Method | sr_mixed | sr_mixed_seed237 | sr_joint_mixed |
|---|---:|---:|---:|
| Bicubic | 68.6% (1536 cases) | 68.6% (1536 cases) | 68.6% (1536 cases) |
| Bicubic_5frame | 71.7% (1536 cases) | 71.7% (1536 cases) | 71.7% (1536 cases) |
| NativeHR_reference | 100.0% (1536 cases) | 100.0% (1536 cases) | 100.0% (1536 cases) |
| RawLR | 0.0% (1536 cases) | 0.0% (1536 cases) | 0.0% (1536 cases) |
| RawLR_5frame | 0.0% (1536 cases) | 0.0% (1536 cases) | 0.0% (1536 cases) |
| RealESRGAN_x2plus | 68.0% (1536 cases) | — | — |
| RealESRGAN_x2plus_5frame | 72.7% (1536 cases) | — | — |
| SR_GAN | 72.5% (1536 cases) | 72.1% (1536 cases) | 70.2% (1536 cases) |
| SR_GAN_5frame | 76.8% (1536 cases) | 75.7% (1536 cases) | 74.0% (1536 cases) |
| SR_GAN_student | — | — | 76.5% (1536 cases) |
| SR_GAN_student_5frame | — | — | 81.4% (1536 cases) |
| SR_nonGAN | 72.5% (1536 cases) | 72.1% (1536 cases) | 70.8% (1536 cases) |
| SR_nonGAN_5frame | 76.5% (1536 cases) | 76.2% (1536 cases) | 74.3% (1536 cases) |
| SR_nonGAN_student | — | — | 77.2% (1536 cases) |
| SR_nonGAN_student_5frame | — | — | 81.6% (1536 cases) |

### real_water

| Method | sr_mixed | sr_mixed_seed237 | sr_joint_mixed |
|---|---:|---:|---:|
| Bicubic | 4.5% (22 cases) | 4.5% (22 cases) | 4.5% (22 cases) |
| NativeHR_reference | 9.1% (22 cases) | 9.1% (22 cases) | 9.1% (22 cases) |
| RawLR | 0.0% (22 cases) | 0.0% (22 cases) | 0.0% (22 cases) |
| RealESRGAN_x2plus | 4.5% (22 cases) | — | — |
| SR_GAN | 4.5% (22 cases) | 4.5% (22 cases) | 9.1% (22 cases) |
| SR_GAN_student | — | — | 9.1% (22 cases) |
| SR_nonGAN | 4.5% (22 cases) | 4.5% (22 cases) | 9.1% (22 cases) |
| SR_nonGAN_student | — | — | 9.1% (22 cases) |

### real_yamaton_water_six_integer_wheels

| Method | sr_mixed | sr_mixed_seed237 | sr_joint_mixed |
|---|---:|---:|---:|
| Bicubic | 61.5% (96 cases) | 61.5% (96 cases) | 61.5% (96 cases) |
| NativeHR_reference | 60.4% (96 cases) | 60.4% (96 cases) | 60.4% (96 cases) |
| RawLR | 0.0% (96 cases) | 0.0% (96 cases) | 0.0% (96 cases) |
| RealESRGAN_x2plus | 67.7% (96 cases) | — | — |
| SR_GAN | 51.0% (96 cases) | 47.9% (96 cases) | 58.3% (96 cases) |
| SR_GAN_student | — | — | 37.5% (96 cases) |
| SR_nonGAN | 46.9% (96 cases) | 45.8% (96 cases) | 57.3% (96 cases) |
| SR_nonGAN_student | — | — | 21.9% (96 cases) |

### synthetic_renderer

| Method | sr_mixed | sr_mixed_seed237 | sr_joint_mixed |
|---|---:|---:|---:|
| Bicubic | 72.1% (768 cases) | 72.1% (768 cases) | 72.1% (768 cases) |
| Bicubic_5frame | 77.6% (768 cases) | 77.6% (768 cases) | 77.6% (768 cases) |
| NativeHR_reference | 100.0% (768 cases) | 100.0% (768 cases) | 100.0% (768 cases) |
| RawLR | 0.0% (768 cases) | 0.0% (768 cases) | 0.0% (768 cases) |
| RawLR_5frame | 0.0% (768 cases) | 0.0% (768 cases) | 0.0% (768 cases) |
| RealESRGAN_x2plus | 68.1% (768 cases) | — | — |
| RealESRGAN_x2plus_5frame | 74.6% (768 cases) | — | — |
| SR_GAN | 74.0% (768 cases) | 74.0% (768 cases) | 73.3% (768 cases) |
| SR_GAN_5frame | 79.7% (768 cases) | 79.8% (768 cases) | 79.3% (768 cases) |
| SR_GAN_student | — | — | 75.4% (768 cases) |
| SR_GAN_student_5frame | — | — | 80.2% (768 cases) |
| SR_nonGAN | 73.7% (768 cases) | 74.5% (768 cases) | 73.3% (768 cases) |
| SR_nonGAN_5frame | 80.1% (768 cases) | 79.7% (768 cases) | 79.4% (768 cases) |
| SR_nonGAN_student | — | — | 75.1% (768 cases) |
| SR_nonGAN_student_5frame | — | — | 80.7% (768 cases) |

## Cách đọc kết quả

- So GAN với non-GAN trong cùng run để tách tác động adversarial; so 5-frame với 1-frame để tách tác động burst.
- Không gán cải thiện do OCR học thêm dữ liệu cho riêng SR/GAN. Bicubic cùng OCR mới là đối chứng trực tiếp.
- Joint student có trọng số OCR khác evaluator cố định, vì vậy metric `_student` đo pipeline cùng học, không phải tác động riêng của ảnh SR.
- RawLR đưa trực tiếp ảnh 24×96 vào OCR vốn được học ở kích thước 48×192. Đây là chẩn đoán lệch kích thước đầu vào; Bicubic là đối chứng chính cho SR.
- PSNR/SSIM chỉ có cho target tổng hợp/ghép rồi làm nhiễu. Ảnh thật thiếu HR chuẩn không có hai metric này.
- Hai seed chỉ cho biết độ nhạy ban đầu; mẫu từ một camera có tương quan và chưa thay thế kiểm thử nhiều công tơ điện.

## Kiểm tra

41 test qua; official pretrained strict-load và forward CUDA ×2 qua. Đã kiểm hash pixel + nhãn validation/test giống nhau giữa ba lượt; GAN và không GAN trong cùng lượt có cùng hash checkpoint warm-up. Chi tiết trong `artifacts/verification_sr.json`. Các checkpoint được chọn bằng validation, không chỉnh model hoặc ngưỡng bằng nhãn test sau khi xem bảng kết quả.

## File

- [Nghiên cứu pipeline biển số](../docs/1_2026-10-14_LICENSE_PLATE_PIPELINES.md).
- [Nguồn dataset, split và quyền sử dụng](../docs/0_2026-10-14_DATASETS_EXTENDED.md).
- [sr_mixed: summary](../runs/sr_mixed/sr_evaluation/summary.json), [chi tiết](../runs/sr_mixed/sr_evaluation/details.csv), [ảnh so sánh](../runs/sr_mixed/sr_evaluation/contact_sheet.png).
- [sr_mixed_seed237: summary](../runs/sr_mixed_seed237/sr_evaluation/summary.json), [chi tiết](../runs/sr_mixed_seed237/sr_evaluation/details.csv), [ảnh so sánh](../runs/sr_mixed_seed237/sr_evaluation/contact_sheet.png).
- [sr_joint_mixed: summary](../runs/sr_joint_mixed/sr_evaluation/summary.json), [chi tiết](../runs/sr_joint_mixed/sr_evaluation/details.csv), [ảnh so sánh](../runs/sr_joint_mixed/sr_evaluation/contact_sheet.png).


# Kết quả pilot công tơ cơ

Số liệu dưới đây đọc trực tiếp từ checkpoint/log/CSV đánh giá đã chạy trên máy hiện tại. Đây là pilot nghiên cứu trên crop, chưa phải kết quả thực địa hoàn chỉnh.

Train 2,048 ảnh tổng hợp, validation 256; ảnh 48×192, seed 42. Recognizer 16 epoch, mỗi restorer 6 epoch.

Thiết bị NVIDIA GeForce RTX 3060 Laptop GPU, PyTorch 2.5.1+cu118, device=cuda, AMP=True. VRAM tensor peak 971.01 MB, reserved 1066.00 MB. Tổng thời gian các epoch 9.2 phút (không gồm khởi tạo/đánh giá).

## Nhận xét chính

Đã chấm 960 trường hợp synthetic. Exact phần nguyên: B1 77.3%, không GAN B3 78.3%, nhiều mẫu GAN B5 77.5%. Chênh lệch nhỏ của pilot này chưa chứng minh lợi ích của GAN; các trường hợp lặp có cặp không phải mẫu độc lập.

Với lịch sử đúng, Ours đạt 85.9%, so với B1 78.1%. Khi ghi sai một chữ số lịch sử, Ours chỉ còn 26.6%. Prior hiện tại giúp một số ảnh mờ nhưng thiếu khả năng chống lỗi sổ.

Ours accept 190/960 trường hợp, trong đó 3 sai; sai số lớn nhất trong nhóm accept sai là 500 kWh. Ngưỡng rủi ro theo mô hình chưa bảo vệ được trước lỗi lịch sử; chưa dùng quyết định này để chốt hóa đơn thực tế.

Trên 22 crop nước thật, B1 đúng 3/22 chuỗi (13.6%). Khoảng cách synthetic → ảnh thật còn lớn. Giữ nguyên checkpoint và ngưỡng sau khi xem test; cần dữ liệu train đúng miền để cải thiện.

## Synthetic test

Mỗi ô scenario × severity có 32 trường hợp; K=8 mẫu phục hồi. Calibration dùng seed validation riêng, không dùng nhãn test. Các scenario dùng chung trường hợp nền để so sánh có cặp; không coi chúng là các thiết bị độc lập.

| Method | Exact phần nguyên | Đúng chữ số | MAE kWh | Coverage | Lỗi trong số accept |
|---|---:|---:|---:|---:|---:|
| B0_EasyOCR | 11.9% | 23.1% | 8887.12 | 0.0% | — |
| B1 | 77.3% | 88.6% | 5099.15 | 0.0% | — |
| B2_rl | 75.8% | 87.8% | 5311.19 | 0.0% | — |
| B2_wiener | 75.4% | 87.0% | 6032.99 | 0.0% | — |
| B3 | 78.3% | 89.9% | 4697.63 | 0.0% | — |
| B4 | 77.6% | 88.9% | 5191.31 | 0.0% | — |
| B5 | 77.5% | 88.9% | 5257.35 | 0.0% | — |
| B6 | 68.5% | 88.2% | 3253.79 | 10.7% | 0.0% |
| Ours | 67.7% | 88.7% | 2749.84 | 19.8% | 1.6% |
| Ours_no_water | 67.7% | 88.6% | 2760.25 | 19.4% | 1.1% |

| Method | ECE | AURC ↓ | Median latency ms | Tự tin ≥95% nhưng sai | Đổi B1 đúng thành sai |
|---|---:|---:|---:|---:|---:|
| B0_EasyOCR | 0.0431 | 0.6401 | 17.00 | 0.1% | 65.4% |
| B1 | 0.0380 | 0.0329 | 3.46 | 0.0% | 0.0% |
| B2_rl | 0.0380 | 0.0356 | 46.65 | 0.0% | 1.9% |
| B2_wiener | 0.0457 | 0.0370 | 5.26 | 0.0% | 2.7% |
| B3 | 0.0525 | 0.0303 | 8.74 | 0.0% | 1.0% |
| B4 | 0.0515 | 0.0312 | 8.17 | 0.0% | 1.9% |
| B5 | 0.0433 | 0.0315 | 26.93 | 0.0% | 1.9% |
| B6 | 0.0551 | 0.0702 | 27.43 | 0.1% | 12.7% |
| Ours | 0.0954 | 0.1155 | 27.38 | 3.4% | 14.5% |
| Ours_no_water | 0.0848 | 0.1017 | 27.36 | 2.3% | 14.4% |

Các MAE của OCR chỉ tính trên chuỗi có độ dài hợp lệ; exact accuracy vẫn tính cả đọc thất bại. Coverage dùng ngưỡng cố định của prototype. Giá 3.500 VND/kWh chỉ là tham số minh họa.

### Lịch sử và độ suy giảm

| Scenario | Mức | B1 exact | B5 exact | Ours exact | Ours coverage |
|---|---:|---:|---:|---:|---:|
| clean | 0 | 100.0% | 100.0% | 100.0% | 81.2% |
| clean | 1 | 96.9% | 96.9% | 96.9% | 81.2% |
| clean | 2 | 100.0% | 100.0% | 93.8% | 78.1% |
| clean | 3 | 84.4% | 93.8% | 96.9% | 53.1% |
| clean | 4 | 56.2% | 50.0% | 84.4% | 25.0% |
| clean | 5 | 31.2% | 28.1% | 43.8% | 6.2% |
| missing | 0 | 100.0% | 100.0% | 84.4% | 56.2% |
| missing | 1 | 96.9% | 96.9% | 84.4% | 53.1% |
| missing | 2 | 100.0% | 100.0% | 84.4% | 53.1% |
| missing | 3 | 84.4% | 93.8% | 81.2% | 34.4% |
| missing | 4 | 56.2% | 50.0% | 75.0% | 15.6% |
| missing | 5 | 31.2% | 28.1% | 34.4% | 3.1% |
| none | 0 | 100.0% | 100.0% | 100.0% | 0.0% |
| none | 1 | 96.9% | 96.9% | 96.9% | 0.0% |
| none | 2 | 100.0% | 100.0% | 100.0% | 0.0% |
| none | 3 | 84.4% | 93.8% | 93.8% | 0.0% |
| none | 4 | 56.2% | 50.0% | 50.0% | 0.0% |
| none | 5 | 31.2% | 28.1% | 28.1% | 0.0% |
| replaced | 0 | 100.0% | 100.0% | 100.0% | 0.0% |
| replaced | 1 | 100.0% | 100.0% | 100.0% | 0.0% |
| replaced | 2 | 100.0% | 100.0% | 100.0% | 0.0% |
| replaced | 3 | 75.0% | 81.2% | 78.1% | 0.0% |
| replaced | 4 | 46.9% | 40.6% | 40.6% | 0.0% |
| replaced | 5 | 21.9% | 28.1% | 25.0% | 0.0% |
| wrong_digit | 0 | 100.0% | 100.0% | 34.4% | 12.5% |
| wrong_digit | 1 | 96.9% | 96.9% | 34.4% | 12.5% |
| wrong_digit | 2 | 100.0% | 100.0% | 31.2% | 15.6% |
| wrong_digit | 3 | 84.4% | 93.8% | 28.1% | 12.5% |
| wrong_digit | 4 | 56.2% | 50.0% | 21.9% | 0.0% |
| wrong_digit | 5 | 31.2% | 28.1% | 9.4% | 0.0% |

## Kiểm tra nhỏ trên ảnh thật

22 crop đồng hồ nước đã kiểm nhãn bằng mắt, chỉ dùng test. 5 bánh số đặt vào 5 slot đầu của model, thêm slot cuối trống. Chỉ so chuỗi 5 số; không diễn giải thành kWh hoặc dùng lịch sử giả.

| Method | N | Exact 5 số | Đúng chữ số |
|---|---:|---:|---:|
| B0_EasyOCR | 22 | 4.5% | 15.5% |
| B1 | 22 | 13.6% | 59.1% |
| B2_rl | 22 | 9.1% | 61.8% |
| B2_wiener | 22 | 13.6% | 65.5% |
| B3 | 22 | 9.1% | 56.4% |
| B4 | 22 | 9.1% | 60.0% |
| B5 | 22 | 13.6% | 60.0% |

## Giới hạn cần giữ khi báo cáo

- B1 dùng crop đã căn thẳng; chưa train YOLO trên ảnh toàn công tơ.
- Prior ước lượng từ lịch sử giả lập; mô hình sinh tiêu thụ/tham số mùa chưa học từ sổ điện nước thật.
- GAN sinh biến thể phục hồi, không bảo đảm giữ chữ số; xem confident-wrong và harmful-change trong JSON.
- Risk là kỳ vọng theo giả định độc lập từng bánh số. Fused posterior chưa được calibration trên dữ liệu thực địa; ngưỡng accept chưa sẵn sàng chốt hóa đơn.
- 22 ảnh nước được chọn theo khả năng đọc, có thể tương quan cùng thiết bị, không đại diện công tơ điện nhà trọ.
- Chưa có đánh giá người đọc, dữ liệu Rạch Giá/Copel, hay benchmark điện thoại.

## File kết quả

- `runs/pilot/training.jsonl`: lịch sử huấn luyện.
- `runs/pilot/evaluation/details.csv`: mọi dự đoán synthetic.
- `runs/pilot/evaluation/summary.json`: nhóm metric, AURC và latency trên máy này.
- `runs/pilot/evaluation/risk_coverage.png`: risk–coverage.
- `runs/pilot/evaluation/contact_sheet.png`: ảnh rõ/nhiễu/phục hồi.
- `docs/0_2026-10-13_DATASETS.md`: nguồn và giới hạn dataset.

## Kiểm tra thực thi

Pytest: 28 passed. Đã chạy CUDA smoke đủ ba nhánh, pilot, synthetic evaluation, real evaluation và CLI inference có lịch sử.


