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
