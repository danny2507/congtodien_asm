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
