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
