# Full-Frame Meter Reading with Weakly Supervised Strip Localization

**Date:** 9 November 2026 · Method and protocol: [docs/0_2026-11-09_FULL_FRAME_LOCALIZATION.md](../docs/0_2026-11-09_FULL_FRAME_LOCALIZATION.md)

## 1. Motivation

All earlier experiments started from a **hand-cropped digit strip**. A meter reader in the field only has a photograph of the whole meter face, so the earlier pipeline could not run on its own. Hand-cropping also limited real-image evaluation to the 22 Quanhui images that had been boxed manually, although the Quanhui archive holds **1,070 full-frame photographs** whose readings are encoded in their filenames.

This experiment adds the missing stage: **find the wheel strip in the full photograph, rectify it, and read it**, without any box annotation for training.

## 2. Design

```
full frame 320x240
  -> StripLocalizer (ResNet-18 FPN + CenterNet-style heads) -> oriented strip box (cx, cy, h, pitch, angle)
  -> homography to a 24 x 16N strip, padded to 24x96
  -> bicubic x2 -> WheelRecognizer (adapted to real photographs) -> reading + confidence
```

| Component | Design decision | Why |
|---|---|---|
| Classical baseline | CLAHE → MSER glyph proposals → row grouping by height/alignment/spacing → line fit → homography | Uses the course's filtering and geometric-transformation material; tests whether a hand-designed detector is enough. |
| Pseudo-boxes from readings | For each training image, search ~10k oriented boxes and keep `argmax_b Σ_k log P(label_k \| crop(b))` under the frozen recognizer | Readings are free (filenames); boxes are not. The recognizer turns a reading label into a localization label. |
| Batched differentiable crops | `affine_grid` + `grid_sample` on the GPU | Scores thousands of candidate boxes per image in ~0.8 s. |
| StripLocalizer | ResNet-18 (ImageNet) with layer2+layer3 fused at stride 8; heads for centre heatmap (focal loss), offset, log-height, pitch/height ratio, angle | Only ~450 training images, so a pretrained backbone; one strip per image, so a single heatmap peak is decoded. Wheel count N is meter metadata and only sets the width. |
| Augmentation | Similarity transform applied to image *and* box; gamma, colour cast, Gaussian/motion blur, noise, JPEG | Robustness to the capture conditions studied in the rest of the project. A unit test checks that the box follows the warped image. |
| Recognizer adaptation | Fine-tune the glyph/synthetic `WheelRecognizer` on train-split crops at pseudo-boxes (filename labels), with box jitter and capture degradations; every batch is 50% old glyph/synthetic data | Closes the synthetic→real domain gap; jitter teaches tolerance to localization error; mixing limits forgetting. |
| Self-training round 2 | Re-estimate pseudo-boxes with the adapted recognizer, then retrain localizer and recognizer | A recognizer that reads real meters better gives better boxes, which give better training crops. |

## 3. Protocol

- Images grouped by reading string and split by hash: **train 449 / val 126 / test 487**. Labels of length 4/7 and two illegible images are excluded.
- The 22 manually boxed images are forced into test. Their boxes are used only to measure IoU and as a "manual crop" reference.
- Model selection uses val only. The localizer is selected by corner error on val pseudo-boxes. The recognizer is selected by exact match on val **read at localizer-predicted boxes**: val pseudo-boxes were chosen with the initial recognizer and the label, so scoring there would favour the initial recognizer (73.0% at pseudo-boxes vs 10.3% at predicted boxes).
- Round 2 was chosen over round 1 by val exact match (65.9% vs 39.7%).
- All localization methods use the same homography crop and the same recognizer. Primary metric: exact match of the full reading, including leading zeros.
- Caveats: filename labels are not audited, and meter identity is unknown, so one physical meter can appear in several splits with different readings.

## 4. Results

### 4.1 Pseudo-box quality (22 manually boxed images)

| Pseudo-boxes from | Mean IoU | IoU ≥ 0.5 | IoU ≥ 0.7 |
|---|---:|---:|---:|
| Glyph/synthetic recognizer (round 1) | 0.630 | 81.8% | 54.5% |
| Adapted recognizer (round 2) | **0.726** | **90.9%** | **63.6%** |

### 4.2 Localization on the 22 manually boxed test images (no label used)

| Localization | Mean IoU vs manual box | IoU ≥ 0.5 |
|---|---:|---:|
| Prior box (median train pseudo-box) | 0.596 | 68.2% |
| Classical MSER pipeline | 0.105 | 4.5% |
| StripLocalizer, round 1 | 0.685 | 95.5% |
| **StripLocalizer, round 2** | **0.733** | **100%** |

### 4.3 End-to-end reading on the 487-image test split

Exact match / per-digit accuracy (%).

| Localization | Recognizer | All (487) | 5 wheels (324) | 6 wheels (163) |
|---|---|---:|---:|---:|
| Prior box | Glyph/synthetic | 5.3 / 43.5 | 8.0 | 0.0 |
| Classical MSER | Glyph/synthetic | 0.0 / 11.8 | 0.0 | 0.0 |
| StripLocalizer r1 | Glyph/synthetic | 17.5 / 68.0 | 24.1 | 4.3 |
| Prior box | Adapted r1 | 30.6 / 75.2 | 44.8 | 2.5 |
| StripLocalizer r1 | Adapted r1 | 45.8 / 83.0 | 61.4 | 14.7 |
| Prior box | Adapted r2 | 39.8 / 80.7 | 54.9 | 9.8 |
| Classical MSER | Adapted r2 | 1.8 / 36.6 | 2.8 | 0.0 |
| **StripLocalizer r2** | **Adapted r2** | **63.4 / 91.4** | **76.5** | **37.4** |

### 4.4 The 22 audited images: before and after

| Pipeline on the same 22 Quanhui images | Exact |
|---|---:|
| Earlier pilot: best image-only method on manual crops (B1 CNN–BiLSTM / Wiener, clean) | 13.6% |
| Earlier report: CLAHE + OCR on manual crops, clean (L0) | 9.1% |
| Earlier report: Real-ESRGAN + learned history gate, five frames (L0–L5 attacked, simulated history) | 16.6% |
| Glyph/synthetic recognizer on manual crops (re-run here) | 9.1% |
| Adapted r2 recognizer on manual crops | 81.8% |
| **Full frame → StripLocalizer r2 → adapted r2 recognizer** | **81.8%** |

The automatic pipeline matches the manual crop on these images while removing the manual step. The gain over the earlier report comes mainly from the real-domain adaptation that the pseudo-boxes make possible: the same recognizer architecture reads 9.1% of the manual crops before adaptation and 81.8% after it.

### 4.5 Error analysis (round 2, test)

Per-position digit accuracy (%):

| Wheels | 1 | 2 | 3 | 4 | 5 | 6 | Exact ignoring last wheel |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 | 97.8 | 100 | 98.1 | 96.0 | **80.2** | – | 94.4 |
| 6 | 93.9 | 97.5 | 95.1 | 98.2 | 90.8 | **42.3** | 83.4 |

- **The fastest wheel dominates the errors.** It is usually caught between two digits, and the filename label then fixes one of the two. On 6-wheel meters the sixth wheel turns fastest and is read correctly only 42.3% of the time.
- **One-wheel offsets** occur on 6-wheel meters with wide wheel spacing: the box covers wheels 2–6 plus part of the frame.
- **Dark-window meters (LXSY type)** with light digits were a visible localization failure in round 1 (see the audited comparison figure); they were not measured separately.

Confidence (product of per-wheel maximum probabilities) versus accuracy, after temperature calibration on the val split (T = 1.54, fitted at localizer boxes; `meterread.training.calibrate_full_frame`), measured through the public `create_full_frame_reader` API:

| Accept if confidence ≥ | 0 | 0.5 | 0.8 | 0.9 | 0.95 |
|---|---:|---:|---:|---:|---:|
| Coverage | 100% | 60.6% | 40.7% | 30.2% | 20.9% |
| Accuracy of accepted readings | 63.7% | 84.1% | 96.0% | 98.0% | 99.0% |

Sequence-level expected calibration error (10 bins) is 0.038. At 0.8 the system auto-accepts 40.7% of photos with 96.0% accuracy and sends the rest to a person. This fits the intended use: suggesting readings for human review. Before calibration the recognizer was over-confident (at 0.95: 42.7% coverage, 94.7% accuracy). The API run gives 63.7% exact instead of 63.4% because it rounds box corners to 0.01 px, which flips one image.

### 4.6 Classical recognition versus the deep recognizer

To check whether a hand-designed recognizer is enough once the strip is found, a classical pipeline (`meterread.classical.digits`) reads **the same localizer quadrilaterals**:

1. homography to n slots of 50×40 px (grayscale)
2. CLAHE
3. polarity normalization from the median of slot centres (digits bright)
4. per slot: Gaussian blur, Otsu threshold, 2×2 opening, border clearing, connected components with size/shape/position rules; horizontally overlapping parts are merged
5. aspect-preserving 32×20 digit crop, then HOG (9 orientations, 8×5 cells)

It is trained on the same real training strips as the adapted deep recognizer (plus dbortnik glyphs as a variant). Classifier, segmentation variant, training data and hyperparameter were chosen on val (`meterread.evaluation.classical_reader`).

| Recognizer (same boxes) | Val exact | Test exact / digit | 22 audited, manual boxes |
|---|---:|---:|---:|
| Template matching (NCC to class means), CC-segmented | 0.0% | 1.0 / 23.5 | 0.0% |
| HOG + linear SVM (C = 0.01), CC-segmented | 25.4% | 22.2 / 71.0 | 18.2% |
| HOG + k-NN (k = 1), whole slot (no segmentation) | 27.0% | 21.4 / 70.6 | 4.5% |
| HOG + k-NN (k = 1), CC-segmented, polarity by hypothesis test | 27.8% | 27.3 / 74.2 | 31.8% |
| **HOG + k-NN (k = 1), CC-segmented** (selected on val) | **34.9%** | **29.8 / 75.4** | 27.3% |
| Deep WheelRecognizer, adapted r2 | 65.9% | **63.4 / 91.4** | **81.8%** |

Observations:
- **Segmentation helps.** CC segmentation lifts k-NN from 21.4% to 29.8% exact, because it removes frame and separator pixels and normalizes digit position.
- **Template matching is not broken; it does not transfer.** It reads 100% of clean dbortnik val glyphs but collapses on photographs, where fonts, stroke width, polarity and rolling digits vary more than a single mean template can absorb.
- **Polarity is the weakest classical step.** The stage figure shows strips where the centre-median rule picks the wrong polarity once a misaligned box lets separators into the slot centre. Choosing polarity by "which polarity gives more digit-shaped components" did not help on val (27.8% vs 34.9%), so the simpler rule was kept.
- **Errors compound.** The classical pipeline still reads 75% of individual digits, but a 5–6 digit reading needs every wheel right, so exact match falls to about 30%. The deep recognizer reaches 91% per digit because it learns tolerance to misalignment, rolling wheels and polarity jointly.

Stage figure: [artifacts/report/classical/pipeline_stages.png](../artifacts/report/classical/pipeline_stages.png).

### 4.7 Using the full-frame reader

```python
from meterread.methods import create_full_frame_reader
from meterread.history.sim import ObservedHistory

reader = create_full_frame_reader(policy='rule_soft')            # or image_only / always_history
result, crops = reader.predict(['photo1.jpg', 'photo2.jpg'], n_digits=5,
                               history=ObservedHistory([380, 395, 410]))
print(result['prediction'], result['confidence'], result['reading_status'], result['frames'][0]['quad'])
```

Command line: `python examples/read_full_frame.py photo.jpg --n-digits 5 --save-vis out.png`. Several photos from one visit are fused at the logit level (mean-logit temperature `T_k = k·T`; multi-frame temperature is not separately calibrated because no real bursts exist). History policies reuse the existing `HistoryFusion`. `learned_soft` needs a frozen gate run (`runs/history_gate_confirmed`), which is not available on this machine.

Figures: [correct examples](../artifacts/report/localization/examples_correct.png) · [errors](../artifacts/report/localization/examples_wrong.png) · [method comparison on audited images](../artifacts/report/localization/audited_comparison.png) (grey = prior, orange = classical, green = StripLocalizer, red = manual).

## 5. Discussion and limitations

- **Why the classical detector fails.** On these meters the dark digits touch the dark window frame and separators, so MSER rarely isolates a digit. Barcodes, serial numbers and Chinese characters meanwhile produce many character-like regions. A learned detector is needed, and the pseudo-box trick supplies its labels.
- **The prior box is a strong baseline** (39.8% with the adapted recognizer) because this archive uses a fairly consistent camera framing. The localizer adds 23.6 points on top of it. A handheld phone photo would make the prior much weaker.
- **Label noise.** Filename readings are unaudited. Some "errors" are rolling wheels where the prediction is the neighbouring digit.
- **Leakage risk.** Readings are grouped, but meter identity is unknown, so the localizer may partly memorise meter models seen in training. A device-disjoint test set (for example UFPR-AMR or Copel-AMR, whose access requests are drafted in `mail_xin/`) is needed for a stronger claim.
- **Next steps:**
  - Treat the rolling last wheel explicitly, for example with a two-digit "between" class or by letting the history prior resolve it.
  - Estimate the wheel count from the image instead of metadata.
  - Run a further self-training round with val-based stopping.
  - Evaluate the multi-frame and history paths of the full-frame reader on real bursts and real ledgers. They are wired in (§4.7) but not yet measured on full frames.
  - Super-resolution is not used in the full-frame reader: the adapted recognizer was trained on bicubic inputs, so plugging SR in would need SR-aware fine-tuning.

## 6. Reproduce

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_localization.ps1 -SecondRound
```

Artifacts: `runs/localization/` (round 1), `runs/localization_r2/` (round 2), `runs/real_recognizer*/`, figures in `artifacts/report/localization/`.
