# Mechanical Meter Reading from Degraded Images

**Course:** Computer Vision, semester HK261 — Ho Chi Minh City University of Technology (HCMUT)  
**Team:** Lê Ngọc Hùng Dũng (`<student ID>`), Nguyễn Hồ Khanh (`<student ID>`), Đào Trường Phúc (`<student ID>`)  
**Code:** <https://github.com/danny2507/congtodien_asm>, branch `feature/full-frame-localization` (Section 9)

## 1. Introduction

Reading a mechanical meter from a photograph requires more than recognizing digits. The system must first find the correct window among printed text, serial numbers, and barcodes. It must then read wheels that may be blurred, partly covered by reflections, or between two digits. A single wrong digit makes the complete reading wrong.

Our first experiments used digit strips cropped by hand. They tested image restoration and optical character recognition (OCR), but still required a person to locate the reading. They also exposed a second problem: methods that read generated strips well could perform poorly on real photographs. We therefore extended the work in two directions: learning to find the strip and adapting recognition to its real appearance. Known reading labels supply indirect training boxes, which make more real photographs usable for both tasks.

The report follows these decisions rather than treating every experiment as one final system. The main full-frame reader combines learned localization, geometric normalization, bicubic resizing, and an adapted neural recognizer. Classical processing provides controls. Super-resolution, multi-frame fusion, and reading history are separate studies that help explain which assumptions transfer and which fail.

The input is a photograph and a known wheel count of five or six. The output is a digit string and confidence, with a request for review when confidence is low. Leading zeros are preserved. Although the original application concerned electricity meters, the available real photographs are mainly water meters. The reported results therefore concern digit recognition and do not establish electricity consumption or billing accuracy.

## 2. Related work and choice of approach

This section surveys the techniques that a meter reader can be built from and explains which of them we adopted. Each choice is tied to a property of our data or to a measurement reported later.

### 2.1. Automatic meter reading

**Classical pipelines.** Early meter readers binarize the counter, extract connected components or stable regions such as maximally stable extremal regions (MSER) [9], and classify each digit with templates or hand-crafted descriptors such as the histogram of oriented gradients (HOG) [10]. They need no training labels for detection and are fast, but they assume known polarity, clean separation between digits, and limited reflections. We keep such a pipeline as a control (Section 5.4); on our photographs it fails mainly at localization and at wheel transitions (Tables 1 and 2).

**Deep detection–recognition pipelines.** Laroca et al. [5] detect the counter with a CNN object detector and then recognize its digits, and later extend this to unconstrained images by locating the counter corners and rectifying the region before recognition [6]. Gómez et al. [7] read utility-meter digit sequences directly without explicit character segmentation. These systems are trained with annotated counter boxes or corners. Our real source provides only the reading in each filename, so their detection stage cannot be trained as published; this gap motivates the weak supervision in Section 5.1.

**General-purpose OCR engines.** Libraries such as Tesseract [8] and EasyOCR [30] read arbitrary printed text. They are convenient baselines, but they return free text without a fixed number of positions or per-position probabilities, and they are not trained on rolling meter wheels. In our first pilot, EasyOCR read the five integer digits of 11.9% of 960 synthetic strips and 1 of 22 reviewed real crops (4.5%) exactly, whereas a small CNN–BiLSTM trained on the strip format reached 77.3% and 13.6% ([pilot results](2026-10-14_RESULTS.md)). This result is why the project moved from applying an OCR library to designing the reader around the meter's structure.

### 2.2. Text detection, rectification, and sequence recognition

Scene-text detectors such as EAST [11] and DBNet [12] predict an unknown number of text regions with arbitrary shapes. A meter photograph contains one counter with a known wheel count, so a single-object, keypoint-style detector is sufficient: CenterNet [2] represents an object by its centre heatmap plus regressed geometry, and a feature pyramid [22] provides features at a suitable stride. Focal loss [23] handles the imbalance between one centre and many background locations.

Text recognizers often learn rectification inside the network, for example with spatial transformer networks [13] or the rectification module of ASTER [14]. Because our localizer already predicts the strip geometry, we use an explicit homography instead, which places each wheel in a known slot and makes misalignment visible and measurable.

For recognition, CRNN [15] combines a CNN with a BiLSTM and is trained with connectionist temporal classification (CTC) [16] for variable-length text; attention and language-model recognizers such as ABINet [17] add linguistic context. Meter readings have a fixed length and no language prior, and leading zeros matter. We therefore keep the CNN–BiLSTM feature extractor but replace CTC decoding with a fixed slot per wheel, which yields per-wheel probabilities for confidence estimation and history fusion.

### 2.3. Restoration and robustness

Blind super-resolution models such as Real-ESRGAN [3] and BSRGAN [20] are trained on synthetic degradation pipelines; text-specific SR methods such as TextZoom [18] and TATT [19] optimize readability rather than appearance. Burst methods [26] combine several frames of one scene, and corruption benchmarks [21] motivate evaluating models over controlled severity levels. These works guided our degradation levels (Section 4.2) and the SR and multi-frame studies (Sections 5.5 and 6.3).

### 2.4. Weak labels, self-training, and calibration

Weakly supervised localization learns object positions from labels that do not state where the object is [25], and pseudo-labeling [24] trains a model on targets produced by another model. Our variant uses a recognizer as the scoring function: a box is good if the known reading becomes probable when the box is cropped. Modern networks are often over-confident, and temperature scaling [4] is a simple post-hoc correction that we use for the accept/review decision.

### 2.5. Why this approach

| Property of our problem | Common alternative | Our choice | Evidence in this report |
|---|---|---|---|
| Real photographs have reading labels but no boxes | Annotate boxes manually, or reuse a detector trained elsewhere | Pseudo-boxes chosen by a recognizer, then a learned localizer | Learned localizer 63.4% vs fixed box 39.8% exact (Table 1) |
| One counter with a known number of wheels | Multi-region text detector | Single-peak CenterNet with an oriented strip box $(c_x,c_y,h,\text{pitch},\theta)$ | IoU ≥ 0.5 on all 22 reviewed images ([details](2026-11-09_RESULTS_LOCALIZATION.md)) |
| Each wheel must stay in its own position | Learned rectification inside the recognizer | Homography to a $16N$-pixel-wide strip, one slot per wheel | Shifted-slot errors can be inspected directly (Figure 6) |
| Fixed length, no language, leading zeros | CTC or language-model decoding | Six fixed slots with ten classes each | Per-wheel probabilities feed confidence and history fusion |
| Models trained on generated strips fail on photographs | More synthetic data or SR fine-tuning | Fine-tune the recognizer on real pseudo-crops | Manual-crop control 9.1% → 81.8% (Section 6.1) |
| A wrong reading is costly | Always output a value | Calibrated confidence with a review threshold | 96.0% accuracy on the 40.7% accepted at 0.8 (Section 6.5) |
| Hand-designed methods are cheaper | Use them as the main reader | Keep them as controls on the same boxes | MSER 1.8%, HOG + 1-NN 29.8% exact (Tables 1 and 2) |

*Design choices and the measurements that support them.*

## 3. Background

### 3.1. Image capture and filtering

The digit window is the region of interest (ROI), the part of the photograph containing the target reading. Its appearance depends on focus, camera motion, exposure, lighting, and compression. Defocus spreads the contribution of a point over a small area, while motion blur spreads it along a direction. Convolution models this by combining neighbouring pixels according to a kernel that describes the spread. Low exposure can make digit and background intensities difficult to distinguish, while sensor noise adds uncertainty. Enhancement cannot reliably recover a stroke once the capture process has removed its evidence.

Uneven illumination motivates contrast-limited adaptive histogram equalization (CLAHE) [27]. It redistributes intensities within local regions and limits histogram peaks before redistribution, reducing excessive contrast amplification. Unlike one global adjustment, it can improve separation in a dark part of a strip without applying the same correction everywhere. In this project, CLAHE belongs to classical baselines; it is not an assumed component of the main neural reader.

The classical recognizer then needs a foreground mask. Gaussian filtering smooths small intensity fluctuations before Otsu thresholding [28] selects a threshold from the intensity histogram. A morphological opening, erosion followed by dilation, removes some small foreground structures. Connected components group adjacent foreground pixels into candidate digit parts. These operations introduce assumptions about stroke size and polarity, meaning whether digits are bright or dark relative to the background. A wrong mask can remove information before classification, so recognition errors must also be examined at the preprocessing stage.

### 3.2. Sampling and geometric correction

Downsampling reduces the number of pixels available to describe a digit. Fine strokes can disappear, and insufficient filtering before downsampling can cause aliasing: fine image patterns are represented as incorrect coarser patterns. Bicubic interpolation estimates values on a larger grid from nearby samples, but does not add a new observation of the meter. Learned super-resolution (SR) instead predicts additional detail from training examples. Such detail can resemble a valid digit without matching the photographed one, so we evaluate SR by reading accuracy rather than appearance alone.

Geometric correction addresses a different problem. Rotation changes orientation, scale changes size, and perspective can make opposite sides of a window appear unequal. A homography is a projective mapping that sends four source corners to four destination corners. Warping the image with this mapping provides a consistent strip layout for recognition. The implemented localizer predicts a rotated rectangle, so its output handles location, scale, and rotation but does not independently estimate every form of perspective distortion.

### 3.3. Learning from labels and adapting to real images

Localization predicts where an object is; recognition predicts what it contains. A reading label supplies the second type of information but not the first. Pseudo-labeling [24] bridges this gap by using an existing model to produce an estimated training target. Such a target is useful only to the extent that its errors are controlled; it is not equivalent to a manually verified annotation.

Our recognizer combines a convolutional neural network (CNN), which extracts local visual patterns, with a bidirectional long short-term memory network (BiLSTM), which uses context along the strip. Domain adaptation here means fine-tuning this recognizer on real training crops while retaining its architecture. It addresses differences between generated strips and photographs. Whether those differences actually explain a performance gap must be checked with comparisons that keep other components fixed, rather than inferred from a low test score alone.

## 4. Data preparation

### 4.1. Sources, labels, and splits

We use rendered images and strips composed from captured digit images for initial training, then real photographs for adaptation and evaluation.

| Source | Data and use |
|---|---|
| Project renderer | Six-wheel strips with changes in font, colour, background, and wheel transitions. Supplies labelled images and clean SR targets. |
| dbortnik/digitsDataset | 22,286 captured digit images; 20,616 retained after splitting and an exclusion buffer. Composed into 4,096/512/512 train/validation/test strips. |
| yamaton | 96 photographs from one fixed-camera water meter. Used for crop-based transfer tests, outside training. |
| Quanhui | 1,062 usable full photographs from an archive of 1,070: 449 train, 126 validation, and 487 test. Readings come from filenames. |

Rendered strips are created by code and have known labels and clean targets. Composed strips join captured single-digit images, or glyphs, into a new six-digit sequence. They contain real digit texture but not the shared window, spacing, and reflections of a photographed meter. Real cropped photographs already isolate the window; full-frame photographs also require localization. These distinctions determine which experiments each source can support.

Glyph sources are split before composition, with a boundary buffer and a check for exact pixel duplicates. The base extended recognizer uses 4,096 rendered and 4,096 composed training strips. The yamaton preparation keeps six moving wheels and removes a fixed printed zero; labels come from the source's manual-reading CSV. All 96 selected photographs are evaluation data from one camera setting, not independent devices.

Quanhui readings are parsed from filenames. Unsupported four- and seven-digit labels and two unreadable images are excluded. Images are grouped by reading string before splitting, and the 22 manually reviewed images are kept in test. Their manual boxes provide a localization reference. Meter identities are unknown, so the split cannot rule out one meter appearing at different readings in different sets. The full-frame result measures adaptation within this source, rather than transfer to a completely unseen meter population.

| Rendered strip | Strip composed from captured digits |
|---|---|
| ![Rendered reading 124578](../artifacts/report/v2_layouts/assets/render_0.png) | ![Composed reading 050084](../artifacts/report/v2_layouts/assets/composition_0.png) |

| yamaton photograph | Quanhui photograph |
|---|---|
| ![yamaton source image](../artifacts/report/v2_layouts/assets/yamaton_source.png) | ![Quanhui full photograph](../artifacts/report/v2_layouts/assets/Quanhui_source.png) |

*Figure 1. Training material and real image sources. Composed strips contain real digit images, but are not photographs of a complete meter.*

### 4.2. Degradation, bursts, and history

Controlled degradation, in the spirit of corruption benchmarks [21], lets us compare methods on the same content while changing capture quality. We simulate perspective changes, glare, dirt, defocus, motion blur, low light, and camera/JPEG processing. L0 preserves the source image; L1–L5 increase the selected parameters. These are project-defined severity levels, not measured camera quality grades. Rendered and composed images provide a clean 48×192 target and a degraded 24×96 input for SR/OCR training. Real photographs have no separate clean reference, so reconstruction quality cannot be measured against a clean target there.

| Clean target, 48×192 | Defocus and JPEG, L3 | Low-resolution input, 24×96 |
|---|---|---|
| ![Clean target](../artifacts/report/v2_layouts/assets/stage_hr.png) | ![Image after degradation](../artifacts/report/v2_layouts/assets/stage_attack.png) | ![Downsampled input](../artifacts/report/v2_layouts/assets/stage_lr.png) |

*Figure 2. Example of degradation followed by downsampling. The label remains unchanged.*

Simulated bursts use several degraded versions of one source image and preserve its label. Glare, dirt, and much of the geometry can be shared, while blur, noise, and JPEG vary between frames. Thus, the frames provide partly different evidence but remain correlated.

Reading histories are also simulated. In the room experiments, past consumption generates cumulative readings and an image of the current value. For real crops, the known current label anchors a backward simulation of past readings. Missing entries, wrong digits, old records, and another meter's history test useful and misleading priors on the same image. Current labels construct and score these experiments; they are not gate inputs at inference. None of these histories are collected ledgers.

## 5. Methodology

### 5.1. From a full photograph to a reading

![Full-frame pipeline on a real test photograph](../artifacts/report/localization/pipeline_overview.png)

*Figure 3. The measured full-frame pipeline, drawn with the real intermediate outputs for one test photograph (label 00247). The output panel compares the reading with two baselines on the same photograph and shows the calibrated confidence used for the accept/review decision; the dashed panel shows how training boxes are obtained from filename labels alone. SR, multi-frame fusion, and history are studied in separate experiments; they are not all part of this measured result.*

Quanhui provides reading labels but no training boxes. A filename specifies the value, not its image coordinates, and the manually reviewed boxes are reserved for evaluation. We instead use the glyph/render recognizer to ask which candidate region best explains the known training reading. For image $I$, label $y=(y_1,\ldots,y_N)$, and candidate box $b$, we select:

$$
 b^*=\arg\max_b\sum_{j=1}^{N}\log P_\theta(y_j\mid\operatorname{crop}(I,b),j).
$$

Here, $N$ is the wheel count, $y_j$ is its labelled digit at position $j$, and $P_\theta$ is the fixed recognizer with parameters $\theta$. The crop function extracts a candidate strip from $I$. Summing log-probabilities scores how well the entire labelled sequence fits that crop. The box describes centre, height, wheel spacing, and angle. A coarse position/size search is followed by local refinement; the script retains candidates whose geometric mean labelled-digit probability is at least approximately 0.5.

The selected region becomes a pseudo-box: an estimated location target for training a detector that will later work from the image alone. Ground truth is therefore essential during this search but is unavailable and unnecessary during automatic test localization. A recognizer can still assign a high score to the wrong region, so filtering reduces weak targets without guaranteeing correct boxes.

### 5.2. Localization, rectification, and recognition

The localizer uses an ImageNet-pretrained ResNet-18 backbone [1] to extract features without learning all visual structure from the 449 training photographs. Features at two resolutions are combined as in a feature pyramid [22]. CenterNet-style output heads [2] then predict a heatmap for the strip centre, a small centre offset, and strip geometry. The largest heatmap response identifies one strip. Training uses focal loss [23] to reduce the contribution of easy background locations, and L1 loss to penalize absolute geometry errors. Image rotation, translation, and scaling also transform the target box.

The predicted corners are warped to a strip of height 24 and width $16N$, then padded to 24×96 using a neutral background. This preserves one slot per wheel: five-wheel content occupies width 80, with an unused sixth slot. Bicubic resizing produces the 48×192 recognizer input. Geometric normalization matters because a horizontal offset can place one wheel's pixels into its neighbour's slot.

The CNN extracts features such as strokes and digit boundaries. A two-layer BiLSTM passes information in both directions along the strip, allowing a position to use neighbouring context. Adaptive pooling maps these features to six fixed slots, and a linear classifier produces ten digit scores per slot. Five-wheel labels exclude the neutral slot from training and scoring. This fixed-length design supplies per-wheel probabilities rather than a variable-length text string.

### 5.3. Real-image adaptation and confidence

Finding a window does not ensure that a recognizer trained on generated strips can read its appearance. We fine-tune the existing recognizer on real train-split pseudo-crops with filename labels. Small random changes to the crop position, scale, and angle model localization error. Capture degradations vary its appearance, and each batch contains 50% original glyph/render material to limit forgetting. These are training choices; their separate contributions are not isolated by the reported adaptation comparison.

Round 1 creates pseudo-boxes with the original recognizer, trains the localizer, and adapts recognition on those crops. Round 2 regenerates boxes with the adapted round-1 recognizer and retrains both components. In the supplied script, round-2 recognizer training starts from the original extended checkpoint with the new crops, rather than simply continuing the adapted weights. The localizer is selected by error against validation pseudo-boxes. Recognition is selected by validation exact match at localizer-predicted boxes, since evaluating at label-guided boxes would favour the recognizer used to find them. Round-2 validation exact match is 65.9%, compared with 39.7% for round 1.

The reader also needs to distinguish a plausible guess from a confident reading. Temperature scaling [4] divides digit scores by a positive scalar fitted on validation images at predicted boxes. It adjusts probability sharpness without changing the largest digit score for a fixed crop. Sequence confidence is the product of maximum per-wheel probabilities; validation fitting gives $T=1.54$. A threshold then selects accept or review. This product is a probability-model assumption, not proof that wheel errors are independent in real captures.

### 5.4. Classical controls

We first test whether hand-designed processing is enough to find the window. The classical detector uses CLAHE and maximally stable extremal regions (MSER) [9], which propose regions that remain stable over intensity thresholds. Proposals are grouped by size, alignment, and spacing into a candidate row. A fixed box based on median training pseudo-box geometry is a second baseline, testing how much consistent framing alone explains.

Recognition is compared separately on the same predicted quadrilaterals. After rectification, CLAHE and polarity normalization prepare the contrast, followed by Gaussian filtering, Otsu thresholding, a small opening, and connected components. Shape rules remove likely separators and merge overlapping digit parts. Histogram of oriented gradients (HOG) [10] describes edge directions in each normalized digit crop. A k-nearest-neighbour classifier (k-NN) matches nearby training descriptors; a linear support vector machine (SVM) learns separating boundaries. Template matching instead compares normalized pixels with class-mean images. Classifier and preprocessing settings are selected on validation, so test images do not determine the chosen configuration.

![Classical digit recognition stages](../artifacts/report/classical/pipeline_stages.png)

*Figure 4. Classical processing stages on real strips. The middle example shows a polarity error; the bottom example shows adjacent digit parts during wheel transitions. These early errors affect the classifier that follows.*

### 5.5. SR and multi-frame experiments

Blur and downsampling motivate a separate restoration study on prepared crops. We compare bicubic interpolation, pretrained Real-ESRGAN [3], and a small project-trained SR network. A generative adversarial network (GAN) adds a discriminator that distinguishes restored images from target images. GAN and non-GAN variants start from a shared reconstruction model and use matched sample schedules, allowing the adversarial component to be examined. Joint SR–OCR also updates recognition, with an exponential moving average (EMA) teacher whose slowly updated weights guide the student from clean targets. These comparisons distinguish restoration with a fixed recognizer from changes to the complete SR–OCR model.

Several views may retain different readable parts of the same strip. We sum their OCR logits, the scores before softmax, and apply a validation-fitted temperature to obtain per-wheel probabilities. This fuses recognition evidence without requiring pixel-perfect image averaging. The tested bursts remain simulated and share some corruptions, so they cannot establish gains from independently captured phone photographs.

### 5.6. History-based probabilistic fusion

Past cumulative readings constrain plausible current values. They can therefore help choose between digits that remain uncertain in the image. A copied, stale, or unrelated ledger imposes a different constraint and can make the same image worse. We retain the image distribution as a fallback rather than replacing it with a history forecast.

Let $p_j(d)$ be the image probability of digit $d$ at wheel $j$. The image-only distribution over a complete reading is $P_I(y)=\prod_{j=1}^{N}p_j(y_j)$. A hand-designed consumption model produces a prior $H(y)$ from past readings, allowing for variation and missing periods. We add a uniform outlier component before multiplying the prior with image evidence:

$$
\widetilde H(y)=(1-\epsilon)H(y)+\epsilon 10^{-N},\qquad
P_{IH}(y)=\frac{P_I(y)\widetilde H(y)}{\sum_v P_I(v)\widetilde H(v)},\qquad \epsilon=0.02.
$$

Here, $v$ ranges over valid $N$-digit readings. The uniform term leaves some support for readings outside the history window. The normalized result $P_{IH}$ is the history-conditioned posterior: readings supported by both sources gain probability. It is different from history-only prediction, which uses $H$ without looking at the image. We then mix the two posteriors:

$$
P_F(y)=(1-g)P_I(y)+gP_{IH}(y).
$$

The final distribution $P_F$ gives more or less influence to the history-conditioned expert through $g$. Image-only corresponds to $g=0$; always-history uses $g=1$. The selected learned CatBoost gate [29], based on boosted decision trees, maps 89 observable features to a continuous weight limited to [0, 0.75]. OCR confidence and disagreement indicate ambiguity; ledger age and jumps indicate possible inconsistency; competing candidates and image/prior agreement indicate whether history could alter the reading. Training pairs the same image with useful and misleading histories. Ground truth supervises training, but neither the current truth nor a clean/corrupt scenario tag enters gate inference.

Missing history gives $g=0$. The outlier component can also make history's effective influence negligible even when the raw gate is nonzero. The system falls back to image-only below 1% effective history weight; a separate confidence decision determines review. The gate weight therefore describes intervention strength, not a calibrated probability that the ledger is correct.

Extensions test whether one global weight is too coarse. A local gate changes OCR likelihood strength per wheel inside the history expert. A residual model instead encodes wheel evidence and ledger changes, uses cross attention to compare them, and adds bounded changes to candidate log-scores. Both keep the image models fixed. The residual model still uses the hand-designed prior; its ledger encoder does not replace that prior with a learned consumption forecast.

## 6. Experiments and results

Our main measure is exact match: every labelled digit, including leading zeros, must be correct. Digit accuracy counts correct positions and helps diagnose partial failures. For history, corrected and harmed counts distinguish wrong image readings repaired by fusion from correct readings changed to wrong values. A gain in exact match can contain both types of intervention.

The full-frame tests use validation-selected models. Crop extensions have their own image models, populations, and temperatures; their scores do not describe one combined reader. The history confirmation uses 5,000 paired bootstrap resamples by room, while the residual study uses 3,000, keeping each room's repeated cases together. These intervals assess uncertainty on the tested populations and are not adjusted for all exploratory comparisons. Throughout this section, measured changes support the immediate comparison; explanations of their causes remain interpretations unless a control isolates them.

### 6.1. Full-frame reading

The first question is whether learned localization and real-image adaptation each contribute to full-frame reading. The test contains 487 Quanhui photographs: 324 with five wheels and 163 with six. Localization methods share a crop procedure and a recognizer within each comparison. The fixed box measures the value of consistent framing; MSER tests hand-designed localization. Only the wheel count, not the reading string, is supplied for automatic test localization.

| Localization | Recognizer | Exact match | Digit accuracy |
|---|---|---:|---:|
| Fixed box | Glyph/render model | 5.3% | 43.5% |
| Learned localizer, round 1 | Glyph/render model | 17.5% | 68.0% |
| Learned localizer, round 1 | Adapted, round 1 | 45.8% | 83.0% |
| Fixed box | Adapted, round 2 | 39.8% | 80.7% |
| Classical MSER | Adapted, round 2 | 1.8% | 36.6% |
| Learned localizer, round 2 | Adapted, round 2 | **63.4%** | **91.4%** |

*Table 1. Full-frame results. Detailed protocol and measurements are in the [localization report](2026-11-09_RESULTS_LOCALIZATION.md).*

With the round-1 localizer fixed, adaptation raises exact match from 17.5% to 45.8%. With the round-2 recognizer fixed, replacing the fixed box with the learned localizer raises it from 39.8% to 63.4%, a gain of 23.6 percentage points. These controls rule out two incomplete explanations: improved recognition alone does not remove location errors, and locating the strip alone does not make the original recognizer read real images well. The complete first-to-second-round gain cannot be assigned to either component separately because both change.

The manual-crop control strengthens the recognition interpretation. On the same 22 reviewed images, the same recognizer architecture rises from 9.1% to 81.8% exact match after adaptation while the manual crop stays fixed. Crop correction alone cannot explain this gain. Automatic full-frame reading also reaches 81.8% on that subset, although equal aggregate scores need not mean identical correct images. The subset is small and has been examined during development, so this is a diagnostic control rather than evidence of generalization to new devices.

Our reading of these results is that obtaining usable real training crops was a major step, not simply adding a stronger detector. Pseudo-boxes make that data available to recognition as well as localization. However, the adaptation procedure also changes augmentation and training exposure; this experiment does not isolate which of those choices produces most of the gain.

![Localization comparison on reviewed images](../artifacts/report/localization/audited_comparison.png)

*Figure 5. Grey: fixed box; orange: classical detector; green: learned localizer; red: manual box. Text and reflections can attract classical proposals. The `00025` → `00026` example also shows that finding the correct window does not ensure a correct reading.*

### 6.2. Classical and deep recognition

| Recognizer on the same predicted boxes | Test exact match | Test digit accuracy |
|---|---:|---:|
| Mean-template matching | 1.0% | 23.5% |
| HOG + linear SVM | 22.2% | 71.0% |
| HOG + 1-NN with component segmentation | 29.8% | 75.4% |
| Adapted CNN–BiLSTM, round 2 | **63.4%** | **91.4%** |

*Table 2. Recognition on the same 487 test photographs. Classical settings are selected on validation.*

This comparison asks whether conventional digit features are enough once the region is held fixed. Component segmentation improves k-NN exact match from 21.4% with whole slots to 29.8%. Removing borders and normalizing digit position is a plausible explanation, consistent with the stage images, but polarity and rolling-state errors remain. Meanwhile, MSER's 1.8% full-frame result in Table 1 shows that classical localization can fail before a usable recognition input exists. Classical detection and classical recognition therefore have different failure modes.

The gap between digit accuracy and exact match changes how we judge progress. HOG + 1-NN gets 75.4% of positions right but only 29.8% of complete readings; the neural model reaches 91.4% and 63.4%. Exact match requires the intersection of correct decisions at all positions. Errors need not be independent: one shifted crop can damage several slots. We therefore cannot treat a high average digit score as an acceptable automatic reading rate.

The same-box result supports the learned recognizer as a complete alternative to this classical pipeline. It does not isolate the contribution of the BiLSTM, nor does it show that every classical setting would perform similarly. A network without sequence context and matched training variants would be needed to test those narrower claims.

### 6.3. SR and several frames

We next ask whether lost image detail or a single poor observation limits recognition on controlled strips. This separate benchmark contains 256 composed strips and 128 rendered strips, each at six degradation levels: 1,536 and 768 cases. All six digits are scored. Methods receive the same low-resolution cases, and five-frame inputs are simulated bursts. Fixed-OCR rows test restoration, whereas joint rows change both SR and recognition.

| Method | Composed strips | Rendered strips |
|---|---:|---:|
| Bicubic + OCR, one frame | 68.55% | 72.14% |
| Bicubic + OCR, five frames | 71.68% | 77.60% |
| Non-GAN SR + fixed OCR, five frames | 76.50% | 80.08% |
| GAN SR + fixed OCR, five frames | 76.76% | 79.69% |
| Joint SR–OCR + EMA, non-GAN, five frames | 81.58% | 80.73% |
| Joint SR–OCR + EMA, GAN, five frames | 81.38% | 80.21% |

*Table 3. Exact match on controlled strips. Source: [SR experiments](2026-10-14_RESULTS_SR.md).*

Holding the bicubic recognizer fixed, five observations improve both sources, so the burst benefit does not depend on learned SR. Different frames can preserve evidence that one frame loses. This explanation fits the simulation design, but shared glare or occlusion may remain in every frame, and these results do not establish the benefit of real handheld bursts.

The GAN comparison is less supportive than an image-quality argument might suggest. With fixed OCR, its small difference changes sign between composed and rendered strips. With joint recognition, the non-GAN variant is higher on both. The evidence does not support adversarial loss as the main source of the observed recognition gains. It also does not establish that GAN restoration is always harmful; the tested models and training budgets are limited.

Real-source transfer reverses the apparent preference for the joint model. On 96 original yamaton crops, bicubic reaches 61.46%, pretrained Real-ESRGAN 67.71%, and the joint non-GAN student only 21.88%. This is consistent with domain shift: generated training strips and real photographs differ in appearance and layout. Yet the joint configuration changes both restoration and recognition, so these scores neither identify the exact cause nor establish overfitting as the explanation.

Tail fine-tuning of Real-ESRGAN has a similar limitation. Across eight corruption types at L1–L5, L1 fine-tuning raises yamaton accuracy from 50.60% to 51.88%, but lowers Quanhui from 5.80% to 4.89%. Further optimization on generated/composed material therefore does not consistently solve real-source recognition. Together with the fixed-manual-crop adaptation control, this led us to prioritize real-domain recognition training. We have not compared SR with bicubic under the same adapted full-frame recognizer, so the evidence does not imply that SR has no further value.

### 6.4. Benefits and risks of history

The history experiment tests whether selective use of a prior is preferable to always applying it. The confirmed gate uses five scored wheels and five simulated frames, with identical frozen image evidence for every policy. It is frozen before generating 8,192 test rooms and 4,096 stress rooms. The soft-rule baseline is also retuned on validation, making it a stronger control than an arbitrary fixed rule.

| Policy | Test exact match | Stress exact match | Test corrected / harmed |
|---|---:|---:|---:|
| Image-only | 83.78% | 83.11% | 0 / 0 |
| Always use history-conditioned posterior | 82.43% | 85.55% | — |
| Retuned soft rule | 84.36% | 86.47% | 84 / 36 |
| Learned soft gate | **84.91%** | **86.62%** | **111 / 18** |

*Table 4. Simulated gate confirmation. Source: [confirmation results](2026-10-15_RESULTS_LEARNED_GATE_CONFIRMED.md).*

Always-history falls below image-only on test despite improving on stress. A plausible ledger can therefore be useful on average in one error mixture and damaging in another. The learned gate's corrected/harmed counts show what its small aggregate gain contains: 111 repaired image mistakes and 18 newly introduced errors, compared with 84 and 36 for the retuned rule. It intervenes more successfully in this population, but still changes some correct readings to wrong ones.

Compared with the retuned rule, the gate gains 0.55 percentage points on test, with a paired 95% interval of about [0.38, 0.73]. The stress interval includes zero, so its advantage over that rule is not established there. Stress records are fresh, but their error families had been examined during earlier model selection. The confirmation supports the frozen policy on new simulated records, not error families unknown throughout development.

Real crops paired with simulated history show the same tradeoff. Under combined L0–L5 degradation, with Real-ESRGAN and five simulated frames, yamaton exact match is 46.88% image-only, 39.33% with always-history, and 51.69% with the learned gate. On Quanhui, the corresponding scores are 5.30%, 18.50%, and 16.60%. The learned policy is not the highest-scoring option in both sources. Image reliability and the supplied history mixture plausibly affect how much intervention helps, but this experiment does not isolate their effects. The [real-image history study](2026-10-17_REPORT_GUI_THAY_HISTORY_ANH_THAT.md) uses the earlier crop models, not the adapted full-frame recognizer.

More complex fusion makes this tradeoff sharper. On a separate 12,192-pair test from 1,016 rooms, the local gate reaches 84.60% and a secondary residual configuration reaches 84.83%; their difference interval includes zero. The residual model corrects 581 cases but harms 182, compared with 410 corrections and 40 harmful changes for the local gate. Its additional corrections are largely offset by additional damage. The validation-selected primary residual model reaches 84.38%, so the secondary result must not replace it as the main claim.

An ablation hiding ledger-token values reaches 84.49%, close to the primary model. It retains the hand-designed prior and compatibility features, so it is not a history-free control. Nevertheless, it leaves the specific benefit of the ledger encoder and attention unresolved. These results argue for selecting fusion under a validation limit on harmful changes and testing a matched image-only reranker, rather than assuming that more branches improve history reasoning. Details are in the [residual-prior report](2026-10-21_RESULTS_RESIDUAL_PRIOR.md).

### 6.5. Remaining errors and review workload

We return to the full-frame reader to identify what remains after localization and adaptation. The final system reaches 76.5% exact match on five-wheel meters and 37.4% on six-wheel meters. Position-wise analysis provides a more specific explanation than sequence length alone:

| Meter group | Complete exact match | Last-wheel digit accuracy | Exact match excluding last wheel |
|---|---:|---:|---:|
| Five wheels, 324 images | 76.5% | 80.2% | 94.4% |
| Six wheels, 163 images | 37.4% | 42.3% | 83.4% |

*Table 5. Last-wheel diagnostics for the same full-frame model. Excluding a wheel changes the scoring task; these prefix scores are not improvements to complete reading.*

An additional wheel creates another opportunity for error, but the difficulty is not distributed evenly. The first five positions of six-wheel meters are jointly correct on 83.4% of images, while the complete reading is correct on only 37.4%. The final wheel is therefore a measured bottleneck. Images show partly visible digits during transitions, which plausibly contribute to this concentration. However, the groups may differ in meter type, spacing, and label conventions; the evidence does not isolate wheel count or prove that every final-wheel error is a transition error.

![Incorrect full-frame readings](../artifacts/report/localization/examples_wrong.png)

*Figure 6. Errors include shifted slots and ambiguous wheel transitions. For example, `052821` is read as `522821`, while `000013` is read as `000011`. Filename labels are not fully audited, so ambiguous transitions require further review.*

There are also visible one-wheel crop offsets, where a border occupies a slot intended for a digit. This makes wheel-centre checks and transition-aware recognition specific hypotheses for improvement. Their usefulness still needs a test with other components fixed. Simply sharpening every crop would not tell us whether either source of error had been addressed.

Confidence provides an operating choice while these errors remain. After validation temperature scaling, the public API accepts 40.7% of test images at threshold 0.80 with 96.0% accuracy in that group. At 0.95, it accepts 20.9% with 99.0% accuracy. The stricter setting concentrates correct predictions, but leaves most photographs for review. It is therefore a workload/error tradeoff, not a model improvement. These API threshold measurements are separate from the main evaluation path, whose corner-rounding difference changes one prediction. They describe this source and do not establish the same accepted error rate on new devices.

## 7. Discussion: our assessment and future work

### 7.1. What worked and what did not

In our view, the decisive step was not a stronger network but a way to use the real photographs we already had. Turning filename readings into pseudo-boxes gave both the localizer and the recognizer real training data, and the controlled comparisons in Section 6.1 show that each of them contributes. The second useful decision was to design the output around the meter: one slot per wheel, calibrated confidence, and an explicit review option. This made errors interpretable and gave an operating point with 96.0% accuracy on the accepted readings.

Several ideas that looked promising did not transfer. SR models and the joint SR–OCR student improved controlled strips but not real photographs, and fine-tuning Real-ESRGAN on generated material did not consistently help real sources. History priors helped when the ledger was consistent but harmed readings when it was stale or wrong. We consider these negative results important: they show that improvements measured on generated data must be confirmed on real images before they are adopted.

### 7.2. Proposed improvements

The following changes address the errors measured in Section 6.5. Each is a hypothesis that should be tested with the other components held fixed.

1. **Transition-aware recognition.** The final wheel causes most remaining six-wheel errors. A wheel between two digits could be labelled with both neighbouring digits, or with a continuous position, and the carry rule of an odometer (a higher wheel only advances when the lower wheel passes 9 → 0) could constrain the joint decision.
2. **Slot alignment check.** Some errors come from a one-wheel shift in the crop. A small head that refines the strip offset, or a test that every slot contains one centred digit, could reject or correct shifted crops before recognition.
3. **Label audit.** Filename readings are not audited and are ambiguous during transitions. Reviewing these cases first would separate model errors from label noise.
4. **Four-corner geometry.** The localizer predicts a rotated rectangle. Predicting four corners, as in [6], would also correct perspective distortion.
5. **SR and bursts under the adapted reader.** SR has not been tested in front of the adapted full-frame recognizer, and the multi-frame gain comes from simulated bursts. Both should be measured on real captures.
6. **Deployment.** The models are small (ResNet-18 and a compact CNN–BiLSTM), so on-device inference is plausible; its latency and accuracy on phones still need to be measured.

### 7.3. Open challenges

- **Data.** We have no device-disjoint test set and no electricity-meter photographs, so results describe water meters from one archive.
- **Domain shift.** Meter models differ in font, window shape, and reflections; a reader adapted to one archive may need new pseudo-boxes for another.
- **Calibration under shift.** The confidence threshold was fitted on one source; its accepted error rate may change on new devices.
- **Real histories.** All ledgers in our experiments are simulated. Real billing records may contain errors that our scenarios do not cover.

## 8. Limitations and conclusion

The main lesson is that usable real training regions and recognition adaptation must be considered together. Pseudo-boxes turn reading labels into localization supervision and real crops; comparisons with each component held fixed show that both tasks contribute to the 63.4% exact-match result on 487 Quanhui photographs. Neither a better crop nor a stronger restoration model alone explains the progress. The most specific remaining recognition problem is the final wheel, rather than a uniform lack of accuracy across positions.

The extension studies also changed our criteria for improvement. SR should be judged by preserved digits and transfer, not visual sharpness alone. History should be judged by both corrections and harmful changes, not just the highest aggregate accuracy. Those studies do not yet identify an optimal full-frame combination: adapted recognition with SR, real bursts, and real histories has not been evaluated together.

The evidence remains limited by water-meter sources, unknown device identity, unaudited filename labels, and the small reviewed subset already seen during development. A device-disjoint dataset with actual capture sequences and ledgers is needed to assess the intended electricity-meter setting. Label review should focus on wheel transitions before assigning all errors to the model. After that, matched tests of wheel alignment, transition modeling, and real-image SR can examine the proposed explanations. Until these measurements are available, the supported use is to propose readings for review, with confidence thresholds chosen alongside the available review capacity.

## 9. Code and reproduction

The code is in the repository <https://github.com/danny2507/congtodien_asm> (branch `feature/full-frame-localization`). It is a Python package, `meterread`, built on PyTorch.

| Path | Content |
|---|---|
| `src/meterread/localization/` | Pseudo-box search (`weak.py`, `pseudo_label.py`), strip localizer (`detector.py`), homography crops (`geometry.py`), MSER baseline (`classical.py`) |
| `src/meterread/models/recognizer.py` | CNN–BiLSTM wheel recognizer with six fixed slots |
| `src/meterread/training/` | Training of the localizer, real-image recognizer adaptation, and temperature calibration |
| `src/meterread/methods/full_frame.py` | `FullFrameReader`: photograph → reading, confidence, and strip box |
| `src/meterread/classical/` | CLAHE, segmentation, HOG, template, k-NN and SVM recognizers |
| `src/meterread/history/` | History prior and learned gate |
| `src/meterread/evaluation/`, `src/meterread/reporting/` | Evaluation scripts and the figures in this report |
| `scripts/run_localization.ps1` | Complete full-frame training and evaluation sequence |
| `examples/read_full_frame.py` | Command-line demo |
| `tests/` | Unit tests (`pytest`) |

Setup and use, on Windows with PowerShell:

```powershell
# environment (installs PyTorch and the package into .venv)
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1

# read one photograph and save a visualization
.venv/Scripts/python.exe examples/read_full_frame.py "data/raw/quanhui_water/images/00424.jpg" --n-digits 5 --save-vis out.png

# reproduce the full-frame results (both rounds, calibration, classical controls)
powershell -ExecutionPolicy Bypass -File scripts/run_localization.ps1 -SecondRound

# unit tests
.venv/Scripts/python.exe -m pytest
```

Trained checkpoints are stored under `runs/` and are not committed to the repository; the script above recreates them. Figure 3 is regenerated with `python -m meterread.reporting.pipeline_figure`.

## 10. References

1. K. He, X. Zhang, S. Ren, J. Sun. [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). CVPR, 2016.
2. X. Zhou, D. Wang, P. Krähenbühl. [Objects as Points](https://arxiv.org/abs/1904.07850). arXiv:1904.07850, 2019.
3. X. Wang, L. Xie, C. Dong, Y. Shan. [Real-ESRGAN: Training Real-World Blind Super-Resolution with Pure Synthetic Data](https://arxiv.org/abs/2107.10833). ICCV Workshops, 2021.
4. C. Guo, G. Pleiss, Y. Sun, K. Q. Weinberger. [On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html). ICML, 2017.
5. R. Laroca, V. Barroso, M. A. Diniz, G. R. Gonçalves, W. R. Schwartz, D. Menotti. Convolutional Neural Networks for Automatic Meter Reading. Journal of Electronic Imaging, 28(1), 2019.
6. R. Laroca, A. B. Araujo, L. A. Zanlorensi, E. C. de Almeida, D. Menotti. Towards Image-Based Automatic Meter Reading in Unconstrained Scenarios: A Robust and Efficient Approach. IEEE Access, 9, 2021.
7. L. Gómez, M. Rusiñol, D. Karatzas. Cutting Sayre's Knot: Reading Scene Text without Segmentation. Application to Utility Meters. IAPR International Workshop on Document Analysis Systems (DAS), 2018.
8. R. Smith. An Overview of the Tesseract OCR Engine. ICDAR, 2007.
9. J. Matas, O. Chum, M. Urban, T. Pajdla. Robust Wide Baseline Stereo from Maximally Stable Extremal Regions. BMVC, 2002.
10. N. Dalal, B. Triggs. Histograms of Oriented Gradients for Human Detection. CVPR, 2005.
11. X. Zhou et al. EAST: An Efficient and Accurate Scene Text Detector. CVPR, 2017.
12. M. Liao, Z. Wan, C. Yao, K. Chen, X. Bai. Real-Time Scene Text Detection with Differentiable Binarization. AAAI, 2020.
13. M. Jaderberg, K. Simonyan, A. Zisserman, K. Kavukcuoglu. Spatial Transformer Networks. NeurIPS, 2015.
14. B. Shi et al. ASTER: An Attentional Scene Text Recognizer with Flexible Rectification. IEEE TPAMI, 2019.
15. B. Shi, X. Bai, C. Yao. An End-to-End Trainable Neural Network for Image-Based Sequence Recognition and Its Application to Scene Text Recognition. IEEE TPAMI, 2017.
16. A. Graves, S. Fernández, F. Gomez, J. Schmidhuber. Connectionist Temporal Classification: Labelling Unsegmented Sequence Data with Recurrent Neural Networks. ICML, 2006.
17. S. Fang, H. Xie, Y. Wang, Z. Mao, Y. Zhang. Read Like Humans: Autonomous, Bidirectional and Iterative Language Modeling for Scene Text Recognition. CVPR, 2021.
18. W. Wang et al. Scene Text Image Super-Resolution in the Wild. ECCV, 2020.
19. J. Ma, Z. Liang, L. Zhang. A Text Attention Network for Spatial Deformation Robust Scene Text Image Super-Resolution. CVPR, 2022.
20. K. Zhang, J. Liang, L. Van Gool, R. Timofte. Designing a Practical Degradation Model for Deep Blind Image Super-Resolution. ICCV, 2021.
21. D. Hendrycks, T. Dietterich. Benchmarking Neural Network Robustness to Common Corruptions and Perturbations. ICLR, 2019.
22. T.-Y. Lin et al. Feature Pyramid Networks for Object Detection. CVPR, 2017.
23. T.-Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. Focal Loss for Dense Object Detection. ICCV, 2017.
24. D.-H. Lee. Pseudo-Label: The Simple and Efficient Semi-Supervised Learning Method for Deep Neural Networks. ICML Workshop on Challenges in Representation Learning, 2013.
25. M. Oquab, L. Bottou, I. Laptev, J. Sivic. Is Object Localization for Free? Weakly-Supervised Learning with Convolutional Neural Networks. CVPR, 2015.
26. G. Bhat, M. Danelljan, L. Van Gool, R. Timofte. Deep Burst Super-Resolution. CVPR, 2021.
27. K. Zuiderveld. Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, 1994.
28. N. Otsu. A Threshold Selection Method from Gray-Level Histograms. IEEE Transactions on Systems, Man, and Cybernetics, 1979.
29. L. Prokhorenkova, G. Gusev, A. Vorobev, A. V. Dorogush, A. Gulin. CatBoost: Unbiased Boosting with Categorical Features. NeurIPS, 2018.
30. JaidedAI. [EasyOCR](https://github.com/JaidedAI/EasyOCR). Open-source OCR library.
31. Image sources: [dbortnik/digitsDataset](https://github.com/dbortnik/digitsDataset), [yamaton/water-meter-reading](https://github.com/yamaton/water-meter-reading), and [QuanhuiZhao/water-datasets](https://github.com/QuanhuiZhao/water-datasets).

Results are taken from the recorded project experiments linked above. The [dataset documentation](../docs/0_2026-10-14_DATASETS_EXTENDED.md) describes source preparation; the full-frame training and evaluation sequence is provided in [run_localization.ps1](../scripts/run_localization.ps1).
