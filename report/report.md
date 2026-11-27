# Breast density from full mammograms: a ResNet-18 baseline and a controlled VLM test

Kaan Gursu · ITU–Acıbadem mammography AI group · 2026-12-02
Repository: https://github.com/kgursu-arch/mamo-density (commit [[TBD: final hash]])

> Placeholders `[[TBD: ...]]` are filled from `outputs/` after the final runs. Target length ≤ 3 pages.

## 1. Data and splits

**Source.** CBIS-DDSM, Mass-Training and Mass-Test full-mammogram DICOMs and their description CSVs. No lesion crops, masks or calcification subset. CC view only.

**Label.** The CSV `breast_density` field. BI-RADS assessment and pathology were not used. Categories 1–2 → *lower* (0), 3–4 → *higher* (1).

**Cleaning.** One row per unique image: the CSV has one row per lesion, so an image with several lesions appears more than once. Image key = first folder of `image file path` (e.g. `Mass-Training_P_00001_LEFT_CC`). Each image was checked for:
- consistency with its own row: participant ID, side, view and train/test prefix must match the CSV columns;
- missing, invalid (not 1–4) or conflicting density values.

**Table 1. Data flow.**

| Step | Train | Test |
|---|---|---|
| CSV rows (CC+MLO) | 1318 | 378 |
| CC rows | 607 | 177 |
| Unique CC images | 573 | 170 |
| Excluded: inconsistent / missing / invalid / conflicting | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
| Excluded: train–test participant overlap | 0 | – |
| **Final** | **573** | **170** |

**Splits.**
- **Participant overlap.** No participant (base ID `P_xxxxx`) appears in both the official training and test sets, so nothing was removed.
- **Validation.** ≈20% of the official training set (20.1%), chosen with `StratifiedGroupKFold` (5 folds, fold 0, seed 42). The folds are grouped by participant, so both breasts of one woman always land in the same split. Without this, near-duplicate tissue patterns would leak into validation.
- **Test.** The official test set was not touched until the final single evaluation.
- **Label consistency.** No participant has different labels for the two breasts.

**Table 2. Images / participants per split and class** (`splits/split.csv`).

| Split | Lower (1–2) | Higher (3–4) | Total |
|---|---|---|---|
| Train | 300 / 284 | 158 / 156 | 458 / 440 |
| Val | 75 / 71 | 40 / 39 | 115 / 110 |
| Test | 95 / 92 | 75 / 70 | 170 / 162 |

**Class balance.** The higher class is 34.5% of train and 34.8% of val, but 44.1% of test. Plain accuracy therefore shifts with prevalence, so we report balanced accuracy (the mean of the two per-class recalls) and AUROC.

## 2. Preprocessing

**DICOM checks.** DICOMs were read with pydicom.
- All [[TBD: 743]] images are MONOCHROME2. MONOCHROME1 images would have been inverted. BitsStored = 16.
- The DICOM headers carry only the conversion software (MathWorks/MATLAB, ConversionType WSD). Scanner manufacturer is absent, so digitizer effects cannot be checked from the headers.

**Intensity normalization.**
- Each image is mapped to [0, 1] by clipping at its own 0.5th and 99.5th percentiles.
- The percentiles are computed on **non-saturated pixels only** (raw ≠ 65535).
- Reason: film edges and labels are saturated at 65535. In 25 of the first 107 images more than 0.5% of pixels were saturated, which turned the clip into min–max scaling and compressed breast contrast. Excluding saturated pixels raised the mean breast-pixel intensity of those images from 114 to 140 (on a 0–255 scale).
- The rule was fixed before any model was trained, using only training and validation images.
- Trade-off: per-image scaling weakens absolute brightness differences between images.

**Geometry.** The shorter side is padded with black to a centred square, so the aspect ratio is kept and the breast is not stretched. The square is then downsampled with area (BOX) averaging and cached as 8-bit PNG at **224×224** (CNN) and **512×512** (VLM). No cropping was done, so film labels and markers stay in the image.

**Visual check.** Ten processed images (`outputs/inspect_10*.png`) showed correct polarity and padding with no stretching. A 40-image train+val sample (`outputs/inspect_text_40.png`) was used to count readable film text per class:
- lower: **16/20** (11 clearly legible)
- higher: **8/20** (5 clearly legible)

This is a single visual count at 512 px and partly subjective. It is a potential shortcut.

*Unverified hypothesis (not tested):* per-image normalization may contribute, because bright dense tissue raises the upper clip and labels then look dimmer in dense breasts. If so, the text difference would be partly a preprocessing side effect. Film edges or frames are visible in most images.

## 3. Task 1: CNN baseline

**Model.**
- ImageNet-pretrained ResNet-18 (torchvision `IMAGENET1K_V1`).
- All backbone weights are frozen, and the backbone is kept in eval mode so BatchNorm keeps its ImageNet statistics.
- The new head `Linear(512, 2)` (1026 parameters) is the only trained layer.

**Input.** Grayscale PNG → copied to 3 channels → ImageNet mean/std normalization.

**Training.**

| Setting | Value |
|---|---|
| Loss | class-weighted cross-entropy (weights 0.76 lower / 1.45 higher, inverse frequency in train) |
| Optimizer | AdamW, lr 1e-3, weight decay 1e-4 |
| Batch size | 32 |
| Epochs | 30 |
| Seed | 42 |
| Augmentation | horizontal flip only. Laterality does not change density; brightness and contrast augmentations were avoided because density is an intensity property. |
| Model selection | checkpoint with the best validation balanced accuracy (epoch 25 of 30, val balanced accuracy 0.828, val AUROC 0.881; val recall lower 0.88, higher 0.78). Val balanced accuracy fluctuated between 0.74 and 0.83 across epochs 2–30 (115 images), so the selected maximum is optimistic. Val AUROC rose steadily (0.80 to 0.88) with no sign of overfitting. |
| Decision threshold | fixed at 0.5 (not tuned on validation) |

**Test protocol.** The test set was evaluated once (`src/eval_cnn.py` refuses to run again). 95% CIs come from 1000 image-level bootstrap resamples (seed 42).

**Table 3. Held-out test set (n = 170; 95 lower, 75 higher).**

| | Balanced acc. [95% CI] | AUROC [95% CI] | Accuracy | Recall lower | Recall higher |
|---|---|---|---|---|---|
| ResNet-18 head | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| Majority class (always *lower*) | 0.500 | 0.500 | 0.559 | 1.000 | 0.000 |

**Confusion matrix:** [[TBD: figure `outputs/cnn_test_confusion_matrix.png`]].

**Errors** (`outputs/errors/`: the two most confident errors per class).
- False positives (true lower, predicted higher): [[TBD: 1–2 sentences: density 2 near the 2/3 border? bright film edge? text?]]
- False negatives (true higher, predicted lower): [[TBD]]

## 4. Task 2: Does a VLM use the mammogram?

**Model.** Qwen3-VL-2B-Instruct (revision `89644892`, bf16), no fine-tuning.
- The official model-card example ran unchanged.
- A smoke test on 5 validation images and 2 validation pairs checked image loading and parsing.

**Frozen protocol** (`src/vlm_config.py`, commit `81e6706`, frozen before any test run).
- Prompts are verbatim from the task and SHA-256-checked at every run. No filenames, labels or metadata appear in any prompt.
- Images are 512×512, giving 256 visual tokens per image (verified via `image_grid_thw`).
- Decoding is greedy (`do_sample=False`, `max_new_tokens=32`).
- Pair layout: `"Mammogram A:" <img> "Mammogram B:" <img> <question>`.
- **Primary metric uses strict parsing:** the output must be exactly one allowed label. UNSURE and MALFORMED count as incorrect. Lenient parsing (exactly one allowed label anywhere in the text) is secondary.

**Evaluation set** (`splits/vlm_eval_40.csv`, `splits/pairs_20.csv`, commit `01a2c05`, saved before any model run).
- 40 test images: 20 lower and 20 higher, one per participant, seed 42.
- 20 pairs, each with one lower and one higher image; every image is used once.
- In run 1 the higher image is in position A for 10 pairs and in B for the other 10; run 2 swaps the order.

**Table 4. Same 40 test images.**

| Model | Balanced acc. | Accuracy | Recall lower | Recall higher | UNSURE rate | MALFORMED rate |
|---|---|---|---|---|---|---|
| CNN (ResNet-18 head) | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | – | – |
| VLM, strict (primary) | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |
| VLM, lenient (secondary) | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] | [[TBD]] |

**VLM output distribution:** [[TBD]].

**CNN/VLM agreement:** both correct [[TBD]], CNN only [[TBD]], VLM only [[TBD]], both wrong [[TBD]].

**Failures and disagreements (≥ 5).** [[TBD: table of 5+ cases with image, density, CNN p(high), VLM raw output, and one-line observation; refer to `outputs/vlm_test/task2_per_image.csv`]]

## 5. What the gray-image and order-swap tests show

**Gray control.**
- Setup: one uniform 512×512 gray image (value 128), sent with the same prompt and run 40 times. Decoding is deterministic, so the 40 runs are repeats of one control rather than 40 independent samples.
- Result: definite answer (LOWER/HIGHER) [[TBD: k/40]]; outputs [[TBD]].
- Interpretation: [[TBD. A definite answer here means the model gives a density label with no visual evidence. Accuracy on real images cannot reveal this, because a prior like "always HIGHER" can still look partly correct.]]

**Order swap.**
- Correct pairs (higher image chosen in both orders): [[TBD]]/20.
- Correct individual runs: [[TBD]]/40.
- Same letter chosen in both orders, whatever the content: [[TBD]]/20.
- Share of A among A/B answers: [[TBD]].
- Interpretation: [[TBD. A model that picks the same position in both orders is answering from position, not image content. Per-run accuracy can still be about 50% while the pair-level score shows no real comparison. Mention instruction-following failures (MALFORMED explanations cut off at 32 tokens).]]

**Takeaway:** [[TBD: 2 sentences comparing what accuracy alone suggests with what the controls reveal]].

## 6. Limitations

- **Small evaluation sets.**
  - CNN test: n = 170. The bootstrap CIs are wide, and image-level resampling ignores the few participants with two images (170 images from 162 participants).
  - VLM: 40 images and 20 pairs. One image changes balanced accuracy by 2.5 points.
- **Possible shortcuts.**
  - Film text and laterality markers (readable text in 16/20 lower vs 8/20 higher train+val images), film edges and digitizer differences were not removed. Either model may use them.
  - Scanner identity is not in the DICOM headers, so it could not be checked.
- **Single seed and single configuration.** No variance over training seeds. The threshold was fixed at 0.5.
- **Resolution.**
  - The CNN sees 224×224 images. Fine fibroglandular texture is lost at that size, so the classifier may rely on global brightness and breast shape.
  - The VLM sees 512×512.
- **Label noise.** CBIS-DDSM density is a single reader's rating on digitized film. Categories 2 and 3 are hard to separate even for radiologists, and our binary cut falls exactly there.
- **Distribution shift.** The higher class is 44% of test versus 35% of train.
- **VLM scope.** One 2B model, one prompt, greedy decoding. These results do not generalize to larger or fine-tuned VLMs.
