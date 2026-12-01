# Breast density from full mammograms: a ResNet-18 baseline and a controlled VLM test

Kaan Gursu · ITU–ACU Mamo Akademik · 2026-12-02 · Code, splits, predictions: https://github.com/kgursu-arch/mamo-density

## Main results

| Task | Model | n | Balanced acc. | AUROC | Notes |
|---|---|---|---|---|---|
| 1 | ResNet-18, head only | 170 test | **0.847** [0.786, 0.897] | **0.916** [0.869, 0.953] | 95% bootstrap CI |
| 1 | Majority class (always *lower*) | 170 test | 0.500 | 0.500 | accuracy 0.559 |
| 2 | ResNet-18, head only | 40 test | 0.825 | – | recall lower 17/20, higher 16/20 |
| 2 | Qwen3-VL-2B, strict parse | 40 test | 0.475 | – | 39/40 HIGHER; recall lower 0/20, higher 19/20; UNSURE 0/40, MALFORMED 0/40 |
| 2 | Qwen3-VL-2B, gray control | 40 runs | – | – | 0/40 definite answers (all UNSURE) |
| 2 | Qwen3-VL-2B, order test | 20 pairs | – | – | **0/20** correct pairs; same letter in both orders: 12/13 valid pairs (all B-B); 30/31 valid answers "B" |

The CNN is well above the majority baseline. The VLM is near chance, and the controls show it does not answer from image content.

## 1. Data and preprocessing

CBIS-DDSM Mass-Training and Mass-Test full mammograms, CC view only, one row per image. The label is the CSV `breast_density` field: 1–2 → *lower*, 3–4 → *higher*. Checks for missing, invalid, conflicting or inconsistent labels excluded 0 images. Train and test share no participants. Validation is ≈20% of training, grouped by participant (`StratifiedGroupKFold`, seed 42).

| Images / participants | Train | Val | Test |
|---|---|---|---|
| Lower (1–2) | 300 / 284 | 75 / 71 | 95 / 92 |
| Higher (3–4) | 158 / 156 | 40 / 39 | 75 / 70 |

The higher class is 35% of train/val but 44% of test, so we report balanced accuracy (the mean of the per-class recalls) and AUROC.

**Preprocessing.** All 743 DICOMs are MONOCHROME2 (no inversion). Each image is clipped at its own 0.5/99.5th percentile of non-saturated pixels (film edges and labels sit at 65535). This rule was fixed on train/val. Images are black-padded to a square (no stretching, no cropping) and resized to 224 px (CNN) and 512 px (VLM). Readable film text appeared in 16/20 lower vs 8/20 higher train+val images, a potential shortcut.

## 2. Task 1: CNN baseline

**Method.** ImageNet ResNet-18, frozen backbone (eval mode), new `Linear(512, 2)` head only. Gray → 3 channels, ImageNet normalization, class-weighted cross-entropy, AdamW (lr 1e-3), batch 32, 30 epochs, horizontal flip, threshold 0.5, seed 42. Best validation balanced accuracy: 0.828 at epoch 25 (AUROC 0.881); optimistic, as it ranged 0.74–0.83 across epochs. Test evaluated once, after committing the checkpoint hash.

**Test results.** Confusion matrix: TN 76, FP 19, FN 8, TP 67 (recall lower 0.80, higher 0.89). Most errors are lower-density breasts called higher.

![CNN errors](figs/fig1_cnn_errors.png)
*Figure 1. The two most confident CNN errors per class (d = true density; FP = true lower called higher; FN = true higher called lower).*

**Errors.** Three of four are near the 2/3 border (d = 2, 2, 3); the fourth is a density-4 breast (P_01322). Clearly legible film text appears in one false-higher case (P_01351), the opposite direction to the text shortcut, so text does not explain that error.

## 3. Task 2: does the VLM use the mammogram?

**Protocol** (frozen in `src/vlm_config.py`, committed before any test run). Qwen3-VL-2B-Instruct, pinned revision, no fine-tuning; official example and 5 validation images first. Task prompts verbatim (SHA-256-checked), greedy decoding, `max_new_tokens=32`, pairs as `"Mammogram A:" <img> "Mammogram B:" <img> <question>`. The 40 test images (20/20, one per participant) and 20 pairs were saved before any run; the higher image is in A for 10 pairs in run 1, swapped in run 2. Primary metric: **strict** parsing (UNSURE/MALFORMED count as wrong).

Single-image abstention: UNSURE 0/40, MALFORMED 0/40. Lenient parsing (secondary) is unreliable: it reads "**Mammogram A" in two truncated explanations as A. The result is the same (0/20 pairs).

**CNN vs VLM on the 40 images:** both correct 15, CNN only 18, VLM only 4, both wrong 3.

**Failures and disagreements.**
1. **P_00951, P_01787, P_01416 (d=1).** CNN ~99% lower (correct); VLM HIGHER. The clearest cases of the VLM ignoring content.
2. **P_01716 (d=3).** The VLM's only LOWER answer in 40, on a higher-density image; CNN correct (0.85).
3. **P_01322, P_00837 (d=4).** "VLM only" correct, but not skill: the VLM said HIGHER for 20/20 lower and 19/20 higher images, so its answer does not depend on the class. The CNN missed both.
4. **P_00544, P_00636, P_01257 (d=2).** Both wrong: border cases, possible label noise; CNN nearly undecided on P_01257 (0.54).
5. **Order test.** 30/31 valid answers are "B"; 9/40 runs are MALFORMED (an explanation instead of A, B or UNSURE).

![Task 2 failures](figs/fig2_task2_failures.png)
*Figure 2. Selected Task 2 failures (d = true density; CNN p(high); VLM strict answer).*

*Unverified hypothesis (not tested):* per-image normalization makes density-1 breasts look light gray, yet the CNN classifies them correctly; it may use texture as well as brightness.

## 4. What accuracy alone does not show

- **Gray control → 40/40 UNSURE** (deterministic decoding, so the 40 runs repeat one control). The VLM can tell when there is no image evidence.
- **Single image → 39/40 HIGHER.** It shows no sign of using mammogram content to judge density.
- **Order swap → 0/20 correct pairs.** In 13 of 20 pairs both answers were a valid A or B; in 12 of these 13 the model chose the same letter in both orders (all B-B, none A-A); the other 7 pairs had at least one malformed answer. It answers the comparison by position. Correct individual runs were 14/40: per-run accuracy looks partly correct only because the higher image is in B half the time.

**Conclusion.** The VLM answers from a prior rather than from visual evidence. A balanced accuracy of 0.475 alone would not show this.

## 5. Limitations

- **Small sets:** CNN CIs about ±0.06; one VLM image = 2.5 points; bootstrap over images, not participants.
- **Shortcuts not removed:** film text, film edges, digitizers (scanner not in headers).
- **Single seed and configuration; 224 px CNN input; one 2B VLM and one prompt.**
- **Label noise** at the 2-vs-3 border where our cut falls; **prevalence shift** (44% vs 35% higher).
