# Görev 2, Aşama 2 sonuçları (resmi test)

GA = güven aralığı (hasta bazlı bootstrap). İncelemeye bırakılan vakalar doğru sayılmaz.

## Ana karşılaştırma: clean, entropi %20

- Deterministik: kalan hata 0.292; rastgele 0.327 (0.292–0.362); aralığın altında: hayır.
- MC Dropout: kalan hata 0.300; rastgele 0.383 (0.346–0.423); aralığın altında: evet.
- Bayesçi katman: kalan hata 0.246; rastgele 0.278 (0.246–0.308); aralığın altında: hayır.

## Ana tablo

| Koşul | Model | AUROC (%95 GA) | Dengeli doğruluk (%95 GA) | Brier (%95 GA) | Kaçan malign | Yanlış alarm | Hata, tümü | Hata, entropi %20 | Rastgele %20 (aralık) | Kaçan malign, %20 sonrası |
|---|---|---|---|---|---|---|---|---|---|---|
| Temiz | Deterministik | 0.734 (0.649–0.814) | 0.681 (0.605–0.753) | 0.214 (0.188–0.241) | 18/64 | 35/98 | 0.327 | 0.292 | 0.327 (0.292–0.362) | 14 |
| Temiz | MC Dropout | 0.736 (0.653–0.815) | 0.648 (0.575–0.716) | 0.213 (0.188–0.239) | 13/64 | 49/98 | 0.383 | 0.300 | 0.383 (0.346–0.423) | 13 |
| Temiz | Bayesçi katman | 0.739 (0.653–0.817) | 0.684 (0.612–0.751) | 0.207 (0.179–0.237) | 32/64 | 13/98 | 0.278 | 0.246 | 0.278 (0.246–0.308) | 19 |
| Temiz | Deterministik (kalibre) | 0.734 (0.649–0.814) | 0.681 (0.605–0.753) | 0.219 (0.184–0.254) | 18/64 | 35/98 | 0.327 | – | – | – |
| Blur sigma 2 | Deterministik | 0.626 (0.534–0.710) | 0.556 (0.501–0.616) | 0.234 (0.199–0.273) | 51/64 | 9/98 | 0.370 | 0.323 | 0.371 (0.331–0.408) | 39 |
| Blur sigma 2 | MC Dropout | 0.629 (0.541–0.714) | 0.587 (0.525–0.654) | 0.231 (0.197–0.268) | 45/64 | 12/98 | 0.352 | 0.331 | 0.353 (0.315–0.385) | 41 |
| Blur sigma 2 | Bayesçi katman | 0.663 (0.576–0.747) | 0.573 (0.528–0.621) | 0.215 (0.191–0.240) | 54/64 | 1/98 | 0.340 | 0.323 | 0.340 (0.300–0.377) | 41 |
| Blur sigma 2 | Deterministik (kalibre) | 0.626 (0.534–0.710) | 0.556 (0.501–0.616) | 0.252 (0.208–0.301) | 51/64 | 9/98 | 0.370 | – | – | – |

## performance

| condition | model | density_group | n | malignant | auroc | balanced_accuracy | sensitivity | specificity | error_rate | tp | fn | tn | fp | brier | auroc_lo | auroc_hi | balanced_accuracy_lo | balanced_accuracy_hi | sensitivity_lo | sensitivity_hi | specificity_lo | specificity_hi | error_rate_lo | error_rate_hi | brier_lo | brier_hi | auroc_bootstrap_valid |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | deterministic | all | 162 | 64 | 0.734 | 0.681 | 0.719 | 0.643 | 0.327 | 46 | 18 | 63 | 35 | 0.214 | 0.649 | 0.814 | 0.605 | 0.753 | 0.603 | 0.824 | 0.548 | 0.735 | 0.253 | 0.401 | 0.188 | 0.241 | 2000 |
| clean | deterministic | low | 92 | 41 | 0.737 | 0.687 | 0.707 | 0.667 | 0.315 | 29 | 12 | 34 | 17 | 0.209 | 0.622 | 0.843 | 0.588 | 0.781 | 0.558 | 0.842 | 0.538 | 0.792 | 0.222 | 0.415 | 0.175 | 0.246 | 2000 |
| clean | deterministic | high | 70 | 23 | 0.735 | 0.678 | 0.739 | 0.617 | 0.343 | 17 | 6 | 29 | 18 | 0.220 | 0.603 | 0.853 | 0.560 | 0.786 | 0.542 | 0.906 | 0.478 | 0.756 | 0.235 | 0.452 | 0.181 | 0.259 | 2000 |
| clean | mc_dropout | all | 162 | 64 | 0.736 | 0.648 | 0.797 | 0.500 | 0.383 | 51 | 13 | 49 | 49 | 0.213 | 0.653 | 0.815 | 0.575 | 0.716 | 0.691 | 0.887 | 0.402 | 0.596 | 0.309 | 0.463 | 0.188 | 0.239 | 2000 |
| clean | mc_dropout | low | 92 | 41 | 0.738 | 0.667 | 0.805 | 0.529 | 0.348 | 33 | 8 | 27 | 24 | 0.209 | 0.623 | 0.845 | 0.568 | 0.757 | 0.674 | 0.923 | 0.390 | 0.667 | 0.250 | 0.449 | 0.176 | 0.246 | 2000 |
| clean | mc_dropout | high | 70 | 23 | 0.741 | 0.625 | 0.783 | 0.468 | 0.429 | 18 | 5 | 22 | 25 | 0.218 | 0.610 | 0.858 | 0.508 | 0.730 | 0.600 | 0.944 | 0.326 | 0.609 | 0.316 | 0.549 | 0.181 | 0.256 | 2000 |
| clean | bayes | all | 162 | 64 | 0.739 | 0.684 | 0.500 | 0.867 | 0.278 | 32 | 32 | 85 | 13 | 0.207 | 0.653 | 0.817 | 0.612 | 0.751 | 0.375 | 0.620 | 0.800 | 0.931 | 0.210 | 0.352 | 0.179 | 0.237 | 2000 |
| clean | bayes | low | 92 | 41 | 0.737 | 0.690 | 0.537 | 0.843 | 0.293 | 22 | 19 | 43 | 8 | 0.208 | 0.620 | 0.845 | 0.594 | 0.780 | 0.371 | 0.684 | 0.736 | 0.935 | 0.202 | 0.393 | 0.168 | 0.251 | 2000 |
| clean | bayes | high | 70 | 23 | 0.754 | 0.664 | 0.435 | 0.894 | 0.257 | 10 | 13 | 42 | 5 | 0.206 | 0.619 | 0.869 | 0.546 | 0.776 | 0.222 | 0.650 | 0.800 | 0.978 | 0.155 | 0.366 | 0.166 | 0.252 | 2000 |
| clean | deterministic_calibrated | all | 162 | 64 | 0.734 | 0.681 | 0.719 | 0.643 | 0.327 | 46 | 18 | 63 | 35 | 0.219 | 0.649 | 0.814 | 0.605 | 0.753 | 0.603 | 0.824 | 0.548 | 0.735 | 0.253 | 0.401 | 0.184 | 0.254 | 2000 |
| clean | deterministic_calibrated | low | 92 | 41 | 0.737 | 0.687 | 0.707 | 0.667 | 0.315 | 29 | 12 | 34 | 17 | 0.215 | 0.622 | 0.843 | 0.588 | 0.781 | 0.558 | 0.842 | 0.538 | 0.792 | 0.222 | 0.415 | 0.169 | 0.264 | 2000 |
| clean | deterministic_calibrated | high | 70 | 23 | 0.735 | 0.678 | 0.739 | 0.617 | 0.343 | 17 | 6 | 29 | 18 | 0.225 | 0.603 | 0.853 | 0.560 | 0.786 | 0.542 | 0.906 | 0.478 | 0.756 | 0.235 | 0.452 | 0.175 | 0.278 | 2000 |
| blur2 | deterministic | all | 162 | 64 | 0.626 | 0.556 | 0.203 | 0.908 | 0.370 | 13 | 51 | 89 | 9 | 0.234 | 0.534 | 0.710 | 0.501 | 0.616 | 0.110 | 0.311 | 0.849 | 0.961 | 0.296 | 0.445 | 0.199 | 0.273 | 2000 |
| blur2 | deterministic | low | 92 | 41 | 0.662 | 0.593 | 0.244 | 0.941 | 0.370 | 10 | 31 | 48 | 3 | 0.233 | 0.541 | 0.769 | 0.519 | 0.670 | 0.116 | 0.378 | 0.865 | 1.000 | 0.271 | 0.473 | 0.192 | 0.279 | 2000 |
| blur2 | deterministic | high | 70 | 23 | 0.564 | 0.501 | 0.130 | 0.872 | 0.371 | 3 | 20 | 41 | 6 | 0.236 | 0.420 | 0.703 | 0.421 | 0.591 | 0.000 | 0.286 | 0.771 | 0.959 | 0.258 | 0.485 | 0.177 | 0.298 | 2000 |
| blur2 | mc_dropout | all | 162 | 64 | 0.629 | 0.587 | 0.297 | 0.878 | 0.352 | 19 | 45 | 86 | 12 | 0.231 | 0.541 | 0.714 | 0.525 | 0.654 | 0.188 | 0.413 | 0.809 | 0.939 | 0.278 | 0.426 | 0.197 | 0.268 | 2000 |
| blur2 | mc_dropout | low | 92 | 41 | 0.659 | 0.644 | 0.366 | 0.922 | 0.326 | 15 | 26 | 47 | 4 | 0.231 | 0.538 | 0.766 | 0.558 | 0.725 | 0.222 | 0.511 | 0.840 | 0.983 | 0.236 | 0.427 | 0.191 | 0.275 | 2000 |
| blur2 | mc_dropout | high | 70 | 23 | 0.577 | 0.502 | 0.174 | 0.830 | 0.386 | 4 | 19 | 39 | 8 | 0.231 | 0.429 | 0.713 | 0.409 | 0.605 | 0.040 | 0.350 | 0.717 | 0.932 | 0.270 | 0.506 | 0.175 | 0.291 | 2000 |
| blur2 | bayes | all | 162 | 64 | 0.663 | 0.573 | 0.156 | 0.990 | 0.340 | 10 | 54 | 97 | 1 | 0.215 | 0.576 | 0.747 | 0.528 | 0.621 | 0.068 | 0.250 | 0.968 | 1.000 | 0.265 | 0.414 | 0.191 | 0.240 | 2000 |
| blur2 | bayes | low | 92 | 41 | 0.684 | 0.598 | 0.195 | 1.000 | 0.359 | 8 | 33 | 51 | 0 | 0.216 | 0.563 | 0.797 | 0.538 | 0.662 | 0.077 | 0.324 | 1.000 | 1.000 | 0.263 | 0.460 | 0.183 | 0.250 | 2000 |
| blur2 | bayes | high | 70 | 23 | 0.624 | 0.533 | 0.087 | 0.979 | 0.314 | 2 | 21 | 46 | 1 | 0.214 | 0.485 | 0.757 | 0.479 | 0.602 | 0.000 | 0.227 | 0.932 | 1.000 | 0.211 | 0.426 | 0.174 | 0.254 | 2000 |
| blur2 | deterministic_calibrated | all | 162 | 64 | 0.626 | 0.556 | 0.203 | 0.908 | 0.370 | 13 | 51 | 89 | 9 | 0.252 | 0.534 | 0.710 | 0.501 | 0.616 | 0.110 | 0.311 | 0.849 | 0.961 | 0.296 | 0.445 | 0.208 | 0.301 | 2000 |
| blur2 | deterministic_calibrated | low | 92 | 41 | 0.662 | 0.593 | 0.244 | 0.941 | 0.370 | 10 | 31 | 48 | 3 | 0.249 | 0.541 | 0.769 | 0.519 | 0.670 | 0.116 | 0.378 | 0.865 | 1.000 | 0.271 | 0.473 | 0.195 | 0.308 | 2000 |
| blur2 | deterministic_calibrated | high | 70 | 23 | 0.564 | 0.501 | 0.130 | 0.872 | 0.371 | 3 | 20 | 41 | 6 | 0.256 | 0.420 | 0.703 | 0.421 | 0.591 | 0.000 | 0.286 | 0.771 | 0.959 | 0.258 | 0.485 | 0.184 | 0.336 | 2000 |

## review

| condition | model | uncertainty | density_group | n | malignant | primary | error_rate_without_review | missed_without_review | reviewed | decided_rate | kept_errors | kept_error_rate | missed_malignant | reviewed_that_are_errors | reviewed_error_share | random_error_mean | random_error_lo | random_error_hi | random_missed_mean | random_missed_lo | random_missed_hi | kept_error_rate_lo | kept_error_rate_hi | error_reduction | error_reduction_lo | error_reduction_hi | below_random_range | error_detection_auroc | error_detection_auroc_lo | error_detection_auroc_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | deterministic | entropy | all | 162 | 64 | True | 0.327 | 18 | 32 | 0.802 | 38 | 0.292 | 14 | 15 | 0.469 | 0.327 | 0.292 | 0.362 | 14.506 | 11.000 | 17.000 | 0.208 | 0.377 | 0.035 | -0.005 | 0.073 | False | 0.607 | 0.515 | 0.695 |
| clean | deterministic | entropy | low | 92 | 41 | False | 0.315 | 12 | 16 | 0.826 | 22 | 0.289 | 9 | 7 | 0.438 | 0.315 | 0.270 | 0.361 | 9.674 | 7.000 | 12.000 | 0.183 | 0.394 | 0.026 | -0.015 | 0.079 | False | nan | nan | nan |
| clean | deterministic | entropy | high | 70 | 23 | False | 0.343 | 6 | 16 | 0.771 | 16 | 0.296 | 5 | 8 | 0.500 | 0.344 | 0.286 | 0.397 | 4.832 | 3.000 | 6.000 | 0.182 | 0.433 | 0.047 | -0.023 | 0.107 | False | nan | nan | nan |
| clean | deterministic | threshold_distance | all | 162 | 64 | False | 0.327 | 18 | 32 | 0.802 | 39 | 0.300 | 12 | 14 | 0.438 | 0.327 | 0.292 | 0.362 | 14.506 | 11.000 | 17.000 | 0.215 | 0.385 | 0.027 | -0.016 | 0.070 | False | 0.589 | 0.498 | 0.681 |
| clean | deterministic | threshold_distance | low | 92 | 41 | False | 0.315 | 12 | 17 | 0.815 | 22 | 0.293 | 8 | 7 | 0.412 | 0.315 | 0.270 | 0.361 | 9.674 | 7.000 | 12.000 | 0.188 | 0.405 | 0.022 | -0.026 | 0.071 | False | nan | nan | nan |
| clean | deterministic | threshold_distance | high | 70 | 23 | False | 0.343 | 6 | 15 | 0.786 | 17 | 0.309 | 4 | 7 | 0.467 | 0.344 | 0.286 | 0.397 | 4.832 | 3.000 | 6.000 | 0.184 | 0.438 | 0.034 | -0.032 | 0.107 | False | nan | nan | nan |
| clean | mc_dropout | entropy | all | 162 | 64 | True | 0.383 | 13 | 32 | 0.802 | 39 | 0.300 | 13 | 23 | 0.719 | 0.383 | 0.346 | 0.423 | 10.530 | 8.000 | 13.000 | 0.223 | 0.392 | 0.083 | 0.040 | 0.113 | True | 0.691 | 0.605 | 0.773 |
| clean | mc_dropout | entropy | low | 92 | 41 | False | 0.348 | 8 | 17 | 0.815 | 22 | 0.293 | 8 | 10 | 0.588 | 0.348 | 0.297 | 0.397 | 6.500 | 4.000 | 8.000 | 0.189 | 0.406 | 0.054 | 0.003 | 0.103 | True | nan | nan | nan |
| clean | mc_dropout | entropy | high | 70 | 23 | False | 0.429 | 5 | 15 | 0.786 | 17 | 0.309 | 5 | 13 | 0.867 | 0.429 | 0.370 | 0.491 | 4.030 | 2.000 | 5.000 | 0.200 | 0.444 | 0.119 | 0.049 | 0.175 | True | nan | nan | nan |
| clean | mc_dropout | threshold_distance | all | 162 | 64 | False | 0.383 | 13 | 32 | 0.802 | 48 | 0.369 | 10 | 14 | 0.438 | 0.383 | 0.346 | 0.423 | 10.530 | 8.000 | 13.000 | 0.285 | 0.454 | 0.013 | -0.024 | 0.054 | False | 0.608 | 0.515 | 0.693 |
| clean | mc_dropout | threshold_distance | low | 92 | 41 | False | 0.348 | 8 | 18 | 0.804 | 26 | 0.351 | 8 | 6 | 0.333 | 0.348 | 0.297 | 0.397 | 6.500 | 4.000 | 8.000 | 0.242 | 0.466 | -0.004 | -0.050 | 0.048 | False | nan | nan | nan |
| clean | mc_dropout | threshold_distance | high | 70 | 23 | False | 0.429 | 5 | 14 | 0.800 | 22 | 0.393 | 2 | 8 | 0.571 | 0.429 | 0.370 | 0.491 | 4.030 | 2.000 | 5.000 | 0.262 | 0.519 | 0.036 | -0.021 | 0.105 | False | nan | nan | nan |
| clean | mc_dropout | std | all | 162 | 64 | False | 0.383 | 13 | 32 | 0.802 | 52 | 0.400 | 12 | 10 | 0.312 | 0.383 | 0.346 | 0.423 | 10.530 | 8.000 | 13.000 | 0.315 | 0.492 | -0.017 | -0.057 | 0.021 | False | 0.506 | 0.414 | 0.598 |
| clean | mc_dropout | std | low | 92 | 41 | False | 0.348 | 8 | 16 | 0.826 | 30 | 0.395 | 8 | 2 | 0.125 | 0.348 | 0.297 | 0.397 | 6.500 | 4.000 | 8.000 | 0.278 | 0.513 | -0.047 | -0.087 | 0.006 | False | nan | nan | nan |
| clean | mc_dropout | std | high | 70 | 23 | False | 0.429 | 5 | 16 | 0.771 | 22 | 0.407 | 4 | 8 | 0.500 | 0.429 | 0.370 | 0.491 | 4.030 | 2.000 | 5.000 | 0.284 | 0.551 | 0.021 | -0.049 | 0.076 | False | nan | nan | nan |
| clean | bayes | entropy | all | 162 | 64 | True | 0.278 | 32 | 32 | 0.802 | 32 | 0.246 | 19 | 13 | 0.406 | 0.278 | 0.246 | 0.308 | 25.767 | 22.000 | 30.000 | 0.169 | 0.323 | 0.032 | -0.004 | 0.076 | False | 0.602 | 0.501 | 0.704 |
| clean | bayes | entropy | low | 92 | 41 | False | 0.293 | 19 | 16 | 0.826 | 18 | 0.237 | 10 | 9 | 0.562 | 0.294 | 0.247 | 0.338 | 15.325 | 12.000 | 18.000 | 0.141 | 0.338 | 0.057 | 0.006 | 0.113 | True | nan | nan | nan |
| clean | bayes | entropy | high | 70 | 23 | False | 0.257 | 13 | 16 | 0.771 | 14 | 0.259 | 9 | 4 | 0.250 | 0.257 | 0.208 | 0.304 | 10.442 | 8.000 | 13.000 | 0.135 | 0.380 | -0.002 | -0.054 | 0.072 | False | nan | nan | nan |
| clean | bayes | threshold_distance | all | 162 | 64 | False | 0.278 | 32 | 32 | 0.802 | 34 | 0.262 | 25 | 11 | 0.344 | 0.278 | 0.246 | 0.308 | 25.767 | 22.000 | 30.000 | 0.185 | 0.338 | 0.016 | -0.018 | 0.056 | False | 0.615 | 0.507 | 0.709 |
| clean | bayes | threshold_distance | low | 92 | 41 | False | 0.293 | 19 | 15 | 0.837 | 22 | 0.286 | 17 | 5 | 0.333 | 0.294 | 0.247 | 0.338 | 15.325 | 12.000 | 18.000 | 0.188 | 0.397 | 0.008 | -0.039 | 0.052 | False | nan | nan | nan |
| clean | bayes | threshold_distance | high | 70 | 23 | False | 0.257 | 13 | 17 | 0.757 | 12 | 0.226 | 8 | 6 | 0.353 | 0.257 | 0.208 | 0.304 | 10.442 | 8.000 | 13.000 | 0.113 | 0.333 | 0.031 | -0.025 | 0.106 | False | nan | nan | nan |
| clean | bayes | std | all | 162 | 64 | False | 0.278 | 32 | 32 | 0.802 | 39 | 0.300 | 28 | 6 | 0.188 | 0.278 | 0.246 | 0.308 | 25.767 | 22.000 | 30.000 | 0.215 | 0.377 | -0.022 | -0.050 | 0.026 | False | 0.497 | 0.395 | 0.598 |
| clean | bayes | std | low | 92 | 41 | False | 0.293 | 19 | 21 | 0.772 | 22 | 0.310 | 15 | 5 | 0.238 | 0.294 | 0.247 | 0.338 | 15.325 | 12.000 | 18.000 | 0.200 | 0.413 | -0.016 | -0.060 | 0.046 | False | nan | nan | nan |
| clean | bayes | std | high | 70 | 23 | False | 0.257 | 13 | 11 | 0.843 | 17 | 0.288 | 13 | 1 | 0.091 | 0.257 | 0.208 | 0.304 | 10.442 | 8.000 | 13.000 | 0.167 | 0.403 | -0.031 | -0.065 | 0.030 | False | nan | nan | nan |
| blur2 | deterministic | entropy | all | 162 | 64 | False | 0.370 | 51 | 32 | 0.802 | 42 | 0.323 | 39 | 18 | 0.562 | 0.371 | 0.331 | 0.408 | 41.021 | 36.000 | 46.000 | 0.246 | 0.408 | 0.047 | 0.009 | 0.087 | True | 0.608 | 0.513 | 0.696 |
| blur2 | deterministic | entropy | low | 92 | 41 | False | 0.370 | 31 | 17 | 0.815 | 24 | 0.320 | 23 | 10 | 0.588 | 0.371 | 0.316 | 0.419 | 25.002 | 21.000 | 29.000 | 0.221 | 0.436 | 0.050 | -0.009 | 0.095 | False | nan | nan | nan |
| blur2 | deterministic | entropy | high | 70 | 23 | False | 0.371 | 20 | 15 | 0.786 | 18 | 0.327 | 16 | 8 | 0.533 | 0.371 | 0.315 | 0.426 | 16.019 | 12.000 | 19.000 | 0.197 | 0.450 | 0.044 | -0.011 | 0.119 | False | nan | nan | nan |
| blur2 | deterministic | threshold_distance | all | 162 | 64 | False | 0.370 | 51 | 32 | 0.802 | 42 | 0.323 | 39 | 18 | 0.562 | 0.371 | 0.331 | 0.408 | 41.021 | 36.000 | 46.000 | 0.246 | 0.408 | 0.047 | 0.009 | 0.087 | True | 0.609 | 0.514 | 0.696 |
| blur2 | deterministic | threshold_distance | low | 92 | 41 | False | 0.370 | 31 | 17 | 0.815 | 24 | 0.320 | 23 | 10 | 0.588 | 0.371 | 0.316 | 0.419 | 25.002 | 21.000 | 29.000 | 0.219 | 0.435 | 0.050 | -0.009 | 0.097 | False | nan | nan | nan |
| blur2 | deterministic | threshold_distance | high | 70 | 23 | False | 0.371 | 20 | 15 | 0.786 | 18 | 0.327 | 16 | 8 | 0.533 | 0.371 | 0.315 | 0.426 | 16.019 | 12.000 | 19.000 | 0.200 | 0.450 | 0.044 | -0.012 | 0.117 | False | nan | nan | nan |
| blur2 | mc_dropout | entropy | all | 162 | 64 | False | 0.352 | 45 | 32 | 0.802 | 43 | 0.331 | 41 | 14 | 0.438 | 0.353 | 0.315 | 0.385 | 36.170 | 32.000 | 40.025 | 0.246 | 0.415 | 0.021 | -0.013 | 0.064 | False | 0.580 | 0.487 | 0.669 |
| blur2 | mc_dropout | entropy | low | 92 | 41 | False | 0.326 | 26 | 17 | 0.815 | 25 | 0.333 | 24 | 5 | 0.294 | 0.327 | 0.278 | 0.373 | 20.966 | 17.000 | 24.000 | 0.227 | 0.443 | -0.007 | -0.052 | 0.045 | False | nan | nan | nan |
| blur2 | mc_dropout | entropy | high | 70 | 23 | False | 0.386 | 19 | 15 | 0.786 | 18 | 0.327 | 17 | 9 | 0.600 | 0.385 | 0.333 | 0.441 | 15.204 | 12.000 | 18.000 | 0.197 | 0.448 | 0.058 | 0.004 | 0.129 | True | nan | nan | nan |
| blur2 | mc_dropout | threshold_distance | all | 162 | 64 | False | 0.352 | 45 | 32 | 0.802 | 42 | 0.323 | 36 | 15 | 0.469 | 0.353 | 0.315 | 0.385 | 36.170 | 32.000 | 40.025 | 0.246 | 0.415 | 0.029 | -0.014 | 0.061 | False | 0.583 | 0.492 | 0.666 |
| blur2 | mc_dropout | threshold_distance | low | 92 | 41 | False | 0.326 | 26 | 18 | 0.804 | 23 | 0.311 | 21 | 7 | 0.389 | 0.327 | 0.278 | 0.373 | 20.966 | 17.000 | 24.000 | 0.215 | 0.429 | 0.015 | -0.046 | 0.061 | False | nan | nan | nan |
| blur2 | mc_dropout | threshold_distance | high | 70 | 23 | False | 0.386 | 19 | 14 | 0.800 | 19 | 0.339 | 15 | 8 | 0.571 | 0.385 | 0.333 | 0.441 | 15.204 | 12.000 | 18.000 | 0.214 | 0.473 | 0.046 | -0.013 | 0.112 | False | nan | nan | nan |
| blur2 | mc_dropout | std | all | 162 | 64 | False | 0.352 | 45 | 32 | 0.802 | 46 | 0.354 | 38 | 11 | 0.344 | 0.353 | 0.315 | 0.385 | 36.170 | 32.000 | 40.025 | 0.269 | 0.438 | -0.002 | -0.039 | 0.036 | False | 0.534 | 0.443 | 0.624 |
| blur2 | mc_dropout | std | low | 92 | 41 | False | 0.326 | 26 | 22 | 0.761 | 25 | 0.357 | 22 | 5 | 0.227 | 0.327 | 0.278 | 0.373 | 20.966 | 17.000 | 24.000 | 0.247 | 0.475 | -0.031 | -0.082 | 0.025 | False | nan | nan | nan |
| blur2 | mc_dropout | std | high | 70 | 23 | False | 0.386 | 19 | 10 | 0.857 | 21 | 0.350 | 16 | 6 | 0.600 | 0.385 | 0.333 | 0.441 | 15.204 | 12.000 | 18.000 | 0.230 | 0.475 | 0.036 | -0.012 | 0.085 | False | nan | nan | nan |
| blur2 | bayes | entropy | all | 162 | 64 | False | 0.340 | 54 | 32 | 0.802 | 42 | 0.323 | 41 | 13 | 0.406 | 0.340 | 0.300 | 0.377 | 43.426 | 39.000 | 48.000 | 0.238 | 0.400 | 0.016 | -0.019 | 0.057 | False | 0.595 | 0.508 | 0.683 |
| blur2 | bayes | entropy | low | 92 | 41 | False | 0.359 | 33 | 21 | 0.772 | 23 | 0.324 | 23 | 10 | 0.476 | 0.360 | 0.307 | 0.408 | 26.576 | 22.000 | 31.000 | 0.224 | 0.440 | 0.035 | -0.025 | 0.087 | False | nan | nan | nan |
| blur2 | bayes | entropy | high | 70 | 23 | False | 0.314 | 21 | 11 | 0.843 | 19 | 0.322 | 18 | 3 | 0.273 | 0.315 | 0.259 | 0.368 | 16.850 | 13.000 | 20.000 | 0.193 | 0.440 | -0.008 | -0.050 | 0.060 | False | nan | nan | nan |
| blur2 | bayes | threshold_distance | all | 162 | 64 | False | 0.340 | 54 | 32 | 0.802 | 41 | 0.315 | 41 | 14 | 0.438 | 0.340 | 0.300 | 0.377 | 43.426 | 39.000 | 48.000 | 0.238 | 0.400 | 0.024 | -0.014 | 0.063 | False | 0.574 | 0.481 | 0.670 |
| blur2 | bayes | threshold_distance | low | 92 | 41 | False | 0.359 | 33 | 19 | 0.793 | 24 | 0.329 | 24 | 9 | 0.474 | 0.360 | 0.307 | 0.408 | 26.576 | 22.000 | 31.000 | 0.210 | 0.438 | 0.030 | -0.018 | 0.092 | False | nan | nan | nan |
| blur2 | bayes | threshold_distance | high | 70 | 23 | False | 0.314 | 21 | 13 | 0.814 | 17 | 0.298 | 17 | 5 | 0.385 | 0.315 | 0.259 | 0.368 | 16.850 | 13.000 | 20.000 | 0.188 | 0.434 | 0.016 | -0.044 | 0.064 | False | nan | nan | nan |
| blur2 | bayes | std | all | 162 | 64 | False | 0.340 | 54 | 32 | 0.802 | 43 | 0.331 | 42 | 12 | 0.375 | 0.340 | 0.300 | 0.377 | 43.426 | 39.000 | 48.000 | 0.246 | 0.415 | 0.009 | -0.027 | 0.047 | False | 0.550 | 0.457 | 0.643 |
| blur2 | bayes | std | low | 92 | 41 | False | 0.359 | 33 | 22 | 0.761 | 25 | 0.357 | 25 | 8 | 0.364 | 0.360 | 0.307 | 0.408 | 26.576 | 22.000 | 31.000 | 0.243 | 0.469 | 0.002 | -0.051 | 0.059 | False | nan | nan | nan |
| blur2 | bayes | std | high | 70 | 23 | False | 0.314 | 21 | 10 | 0.857 | 18 | 0.300 | 17 | 4 | 0.400 | 0.315 | 0.259 | 0.368 | 16.850 | 13.000 | 20.000 | 0.190 | 0.426 | 0.014 | -0.032 | 0.069 | False | nan | nan | nan |

## blur_differences

| model | density_group | n | malignant | measure | clean | blur2 | difference | lo | hi | difference_shown |
|---|---|---|---|---|---|---|---|---|---|---|
| deterministic | all | 162 | 64 | auroc | 0.734 | 0.626 | -0.108 | -0.206 | -0.017 | True |
| deterministic | all | 162 | 64 | balanced_accuracy | 0.681 | 0.556 | -0.125 | -0.212 | -0.042 | True |
| deterministic | all | 162 | 64 | sensitivity | 0.719 | 0.203 | -0.516 | -0.647 | -0.388 | True |
| deterministic | all | 162 | 64 | specificity | 0.643 | 0.908 | 0.265 | 0.156 | 0.381 | True |
| deterministic | all | 162 | 64 | error_rate | 0.327 | 0.370 | 0.043 | -0.068 | 0.148 | False |
| deterministic | all | 162 | 64 | brier | 0.214 | 0.234 | 0.021 | -0.021 | 0.063 | False |
| deterministic | low | 92 | 41 | auroc | 0.737 | 0.662 | -0.075 | -0.196 | 0.043 | False |
| deterministic | low | 92 | 41 | balanced_accuracy | 0.687 | 0.593 | -0.094 | -0.203 | 0.017 | False |
| deterministic | low | 92 | 41 | sensitivity | 0.707 | 0.244 | -0.463 | -0.629 | -0.304 | True |
| deterministic | low | 92 | 41 | specificity | 0.667 | 0.941 | 0.275 | 0.125 | 0.417 | True |
| deterministic | low | 92 | 41 | error_rate | 0.315 | 0.370 | 0.054 | -0.082 | 0.187 | False |
| deterministic | low | 92 | 41 | brier | 0.209 | 0.233 | 0.024 | -0.025 | 0.074 | False |
| deterministic | high | 70 | 23 | auroc | 0.735 | 0.564 | -0.170 | -0.314 | -0.018 | True |
| deterministic | high | 70 | 23 | balanced_accuracy | 0.678 | 0.501 | -0.177 | -0.307 | -0.045 | True |
| deterministic | high | 70 | 23 | sensitivity | 0.739 | 0.130 | -0.609 | -0.810 | -0.400 | True |
| deterministic | high | 70 | 23 | specificity | 0.617 | 0.872 | 0.255 | 0.086 | 0.432 | True |
| deterministic | high | 70 | 23 | error_rate | 0.343 | 0.371 | 0.029 | -0.138 | 0.197 | False |
| deterministic | high | 70 | 23 | brier | 0.220 | 0.236 | 0.016 | -0.053 | 0.089 | False |
| mc_dropout | all | 162 | 64 | auroc | 0.736 | 0.629 | -0.107 | -0.202 | -0.015 | True |
| mc_dropout | all | 162 | 64 | balanced_accuracy | 0.648 | 0.587 | -0.061 | -0.149 | 0.028 | False |
| mc_dropout | all | 162 | 64 | sensitivity | 0.797 | 0.297 | -0.500 | -0.627 | -0.373 | True |
| mc_dropout | all | 162 | 64 | specificity | 0.500 | 0.878 | 0.378 | 0.264 | 0.500 | True |
| mc_dropout | all | 162 | 64 | error_rate | 0.383 | 0.352 | -0.031 | -0.148 | 0.080 | False |
| mc_dropout | all | 162 | 64 | brier | 0.213 | 0.231 | 0.018 | -0.022 | 0.059 | False |
| mc_dropout | low | 92 | 41 | auroc | 0.738 | 0.659 | -0.079 | -0.195 | 0.039 | False |
| mc_dropout | low | 92 | 41 | balanced_accuracy | 0.667 | 0.644 | -0.023 | -0.142 | 0.091 | False |
| mc_dropout | low | 92 | 41 | sensitivity | 0.805 | 0.366 | -0.439 | -0.594 | -0.293 | True |
| mc_dropout | low | 92 | 41 | specificity | 0.529 | 0.922 | 0.392 | 0.220 | 0.557 | True |
| mc_dropout | low | 92 | 41 | error_rate | 0.348 | 0.326 | -0.022 | -0.167 | 0.122 | False |
| mc_dropout | low | 92 | 41 | brier | 0.209 | 0.231 | 0.022 | -0.026 | 0.070 | False |
| mc_dropout | high | 70 | 23 | auroc | 0.741 | 0.577 | -0.164 | -0.307 | -0.012 | True |
| mc_dropout | high | 70 | 23 | balanced_accuracy | 0.625 | 0.502 | -0.123 | -0.265 | 0.036 | False |
| mc_dropout | high | 70 | 23 | sensitivity | 0.783 | 0.174 | -0.609 | -0.833 | -0.348 | True |
| mc_dropout | high | 70 | 23 | specificity | 0.468 | 0.830 | 0.362 | 0.190 | 0.543 | True |
| mc_dropout | high | 70 | 23 | error_rate | 0.429 | 0.386 | -0.043 | -0.215 | 0.138 | False |
| mc_dropout | high | 70 | 23 | brier | 0.218 | 0.231 | 0.013 | -0.053 | 0.085 | False |
| bayes | all | 162 | 64 | auroc | 0.739 | 0.663 | -0.076 | -0.147 | -0.003 | True |
| bayes | all | 162 | 64 | balanced_accuracy | 0.684 | 0.573 | -0.111 | -0.174 | -0.042 | True |
| bayes | all | 162 | 64 | sensitivity | 0.500 | 0.156 | -0.344 | -0.458 | -0.230 | True |
| bayes | all | 162 | 64 | specificity | 0.867 | 0.990 | 0.122 | 0.061 | 0.190 | True |
| bayes | all | 162 | 64 | error_rate | 0.278 | 0.340 | 0.062 | -0.006 | 0.136 | False |
| bayes | all | 162 | 64 | brier | 0.207 | 0.215 | 0.008 | -0.022 | 0.036 | False |
| bayes | low | 92 | 41 | auroc | 0.737 | 0.684 | -0.053 | -0.143 | 0.035 | False |
| bayes | low | 92 | 41 | balanced_accuracy | 0.690 | 0.598 | -0.092 | -0.184 | -0.001 | True |
| bayes | low | 92 | 41 | sensitivity | 0.537 | 0.195 | -0.341 | -0.489 | -0.196 | True |
| bayes | low | 92 | 41 | specificity | 0.843 | 1.000 | 0.157 | 0.065 | 0.264 | True |
| bayes | low | 92 | 41 | error_rate | 0.293 | 0.359 | 0.065 | -0.034 | 0.165 | False |
| bayes | low | 92 | 41 | brier | 0.208 | 0.216 | 0.008 | -0.029 | 0.044 | False |
| bayes | high | 70 | 23 | auroc | 0.754 | 0.624 | -0.130 | -0.251 | 0.001 | False |
| bayes | high | 70 | 23 | balanced_accuracy | 0.664 | 0.533 | -0.131 | -0.243 | -0.024 | True |
| bayes | high | 70 | 23 | sensitivity | 0.435 | 0.087 | -0.348 | -0.556 | -0.150 | True |
| bayes | high | 70 | 23 | specificity | 0.894 | 0.979 | 0.085 | 0.018 | 0.178 | True |
| bayes | high | 70 | 23 | error_rate | 0.257 | 0.314 | 0.057 | -0.041 | 0.157 | False |
| bayes | high | 70 | 23 | brier | 0.206 | 0.214 | 0.008 | -0.036 | 0.049 | False |
| deterministic_calibrated | all | 162 | 64 | auroc | 0.734 | 0.626 | -0.108 | -0.206 | -0.017 | True |
| deterministic_calibrated | all | 162 | 64 | balanced_accuracy | 0.681 | 0.556 | -0.125 | -0.212 | -0.042 | True |
| deterministic_calibrated | all | 162 | 64 | sensitivity | 0.719 | 0.203 | -0.516 | -0.647 | -0.388 | True |
| deterministic_calibrated | all | 162 | 64 | specificity | 0.643 | 0.908 | 0.265 | 0.156 | 0.381 | True |
| deterministic_calibrated | all | 162 | 64 | error_rate | 0.327 | 0.370 | 0.043 | -0.068 | 0.148 | False |
| deterministic_calibrated | all | 162 | 64 | brier | 0.219 | 0.252 | 0.033 | -0.021 | 0.088 | False |
| deterministic_calibrated | low | 92 | 41 | auroc | 0.737 | 0.662 | -0.075 | -0.196 | 0.043 | False |
| deterministic_calibrated | low | 92 | 41 | balanced_accuracy | 0.687 | 0.593 | -0.094 | -0.203 | 0.017 | False |
| deterministic_calibrated | low | 92 | 41 | sensitivity | 0.707 | 0.244 | -0.463 | -0.629 | -0.304 | True |
| deterministic_calibrated | low | 92 | 41 | specificity | 0.667 | 0.941 | 0.275 | 0.125 | 0.417 | True |
| deterministic_calibrated | low | 92 | 41 | error_rate | 0.315 | 0.370 | 0.054 | -0.082 | 0.187 | False |
| deterministic_calibrated | low | 92 | 41 | brier | 0.215 | 0.249 | 0.034 | -0.030 | 0.099 | False |
| deterministic_calibrated | high | 70 | 23 | auroc | 0.735 | 0.564 | -0.170 | -0.314 | -0.018 | True |
| deterministic_calibrated | high | 70 | 23 | balanced_accuracy | 0.678 | 0.501 | -0.177 | -0.307 | -0.045 | True |
| deterministic_calibrated | high | 70 | 23 | sensitivity | 0.739 | 0.130 | -0.609 | -0.810 | -0.400 | True |
| deterministic_calibrated | high | 70 | 23 | specificity | 0.617 | 0.872 | 0.255 | 0.086 | 0.432 | True |
| deterministic_calibrated | high | 70 | 23 | error_rate | 0.343 | 0.371 | 0.029 | -0.138 | 0.197 | False |
| deterministic_calibrated | high | 70 | 23 | brier | 0.225 | 0.256 | 0.031 | -0.058 | 0.125 | False |

## method_differences

| condition | model_a | model_b | measure | a | b | difference | lo | hi | difference_shown |
|---|---|---|---|---|---|---|---|---|---|
| clean | mc_dropout | deterministic | auroc | 0.736 | 0.734 | 0.001 | -0.006 | 0.009 | False |
| clean | mc_dropout | deterministic | balanced_accuracy | 0.648 | 0.681 | -0.032 | -0.078 | 0.014 | False |
| clean | mc_dropout | deterministic | sensitivity | 0.797 | 0.719 | 0.078 | 0.017 | 0.145 | True |
| clean | mc_dropout | deterministic | specificity | 0.500 | 0.643 | -0.143 | -0.213 | -0.078 | True |
| clean | mc_dropout | deterministic | error_rate | 0.383 | 0.327 | 0.056 | 0.006 | 0.105 | True |
| clean | mc_dropout | deterministic | brier | 0.213 | 0.214 | -0.001 | -0.003 | 0.001 | False |
| clean | mc_dropout | deterministic | kept_error_rate_entropy20 | 0.300 | 0.292 | 0.008 | -0.008 | 0.038 | False |
| clean | mc_dropout | deterministic | error_detection_auroc_entropy | 0.691 | 0.607 | 0.084 | 0.009 | 0.162 | True |
| clean | bayes | deterministic | auroc | 0.739 | 0.734 | 0.005 | -0.033 | 0.041 | False |
| clean | bayes | deterministic | balanced_accuracy | 0.684 | 0.681 | 0.003 | -0.066 | 0.072 | False |
| clean | bayes | deterministic | sensitivity | 0.500 | 0.719 | -0.219 | -0.333 | -0.115 | True |
| clean | bayes | deterministic | specificity | 0.867 | 0.643 | 0.224 | 0.146 | 0.311 | True |
| clean | bayes | deterministic | error_rate | 0.278 | 0.327 | -0.049 | -0.123 | 0.025 | False |
| clean | bayes | deterministic | brier | 0.207 | 0.214 | -0.007 | -0.020 | 0.008 | False |
| clean | bayes | deterministic | kept_error_rate_entropy20 | 0.246 | 0.292 | -0.046 | -0.123 | 0.023 | False |
| clean | bayes | deterministic | error_detection_auroc_entropy | 0.602 | 0.607 | -0.004 | -0.113 | 0.104 | False |
| clean | bayes | mc_dropout | auroc | 0.739 | 0.736 | 0.004 | -0.033 | 0.040 | False |
| clean | bayes | mc_dropout | balanced_accuracy | 0.684 | 0.648 | 0.035 | -0.042 | 0.108 | False |
| clean | bayes | mc_dropout | sensitivity | 0.500 | 0.797 | -0.297 | -0.415 | -0.182 | True |
| clean | bayes | mc_dropout | specificity | 0.867 | 0.500 | 0.367 | 0.273 | 0.467 | True |
| clean | bayes | mc_dropout | error_rate | 0.278 | 0.383 | -0.105 | -0.198 | -0.012 | True |
| clean | bayes | mc_dropout | brier | 0.207 | 0.213 | -0.006 | -0.019 | 0.008 | False |
| clean | bayes | mc_dropout | kept_error_rate_entropy20 | 0.246 | 0.300 | -0.054 | -0.138 | 0.008 | False |
| clean | bayes | mc_dropout | error_detection_auroc_entropy | 0.602 | 0.691 | -0.089 | -0.209 | 0.032 | False |
| blur2 | mc_dropout | deterministic | auroc | 0.629 | 0.626 | 0.003 | -0.009 | 0.015 | False |
| blur2 | mc_dropout | deterministic | balanced_accuracy | 0.587 | 0.556 | 0.032 | -0.006 | 0.072 | False |
| blur2 | mc_dropout | deterministic | sensitivity | 0.297 | 0.203 | 0.094 | 0.029 | 0.169 | True |
| blur2 | mc_dropout | deterministic | specificity | 0.878 | 0.908 | -0.031 | -0.069 | 0.000 | False |
| blur2 | mc_dropout | deterministic | error_rate | 0.352 | 0.370 | -0.019 | -0.056 | 0.019 | False |
| blur2 | mc_dropout | deterministic | brier | 0.231 | 0.234 | -0.003 | -0.006 | -0.001 | True |
| blur2 | mc_dropout | deterministic | kept_error_rate_entropy20 | 0.331 | 0.323 | 0.008 | -0.015 | 0.023 | False |
| blur2 | mc_dropout | deterministic | error_detection_auroc_entropy | 0.580 | 0.608 | -0.028 | -0.093 | 0.035 | False |
| blur2 | bayes | deterministic | auroc | 0.663 | 0.626 | 0.037 | -0.040 | 0.117 | False |
| blur2 | bayes | deterministic | balanced_accuracy | 0.573 | 0.556 | 0.017 | -0.037 | 0.070 | False |
| blur2 | bayes | deterministic | sensitivity | 0.156 | 0.203 | -0.047 | -0.141 | 0.038 | False |
| blur2 | bayes | deterministic | specificity | 0.990 | 0.908 | 0.082 | 0.031 | 0.139 | True |
| blur2 | bayes | deterministic | error_rate | 0.340 | 0.370 | -0.031 | -0.080 | 0.019 | False |
| blur2 | bayes | deterministic | brier | 0.215 | 0.234 | -0.020 | -0.042 | 0.002 | False |
| blur2 | bayes | deterministic | kept_error_rate_entropy20 | 0.323 | 0.323 | 0.000 | -0.054 | 0.054 | False |
| blur2 | bayes | deterministic | error_detection_auroc_entropy | 0.595 | 0.608 | -0.013 | -0.121 | 0.094 | False |
| blur2 | bayes | mc_dropout | auroc | 0.663 | 0.629 | 0.034 | -0.041 | 0.114 | False |
| blur2 | bayes | mc_dropout | balanced_accuracy | 0.573 | 0.587 | -0.014 | -0.073 | 0.041 | False |
| blur2 | bayes | mc_dropout | sensitivity | 0.156 | 0.297 | -0.141 | -0.239 | -0.048 | True |
| blur2 | bayes | mc_dropout | specificity | 0.990 | 0.878 | 0.112 | 0.053 | 0.177 | True |
| blur2 | bayes | mc_dropout | error_rate | 0.340 | 0.352 | -0.012 | -0.068 | 0.043 | False |
| blur2 | bayes | mc_dropout | brier | 0.215 | 0.231 | -0.016 | -0.038 | 0.004 | False |
| blur2 | bayes | mc_dropout | kept_error_rate_entropy20 | 0.323 | 0.331 | -0.008 | -0.062 | 0.046 | False |
| blur2 | bayes | mc_dropout | error_detection_auroc_entropy | 0.595 | 0.580 | 0.015 | -0.092 | 0.130 | False |

## conformal

| condition | model | primary | q | density_group | n | malignant | covered | coverage | mean_set_size | only_benign | only_malignant | both | empty | coverage_lo | coverage_hi | mean_set_size_lo | mean_set_size_hi |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| clean | deterministic | True | 0.679 | all | 162 | 64 | 144 | 0.889 | 1.574 | 29 | 40 | 93 | 0 | 0.840 | 0.932 | 1.494 | 1.648 |
| blur2 | deterministic | True | 0.679 | all | 162 | 64 | 131 | 0.809 | 1.364 | 99 | 4 | 59 | 0 | 0.747 | 0.864 | 1.290 | 1.438 |
| clean | deterministic | True | 0.679 | low | 92 | 41 | 82 | 0.891 | 1.554 | 17 | 24 | 51 | 0 | 0.824 | 0.951 | 1.453 | 1.655 |
| blur2 | deterministic | True | 0.679 | low | 92 | 41 | 76 | 0.826 | 1.424 | 50 | 3 | 39 | 0 | 0.747 | 0.898 | 1.326 | 1.527 |
| clean | deterministic | True | 0.679 | high | 70 | 23 | 62 | 0.886 | 1.600 | 12 | 16 | 42 | 0 | 0.806 | 0.957 | 1.484 | 1.706 |
| blur2 | deterministic | True | 0.679 | high | 70 | 23 | 55 | 0.786 | 1.286 | 49 | 1 | 20 | 0 | 0.687 | 0.877 | 1.183 | 1.394 |
| clean | mc_dropout | False | 0.694 | all | 162 | 64 | 147 | 0.907 | 1.642 | 28 | 30 | 104 | 0 | 0.864 | 0.951 | 1.568 | 1.716 |
| blur2 | mc_dropout | False | 0.694 | all | 162 | 64 | 132 | 0.815 | 1.420 | 90 | 4 | 68 | 0 | 0.753 | 0.870 | 1.346 | 1.488 |
| clean | mc_dropout | False | 0.694 | low | 92 | 41 | 85 | 0.924 | 1.630 | 17 | 17 | 58 | 0 | 0.867 | 0.977 | 1.533 | 1.729 |
| blur2 | mc_dropout | False | 0.694 | low | 92 | 41 | 77 | 0.837 | 1.511 | 42 | 3 | 47 | 0 | 0.758 | 0.906 | 1.413 | 1.608 |
| clean | mc_dropout | False | 0.694 | high | 70 | 23 | 62 | 0.886 | 1.657 | 11 | 13 | 46 | 0 | 0.806 | 0.957 | 1.538 | 1.760 |
| blur2 | mc_dropout | False | 0.694 | high | 70 | 23 | 55 | 0.786 | 1.300 | 48 | 1 | 21 | 0 | 0.687 | 0.877 | 1.197 | 1.409 |

## conformal_differences

| model | density_group | n | malignant | measure | clean | blur2 | difference | lo | hi | difference_shown |
|---|---|---|---|---|---|---|---|---|---|---|
| deterministic | all | 162 | 64 | coverage | 0.889 | 0.809 | -0.080 | -0.154 | -0.006 | True |
| deterministic | all | 162 | 64 | mean_set_size | 1.574 | 1.364 | -0.210 | -0.321 | -0.111 | True |
| deterministic | low | 92 | 41 | coverage | 0.891 | 0.826 | -0.065 | -0.148 | 0.021 | False |
| deterministic | low | 92 | 41 | mean_set_size | 1.554 | 1.424 | -0.130 | -0.273 | 0.000 | False |
| deterministic | high | 70 | 23 | coverage | 0.886 | 0.786 | -0.100 | -0.227 | 0.026 | False |
| deterministic | high | 70 | 23 | mean_set_size | 1.600 | 1.286 | -0.314 | -0.464 | -0.156 | True |
| mc_dropout | all | 162 | 64 | coverage | 0.907 | 0.815 | -0.093 | -0.160 | -0.025 | True |
| mc_dropout | all | 162 | 64 | mean_set_size | 1.642 | 1.420 | -0.222 | -0.327 | -0.123 | True |
| mc_dropout | low | 92 | 41 | coverage | 0.924 | 0.837 | -0.087 | -0.165 | -0.010 | True |
| mc_dropout | low | 92 | 41 | mean_set_size | 1.630 | 1.511 | -0.120 | -0.260 | 0.011 | False |
| mc_dropout | high | 70 | 23 | coverage | 0.886 | 0.786 | -0.100 | -0.227 | 0.026 | False |
| mc_dropout | high | 70 | 23 | mean_set_size | 1.657 | 1.300 | -0.357 | -0.500 | -0.196 | True |

## entropy_correlation

| condition | model_a | model_b | spearman_entropy |
|---|---|---|---|
| clean | mc_dropout | deterministic | 0.992 |
| clean | bayes | deterministic | 0.703 |
| clean | bayes | mc_dropout | 0.699 |
| blur2 | mc_dropout | deterministic | 0.989 |
| blur2 | bayes | deterministic | 0.481 |
| blur2 | bayes | mc_dropout | 0.499 |

## examples

| example | model | key | patient_id | label | density_group | subtlety | p_clean | entropy_clean | decision_clean | review_entropy_20 | cases_with_changed_set | p_blur2 | set_clean | set_blur2 | abs_change |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| a_error_caught_by_review | deterministic | Mass-Test_P_00126_RIGHT_CC_1 | P_00126 | 0 | high | 4 | 0.508 | 0.693 | 1 | 1.000 | nan | nan | nan | nan | nan |
| b_confident_error | deterministic | Mass-Test_P_00629_RIGHT_CC_1 | P_00629 | 0 | high | 5 | 0.850 | 0.423 | 1 | 0.000 | nan | nan | nan | nan | nan |
| c_conformal_set_changed | deterministic | Mass-Test_P_00928_RIGHT_CC_1 | P_00928 | 0 | low | 3 | 0.774 | 0.534 | 1 | nan | 97.000 | 0.097 | {malign} | {benign} | 0.677 |
